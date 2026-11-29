#!/usr/bin/env python3
"""
riverRecognition.py - river in an aerial image -> 3D OpenFOAM case (mesh + velocity).

Usage (writes <image>_case/ next to the image unless --case is given)::

    riverRecognition.py WeserSimple.PNG --pixel-size 2.5              # flow right -> left
    riverRecognition.py WeserSimple.PNG --pixel-size 2.5 --discharge 330 --depth-factor 1.5
    riverRecognition.py river.png --pixel-size 0.8 --inlet left --outlet right
    riverRecognition.py ElbeMund.PNG --pixel-size 71 --water-sample 440,230 \
        --water-sample 700,560 --water-sample 790,595 --texture-threshold 0.025 \
        --close-gaps 2 --inlet 830,600 --outlet 140,100 --width-smoothing 1.5 \
        --max-depth 17 --discharge 870      # turbid estuary, ends cut inside the image

The case can then be checked like any OpenFOAM case, e.g. horizontal cuts with::

    plotStreamlines.py --case WeserSimple_case --normal 0 0 1 --origin 0 0 -0.5

Only numpy, scipy and matplotlib are needed.

Steps
-----
1.  Water recognition (satellite/map images): by default a pixel is water if it is
    clearly bluer than green and red; with --water-sample X,Y (any water colour, e.g.
    turbid estuaries) if its colour is close to a sample and its surroundings are smooth.
    Land-coloured blobs in the water (labels, border lines, boats, piers) are filled, map
    lines crossing the river can be bridged (--close-gaps), the banks are smoothed, and
    only the water joining --inlet and --outlet is kept (side waters behind narrow necks
    are dropped, see --neck-width).  Islands are counted as water: the cross-section spans
    the river from shore to shore.  A hand-made mask can be given instead (--water-mask).
    Inlet and outlet are image edges, or pixels X,Y where the river is cut (e.g. before
    a harbour or where an estuary opens into the sea).
2.  Middle of the river: first guess is the cheapest path from inlet to outlet through
    the water, a pixel costing 1 / (distance to the shore)^2, i.e. along the middle.
    Then, repeatedly, the cross-section line perpendicular to the middle line is cast at
    every station, its two shore points are found, and the station is moved to their
    midpoint.  Widths and offsets are smoothed along the river (median + Gaussian over
    --width-smoothing river widths) so that small bays and notches do not make the
    depth jump.  Stations whose cross-section leaves the image are cut off (the river
    ends with the first/last complete cross-section, perpendicular to the middle line).
3.  Bottom design: depth from width with downstream hydraulic geometry (Leopold &
    Maddock 1953), coefficients from the global regression of Moody & Troutman (2002,
    Earth Surf. Process. Landforms 27, 1251-1266) for ~ 1500 natural rivers
        w = 7.2 Q^0.50,   d = 0.27 Q^0.39      (w width, d mean depth [m], Q [m^3/s])
    =>  d = 0.27 (w / 7.2)^0.78  (times --depth-factor, e.g. for dredged channels, or
    calibrated with --max-depth to a known depth; note that the regression is for
    non-tidal rivers - estuary widths are set by the tide and need a calibration).
    The cross-section is the circular arc through the two shore points (at the water
    surface z = 0) and the bottom point below the middle; its maximum depth is chosen so
    that area / width equals the mean depth d.
4.  Mesh: the cross-section swept along the middle line (stations every
    --station-spacing pixels), --cells-across x --cells-depth cells per section
    (sigma layers: every column has the same number of layers).  The outermost columns end
    in the shore line and are prisms.  Patches: inlet, outlet, surface (flat, rigid lid,
    symmetryPlane) and bed (wall).
5.  Velocity 0/U (engineering profile): along the middle line, with the depth-averaged
    speed from Manning's law at uniform slope and roughness, U(y) ~ h(y)^(2/3), and the
    1/7-power vertical profile u = 8/7 U (height above bed / h)^(1/7) - zero at the bed,
    fastest at the surface.  Every section carries the same discharge Q (--discharge;
    default from the width with the regression above, Q = (w / 7.2)^2).
6.  Control outputs in the case directory: riverRecognition.png (image with middle line,
    shores and control sections, plus width and depth along the river), crossSections.png
    (--control-sections: mesh and velocity in the section plane, discharge check),
    riverGeometry.csv (all stations) and waterMask.png (white = water; can be edited and
    given back with --water-mask).
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass, field as dataclass_field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

# downstream hydraulic geometry, Moody & Troutman (2002):  w = a Q^b,  d = c Q^f
WIDTH_COEFFICIENT, WIDTH_EXPONENT = 7.2, 0.50
DEPTH_COEFFICIENT, DEPTH_EXPONENT = 0.27, 0.39
MANNING_DEPTH_EXPONENT = 2.0 / 3.0     # depth-averaged speed ~ h^(2/3)
VERTICAL_PROFILE_EXPONENT = 1.0 / 7.0  # u ~ (height above bed)^(1/7)

CENTRELINE_ITERATIONS = 4
SHORE_SEARCH_STEP = 0.25               # pixels
MAX_CURVATURE_USE = 0.9                # |curvature| * half width; above: sections overlap
DEFAULT_CONTROL_SECTIONS = (0.125, 0.375, 0.625, 0.875)
PREVIEW_DPI = 150
IMAGE_EDGES = ("left", "right", "top", "bottom")
THIN_LINE_CONTRAST = 0.06              # sample rule: brighter thin lines on water (map lines)
NECK_WIDTH_FRACTION = 0.2              # default --neck-width as a fraction of the river width


def log(message: str) -> None:
    print(f"riverRecognition: {message}", flush=True)


# --------------------------------------------------------------------------------------
# 1. Water recognition
# --------------------------------------------------------------------------------------

class RiverEnd:
    """Where the river model starts or ends: an image edge, or a pixel "X,Y" (column, row
    counted from the top left corner, as in image viewers) at which the river is cut."""

    def __init__(self, edge: Optional[str] = None,
                 pixel: Optional[Tuple[float, float]] = None):
        self.edge, self.pixel = edge, pixel

    @classmethod
    def parse(cls, text: str) -> "RiverEnd":
        text = text.strip()
        if text in IMAGE_EDGES:
            return cls(edge=text)
        try:
            x, y = (float(v) for v in text.split(","))
        except ValueError:
            raise argparse.ArgumentTypeError(
                f"'{text}' is neither an image edge ({', '.join(IMAGE_EDGES)}) nor a pixel X,Y")
        return cls(pixel=(x, y))

    def __str__(self) -> str:
        return self.edge if self.edge else f"pixel ({self.pixel[0]:g}, {self.pixel[1]:g})"

    def __eq__(self, other) -> bool:
        return isinstance(other, RiverEnd) and str(self) == str(other)

    def water_pixels(self, water: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """(rows, cols) of the water forming this end: the longest water run along the
        edge, or the water pixel nearest to the given pixel (empty if there is none)."""
        height, width = water.shape
        if self.edge:
            along = np.flatnonzero(RiverImage.edge_values(water, self.edge))
            if len(along) == 0:
                return along, along
            run = max(np.split(along, np.flatnonzero(np.diff(along) > 1) + 1), key=len)
            fixed = {"left": 0, "right": width - 1, "top": 0, "bottom": height - 1}[self.edge]
            other = np.full(len(run), fixed)
            return (run, other) if self.edge in ("left", "right") else (other, run)
        rows, cols = np.nonzero(water)
        if len(rows) == 0:
            return rows, cols
        column, row = self.pixel
        nearest = int(np.argmin((rows + 0.5 - row) ** 2 + (cols + 0.5 - column) ** 2))
        return rows[nearest:nearest + 1], cols[nearest:nearest + 1]


@dataclass
class RecognitionOptions:
    inlet: RiverEnd = dataclass_field(default_factory=lambda: RiverEnd("right"))
    outlet: RiverEnd = dataclass_field(default_factory=lambda: RiverEnd("left"))
    water_threshold: float = 0.06      # blue rule: min. (blue - green) of water pixels
    water_samples: Sequence[Tuple[float, float]] = ()   # sample rule: pixels (X, Y) in water
    color_tolerance: float = 0.08      # sample rule: max. RGB distance to a sample (0..1)
    texture_threshold: float = 0.03    # sample rule: max. local brightness std. deviation
    close_gaps: int = 0                # bridge map lines crossing the water [pixels]
    min_land_fraction: float = 0.01    # smaller land blobs (labels, piers) become water
    smoothing: float = 2.0             # Gaussian smoothing of the bank lines [pixels]
    neck_width: Optional[int] = None   # narrower connections to side waters are cut [pixels]
                                       # (None: NECK_WIDTH_FRACTION of the river width)
    keep_side_waters: bool = False     # keep lakes/harbours connected to the river
    mask_path: Optional[Path] = None   # user-supplied water mask (white = water)


class RiverImage:
    """Finds the river in an aerial image (or reads a user-drawn mask).

    Water detection, one of
      * blue rule (default; satellite/map images with blue-ish water): a pixel is water
        if it is clearly bluer than green and red;
      * sample rule (--water-sample X,Y; any water colour, e.g. turbid estuaries): a pixel
        is water if its colour is close to the colour at one of the sample pixels and its
        surroundings are smooth (water has little texture, fields and towns have much);
      * a hand-made mask (white = water).
    Map labels, dashed lines, boats and piers (small land-coloured blobs inside the water)
    are filled, the bank lines are smoothed, and only the water body joining the inlet
    and the outlet is kept.  Side waters (lakes, harbours) joined to the river by a
    channel narrower than `neck_width` pixels are removed unless keep_side_waters is set.
    Islands (land enclosed by the river) are filled as well: a swept cross-section spans
    the whole river from shore to shore.

    Plane coordinates (used from here on): x to the right, y upwards, in pixels; the
    pixel in row r, column c has its centre at (c + 0.5, height - r - 0.5).
    """

    def __init__(self, path: Path, options: RecognitionOptions, pixel_size: float):
        import matplotlib.image as mpimg
        if options.inlet == options.outlet:
            raise ValueError("inlet and outlet must be different")
        if not pixel_size > 0:
            raise ValueError("--pixel-size must be positive")
        self.path = Path(path)
        self.options = options
        self.pixel_size = float(pixel_size)
        if not self.path.is_file():
            raise FileNotFoundError(f"image {self.path} not found")
        self.rgb = self._as_float_rgb(mpimg.imread(self.path))
        height, width = self.rgb.shape[:2]
        for x, y in [e.pixel for e in (options.inlet, options.outlet) if e.pixel] \
                + list(options.water_samples):
            if not (0 <= x < width and 0 <= y < height):
                raise ValueError(f"pixel ({x:g}, {y:g}) lies outside the {width} x {height} "
                                 f"image")
        if options.mask_path is not None:
            water = self._read_mask(Path(options.mask_path), self.rgb.shape[:2])
        else:
            water = self._detect_water(self.rgb)
        self.mask = self._fill_islands(self._river(water))   # rows top to bottom
        for name, end in (("inlet", options.inlet), ("outlet", options.outlet)):
            if end.pixel:
                rows, cols = end.water_pixels(self.mask)
                snap = np.hypot(cols[0] + 0.5 - end.pixel[0], rows[0] + 0.5 - end.pixel[1])
                if snap > 2.0:
                    log(f"{name} pixel ({end.pixel[0]:g}, {end.pixel[1]:g}) is not in the "
                        f"river; using the nearest river pixel ({cols[0]}, {rows[0]})")
        log(f"{self.path.name}: {width} x {height} pixels of {self.pixel_size:g} m, "
            f"{int(self.mask.sum())} water pixels in the river "
            f"({100.0 * self.mask.mean():.0f} % of the image)")

    @property
    def shape(self) -> Tuple[int, int]:
        return self.mask.shape

    @property
    def extent(self) -> Tuple[float, float, float, float]:
        """(x0, x1, y0, y1) of the image in metres (y up, origin bottom left)."""
        height, width = self.mask.shape
        return 0.0, width * self.pixel_size, 0.0, height * self.pixel_size

    @staticmethod
    def _as_float_rgb(image: np.ndarray) -> np.ndarray:
        image = np.asarray(image)
        if image.ndim == 2:
            image = np.repeat(image[:, :, None], 3, axis=2)
        image = image[:, :, :3].astype(float)
        return image / 255.0 if image.max() > 1.0 else image

    def _read_mask(self, path: Path, shape: Tuple[int, int]) -> np.ndarray:
        import matplotlib.image as mpimg
        if not path.is_file():
            raise FileNotFoundError(f"water mask {path} not found")
        mask = self._as_float_rgb(mpimg.imread(path)).mean(axis=2) > 0.5
        if mask.shape != shape:
            raise ValueError(f"water mask {path.name} is {mask.shape[1]} x {mask.shape[0]} "
                             f"pixels, the image {shape[1]} x {shape[0]}")
        return mask

    def _detect_water(self, rgb: np.ndarray) -> np.ndarray:
        from scipy import ndimage
        opts = self.options
        smooth = ndimage.median_filter(rgb, size=(3, 3, 1))       # JPEG noise, thin lines
        if opts.water_samples:
            # colour after a 5 x 5 median (removes thin lines: dashed fairway, borders);
            # texture of the lightly filtered image (fields and towns stay textured), but
            # thin bright lines on the water are not counted as texture
            colour = ndimage.median_filter(rgb, size=(5, 5, 1))
            distance = np.full(rgb.shape[:2], np.inf)
            for x, y in opts.water_samples:
                r, c = int(y), int(x)
                patch = colour[max(r - 2, 0):r + 3, max(c - 2, 0):c + 3].reshape(-1, 3)
                reference = np.median(patch, axis=0)
                distance = np.minimum(distance, np.linalg.norm(colour - reference, axis=2))
            brightness = smooth.mean(axis=2)
            texture = np.sqrt(np.maximum(ndimage.uniform_filter(brightness ** 2, 5)
                                         - ndimage.uniform_filter(brightness, 5) ** 2, 0.0))
            thin_bright_line = ndimage.white_tophat(brightness, size=5) > THIN_LINE_CONTRAST
            water = (distance < opts.color_tolerance) \
                & ((texture < opts.texture_threshold) | thin_bright_line)
        else:
            red, green, blue = smooth[:, :, 0], smooth[:, :, 1], smooth[:, :, 2]
            water = (blue - green > opts.water_threshold) & (blue > red)
        if opts.close_gaps > 0:            # map lines (borders, fairway) crossing the river
            water = ndimage.binary_closing(water, iterations=opts.close_gaps, border_value=1)
        water = self._fill_small_land(water)                       # labels, boats, piers
        if opts.smoothing > 0:
            water = ndimage.gaussian_filter(water.astype(float), opts.smoothing) > 0.5
            water = self._fill_small_land(water)
        return water

    def _fill_small_land(self, water: np.ndarray) -> np.ndarray:
        from scipy import ndimage
        labels, _ = ndimage.label(~water)
        sizes = np.bincount(labels.ravel())
        small = sizes < self.options.min_land_fraction * water.size
        small[0] = False
        return water | small[labels]

    def _river(self, water: np.ndarray) -> np.ndarray:
        """The water joining inlet and outlet, without side waters (lakes, harbours) that
        hang on necks narrower than the neck width.

        The neck width is --neck-width, or automatically the largest width up to
        NECK_WIDTH_FRACTION of the typical river width that keeps inlet and outlet joined.
        """
        from scipy import ndimage
        opts = self.options
        if opts.keep_side_waters:
            radii = [0]
        elif opts.neck_width is not None:
            radii = [max(opts.neck_width // 2, 0)]
        else:
            largest = int(NECK_WIDTH_FRACTION * self._typical_width(water)) // 2
            radii = list(range(largest, -1, -1))             # widest cut that keeps joined
        for radius in radii:
            core = ndimage.binary_erosion(water, iterations=radius, border_value=1) \
                if radius else water
            labels, _ = ndimage.label(core)
            found = [self._labels_at(labels, core, end) for end in (opts.inlet, opts.outlet)]
            connecting = sorted(found[0] & found[1])
            if connecting:
                break
        else:
            hint = "--water-sample" if not opts.water_samples else \
                "--color-tolerance/--texture-threshold"
            neck = "" if opts.neck_width is None else ", a smaller --neck-width"
            raise ValueError(f"no water connects the inlet ({opts.inlet}) and the outlet "
                             f"({opts.outlet}); check them, try {hint}{neck} or use "
                             f"--water-mask")
        if len(radii) > 1 and radius > 0:
            log(f"side waters behind necks narrower than {2 * radius + 1} pixels are "
                f"dropped (--neck-width)")
        elif len(radii) > 1:
            log("no side waters dropped: the river itself has very narrow places "
                "(see --neck-width)")
        river = np.isin(labels, connecting)
        if radius:                                   # grow back to the banks, not into necks
            river = ndimage.binary_dilation(river, iterations=radius, mask=water)
            labels, _ = ndimage.label(river)
            sizes = np.bincount(labels.ravel())
            sizes[0] = 0
            river = labels == int(np.argmax(sizes))
        return river

    @staticmethod
    def _labels_at(labels: np.ndarray, water: np.ndarray, end: "RiverEnd") -> set:
        """Water bodies at a river end: all water along the edge, or the nearest water."""
        if end.edge:
            return set(np.unique(RiverImage.edge_values(labels, end.edge)).tolist()) - {0}
        rows, cols = end.water_pixels(water)
        return set(labels[rows, cols].tolist()) - {0}

    def _typical_width(self, water: np.ndarray) -> float:
        """Typical width of the water joining inlet and outlet: 4 x the mean distance to
        the shore (exact for a straight channel); 0 if they are not joined at all."""
        from scipy import ndimage
        labels, _ = ndimage.label(water)
        found = [self._labels_at(labels, water, end)
                 for end in (self.options.inlet, self.options.outlet)]
        joining = sorted(found[0] & found[1])
        if not joining:
            return 0.0
        body = np.isin(labels, joining)
        return 4.0 * float(ndimage.distance_transform_edt(body)[body].mean())

    def _fill_islands(self, river: np.ndarray) -> np.ndarray:
        from scipy import ndimage
        labels, count = ndimage.label(~river)
        border = np.unique(np.concatenate([labels[0], labels[-1], labels[:, 0],
                                           labels[:, -1]]))
        islands = np.setdiff1d(np.arange(1, count + 1), border)
        self.island_count = len(islands)
        if len(islands):
            area = int(np.isin(labels, islands).sum())
            log(f"{len(islands)} island(s) ({area} pixels) inside the river are counted as "
                f"water: the swept cross-section spans the river from shore to shore")
            river = river | np.isin(labels, islands)
        return river

    @staticmethod
    def edge_values(array: np.ndarray, edge: str) -> np.ndarray:
        """Pixels along an image edge (top/bottom run left to right, left/right top-down)."""
        return {"left": array[:, 0], "right": array[:, -1],
                "top": array[0, :], "bottom": array[-1, :]}[edge]

    def write_mask(self, path: Path) -> None:
        """The recognised river (white) - can be corrected by hand, see --water-mask."""
        import matplotlib.image as mpimg
        mpimg.imsave(path, self.mask.astype(float), cmap="gray", vmin=0.0, vmax=1.0)


# --------------------------------------------------------------------------------------
# 2. Middle of the river
# --------------------------------------------------------------------------------------

class RiverCentreline:
    """Middle line of the river, sampled at equally spaced stations (plane coordinates in
    pixels), with the unit tangent (flow direction), the unit normal (to the left bank)
    and the width of the cross-section perpendicular to the line at every station.

    width_measured  shore-to-shore length of the perpendicular cross-section line
    width           the same, smoothed along the river (used for the geometry)
    """

    def __init__(self, image: RiverImage, spacing: float, smoothing_widths: float):
        from scipy import ndimage
        if not spacing > 0 or not smoothing_widths >= 0:
            raise ValueError("--station-spacing must be positive, --width-smoothing >= 0")
        self.image = image
        self.spacing = float(spacing)
        self.smoothing_widths = float(smoothing_widths)
        # smooth water fraction: its 0.5 level is the shore line with sub-pixel accuracy
        self._water = ndimage.gaussian_filter(image.mask.astype(float), 0.7)
        path = self._medial_path()
        self.median_width = 2.0 * self._path_median_half_width
        points = self._smooth_keep_ends(self._resample(path),
                                        0.25 * self.median_width / self.spacing)
        for _ in range(CENTRELINE_ITERATIONS):
            points = self._recentre(points)
        tangent, normal = self._frame(points)
        left, right = self._shores(points, normal)
        run = self._longest_run(np.isfinite(left) & np.isfinite(right))
        if len(run) < 3:
            raise ValueError("no complete cross-section of the river inside the image")
        self.points, self.tangent, self.normal = points[run], tangent[run], normal[run]
        self.width_measured = left[run] + right[run]
        self.centre_offset = 0.5 * (left[run] - right[run])     # residual, should be ~0
        self.width = self._smooth(self.width_measured)
        steps = np.linalg.norm(np.diff(self.points, axis=0), axis=1)
        self.arc_length = np.concatenate([[0.0], np.cumsum(steps)])
        self._check_curvature()

    # ---- first guess: the path through the water farthest from the shores -------------
    def _medial_path(self) -> np.ndarray:
        """Cheapest 8-connected pixel path from the inlet to the outlet water, the cost of
        a pixel being 1 / (distance to the shore)^2; it runs along the middle of the river
        also where a river end is a point inside the image (plane coordinates)."""
        from scipy import ndimage
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import dijkstra
        mask = self.image.mask
        height, width = mask.shape
        distance = ndimage.distance_transform_edt(mask)
        index = np.full(mask.shape, -1, dtype=np.int64)
        index[mask] = np.arange(int(mask.sum()))
        r, c = np.nonzero(mask)
        cost = 1.0 / distance[r, c] ** 2
        rows, cols, weights = [], [], []
        for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
            r2, c2 = r + dr, c + dc
            ok = (r2 < height) & (c2 >= 0) & (c2 < width)
            ok[ok] = mask[r2[ok], c2[ok]]
            a, b = index[r[ok], c[ok]], index[r2[ok], c2[ok]]
            rows.append(a)
            cols.append(b)
            weights.append(np.hypot(dr, dc) * 0.5 * (cost[a] + cost[b]))
        graph = coo_matrix((np.concatenate(weights), (np.concatenate(rows),
                                                      np.concatenate(cols))),
                           shape=(len(r), len(r))).tocsr()
        opts = self.image.options
        sources = index[opts.inlet.water_pixels(mask)]
        targets = index[opts.outlet.water_pixels(mask)]
        total, predecessor, _ = dijkstra(graph, directed=False, indices=sources,
                                         min_only=True, return_predecessors=True)
        end = targets[int(np.argmin(total[targets]))]
        if not np.isfinite(total[end]):
            raise ValueError("the river does not connect inlet and outlet")
        path = [end]
        while predecessor[path[-1]] >= 0:
            path.append(predecessor[path[-1]])
        path = np.array(path[::-1])
        self._path_median_half_width = float(np.median(distance[r[path], c[path]]))
        return np.column_stack([c[path] + 0.5, height - r[path] - 0.5])

    # ---- refinement: midpoints of perpendicular cross-sections --------------------------
    def _recentre(self, points: np.ndarray) -> np.ndarray:
        _, normal = self._frame(points)
        left, right = self._shores(points, normal)
        valid = np.isfinite(left) & np.isfinite(right)
        run = self._longest_run(valid)
        if len(run) < 3:
            raise ValueError("no complete cross-section of the river inside the image")
        points, normal, left, right = points[run], normal[run], left[run], right[run]
        self.median_width = float(np.median(left + right))
        offset = self._smooth(0.5 * (left - right))       # bays and notches filtered out
        return self._resample(points + offset[:, None] * normal)

    def _shores(self, points: np.ndarray, normal: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Distances from the stations to the left (+normal) and right shore; NaN where the
        cross-section line leaves the image before reaching land."""
        return self._shore_distance(points, normal), self._shore_distance(points, -normal)

    def _shore_distance(self, points: np.ndarray, direction: np.ndarray) -> np.ndarray:
        from scipy import ndimage
        height, width = self.image.shape
        step = SHORE_SEARCH_STEP
        radius = np.arange(0.0, np.hypot(height, width), step)
        result = np.full(len(points), np.nan)
        for chunk in np.array_split(np.arange(len(points)), max(1, len(points) // 64)):
            p = points[chunk, None, :] + radius[None, :, None] * direction[chunk, None, :]
            value = ndimage.map_coordinates(self._water, [height - p[..., 1] - 0.5,
                                                          p[..., 0] - 0.5],
                                            order=1, mode="constant", cval=-1.0)
            dry = value < 0.5
            found = dry.any(axis=1)
            k = np.argmax(dry, axis=1)
            ok = found & (k > 0)
            k = np.maximum(k, 1)
            rows = np.arange(len(chunk))
            f0, f1 = value[rows, k - 1], value[rows, k]
            distance = radius[k - 1] + (f0 - 0.5) / np.maximum(f0 - f1, 1e-12) * step
            shore = points[chunk] + distance[:, None] * direction[chunk]
            ok &= ((shore[:, 0] > 1.0) & (shore[:, 0] < width - 1.0)
                   & (shore[:, 1] > 1.0) & (shore[:, 1] < height - 1.0))
            result[chunk[ok]] = distance[ok]
        return result

    # ---- helpers ----------------------------------------------------------------------
    def _smooth(self, values: np.ndarray) -> np.ndarray:
        """Median (removes bays/notches) then Gaussian along the river, over
        smoothing_widths river widths (for widths and middle-line offsets)."""
        from scipy import ndimage
        if self.smoothing_widths == 0:
            return values.copy()
        stations = self.smoothing_widths * getattr(self, "median_width", 0.0) / self.spacing
        if stations < 1:
            return values.copy()
        window = int(stations) | 1
        # mirrored ends: robust against outliers at the very end (e.g. a harbour entrance
        # where the last cross-section ends), unlike a point reflection through the end
        values = ndimage.median_filter(values, size=(window,) + (1,) * (values.ndim - 1),
                                       mode="mirror")
        return ndimage.gaussian_filter1d(values, 0.5 * stations, axis=0, mode="mirror")

    @staticmethod
    def _smooth_keep_ends(values: np.ndarray, sigma: float) -> np.ndarray:
        """Gaussian along the line; point reflection at the ends keeps them in place."""
        from scipy import ndimage
        if sigma <= 0 or len(values) < 3:
            return values
        pad = min(int(3 * sigma) + 1, len(values) - 1)
        padded = np.concatenate([2 * values[:1] - values[pad:0:-1], values,
                                 2 * values[-1:] - values[-2:-pad - 2:-1]])
        return ndimage.gaussian_filter1d(padded, sigma, axis=0, mode="nearest")[
            pad:pad + len(values)]

    def _resample(self, line: np.ndarray) -> np.ndarray:
        steps = np.linalg.norm(np.diff(line, axis=0), axis=1)
        s = np.concatenate([[0.0], np.cumsum(steps)])
        count = max(int(round(s[-1] / self.spacing)), 2) + 1
        target = np.linspace(0.0, s[-1], count)
        return np.column_stack([np.interp(target, s, line[:, 0]),
                                np.interp(target, s, line[:, 1])])

    @staticmethod
    def _frame(points: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        tangent = np.gradient(points, axis=0)
        tangent /= np.linalg.norm(tangent, axis=1, keepdims=True)
        return tangent, np.column_stack([-tangent[:, 1], tangent[:, 0]])

    @staticmethod
    def _longest_run(valid: np.ndarray) -> np.ndarray:
        indices = np.flatnonzero(valid)
        if len(indices) == 0:
            return indices
        runs = np.split(indices, np.flatnonzero(np.diff(indices) > 1) + 1)
        return max(runs, key=len)

    def _check_curvature(self) -> None:
        """Neighbouring cross-sections must not cross inside the river."""
        d1 = np.gradient(self.points, self.arc_length, axis=0)
        d2 = np.gradient(d1, self.arc_length, axis=0)
        curvature = (d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]) \
            / np.maximum(np.linalg.norm(d1, axis=1) ** 3, 1e-12)
        use = np.abs(curvature) * 0.5 * self.width
        if use.max() > MAX_CURVATURE_USE:
            worst = int(np.argmax(use))
            raise ValueError(f"the river bends too sharply for straight cross-sections: bend "
                             f"radius {1 / abs(curvature[worst]):.3g} pixels, half width "
                             f"{0.5 * self.width[worst]:.3g} pixels at ({self.points[worst, 0]:.0f}, "
                             f"{self.points[worst, 1]:.0f}) - neighbouring sections would "
                             f"overlap, a swept cross-section cannot fill such a bend")


# --------------------------------------------------------------------------------------
# 3. Bottom design: depth from width, circular cross-section
# --------------------------------------------------------------------------------------

class CircularSection:
    """Circular arc through the shores (+-W/2, 0) and the bottom point (0, -D)."""

    @staticmethod
    def radius(width, depth):
        return (0.25 * width ** 2 + depth ** 2) / (2.0 * depth)

    @classmethod
    def depth_at(cls, y, width, depth):
        """Water depth at the distance y from the middle."""
        radius = cls.radius(width, depth)
        return np.clip(np.sqrt(np.maximum(radius ** 2 - y ** 2, 0.0)) - (radius - depth),
                       0.0, None)

    @classmethod
    def area(cls, width, depth):
        radius = cls.radius(width, depth)
        half_angle = np.arccos(np.clip((radius - depth) / radius, -1.0, 1.0))
        return radius ** 2 * (half_angle - np.sin(half_angle) * np.cos(half_angle))

    @classmethod
    def max_depth_for_mean_depth(cls, width, mean_depth):
        """Maximum depth D of the arc whose area / width is the given mean depth."""
        width, mean_depth = np.broadcast_arrays(np.asarray(width, float),
                                                np.asarray(mean_depth, float))
        low, high = np.zeros(width.shape), 0.5 * width      # up to a half circle
        for _ in range(60):
            middle = 0.5 * (low + high)
            too_shallow = cls.area(width, np.maximum(middle, 1e-12)) / width < mean_depth
            low, high = np.where(too_shallow, middle, low), np.where(too_shallow, high, middle)
        return 0.5 * (low + high)


class BottomDesign:
    """Depth as a function of width (downstream hydraulic geometry, see module doc)."""

    def __init__(self, depth_factor: float = 1.0):
        if not depth_factor > 0:
            raise ValueError("--depth-factor must be positive")
        self.depth_factor = depth_factor
        self.depth_exponent = DEPTH_EXPONENT / WIDTH_EXPONENT
        self.depth_coefficient = depth_factor * DEPTH_COEFFICIENT \
            / WIDTH_COEFFICIENT ** self.depth_exponent

    def mean_depth(self, width):
        return self.depth_coefficient * np.asarray(width, float) ** self.depth_exponent

    def max_depth(self, width):
        return CircularSection.max_depth_for_mean_depth(width, self.mean_depth(width))

    @classmethod
    def calibrated(cls, max_depth: float, width: float) -> "BottomDesign":
        """Depth law whose maximum depth at the given width is max_depth."""
        if not max_depth < 0.5 * width:
            raise ValueError(f"--max-depth must be below half the median width "
                             f"({0.5 * width:.3g} m)")
        low, high = 1e-6, 1e6                    # the depth grows with the factor
        for _ in range(200):
            factor = np.sqrt(low * high)
            if float(cls(factor).max_depth(width)) < max_depth:
                low = factor
            else:
                high = factor
        design = cls(float(np.sqrt(low * high)))
        design.calibration = (max_depth, width)
        return design

    @staticmethod
    def typical_discharge(width: float) -> float:
        """Mean discharge of natural rivers of this width (same regression)."""
        return float((width / WIDTH_COEFFICIENT) ** (1.0 / WIDTH_EXPONENT))

    calibration: Optional[Tuple[float, float]] = None     # (max depth, width) if calibrated

    def describe(self) -> str:
        if self.calibration:
            depth, width = self.calibration
            return (f"mean depth d = {self.depth_coefficient:.4g} w^{self.depth_exponent:.2f} "
                    f"(exponent: Moody & Troutman 2002; calibrated to max depth {depth:g} m "
                    f"at width {width:,.0f} m), circular bottom")
        factor = f" x {self.depth_factor:.3g}" if self.depth_factor != 1.0 else ""
        return (f"mean depth d = {self.depth_coefficient:.4g} w^{self.depth_exponent:.2f} "
                f"(Moody & Troutman 2002{factor}), circular bottom")


# --------------------------------------------------------------------------------------
# 4. Mesh: the cross-section swept along the middle line
# --------------------------------------------------------------------------------------

class SweptRiverMesh:
    """Structured mesh of the swept circular cross-section (all lengths in metres).

    Stations i = 0..n-1 along the middle line, lateral node lines j = 0..nj (eta = -1..1,
    j = 0 on the right shore), layers k = 0..nk (zeta = 0 at the surface, 1 at the bed).
    Node (i, j, k) lies at  centre_i + eta_j W_i/2 normal_i + (0, 0, -zeta_k h_i(y)).
    All nodes of a shore line (j = 0 or nj) coincide, so the outermost cell columns are
    prisms.  Cell (i, j, k), i < n-1, has the index (i nj + j) nk + k.
    """

    PATCHES = (("inlet", "patch"), ("outlet", "patch"), ("surface", "symmetryPlane"),
               ("bed", "wall"))

    def __init__(self, centre: np.ndarray, tangent: np.ndarray, normal: np.ndarray,
                 width: np.ndarray, depth: np.ndarray, cells_across: int, cells_depth: int):
        if cells_across < 2 or cells_depth < 1:
            raise ValueError("--cells-across must be at least 2 and --cells-depth at least 1")
        self.centre, self.tangent, self.normal = centre, tangent, normal
        self.width, self.depth = width, depth
        self.n_stations = len(centre)
        self.nj, self.nk = int(cells_across), int(cells_depth)
        self.eta = np.linspace(-1.0, 1.0, self.nj + 1)
        self.zeta = np.linspace(0.0, 1.0, self.nk + 1)
        self.node = self._node_numbers()
        self.points = self._node_coordinates()
        self.n_cells = (self.n_stations - 1) * self.nj * self.nk
        self.cell_centres = self._cell_centres()
        self._build_faces()

    # ---- nodes and cells --------------------------------------------------------------
    def _node_numbers(self) -> np.ndarray:
        n, nj, nk = self.n_stations, self.nj, self.nk
        per_station = (nj - 1) * (nk + 1) + 2
        first = np.arange(n) * per_station
        node = np.empty((n, nj + 1, nk + 1), dtype=np.int64)
        node[:, 0, :] = first[:, None]
        node[:, nj, :] = first[:, None] + 1
        node[:, 1:nj, :] = first[:, None, None] + 2 + np.arange((nj - 1) * (nk + 1)).reshape(
            nj - 1, nk + 1)
        self.n_points = n * per_station
        return node

    def lateral_position(self, station_width: np.ndarray) -> np.ndarray:
        return self.eta[None, :] * 0.5 * station_width[:, None]

    def _node_coordinates(self) -> np.ndarray:
        y = self.lateral_position(self.width)                              # (n, nj+1)
        h = CircularSection.depth_at(y, self.width[:, None], self.depth[:, None])
        xy = self.centre[:, None, :] + y[:, :, None] * self.normal[:, None, :]
        z = -self.zeta[None, None, :] * h[:, :, None]                     # (n, nj+1, nk+1)
        coordinates = np.concatenate([np.broadcast_to(xy[:, :, None, :], z.shape + (2,)),
                                      z[..., None]], axis=3)
        points = np.zeros((self.n_points, 3))
        points[self.node.reshape(-1)] = coordinates.reshape(-1, 3)
        return points

    def cell_index(self, i, j, k):
        return (np.asarray(i) * self.nj + np.asarray(j)) * self.nk + np.asarray(k)

    def _cell_centres(self) -> np.ndarray:
        corners = [self.points[self.node[di:self.n_stations - 1 + di, dj:self.nj + dj,
                                         dk:self.nk + dk]]
                   for di in (0, 1) for dj in (0, 1) for dk in (0, 1)]
        return (sum(corners) / 8.0).reshape(-1, 3)

    # ---- faces --------------------------------------------------------------------------
    def station_face_nodes(self, i: int) -> np.ndarray:
        """(nj, nk, 4) nodes of the faces at station i, normal along +tangent (or -)."""
        node = self.node[i]
        return np.stack([node[:-1, :-1], node[1:, :-1], node[1:, 1:], node[:-1, 1:]], axis=2)

    def _build_faces(self) -> None:
        n, nj, nk = self.n_stations, self.nj, self.nk
        node, cell = self.node, self.cell_index
        ii, jj, kk = np.meshgrid(np.arange(n), np.arange(nj), np.arange(nk), indexing="ij")
        groups = []                     # (nodes (m,4), owner, neighbour or -1, patch or "")
        # faces at the stations (between slabs i-1 and i; inlet at 0, outlet at n-1)
        nodes = np.stack([node[ii, jj, kk], node[ii, jj + 1, kk], node[ii, jj + 1, kk + 1],
                          node[ii, jj, kk + 1]], axis=-1)
        for sel, owner, neighbour, patch in (
                (ii == 0, cell(ii, jj, kk), None, "inlet"),
                (ii == n - 1, cell(ii - 1, jj, kk), None, "outlet"),
                ((ii > 0) & (ii < n - 1), cell(ii - 1, jj, kk), cell(ii, jj, kk), "")):
            groups.append((nodes[sel], owner[sel], None if neighbour is None else neighbour[sel],
                           patch))
        # lateral faces between the columns j-1 and j
        ii, jj, kk = np.meshgrid(np.arange(n - 1), np.arange(1, nj), np.arange(nk), indexing="ij")
        nodes = np.stack([node[ii, jj, kk], node[ii + 1, jj, kk], node[ii + 1, jj, kk + 1],
                          node[ii, jj, kk + 1]], axis=-1)
        groups.append((nodes.reshape(-1, 4), cell(ii, jj - 1, kk).ravel(),
                       cell(ii, jj, kk).ravel(), ""))
        # level faces between the layers k-1 and k (surface at 0, bed at nk)
        ii, jj, kk = np.meshgrid(np.arange(n - 1), np.arange(nj), np.arange(nk + 1), indexing="ij")
        nodes = np.stack([node[ii, jj, kk], node[ii, jj + 1, kk], node[ii + 1, jj + 1, kk],
                          node[ii + 1, jj, kk]], axis=-1)
        for sel, owner, neighbour, patch in (
                (kk == 0, cell(ii, jj, kk), None, "surface"),
                (kk == nk, cell(ii, jj, kk - 1), None, "bed"),
                ((kk > 0) & (kk < nk), cell(ii, jj, kk - 1), cell(ii, jj, kk), "")):
            groups.append((nodes[sel], owner[sel], None if neighbour is None else neighbour[sel],
                           patch))

        internal = [(f, o, nb) for f, o, nb, p in groups if p == ""]
        faces = np.vstack([f for f, _, _ in internal])
        owner = np.concatenate([o for _, o, _ in internal])
        neighbour = np.concatenate([nb for _, _, nb in internal])
        order = np.lexsort((neighbour, owner))
        faces, owner, neighbour = faces[order], owner[order], neighbour[order]
        self.internal = (self._orient(faces, owner, self.cell_centres[neighbour]), owner,
                         neighbour)
        self.patches = []
        for name, patch_type in self.PATCHES:
            f = np.vstack([g[0] for g in groups if g[3] == name])
            o = np.concatenate([g[1] for g in groups if g[3] == name])
            order = np.argsort(o, kind="stable")
            f, o = f[order], o[order]
            self.patches.append((name, patch_type, self._orient(f, o, self._centres(f)), o))

    def _centres(self, faces: np.ndarray) -> np.ndarray:
        return self.points[faces].mean(axis=1)

    def area_vectors(self, faces: np.ndarray) -> np.ndarray:
        """Newell area vectors (repeated nodes of collapsed edges contribute nothing)."""
        p = self.points[faces]
        return 0.5 * np.cross(p, np.roll(p, -1, axis=1)).sum(axis=1)

    def _orient(self, faces: np.ndarray, owner: np.ndarray, towards: np.ndarray) -> np.ndarray:
        """Turn faces so that their normals point away from the owner cell."""
        direction = towards - self.cell_centres[owner]
        flip = np.einsum("ij,ij->i", self.area_vectors(faces), direction) < 0
        faces = faces.copy()
        faces[flip] = faces[flip, ::-1]
        return faces

    @staticmethod
    def compact(faces: np.ndarray) -> List[np.ndarray]:
        """Drop the repeated node of collapsed edges: quads at the shore become triangles."""
        keep = faces != np.roll(faces, 1, axis=1)
        return [f[k] for f, k in zip(faces, keep)]

    def check(self) -> Tuple[float, float]:
        """Smallest cell volume and largest |sum of outward area vectors| / area per cell."""
        n = self.n_cells
        closure, volume, area = np.zeros((n, 3)), np.zeros(n), np.zeros(n)
        blocks = [self.internal] + [(f, o, None) for _, _, f, o in self.patches]
        for faces, owner, neighbour in blocks:
            s = self.area_vectors(faces)
            flux = np.einsum("ij,ij->i", self._centres(faces), s) / 3.0
            np.add.at(closure, owner, s)
            np.add.at(volume, owner, flux)
            np.add.at(area, owner, np.linalg.norm(s, axis=1))
            if neighbour is not None:
                np.add.at(closure, neighbour, -s)
                np.add.at(volume, neighbour, -flux)
                np.add.at(area, neighbour, np.linalg.norm(s, axis=1))
        return float(volume.min()), float((np.linalg.norm(closure, axis=1) / area).max())


# --------------------------------------------------------------------------------------
# 5. Velocity: Manning depth-averaged speed with a 1/7-power vertical profile
# --------------------------------------------------------------------------------------

class ManningVelocity:
    """u = C_i h(y)^(2/3) 8/7 (1 - zeta)^(1/7) along the middle line, with C_i such that
    every slab i carries the discharge Q (see module doc)."""

    def __init__(self, mesh: SweptRiverMesh, discharge: float):
        if not discharge > 0:
            raise ValueError("--discharge must be positive")
        self.mesh = mesh
        self.discharge = discharge
        m = mesh
        width = 0.5 * (m.width[:-1] + m.width[1:])                     # slab mid-planes
        depth = 0.5 * (m.depth[:-1] + m.depth[1:])
        tangent = m.tangent[:-1] + m.tangent[1:]
        tangent /= np.linalg.norm(tangent, axis=1, keepdims=True)
        eta = 0.5 * (m.eta[:-1] + m.eta[1:])
        zeta = 0.5 * (m.zeta[:-1] + m.zeta[1:])
        local_depth = CircularSection.depth_at(eta[None, :] * 0.5 * width[:, None],
                                               width[:, None], depth[:, None])  # (ns, nj)
        shape = (local_depth[:, :, None] ** MANNING_DEPTH_EXPONENT
                 * (1.0 + VERTICAL_PROFILE_EXPONENT)
                 * (1.0 - zeta)[None, None, :] ** VERTICAL_PROFILE_EXPONENT)
        scale = discharge / (shape * self._section_cell_areas(width, depth)).sum(axis=(1, 2))
        self.speed = scale[:, None, None] * shape                              # (ns, nj, nk)
        self.cell_velocity = np.zeros((m.n_cells, 3))
        self.cell_velocity[:, :2] = (self.speed[..., None]
                                     * tangent[:, None, None, :]).reshape(-1, 2)
        self.mean_velocity = discharge / CircularSection.area(m.width, m.depth)
        self.boundary_values = {name: self._boundary_value(name) for name in ("inlet", "outlet")}

    def _section_cell_areas(self, width: np.ndarray, depth: np.ndarray) -> np.ndarray:
        """(ns, nj, nk) areas of the cells in the slab mid-plane cross-sections."""
        m = self.mesh
        y = m.eta[None, :] * 0.5 * width[:, None]
        z = -m.zeta[None, None, :] * CircularSection.depth_at(
            y, width[:, None], depth[:, None])[:, :, None]
        y = np.broadcast_to(y[:, :, None], z.shape)
        corners = [(y[:, :-1, :-1], z[:, :-1, :-1]), (y[:, 1:, :-1], z[:, 1:, :-1]),
                   (y[:, 1:, 1:], z[:, 1:, 1:]), (y[:, :-1, 1:], z[:, :-1, 1:])]
        twice = sum(a[0] * b[1] - b[0] * a[1] for a, b in zip(corners, corners[1:] + corners[:1]))
        return 0.5 * np.abs(twice)

    def station_discharge(self, i: int, velocity: np.ndarray) -> float:
        """Flux through station i in the flow direction for (nj, nk, 3) face velocities."""
        m = self.mesh
        s = m.area_vectors(m.station_face_nodes(i).reshape(-1, 4)).reshape(m.nj, m.nk, 3)
        if np.einsum("jki,i->", s, np.r_[m.tangent[i], 0.0]) < 0:
            s = -s
        return float(np.einsum("jki,jki->", s, velocity))

    def face_velocity(self, i: int) -> np.ndarray:
        """(nj, nk, 3) velocity on the faces of station i (mean of the adjacent cells)."""
        m, cells = self.mesh, self.cell_velocity.reshape(self.mesh.n_stations - 1,
                                                        self.mesh.nj, self.mesh.nk, 3)
        if i == 0:
            return cells[0]
        if i == m.n_stations - 1:
            return cells[-1]
        return 0.5 * (cells[i - 1] + cells[i])

    def _boundary_value(self, name: str) -> np.ndarray:
        """Inlet/outlet face values: adjacent cell values scaled to carry exactly Q."""
        m = self.mesh
        i = 0 if name == "inlet" else m.n_stations - 1
        velocity = self.face_velocity(i)
        velocity = velocity * self.discharge / self.station_discharge(i, velocity)
        _, _, _, owner = next(p for p in m.patches if p[0] == name)
        slab = 0 if name == "inlet" else m.n_stations - 2
        local = owner - m.cell_index(slab, 0, 0)                   # = j nk + k
        return velocity.reshape(-1, 3)[local]


# --------------------------------------------------------------------------------------
# 6. Writing the OpenFOAM case
# --------------------------------------------------------------------------------------

class FoamCaseWriter:
    """ascii polyMesh, 0/U and minimal system dictionaries."""

    def __init__(self, case_dir: Path):
        self.case_dir = Path(case_dir)

    def write(self, mesh: SweptRiverMesh, velocity: ManningVelocity) -> None:
        mesh_dir = self.case_dir / "constant" / "polyMesh"
        mesh_dir.mkdir(parents=True, exist_ok=True)
        (self.case_dir / "0").mkdir(exist_ok=True)
        (self.case_dir / "system").mkdir(exist_ok=True)
        internal_faces, owner, neighbour = mesh.internal
        faces = SweptRiverMesh.compact(np.vstack([internal_faces]
                                                 + [p[2] for p in mesh.patches]))
        owners = np.concatenate([owner] + [p[3] for p in mesh.patches])
        note = (f"note        \"nPoints:{mesh.n_points} nCells:{mesh.n_cells} "
                f"nFaces:{len(faces)} nInternalFaces:{len(neighbour)}\";")
        self._write(mesh_dir / "points", "vectorField", "points", self._vectors(mesh.points))
        self._write(mesh_dir / "faces", "faceList", "faces",
                    f"{len(faces)}\n(\n" + "\n".join(
                        f"{len(f)}({' '.join(map(str, f))})" for f in faces) + "\n)\n")
        self._write(mesh_dir / "owner", "labelList", "owner", self._labels(owners), note)
        self._write(mesh_dir / "neighbour", "labelList", "neighbour", self._labels(neighbour),
                    note)
        start, entries = len(neighbour), []
        for name, patch_type, patch_faces, _ in mesh.patches:
            group = f"        inGroups        List<word> 1({patch_type});\n" \
                if patch_type in ("wall", "symmetryPlane") else ""
            entries.append(f"    {name}\n    {{\n        type            {patch_type};\n{group}"
                           f"        nFaces          {len(patch_faces)};\n"
                           f"        startFace       {start};\n    }}")
            start += len(patch_faces)
        self._write(mesh_dir / "boundary", "polyBoundaryMesh", "boundary",
                    f"{len(entries)}\n(\n" + "\n".join(entries) + "\n)\n")
        self._write_velocity(velocity)
        self._write_system()

    def _write_velocity(self, velocity: ManningVelocity) -> None:
        patches = []
        for name, condition in (("inlet", "fixedValue"), ("outlet", "zeroGradient")):
            patches.append(f"    {name}\n    {{\n        type            {condition};\n"
                           f"        value           nonuniform List<vector> "
                           f"{self._vectors(velocity.boundary_values[name])};\n    }}")
        patches.append("    surface\n    {\n        type            symmetryPlane;\n    }")
        patches.append("    bed\n    {\n        type            noSlip;\n    }")
        body = ("// Manning depth-averaged speed, 1/7-power vertical profile, "
                f"Q = {velocity.discharge:.6g} m^3/s (riverRecognition.py)\n"
                "dimensions      [0 1 -1 0 0 0 0];\n\n"
                f"internalField   nonuniform List<vector> "
                f"{self._vectors(velocity.cell_velocity)};\n\n"
                "boundaryField\n{\n" + "\n".join(patches) + "\n}\n")
        self._write(self.case_dir / "0" / "U", "volVectorField", "U", body, location="\"0\"")

    def _write_system(self) -> None:
        """Minimal dictionaries so that OpenFOAM utilities (checkMesh, paraFoam) accept
        the case; a solver run needs its own settings and fields."""
        control = ("application     simpleFoam;\nstartFrom       startTime;\n"
                   "startTime       0;\nstopAt          endTime;\nendTime         1;\n"
                   "deltaT          1;\nwriteControl    timeStep;\nwriteInterval   1;\n"
                   "writeFormat     ascii;\nwritePrecision  8;\n")
        schemes = ("ddtSchemes      { default steadyState; }\n"
                   "gradSchemes     { default Gauss linear; }\n"
                   "divSchemes      { default none; }\n"
                   "laplacianSchemes { default Gauss linear corrected; }\n"
                   "interpolationSchemes { default linear; }\n"
                   "snGradSchemes   { default corrected; }\n")
        for name, body in (("controlDict", control), ("fvSchemes", schemes),
                           ("fvSolution", "solvers\n{\n}\n")):
            path = self.case_dir / "system" / name
            if not path.exists():                      # never overwrite user settings
                self._write(path, "dictionary", name, body, location="\"system\"")

    @staticmethod
    def _vectors(vectors: np.ndarray) -> str:
        lines = "\n".join(f"({x:.9g} {y:.9g} {z:.9g})" for x, y, z in vectors)
        return f"\n{len(vectors)}\n(\n{lines}\n)\n"

    @staticmethod
    def _labels(labels: np.ndarray) -> str:
        return f"{len(labels)}\n(\n" + "\n".join(map(str, labels.tolist())) + "\n)\n"

    @staticmethod
    def _write(path: Path, foam_class: str, obj: str, body: str, note: str = "",
               location: str = "\"constant/polyMesh\"") -> None:
        header = ("FoamFile\n{\n    version     2.0;\n    format      ascii;\n"
                  f"    class       {foam_class};\n    location    {location};\n"
                  f"    object      {obj};\n" + (f"    {note}\n" if note else "") + "}\n\n")
        path.write_text("/* written by riverRecognition.py from a river image */\n"
                        + header + body)


# --------------------------------------------------------------------------------------
# 7. The river model and its control outputs
# --------------------------------------------------------------------------------------

class RiverModel:
    """Middle line, bottom design, swept mesh and velocity in metres."""

    def __init__(self, image: RiverImage, centreline: RiverCentreline, design: BottomDesign,
                 discharge: Optional[float], cells_across: int, cells_depth: int):
        px = image.pixel_size
        self.image, self.centreline, self.design = image, centreline, design
        self.centre = centreline.points * px
        self.tangent, self.normal = centreline.tangent, centreline.normal
        self.distance = centreline.arc_length * px
        self.width = centreline.width * px
        self.width_measured = centreline.width_measured * px
        self.mean_depth = design.mean_depth(self.width)
        self.max_depth = design.max_depth(self.width)
        self.area = CircularSection.area(self.width, self.max_depth)
        self.discharge_is_default = discharge is None
        self.discharge = BottomDesign.typical_discharge(float(np.mean(self.width))) \
            if discharge is None else float(discharge)
        self.mesh = SweptRiverMesh(self.centre, self.tangent, self.normal, self.width,
                                   self.max_depth, cells_across, cells_depth)
        min_volume, closure = self.mesh.check()
        if not min_volume > 0 or closure > 1e-6:
            raise ValueError(f"invalid mesh (smallest cell volume {min_volume:.3g} m^3, cell "
                             f"closure {closure:.3g}); increase --width-smoothing")
        self.velocity = ManningVelocity(self.mesh, self.discharge)

    def summary(self) -> List[str]:
        v = self.velocity
        source = "hydraulic-geometry default" if self.discharge_is_default else "--discharge"
        return [
            f"middle line {self.distance[-1]:.4g} m long, {len(self.centre)} stations "
            f"{self.distance[1]:.3g} m apart",
            f"width {self.width.min():.4g}..{self.width.max():.4g} m (measured "
            f"{self.width_measured.min():.4g}..{self.width_measured.max():.4g} m)",
            f"bottom: {self.design.describe()}: max depth {self.max_depth.min():.3g}.."
            f"{self.max_depth.max():.3g} m, mean depth {self.mean_depth.min():.3g}.."
            f"{self.mean_depth.max():.3g} m",
            f"discharge Q = {self.discharge:.4g} m^3/s ({source}), mean velocity "
            f"{v.mean_velocity.min():.3g}..{v.mean_velocity.max():.3g} m/s, max "
            f"{v.speed.max():.3g} m/s",
            f"mesh: {self.mesh.n_cells} cells ({len(self.centre) - 1} x {self.mesh.nj} x "
            f"{self.mesh.nk}), {self.mesh.n_points} points",
        ]


class ControlOutputs:
    """riverRecognition.png, crossSections.png and riverGeometry.csv."""

    LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"

    def __init__(self, model: RiverModel, control_fractions: Sequence[float]):
        if not control_fractions or any(not 0.0 <= f <= 1.0 for f in control_fractions):
            raise ValueError("--control-sections are fractions of the river length in [0, 1]")
        self.model = model
        n = len(model.centre)
        self.stations = [int(np.clip(round(f * (n - 1)), 1, n - 2)) for f in control_fractions]

    def write(self, case_dir: Path) -> None:
        import matplotlib
        matplotlib.use("Agg")
        self._write_csv(case_dir / "riverGeometry.csv")
        self._plan_and_profile(case_dir / "riverRecognition.png")
        self._cross_sections(case_dir / "crossSections.png")

    def _write_csv(self, path: Path) -> None:
        m = self.model
        columns = np.column_stack([np.arange(len(m.centre)), m.distance, m.centre, m.tangent,
                                   m.width_measured, m.width, m.mean_depth, m.max_depth, m.area,
                                   m.velocity.mean_velocity])
        header = ("station,distance_m,x_m,y_m,tangent_x,tangent_y,width_measured_m,width_m,"
                  "mean_depth_m,max_depth_m,area_m2,mean_velocity_m_s")
        np.savetxt(path, columns, delimiter=",", header=header, comments="",
                   fmt=["%d"] + ["%.6g"] * (columns.shape[1] - 1))

    def _plan_and_profile(self, path: Path) -> None:
        import matplotlib.pyplot as plt
        from matplotlib.collections import LineCollection
        m, image = self.model, self.model.image
        x0, x1, y0, y1 = image.extent
        fig = plt.figure(figsize=(11.0, 11.0 * (y1 - y0) / (x1 - x0) + 3.6))
        plan_height = 11.0 * (y1 - y0) / (x1 - x0) * 0.86
        total = fig.get_figheight()
        plan = fig.add_axes([0.07, 1 - (plan_height + 0.45) / total, 0.86, plan_height / total])
        profile = fig.add_axes([0.07, 0.55 / total, 0.86, 2.3 / total])

        plan.imshow(image.rgb, extent=image.extent, origin="upper")
        half = 0.5 * m.width[:, None]
        left, right = m.centre + half * m.normal, m.centre - half * m.normal
        plan.plot(*left.T, color="black", lw=1.3, label="shores (swept section)")
        plan.plot(*right.T, color="black", lw=1.3)
        plan.plot(*m.centre.T, color="yellow", lw=1.2, ls="--", label="middle line")
        for i, color, label in ((0, "#d62728", "inlet"), (len(m.centre) - 1, "#1f77b4", "outlet")):
            plan.plot([left[i, 0], right[i, 0]], [left[i, 1], right[i, 1]], color=color, lw=2.5,
                      label=label)
        px, height = image.pixel_size, image.shape[0]
        to_plane = lambda x, y: ((x) * px, (height - y) * px)
        samples = image.options.water_samples
        if samples:
            plan.plot(*zip(*[to_plane(x, y) for x, y in samples]), "o", mfc="none",
                      mec="orange", mew=2, ms=9, label="water samples")
        for end, color in ((image.options.inlet, "#d62728"), (image.options.outlet, "#1f77b4")):
            if end.pixel:
                plan.plot(*to_plane(*end.pixel), "x", color=color, mew=2.5, ms=10)
        sections = [[left[i], right[i]] for i in self.stations]
        plan.add_collection(LineCollection(sections, colors="white", linewidths=2.0,
                                           label="control sections"))
        for letter, i in zip(self.LETTERS, self.stations):
            plan.annotate(letter, left[i] + 0.03 * (y1 - y0) * m.normal[i], color="white",
                          fontsize=11, fontweight="bold", ha="center", va="center")
        pad = 0.01 * (x1 - x0)
        plan.set_xlim(x0 - pad, x1 + pad)
        plan.set_ylim(y0 - pad, y1 + pad)
        plan.set_xlabel("x [m]")
        plan.set_ylabel("y [m]")
        plan.legend(loc="upper right", fontsize=8, framealpha=0.85)
        plan.set_title(f"{image.path.name}: middle line and swept river "
                       f"({image.pixel_size:g} m/pixel)", fontsize=10)

        profile.plot(m.distance, m.width_measured, color="0.6", lw=0.8, label="width, measured")
        profile.plot(m.distance, m.width, color="black", lw=1.5, label="width, smoothed (used)")
        profile.set_xlabel("distance along the middle line from the inlet [m]")
        profile.set_ylabel("width [m]")
        profile.set_xlim(m.distance[0], m.distance[-1])
        depth_axis = profile.twinx()
        depth_axis.plot(m.distance, m.max_depth, color="#1f77b4", lw=1.5, label="max depth")
        depth_axis.plot(m.distance, m.mean_depth, color="#1f77b4", lw=1.0, ls="--",
                        label="mean depth")
        depth_axis.set_ylabel("depth [m]", color="#1f77b4")
        depth_axis.set_ylim(0, 1.15 * m.max_depth.max())
        profile.set_ylim(0, 1.15 * m.width_measured.max())
        for letter, i in zip(self.LETTERS, self.stations):
            profile.axvline(m.distance[i], color="0.8", lw=0.8, zorder=0)
            profile.text(m.distance[i], 1.1 * m.width_measured.max(), letter, ha="center",
                         va="top", fontsize=9)
        lines = profile.get_legend_handles_labels()[0] + depth_axis.get_legend_handles_labels()[0]
        profile.legend(lines, [l.get_label() for l in lines], loc="lower left", fontsize=8,
                       ncol=4)
        profile.set_title(f"bottom design: {m.design.describe()}", fontsize=9)
        fig.savefig(path, dpi=PREVIEW_DPI)
        plt.close(fig)
        log(f"written {path}")

    def _cross_sections(self, path: Path) -> None:
        import matplotlib.pyplot as plt
        from matplotlib.collections import PolyCollection
        m, mesh, velocity = self.model, self.model.mesh, self.model.velocity
        rows = len(self.stations)
        fig, axes = plt.subplots(rows, 1, figsize=(11.0, 2.35 * rows + 0.9), squeeze=False)
        fig.subplots_adjust(left=0.08, right=0.88, top=1 - 0.55 / fig.get_figheight(),
                            bottom=0.5 / fig.get_figheight(), hspace=0.75)
        speeds = [np.linalg.norm(velocity.face_velocity(i), axis=2) for i in self.stations]
        vmax = max(float(s.max()) for s in speeds)
        collection = None
        for ax, letter, i, speed in zip(axes[:, 0], self.LETTERS, self.stations, speeds):
            nodes = mesh.station_face_nodes(i).reshape(-1, 4)
            p = mesh.points[nodes]
            across = -np.einsum("fcj,j->fc", p[:, :, :2] - m.centre[i], m.normal[i])
            polygons = np.stack([across, p[:, :, 2]], axis=2)       # looking downstream
            collection = PolyCollection(polygons, array=speed.reshape(-1), cmap="viridis",
                                        clim=(0.0, vmax), edgecolors="0.2", linewidths=0.25)
            ax.add_collection(collection)
            y = np.linspace(-0.5, 0.5, 400) * m.width[i]
            ax.plot(y, -CircularSection.depth_at(y, m.width[i], m.max_depth[i]), color="black",
                    lw=1.0)
            ax.axhline(0.0, color="#1f77b4", lw=1.0)
            flux = velocity.station_discharge(i, velocity.face_velocity(i))
            ax.set_title(
                f"{letter}: {m.distance[i]:,.0f} m from the inlet, at ({m.centre[i, 0]:,.0f}, "
                f"{m.centre[i, 1]:,.0f}) m  -  W = {m.width[i]:,.1f} m, D = "
                f"{m.max_depth[i]:.2f} m, A = {m.area[i]:,.0f} m\u00b2, mean u = "
                f"{m.velocity.mean_velocity[i]:.2f} m/s, Q = {flux:,.4g} m\u00b3/s "
                f"(target {m.discharge:,.4g})", fontsize=8)
            ax.set_xlim(-0.52 * m.width[i], 0.52 * m.width[i])
            ax.set_ylim(-1.08 * m.max_depth[i], 0.06 * m.max_depth[i])
            ax.set_ylabel("z [m]")
            box = ax.get_position()
            exaggeration = (1.04 * m.width[i] / (box.width * fig.get_figwidth())) / (
                1.14 * m.max_depth[i] / (box.height * fig.get_figheight()))
            ax.text(0.995, 0.04, f"vertical exaggeration x{exaggeration:.0f}",
                    transform=ax.transAxes, ha="right", va="bottom", fontsize=7.5)
        axes[-1, 0].set_xlabel("distance from the middle [m]  (looking downstream: left bank "
                               "on the left)")
        cax = fig.add_axes([0.9, axes[-1, 0].get_position().y0, 0.018,
                            axes[0, 0].get_position().y1 - axes[-1, 0].get_position().y0])
        fig.colorbar(collection, cax=cax).set_label("|U| [m/s]")
        fig.suptitle(f"control cross-sections: {mesh.nj} x {mesh.nk} cells, Manning "
                     f"h^(2/3) across, 1/7-power profile over depth", fontsize=10)
        fig.savefig(path, dpi=PREVIEW_DPI)
        plt.close(fig)
        log(f"written {path}")


# --------------------------------------------------------------------------------------
# Command line
# --------------------------------------------------------------------------------------

def parse_pixel(text: str) -> Tuple[float, float]:
    try:
        x, y = (float(v) for v in text.split(","))
    except ValueError:
        raise argparse.ArgumentTypeError(f"'{text}' is not a pixel X,Y")
    return x, y


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Recognise a river in an aerial image and write a 3D OpenFOAM case: the "
                    "circular cross-section (through both shores and the bottom point, depth "
                    "from width by hydraulic geometry) swept along the middle line, with a "
                    "Manning / 1/7-power-law velocity field as 0/U.")
    parser.add_argument("image", help="aerial/satellite image of the river (PNG, JPG)")
    parser.add_argument("--pixel-size", type=float, required=True, metavar="M",
                        help="image scale: metres per pixel (required)")
    parser.add_argument("--case", help="case directory to write (default: <image>_case)")
    parser.add_argument("--inlet", type=RiverEnd.parse, default=RiverEnd("right"),
                        metavar="EDGE|X,Y",
                        help="where the water enters: image edge (left, right, top, bottom) "
                             "or the pixel X,Y in the river where the model starts "
                             "(default: right)")
    parser.add_argument("--outlet", type=RiverEnd.parse, default=RiverEnd("left"),
                        metavar="EDGE|X,Y",
                        help="where the water leaves: image edge or pixel X,Y (default: left)")
    flow = parser.add_argument_group("bottom and flow")
    flow.add_argument("--discharge", type=float, metavar="Q",
                      help="discharge [m^3/s] (default: typical value for the mean width, "
                           "Q = (w / 7.2)^2)")
    depth = flow.add_mutually_exclusive_group()
    depth.add_argument("--depth-factor", type=float, default=1.0, metavar="F",
                       help="multiplies the statistical depth, e.g. for dredged waterways "
                            "(default: 1)")
    depth.add_argument("--max-depth", type=float, metavar="D",
                       help="calibrate the depth law to a known depth: D [m] is the maximum "
                            "depth of a cross-section of median width (the exponent 0.78 "
                            "is kept)")
    mesh = parser.add_argument_group("middle line and mesh")
    mesh.add_argument("--station-spacing", type=float, default=2.0, metavar="PIXELS",
                      help="distance of the cross-sections along the river (default: 2)")
    mesh.add_argument("--width-smoothing", type=float, default=1.0, metavar="WIDTHS",
                      help="smoothing length of width and middle line in river widths "
                           "(default: 1; 0 = none)")
    mesh.add_argument("--cells-across", type=int, default=40, help="default: 40")
    mesh.add_argument("--cells-depth", type=int, default=12, help="default: 12")
    mesh.add_argument("--control-sections", type=float, nargs="+",
                      default=list(DEFAULT_CONTROL_SECTIONS), metavar="FRACTION",
                      help="positions of the control cross-sections as fractions of the river "
                           "length (default: 0.125 0.375 0.625 0.875)")
    recognition = parser.add_argument_group("water recognition")
    recognition.add_argument("--water-threshold", type=float, default=0.06,
                             help="blue rule: a pixel is water if blue - green exceeds this "
                                  "(0..1, default 0.06)")
    recognition.add_argument("--water-sample", type=parse_pixel, action="append",
                             metavar="X,Y",
                             help="pixel in the river: water is recognised by its colour "
                                  "instead of the blue rule (repeatable, e.g. for water of "
                                  "different colours)")
    recognition.add_argument("--color-tolerance", type=float, default=0.08,
                             help="sample rule: max. RGB distance to a sample colour "
                                  "(0..1, default 0.08)")
    recognition.add_argument("--texture-threshold", type=float, default=0.03,
                             help="sample rule: max. local brightness standard deviation "
                                  "(0..1, default 0.03)")
    recognition.add_argument("--close-gaps", type=int, default=0, metavar="PIXELS",
                             help="bridge gaps up to about twice this width in the detected "
                                  "water, e.g. map border lines crossing the river (default: 0)")
    recognition.add_argument("--neck-width", type=int, metavar="PIXELS",
                             help="side waters joined by narrower channels are dropped "
                                  "(default: 20 %% of the typical river width)")
    recognition.add_argument("--keep-side-waters", action="store_true",
                             help="keep lakes/harbours connected to the river")
    recognition.add_argument("--water-mask", metavar="PNG",
                             help="own water mask instead of automatic detection (white = "
                                  "water, same size as the image)")
    return parser


def check_arguments(parser: argparse.ArgumentParser, opts: argparse.Namespace) -> None:
    """Reject invalid values before the (slow) image processing starts."""
    problems = []
    if not opts.pixel_size > 0:
        problems.append("--pixel-size must be positive")
    if opts.discharge is not None and not opts.discharge > 0:
        problems.append("--discharge must be positive")
    if not opts.depth_factor > 0:
        problems.append("--depth-factor must be positive")
    if opts.max_depth is not None and not opts.max_depth > 0:
        problems.append("--max-depth must be positive")
    if not opts.station_spacing > 0 or not opts.width_smoothing >= 0:
        problems.append("--station-spacing must be positive, --width-smoothing >= 0")
    if opts.cells_across < 2 or opts.cells_depth < 1:
        problems.append("--cells-across must be at least 2 and --cells-depth at least 1")
    if any(not 0.0 <= f <= 1.0 for f in opts.control_sections):
        problems.append("--control-sections are fractions of the river length in [0, 1]")
    if opts.inlet == opts.outlet:
        problems.append("--inlet and --outlet must be different")
    if opts.close_gaps < 0:
        problems.append("--close-gaps must not be negative")
    if problems:
        parser.error("; ".join(problems))


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_argument_parser()
    opts = parser.parse_args(argv)
    check_arguments(parser, opts)
    image_path = Path(opts.image)
    case_dir = Path(opts.case) if opts.case else image_path.with_name(image_path.stem + "_case")
    try:
        image = RiverImage(image_path, RecognitionOptions(
            inlet=opts.inlet, outlet=opts.outlet, water_threshold=opts.water_threshold,
            water_samples=opts.water_sample or (), color_tolerance=opts.color_tolerance,
            texture_threshold=opts.texture_threshold, close_gaps=opts.close_gaps,
            neck_width=opts.neck_width, keep_side_waters=opts.keep_side_waters,
            mask_path=Path(opts.water_mask) if opts.water_mask else None), opts.pixel_size)
        centreline = RiverCentreline(image, opts.station_spacing, opts.width_smoothing)
        design = BottomDesign(opts.depth_factor)
        if opts.max_depth is not None:
            design = BottomDesign.calibrated(opts.max_depth, float(np.median(
                centreline.width * image.pixel_size)))
        model = RiverModel(image, centreline, design, opts.discharge, opts.cells_across,
                           opts.cells_depth)
        controls = ControlOutputs(model, opts.control_sections)
        for line in model.summary():
            log(line)
        case_dir.mkdir(parents=True, exist_ok=True)
        FoamCaseWriter(case_dir).write(model.mesh, model.velocity)
        image.write_mask(case_dir / "waterMask.png")
        controls.write(case_dir)
    except (FileNotFoundError, ValueError, OSError) as error:
        log(f"error: {error}")
        return 1
    log(f"case written to {case_dir}; check e.g. with  plotStreamlines.py --case {case_dir} "
        f"--normal 0 0 1 --origin 0 0 {safe_cut_depth(model):.6g}")
    return 0


def safe_cut_depth(model: RiverModel) -> float:
    """Depth of a horizontal test plane that cuts the whole river (between 10 % and 60 % of
    the smallest maximum depth) as far as possible from every mesh node: the middle of the
    widest gap between node depths.  Cuts very close to nodes give degenerate slivers that
    slicing tools may not handle - with ~10^5 nodes the node depths are spread densely."""
    depth = float(model.max_depth.min())
    levels = np.unique(model.mesh.points[:, 2])
    levels = levels[(levels <= -0.1 * depth) & (levels >= -0.6 * depth)]
    if len(levels) < 2:
        return -0.25 * depth
    gaps = np.diff(levels)
    widest = int(np.argmax(gaps))
    return float(0.5 * (levels[widest] + levels[widest + 1]))


if __name__ == "__main__":
    sys.exit(main())
