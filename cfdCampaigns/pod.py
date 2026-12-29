#!/usr/bin/env python3
"""
USAGE
  python cfdCampaigns/pod.py [--campaign_name DIR] [--surrogate_npz FILE] [--refit]

REQUIREMENTS
  Parse 16 named OpenFOAM campaign cases, fit or load a POD-RBF surrogate,
  evaluate leave-one-case and leave-one-bearing-out errors, and write a
  surrogate-quality PNG alongside the script.
"""

import argparse
import re
import os
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import RBFInterpolator

CASE_PATTERN = re.compile(r"^(?P<idx>\d+)_bt_(?P<beta>\d+)_U_(?P<u>[\d.]+)$")


def _is_pos_float(s: str) -> bool:
    try:
        return float(s) > 0
    except ValueError:
        return False

def find_latest_time_dir(case_dir: Path) -> Path:
    """Return the highest numeric OpenFOAM time directory containing U or U.gz."""
    search_roots = [case_dir]
    proc0 = case_dir / "processor0"
    if not any((case_dir / d).is_dir() for d in os.listdir(case_dir) if _is_pos_float(d)) and proc0.is_dir():
        search_roots = [proc0]

    best_t, best_dir = None, None
    for root in search_roots:
        for p in root.iterdir():
            if not p.is_dir():
                continue
            try:
                t_val = float(p.name)
            except ValueError:
                continue
            if t_val > 0 and ((p / "U").is_file() or (p / "U.gz").is_file()):
                if best_t is None or t_val > best_t:
                    best_t, best_dir = t_val, p

    if best_dir is None:
        raise FileNotFoundError(f"No solved time directory with 'U' or 'U.gz' found in {case_dir}")
    return best_dir

def read_openfoam_u_internal(u_file: Path) -> np.ndarray:
    """Parse an ASCII OpenFOAM volVectorField 'U' internalField into shape (n_cells, 3)."""
    text = u_file.read_text(errors="replace")

    # Case 1: nonuniform List<vector>
    m_nonuni = re.search(
        r"internalField\s+nonuniform\s+List<vector>\s+(\d+)\s*\((.*?)\)\s*;",
        text,
        flags=re.DOTALL,
    )
    if m_nonuni:
        n_cells = int(m_nonuni.group(1))
        vec_strs = re.findall(
            r"\(\s*([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)\s+"
            r"([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)\s+"
            r"([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)\s*\)",
            m_nonuni.group(2),
        )
        u = np.asarray(vec_strs, dtype=np.float64)
        if u.shape != (n_cells, 3):
            raise ValueError(f"{u_file}: expected {n_cells} vectors, parsed {len(u)}")
        return u

    raise ValueError(f"{u_file}: expected ASCII 'internalField nonuniform List<vector>'. "
                     f"If binary/compressed, run 'foamFormatConvert' or sample to ASCII first.")


def parse_campaign_cases(campaign_dir: Path, expected_n_fluid: int | None = None):
    """Load 0001_bt_0_U_3 ... 0016_bt_315_U_9 directly from each case's latest time/U."""
    records = []
    for p in sorted(campaign_dir.iterdir()):
        if not p.is_dir():
            continue
        m = CASE_PATTERN.match(p.name)
        if not m:
            continue
        records.append((
            int(m.group("idx")),
            float(m.group("beta")),
            float(m.group("u")),
            p,
        ))

    records.sort(key=lambda r: r[0])
    if len(records) != 16:
        raise ValueError(f"Expected 16 campaign cases, found {len(records)} in {campaign_dir}")

    betas = np.array([r[1] for r in records], dtype=np.float64)
    speeds = np.array([r[2] for r in records], dtype=np.float64)
    names = [r[3].name for r in records]

    snapshots = []
    for _, _, _, case_dir in records:
        t_dir = find_latest_time_dir(case_dir)
        u_fluid = read_openfoam_u_internal(t_dir / "U")
        if expected_n_fluid is not None and u_fluid.shape[0] != expected_n_fluid:
            raise ValueError(
                f"{case_dir.name} ({t_dir.name}/U): cell count {u_fluid.shape[0]} != {expected_n_fluid}"
            )
        snapshots.append(u_fluid.reshape(-1))

    # Guard against cell-count drift across the 16 cases
    n_dof = {s.shape[0] for s in snapshots}
    if len(n_dof) != 1:
        raise ValueError(f"Inconsistent cell counts across cases: {sorted(n_dof)}")

    X = np.vstack(snapshots)  # (16, 3 * n_cells)
    return names, betas, speeds, X

def make_features(beta_deg: np.ndarray, u_mag: np.ndarray) -> np.ndarray:
    rad = np.deg2rad(beta_deg)
    return np.column_stack([np.cos(rad), np.sin(rad), u_mag])


class PodRbfSurrogate:
    def __init__(self, r_modes: int = 10, kernel: str = "thin_plate_spline", smoothing: float = 1e-2):
        self.r_modes = r_modes
        self.kernel = kernel
        self.smoothing = smoothing

    def fit(self, betas: np.ndarray, speeds: np.ndarray, X: np.ndarray):
        self.mean_ = X.mean(axis=0)
        centered = X - self.mean_
        _, self.svals_, vt = np.linalg.svd(centered, full_matrices=False)
        r = min(self.r_modes, vt.shape[0], X.shape[0] - 1)
        self.basis_ = vt[:r]  # (r, D)
        coeffs = centered @ self.basis_.T
        feats = make_features(betas, speeds)
        self.rbf_ = RBFInterpolator(feats, coeffs, kernel=self.kernel, smoothing=self.smoothing)
        return self

    def predict(self, q_betas, q_speeds) -> np.ndarray:
        q_betas = np.asarray(q_betas, dtype=np.float64)
        q_speeds = np.asarray(q_speeds, dtype=np.float64)
        out = np.zeros((len(q_betas), self.mean_.shape[0]), dtype=np.float64)

        active = q_speeds > 1e-12
        if np.any(active):
            q_feats = make_features(q_betas[active], q_speeds[active])
            out[active] = self.mean_ + self.rbf_(q_feats) @ self.basis_
        return out

    @classmethod
    def from_npz(cls, npz_path: Path, expected_dof: int | None = None):
        data = np.load(npz_path, allow_pickle=False)
        mean = data["mean"].astype(np.float64)
        basis = data["basis"].astype(np.float64)
        svals = data["svals"].astype(np.float64)
        centers = data["rbf_centers"].astype(np.float64)
        weights = data["rbf_weights"].astype(np.float64)
        kernel = str(data["kernel"][0]) if "kernel" in data else "thin_plate_spline"
        smoothing = float(data["smoothing"][0]) if "smoothing" in data else 1e-2

        if expected_dof is not None and mean.shape[0] != expected_dof:
            raise ValueError(f"DOF mismatch: {mean.shape[0]} != {expected_dof}")

        obj = cls(r_modes=basis.shape[0], kernel=kernel, smoothing=smoothing)
        obj.mean_ = mean
        obj.basis_ = basis
        obj.svals_ = svals

        rbf = RBFInterpolator(
            centers,
            np.zeros((centers.shape[0], basis.shape[0]), dtype=np.float64),
            kernel=kernel,
            smoothing=smoothing,
        )
        rbf._coeffs = weights
        obj.rbf_ = rbf
        return obj

def load_or_fit_surrogate(
    npz_path: Path,
    betas: np.ndarray,
    speeds: np.ndarray,
    X: np.ndarray,
    r_modes: int = 10,
    kernel: str = "thin_plate_spline",
    smoothing: float = 1e-2,
    force_refit: bool = False,
):
    if not force_refit and npz_path.is_file():
        try:
            model = PodRbfSurrogate.from_npz(npz_path, expected_dof=X.shape[1])
            if model.basis_.shape[0] == min(r_modes, X.shape[0] - 1) and model.kernel == kernel:
                print(f"Loaded surrogate from {npz_path}")
                return model, True
            print("Cached surrogate parameters differ; refitting...")
        except Exception as exc:
            print(f"Could not load {npz_path} ({exc}); refitting...")

    model = PodRbfSurrogate(r_modes=r_modes, kernel=kernel, smoothing=smoothing).fit(betas, speeds, X)
    return model, False

def field_metrics(y_true: np.ndarray, y_pred: np.ndarray):
    err = y_pred - y_true
    rel_l2 = np.linalg.norm(err, axis=1) / np.maximum(np.linalg.norm(y_true, axis=1), 1e-12)
    rmse = np.sqrt(np.mean(err ** 2, axis=1))

    # Vector cosine similarity over 3D velocity triplets
    t3 = y_true.reshape(len(y_true), -1, 3)
    p3 = y_pred.reshape(len(y_pred), -1, 3)
    dot = np.sum(t3 * p3, axis=-1)
    denom = np.maximum(np.linalg.norm(t3, axis=-1) * np.linalg.norm(p3, axis=-1), 1e-12)
    cos_sim = np.mean(dot / denom, axis=1)
    return rel_l2, rmse, cos_sim


def evaluate_cv(betas: np.ndarray, speeds: np.ndarray, X: np.ndarray, r_modes: int = 10, smoothing: float = 1e-2):
    n = len(betas)
    preds_looco = np.zeros_like(X)
    for i in range(n):
        mask = np.arange(n) != i
        model = PodRbfSurrogate(r_modes=r_modes, smoothing=smoothing).fit(betas[mask], speeds[mask], X[mask])
        preds_looco[i] = model.predict([betas[i]], [speeds[i]])[0]

    preds_loobo = np.zeros_like(X)
    for b in np.unique(betas):
        test_mask = betas == b
        train_mask = ~test_mask
        model = PodRbfSurrogate(r_modes=r_modes, smoothing=smoothing).fit(betas[train_mask], speeds[train_mask], X[train_mask])
        preds_loobo[test_mask] = model.predict(betas[test_mask], speeds[test_mask])

    looco_l2, looco_rmse, looco_cos = field_metrics(X, preds_looco)
    loobo_l2, loobo_rmse, loobo_cos = field_metrics(X, preds_loobo)
    return {
        "preds_looco": preds_looco,
        "preds_loobo": preds_loobo,
        "looco_l2": looco_l2,
        "loobo_l2": loobo_l2,
        "looco_cos": looco_cos,
        "loobo_cos": loobo_cos,
    }


def scaling_residual_by_bearing(betas: np.ndarray, speeds: np.ndarray, X: np.ndarray):
    unique_betas = np.sort(np.unique(betas))
    ratios = []
    for b in unique_betas:
        u3 = X[(betas == b) & np.isclose(speeds, 3.0)][0]
        u9 = X[(betas == b) & np.isclose(speeds, 9.0)][0]
        ratios.append(np.linalg.norm(u9 - 3.0 * u3) / max(np.linalg.norm(u9), 1e-12))
    return unique_betas, np.array(ratios)


def plot_surrogate_diagnostics(
    betas, speeds, X, full_model, cv_res,
    slice_shape=None, slice_z_idx=0, out_path="surrogate_quality_report.png"
):
    fig, axes = plt.subplots(2, 3, figsize=(16, 9), constrained_layout=True)

    # 1. POD singular value energy
    energy = (full_model.svals_ ** 2) / np.sum(full_model.svals_ ** 2)
    cum_energy = np.cumsum(energy)
    modes = np.arange(1, len(energy) + 1)
    ax = axes[0, 0]
    ax.bar(modes, energy * 100, alpha=0.65, label="Mode energy (%)")
    ax.plot(modes, cum_energy * 100, "o-", color="tab:red", label="Cumulative (%)")
    ax.set_title("POD Energy Spectrum (16 Cases)")
    ax.set_xlabel("Mode index")
    ax.set_ylabel("Variance share (%)")
    ax.set_ylim(0, 105)
    ax.legend(loc="lower right")
    ax.grid(True, alpha=0.3)

    # 2. Linearity check: ||U_9 - 3 * U_3|| / ||U_9||
    u_betas, res_ratios = scaling_residual_by_bearing(betas, speeds, X)
    ax = axes[0, 1]
    ax.plot(u_betas, res_ratios * 100, "s-", color="tab:purple")
    ax.set_title("Speed-Scaling Residual (U=9 vs 3·U=3)")
    ax.set_xlabel("Bearing beta_deg")
    ax.set_ylabel("Relative residual (%)")
    ax.set_xticks(u_betas)
    ax.grid(True, alpha=0.3)

    # 3. Leave-One-Bearing-Out L2 error by speed
    ax = axes[0, 2]
    width = 12.0
    for u_val, offset, label in [(3.0, -width / 2, "U = 3 m/s"), (9.0, width / 2, "U = 9 m/s")]:
        m = np.isclose(speeds, u_val)
        order = np.argsort(betas[m])
        ax.bar(betas[m][order] + offset, cv_res["loobo_l2"][m][order] * 100, width=width, label=label)
    ax.set_title("LOOBO Relative L2 Error")
    ax.set_xlabel("Held-out bearing beta_deg")
    ax.set_ylabel("Relative L2 error (%)")
    ax.set_xticks(u_betas)
    ax.legend()
    ax.grid(True, alpha=0.3)

    # 4. Directional cosine similarity (LOOBO vs LOOCO)
    ax = axes[1, 0]
    order = np.argsort(betas)
    ax.plot(betas[order], cv_res["loobo_cos"][order], "o", label="LOOBO cos sim")
    ax.plot(betas[order], cv_res["looco_cos"][order], "x", label="LOOCO cos sim")
    ax.set_title("Velocity Vector Cosine Similarity")
    ax.set_xlabel("Bearing beta_deg")
    ax.set_ylabel("Mean cosine similarity")
    ax.set_xticks(u_betas)
    ax.set_ylim(min(0.0, np.min(cv_res["loobo_cos"]) - 0.05), 1.02)
    ax.legend()
    ax.grid(True, alpha=0.3)

    # 5. Mode truncation sweep (LOOBO mean L2)
    ax = axes[1, 1]
    r_grid = [2, 4, 6, 8, 12, 15]
    mean_l2 = [evaluate_cv(betas, speeds, X, r_modes=r)["loobo_l2"].mean() * 100 for r in r_grid]
    ax.plot(r_grid, mean_l2, "o-", color="tab:green")
    ax.axvline(full_model.basis_.shape[0], color="tab:gray", linestyle="--", label="Selected r")
    ax.set_title("Mode Count Sweep (Mean LOOBO L2)")
    ax.set_xlabel("POD modes r")
    ax.set_ylabel("Mean relative L2 error (%)")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # 6. Worst LOOBO case spatial error slice (if grid shape is provided)
    ax = axes[1, 2]
    worst_idx = int(np.argmax(cv_res["loobo_l2"]))
    err_vec = np.abs(cv_res["preds_loobo"][worst_idx] - X[worst_idx])
    if slice_shape is not None:
        nx, ny, nz = slice_shape
        err_mag = np.linalg.norm(err_vec.reshape(nx, ny, nz, 3), axis=-1)[:, :, slice_z_idx]
        im = ax.imshow(err_mag.T, origin="lower", cmap="inferno")
        fig.colorbar(im, ax=ax, label="|ΔU| (m/s)")
        ax.set_title(f"Worst LOOBO Slice: β={betas[worst_idx]:.0f}°, U={speeds[worst_idx]:.0f}")
        ax.set_xlabel("ix")
        ax.set_ylabel("iy")
    else:
        ax.bar(np.arange(len(betas)), cv_res["loobo_l2"][order] * 100)
        ax.set_title("LOOBO L2 Sorted Across All 16 Cases")
        ax.set_xlabel("Case rank")
        ax.set_ylabel("Relative L2 error (%)")
        ax.grid(True, alpha=0.3)

    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def export_surrogate_npz(out_file: Path, model: PodRbfSurrogate, fluid_mask: np.ndarray, grid_meta: dict):
    np.savez_compressed(
        out_file,
        mean=model.mean_,
        basis=model.basis_,
        svals=model.svals_,
        rbf_centers=model.rbf_.y,
        rbf_weights=model.rbf_._coeffs,
        kernel=np.array([model.kernel]),
        smoothing=np.array([model.smoothing]),
        fluid_mask=fluid_mask.astype(np.uint8),
        grid_shape=np.array(grid_meta["shape"], dtype=np.int32),
        origin=np.array(grid_meta["origin"], dtype=np.float64),
        spacing=np.array(grid_meta["spacing"], dtype=np.float64),
    )


def init_grid_and_mask(n_cells: int, grid_shape=None, origin=(0.0, 0.0, 0.0), spacing=(1.0, 1.0, 1.0)):
    """Initialize fallback spatial metadata and a fluid mask matching n_cells."""
    if grid_shape is None:
        grid_shape = (n_cells, 1, 1)
    fluid_mask = np.ones(n_cells, dtype=bool)
    grid_meta = {
        "shape": tuple(int(v) for v in grid_shape),
        "origin": tuple(float(v) for v in origin),
        "spacing": tuple(float(v) for v in spacing),
    }
    return fluid_mask, grid_meta

if __name__ == "__main__":

    parser=argparse.ArgumentParser(description="Build POD-RBF surrogate from campaign cases")
    parser.add_argument("--campaign_name", type=str, default="windInLdW", help="Path to campaign directory containing 16 cases")
    parser.add_argument("--surrogate_npz", type=str, default="windInLdW_u.npz", help="Path to cached surrogate .npz")
    parser.add_argument("--refit", action="store_true", help="Ignore cached .npz and re-parse/re-fit from CFD cases")
    args = parser.parse_args()

    campaign_dir = Path(args.campaign_name)
    npz_path = Path(args.surrogate_npz)
    r_modes = 8
    kernel = "thin_plate_spline"
    smoothing = 1e-2

    print(f"Loading campaign cases from {campaign_dir.resolve()} for evaluation")
    names, betas, speeds, X = parse_campaign_cases(campaign_dir)
    fluid_mask, grid_meta = init_grid_and_mask(X.shape[1] // 3)

    surrogate, loaded_from_cache = load_or_fit_surrogate(
        npz_path,
        betas,
        speeds,
        X,
        r_modes=r_modes,
        kernel=kernel,
        smoothing=smoothing,
        force_refit=args.refit,
    )
    if not loaded_from_cache:
        export_surrogate_npz(npz_path, surrogate, fluid_mask, grid_meta)

    cv_res = evaluate_cv(betas, speeds, X, r_modes=10, smoothing=1e-2)

    # Example: pass slice_shape=(nx, ny, nz) if fluid_mask maps back to a dense 3D array
    plot_surrogate_diagnostics(betas, speeds, X, surrogate, cv_res, slice_shape=None, slice_z_idx=0)

    # Calm-case hard gate check (no SVD/RBF evaluation)
    u_zero = surrogate.predict([0.0], [0.0])
    assert np.allclose(u_zero, 0.0)

    # export_surrogate_npz(
    #     Path( surrogateFile ),
    #     surrogate,
    #     fluid_mask=np.ones(X.shape[1] // 3, dtype=bool),  # replace with your real mask if you have one
    #     grid_meta={"shape": (1, 1, 1), "origin": (0.0, 0.0, 0.0), "spacing": (1.0, 1.0, 1.0)},
    # )