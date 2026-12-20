#include "ZermeloTrjFull.H"
#include "error.H"
#include "OSspecific.H"
#include "OStringStream.H"
#include "Time.H"
#include "instantList.H"
#include "mathematicalConstants.H"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <limits>
#include <queue>
#include <utility>

namespace Foam
{

namespace bg = boost::geometry;
namespace
{

struct QueueEntry
{
    scalar estimatedTotalTime; // g + h (Estimated total travel time)
    scalar timeFromStart;      // g (Travel time from the segment start)
    label node;
};

struct QueueEntryGreater
{
    bool operator()(const QueueEntry& a, const QueueEntry& b) const
    {
        return a.estimatedTotalTime > b.estimatedTotalTime;
    }
};

// Generalized progress reporter with a customizable step increment
void reportProgress
(
    const char* stage,
    const std::size_t completed,
    const std::size_t total,
    label& nextPercent,
    const int stepIncrement = 10
)
{
    const label percent =
        total == 0
      ? 100
      : static_cast<label>(100.0*completed/total);

    if (percent >= nextPercent || completed == total)
    {
        Info<< "[Zermelo full] " << stage << ": " << percent << "% ("
            << completed << '/' << total << ')' << endl;
        nextPercent = ((percent/stepIncrement) + 1)*stepIncrement;
    }
}


scalar planarSpeed(const vector& velocity)
{
    return Foam::sqrt(sqr(velocity.x()) + sqr(velocity.y()));
}


ZermeloTrjGen::Point2 closestPointOnSegment
(
    const ZermeloTrjGen::Point2& position,
    const ZermeloTrjGen::Point2& a,
    const ZermeloTrjGen::Point2& b
)
{
    const scalar dx = b.x() - a.x();
    const scalar dy = b.y() - a.y();
    const scalar lengthSqr = dx*dx + dy*dy;
    if (lengthSqr <= VSMALL)
    {
        return a;
    }

    const scalar parameter =
        max
        (
            scalar(0),
            min
            (
                scalar(1),
                ((position.x() - a.x())*dx + (position.y() - a.y())*dy)
               /lengthSqr
            )
        );
    return ZermeloTrjGen::Point2(a.x() + parameter*dx, a.y() + parameter*dy);
}


template<class Ring>
void appendClosestRingPoints
(
    const ZermeloTrjGen::Point2& position,
    const Ring& ring,
    std::vector<std::pair<scalar, ZermeloTrjGen::Point2>>& candidates
)
{
    for (std::size_t edgei = 0; edgei + 1 < ring.size(); ++edgei)
    {
        const ZermeloTrjGen::Point2 closest =
            closestPointOnSegment(position, ring[edgei], ring[edgei + 1]);
        candidates.push_back
        (
            std::make_pair(bg::distance(position, closest), closest)
        );
    }
}


// ZermeloTrjFull configuration must describe a planar route: the flow-aware
// optimization is carried out in the fixed route plane of ZermeloTrjGen.
const dictionary& planarGeneratorDict(const dictionary& generatorDict)
{
    if (generatorDict.lookupOrDefault<Switch>("variableHeight", false))
    {
        FatalIOErrorInFunction(generatorDict)
            << "ZermeloTrjFull solves the Zermelo problem in the fixed route "
            << "plane between minHeight and maxHeight; variableHeight must "
            << "be false" << exit(FatalIOError);
    }
    return generatorDict;
}

}


const word ZermeloTrjFull::suffix("full");


ZermeloTrjFull::ZermeloTrjFull
(
    const fvMesh& mesh,
    const dictionary& inputDict,
    const dictionary& generatorDict
)
:
    ZermeloTrjGen(mesh, inputDict, planarGeneratorDict(generatorDict), false),
    nFlowSamplesAlong_
    (
        generatorDict.lookupOrDefault<label>("nFlowSamplesAlong", 16)
    ),
    nFlowSamplesAcross_
    (
        generatorDict.lookupOrDefault<label>("nFlowSamplesAcross", 9)
    ),
    corridorWidthRatio_
    (
        generatorDict.lookupOrDefault<scalar>("corridorWidthRatio", 0.25)
    ),
    maxCorridorExpansions_
    (
        generatorDict.lookupOrDefault<label>("maxCorridorExpansions", 3)
    ),
    neighbourRadiusFactor_
    (
        generatorDict.lookupOrDefault<scalar>("neighbourRadiusFactor", 3)
    ),
    flowSampleSpacing_
    (
        generatorDict.lookupOrDefault<scalar>("flowSampleSpacing", 0)
    ),
    curveIterations_
    (
        generatorDict.lookupOrDefault<label>("curveIterations", 100)
    ),
    curveRefinementLevels_
    (
        generatorDict.lookupOrDefault<label>("curveRefinementLevels", 2)
    ),
    search_(mesh),
    UPtr_(nullptr),
    UInterpolatorPtr_(nullptr),
    velocityTimeName_(word::null),
    maxFlowSpeed_(0),
    domainTolerance_(1e3*geometryTolerance_),
    sampleSpacing_(0),
    baselineKnots_(),
    relocatedKnots_()
{
    if (nFlowSamplesAlong_ < 1 || nFlowSamplesAcross_ < 2)
    {
        FatalIOErrorInFunction(generatorDict)
            << "nFlowSamplesAlong must be at least 1 and nFlowSamplesAcross "
            << "at least 2" << exit(FatalIOError);
    }
    if (!(corridorWidthRatio_ > 0) || !std::isfinite(corridorWidthRatio_))
    {
        FatalIOErrorInFunction(generatorDict)
            << "corridorWidthRatio must be positive and finite"
            << exit(FatalIOError);
    }
    if (maxCorridorExpansions_ < 0 || maxCorridorExpansions_ > 8)
    {
        FatalIOErrorInFunction(generatorDict)
            << "maxCorridorExpansions must be within [0, 8]"
            << exit(FatalIOError);
    }
    if
    (
        !(neighbourRadiusFactor_ >= 1.5)
     || !std::isfinite(neighbourRadiusFactor_)
    )
    {
        FatalIOErrorInFunction(generatorDict)
            << "neighbourRadiusFactor must be finite and at least 1.5"
            << exit(FatalIOError);
    }
    if (!(flowSampleSpacing_ >= 0) || !std::isfinite(flowSampleSpacing_))
    {
        FatalIOErrorInFunction(generatorDict)
            << "flowSampleSpacing must be non-negative and finite "
            << "(0 selects an automatic spacing)"
            << exit(FatalIOError);
    }
    if (curveIterations_ < 0 || curveRefinementLevels_ < 0)
    {
        FatalIOErrorInFunction(generatorDict)
            << "curveIterations and curveRefinementLevels must be "
            << "non-negative" << exit(FatalIOError);
    }
    if (curveRefinementLevels_ > 6)
    {
        FatalIOErrorInFunction(generatorDict)
            << "curveRefinementLevels must not exceed 6"
            << exit(FatalIOError);
    }

    Info<< "[Zermelo full] Flow-aware graph: " << nFlowSamplesAlong_
        << " x " << nFlowSamplesAcross_ << " flow-sampling points per "
        << "segment, corridor half-width " << corridorWidthRatio_
        << " x segment length, up to " << maxCorridorExpansions_
        << " corridor expansions." << endl;
}


ZermeloTrjFull::~ZermeloTrjFull()
{}


std::string ZermeloTrjFull::trajectoryTitle() const
{
    return "Zermelo full-flow trajectories";
}


bool ZermeloTrjFull::readVelocityField()
{
    UInterpolatorPtr_.clear();
    UPtr_.clear();
    maxFlowSpeed_ = 0;

    const Time& runTime = mesh_.time();
    const instantList timeDirs(runTime.times());
    label latestTimeIndex = -1;
    scalar latestTimeValue = -GREAT;
    forAll(timeDirs, timei)
    {
        if
        (
            timeDirs[timei].name() != runTime.constant()
         && timeDirs[timei].value() > latestTimeValue
        )
        {
            latestTimeIndex = timei;
            latestTimeValue = timeDirs[timei].value();
        }
    }
    if (latestTimeIndex < 0)
    {
        WarningInFunction
            << "The analyzed case has no numeric time directory; the full "
            << "Zermelo route calculation is cancelled" << endl;
        return false;
    }

    velocityTimeName_ = timeDirs[latestTimeIndex].name();
    IOobject UHeader
    (
        "U",
        velocityTimeName_,
        mesh_,
        IOobject::MUST_READ,
        IOobject::NO_WRITE,
        false
    );
    if (!UHeader.typeHeaderOk<volVectorField>(true))
    {
        WarningInFunction
            << "No velocity field U is available at the latest time "
            << velocityTimeName_ << " of the analyzed case; the full "
            << "Zermelo route calculation is cancelled" << endl;
        return false;
    }

    Info<< "[Zermelo full] Reading velocity field U at time "
        << velocityTimeName_ << '.' << endl;
    UPtr_.reset(new volVectorField(UHeader, mesh_));
    UInterpolatorPtr_.reset(new interpolationCellPoint<vector>(UPtr_()));

    const volVectorField& U = UPtr_();
    forAll(U.primitiveField(), celli)
    {
        maxFlowSpeed_ =
            max(maxFlowSpeed_, planarSpeed(U.primitiveField()[celli]));
    }
    forAll(U.boundaryField(), patchi)
    {
        const fvPatchVectorField& Up = U.boundaryField()[patchi];
        forAll(Up, facei)
        {
            maxFlowSpeed_ = max(maxFlowSpeed_, planarSpeed(Up[facei]));
        }
    }

    Info<< "[Zermelo full] Maximum planar flow speed " << maxFlowSpeed_
        << " m/s, device speed " << deviceSpeed_ << " m/s." << endl;
    if (maxFlowSpeed_ >= deviceSpeed_)
    {
        Info<< "[Zermelo full] The flow is faster than the device in "
            << "places; tracks against or across the strong flow are "
            << "infeasible there." << endl;
    }

    return true;
}


bool ZermeloTrjFull::readBaselineKnots
(
    const fileName& vtkFile,
    std::vector<point>& knots,
    std::string& reason
) const
{
    knots.clear();
    std::ifstream input(vtkFile.c_str());
    if (!input)
    {
        reason = "the file cannot be opened";
        return false;
    }

    std::vector<point> points;
    std::vector<std::vector<long>> lines;
    std::string token;
    while (input >> token)
    {
        if (token == "POINTS")
        {
            long count = -1;
            std::string valueType;
            if (!(input >> count >> valueType) || count < 0)
            {
                reason = "the POINTS header is invalid";
                return false;
            }
            points.resize(count);
            for (long pointi = 0; pointi < count; ++pointi)
            {
                scalar x, y, z;
                if (!(input >> x >> y >> z))
                {
                    reason = "the POINTS section is incomplete";
                    return false;
                }
                points[pointi] = point(x, y, z);
            }
        }
        else if (token == "LINES")
        {
            long count = -1;
            long totalSize = -1;
            if (!(input >> count >> totalSize) || count < 0)
            {
                reason = "the LINES header is invalid";
                return false;
            }
            for (long linei = 0; linei < count; ++linei)
            {
                long pointCount = -1;
                if (!(input >> pointCount) || pointCount < 0)
                {
                    reason = "the LINES section is invalid";
                    return false;
                }
                std::vector<long> pointIds(pointCount);
                for (long pointi = 0; pointi < pointCount; ++pointi)
                {
                    if (!(input >> pointIds[pointi]))
                    {
                        reason = "the LINES section is incomplete";
                        return false;
                    }
                }
                lines.push_back(pointIds);
            }
        }
        else if (token == "CELL_DATA" || token == "POINT_DATA")
        {
            break;
        }
    }

    if (lines.size() != 1)
    {
        reason = "a single baseline trajectory is required";
        return false;
    }
    if (lines[0].size() < 2)
    {
        reason = "the baseline trajectory has fewer than two knots";
        return false;
    }

    for (std::size_t knoti = 0; knoti < lines[0].size(); ++knoti)
    {
        const long id = lines[0][knoti];
        if (id < 0 || static_cast<std::size_t>(id) >= points.size())
        {
            reason = "a baseline knot index is out of range";
            return false;
        }
        const point& knot = points[id];
        if
        (
            !std::isfinite(knot.x())
         || !std::isfinite(knot.y())
         || !std::isfinite(knot.z())
        )
        {
            reason = "a baseline knot is not finite";
            return false;
        }
        if (mag(knot.z() - routeHeight_) > domainTolerance_)
        {
            reason =
                "the baseline knots do not lie in the fixed route plane "
                "(stale or variable-height baseline)";
            return false;
        }
        knots.push_back(point(knot.x(), knot.y(), routeHeight_));
    }

    const Point2 start2(startPoint_.x(), startPoint_.y());
    const Point2 end2(endPoint_.x(), endPoint_.y());
    if
    (
        bg::distance(Point2(knots.front().x(), knots.front().y()), start2)
      > domainTolerance_
     || bg::distance(Point2(knots.back().x(), knots.back().y()), end2)
      > domainTolerance_
    )
    {
        knots.clear();
        reason =
            "its end knots do not match startPoint and endPoint "
            "(stale baseline)";
        return false;
    }

    return true;
}


bool ZermeloTrjFull::resolveBaseline
(
    const fileName& outputDir,
    const ZermeloTrjNoFlow* baselineGenerator
)
{
    baselineKnots_.clear();

    if (baselineGenerator)
    {
        baselineKnots_ = baselineGenerator->trajectoryWaypoints();
        if (baselineKnots_.size() < 2)
        {
            baselineKnots_.clear();
            WarningInFunction
                << "The ZermeloTrjNoFlow baseline generator found no route; "
                << "the full Zermelo route is unavailable" << endl;
            return false;
        }
        Info<< "[Zermelo full] Reusing " << baselineKnots_.size()
            << " in-memory knots of the ZermeloTrjNoFlow baseline." << endl;
        return true;
    }

    Info<< "[Zermelo full] Checking " << outputDir
        << " for a baseline no-flow trajectory." << endl;
    // The lines file is preferred; the tracks file holds the same knots
    fileName baselineFile(linesFileName(outputDir, ZermeloTrjNoFlow::suffix));
    if (!isFile(baselineFile))
    {
        baselineFile = tracksFileName(outputDir, ZermeloTrjNoFlow::suffix);
    }
    if (isFile(baselineFile))
    {
        std::string reason;
        if (readBaselineKnots(baselineFile, baselineKnots_, reason))
        {
            Info<< "[Zermelo full] Extracted " << baselineKnots_.size()
                << " baseline knots from " << baselineFile << '.' << endl;
            return true;
        }
        WarningInFunction
            << "Ignoring invalid baseline no-flow trajectory file "
            << baselineFile << ": " << reason.c_str() << endl;
    }

    if (!inputDict_.isDict("ZermeloTrjNoFlow"))
    {
        WarningInFunction
            << "No valid baseline no-flow trajectory exists in " << outputDir
            << " and the analysis dictionary has no ZermeloTrjNoFlow block; "
            << "the full Zermelo route is unavailable" << endl;
        return false;
    }

    Info<< "[Zermelo full] No valid baseline trajectory was found; "
        << "invoking ZermeloTrjNoFlow to generate the visibility-graph "
        << "baseline." << endl;
    ZermeloTrjNoFlow baseline
    (
        mesh_,
        inputDict_,
        inputDict_.subDict("ZermeloTrjNoFlow")
    );
    baseline.generate
    (
        tracksFileName(outputDir, ZermeloTrjNoFlow::suffix),
        linesFileName(outputDir, ZermeloTrjNoFlow::suffix)
    );

    // Reuse the in-memory knots instead of the serialized VTK output
    baselineKnots_ = baseline.trajectoryWaypoints();
    if (baselineKnots_.size() < 2)
    {
        baselineKnots_.clear();
        WarningInFunction
            << "The ZermeloTrjNoFlow baseline generator found no route; "
            << "the full Zermelo route is unavailable" << endl;
        return false;
    }
    Info<< "[Zermelo full] Reusing " << baselineKnots_.size()
        << " in-memory knots of the generated baseline." << endl;
    return true;
}


bool ZermeloTrjFull::sampleFlow
(
    const Point2& position,
    vector& velocity
) const
{
    label seedCelli = -1;
    return sampleFlow(position, velocity, seedCelli);
}


bool ZermeloTrjFull::sampleFlow
(
    const Point2& position,
    vector& velocity,
    label& seedCelli
) const
{
    const point location(position.x(), position.y(), routeHeight_);
    label celli = -1;
    if (seedCelli >= 0)
    {
        // Walk from the cell of the previous sample along a track
        celli = search_.findCell(location, seedCelli, false);
    }
    if (celli < 0)
    {
        celli = search_.findCell(location);
    }
    if (celli >= 0)
    {
        seedCelli = celli;
        velocity = UInterpolatorPtr_().interpolate(location, celli);
        velocity.z() = 0;
        return true;
    }

    // The route plane may coincide with a boundary (e.g. a free surface):
    // accept locations on the boundary and evaluate the owner cell
    const label facei = search_.findNearestBoundaryFace(location);
    if (facei < 0)
    {
        return false;
    }
    const pointHit nearest =
        mesh_.faces()[facei].nearestPoint(location, mesh_.points());
    if (nearest.distance() > domainTolerance_)
    {
        return false;
    }

    const label ownerCelli = mesh_.faceOwner()[facei];
    // Shift slightly towards the owner-cell centre for the interpolation
    const scalar inwardFraction = 1e-4;
    const point inside =
        (1 - inwardFraction)*location + inwardFraction*mesh_.C()[ownerCelli];
    if (mesh_.pointInCell(inside, ownerCelli))
    {
        velocity = UInterpolatorPtr_().interpolate(inside, ownerCelli);
    }
    else
    {
        velocity = UPtr_()[ownerCelli];
    }
    velocity.z() = 0;
    return true;
}


bool ZermeloTrjFull::edgeTravelTime
(
    const Point2& start,
    const Point2& end,
    scalar& travelTime
) const
{
    travelTime = 0;
    const scalar dx = end.x() - start.x();
    const scalar dy = end.y() - start.y();
    const scalar length = Foam::sqrt(dx*dx + dy*dy);
    if (length <= geometryTolerance_)
    {
        return true;
    }

    const scalar ex = dx/length;
    const scalar ey = dy/length;
    const label nSamples =
        max(label(1), static_cast<label>(std::ceil(length/sampleSpacing_)));
    const scalar sampleLength = length/nSamples;
    // Tracks whose ground speed drops below this limit are not flyable
    const scalar minGroundSpeed = 1e-3*deviceSpeed_;

    vector velocity;
    label seedCelli = -1;
    for (label samplei = 0; samplei < nSamples; ++samplei)
    {
        const scalar distance = (samplei + 0.5)*sampleLength;
        if
        (
            !sampleFlow
            (
                Point2(start.x() + distance*ex, start.y() + distance*ey),
                velocity,
                seedCelli
            )
        )
        {
            return false;
        }

        // Flow components along and across the track
        const scalar along = velocity.x()*ex + velocity.y()*ey;
        const scalar across = velocity.y()*ex - velocity.x()*ey;
        const scalar headingAlongSqr = sqr(deviceSpeed_) - sqr(across);
        if (headingAlongSqr < 0)
        {
            return false;
        }
        const scalar groundSpeed = Foam::sqrt(headingAlongSqr) + along;
        if (groundSpeed <= minGroundSpeed)
        {
            return false;
        }
        travelTime += sampleLength/groundSpeed;
    }

    return true;
}


bool ZermeloTrjFull::routeTravelTime
(
    const std::vector<Point2>& route,
    scalar& travelTime
) const
{
    travelTime = 0;
    for (std::size_t pointi = 1; pointi < route.size(); ++pointi)
    {
        scalar edgeTime = 0;
        if (!edgeTravelTime(route[pointi - 1], route[pointi], edgeTime))
        {
            travelTime = GREAT;
            return false;
        }
        travelTime += edgeTime;
    }
    return true;
}


scalar ZermeloTrjFull::trajectoryTravelTime
(
    const std::vector<point>& waypoints
) const
{
    std::vector<Point2> route;
    route.reserve(waypoints.size());
    for (std::size_t pointi = 0; pointi < waypoints.size(); ++pointi)
    {
        route.push_back(Point2(waypoints[pointi].x(), waypoints[pointi].y()));
    }

    scalar travelTime = 0;
    routeTravelTime(route, travelTime);
    return travelTime;
}


void ZermeloTrjFull::verifyBaseline()
{
    const std::size_t nKnots = baselineKnots_.size();
    relocatedKnots_.assign(nKnots, false);
    const std::size_t totalChecks = 2*nKnots - 1;
    std::size_t completedChecks = 0;
    label nextPercent = 0;
    label nKnotWarnings = 0;
    label nSegmentWarnings = 0;

    Info<< "[Zermelo full] Verifying " << nKnots << " baseline knots and "
        << nKnots - 1 << " baseline segments against the expanded "
        << "obstacles (minObstacleClearance " << minObstacleClearance_
        << ")." << endl;
    reportProgress
    (
        "Baseline verification",
        completedChecks,
        totalChecks,
        nextPercent
    );

    vector velocity;
    for (std::size_t knoti = 0; knoti < nKnots; ++knoti)
    {
        const Point2 knot(baselineKnots_[knoti].x(), baselineKnots_[knoti].y());
        Point2 relocated(knot);
        if (!pointIsClear(knot))
        {
            ++nKnotWarnings;
            if (knoti == 0 || knoti + 1 == nKnots)
            {
                WarningInFunction
                    << "The baseline " << (knoti == 0 ? "start" : "end")
                    << " knot " << baselineKnots_[knoti] << " lies inside "
                    << "an expanded obstacle; it is a fixed route endpoint "
                    << "and cannot be moved" << endl;
            }
            else if (relocateKnot(knot, relocated))
            {
                const point relocatedKnot
                (
                    relocated.x(),
                    relocated.y(),
                    routeHeight_
                );
                if (bg::distance(knot, relocated) <= 2*domainTolerance_)
                {
                    // Round-off of a knot on the obstacle boundary (e.g.
                    // from the serialized baseline) is not an intersection
                    --nKnotWarnings;
                    Info<< "[Zermelo full] Baseline knot " << label(knoti)
                        << " lies on an expanded obstacle boundary within "
                        << "the geometric tolerance; it is nudged to "
                        << relocatedKnot << '.' << endl;
                }
                else
                {
                    WarningInFunction
                        << "Baseline knot " << label(knoti) << " at "
                        << baselineKnots_[knoti] << " lies inside an "
                        << "expanded obstacle; it is moved to the nearest "
                        << "clear position " << relocatedKnot << " and kept "
                        << "as a mandatory route vertex" << endl;
                }
                baselineKnots_[knoti] = relocatedKnot;
                relocatedKnots_[knoti] = true;
            }
            else
            {
                WarningInFunction
                    << "Baseline knot " << label(knoti) << " at "
                    << baselineKnots_[knoti] << " lies inside an expanded "
                    << "obstacle and no clear position was found nearby; "
                    << "it is kept unchanged" << endl;
            }
        }
        if (!sampleFlow(relocated, velocity))
        {
            WarningInFunction
                << "Baseline knot " << label(knoti) << " at "
                << baselineKnots_[knoti] << " lies outside the CFD domain; "
                << "no flow data is available there" << endl;
        }

        ++completedChecks;
        reportProgress
        (
            "Baseline verification",
            completedChecks,
            totalChecks,
            nextPercent
        );
    }

    for (std::size_t segmenti = 0; segmenti + 1 < nKnots; ++segmenti)
    {
        const point& a = baselineKnots_[segmenti];
        const point& b = baselineKnots_[segmenti + 1];
        if (!segmentIsClear(Point2(a.x(), a.y()), Point2(b.x(), b.y())))
        {
            ++nSegmentWarnings;
            WarningInFunction
                << "Baseline segment " << label(segmenti) << " from " << a
                << " to " << b << " enters the interior of an expanded "
                << "obstacle; the flow-aware segment solver routes around "
                << "it" << endl;
        }

        ++completedChecks;
        reportProgress
        (
            "Baseline verification",
            completedChecks,
            totalChecks,
            nextPercent
        );
    }

    Info<< "[Zermelo full] Baseline verification complete: "
        << nKnotWarnings << " knot and " << nSegmentWarnings
        << " segment warnings; continuing with the full route optimization."
        << endl;
}


bool ZermeloTrjFull::relocateKnot
(
    const Point2& knot,
    Point2& relocated
) const
{
    std::vector<std::pair<scalar, Point2>> candidates;
    for (std::size_t polyi = 0; polyi < bufferedObstacles_.size(); ++polyi)
    {
        const Polygon2& polygon = bufferedObstacles_[polyi];
        appendClosestRingPoints(knot, polygon.outer(), candidates);
        for (std::size_t ringi = 0; ringi < polygon.inners().size(); ++ringi)
        {
            appendClosestRingPoints(knot, polygon.inners()[ringi], candidates);
        }
    }
    std::sort
    (
        candidates.begin(),
        candidates.end(),
        [](const std::pair<scalar, Point2>& a, const std::pair<scalar, Point2>& b)
        {
            return a.first < b.first;
        }
    );

    vector velocity;
    for (std::size_t candidatei = 0; candidatei < candidates.size(); ++candidatei)
    {
        const scalar distance = candidates[candidatei].first;
        const Point2& boundaryPoint = candidates[candidatei].second;
        Point2 trial(boundaryPoint);
        if (distance > VSMALL)
        {
            // Step just outside the boundary, away from the knot
            const scalar shift = domainTolerance_/distance;
            trial = Point2
            (
                boundaryPoint.x() + shift*(boundaryPoint.x() - knot.x()),
                boundaryPoint.y() + shift*(boundaryPoint.y() - knot.y())
            );
        }
        if (pointIsClear(trial) && sampleFlow(trial, velocity))
        {
            relocated = trial;
            return true;
        }
    }

    return false;
}


bool ZermeloTrjFull::solveSegmentInCorridor
(
    const Point2& start,
    const Point2& end,
    const scalar halfWidth,
    const label nAcross,
    std::vector<Point2>& path,
    label& nNodes
) const
{
    path.clear();
    const scalar length = bg::distance(start, end);
    const scalar ex = (end.x() - start.x())/length;
    const scalar ey = (end.y() - start.y())/length;

    // Graph vertices: the two knots, obstacle vertices of the corridor and
    // flow-sampling points of a lattice aligned with the baseline segment.
    // Knots and obstacle vertices are connected to every visible vertex,
    // flow-sampling points to visible vertices within neighbourRadius.
    std::vector<Point2> nodes;
    std::vector<bool> unlimitedLinks;
    nodes.push_back(start);
    unlimitedLinks.push_back(true);
    nodes.push_back(end);
    unlimitedLinks.push_back(true);

    vector velocity;
    for (std::size_t polyi = 0; polyi < bufferedObstacles_.size(); ++polyi)
    {
        const Polygon2::ring_type& ring = bufferedObstacles_[polyi].outer();
        for (std::size_t pointi = 0; pointi + 1 < ring.size(); ++pointi)
        {
            const Point2& candidate = ring[pointi];
            const scalar along =
                (candidate.x() - start.x())*ex + (candidate.y() - start.y())*ey;
            const scalar across =
                (candidate.y() - start.y())*ex - (candidate.x() - start.x())*ey;
            if
            (
                along >= -halfWidth
             && along <= length + halfWidth
             && mag(across) <= halfWidth
             && pointIsClear(candidate)
             && sampleFlow(candidate, velocity)
            )
            {
                nodes.push_back(candidate);
                unlimitedLinks.push_back(true);
            }
        }
    }

    const label nAlong = nFlowSamplesAlong_;
    const scalar alongSpacing = length/(nAlong + 1);
    const scalar acrossSpacing = 2*halfWidth/(nAcross - 1);
    for (label alongi = 0; alongi <= nAlong + 1; ++alongi)
    {
        for (label acrossi = 0; acrossi < nAcross; ++acrossi)
        {
            const scalar along = alongi*alongSpacing;
            const scalar across = -halfWidth + acrossi*acrossSpacing;
            if
            (
                (alongi == 0 || alongi == nAlong + 1)
             && mag(across) < 0.5*acrossSpacing
            )
            {
                // Coincides with a knot
                continue;
            }

            const Point2 candidate
            (
                start.x() + along*ex - across*ey,
                start.y() + along*ey + across*ex
            );
            if (pointIsClear(candidate) && sampleFlow(candidate, velocity))
            {
                nodes.push_back(candidate);
                unlimitedLinks.push_back(false);
            }
        }
    }

    nNodes = nodes.size();
    const scalar neighbourRadius =
        neighbourRadiusFactor_*max(alongSpacing, acrossSpacing);
    // Admissible A* heuristic: no track is faster than the device speed
    // plus the largest flow speed
    const scalar maxGroundSpeed = deviceSpeed_ + maxFlowSpeed_;

    std::vector<scalar> travelTimes
    (
        nNodes,
        std::numeric_limits<scalar>::max()
    );
    std::vector<label> previous(nNodes, -1);
    std::vector<bool> visited(nNodes, false);
    std::priority_queue
    <
        QueueEntry,
        std::vector<QueueEntry>,
        QueueEntryGreater
    > queue;

    travelTimes[0] = 0;
    queue.push(QueueEntry{length/maxGroundSpeed, 0, 0});

    while (!queue.empty())
    {
        const QueueEntry current = queue.top();
        queue.pop();

        if (visited[current.node])
        {
            continue;
        }
        visited[current.node] = true;
        if (current.node == 1)
        {
            break;
        }

        const Point2& currentPoint = nodes[current.node];
        for (label nodei = 0; nodei < nNodes; ++nodei)
        {
            if (nodei == current.node || visited[nodei])
            {
                continue;
            }

            const scalar distance = bg::distance(currentPoint, nodes[nodei]);
            if
            (
                !unlimitedLinks[current.node]
             && !unlimitedLinks[nodei]
             && distance > neighbourRadius
            )
            {
                continue;
            }

            // Skip the expensive checks if even the fastest possible
            // connection cannot improve the candidate
            if
            (
                current.timeFromStart + distance/maxGroundSpeed
             >= travelTimes[nodei]
            )
            {
                continue;
            }

            scalar edgeTime = 0;
            if
            (
                !segmentIsClear(currentPoint, nodes[nodei])
             || !edgeTravelTime(currentPoint, nodes[nodei], edgeTime)
            )
            {
                continue;
            }

            const scalar candidateTime = current.timeFromStart + edgeTime;
            if (candidateTime < travelTimes[nodei])
            {
                travelTimes[nodei] = candidateTime;
                previous[nodei] = current.node;
                const scalar heuristic =
                    bg::distance(nodes[nodei], end)/maxGroundSpeed;
                queue.push
                (
                    QueueEntry{candidateTime + heuristic, candidateTime, nodei}
                );
            }
        }
    }

    if (!visited[1])
    {
        return false;
    }

    std::vector<label> reversePath;
    for (label nodei = 1; nodei >= 0; nodei = previous[nodei])
    {
        reversePath.push_back(nodei);
        if (nodei == 0)
        {
            break;
        }
    }
    if (reversePath.empty() || reversePath.back() != 0)
    {
        return false;
    }

    for (std::size_t i = reversePath.size(); i > 0; --i)
    {
        path.push_back(nodes[reversePath[i - 1]]);
    }
    return true;
}


bool ZermeloTrjFull::solveSegment
(
    const label segmenti,
    const Point2& start,
    const Point2& end,
    std::vector<Point2>& path
) const
{
    const scalar length = bg::distance(start, end);
    scalar halfWidth = max(corridorWidthRatio_*length, 10*domainTolerance_);
    label nAcross = nFlowSamplesAcross_;

    for (label attempti = 0; attempti <= maxCorridorExpansions_; ++attempti)
    {
        label nNodes = 0;
        if (solveSegmentInCorridor(start, end, halfWidth, nAcross, path, nNodes))
        {
            scalar segmentTime = 0;
            routeTravelTime(path, segmentTime);
            scalar straightTime = 0;
            const bool straightFeasible =
                segmentIsClear(start, end)
             && edgeTravelTime(start, end, straightTime);

            Info<< "[Zermelo full] Segment " << segmenti << ": length "
                << length << " m, " << nNodes << " graph vertices, corridor "
                << "half-width " << halfWidth << " m, TTF " << segmentTime
                << " s with " << path.size() << " waypoints (straight "
                << "baseline segment ";
            if (straightFeasible)
            {
                Info<< "TTF " << straightTime << " s)." << endl;
            }
            else
            {
                Info<< "is not flyable)." << endl;
            }
            return true;
        }

        Info<< "[Zermelo full] Segment " << segmenti << ": no feasible "
            << "wind-corrected connection in the corridor of half-width "
            << halfWidth << " m (" << nNodes << " graph vertices)";
        if (attempti < maxCorridorExpansions_)
        {
            Info<< "; widening the corridor." << endl;
        }
        else
        {
            Info<< '.' << endl;
        }

        halfWidth *= 2;
        nAcross = 2*(nAcross - 1) + 1;
    }

    return false;
}


void ZermeloTrjFull::optimiseCurve
(
    std::vector<Point2>& route,
    std::vector<bool>& fixed
) const
{
    std::vector<scalar> edgeTimes(route.size() - 1, 0);
    scalar initialTime = 0;
    for (std::size_t edgei = 0; edgei + 1 < route.size(); ++edgei)
    {
        if (!edgeTravelTime(route[edgei], route[edgei + 1], edgeTimes[edgei]))
        {
            Info<< "[Zermelo full] Curve optimization skipped: the combined "
                << "route is not flyable." << endl;
            return;
        }
        initialTime += edgeTimes[edgei];
    }

    label nFixed = 0;
    for (std::size_t pointi = 0; pointi < fixed.size(); ++pointi)
    {
        nFixed += fixed[pointi] ? 1 : 0;
    }
    Info<< "[Zermelo full] Curve optimization started: " << route.size()
        << " waypoints, " << nFixed << " fixed baseline knots, TTF "
        << initialTime << " s." << endl;

    static const label nDirections = 8;
    scalar totalTime = initialTime;

    for (label leveli = 0; leveli <= curveRefinementLevels_; ++leveli)
    {
        if (leveli > 0)
        {
            // Refine: split long edges to give the curve more freedom
            std::vector<Point2> refined(1, route.front());
            std::vector<bool> refinedFixed(1, fixed.front());
            std::vector<scalar> refinedTimes;
            for (std::size_t edgei = 0; edgei + 1 < route.size(); ++edgei)
            {
                const Point2& a = route[edgei];
                const Point2& b = route[edgei + 1];
                const Point2 middle(0.5*(a.x() + b.x()), 0.5*(a.y() + b.y()));
                scalar firstTime = 0;
                scalar secondTime = 0;
                if
                (
                    bg::distance(a, b) > 2*sampleSpacing_
                 && edgeTravelTime(a, middle, firstTime)
                 && edgeTravelTime(middle, b, secondTime)
                 && segmentIsClear(a, middle)
                 && segmentIsClear(middle, b)
                )
                {
                    refined.push_back(middle);
                    refinedFixed.push_back(false);
                    refinedTimes.push_back(firstTime);
                    refinedTimes.push_back(secondTime);
                }
                else
                {
                    refinedTimes.push_back(edgeTimes[edgei]);
                }
                refined.push_back(b);
                refinedFixed.push_back(fixed[edgei + 1]);
            }
            route.swap(refined);
            fixed.swap(refinedFixed);
            edgeTimes.swap(refinedTimes);
        }

        scalar routeLength = 0;
        totalTime = 0;
        for (std::size_t edgei = 0; edgei < edgeTimes.size(); ++edgei)
        {
            routeLength += bg::distance(route[edgei], route[edgei + 1]);
            totalTime += edgeTimes[edgei];
        }

        scalar step = 0.25*routeLength/max(label(1), label(edgeTimes.size()));
        const scalar minStep = max(1e-3*step, 10*geometryTolerance_);
        label nextPercent = 0;
        label iteri = 0;
        OStringStream stage;
        stage << "Curve optimization level " << leveli << '/'
            << curveRefinementLevels_ << " iterations";
        reportProgress
        (
            stage.str().c_str(),
            0,
            curveIterations_,
            nextPercent
        );

        for (; iteri < curveIterations_ && step >= minStep; ++iteri)
        {
            bool improved = false;
            const scalar improvementTolerance = 1e-9*totalTime;

            // Drop free waypoints whose removal does not increase the TTF
            for (std::size_t pointi = 1; pointi + 1 < route.size();)
            {
                const scalar currentTime =
                    edgeTimes[pointi - 1] + edgeTimes[pointi];
                scalar shortcutTime = 0;
                if
                (
                    !fixed[pointi]
                 && edgeTravelTime
                    (
                        route[pointi - 1],
                        route[pointi + 1],
                        shortcutTime
                    )
                 && shortcutTime <= currentTime + improvementTolerance
                 && segmentIsClear(route[pointi - 1], route[pointi + 1])
                )
                {
                    route.erase(route.begin() + pointi);
                    fixed.erase(fixed.begin() + pointi);
                    edgeTimes.erase(edgeTimes.begin() + pointi);
                    edgeTimes[pointi - 1] = shortcutTime;
                    if (shortcutTime < currentTime - improvementTolerance)
                    {
                        improved = true;
                    }
                    continue;
                }
                ++pointi;
            }

            // Move free waypoints to reduce the TTF of their two tracks
            vector velocity;
            for (std::size_t pointi = 1; pointi + 1 < route.size(); ++pointi)
            {
                if (fixed[pointi])
                {
                    continue;
                }

                scalar bestTime =
                    edgeTimes[pointi - 1] + edgeTimes[pointi]
                  - improvementTolerance;
                Point2 bestPoint(route[pointi]);
                scalar bestFirstTime = 0;
                scalar bestSecondTime = 0;
                bool moved = false;
                for (label directioni = 0; directioni < nDirections; ++directioni)
                {
                    const scalar angle =
                        constant::mathematical::twoPi*directioni/nDirections;
                    const Point2 candidate
                    (
                        route[pointi].x() + step*std::cos(angle),
                        route[pointi].y() + step*std::sin(angle)
                    );
                    scalar firstTime = 0;
                    scalar secondTime = 0;
                    if
                    (
                        pointIsClear(candidate)
                     && sampleFlow(candidate, velocity)
                     && edgeTravelTime(route[pointi - 1], candidate, firstTime)
                     && edgeTravelTime(candidate, route[pointi + 1], secondTime)
                     && firstTime + secondTime < bestTime
                     && segmentIsClear(route[pointi - 1], candidate)
                     && segmentIsClear(candidate, route[pointi + 1])
                    )
                    {
                        bestTime = firstTime + secondTime;
                        bestPoint = candidate;
                        bestFirstTime = firstTime;
                        bestSecondTime = secondTime;
                        moved = true;
                    }
                }

                if (moved)
                {
                    route[pointi] = bestPoint;
                    edgeTimes[pointi - 1] = bestFirstTime;
                    edgeTimes[pointi] = bestSecondTime;
                    improved = true;
                }
            }

            totalTime = 0;
            for (std::size_t edgei = 0; edgei < edgeTimes.size(); ++edgei)
            {
                totalTime += edgeTimes[edgei];
            }
            if (!improved)
            {
                step *= 0.5;
            }
            reportProgress
            (
                stage.str().c_str(),
                iteri + 1,
                curveIterations_,
                nextPercent
            );
        }

        Info<< "[Zermelo full] Curve optimization level " << leveli
            << (step < minStep ? " converged" : " stopped") << " after "
            << iteri << " iterations: " << route.size() << " waypoints, "
            << "TTF " << totalTime << " s." << endl;
    }

    Info<< "[Zermelo full] Curve optimization complete: TTF "
        << initialTime << " s -> " << totalTime << " s";
    if (initialTime > VSMALL)
    {
        const scalar reduction =
            max(scalar(0), 100*(initialTime - totalTime)/initialTime);
        Info<< " (" << (reduction < 1e-6 ? scalar(0) : reduction)
            << "% reduction)";
    }
    Info<< ", " << route.size() << " waypoints." << endl;
}


bool ZermeloTrjFull::buildTrajectory
(
    const point& start,
    const point& end,
    std::vector<point>& waypoints
) const
{
    if (!UInterpolatorPtr_.valid() || baselineKnots_.size() < 2)
    {
        Info<< "[Zermelo full] No velocity field or baseline knots are "
            << "prepared; the full Zermelo route cannot be built." << endl;
        return false;
    }

    const Point2 start2(start.x(), start.y());
    const Point2 end2(end.x(), end.y());
    if
    (
        bg::distance
        (
            Point2(baselineKnots_.front().x(), baselineKnots_.front().y()),
            start2
        ) > domainTolerance_
     || bg::distance
        (
            Point2(baselineKnots_.back().x(), baselineKnots_.back().y()),
            end2
        ) > domainTolerance_
    )
    {
        Info<< "[Zermelo full] The baseline knots do not start at "
            << "startPoint and end at endPoint; the full Zermelo route "
            << "cannot be built." << endl;
        return false;
    }

    // Ordered mandatory knots; the end knots are the exact route endpoints
    std::vector<Point2> knots(1, start2);
    for (std::size_t knoti = 1; knoti + 1 < baselineKnots_.size(); ++knoti)
    {
        const Point2 knot(baselineKnots_[knoti].x(), baselineKnots_[knoti].y());
        if (bg::distance(knot, knots.back()) > geometryTolerance_)
        {
            knots.push_back(knot);
        }
    }
    if (bg::distance(end2, knots.back()) > geometryTolerance_ || knots.size() < 2)
    {
        knots.push_back(end2);
    }
    else
    {
        knots.back() = end2;
    }

    const label nSegments = knots.size() - 1;
    Info<< "[Zermelo full] Solving the Zermelo problem on " << nSegments
        << " segments between " << knots.size() << " ordered baseline "
        << "knots (flow sample spacing " << sampleSpacing_ << " m)." << endl;

    std::vector<Point2> route(1, knots.front());
    std::vector<bool> fixed(1, true);
    label nextPercent = 0;
    reportProgress("Segment Zermelo solving", 0, nSegments, nextPercent);
    for (label segmenti = 0; segmenti < nSegments; ++segmenti)
    {
        std::vector<Point2> path;
        if
        (
            bg::distance(knots[segmenti], knots[segmenti + 1])
         <= geometryTolerance_
        )
        {
            path.push_back(knots[segmenti]);
            path.push_back(knots[segmenti + 1]);
        }
        else if
        (
            !solveSegment(segmenti, knots[segmenti], knots[segmenti + 1], path)
        )
        {
            Info<< "[Zermelo full] The route is unreachable: no feasible "
                << "wind-corrected connection exists between baseline knots "
                << segmenti << " (" << knots[segmenti].x() << ' '
                << knots[segmenti].y() << ") and " << segmenti + 1 << " ("
                << knots[segmenti + 1].x() << ' ' << knots[segmenti + 1].y()
                << ")." << endl;
            return false;
        }

        for (std::size_t pointi = 1; pointi < path.size(); ++pointi)
        {
            route.push_back(path[pointi]);
            fixed.push_back(pointi + 1 == path.size());
        }
        reportProgress
        (
            "Segment Zermelo solving",
            segmenti + 1,
            nSegments,
            nextPercent
        );
    }

    scalar combinedTime = 0;
    routeTravelTime(route, combinedTime);
    Info<< "[Zermelo full] Combined " << nSegments << " segment solutions "
        << "into one curve: " << route.size() << " waypoints, TTF "
        << combinedTime << " s." << endl;

    optimiseCurve(route, fixed);

    // Final check: ordered knots kept, obstacle interiors avoided, flyable
    std::size_t knoti = 0;
    for (std::size_t pointi = 0; pointi < route.size(); ++pointi)
    {
        if (fixed[pointi])
        {
            if
            (
                knoti >= knots.size()
             || bg::distance(route[pointi], knots[knoti]) > geometryTolerance_
            )
            {
                FatalErrorInFunction
                    << "The optimised Zermelo route lost the baseline knot "
                    << "order" << exit(FatalError);
            }
            ++knoti;
        }
    }
    scalar travelTime = 0;
    bool feasible = knoti == knots.size() && routeTravelTime(route, travelTime);
    for (std::size_t pointi = 1; feasible && pointi < route.size(); ++pointi)
    {
        feasible = segmentIsClear(route[pointi - 1], route[pointi]);
    }
    if (!feasible)
    {
        Info<< "[Zermelo full] The route is unreachable: the optimised "
            << "curve is not a feasible wind-corrected path." << endl;
        return false;
    }

    waypoints.clear();
    waypoints.reserve(route.size());
    for (std::size_t pointi = 0; pointi < route.size(); ++pointi)
    {
        waypoints.push_back
        (
            point(route[pointi].x(), route[pointi].y(), routeHeight_)
        );
    }

    scalar baselineTime = 0;
    const bool baselineFeasible = routeTravelTime(knots, baselineTime);
    scalar baselineLength = 0;
    for (std::size_t i = 1; i < knots.size(); ++i)
    {
        baselineLength += bg::distance(knots[i - 1], knots[i]);
    }
    Info<< "[Zermelo full] Route complete: " << waypoints.size()
        << " waypoints preserving " << knots.size() << " baseline knots, "
        << "TTF " << travelTime << " s; baseline in still fluid "
        << baselineLength/deviceSpeed_ << " s";
    if (baselineFeasible)
    {
        Info<< ", baseline in the flow " << baselineTime << " s." << endl;
    }
    else
    {
        Info<< ", baseline is not flyable in the flow." << endl;
    }

    return true;
}


void ZermeloTrjFull::generate
(
    const fileName& outputDir,
    const ZermeloTrjNoFlow* baselineGenerator
)
{
    const fileName tracksVtk(tracksFileName(outputDir, suffix));
    const fileName linesVtk(linesFileName(outputDir, suffix));
    Info<< "[Zermelo full] Full Zermelo route generation started." << endl;

    if (!readVelocityField())
    {
        removeTrajectoryFiles(tracksVtk, linesVtk);
        Info<< "[Zermelo full] Calculation cancelled; no full trajectory "
            << "output was written." << endl;
        return;
    }

    if (!resolveBaseline(outputDir, baselineGenerator))
    {
        removeTrajectoryFiles(tracksVtk, linesVtk);
        Info<< "[Zermelo full] The full route is unavailable; no full "
            << "trajectory output was written." << endl;
        return;
    }

    verifyBaseline();

    scalar baselineLength = 0;
    for (std::size_t knoti = 1; knoti < baselineKnots_.size(); ++knoti)
    {
        baselineLength += mag(baselineKnots_[knoti] - baselineKnots_[knoti - 1]);
    }
    sampleSpacing_ =
        flowSampleSpacing_ > 0
      ? flowSampleSpacing_
      : max(baselineLength/400, 10*domainTolerance_);

    ZermeloTrjGen::generate(tracksVtk, linesVtk);
}

}
