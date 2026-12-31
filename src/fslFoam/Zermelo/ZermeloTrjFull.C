#include "ZermeloTrjFull.H"
#include "ZermeloTrjNoFlow.H"
#include "ZermeloTrajectoryReader.H"
#include "ZermeloTrajectoryWriter.H"
#include "OStringStream.H"
#include "Switch.H"
#include "error.H"
#include "OSspecific.H"

#include <algorithm>
#include <cmath>
#include <limits>
#include <queue>

namespace Foam
{

namespace bg = boost::geometry;
namespace
{

// Flow-aware edges between lattice and obstacle vertices are limited to this
// multiple of the lattice spacing; knots connect to every visible vertex
const scalar connectionRadiusFactor = 2.5;

// The local corridor is widened (doubled) when it has no feasible connection
const label corridorAttempts = 3;

// Upper bound of curve vertices created by the curve refinement
const std::size_t maxCurveVertices = 4000;

struct SegmentQueueEntry
{
    scalar travelTime;
    label node;
};

struct SegmentQueueEntryGreater
{
    bool operator()
    (
        const SegmentQueueEntry& a,
        const SegmentQueueEntry& b
    ) const
    {
        return a.travelTime > b.travelTime;
    }
};

// Progress reporter with a customizable step increment (e.g. 1 for 1%)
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
      : static_cast<label>(100.0 * completed / total);

    if (percent >= nextPercent || completed == total)
    {
        Info<< "[Zermelo] " << stage << ": " << percent << "% ("
            << completed << '/' << total << ')' << endl;
        nextPercent = ((percent / stepIncrement) + 1) * stepIncrement;
    }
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


scalar sumOf(const std::vector<scalar>& values)
{
    scalar sum = 0;
    for (std::size_t i = 0; i < values.size(); ++i)
    {
        sum += values[i];
    }
    return sum;
}

}


ZermeloTrjFull::ZermeloTrjFull
(
    const fvMesh& mesh,
    const dictionary& inputDict,
    const dictionary& generatorDict,
    const fileName& outputDir
)
:
    ZermeloTrjGen(mesh, inputDict, generatorDict, false, "full"),
    outputDir_(outputDir),
    flowSamplesAlong_
    (
        generatorDict.lookupOrDefault<label>("flowSamplesAlong", 16)
    ),
    flowSamplesAcross_
    (
        generatorDict.lookupOrDefault<label>("flowSamplesAcross", 9)
    ),
    corridorHalfWidthRatio_
    (
        generatorDict.lookupOrDefault<scalar>("corridorHalfWidthRatio", 0.5)
    ),
    flowSampleSpacing_
    (
        generatorDict.lookupOrDefault<scalar>("flowSampleSpacing", 0)
    ),
    optimizationIterations_
    (
        generatorDict.lookupOrDefault<label>("optimizationIterations", 100)
    ),
    curveRefinementLevels_
    (
        generatorDict.lookupOrDefault<label>("curveRefinementLevels", 2)
    ),
    baselineProvided_(false),
    providedBaseline_(),
    velocityTime_(),
    UPtr_(),
    UInterpolatorPtr_(),
    sampleSpacing_(0)
{
    Info<< "[Zermelo] Validating full Zermelo configuration." << endl;

    // The baseline knots must lie in the same fixed route plane
    if (inputDict.isDict("ZermeloTrjNoFlow"))
    {
        const Switch baselineVariableHeight
        (
            inputDict.subDict("ZermeloTrjNoFlow").lookupOrDefault<Switch>
            (
                "variableHeight",
                false
            )
        );
        if (baselineVariableHeight != variableHeight_)
        {
            FatalIOErrorInFunction(generatorDict)
                << "ZermeloTrjFull and its ZermeloTrjNoFlow baseline must "
                << "use the same variableHeight setting"
                << exit(FatalIOError);
        }
    }

    if (flowSamplesAlong_ < 1 || flowSamplesAcross_ < 1)
    {
        FatalIOErrorInFunction(generatorDict)
            << "flowSamplesAlong and flowSamplesAcross must be positive"
            << exit(FatalIOError);
    }
    if
    (
        !(corridorHalfWidthRatio_ > 0)
     || !std::isfinite(corridorHalfWidthRatio_)
    )
    {
        FatalIOErrorInFunction(generatorDict)
            << "corridorHalfWidthRatio must be positive and finite"
            << exit(FatalIOError);
    }
    if
    (
        generatorDict.found("flowSampleSpacing")
     && (!(flowSampleSpacing_ > 0) || !std::isfinite(flowSampleSpacing_))
    )
    {
        FatalIOErrorInFunction(generatorDict)
            << "flowSampleSpacing must be positive and finite"
            << exit(FatalIOError);
    }
    if (optimizationIterations_ < 0 || curveRefinementLevels_ < 0)
    {
        FatalIOErrorInFunction(generatorDict)
            << "optimizationIterations and curveRefinementLevels must be "
            << "non-negative"
            << exit(FatalIOError);
    }

    readVelocityField();
}


ZermeloTrjFull::~ZermeloTrjFull()
{}


string ZermeloTrjFull::trajectoryDescription() const
{
    return "full-flow";
}


void ZermeloTrjFull::setBaselineKnots(const std::vector<point>& knots)
{
    baselineProvided_ = true;
    providedBaseline_ = knots;
}


void ZermeloTrjFull::readVelocityField()
{
    const Time& runTime = mesh_.time();
    const instantList times(runTime.times());

    label latestTimei = -1;
    scalar latestTimeValue = -GREAT;
    forAll(times, timei)
    {
        if
        (
            times[timei].name() != runTime.constant()
         && times[timei].value() > latestTimeValue
        )
        {
            latestTimei = timei;
            latestTimeValue = times[timei].value();
        }
    }

    if (latestTimei < 0)
    {
        WarningInFunction
            << "The analyzed case has no numeric time directory, so no "
            << "velocity field U is available; the full Zermelo "
            << "calculation is cancelled." << endl;
        return;
    }
    velocityTime_ = times[latestTimei].name();

    typeIOobject<volVectorField> UHeader
    (
        "U",
        velocityTime_,
        mesh_,
        IOobject::MUST_READ,
        IOobject::NO_WRITE,
        false
    );
    if (!UHeader.headerOk())
    {
        WarningInFunction
            << "The analyzed case has no velocity field U at the latest "
            << "time " << velocityTime_ << "; the full Zermelo calculation "
            << "is cancelled." << endl;
        return;
    }

    Info<< "[Zermelo] Reading velocity field U at time " << velocityTime_
        << '.' << endl;
    UPtr_.reset(new volVectorField(UHeader, mesh_));
    UInterpolatorPtr_.reset(new interpolationCellPoint<vector>(UPtr_()));
}


bool ZermeloTrjFull::readBaselineFile
(
    const fileName& baselineFile,
    std::vector<point>& knots,
    string& reason
) const
{
    std::vector<ZermeloTrajectory> trajectories;
    if (!ZermeloTrajectoryReader::read(baselineFile, trajectories, reason))
    {
        return false;
    }
    if (trajectories.size() != 1)
    {
        OStringStream message;
        message << "expected one trajectory, found " << trajectories.size();
        reason = message.str();
        return false;
    }

    const std::vector<point>& waypoints = trajectories[0].waypoints;
    if (waypoints.size() < 2)
    {
        reason = "the trajectory has fewer than two knots";
        return false;
    }

    const scalar knotTolerance = 1e3*geometryTolerance_;
    for (std::size_t pointi = 0; pointi < waypoints.size(); ++pointi)
    {
        if (mag(waypoints[pointi].z() - routeHeight_) > knotTolerance)
        {
            OStringStream message;
            message << "knot " << pointi << " is not in the route plane z="
                << routeHeight_;
            reason = message.str();
            return false;
        }
    }
    if (mag(waypoints.front() - startPoint_) > knotTolerance)
    {
        OStringStream message;
        message << "the trajectory starts at " << waypoints.front()
            << " instead of startPoint " << startPoint_;
        reason = message.str();
        return false;
    }
    if (mag(waypoints.back() - endPoint_) > knotTolerance)
    {
        OStringStream message;
        message << "the trajectory ends at " << waypoints.back()
            << " instead of endPoint " << endPoint_;
        reason = message.str();
        return false;
    }

    knots = waypoints;
    return true;
}


bool ZermeloTrjFull::acquireBaselineKnots(std::vector<point>& knots) const
{
    knots.clear();

    if (baselineProvided_)
    {
        Info<< "[Zermelo] Using the in-memory knots of the no-flow baseline "
            << "computed in this run." << endl;
        if (providedBaseline_.empty())
        {
            WarningInFunction
                << "The no-flow baseline generator found no route from "
                << "startPoint " << startPoint_ << " to endPoint "
                << endPoint_ << "; the full Zermelo route is unavailable."
                << endl;
            return false;
        }
        knots = providedBaseline_;
        return true;
    }

    const word baselineSuffix("no-flow");
    const fileName candidates[] =
    {
        ZermeloTrajectoryWriter::linesFile(outputDir_, baselineSuffix),
        ZermeloTrajectoryWriter::tracksFile(outputDir_, baselineSuffix)
    };

    Info<< "[Zermelo] Checking " << outputDir_
        << " for an existing no-flow baseline trajectory." << endl;
    for (label candidatei = 0; candidatei < 2; ++candidatei)
    {
        if (!isFile(candidates[candidatei]))
        {
            continue;
        }

        string reason;
        if (readBaselineFile(candidates[candidatei], knots, reason))
        {
            Info<< "[Zermelo] Extracted " << knots.size()
                << " baseline knots from " << candidates[candidatei]
                << '.' << endl;
            return true;
        }
        Info<< "[Zermelo] Baseline file " << candidates[candidatei]
            << " is not valid for this route: " << reason.c_str() << '.'
            << endl;
    }

    if (!inputDict_.isDict("ZermeloTrjNoFlow"))
    {
        WarningInFunction
            << "No valid no-flow baseline trajectory exists in "
            << outputDir_ << " and the analysis dictionary has no "
            << "ZermeloTrjNoFlow block; the full Zermelo route is "
            << "unavailable and no-flow calculations are not launched."
            << endl;
        return false;
    }

    Info<< "[Zermelo] No valid baseline found; launching ZermeloTrjNoFlow "
        << "to generate the visibility-graph baseline." << endl;
    ZermeloTrjNoFlow baselineGenerator
    (
        mesh_,
        inputDict_,
        inputDict_.subDict("ZermeloTrjNoFlow")
    );
    baselineGenerator.generate
    (
        ZermeloTrajectoryWriter::tracksFile
        (
            outputDir_,
            baselineGenerator.trajectorySuffix()
        ),
        ZermeloTrajectoryWriter::linesFile
        (
            outputDir_,
            baselineGenerator.trajectorySuffix()
        )
    );

    knots = baselineGenerator.trajectoryWaypoints();
    if (knots.empty())
    {
        WarningInFunction
            << "The no-flow baseline generator found no route from "
            << "startPoint " << startPoint_ << " to endPoint " << endPoint_
            << "; the full Zermelo route is unavailable." << endl;
        return false;
    }

    Info<< "[Zermelo] Using " << knots.size() << " in-memory knots of the "
        << "generated no-flow baseline." << endl;
    return true;
}


bool ZermeloTrjFull::relocateKnot
(
    const Point2& knot,
    Point2& relocated
) const
{
    const scalar offset = 1e3*geometryTolerance_;
    scalar bestDistance = GREAT;
    bool found = false;

    for
    (
        std::size_t polyi = 0;
        polyi < bufferedObstacles_.size();
        ++polyi
    )
    {
        const Polygon2& polygon = bufferedObstacles_[polyi];
        std::vector<const Polygon2::ring_type*> rings(1, &polygon.outer());
        for
        (
            std::size_t ringi = 0;
            ringi < polygon.inners().size();
            ++ringi
        )
        {
            rings.push_back(&polygon.inners()[ringi]);
        }

        for (std::size_t ringi = 0; ringi < rings.size(); ++ringi)
        {
            const Polygon2::ring_type& ring = *rings[ringi];
            for (std::size_t edgei = 0; edgei + 1 < ring.size(); ++edgei)
            {
                const Point2 boundaryPoint =
                    closestPointOnSegment(knot, ring[edgei], ring[edgei + 1]);
                const scalar distance = bg::distance(knot, boundaryPoint);
                if (distance >= bestDistance || !(distance > VSMALL))
                {
                    continue;
                }

                // Step slightly past the boundary, away from the interior
                const Point2 candidate
                (
                    boundaryPoint.x()
                  + offset*(boundaryPoint.x() - knot.x())/distance,
                    boundaryPoint.y()
                  + offset*(boundaryPoint.y() - knot.y())/distance
                );
                if (pointIsClear(candidate))
                {
                    bestDistance = distance;
                    relocated = candidate;
                    found = true;
                }
            }
        }
    }

    return found;
}


bool ZermeloTrjFull::verifyBaseline
(
    const std::vector<point>& baseline,
    std::vector<Point2>& knots
) const
{
    knots.clear();
    const scalar knotTolerance = 1e3*geometryTolerance_;
    const Point2 start2(startPoint_.x(), startPoint_.y());
    const Point2 end2(endPoint_.x(), endPoint_.y());

    Info<< "[Zermelo] Baseline verification of " << baseline.size()
        << " knots." << endl;
    if (baseline.size() < 2)
    {
        WarningInFunction
            << "The no-flow baseline has fewer than two knots; the full "
            << "Zermelo route is unavailable." << endl;
        return false;
    }
    if
    (
        mag(baseline.front() - startPoint_) > knotTolerance
     || mag(baseline.back() - endPoint_) > knotTolerance
    )
    {
        WarningInFunction
            << "The no-flow baseline runs from " << baseline.front()
            << " to " << baseline.back() << " instead of from startPoint "
            << startPoint_ << " to endPoint " << endPoint_
            << "; the full Zermelo route is unavailable." << endl;
        return false;
    }

    // Ordered knots; coincident consecutive knots are merged
    knots.push_back(start2);
    for (std::size_t knoti = 1; knoti + 1 < baseline.size(); ++knoti)
    {
        const Point2 knot(baseline[knoti].x(), baseline[knoti].y());
        if (bg::distance(knot, knots.back()) <= knotTolerance)
        {
            Info<< "[Zermelo] Baseline knot " << knoti
                << " coincides with its predecessor and is merged." << endl;
            continue;
        }
        knots.push_back(knot);
    }
    if (knots.size() > 1 && bg::distance(end2, knots.back()) <= knotTolerance)
    {
        Info<< "[Zermelo] The last intermediate baseline knot coincides "
            << "with endPoint and is merged." << endl;
        knots.back() = end2;
    }
    else
    {
        knots.push_back(end2);
    }

    const std::size_t nChecks = knots.size() + knots.size() - 1;
    std::size_t completedChecks = 0;
    label nextPercent = 0;
    reportProgress("Baseline verification", 0, nChecks, nextPercent);

    std::vector<bool> knotBlocked(knots.size(), false);
    label blockedKnots = 0;
    for (std::size_t knoti = 0; knoti < knots.size(); ++knoti)
    {
        vector2D velocity;
        if (!sampleFlow(knots[knoti], velocity))
        {
            WarningInFunction
                << "Baseline knot " << knoti << " at ("
                << knots[knoti].x() << ' ' << knots[knoti].y() << ' '
                << routeHeight_ << ") lies outside the CFD mesh where the "
                << "flow is unknown." << endl;
        }
        if (!pointIsClear(knots[knoti]))
        {
            knotBlocked[knoti] = true;
            ++blockedKnots;
            WarningInFunction
                << "Baseline knot " << knoti << " at ("
                << knots[knoti].x() << ' ' << knots[knoti].y() << ' '
                << routeHeight_ << ") lies inside an expanded obstacle; "
                << "continuing the full-route optimisation." << endl;
        }
        reportProgress
        (
            "Baseline verification",
            ++completedChecks,
            nChecks,
            nextPercent
        );
    }

    label blockedSegments = 0;
    for (std::size_t segmenti = 0; segmenti + 1 < knots.size(); ++segmenti)
    {
        if (!segmentIsClear(knots[segmenti], knots[segmenti + 1]))
        {
            ++blockedSegments;
            WarningInFunction
                << "Baseline segment " << segmenti << " between knots "
                << segmenti << " and " << segmenti + 1 << " intersects an "
                << "expanded obstacle interior; the flow-aware segment "
                << "search will route around it." << endl;
        }
        reportProgress
        (
            "Baseline verification",
            ++completedChecks,
            nChecks,
            nextPercent
        );
    }

    // Knots inside expanded obstacles (e.g. collapsed no-flow knots) keep
    // their position in the knot sequence at the nearest clear location
    for (std::size_t knoti = 1; knoti + 1 < knots.size(); ++knoti)
    {
        if (!knotBlocked[knoti])
        {
            continue;
        }

        Point2 relocated;
        if (!relocateKnot(knots[knoti], relocated))
        {
            Info<< "[Zermelo] Route unreachable: baseline knot " << knoti
                << " cannot be moved out of the expanded obstacles." << endl;
            return false;
        }
        WarningInFunction
            << "Baseline knot " << knoti << " is moved by "
            << bg::distance(knots[knoti], relocated)
            << " m to the nearest clear point (" << relocated.x() << ' '
            << relocated.y() << ' ' << routeHeight_ << ")." << endl;
        knots[knoti] = relocated;
    }

    Info<< "[Zermelo] Baseline verification complete: " << knots.size()
        << " knots, " << blockedKnots << " knots and " << blockedSegments
        << " segments intersect expanded obstacles (reported as warnings)."
        << endl;
    return true;
}


bool ZermeloTrjFull::sampleFlow
(
    const Point2& position,
    vector2D& velocity
) const
{
    const point location(position.x(), position.y(), routeHeight_);
    point sampleLocation(location);
    label celli = mesh_.findCell(sampleLocation);

    // Route planes on a boundary (e.g. a free surface) are sampled just
    // inside the mesh
    const scalar offsets[] = {1e-8, 1e-6, 1e-4};
    const scalar span = mag(mesh_.bounds().span());
    for (label offseti = 0; offseti < 3 && celli < 0; ++offseti)
    {
        for (label signi = 0; signi < 2 && celli < 0; ++signi)
        {
            sampleLocation =
                location
              + vector(0, 0, (signi == 0 ? -1 : 1)*offsets[offseti]*span);
            celli = mesh_.findCell(sampleLocation);
        }
    }

    if (celli < 0)
    {
        velocity = vector2D(0, 0);
        return false;
    }

    const vector U = UInterpolatorPtr_().interpolate(sampleLocation, celli);
    velocity = vector2D(U.x(), U.y());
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

    // Zermelo heading along a straight edge: the device heads into the
    // cross flow so that its ground track stays on the edge; the ground
    // speed g solves |g*direction - U| = deviceSpeed. The flow is unknown
    // outside the CFD mesh, so edges leaving the mesh are not flyable.
    const vector2D edgeDirection(dx/length, dy/length);
    const label nSamples =
        max(label(1), static_cast<label>(std::ceil(length/sampleSpacing_)));
    const scalar sampleLength = length/nSamples;

    for (label samplei = 0; samplei < nSamples; ++samplei)
    {
        const scalar fraction = (samplei + 0.5)/nSamples;
        vector2D U;
        if
        (
            !sampleFlow
            (
                Point2(start.x() + fraction*dx, start.y() + fraction*dy),
                U
            )
        )
        {
            return false;
        }
        const scalar alongFlow =
            U.x()*edgeDirection.x() + U.y()*edgeDirection.y();
        const scalar crossFlow =
            U.x()*edgeDirection.y() - U.y()*edgeDirection.x();
        const scalar discriminant = sqr(deviceSpeed_) - sqr(crossFlow);
        if (discriminant < 0)
        {
            return false;
        }

        const scalar groundSpeed = alongFlow + Foam::sqrt(discriminant);
        if (!(groundSpeed > SMALL*deviceSpeed_))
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
        scalar edgeTime;
        if (!edgeTravelTime(route[pointi - 1], route[pointi], edgeTime))
        {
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
    if (!UInterpolatorPtr_.valid() || !(sampleSpacing_ > 0))
    {
        return ZermeloTrjGen::trajectoryTravelTime(waypoints);
    }

    std::vector<Point2> route;
    for (std::size_t pointi = 0; pointi < waypoints.size(); ++pointi)
    {
        route.push_back(Point2(waypoints[pointi].x(), waypoints[pointi].y()));
    }

    scalar travelTime;
    if (!routeTravelTime(route, travelTime))
    {
        return GREAT;
    }
    return travelTime;
}


bool ZermeloTrjFull::routeIsClear(const std::vector<Point2>& route) const
{
    for (std::size_t pointi = 0; pointi < route.size(); ++pointi)
    {
        if (!pointIsClear(route[pointi]))
        {
            return false;
        }
        if
        (
            pointi > 0
         && !segmentIsClear(route[pointi - 1], route[pointi])
        )
        {
            return false;
        }
    }
    return true;
}


bool ZermeloTrjFull::solveSegment
(
    const Point2& start,
    const Point2& end,
    const std::size_t segmenti,
    const std::size_t nSegments,
    std::vector<Point2>& path
) const
{
    path.clear();
    const scalar dx = end.x() - start.x();
    const scalar dy = end.y() - start.y();
    const scalar length = Foam::sqrt(dx*dx + dy*dy);
    if (length <= geometryTolerance_)
    {
        path.push_back(start);
        path.push_back(end);
        return true;
    }

    // Local frame of the knot segment
    const vector2D along(dx/length, dy/length);
    const vector2D across(-along.y(), along.x());
    const scalar alongSpacing = length/flowSamplesAlong_;

    scalar directTime = 0;
    const bool directFeasible =
        segmentIsClear(start, end) && edgeTravelTime(start, end, directTime);

    label previousNodeCount = -1;
    for (label attempt = 0; attempt < corridorAttempts; ++attempt)
    {
        // A widened corridor keeps the lattice spacing and adds lines
        const label widening = 1 << attempt;
        const scalar halfWidth = corridorHalfWidthRatio_*length*widening;
        const label acrossLines = (flowSamplesAcross_ - 1)*widening + 1;
        const scalar acrossSpacing =
            acrossLines > 1
          ? 2*halfWidth/(acrossLines - 1)
          : halfWidth;
        const scalar connectionRadius =
            connectionRadiusFactor*max(alongSpacing, acrossSpacing);

        // Graph vertices: the two knots, flow-sampling points and the
        // obstacle vertices inside the corridor
        std::vector<Point2> nodes;
        nodes.push_back(start);
        nodes.push_back(end);

        label flowNodes = 0;
        for (label alongi = -1; alongi <= flowSamplesAlong_ + 1; ++alongi)
        {
            for (label acrossi = 0; acrossi < acrossLines; ++acrossi)
            {
                const scalar s = alongi*alongSpacing;
                const scalar t =
                    acrossLines > 1
                  ? -halfWidth + acrossi*acrossSpacing
                  : 0;
                const Point2 candidate
                (
                    start.x() + s*along.x() + t*across.x(),
                    start.y() + s*along.y() + t*across.y()
                );
                vector2D velocity;
                if
                (
                    bg::distance(candidate, start) <= geometryTolerance_
                 || bg::distance(candidate, end) <= geometryTolerance_
                 || !pointIsClear(candidate)
                 || !sampleFlow(candidate, velocity)
                )
                {
                    continue;
                }
                nodes.push_back(candidate);
                ++flowNodes;
            }
        }

        Box2 corridorEnvelope;
        {
            bg::model::multi_point<Point2> corners;
            const scalar sValues[] = {-alongSpacing, length + alongSpacing};
            const scalar tValues[] = {-halfWidth, halfWidth};
            for (label si = 0; si < 2; ++si)
            {
                for (label ti = 0; ti < 2; ++ti)
                {
                    corners.push_back
                    (
                        Point2
                        (
                            start.x() + sValues[si]*along.x()
                          + tValues[ti]*across.x(),
                            start.y() + sValues[si]*along.y()
                          + tValues[ti]*across.y()
                        )
                    );
                }
            }
            bg::envelope(corners, corridorEnvelope);
        }

        label obstacleNodes = 0;
        for
        (
            std::size_t polyi = 0;
            polyi < bufferedObstacles_.size();
            ++polyi
        )
        {
            if (!bg::intersects(corridorEnvelope, bufferedEnvelopes_[polyi]))
            {
                continue;
            }

            const Polygon2::ring_type& ring = bufferedObstacles_[polyi].outer();
            for (std::size_t pointi = 0; pointi + 1 < ring.size(); ++pointi)
            {
                const Point2& candidate = ring[pointi];
                const scalar rx = candidate.x() - start.x();
                const scalar ry = candidate.y() - start.y();
                const scalar s = rx*along.x() + ry*along.y();
                const scalar t = rx*across.x() + ry*across.y();
                if
                (
                    s < -alongSpacing
                 || s > length + alongSpacing
                 || mag(t) > halfWidth
                 || bg::distance(candidate, start) <= geometryTolerance_
                 || bg::distance(candidate, end) <= geometryTolerance_
                 || !pointIsClear(candidate)
                )
                {
                    continue;
                }
                nodes.push_back(candidate);
                ++obstacleNodes;
            }
        }

        const label nodeCount = nodes.size();
        if (nodeCount == previousNodeCount)
        {
            Info<< "[Zermelo] Segment " << segmenti + 1 << '/' << nSegments
                << ": the widened corridor adds no flow-sampling points "
                << "inside the CFD mesh." << endl;
            break;
        }
        previousNodeCount = nodeCount;

        Info<< "[Zermelo] Segment " << segmenti + 1 << '/' << nSegments
            << ": local flow-aware graph with " << nodeCount
            << " vertices (" << flowNodes << " flow samples, "
            << obstacleNodes << " obstacle vertices), corridor half width "
            << halfWidth << " m." << endl;

        // Dijkstra search for the minimum travel time; edges are directed
        // because the flow makes the travel time direction dependent
        std::vector<scalar> travelTimes
        (
            nodeCount,
            std::numeric_limits<scalar>::max()
        );
        std::vector<label> previous(nodeCount, -1);
        std::vector<bool> settled(nodeCount, false);
        std::priority_queue
        <
            SegmentQueueEntry,
            std::vector<SegmentQueueEntry>,
            SegmentQueueEntryGreater
        > queue;

        travelTimes[0] = 0;
        queue.push(SegmentQueueEntry{0, 0});
        while (!queue.empty())
        {
            const SegmentQueueEntry current = queue.top();
            queue.pop();
            if (settled[current.node])
            {
                continue;
            }
            settled[current.node] = true;
            if (current.node == 1)
            {
                break;
            }

            for (label nodei = 0; nodei < nodeCount; ++nodei)
            {
                if (nodei == current.node || settled[nodei])
                {
                    continue;
                }

                const bool knotEdge = current.node == 0 || nodei == 1;
                if
                (
                    !knotEdge
                 && bg::distance(nodes[current.node], nodes[nodei])
                  > connectionRadius
                )
                {
                    continue;
                }

                scalar edgeTime;
                if
                (
                    !segmentIsClear(nodes[current.node], nodes[nodei])
                 || !edgeTravelTime(nodes[current.node], nodes[nodei], edgeTime)
                )
                {
                    continue;
                }
                const scalar candidateTime = current.travelTime + edgeTime;
                if (candidateTime >= travelTimes[nodei])
                {
                    continue;
                }

                travelTimes[nodei] = candidateTime;
                previous[nodei] = current.node;
                queue.push(SegmentQueueEntry{candidateTime, nodei});
            }
        }

        if (settled[1])
        {
            std::vector<label> reversePath;
            for (label nodei = 1; nodei >= 0; nodei = previous[nodei])
            {
                reversePath.push_back(nodei);
            }
            for
            (
                std::vector<label>::const_reverse_iterator iter =
                    reversePath.rbegin();
                iter != reversePath.rend();
                ++iter
            )
            {
                path.push_back(nodes[*iter]);
            }

            Info<< "[Zermelo] Segment " << segmenti + 1 << '/' << nSegments
                << " solved: TTF " << travelTimes[1] << " s over "
                << path.size() - 1 << " edges";
            if (directFeasible)
            {
                Info<< " (direct baseline segment " << directTime << " s)";
            }
            else
            {
                Info<< " (direct baseline segment is not flyable)";
            }
            Info<< '.' << endl;
            return true;
        }

        Info<< "[Zermelo] Segment " << segmenti + 1 << '/' << nSegments
            << ": no feasible wind-corrected connection in the corridor";
        if (attempt + 1 < corridorAttempts)
        {
            Info<< "; widening the corridor." << endl;
        }
        else
        {
            Info<< '.' << endl;
        }
    }

    return false;
}


void ZermeloTrjFull::optimizeCurve
(
    std::vector<Point2>& route,
    std::vector<bool>& fixed
) const
{
    std::vector<scalar> edgeTimes(route.size() - 1, 0);
    for (std::size_t edgei = 0; edgei + 1 < route.size(); ++edgei)
    {
        if (!edgeTravelTime(route[edgei], route[edgei + 1], edgeTimes[edgei]))
        {
            Info<< "[Zermelo] Curve optimisation skipped: the combined "
                << "route has an infeasible edge." << endl;
            return;
        }
    }

    const scalar initialTime = sumOf(edgeTimes);
    const scalar timeTolerance = 1e-9*max(initialTime, VSMALL);
    const scalar minStep = max(0.1*sampleSpacing_, 1e3*geometryTolerance_);
    label fixedCount = 0;
    for (std::size_t pointi = 0; pointi < fixed.size(); ++pointi)
    {
        fixedCount += fixed[pointi] ? 1 : 0;
    }
    Info<< "[Zermelo] Curve optimisation: global TTF minimisation over "
        << route.size() << " vertices with " << fixedCount
        << " fixed baseline knots; initial TTF " << initialTime << " s."
        << endl;

    // Shortcuts between vertices of the same knot interval; knots are never
    // skipped
    {
        std::vector<Point2> shortRoute(1, route[0]);
        std::vector<bool> shortFixed(1, fixed[0]);
        std::vector<scalar> shortTimes;
        std::size_t pointi = 0;
        while (pointi + 1 < route.size())
        {
            std::size_t nextKnot = pointi + 1;
            while (!fixed[nextKnot])
            {
                ++nextKnot;
            }

            std::size_t target = pointi + 1;
            scalar targetTime = edgeTimes[pointi];
            for
            (
                std::size_t candidate = nextKnot;
                candidate > pointi + 1;
                --candidate
            )
            {
                scalar pathTime = 0;
                for (std::size_t edgei = pointi; edgei < candidate; ++edgei)
                {
                    pathTime += edgeTimes[edgei];
                }
                scalar directTime;
                if
                (
                    segmentIsClear(route[pointi], route[candidate])
                 && edgeTravelTime(route[pointi], route[candidate], directTime)
                 && directTime < pathTime - timeTolerance
                )
                {
                    target = candidate;
                    targetTime = directTime;
                    break;
                }
            }

            shortRoute.push_back(route[target]);
            shortFixed.push_back(fixed[target]);
            shortTimes.push_back(targetTime);
            pointi = target;
        }

        route.swap(shortRoute);
        fixed.swap(shortFixed);
        edgeTimes.swap(shortTimes);
        Info<< "[Zermelo] Curve optimisation shortcuts: " << route.size()
            << " vertices, TTF " << sumOf(edgeTimes) << " s." << endl;
    }

    label nextPercent = 0;
    reportProgress
    (
        "Curve optimisation",
        0,
        curveRefinementLevels_ + 1,
        nextPercent,
        1
    );

    static const scalar directions[8][2] =
    {
        {1, 0}, {0.70710678118654752, 0.70710678118654752},
        {0, 1}, {-0.70710678118654752, 0.70710678118654752},
        {-1, 0}, {-0.70710678118654752, -0.70710678118654752},
        {0, -1}, {0.70710678118654752, -0.70710678118654752}
    };

    for (label level = 0; level <= curveRefinementLevels_; ++level)
    {
        // Subdivision gives the curve freedom to bend with the flow
        if (level > 0)
        {
            std::vector<Point2> fineRoute(1, route[0]);
            std::vector<bool> fineFixed(1, fixed[0]);
            std::vector<scalar> fineTimes;
            for (std::size_t edgei = 0; edgei + 1 < route.size(); ++edgei)
            {
                const Point2& a = route[edgei];
                const Point2& b = route[edgei + 1];
                const Point2 middle(0.5*(a.x() + b.x()), 0.5*(a.y() + b.y()));
                scalar firstTime, secondTime;
                vector2D velocity;
                if
                (
                    route.size() + fineRoute.size() - 1 - edgei
                  < maxCurveVertices
                 && bg::distance(a, b) > 2*sampleSpacing_
                 && sampleFlow(middle, velocity)
                 && edgeTravelTime(a, middle, firstTime)
                 && edgeTravelTime(middle, b, secondTime)
                )
                {
                    fineRoute.push_back(middle);
                    fineFixed.push_back(false);
                    fineTimes.push_back(firstTime);
                    fineTimes.push_back(secondTime);
                }
                else
                {
                    fineTimes.push_back(edgeTimes[edgei]);
                }
                fineRoute.push_back(b);
                fineFixed.push_back(fixed[edgei + 1]);
            }
            route.swap(fineRoute);
            fixed.swap(fineFixed);
            edgeTimes.swap(fineTimes);
        }

        std::vector<scalar> steps(route.size(), 0);
        for (std::size_t pointi = 1; pointi + 1 < route.size(); ++pointi)
        {
            steps[pointi] =
                0.25
               *min
                (
                    bg::distance(route[pointi - 1], route[pointi]),
                    bg::distance(route[pointi], route[pointi + 1])
                );
        }

        label sweep = 0;
        for (; sweep < optimizationIterations_; ++sweep)
        {
            bool active = false;

            // Pattern-search relaxation of the free vertices
            for (std::size_t pointi = 1; pointi + 1 < route.size(); ++pointi)
            {
                if (fixed[pointi] || steps[pointi] < minStep)
                {
                    continue;
                }
                active = true;

                const Point2& before = route[pointi - 1];
                const Point2& after = route[pointi + 1];
                scalar bestTime =
                    edgeTimes[pointi - 1] + edgeTimes[pointi] - timeTolerance;
                bool moved = false;
                Point2 bestPoint(route[pointi]);
                scalar bestFirst = 0;
                scalar bestSecond = 0;
                for (label directioni = 0; directioni < 8; ++directioni)
                {
                    const Point2 candidate
                    (
                        route[pointi].x()
                      + steps[pointi]*directions[directioni][0],
                        route[pointi].y()
                      + steps[pointi]*directions[directioni][1]
                    );
                    scalar firstTime, secondTime;
                    vector2D velocity;
                    if
                    (
                        pointIsClear(candidate)
                     && sampleFlow(candidate, velocity)
                     && segmentIsClear(before, candidate)
                     && segmentIsClear(candidate, after)
                     && edgeTravelTime(before, candidate, firstTime)
                     && edgeTravelTime(candidate, after, secondTime)
                     && firstTime + secondTime < bestTime
                    )
                    {
                        bestTime = firstTime + secondTime;
                        bestPoint = candidate;
                        bestFirst = firstTime;
                        bestSecond = secondTime;
                        moved = true;
                    }
                }

                if (moved)
                {
                    route[pointi] = bestPoint;
                    edgeTimes[pointi - 1] = bestFirst;
                    edgeTimes[pointi] = bestSecond;
                }
                else
                {
                    steps[pointi] *= 0.5;
                }
            }

            // Free vertices that no longer pay off are removed
            for (std::size_t pointi = 1; pointi + 1 < route.size(); )
            {
                scalar directTime;
                if
                (
                    !fixed[pointi]
                 && segmentIsClear(route[pointi - 1], route[pointi + 1])
                 && edgeTravelTime
                    (
                        route[pointi - 1],
                        route[pointi + 1],
                        directTime
                    )
                 && directTime
                  < edgeTimes[pointi - 1] + edgeTimes[pointi] - timeTolerance
                )
                {
                    route.erase(route.begin() + pointi);
                    fixed.erase(fixed.begin() + pointi);
                    steps.erase(steps.begin() + pointi);
                    edgeTimes[pointi - 1] = directTime;
                    edgeTimes.erase(edgeTimes.begin() + pointi);
                }
                else
                {
                    ++pointi;
                }
            }

            if (!active)
            {
                break;
            }
        }

        Info<< "[Zermelo] Curve optimisation level " << level << '/'
            << curveRefinementLevels_ << ": " << route.size()
            << " vertices, TTF " << sumOf(edgeTimes) << " s after "
            << sweep << " sweeps." << endl;
        reportProgress
        (
            "Curve optimisation",
            level + 1,
            curveRefinementLevels_ + 1,
            nextPercent,
            1
        );
    }

    const scalar finalTime = sumOf(edgeTimes);
    Info<< "[Zermelo] Curve optimisation complete: TTF " << initialTime
        << " s -> " << finalTime << " s ("
        << 100*(initialTime - finalTime)/max(initialTime, VSMALL)
        << "% reduction)." << endl;
}


bool ZermeloTrjFull::buildTrajectory
(
    const point& start,
    const point& end,
    std::vector<point>& waypoints
) const
{
    Info<< "[Zermelo] Full Zermelo route: flow-aware optimisation between "
        << "the knots of the no-flow baseline." << endl;
    if (!UInterpolatorPtr_.valid())
    {
        Info<< "[Zermelo] Full Zermelo calculation cancelled: no velocity "
            << "field U is available." << endl;
        return false;
    }

    const Point2 start2(start.x(), start.y());
    const Point2 end2(end.x(), end.y());
    if (!pointIsClear(start2) || !pointIsClear(end2))
    {
        Info<< "[Zermelo] Route unreachable: an endpoint lies inside an "
            << "expanded obstacle." << endl;
        return false;
    }

    std::vector<point> baseline;
    if (!acquireBaselineKnots(baseline))
    {
        return false;
    }

    std::vector<Point2> knots;
    if (!verifyBaseline(baseline, knots))
    {
        return false;
    }

    scalar baselineLength = 0;
    for (std::size_t knoti = 1; knoti < knots.size(); ++knoti)
    {
        baselineLength += bg::distance(knots[knoti - 1], knots[knoti]);
    }
    if (baselineLength <= 1e3*geometryTolerance_)
    {
        waypoints.clear();
        waypoints.push_back(start);
        waypoints.push_back(end);
        return true;
    }

    sampleSpacing_ =
        flowSampleSpacing_ > 0
      ? flowSampleSpacing_
      : baselineLength/(4*flowSamplesAlong_);
    sampleSpacing_ = max(sampleSpacing_, 1e3*geometryTolerance_);
    Info<< "[Zermelo] Flow integration step " << sampleSpacing_
        << " m, device speed " << deviceSpeed_ << " m/s, U from time "
        << velocityTime_ << '.' << endl;

    scalar baselineTime = 0;
    const bool baselineFlyable =
        routeIsClear(knots) && routeTravelTime(knots, baselineTime);
    if (baselineFlyable)
    {
        Info<< "[Zermelo] No-flow baseline flown in U: TTF " << baselineTime
            << " s (still-fluid estimate " << baselineLength/deviceSpeed_
            << " s)." << endl;
    }
    else
    {
        Info<< "[Zermelo] The no-flow baseline is not flyable in U as it "
            << "stands (still-fluid estimate " << baselineLength/deviceSpeed_
            << " s)." << endl;
    }

    // Segment-by-segment Zermelo solutions between consecutive knots
    const std::size_t nSegments = knots.size() - 1;
    std::vector<Point2> route(1, knots[0]);
    std::vector<bool> fixed(1, true);
    label nextPercent = 0;
    reportProgress
    (
        "Segment-by-segment Zermelo solving",
        0,
        nSegments,
        nextPercent
    );
    for (std::size_t segmenti = 0; segmenti < nSegments; ++segmenti)
    {
        std::vector<Point2> path;
        if
        (
            !solveSegment
            (
                knots[segmenti],
                knots[segmenti + 1],
                segmenti,
                nSegments,
                path
            )
        )
        {
            Info<< "[Zermelo] Route unreachable: no feasible wind-corrected "
                << "path connects baseline knots " << segmenti << " and "
                << segmenti + 1 << " at device speed " << deviceSpeed_
                << " m/s." << endl;
            return false;
        }

        for (std::size_t pointi = 1; pointi < path.size(); ++pointi)
        {
            route.push_back(path[pointi]);
            fixed.push_back(pointi + 1 == path.size());
        }
        reportProgress
        (
            "Segment-by-segment Zermelo solving",
            segmenti + 1,
            nSegments,
            nextPercent
        );
    }

    scalar combinedTime = 0;
    if (!routeIsClear(route) || !routeTravelTime(route, combinedTime))
    {
        Info<< "[Zermelo] Route unreachable: the combined segment solutions "
            << "do not form a feasible wind-corrected path." << endl;
        return false;
    }
    Info<< "[Zermelo] Combined segment route: " << route.size()
        << " vertices, TTF " << combinedTime << " s." << endl;

    // Global optimisation of the continuous curve with fixed knots
    const std::vector<Point2> combinedRoute(route);
    optimizeCurve(route, fixed);

    scalar optimizedTime = 0;
    if
    (
        !routeIsClear(route)
     || !routeTravelTime(route, optimizedTime)
     || optimizedTime > combinedTime
    )
    {
        Info<< "[Zermelo] The optimised curve is not an improvement; the "
            << "combined segment route is kept." << endl;
        route = combinedRoute;
        optimizedTime = combinedTime;
    }

    waypoints.clear();
    for (std::size_t pointi = 0; pointi < route.size(); ++pointi)
    {
        waypoints.push_back
        (
            point(route[pointi].x(), route[pointi].y(), routeHeight_)
        );
    }
    waypoints.front() = start;
    waypoints.back() = end;

    Info<< "[Zermelo] Full Zermelo route complete: " << waypoints.size()
        << " waypoints through " << knots.size() << " baseline knots, TTF "
        << optimizedTime << " s";
    if (baselineFlyable)
    {
        Info<< " (baseline " << baselineTime << " s, "
            << 100*(baselineTime - optimizedTime)/max(baselineTime, VSMALL)
            << "% faster)";
    }
    Info<< '.' << endl;

    return true;
}

}
