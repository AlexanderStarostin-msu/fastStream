#include "ZermeloTrjFull.H"
#include "ZermeloTrjNoFlow.H"
#include "error.H"
#include "OSspecific.H"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <limits>
#include <string>

namespace Foam
{

namespace bg = boost::geometry;

namespace
{

bool readVtkLine
(
    const fileName& vtkFile,
    std::vector<point>& waypoints
)
{
    std::ifstream vtk(vtkFile.c_str());
    if (!vtk)
    {
        return false;
    }

    std::string token;
    std::size_t pointCount = 0;
    while (vtk >> token && token != "POINTS")
    {}
    std::string dataType;
    if (!(vtk >> pointCount >> dataType) || pointCount < 2)
    {
        return false;
    }

    std::vector<point> points(pointCount);
    for (std::size_t pointi = 0; pointi < pointCount; ++pointi)
    {
        scalar x, y, z;
        if (!(vtk >> x >> y >> z))
        {
            return false;
        }
        points[pointi] = point(x, y, z);
    }

    std::size_t lineCount = 0;
    std::size_t totalLineSize = 0;
    while (vtk >> token && token != "LINES")
    {}
    if (!(vtk >> lineCount >> totalLineSize) || lineCount != 1)
    {
        return false;
    }

    std::size_t linePointCount = 0;
    if
    (
        !(vtk >> linePointCount)
     || linePointCount < 2
     || linePointCount > pointCount
     || totalLineSize != linePointCount + 1
    )
    {
        return false;
    }
    waypoints.clear();
    waypoints.reserve(linePointCount);
    for (std::size_t pointi = 0; pointi < linePointCount; ++pointi)
    {
        std::size_t pointIndex = 0;
        if (!(vtk >> pointIndex) || pointIndex >= points.size())
        {
            waypoints.clear();
            return false;
        }
        waypoints.push_back(points[pointIndex]);
    }
    return true;
}


}


ZermeloTrjFull::ZermeloTrjFull
(
    const fvMesh& mesh,
    const dictionary& inputDict,
    const dictionary& generatorDict,
    const volVectorField& velocity,
    const fileName& baselineTracks,
    const fileName& baselineLines
)
:
    ZermeloTrjGen(mesh, inputDict, generatorDict, false, "full"),
    velocity_(velocity),
    meshSearch_(mesh),
    baselineTracks_(baselineTracks),
    baselineLines_(baselineLines),
    baselineWaypoints_(),
    baselineAvailable_(false)
{
    baselineAvailable_ = prepareBaseline();
}


bool ZermeloTrjFull::loadBaseline(std::vector<point>& waypoints) const
{
    if (!readVtkLine(baselineTracks_, waypoints))
    {
        return false;
    }
    if
    (
        mag(waypoints.front() - startPoint_) > geometryTolerance_
     || mag(waypoints.back() - endPoint_) > geometryTolerance_
    )
    {
        return false;
    }

    for (std::size_t pointi = 0; pointi < waypoints.size(); ++pointi)
    {
        const point& position = waypoints[pointi];
        if
        (
            !std::isfinite(position.x())
         || !std::isfinite(position.y())
         || !std::isfinite(position.z())
         || mag(position.z() - routeHeight_) > geometryTolerance_
        )
        {
            return false;
        }
    }
    return true;
}


bool ZermeloTrjFull::prepareBaseline()
{
    Info<< "[Zermelo] Verifying the no-flow baseline trajectory." << endl;
    if (loadBaseline(baselineWaypoints_))
    {
        Info<< "[Zermelo] Reusing valid no-flow baseline with "
            << baselineWaypoints_.size() << " knots." << endl;
        return true;
    }

    if (!inputDict_.found("ZermeloTrjNoFlow"))
    {
        Info<< "[Zermelo] No valid baseline was found and "
            << "ZermeloTrjNoFlow is not configured; refusing to launch "
            << "no-flow trajectory generation." << endl;
        return false;
    }

    Info<< "[Zermelo] No valid baseline was found; generating one because "
        << "ZermeloTrjNoFlow is configured." << endl;
    const dictionary& noFlowDict =
        inputDict_.subDict("ZermeloTrjNoFlow");
    ZermeloTrjNoFlow noFlow(mesh_, inputDict_, noFlowDict);
    noFlow.generate(baselineTracks_, baselineLines_);
    baselineWaypoints_ = noFlow.trajectoryWaypoints();
    if (baselineWaypoints_.size() < 2)
    {
        Info<< "[Zermelo] No-flow baseline is unreachable; full route "
            << "generation is unavailable." << endl;
        return false;
    }
    return true;
}


bool ZermeloTrjFull::segmentTravelTime
(
    const point& start,
    const point& end,
    scalar& travelTime
) const
{
    const vector displacement(end - start);
    const scalar length = mag(displacement);
    if (length <= geometryTolerance_)
    {
        travelTime = 0;
        return true;
    }

    const vector direction = displacement/length;
    const label sampleCount = 16;
    const scalar sampleLength = length/sampleCount;
    travelTime = 0;
    for (label samplei = 0; samplei < sampleCount; ++samplei)
    {
        const scalar fraction = (samplei + 0.5)/sampleCount;
        const point sample(start + fraction*displacement);
        const label celli = meshSearch_.findCell(sample);
        if (celli < 0)
        {
            return false;
        }

        const vector wind
        (
            velocity_[celli].x(),
            velocity_[celli].y(),
            0 // TODO: Add z component but only for the mode freeHeight
        );
        const scalar parallelWind = wind & direction;
        const vector crossWind(wind - parallelWind*direction);
        const scalar crossWindMagnitude = mag(crossWind);
        if (crossWindMagnitude > deviceSpeed_ + SMALL)
        {
            return false;
        }
        const scalar groundSpeed =
            parallelWind
          + Foam::sqrt
            (
                max
                (
                    scalar(0),
                    sqr(deviceSpeed_) - sqr(crossWindMagnitude)
                )
            );
        if (!(groundSpeed > VSMALL) || !std::isfinite(groundSpeed))
        {
            return false;
        }
        travelTime += sampleLength/groundSpeed;
    }
    return std::isfinite(travelTime);
}


bool ZermeloTrjFull::buildTrajectory
(
    const point& start,
    const point& end,
    std::vector<point>& waypoints
) const
{
    if (!baselineAvailable_ || baselineWaypoints_.size() < 2)
    {
        return false;
    }

    if
    (
        mag(baselineWaypoints_.front() - start) > geometryTolerance_
     || mag(baselineWaypoints_.back() - end) > geometryTolerance_
    )
    {
        WarningInFunction
            << "Baseline endpoints do not match the configured route "
            << "endpoints; refusing to optimize inconsistent route knots."
            << endl;
        return false;
    }

    waypoints.clear();
    scalar optimizedTravelTime = 0;
    const std::size_t segmentCount = baselineWaypoints_.size() - 1;
    Info<< "[Zermelo] Optimizing " << segmentCount
        << " consecutive baseline-knot segments." << endl;

    for (std::size_t segmenti = 0; segmenti < segmentCount; ++segmenti)
    {
        std::vector<point> segmentWaypoints;
        Info<< "[Zermelo] Solving baseline segment "
            << (segmenti + 1) << '/' << segmentCount << " from "
            << baselineWaypoints_[segmenti] << " to "
            << baselineWaypoints_[segmenti + 1] << '.' << endl;
        if
        (
            !buildSegmentTrajectory
            (
                baselineWaypoints_[segmenti],
                baselineWaypoints_[segmenti + 1],
                segmentWaypoints
            )
        )
        {
            Info<< "[Zermelo] No feasible wind-aware connection for "
                << "baseline segment " << (segmenti + 1) << '/'
                << segmentCount << '.' << endl;
            waypoints.clear();
            return false;
        }

        scalar segmentTime = trajectoryTravelTime(segmentWaypoints);
        optimizedTravelTime += segmentTime;
        const std::size_t firstNewPoint = waypoints.empty() ? 0 : 1;
        waypoints.insert
        (
            waypoints.end(),
            segmentWaypoints.begin() + firstNewPoint,
            segmentWaypoints.end()
        );
    }

    Info<< "[Zermelo] All baseline knots were preserved in order. "
        << "Combined optimized travel time=" << optimizedTravelTime
        << " s across " << segmentCount << " segments." << endl;
    reportClearanceViolations(waypoints);
    return waypoints.size() >= 2;
}


bool ZermeloTrjFull::buildSegmentTrajectory
(
    const point& start,
    const point& end,
    std::vector<point>& waypoints
) const
{
    Info<< "[Zermelo] Optimizing the direct connection between consecutive "
        << "baseline knots using local flow velocity." << endl;
    std::vector<point> path(2);
    path.front() = start;
    path.back() = end;
    if (!optimizePath(path))
    {
        Info<< "[Zermelo] No feasible flow-aware connection exists between "
            << "these baseline knots." << endl;
        return false;
    }
    waypoints.swap(path);
    return true;
}


bool ZermeloTrjFull::optimizePath(std::vector<point>& waypoints) const
{
    if (mag(waypoints.back() - waypoints.front()) <= geometryTolerance_)
    {
        return true;
    }

    const std::size_t subdivisionsPerEdge = 12;
    std::vector<point> refinedPath;
    refinedPath.push_back(waypoints.front());
    for (std::size_t edgei = 1; edgei < waypoints.size(); ++edgei)
    {
        const point displacement(waypoints[edgei] - waypoints[edgei - 1]);
        for
        (
            std::size_t subdivision = 1;
            subdivision <= subdivisionsPerEdge;
            ++subdivision
        )
        {
            const scalar fraction =
                static_cast<scalar>(subdivision)/subdivisionsPerEdge;
            refinedPath.push_back
            (
                subdivision == subdivisionsPerEdge
              ? waypoints[edgei]
              : waypoints[edgei - 1] + fraction*displacement
            );
        }
    }

    const point boundsMin(mesh_.bounds().min());
    const point boundsMax(mesh_.bounds().max());
    scalar step =
        min
        (
            max
            (
                boundsMax.x() - boundsMin.x(),
                boundsMax.y() - boundsMin.y()
            )/16,
            mag(waypoints.back() - waypoints.front())/4
        );
    if (!(step > geometryTolerance_))
    {
        return false;
    }

    const scalar directions[16][2] =
    {
        {1, 0},
        {0.9238795325112867, 0.3826834323650898},
        {0.7071067811865475, 0.7071067811865475},
        {0.3826834323650898, 0.9238795325112867},
        {0, 1},
        {-0.3826834323650898, 0.9238795325112867},
        {-0.7071067811865475, 0.7071067811865475},
        {-0.9238795325112867, 0.3826834323650898},
        {-1, 0},
        {-0.9238795325112867, -0.3826834323650898},
        {-0.7071067811865475, -0.7071067811865475},
        {-0.3826834323650898, -0.9238795325112867},
        {0, -1},
        {0.3826834323650898, -0.9238795325112867},
        {0.7071067811865475, -0.7071067811865475},
        {0.9238795325112867, -0.3826834323650898}
    };

    Info<< "[Zermelo] Optimizing curve points against local flow travel "
        << "time while preserving obstacle clearance." << endl;
    for (label scalei = 0; scalei < 10; ++scalei)
    {
        bool improved = true;
        label sweep = 0;
        while (improved && sweep < 10)
        {
            improved = false;
            ++sweep;
            for
            (
                std::size_t pointi = 1;
                pointi + 1 < refinedPath.size();
                ++pointi
            )
            {
                point& current = refinedPath[pointi];
                scalar currentCost =
                    std::numeric_limits<scalar>::max();
                scalar previousTime = 0;
                scalar nextTime = 0;
                const Point2 previousPosition
                (
                    refinedPath[pointi - 1].x(),
                    refinedPath[pointi - 1].y()
                );
                const Point2 currentPosition(current.x(), current.y());
                const Point2 nextPosition
                (
                    refinedPath[pointi + 1].x(),
                    refinedPath[pointi + 1].y()
                );
                if
                (
                    pointIsClear(currentPosition)
                 && segmentIsClearFromEndpoints
                    (previousPosition, currentPosition)
                 && segmentIsClearFromEndpoints
                    (currentPosition, nextPosition)
                 && segmentTravelTime
                    (
                        refinedPath[pointi - 1],
                        current,
                        previousTime
                    )
                 && segmentTravelTime
                    (
                        current,
                        refinedPath[pointi + 1],
                        nextTime
                    )
                )
                {
                    currentCost = previousTime + nextTime;
                }
                point bestPosition(current);
                scalar bestCost = currentCost;
                for (label directioni = 0; directioni < 16; ++directioni)
                {
                    const point candidate
                    (
                        current.x() + step*directions[directioni][0],
                        current.y() + step*directions[directioni][1],
                        routeHeight_
                    );
                    const Point2 candidate2(candidate.x(), candidate.y());
                    if
                    (
                        !pointIsClear(candidate2)
                     || !segmentIsClearFromEndpoints
                        (
                            Point2(refinedPath[pointi - 1].x(),
                                refinedPath[pointi - 1].y()),
                            candidate2
                        )
                     || !segmentIsClearFromEndpoints
                        (
                            candidate2,
                            Point2(refinedPath[pointi + 1].x(),
                                refinedPath[pointi + 1].y())
                        )
                    )
                    {
                        continue;
                    }

                    scalar candidatePreviousTime = 0;
                    scalar candidateNextTime = 0;
                    if
                    (
                        !segmentTravelTime
                        (
                            refinedPath[pointi - 1],
                            candidate,
                            candidatePreviousTime
                        )
                     || !segmentTravelTime
                        (
                            candidate,
                            refinedPath[pointi + 1],
                            candidateNextTime
                        )
                    )
                    {
                        continue;
                    }

                    const scalar candidateCost =
                        candidatePreviousTime + candidateNextTime;
                    if (candidateCost + VSMALL < bestCost)
                    {
                        bestCost = candidateCost;
                        bestPosition = candidate;
                    }
                }

                if (bestCost + VSMALL < currentCost)
                {
                    current = bestPosition;
                    improved = true;
                }
            }
        }

        Info<< "[Zermelo] Curve optimization scale "
            << (scalei + 1) << "/10 complete; step=" << step << " m."
            << endl;
        step *= 0.5;
    }

    for (std::size_t pointi = 1; pointi < refinedPath.size(); ++pointi)
    {
        scalar segmentTime = 0;
        if
        (
            !segmentTravelTime
            (
                refinedPath[pointi - 1],
                refinedPath[pointi],
                segmentTime
            )
        )
        {
            Info<< "[Zermelo] Direct curve optimization did not find a "
                << "wind-feasible connection." << endl;
            return false;
        }
    }

    waypoints.swap(refinedPath);
    Info<< "[Zermelo] Curve optimization complete: "
        << waypoints.size() << " output points, total travel time "
        << trajectoryTravelTime(waypoints) << " s." << endl;
    return true;
}


scalar ZermeloTrjFull::obstaclePenetrationDepth
(
    const Point2& position
) const
{
    scalar maximumDepth = 0;
    for
    (
        std::size_t polyi = 0;
        polyi < bufferedObstacles_.size();
        ++polyi
    )
    {
        const Polygon2& polygon = bufferedObstacles_[polyi];
        if (!bg::within(position, polygon))
        {
            continue;
        }

        scalar boundaryDistance = std::numeric_limits<scalar>::max();
        for
        (
            std::size_t edgei = 0;
            edgei + 1 < polygon.outer().size();
            ++edgei
        )
        {
            boundaryDistance = min
            (
                boundaryDistance,
                bg::distance
                (
                    position,
                    Segment2(polygon.outer()[edgei],
                        polygon.outer()[edgei + 1])
                )
            );
        }
        for
        (
            std::size_t ringi = 0;
            ringi < polygon.inners().size();
            ++ringi
        )
        {
            const Polygon2::ring_type& ring = polygon.inners()[ringi];
            for
            (
                std::size_t edgei = 0;
                edgei + 1 < ring.size();
                ++edgei
            )
            {
                boundaryDistance = min
                (
                    boundaryDistance,
                    bg::distance
                    (
                        position,
                        Segment2(ring[edgei], ring[edgei + 1])
                    )
                );
            }
        }
        maximumDepth = max(maximumDepth, boundaryDistance);
    }
    return maximumDepth;
}


scalar ZermeloTrjFull::segmentObstaclePenetrationDepth
(
    const point& start,
    const point& end
) const
{
    const vector displacement(end - start);
    const scalar length = mag(displacement);
    const label sampleCount = max
    (
        label(32),
        static_cast<label>(std::ceil(length/max(geometryTolerance_, 0.25)))
    );
    scalar maximumDepth = 0;
    for (label samplei = 0; samplei <= sampleCount; ++samplei)
    {
        const scalar fraction =
            static_cast<scalar>(samplei)/sampleCount;
        const point sample(start + fraction*displacement);
        maximumDepth = max
        (
            maximumDepth,
            obstaclePenetrationDepth(Point2(sample.x(), sample.y()))
        );
    }
    return maximumDepth;
}


void ZermeloTrjFull::reportClearanceViolations
(
    const std::vector<point>& waypoints
) const
{
    std::size_t violatingWaypoints = 0;
    std::size_t violatingSegments = 0;
    scalar maximumPenetration = 0;
    for (std::size_t pointi = 0; pointi < waypoints.size(); ++pointi)
    {
        const scalar depth =
            obstaclePenetrationDepth
            (
                Point2(waypoints[pointi].x(), waypoints[pointi].y())
            );
        if (depth > geometryTolerance_)
        {
            ++violatingWaypoints;
            maximumPenetration = max(maximumPenetration, depth);
        }

        if (pointi > 0)
        {
            const scalar segmentDepth =
                segmentObstaclePenetrationDepth
                (
                    waypoints[pointi - 1],
                    waypoints[pointi]
                );
            if (segmentDepth > geometryTolerance_)
            {
                ++violatingSegments;
                maximumPenetration = max(maximumPenetration, segmentDepth);
            }
        }
    }

    if (violatingWaypoints || violatingSegments)
    {
        WarningInFunction
            << "Optimized route clearance summary: "
            << violatingWaypoints << " waypoint(s) and "
            << violatingSegments << " segment(s) penetrate expanded "
            << "obstacles; maximum estimated penetration is "
            << maximumPenetration << " m." << endl;
    }
    else
    {
        Info<< "[Zermelo] Optimized route clearance summary: no expanded "
            << "obstacle penetration detected." << endl;
    }
}


scalar ZermeloTrjFull::trajectoryTravelTime
(
    const std::vector<point>& waypoints
) const
{
    scalar totalTime = 0;
    for (std::size_t pointi = 1; pointi < waypoints.size(); ++pointi)
    {
        scalar segmentTime = 0;
        if
        (
            !segmentTravelTime
            (
                waypoints[pointi - 1],
                waypoints[pointi],
                segmentTime
            )
        )
        {
            FatalErrorInFunction
                << "The optimized Zermelo route contains an infeasible "
                << "wind segment"
                << exit(FatalError);
        }
        totalTime += segmentTime;
    }
    return totalTime;
}

}
