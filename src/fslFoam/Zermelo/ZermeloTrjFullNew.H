#ifndef ZermeloTrjFull_H
#define ZermeloTrjFull_H

#include "ZermeloTrjGen.H"
#include "meshSearch.H"
#include "volFields.H"

namespace Foam
{

class ZermeloTrjFull
:
    public ZermeloTrjGen
{
    const volVectorField& velocity_;
    meshSearch meshSearch_;
    fileName baselineTracks_;
    fileName baselineLines_;
    std::vector<point> baselineWaypoints_;
    bool baselineAvailable_;

    bool loadBaseline(std::vector<point>& waypoints) const;
    bool prepareBaseline();
    bool segmentTravelTime
    (
        const point& start,
        const point& end,
        scalar& travelTime
    ) const;
    bool buildSegmentTrajectory
    (
        const point& start,
        const point& end,
        std::vector<point>& waypoints
    ) const;
    bool optimizePath(std::vector<point>& waypoints) const;
    scalar obstaclePenetrationDepth(const Point2& position) const;
    scalar segmentObstaclePenetrationDepth
    (
        const point& start,
        const point& end
    ) const;
    void reportClearanceViolations
    (
        const std::vector<point>& waypoints
    ) const;

protected:
    virtual bool buildTrajectory
    (
        const point& start,
        const point& end,
        std::vector<point>& waypoints
    ) const;

    virtual scalar trajectoryTravelTime
    (
        const std::vector<point>& waypoints
    ) const;

public:
    ZermeloTrjFull
    (
        const fvMesh& mesh,
        const dictionary& inputDict,
        const dictionary& generatorDict,
        const volVectorField& velocity,
        const fileName& baselineTracks,
        const fileName& baselineLines
    );
};

}

#endif
