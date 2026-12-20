#ifndef ZermeloTrjFull_H
#define ZermeloTrjFull_H

#include "ZermeloTrjGen.H"
#include "fileName.H"
#include "interpolationCellPoint.H"
#include "vector2D.H"
#include "volFields.H"

namespace Foam
{

// Approximates the full Zermelo navigation problem in the CFD flow field U.
//
// The knots (waypoints) of the no-flow visibility-graph trajectory are the
// mandatory route vertices. Between every pair of consecutive knots a local
// flow-aware graph (knots, obstacle vertices and flow-sampling points) is
// searched for the minimum travel time, where every straight edge is flown
// with the Zermelo heading that keeps the ground track on the edge. Edges
// must stay inside the CFD mesh because the flow is unknown outside it.
// The segment solutions are joined and the whole curve is then optimised for
// the minimum time to fly (TTF) while the knots stay fixed.
//
// Optional ZermeloTrjFull entries (besides deviceSpeed and variableHeight):
//     flowSamplesAlong        16   lattice intervals along a knot segment
//     flowSamplesAcross        9   lattice lines across a knot segment
//     corridorHalfWidthRatio 0.5   lattice half width / knot segment length
//     flowSampleSpacing      auto  flow integration step along route edges
//     optimizationIterations 100   curve relaxation sweeps per refinement
//     curveRefinementLevels    2   curve subdivisions during optimisation
class ZermeloTrjFull
:
    public ZermeloTrjGen
{
    fileName outputDir_;
    label flowSamplesAlong_;
    label flowSamplesAcross_;
    scalar corridorHalfWidthRatio_;
    scalar flowSampleSpacing_;
    label optimizationIterations_;
    label curveRefinementLevels_;

    bool baselineProvided_;
    std::vector<point> providedBaseline_;

    word velocityTime_;
    autoPtr<volVectorField> UPtr_;
    autoPtr<interpolationCellPoint<vector>> UInterpolatorPtr_;

    mutable scalar sampleSpacing_;

    void readVelocityField();

    bool acquireBaselineKnots(std::vector<point>& knots) const;

    bool readBaselineFile
    (
        const fileName& baselineFile,
        std::vector<point>& knots,
        string& reason
    ) const;

    bool verifyBaseline
    (
        const std::vector<point>& baseline,
        std::vector<Point2>& knots
    ) const;

    bool relocateKnot(const Point2& knot, Point2& relocated) const;

    bool sampleFlow(const Point2& position, vector2D& velocity) const;

    bool edgeTravelTime
    (
        const Point2& start,
        const Point2& end,
        scalar& travelTime
    ) const;

    bool routeTravelTime
    (
        const std::vector<Point2>& route,
        scalar& travelTime
    ) const;

    bool solveSegment
    (
        const Point2& start,
        const Point2& end,
        const std::size_t segmenti,
        const std::size_t nSegments,
        std::vector<Point2>& path
    ) const;

    void optimizeCurve
    (
        std::vector<Point2>& route,
        std::vector<bool>& fixed
    ) const;

    bool routeIsClear(const std::vector<Point2>& route) const;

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

    virtual string trajectoryDescription() const;

public:
    ZermeloTrjFull
    (
        const fvMesh& mesh,
        const dictionary& inputDict,
        const dictionary& generatorDict,
        const fileName& outputDir
    );

    virtual ~ZermeloTrjFull();

    // Use the knots of a no-flow trajectory computed in the same run instead
    // of the serialized baseline file; an empty list means that the no-flow
    // generator found no route
    void setBaselineKnots(const std::vector<point>& knots);
};

}

#endif
