#ifndef ZermeloTrjFull_H
#define ZermeloTrjFull_H

#include "ZermeloTrjGen.H"
#include "ZermeloTrjNoFlow.H"

#include "autoPtr.H"
#include "interpolationCellPoint.H"
#include "meshSearch.H"
#include "volFields.H"

#include <string>
#include <vector>

namespace Foam
{

// Approximation of the full Zermelo navigation problem in the fixed route
// plane. The knots of the no-flow (visibility graph) baseline define the
// route topology; between consecutive knots a local flow-aware graph is
// searched for the minimum travel time (TTF) and the combined curve is
// optimised globally while the knots are kept fixed.
//
// The device keeps the planar speed deviceSpeed relative to the fluid and
// corrects its heading for the planar flow velocity w (wind correction): a
// straight track with the unit direction d is flown with the ground speed
//     g = sqrt(deviceSpeed^2 - (w x d)^2) + w & d,
// which is feasible only for |w x d| <= deviceSpeed and g > 0.
class ZermeloTrjFull
:
    public ZermeloTrjGen
{
public:
    //- Data suffix of the full generator ("full")
    static const word suffix;

private:
    // Configuration

        label nFlowSamplesAlong_;
        label nFlowSamplesAcross_;
        scalar corridorWidthRatio_;
        label maxCorridorExpansions_;
        scalar neighbourRadiusFactor_;
        scalar flowSampleSpacing_;
        label curveIterations_;
        label curveRefinementLevels_;

    // Flow data

        meshSearch search_;
        autoPtr<volVectorField> UPtr_;
        autoPtr<interpolationCellPoint<vector>> UInterpolatorPtr_;
        word velocityTimeName_;
        scalar maxFlowSpeed_;
        scalar domainTolerance_;
        scalar sampleSpacing_;

    // Baseline

        std::vector<point> baselineKnots_;
        std::vector<bool> relocatedKnots_;


    bool readVelocityField();

    bool readBaselineKnots
    (
        const fileName& vtkFile,
        std::vector<point>& knots,
        std::string& reason
    ) const;

    bool resolveBaseline
    (
        const fileName& outputDir,
        const ZermeloTrjNoFlow* baselineGenerator
    );

    void verifyBaseline();

    bool relocateKnot(const Point2& knot, Point2& relocated) const;

    //- Planar flow velocity at a route-plane position; false outside the
    //  CFD domain
    bool sampleFlow(const Point2& position, vector& velocity) const;

    //- As above, starting the cell search from seedCelli (updated)
    bool sampleFlow
    (
        const Point2& position,
        vector& velocity,
        label& seedCelli
    ) const;

    //- Wind-corrected travel time along a straight track; false if the
    //  track leaves the CFD domain or the flow cannot be compensated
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

    bool solveSegmentInCorridor
    (
        const Point2& start,
        const Point2& end,
        const scalar halfWidth,
        const label nAcross,
        std::vector<Point2>& path,
        label& nNodes
    ) const;

    bool solveSegment
    (
        const label segmenti,
        const Point2& start,
        const Point2& end,
        std::vector<Point2>& path
    ) const;

    void optimiseCurve
    (
        std::vector<Point2>& route,
        std::vector<bool>& fixed
    ) const;

protected:
    virtual bool buildTrajectory
    (
        const point& start,
        const point& end,
        std::vector<point>& waypoints
    ) const;

    //- Wind-corrected travel time (TTF) of the trajectory
    virtual scalar trajectoryTravelTime
    (
        const std::vector<point>& waypoints
    ) const;

    virtual word dataSuffix() const
    {
        return suffix;
    }

    virtual std::string trajectoryTitle() const;

public:
    ZermeloTrjFull
    (
        const fvMesh& mesh,
        const dictionary& inputDict,
        const dictionary& generatorDict
    );

    virtual ~ZermeloTrjFull();

    using ZermeloTrjGen::generate;

    //- Generate the full Zermelo route into outputDir (postProcessing).
    //  baselineGenerator: no-flow generator already run in this session
    //  whose in-memory knots are reused; nullptr to use the baseline file
    //  or, with a ZermeloTrjNoFlow block, a new no-flow calculation.
    void generate
    (
        const fileName& outputDir,
        const ZermeloTrjNoFlow* baselineGenerator = nullptr
    );
};

}

#endif
