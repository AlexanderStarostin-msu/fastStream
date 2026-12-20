#ifndef ZermeloTrajectoryReader_H
#define ZermeloTrajectoryReader_H

#include "ZermeloTrajectory.H"
#include "fileName.H"
#include "string.H"

namespace Foam
{

// Reads the ASCII VTK polydata written by ZermeloTrajectoryWriter.
// Unlike the writer, reading failures are not fatal: callers (e.g. the
// full Zermelo generator checking for a baseline) decide how to proceed.
class ZermeloTrajectoryReader
{
public:
    static bool read
    (
        const fileName& vtkFile,
        std::vector<ZermeloTrajectory>& trajectories,
        string& reason
    );
};

}

#endif
