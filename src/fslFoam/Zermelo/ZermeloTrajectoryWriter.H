#ifndef ZermeloTrajectoryWriter_H
#define ZermeloTrajectoryWriter_H

#include "ZermeloTrajectory.H"
#include "fileName.H"
#include "string.H"
#include "word.H"

namespace Foam
{

class ZermeloTrajectoryWriter
{
public:
    // Output files are marked with the generator suffix, e.g.
    // zermelo-no-flow-tracks.vtk or zermelo-full-tracks.vtk
    static fileName tracksFile
    (
        const fileName& outputDir,
        const word& suffix
    );

    static fileName linesFile
    (
        const fileName& outputDir,
        const word& suffix
    );

    // The description is written to the VTK title line as
    // "Zermelo <description> trajectories"
    static void write
    (
        const fileName& tracksVtk,
        const fileName& linesVtk,
        const std::vector<ZermeloTrajectory>& trajectories,
        const string& description = "no-flow"
    );
};

}

#endif
