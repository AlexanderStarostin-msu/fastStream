#include "ZermeloTrajectoryReader.H"

#include <cmath>
#include <fstream>
#include <string>

namespace Foam
{

bool ZermeloTrajectoryReader::read
(
    const fileName& vtkFile,
    std::vector<ZermeloTrajectory>& trajectories,
    string& reason
)
{
    trajectories.clear();

    std::ifstream input(vtkFile.c_str());
    if (!input)
    {
        reason = "the file could not be opened";
        return false;
    }

    std::string line;
    std::getline(input, line);
    if (line.find("vtk DataFile") == std::string::npos)
    {
        reason = "the file is not a VTK legacy file";
        return false;
    }

    std::vector<point> points;
    std::vector<std::vector<label>> lines;
    bool hasPoints = false;
    bool hasLines = false;
    bool isAscii = false;
    bool isPolyData = false;

    std::string token;
    while (input >> token)
    {
        if (token == "ASCII")
        {
            isAscii = true;
        }
        else if (token == "DATASET")
        {
            std::string datasetType;
            input >> datasetType;
            isPolyData = datasetType == "POLYDATA";
        }
        else if (token == "POINTS")
        {
            label count = -1;
            std::string valueType;
            input >> count >> valueType;
            if (!input || count < 0)
            {
                reason = "the POINTS header is invalid";
                return false;
            }
            points.resize(count);
            for (label pointi = 0; pointi < count; ++pointi)
            {
                input
                    >> points[pointi].x()
                    >> points[pointi].y()
                    >> points[pointi].z();
            }
            if (!input)
            {
                reason = "the POINTS section is incomplete or not numeric";
                return false;
            }
            hasPoints = true;
        }
        else if (token == "LINES")
        {
            label count = -1;
            label totalSize = -1;
            input >> count >> totalSize;
            if (!input || count < 0 || totalSize < 0)
            {
                reason = "the LINES header is invalid";
                return false;
            }
            lines.resize(count);
            label readSize = 0;
            for (label linei = 0; linei < count; ++linei)
            {
                label pointCount = -1;
                input >> pointCount;
                if (!input || pointCount < 0)
                {
                    reason = "the LINES section is invalid";
                    return false;
                }
                lines[linei].resize(pointCount);
                for (label pointi = 0; pointi < pointCount; ++pointi)
                {
                    input >> lines[linei][pointi];
                }
                readSize += pointCount + 1;
            }
            if (!input || readSize != totalSize)
            {
                reason = "the LINES section is incomplete";
                return false;
            }
            hasLines = true;
        }
        else if (token == "CELL_DATA" || token == "POINT_DATA")
        {
            // Metadata (trajectory_id, length, travel_time) is not needed
            // to reconstruct the trajectory geometry.
            break;
        }
    }

    if (!isAscii || !isPolyData)
    {
        reason = "the file is not ASCII VTK polydata";
        return false;
    }
    if (!hasPoints || !hasLines)
    {
        reason = "the file has no POINTS or no LINES section";
        return false;
    }

    for (std::size_t linei = 0; linei < lines.size(); ++linei)
    {
        ZermeloTrajectory trajectory;
        trajectory.trajectoryId = linei;
        for
        (
            std::size_t pointi = 0;
            pointi < lines[linei].size();
            ++pointi
        )
        {
            const label id = lines[linei][pointi];
            if
            (
                id < 0
             || static_cast<std::size_t>(id) >= points.size()
            )
            {
                reason = "the LINES section references an invalid point";
                trajectories.clear();
                return false;
            }
            const point& position = points[id];
            if
            (
                !std::isfinite(position.x())
             || !std::isfinite(position.y())
             || !std::isfinite(position.z())
            )
            {
                reason = "the trajectory contains non-finite coordinates";
                trajectories.clear();
                return false;
            }
            trajectory.waypoints.push_back(position);
        }

        if (!trajectory.waypoints.empty())
        {
            trajectory.start = trajectory.waypoints.front();
            trajectory.end = trajectory.waypoints.back();
        }
        for
        (
            std::size_t pointi = 1;
            pointi < trajectory.waypoints.size();
            ++pointi
        )
        {
            trajectory.length +=
                mag
                (
                    trajectory.waypoints[pointi]
                  - trajectory.waypoints[pointi - 1]
                );
        }
        trajectories.push_back(trajectory);
    }

    return true;
}

}
