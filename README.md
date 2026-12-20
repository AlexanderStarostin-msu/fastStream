Trajectory analysis in the flow field. Application domain is city or marine navigation.

Folder structure
================
fslFoam - OpenFOAM app;

test - OpenFOAM cases set for fslFoam;

utils - visualization utilities used in the tests;


User cases
==========
##USER CASE 1: Drone navigation in an urban environment
![Workflow diagram](doc/schematic/CityTrajectoryWorkflow.jpg)

By Q4 2026, development has started on flow-assisted trajectory optimization. The current implementation constructs a trajectory using a visibility graph approach.
![Workflow diagram](doc/schematic/2026Q4CityWorkflowImplemented.jpg)
[Full Zermelo problem] (https://en.wikipedia.org/wiki/Zermelo%27s_navigation_problem) is under development.

##USER CASE 2: River boat navigation
Under development

##USER CASE 3: Rove submerssible navigation

##USER CASE 4: Drone navigation over complex terrain


Dependencies
============
[OpenFOAM-10](https://github.com/OpenFOAM/OpenFOAM-10)

