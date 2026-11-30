// Unstructured tet mesh of the unit cube whose opposite faces do NOT match (periodic BC
// regression decks). Boundary attributes follow ExaConstit's auto-mesh convention:
// 1 z0, 2 x0, 3 y0, 4 z1, 5 x1, 6 y1. Regenerate with
//     gmsh -3 -format msh22 periodic_tet_nonmatching.geo -o periodic_tet_nonmatching.msh
SetFactory("OpenCASCADE");
Box(1) = {0, 0, 0, 1, 1, 1};
// OpenCASCADE box faces: 1 x0, 2 x1, 3 y0, 4 y1, 5 z0, 6 z1
Physical Surface(1) = {5};
Physical Surface(2) = {1};
Physical Surface(3) = {3};
Physical Surface(4) = {6};
Physical Surface(5) = {2};
Physical Surface(6) = {4};
Physical Volume(1) = {1};
// Element size graded along all three axes, so that every pair of opposite faces is meshed
// differently (non-matching)
Field[1] = MathEval;
Field[1].F = "0.17 + 0.12*x + 0.07*y + 0.04*z";
Background Field = 1;
Mesh.MeshSizeExtendFromBoundary = 0;
Mesh.MeshSizeFromPoints = 0;
Mesh.MeshSizeFromCurvature = 0;
Mesh.Algorithm3D = 1;
Mesh.RandomSeed = 1;
