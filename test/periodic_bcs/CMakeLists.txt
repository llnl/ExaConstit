####################################
# Periodic boundary conditions (src/periodic_bcs, theory: doc/periodic_bcs_theory.md)
####################################
# Part of the default suite: quick, and the only tests of the periodic boundary condition code.
# All in exaconstit_tests (test/exaconstit_tests.hpp).

# Box bounds, boundary attributes to faces, and the corner / edge / face classification of nodes,
# on hex and tet meshes of order 1 and 2 (suites HexAndTet/PeriodicBoxTest, PeriodicBoxNumbering)
exaconstit_add_test_sources(test_periodic_box.cpp)
foreach(_np 1 2 4)
    if(NOT _np GREATER EXACONSTIT_TEST_MAX_MPI_TASKS)
        blt_add_test(NAME          test_periodic_box_np${_np}
                     COMMAND       exaconstit_tests --gtest_filter=*PeriodicBox*
                     NUM_MPI_TASKS ${_np})
    endif()
endforeach()

# Dual multiplier basis and the crosspoint modification, for every drop pattern
# (suite MortarDualBasis; serial, no mesh)
exaconstit_add_test_sources(test_mortar_dual_basis.cpp)
blt_add_test(NAME          test_mortar_dual_basis
             COMMAND       exaconstit_tests --gtest_filter=MortarDualBasis.*
             NUM_MPI_TASKS 1)

