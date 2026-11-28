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

# SparseExchange, the NBX message exchange of the setup rendezvous (suite SparseExchange)
exaconstit_add_test_sources(test_sparse_exchange.cpp)
foreach(_np 1 3 4)
    if(NOT _np GREATER EXACONSTIT_TEST_MAX_MPI_TASKS)
        blt_add_test(NAME          test_sparse_exchange_np${_np}
                     COMMAND       exaconstit_tests --gtest_filter=SparseExchange.*
                     NUM_MPI_TASKS ${_np})
    endif()
endforeach()

# The periodic surface (linear face elements, box-edge segments, MFEM index maps) and the mortar
# pairing rendezvous, on matching and non-matching hex / tet meshes of order 1 and 2, both DOF
# orderings (suite Meshes/MortarPairingTest)
exaconstit_add_test_sources(test_mortar_pairing.cpp)
foreach(_np 1 2 3 4 6)
    if(NOT _np GREATER EXACONSTIT_TEST_MAX_MPI_TASKS)
        blt_add_test(NAME          test_mortar_pairing_np${_np}
                     COMMAND       exaconstit_tests --gtest_filter=*MortarPairing*
                     NUM_MPI_TASKS ${_np})
    endif()
endforeach()

# The assembled constraint matrix C = [-D | A^m]: constant and linear reproduction, C u = 0 for
# periodic fields on matching meshes, expected rows for full and partial periodicity masks, on hex
# / tet meshes of order 1 and 2, matching and non-matching, both orderings (suite
# Meshes/MortarAssemblyTest)
exaconstit_add_test_sources(test_mortar_assembly.cpp)
foreach(_np 1 2 3 4)
    if(NOT _np GREATER EXACONSTIT_TEST_MAX_MPI_TASKS)
        blt_add_test(NAME          test_mortar_assembly_np${_np}
                     COMMAND       exaconstit_tests --gtest_filter=*MortarAssembly*
                     NUM_MPI_TASKS ${_np})
    endif()
endforeach()

# PeriodicConstraints: corner pins per mask, non-empty rows, C v = g for affine velocities,
# exact F_bar from the corners, mask round trip (suites Meshes/PeriodicConstraintsTest,
# PeriodicConstraintsReport)
exaconstit_add_test_sources(test_periodic_constraints.cpp)
foreach(_np 1 2 3 4)
    if(NOT _np GREATER EXACONSTIT_TEST_MAX_MPI_TASKS)
        blt_add_test(NAME          test_periodic_constraints_np${_np}
                     COMMAND       exaconstit_tests --gtest_filter=*PeriodicConstraints*
                     NUM_MPI_TASKS ${_np})
    endif()
endforeach()

