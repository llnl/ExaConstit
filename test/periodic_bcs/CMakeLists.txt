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

# Patch tests of the whole saddle-point system on linear elasticity (homogeneous, strip and
# checkerboard RVEs, matching and non-matching faces, hex / tet, order 1 / 2), compared with the old
# prototype's results where they exist (suite Cases/PeriodicPatchTest)
exaconstit_add_test_sources(test_periodic_patch.cpp)
foreach(_np 1 2 4)
    if(NOT _np GREATER EXACONSTIT_TEST_MAX_MPI_TASKS)
        blt_add_test(NAME          test_periodic_patch_np${_np}
                     COMMAND       exaconstit_tests --gtest_filter=*PeriodicPatch*
                     NUM_MPI_TASKS ${_np})
    endif()
endforeach()

# The whole driver with periodic BCs, on 1 and 2 ranks (mechanics, then compare_avg_stress.py):
#   periodic_voce_ea  125 Voce grains, fully periodic, 5 steps; reference checked against the
#                     mortar_pbcs prototype to its Newton tolerance
#   periodic_voce_full the same RVE with full assembly, GMRES and AMG (augmented velocity block)
#   periodic_partial  the same box periodic in x and y, BCs.velocity_bcs on the z faces
#   periodic_mask_change fully periodic for 2 steps, then x and y only (constraint rebuilt mid-run)
#   periodic_retry    automatic time stepping with failing steps retried at a smaller dt
# Also, per deck, the average deformation gradient of the periodic columns against
# (I + dt Lbar)^n, exact for any material (check_average_deformation.py)
# The average stress must match between the rank counts and the stored reference
# data/<deck>_avg_stress.txt. Each run starts from an empty results directory (the average files
# are appended to, so a rerun would otherwise add rows).
find_package(Python3 COMPONENTS Interpreter QUIET)
if(Python3_Interpreter_FOUND)
    set(EXACONSTIT_TEST_DATA_DIR ${CMAKE_SOURCE_DIR}/test/data)
    set(_pv_compare ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/compare_avg_stress.py)
    set(_pv_rank_counts)
    foreach(_np 1 2)
        if(NOT _np GREATER EXACONSTIT_TEST_MAX_MPI_TASKS)
            list(APPEND _pv_rank_counts ${_np})
        endif()
    endforeach()
    foreach(_deck periodic_voce_ea periodic_voce_full periodic_partial periodic_mask_change
                  periodic_retry)
        foreach(_np ${_pv_rank_counts})
            set(_run_dir ${CMAKE_CURRENT_BINARY_DIR}/${_deck}/np${_np})
            file(MAKE_DIRECTORY ${_run_dir})
            configure_file(${CMAKE_CURRENT_SOURCE_DIR}/data/${_deck}.toml.in
                           ${_run_dir}/${_deck}.toml @ONLY)
            add_test(NAME              test_${_deck}_clean_np${_np}
                     COMMAND           ${CMAKE_COMMAND} -E rm -rf ${_run_dir}/results)
            set_tests_properties(test_${_deck}_clean_np${_np} PROPERTIES
                                 FIXTURES_SETUP ${_deck}_clean_np${_np})
            blt_add_test(NAME              test_${_deck}_np${_np}
                         COMMAND           $<TARGET_FILE:mechanics> -opt ${_deck}.toml
                         NUM_MPI_TASKS     ${_np}
                         WORKING_DIRECTORY ${_run_dir})
            set_tests_properties(test_${_deck}_np${_np} PROPERTIES
                                 FIXTURES_REQUIRED ${_deck}_clean_np${_np}
                                 FIXTURES_SETUP    ${_deck}_np${_np})
            blt_add_test(NAME    test_${_deck}_reference_np${_np}
                         COMMAND ${_pv_compare} ${_run_dir}/results
                                 ${CMAKE_CURRENT_SOURCE_DIR}/data/${_deck}_avg_stress.txt)
            set_tests_properties(test_${_deck}_reference_np${_np} PROPERTIES
                                 FIXTURES_REQUIRED ${_deck}_np${_np})
            # x and y are periodic in every deck, z only in the fully periodic ones
            set(_columns 012)
            if(_deck STREQUAL "periodic_partial" OR _deck STREQUAL "periodic_mask_change")
                set(_columns 01)
            endif()
            set(_dt 1.0)
            if(_deck STREQUAL "periodic_retry")
                set(_dt auto) # each accepted step's dt from the time column
            endif()
            blt_add_test(NAME    test_${_deck}_average_F_np${_np}
                         COMMAND ${Python3_EXECUTABLE}
                                 ${CMAKE_CURRENT_SOURCE_DIR}/check_average_deformation.py
                                 ${_run_dir}/results ${_dt} "-0.0005 0 0 0 -0.0005 0 0 0 0.001"
                                 ${_columns} 1e-6)
            set_tests_properties(test_${_deck}_average_F_np${_np} PROPERTIES
                                 FIXTURES_REQUIRED ${_deck}_np${_np})
        endforeach()
        if("2" IN_LIST _pv_rank_counts)
            blt_add_test(NAME    test_${_deck}_ranks
                         COMMAND ${_pv_compare} ${CMAKE_CURRENT_BINARY_DIR}/${_deck}/np2/results
                                 ${CMAKE_CURRENT_BINARY_DIR}/${_deck}/np1/results 1e-8)
            set_tests_properties(test_${_deck}_ranks PROPERTIES
                                 FIXTURES_REQUIRED "${_deck}_np1;${_deck}_np2")
        endif()
    endforeach()
endif()

# Option checks that must refuse a periodic run with a clear message (PASS_REGULAR_EXPRESSION; the
# runs end with MPI_Abort): CG (the system is indefinite), the trust-region solver (no Jacobian
# transpose yet), and a BCs.velocity_bcs entry that fixes a periodic component of a periodic face.
if(Python3_Interpreter_FOUND)
    set(EXACONSTIT_TEST_DATA_DIR ${CMAKE_SOURCE_DIR}/test/data)
    file(READ ${CMAKE_CURRENT_SOURCE_DIR}/data/periodic_voce_ea.toml.in _refuse_base)
    string(CONFIGURE "${_refuse_base}" _refuse_base @ONLY)
    string(REPLACE "solver = \"MINRES\"" "solver = \"CG\"" _refuse_cg "${_refuse_base}")
    string(REPLACE "        iter = 25\n" "        iter = 25\n        nl_solver = \"TRDOG\"\n"
                   _refuse_trdog "${_refuse_base}")
    string(REPLACE "    [[BCs.velocity_gradient_bcs]]"
                   "    [[BCs.velocity_bcs]]\n        essential_ids = [1]\n        essential_comps = [3]\n        essential_vals = [0.0, 0.0, 0.0]\n    [[BCs.velocity_gradient_bcs]]"
                   _refuse_velocity "${_refuse_base}")
    # (the velocity-gradient table must not list face 1 too, or ExaConstit's BC overlap check
    # refuses first; its ids are not used with periodic BCs anyway)
    string(REPLACE "essential_ids = [1, 2, 3, 4, 5, 6]\n        essential_comps = [7, 7, 7, 7, 7, 7]"
                   "essential_ids = [2, 3, 4, 5, 6]\n        essential_comps = [7, 7, 7, 7, 7]"
                   _refuse_velocity "${_refuse_velocity}")
    set(_refuse_cg_regex "CG cannot solve it")
    set(_refuse_trdog_regex "trust-region \\(TRDOG\\)")
    set(_refuse_velocity_regex "which is periodic on that face")
    foreach(_case cg trdog velocity)
        set(_dir ${CMAKE_CURRENT_BINARY_DIR}/periodic_refuse_${_case})
        file(MAKE_DIRECTORY ${_dir})
        file(WRITE ${_dir}/refuse.toml "${_refuse_${_case}}")
        blt_add_test(NAME              test_periodic_refuses_${_case}
                     COMMAND           $<TARGET_FILE:mechanics> -opt refuse.toml
                     NUM_MPI_TASKS     1
                     WORKING_DIRECTORY ${_dir})
        set_tests_properties(test_periodic_refuses_${_case} PROPERTIES
                             PASS_REGULAR_EXPRESSION "${_refuse_${_case}_regex}")
    endforeach()
endif()
