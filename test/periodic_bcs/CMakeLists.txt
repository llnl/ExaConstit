####################################
# Periodic boundary conditions (src/periodic_bcs, theory: doc/periodic_bcs_theory.md)
####################################
# Part of the default suite: quick, and the only tests of the periodic boundary condition code.
# All in exaconstit_tests (test/exaconstit_tests.hpp). Each block adds its gtest filter to
# _periodic_unit_suites, which the device runs at the end of the unit tests use.
set(_periodic_unit_suites)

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
list(APPEND _periodic_unit_suites "*PeriodicBox*")

# Dual multiplier basis and the crosspoint modification, for every drop pattern
# (suite MortarDualBasis; serial, no mesh)
exaconstit_add_test_sources(test_mortar_dual_basis.cpp)
blt_add_test(NAME          test_mortar_dual_basis
             COMMAND       exaconstit_tests --gtest_filter=MortarDualBasis.*
             NUM_MPI_TASKS 1)
list(APPEND _periodic_unit_suites "MortarDualBasis.*")

# Inverse of the plane map of a mortar face element: skinny triangles (unstructured tet meshes)
# and bilinear quadrilaterals, in several length units (suite PlaneElementMap; serial, no mesh)
exaconstit_add_test_sources(test_plane_element_map.cpp)
blt_add_test(NAME          test_plane_element_map
             COMMAND       exaconstit_tests --gtest_filter=PlaneElementMap.*
             NUM_MPI_TASKS 1)
list(APPEND _periodic_unit_suites "PlaneElementMap.*")

# Rigid-mode coarse correction of the condensed solve: symmetry, exactness on the modes, fewer CG
# iterations to the same solution, independence of length unit and DOF ordering, dropped modes
# (suite RigidModeCorrection; serial elastic cube pinned at three points)
exaconstit_add_test_sources(test_rigid_mode_correction.cpp)
blt_add_test(NAME          test_rigid_mode_correction
             COMMAND       exaconstit_tests --gtest_filter=RigidModeCorrection.*
             NUM_MPI_TASKS 1)
# The same in parallel on a ParMesh: symmetry and exactness with global reductions, and the
# iterations of the serial solve (suite RigidModeCorrectionParallel)
foreach(_np 1 2 4)
    if(NOT _np GREATER EXACONSTIT_TEST_MAX_MPI_TASKS)
        blt_add_test(NAME          test_rigid_mode_correction_parallel_np${_np}
                     COMMAND       exaconstit_tests --gtest_filter=RigidModeCorrectionParallel.*
                     NUM_MPI_TASKS ${_np})
    endif()
endforeach()
list(APPEND _periodic_unit_suites "RigidModeCorrection.*")
list(APPEND _periodic_unit_suites "RigidModeCorrectionParallel.*")

# SparseExchange, the NBX message exchange of the setup rendezvous (suite SparseExchange)
exaconstit_add_test_sources(test_sparse_exchange.cpp)
foreach(_np 1 3 4)
    if(NOT _np GREATER EXACONSTIT_TEST_MAX_MPI_TASKS)
        blt_add_test(NAME          test_sparse_exchange_np${_np}
                     COMMAND       exaconstit_tests --gtest_filter=SparseExchange.*
                     NUM_MPI_TASKS ${_np})
    endif()
endforeach()
list(APPEND _periodic_unit_suites "SparseExchange.*")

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
list(APPEND _periodic_unit_suites "*MortarPairing*")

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
list(APPEND _periodic_unit_suites "*MortarAssembly*")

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
list(APPEND _periodic_unit_suites "*PeriodicConstraints*")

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
list(APPEND _periodic_unit_suites "*PeriodicPatch*")

# Memory and communication per rank (plan §7.4): ranks without a boundary vertex hold no
# constraint and send nothing in it, and the periodic objects' bytes per surface node and per
# velocity DOF stay under bounds that hold at any size (suite PeriodicScaling)
foreach(_np 1 2 4)
    if(NOT _np GREATER EXACONSTIT_TEST_MAX_MPI_TASKS)
        blt_add_test(NAME          test_periodic_scaling_np${_np}
                     COMMAND       exaconstit_tests --gtest_filter=PeriodicScaling.*
                     NUM_MPI_TASKS ${_np})
    endif()
endforeach()
list(APPEND _periodic_unit_suites "PeriodicScaling.*")

# The hypre matrix helpers: MatrixBytes (suite PeriodicMatrixUtils). mfem::AddLowMemory, which
# the periodic solvers use for their sums, is tested in MFEM (tests/unit/linalg/test_matrix_hypre)
exaconstit_add_test_sources(test_hypre_matrix_utils.cpp)
foreach(_np 1 2 3)
    if(NOT _np GREATER EXACONSTIT_TEST_MAX_MPI_TASKS)
        blt_add_test(NAME          test_periodic_matrix_utils_np${_np}
                     COMMAND       exaconstit_tests --gtest_filter=PeriodicMatrixUtils.*
                     NUM_MPI_TASKS ${_np})
    endif()
endforeach()
list(APPEND _periodic_unit_suites "PeriodicMatrixUtils.*")

# All the suites above with a device configured (exaconstit_tests --device): MFEM's debug device
# in every build, which faults on host access to data that is valid on the "device" only
# (host/device validity bugs, without a GPU), on one rank (it runs every suite, and is the slowest
# periodic unit test); the GPU in GPU builds, on one and two ranks
# (also the periodic AMG setting of SystemsBoomerAMG, test/test_systems_amg.cpp, which differs
# with hypre on a GPU)
list(APPEND _periodic_unit_suites "SystemsAmg.PeriodicCoarsening*")
list(JOIN _periodic_unit_suites ":" _periodic_suites)
set(_periodic_devices debug)
if(ENABLE_CUDA)
    list(APPEND _periodic_devices cuda)
elseif(ENABLE_HIP)
    list(APPEND _periodic_devices hip)
endif()
foreach(_device ${_periodic_devices})
    set(_name gpu)
    set(_ranks 1 2)
    if(_device STREQUAL "debug")
        set(_name debug)
        set(_ranks 1)
    endif()
    foreach(_np ${_ranks})
        if(NOT _np GREATER EXACONSTIT_TEST_MAX_MPI_TASKS)
            blt_add_test(NAME          test_periodic_unit_${_name}_np${_np}
                         COMMAND       exaconstit_tests --gtest_filter=${_periodic_suites}
                                       --device ${_device}
                         NUM_MPI_TASKS ${_np})
        endif()
    endforeach()
endforeach()

# Whether MFEM's SuperLU_DIST factors on the GPU (HAVE_CUDA or HAVE_HIP in its configuration
# header, which option validation checks in src/options/option_solvers.cpp): AMGF then also runs
# with the GPU rtmodel
set(EXACONSTIT_SUPERLU_GPU OFF)
if(MFEM_USE_SUPERLU)
    foreach(_dir ${MFEM_INCLUDE_DIRS})
        if(EXISTS ${_dir}/superlu_dist_config.h)
            file(STRINGS ${_dir}/superlu_dist_config.h _superlu_gpu
                 REGEX "^#define HAVE_(CUDA|HIP)( |$)")
            if(_superlu_gpu)
                set(EXACONSTIT_SUPERLU_GPU ON)
            endif()
            break()
        endif()
    endforeach()
endif()

# The whole driver with periodic BCs, on 1 and 2 ranks (mechanics, then compare_avg_stress.py):
#   periodic_voce_ea  125 Voce grains, fully periodic, 5 steps; reference checked against the
#                     mortar_pbcs prototype to its Newton tolerance
#   periodic_voce_full the same RVE with full assembly, GMRES and AMG (augmented velocity block)
#   periodic_partial  the same box periodic in x and y, BCs.velocity_bcs on the z faces
#   periodic_mask_change fully periodic for 2 steps, then x and y only (constraint rebuilt mid-run)
#   periodic_retry    automatic time stepping with failing steps retried at a smaller dt
#   periodic_tet_p2   order 2 on an unstructured tet cube whose opposite faces do not match (LOR
#                     boundary, multipliers biorthogonal to the order-2 shapes, clipped coupling;
#                     theory manual §9.7 and §11.3), fully periodic
#   Derived decks, against the same references (the same Newton steps): every deck above runs the
#   default condensed formulation (theory manual §14.7); *_saddle the saddle-point one; *_cg CG,
#   *_block CG with node-block Jacobi, *_pa_cg partial assembly; periodic_voce_amgf AMGF on the
#   saddle-point formulation (MFEM with SuperLU_DIST only); *_trdog the trust-region dogleg on the
#   condensed residual (§14.9); *_p2 order 2 (LOR boundary, §9.7) and *_bbar the B-bar
#   integrator, against their own references (data/<deck>_avg_stress.txt). The decks above set
#   [Solvers.NR] periodic_warm_start = true (they were made with it); *_cold run the default cold
#   start, against their own references
# Also, per deck, the periodic diagnostics (periodic_diagnostics = true in every deck;
# check_periodic_diagnostics.py): F_bar of the periodic columns against (I + dt Lbar)^n, exact for
# any material; eta_F (the average theorem) and eta_C (C v = g) at round-off; eta_HM (Hill-Mandel)
# and eta_S (multiplier stress) at the Newton tolerance's level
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
    # Derived decks: the same Newton steps with another solver path, so the same reference.
    # Periodic runs default to the condensed formulation (theory manual §14.7); the _saddle decks
    # solve the saddle-point system with the multipliers instead.
    set(_saddle "[Solvers.Krylov]\n        periodic_formulation = \"SADDLE_POINT\"")
    set(_src_periodic_voce_ea_saddle periodic_voce_ea)
    set(_edit_periodic_voce_ea_saddle "[Solvers.Krylov]" "${_saddle}")
    set(_src_periodic_voce_ea_cg periodic_voce_ea)
    set(_edit_periodic_voce_ea_cg "solver = \"MINRES\"" "solver = \"CG\"")
    set(_src_periodic_voce_ea_block periodic_voce_ea)
    set(_edit_periodic_voce_ea_block "solver = \"MINRES\"" "solver = \"CG\""
                                     "preconditioner = \"JACOBI\"" "preconditioner = \"BLOCK_JACOBI\"")
    set(_src_periodic_voce_pa_cg periodic_voce_ea)
    set(_edit_periodic_voce_pa_cg "solver = \"MINRES\"" "solver = \"CG\""
                                  "assembly = \"EA\"" "assembly = \"PA\"")
    set(_src_periodic_voce_full_saddle periodic_voce_full)
    set(_edit_periodic_voce_full_saddle "[Solvers.Krylov]" "${_saddle}")
    set(_src_periodic_voce_full_cg periodic_voce_full)
    set(_edit_periodic_voce_full_cg "solver = \"GMRES\"" "solver = \"CG\"")
    # Full assembly, CG and AMG on the partial mask (velocity_bcs) and through a mask change
    set(_to_full_cg "assembly = \"EA\"" "assembly = \"FULL\"" "solver = \"MINRES\""
                    "solver = \"CG\"" "preconditioner = \"JACOBI\"" "preconditioner = \"AMG\"")
    set(_src_periodic_partial_full_cg periodic_partial)
    set(_edit_periodic_partial_full_cg ${_to_full_cg})
    set(_src_periodic_mask_change_full_cg periodic_mask_change)
    set(_edit_periodic_mask_change_full_cg ${_to_full_cg})
    # The decks above were made with the warm start at the boundary condition changes
    # (periodic_warm_start = true in each; theory manual §13.4). The default, a cold start, on
    # the EA and the FULL deck, against their own reference (np1, the same Newton tolerance;
    # 2e-6 from the warm-start references)
    set(_cold "periodic_warm_start = true" "periodic_warm_start = false")
    set(_src_periodic_voce_ea_cold periodic_voce_ea)
    set(_edit_periodic_voce_ea_cold ${_cold})
    set(_ref_periodic_voce_ea_cold periodic_voce_ea_cold)
    set(_src_periodic_voce_full_cold periodic_voce_full)
    set(_edit_periodic_voce_full_cold ${_cold})
    set(_ref_periodic_voce_full_cold periodic_voce_full_cold)
    # Trust-region dogleg on the condensed residual (theory manual §14.9), with CG: full
    # assembly and AMG, element assembly and Jacobi, and the partial mask with velocity_bcs
    set(_trdog "        iter = 25\n" "        iter = 25\n        nl_solver = \"TRDOG\"\n")
    set(_src_periodic_voce_full_trdog periodic_voce_full)
    set(_edit_periodic_voce_full_trdog "solver = \"GMRES\"" "solver = \"CG\"" ${_trdog})
    set(_src_periodic_voce_ea_trdog periodic_voce_ea)
    set(_edit_periodic_voce_ea_trdog "solver = \"MINRES\"" "solver = \"CG\"" ${_trdog})
    set(_src_periodic_partial_trdog periodic_partial)
    set(_edit_periodic_partial_trdog "solver = \"MINRES\"" "solver = \"CG\"" ${_trdog})
    # ... partial assembly (its transpose kernel), and through a mask change (the condensed
    # residual resized, the warm start through the step solver's saddle-point branch)
    set(_src_periodic_voce_pa_trdog periodic_voce_ea)
    set(_edit_periodic_voce_pa_trdog "solver = \"MINRES\"" "solver = \"CG\""
                                     "assembly = \"EA\"" "assembly = \"PA\"" ${_trdog})
    set(_src_periodic_mask_change_trdog periodic_mask_change)
    set(_edit_periodic_mask_change_trdog "solver = \"MINRES\"" "solver = \"CG\"" ${_trdog})
    # Order 2 (LOR boundary with multipliers biorthogonal to the order-2 shapes, theory manual
    # §9.7) and the B-bar integrator with periodic BCs, each with its own reference: matching hex
    # faces (5^3, from periodic_voce_ea) and the non-matching tet cube (periodic_tet_p2), the
    # latter also on the saddle-point formulation (GMRES + AMG) against the same references
    set(_p2 "p_refinement = 1" "p_refinement = 2")
    set(_bbar "rtmodel = \"CPU\"" "rtmodel = \"CPU\"\n    integ_model = \"BBAR\"")
    set(_tet_saddle "[Solvers.Krylov]" "${_saddle}" "solver = \"CG\"" "solver = \"GMRES\"")
    # The hex p = 2 B-bar decks use Newton with the line search (NRLS). Their first step goes
    # from the elastic warm start to a strain of 1e-3, about five times past the Voce material's
    # initial strength, and B-bar frees Q2's plastic flow from the point-wise volume constraint:
    # the Newton steps are about twice as long as without B-bar, and NR's fixed full / half
    # steps walk away from the solution (with periodic or affine Dirichlet BCs alike), while the
    # tangent matches the residual (finite differences). The line search converges the step.
    set(_nrls "        iter = 25\n" "        iter = 25\n        nl_solver = \"NRLS\"\n")
    set(_src_periodic_voce_ea_p2 periodic_voce_ea)
    set(_edit_periodic_voce_ea_p2 "solver = \"MINRES\"" "solver = \"CG\"" ${_p2})
    set(_ref_periodic_voce_ea_p2 periodic_voce_ea_p2)
    set(_src_periodic_voce_ea_p2_bbar periodic_voce_ea)
    set(_edit_periodic_voce_ea_p2_bbar "solver = \"MINRES\"" "solver = \"CG\"" ${_p2} ${_bbar}
                                       ${_nrls})
    set(_ref_periodic_voce_ea_p2_bbar periodic_voce_ea_p2_bbar)
    set(_src_periodic_voce_full_p2_bbar periodic_voce_full)
    set(_edit_periodic_voce_full_p2_bbar "solver = \"GMRES\"" "solver = \"CG\"" ${_p2} ${_bbar}
                                         ${_nrls})
    set(_ref_periodic_voce_full_p2_bbar periodic_voce_ea_p2_bbar)
    # ... and both on the saddle-point formulation (the same Newton steps, the same reference;
    # MINRES and GMRES as in their source decks, CG cannot solve the indefinite system)
    set(_src_periodic_voce_ea_p2_bbar_saddle periodic_voce_ea)
    set(_edit_periodic_voce_ea_p2_bbar_saddle ${_p2} ${_bbar} ${_nrls}
                                              "[Solvers.Krylov]" "${_saddle}")
    set(_ref_periodic_voce_ea_p2_bbar_saddle periodic_voce_ea_p2_bbar)
    set(_src_periodic_voce_full_p2_bbar_saddle periodic_voce_full)
    set(_edit_periodic_voce_full_p2_bbar_saddle ${_p2} ${_bbar} ${_nrls}
                                                "[Solvers.Krylov]" "${_saddle}")
    set(_ref_periodic_voce_full_p2_bbar_saddle periodic_voce_ea_p2_bbar)
    set(_src_periodic_tet_p2_bbar periodic_tet_p2)
    set(_edit_periodic_tet_p2_bbar ${_bbar})
    set(_ref_periodic_tet_p2_bbar periodic_tet_p2_bbar)
    set(_src_periodic_tet_p2_saddle periodic_tet_p2)
    set(_edit_periodic_tet_p2_saddle ${_tet_saddle})
    set(_ref_periodic_tet_p2_saddle periodic_tet_p2)
    set(_src_periodic_tet_p2_bbar_saddle periodic_tet_p2)
    set(_edit_periodic_tet_p2_bbar_saddle ${_bbar} ${_tet_saddle})
    set(_ref_periodic_tet_p2_bbar_saddle periodic_tet_p2_bbar)
    set(_src_periodic_mask_change_saddle periodic_mask_change)
    set(_edit_periodic_mask_change_saddle "[Solvers.Krylov]" "${_saddle}")
    set(_pv_decks periodic_voce_ea periodic_voce_full periodic_partial periodic_mask_change
                  periodic_retry periodic_voce_ea_cold periodic_voce_full_cold
                  periodic_voce_ea_saddle periodic_voce_ea_cg periodic_voce_ea_block
                  periodic_voce_pa_cg periodic_voce_full_saddle periodic_voce_full_cg
                  periodic_mask_change_saddle periodic_partial_full_cg
                  periodic_mask_change_full_cg periodic_voce_full_trdog periodic_voce_ea_trdog
                  periodic_partial_trdog periodic_voce_pa_trdog periodic_mask_change_trdog
                  periodic_voce_ea_p2 periodic_voce_ea_p2_bbar periodic_voce_full_p2_bbar
                  periodic_voce_ea_p2_bbar_saddle periodic_voce_full_p2_bbar_saddle
                  periodic_tet_p2 periodic_tet_p2_bbar periodic_tet_p2_saddle
                  periodic_tet_p2_bbar_saddle)
    if(MFEM_USE_SUPERLU)
        # AMGF (saddle point) over many Newton iterations (SuperLU refactors; orders per step)
        set(_src_periodic_voce_amgf periodic_voce_full)
        set(_edit_periodic_voce_amgf "preconditioner = \"AMG\"" "preconditioner = \"AMGF\""
                                     "[Solvers.Krylov]" "${_saddle}")
        list(APPEND _pv_decks periodic_voce_amgf)
    endif()
    # GPU builds also run a representative set on the device (rtmodel GPU; the same references
    # and checks): condensed FULL + GMRES + AMG, EA + MINRES + Jacobi, PA + CG, the saddle-point
    # formulation (EA, and FULL with its K_gamma built on hypre's side), condensed block Jacobi,
    # the trust region, the partial mask with velocity_bcs, the mask change, and order 2 on the
    # non-matching tet cube with and without B-bar; AMGF too when SuperLU_DIST factors on the
    # GPU (EXACONSTIT_SUPERLU_GPU; with a host-only SuperLU_DIST it refuses the GPU rtmodel)
    if(ENABLE_CUDA OR ENABLE_HIP)
        set(_pv_gpu_decks periodic_voce_full periodic_voce_ea periodic_voce_pa_cg
                          periodic_voce_ea_saddle periodic_voce_full_saddle periodic_voce_ea_block
                          periodic_voce_full_trdog periodic_partial_full_cg periodic_mask_change
                          periodic_tet_p2 periodic_tet_p2_bbar)
        if(EXACONSTIT_SUPERLU_GPU)
            list(APPEND _pv_gpu_decks periodic_voce_amgf)
        endif()
        foreach(_deck ${_pv_gpu_decks})
            set(_src_${_deck}_gpu ${_deck})
            if(DEFINED _src_${_deck})
                set(_src_${_deck}_gpu ${_src_${_deck}})
            endif()
            # A derived deck's own reference (otherwise the source deck's, below)
            if(DEFINED _ref_${_deck})
                set(_ref_${_deck}_gpu ${_ref_${_deck}})
            endif()
            set(_edit_${_deck}_gpu ${_edit_${_deck}} "rtmodel = \"CPU\"" "rtmodel = \"GPU\"")
            list(APPEND _pv_decks ${_deck}_gpu)
        endforeach()
    endif()
    foreach(_deck ${_pv_decks})
        set(_src ${_deck})
        if(DEFINED _src_${_deck})
            set(_src ${_src_${_deck}})
        endif()
        # The reference stress: the source deck's unless the deck has its own
        set(_ref ${_src})
        if(DEFINED _ref_${_deck})
            set(_ref ${_ref_${_deck}})
        endif()
        foreach(_np ${_pv_rank_counts})
            set(_run_dir ${CMAKE_CURRENT_BINARY_DIR}/${_deck}/np${_np})
            file(MAKE_DIRECTORY ${_run_dir})
            file(READ ${CMAKE_CURRENT_SOURCE_DIR}/data/${_src}.toml.in _text)
            string(CONFIGURE "${_text}" _text @ONLY)
            set(_edits ${_edit_${_deck}})
            while(_edits)
                list(POP_FRONT _edits _from _to)
                string(REPLACE "${_from}" "${_to}" _text "${_text}")
            endwhile()
            file(WRITE ${_run_dir}/${_deck}.toml "${_text}")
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
            # The trust region reaches the Newton tolerance (rel 5e-5 of the residual) along other
            # steps than Newton, so its stress agrees with the Newton reference to that accuracy
            # only (1.9e-6 measured), not to the 1e-6 of the decks that share Newton's iterates
            set(_ref_tol 1.0e-6)
            if(_deck MATCHES "_trdog(_gpu)?$")
                set(_ref_tol 1.0e-5)
            endif()
            blt_add_test(NAME    test_${_deck}_reference_np${_np}
                         COMMAND ${_pv_compare} ${_run_dir}/results
                                 ${CMAKE_CURRENT_SOURCE_DIR}/data/${_ref}_avg_stress.txt ${_ref_tol})
            set_tests_properties(test_${_deck}_reference_np${_np} PROPERTIES
                                 FIXTURES_REQUIRED ${_deck}_np${_np})
            # x and y are periodic in every deck, z only in the fully periodic ones
            set(_columns 012)
            if(_src STREQUAL "periodic_partial" OR _src STREQUAL "periodic_mask_change")
                set(_columns 01)
            endif()
            set(_dt 1.0)
            if(_src STREQUAL "periodic_retry")
                set(_dt auto) # each accepted step's dt from the time column
            endif()
            # F_bar comes from the corners and is exact; the tolerance covers the 9 digits the
            # file is written with. eta_F (reference-volume average of F against F_bar, B-bar
            # included) is at round-off on every deck (largest 1.6e-14), and so is eta_C on the
            # condensed formulation (largest 3.6e-16). On the saddle-point formulation C v = g
            # holds to the Krylov tolerance (rel_tol 1e-10): eta_C up to 8.4e-10 (MINRES, hex
            # p = 2 B-bar). eta_HM and eta_S reflect the Newton residual (rel_tol 5e-5): largest
            # 2.0e-6 and 4.2e-6, at the first step of the periodic_voce decks. The partial deck's
            # eta_HM holds the power of its velocity_bcs (up to 2.5e-3), so it is not checked there.
            set(_eta_C 1e-12)
            if(_deck MATCHES "_(saddle|amgf)(_gpu)?$")
                set(_eta_C 1e-8)
            endif()
            # A cold start ends step 1 at another point within the Newton tolerance: eta_S up to
            # 3.8e-5 on the _cold decks
            set(_eta_S 2e-5)
            if(_deck MATCHES "_cold(_gpu)?$")
                set(_eta_S 1e-4)
            endif()
            set(_hm_check --max-eta-HM 2e-5)
            set(_axes_check)
            if(_src STREQUAL "periodic_partial")
                set(_hm_check)
                # Periodic in x and y only: no constraint row spans z, so eta_C_z is exactly 0
                set(_axes_check --zero-axes 2)
            endif()
            blt_add_test(NAME    test_${_deck}_diagnostics_np${_np}
                         COMMAND ${Python3_EXECUTABLE}
                                 ${CMAKE_CURRENT_SOURCE_DIR}/check_periodic_diagnostics.py
                                 ${_run_dir}/results --dt ${_dt}
                                 --L "-0.0005 0 0 0 -0.0005 0 0 0 0.001" --columns ${_columns}
                                 --tol-F 1e-6 --max-eta-F 1e-12 --max-eta-C ${_eta_C}
                                 ${_hm_check} --max-eta-S ${_eta_S} ${_axes_check})
            set_tests_properties(test_${_deck}_diagnostics_np${_np} PROPERTIES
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

    # Periodic diagnostics on a homogeneous RVE: periodic_voce_ea with every element in grain 1
    # (one crystal orientation), so the exact solution is affine and the fluctuation velocity is
    # zero. The Hill-Mandel residual is then the power of the Newton residual on a zero
    # fluctuation, and eta_HM, eta_C and eta_F are all at round-off (largest 1.3e-14), elastic
    # and plastic steps alike. eta_S still reflects the Newton residual, as in the polycrystals.
    set(_uniform_np 2)
    if(_uniform_np GREATER EXACONSTIT_TEST_MAX_MPI_TASKS)
        set(_uniform_np 1)
    endif()
    set(_uniform_dir ${CMAKE_CURRENT_BINARY_DIR}/periodic_voce_ea_uniform)
    file(MAKE_DIRECTORY ${_uniform_dir})
    string(REPEAT "1\n" 125 _uniform_grains)
    file(WRITE ${_uniform_dir}/grains_uniform.txt "${_uniform_grains}")
    file(READ ${CMAKE_CURRENT_SOURCE_DIR}/data/periodic_voce_ea.toml.in _text)
    string(CONFIGURE "${_text}" _text @ONLY)
    string(REPLACE "${EXACONSTIT_TEST_DATA_DIR}/grains.txt" "${_uniform_dir}/grains_uniform.txt"
           _text "${_text}")
    string(REPLACE "basename = \"periodic_voce_ea\"" "basename = \"periodic_voce_ea_uniform\""
           _text "${_text}")
    file(WRITE ${_uniform_dir}/periodic_voce_ea_uniform.toml "${_text}")
    add_test(NAME              test_periodic_voce_ea_uniform_clean
             COMMAND           ${CMAKE_COMMAND} -E rm -rf ${_uniform_dir}/results)
    set_tests_properties(test_periodic_voce_ea_uniform_clean PROPERTIES
                         FIXTURES_SETUP periodic_voce_ea_uniform_clean)
    blt_add_test(NAME              test_periodic_voce_ea_uniform
                 COMMAND           $<TARGET_FILE:mechanics> -opt periodic_voce_ea_uniform.toml
                 NUM_MPI_TASKS     ${_uniform_np}
                 WORKING_DIRECTORY ${_uniform_dir})
    set_tests_properties(test_periodic_voce_ea_uniform PROPERTIES
                         FIXTURES_REQUIRED periodic_voce_ea_uniform_clean
                         FIXTURES_SETUP    periodic_voce_ea_uniform)
    blt_add_test(NAME    test_periodic_voce_ea_uniform_diagnostics
                 COMMAND ${Python3_EXECUTABLE}
                         ${CMAKE_CURRENT_SOURCE_DIR}/check_periodic_diagnostics.py
                         ${_uniform_dir}/results --dt 1.0 --L "-0.0005 0 0 0 -0.0005 0 0 0 0.001"
                         --tol-F 1e-6 --max-eta-F 1e-12 --max-eta-C 1e-12 --max-eta-HM 1e-12
                         --max-eta-S 2e-5)
    set_tests_properties(test_periodic_voce_ea_uniform_diagnostics PROPERTIES
                         FIXTURES_REQUIRED periodic_voce_ea_uniform)

    # A load reversal with the warm start (theory manual §13.4): periodic_voce_ea for 9 steps,
    # tension along z (cycles 1-3), xy shear (4-6), then compression along z (7-9). Warm-started,
    # the reversal step diverges (measured on every 5^3 deck of the warm/cold study), and the
    # step must then be retried at the same dt with a cold start, which converges it. Checked:
    # both runs complete, the warm run's log reports the cold-start retry, and its average stress
    # matches the cold run's (the default) to the Newton tolerance's level (the two runs take
    # different Newton paths on every change step). One rank (the divergence is a property of
    # the warm start, not of the partitioning, but the test needs it to happen).
    set(_lr_bcs "cycles = [1]" "cycles = [1, 4, 7]" "t_final = 5.0" "t_final = 9.0"
                "        origin = [0.0, 0.0, 0.0]\n"
                "        origin = [0.0, 0.0, 0.0]
    [[BCs.velocity_gradient_bcs]]
        essential_ids = [1, 2, 3, 4, 5, 6]
        essential_comps = [7, 7, 7, 7, 7, 7]
        velocity_gradient = [[0.0, 0.0005, 0.0], [0.0005, 0.0, 0.0], [0.0, 0.0, 0.0]]
        origin = [0.0, 0.0, 0.0]
    [[BCs.velocity_gradient_bcs]]
        essential_ids = [1, 2, 3, 4, 5, 6]
        essential_comps = [7, 7, 7, 7, 7, 7]
        velocity_gradient = [[0.0005, 0.0, 0.0], [0.0, 0.0005, 0.0], [0.0, 0.0, -0.001]]
        origin = [0.0, 0.0, 0.0]\n")
    file(READ ${CMAKE_CURRENT_SOURCE_DIR}/data/periodic_voce_ea.toml.in _lr_template)
    string(CONFIGURE "${_lr_template}" _lr_template @ONLY)
    foreach(_kind cold warm)
        set(_name periodic_load_reversal_${_kind})
        set(_run_dir ${CMAKE_CURRENT_BINARY_DIR}/${_name})
        file(MAKE_DIRECTORY ${_run_dir})
        set(_text "${_lr_template}")
        set(_edits ${_lr_bcs})
        if(_kind STREQUAL "cold")
            list(APPEND _edits ${_cold})
        endif()
        while(_edits)
            list(POP_FRONT _edits _from _to)
            string(FIND "${_text}" "${_from}" _at)
            if(_at LESS 0)
                message(FATAL_ERROR "${_name}: '${_from}' not in periodic_voce_ea.toml.in")
            endif()
            string(REPLACE "${_from}" "${_to}" _text "${_text}")
        endwhile()
        file(WRITE ${_run_dir}/${_name}.toml "${_text}")
        add_test(NAME    test_${_name}_clean
                 COMMAND ${CMAKE_COMMAND} -E rm -rf ${_run_dir}/results)
        set_tests_properties(test_${_name}_clean PROPERTIES FIXTURES_SETUP ${_name}_clean)
        blt_add_test(NAME              test_${_name}
                     COMMAND           $<TARGET_FILE:mechanics> -opt ${_name}.toml
                     NUM_MPI_TASKS     1
                     WORKING_DIRECTORY ${_run_dir})
        set_tests_properties(test_${_name} PROPERTIES
                             FIXTURES_REQUIRED ${_name}_clean
                             FIXTURES_SETUP    ${_name})
    endforeach()
    set(_lr_dir ${CMAKE_CURRENT_BINARY_DIR}/periodic_load_reversal)
    blt_add_test(NAME    test_periodic_load_reversal_cold_retry
                 COMMAND ${Python3_EXECUTABLE}
                         ${CMAKE_CURRENT_SOURCE_DIR}/check_log_contains.py ${_lr_dir}_warm/results
                         "Periodic warm start step converged: cold-start retry at the same dt")
    set_tests_properties(test_periodic_load_reversal_cold_retry PROPERTIES
                         FIXTURES_REQUIRED periodic_load_reversal_warm)
    blt_add_test(NAME    test_periodic_load_reversal_compare
                 COMMAND ${_pv_compare} ${_lr_dir}_warm/results ${_lr_dir}_cold/results 1e-5)
    set_tests_properties(test_periodic_load_reversal_compare PROPERTIES
                         FIXTURES_REQUIRED "periodic_load_reversal_cold;periodic_load_reversal_warm")

    # Retried CUSTOM steps (data/retry_custom.toml.in): the schedules
    #   retried   0.25 0.25 1 1 0.25 0.25, the velocity gradient changing at cycles 4 and 6
    #   substeps  0.25 0.25 1 0.25 0.25 0.25 0.25 0.25 0.25, the changes at cycles 4 and 9
    # The long change step fails (Newton iterations limited to what every other step needs: 4
    # periodic, 3 non-periodic), so it is retried from the last converged state at dt / 4, with
    # its boundary values and the change's corrector at that dt, and finished in three more
    # sub-steps: the same steps as the substeps schedule, so the same average stress (to
    # round-off; identical when measured), with a row per sub-step (9 rows from 6 schedule
    # entries, which the comparison checks, so the retry did happen). A retry that kept the failed
    # attempt's state, the previous step's boundary values or the corrector of the long step, or
    # a change keyed on driver iterations instead of schedule steps (cycle 6 would then fall on a
    # sub-step), gives other answers.
    set(_rc_dt_retried "0.25\n0.25\n1.0\n1.0\n0.25\n0.25\n")
    set(_rc_dt_substeps "0.25\n0.25\n1.0\n0.25\n0.25\n0.25\n0.25\n0.25\n0.25\n")
    set(_rc_cycles_retried "1, 4, 6")
    set(_rc_cycles_substeps "1, 4, 9")
    file(READ ${CMAKE_CURRENT_SOURCE_DIR}/data/retry_custom.toml.in _rc_template)
    foreach(_bc periodic nonperiodic)
        if(_bc STREQUAL "periodic")
            set(_rc_periodicity true)
            set(_rc_newton_iter 4)
            # The limit of 4 is what the warm-started change steps need; a cold start needs
            # more, and the warm start's cold retry at the long step fails as well
            set(_rc_warm_start "periodic_warm_start = true")
        else()
            set(_rc_periodicity false)
            set(_rc_newton_iter 3)
            set(_rc_warm_start "")
        endif()
        foreach(_np ${_pv_rank_counts})
            foreach(_kind retried substeps)
                set(_name retry_custom_${_bc}_${_kind})
                set(_run_dir ${CMAKE_CURRENT_BINARY_DIR}/${_name}/np${_np})
                file(MAKE_DIRECTORY ${_run_dir})
                string(REGEX MATCHALL "\n" _rc_lines "${_rc_dt_${_kind}}")
                list(LENGTH _rc_lines _rc_nsteps)
                set(_rc_cycles "${_rc_cycles_${_kind}}")
                string(CONFIGURE "${_rc_template}" _text @ONLY)
                file(WRITE ${_run_dir}/${_name}.toml "${_text}")
                file(WRITE ${_run_dir}/dt.txt "${_rc_dt_${_kind}}")
                add_test(NAME    test_${_name}_clean_np${_np}
                         COMMAND ${CMAKE_COMMAND} -E rm -rf ${_run_dir}/results)
                set_tests_properties(test_${_name}_clean_np${_np} PROPERTIES
                                     FIXTURES_SETUP ${_name}_clean_np${_np})
                blt_add_test(NAME              test_${_name}_np${_np}
                             COMMAND           $<TARGET_FILE:mechanics> -opt ${_name}.toml
                             NUM_MPI_TASKS     ${_np}
                             WORKING_DIRECTORY ${_run_dir})
                set_tests_properties(test_${_name}_np${_np} PROPERTIES
                                     FIXTURES_REQUIRED ${_name}_clean_np${_np}
                                     FIXTURES_SETUP    ${_name}_np${_np})
            endforeach()
            set(_rc_dir ${CMAKE_CURRENT_BINARY_DIR}/retry_custom_${_bc})
            blt_add_test(NAME    test_retry_custom_${_bc}_compare_np${_np}
                         COMMAND ${_pv_compare} ${_rc_dir}_retried/np${_np}/results
                                 ${_rc_dir}_substeps/np${_np}/results 1e-10)
            set_tests_properties(test_retry_custom_${_bc}_compare_np${_np} PROPERTIES
                                 FIXTURES_REQUIRED
                                 "retry_custom_${_bc}_retried_np${_np};retry_custom_${_bc}_substeps_np${_np}")
        endforeach()
    endforeach()
endif()

# Option checks that must refuse a periodic run with a clear message (PASS_REGULAR_EXPRESSION; the
# runs end with MPI_Abort): CG on the saddle-point formulation (indefinite), AMGF on the condensed
# one (nothing to filter), with element assembly, or with the GPU rtmodel and a host-only
# SuperLU_DIST (GPU builds only), the trust-region solver on the saddle-point formulation (it runs
# on the condensed residual only), a BCs.velocity_bcs entry that fixes a periodic component of a
# periodic face, and fewer velocity-gradient tables than update steps.
if(Python3_Interpreter_FOUND)
    set(EXACONSTIT_TEST_DATA_DIR ${CMAKE_SOURCE_DIR}/test/data)
    file(READ ${CMAKE_CURRENT_SOURCE_DIR}/data/periodic_voce_ea.toml.in _refuse_base)
    string(CONFIGURE "${_refuse_base}" _refuse_base @ONLY)
    string(REPLACE "solver = \"MINRES\"" "solver = \"CG\"" _refuse_cg_saddle "${_refuse_base}")
    string(REPLACE "[Solvers.Krylov]" "[Solvers.Krylov]\n        periodic_formulation = \"SADDLE_POINT\""
                   _refuse_cg_saddle "${_refuse_cg_saddle}")
    file(READ ${CMAKE_CURRENT_SOURCE_DIR}/data/periodic_voce_full.toml.in _refuse_cg_amgf)
    string(CONFIGURE "${_refuse_cg_amgf}" _refuse_cg_amgf @ONLY)
    string(REPLACE "solver = \"GMRES\"" "solver = \"CG\"" _refuse_cg_amgf "${_refuse_cg_amgf}")
    string(REPLACE "preconditioner = \"AMG\"" "preconditioner = \"AMGF\""
                   _refuse_cg_amgf "${_refuse_cg_amgf}")
    string(REPLACE "        iter = 25\n" "        iter = 25\n        nl_solver = \"TRDOG\"\n"
                   _refuse_trdog_saddle "${_refuse_base}")
    string(REPLACE "[Solvers.Krylov]" "[Solvers.Krylov]\n        periodic_formulation = \"SADDLE_POINT\""
                   _refuse_trdog_saddle "${_refuse_trdog_saddle}")
    string(REPLACE "    [[BCs.velocity_gradient_bcs]]"
                   "    [[BCs.velocity_bcs]]\n        essential_ids = [1]\n        essential_comps = [3]\n        essential_vals = [0.0, 0.0, 0.0]\n    [[BCs.velocity_gradient_bcs]]"
                   _refuse_velocity "${_refuse_base}")
    # (the velocity-gradient table must not list face 1 too, or ExaConstit's BC overlap check
    # refuses first; its ids are not used with periodic BCs anyway)
    string(REPLACE "essential_ids = [1, 2, 3, 4, 5, 6]\n        essential_comps = [7, 7, 7, 7, 7, 7]"
                   "essential_ids = [2, 3, 4, 5, 6]\n        essential_comps = [7, 7, 7, 7, 7]"
                   _refuse_velocity "${_refuse_velocity}")
    # (two update steps but one velocity-gradient table: L-bar would silently drop to zero at
    # step 3, so the BC input check refuses it)
    string(REPLACE "cycles = [1]" "cycles = [1, 3]" _refuse_vgrad_count "${_refuse_base}")
    set(_refuse_vgrad_count_regex
        "velocity_gradient_bcs. has 1 table\\(s\\) but there are 2 update step\\(s\\)")
    set(_refuse_cg_saddle_regex "saddle-point system is indefinite")
    set(_refuse_cg_amgf_regex "AMGF preconditions the periodic saddle-point system")
    string(REPLACE "preconditioner = \"JACOBI\"" "preconditioner = \"AMGF\""
                   _refuse_amgf_ea "${_refuse_base}")
    set(_refuse_amgf_ea_regex "AMGF preconditioner needs .FULL. assembly")
    string(REPLACE "rtmodel = \"CPU\"" "rtmodel = \"GPU\"" _refuse_amgf_gpu "${_refuse_cg_amgf}")
    string(REPLACE "solver = \"CG\"" "solver = \"GMRES\"" _refuse_amgf_gpu "${_refuse_amgf_gpu}")
    string(REPLACE "[Solvers.Krylov]" "[Solvers.Krylov]\n        periodic_formulation = \"SADDLE_POINT\""
                   _refuse_amgf_gpu "${_refuse_amgf_gpu}")
    set(_refuse_amgf_gpu_regex "AMGF preconditioner with the .GPU. rtmodel needs SuperLU_DIST built")
    set(_refuse_trdog_saddle_regex "trust-region \\(TRDOG\\) nonlinear solver need")
    set(_refuse_velocity_regex "which is periodic on that face")
    set(_refuse_cases cg_saddle trdog_saddle velocity vgrad_count)
    if(MFEM_USE_SUPERLU)
        list(APPEND _refuse_cases cg_amgf amgf_ea) # without SuperLU, AMGF is refused for that
        if((ENABLE_CUDA OR ENABLE_HIP) AND NOT EXACONSTIT_SUPERLU_GPU)
            list(APPEND _refuse_cases amgf_gpu)
        endif()
    endif()
    foreach(_case ${_refuse_cases})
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
