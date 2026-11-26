#------------------------------------------------------------------------------
# Dependencies
#------------------------------------------------------------------------------

set(EXACONSTIT_TEST_DEPENDS)

exaconstit_fill_depends_list(LIST_NAME  EXACONSTIT_TEST_DEPENDS
                             DEPENDS_ON  mfem ecmech RAJA mpi snls)

if (${BLT_VERSION} VERSION_GREATER_EQUAL 0.6.0)
    if(ENABLE_CUDA)
        list(APPEND EXACONSTIT_TEST_DEPENDS blt::cuda_runtime blt::cuda CUDA::cublas)
    endif()
    if(ENABLE_OPENMP)
        list(APPEND EXACONSTIT_TEST_DEPENDS blt::openmp)
    endif()
else()
    if(ENABLE_CUDA)
        list(APPEND EXACONSTIT_TEST_DEPENDS cuda cuda_runtime CUDA::cublas)
    endif()
    if(ENABLE_OPENMP)
        list(APPEND EXACONSTIT_TEST_DEPENDS openmp)
    endif()
endif()

if(ENABLE_HIP)
    list(APPEND EXACONSTIT_TEST_DEPENDS blt::hip blt::hip_runtime hipblas rocsparse rocrand)
endif()

if (SNLS_USE_RAJA_PORT_SUITE)
    list(APPEND EXACONSTIT_TEST_DEPENDS chai umpire camp fmt::fmt)
endif()

if(ENABLE_CALIPER)
    list(APPEND EXACONSTIT_TEST_DEPENDS caliper)
endif()

list(APPEND EXACONSTIT_TEST_DEPENDS exaconstit_static)

message("-- EXACONSTIT_TEST_DEPENDS: ${EXACONSTIT_TEST_DEPENDS}")

blt_add_executable(NAME      test_grad_oper
                  SOURCES    grad_test.cpp
                  OUTPUT_DIR ${TEST_OUTPUT_DIR}
                  DEPENDS_ON ${EXACONSTIT_TEST_DEPENDS} gtest)

blt_add_test(NAME    test_gradient_operation
             COMMAND test_grad_oper)

# MPI tests never use more ranks than the machine has cores, so the suite does not
# oversubscribe small machines such as the 4-core CI runners (Open MPI refuses to start more
# ranks than slots by default). Open MPI counts physical cores as slots, not hardware threads,
# so the default is the number of physical cores CMake detects (falling back to logical cores
# if that is unknown); set EXACONSTIT_TEST_MAX_MPI_TASKS to override it. Rank counts above the
# cap are skipped. It is defined here, outside if(ENABLE_AXOM), because the restart tests, the
# parallel mesh tests below and test/microstructure all use it.
cmake_host_system_information(RESULT _detected_cores QUERY NUMBER_OF_PHYSICAL_CORES)
if(NOT _detected_cores OR _detected_cores LESS 1)
    cmake_host_system_information(RESULT _detected_cores QUERY NUMBER_OF_LOGICAL_CORES)
endif()
if(NOT _detected_cores OR _detected_cores LESS 1)
    set(_detected_cores 1)
endif()
set(EXACONSTIT_TEST_MAX_MPI_TASKS ${_detected_cores} CACHE STRING
    "Largest number of MPI ranks any test may use (default: detected physical cores)")

####################################
# exaconstit_tests: one executable for the C++ tests
####################################
# Every test executable links all of ExaConstit and its libraries (tens of MB each on the CPU,
# about half a GB in GPU builds), so the C++ tests added on top of exaconstit-dev (all but
# test_grad_oper) share one executable, exaconstit_tests (see exaconstit_tests.hpp). A test file
# adds itself, also from the test subdirectories (added after this point), with
#     exaconstit_add_test_sources(my_test.cpp)
# and registers its runs with the filter of its suites:
#     blt_add_test(NAME my_test COMMAND exaconstit_tests --gtest_filter=my_suite.* ...)
# Helper programs the tests run are registered in a test file with EXACONSTIT_TEST_TOOL and run
# as `exaconstit_tests --tool <name> ...`.
blt_add_executable(NAME       exaconstit_tests
                   SOURCES    exaconstit_tests_main.cpp
                   OUTPUT_DIR ${TEST_OUTPUT_DIR}
                   DEPENDS_ON ${EXACONSTIT_TEST_DEPENDS} gtest)
# So that test files in the subdirectories find exaconstit_tests.hpp
target_include_directories(exaconstit_tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})

# Adds test files to exaconstit_tests. BLT compiles the SOURCES given to blt_add_executable as
# CUDA / HIP in GPU builds (device lambdas, and Axom's device arrays, need it), but not files
# added later, so this does the same for them. Source file properties belong to a directory,
# hence TARGET_DIRECTORY: the files may be added from a test subdirectory.
function(exaconstit_add_test_sources)
    set(_files)
    foreach(_file ${ARGN})
        get_filename_component(_abs ${_file} ABSOLUTE BASE_DIR ${CMAKE_CURRENT_SOURCE_DIR})
        list(APPEND _files ${_abs})
    endforeach()
    target_sources(exaconstit_tests PRIVATE ${_files})
    if(ENABLE_CUDA AND NOT BLT_ENABLE_CLANG_CUDA)
        set_source_files_properties(${_files} TARGET_DIRECTORY exaconstit_tests
                                    PROPERTIES LANGUAGE CUDA)
        if(CUDA_SEPARABLE_COMPILATION)
            set_source_files_properties(${_files} TARGET_DIRECTORY exaconstit_tests
                                        PROPERTIES CUDA_SEPARABLE_COMPILATION ON)
        endif()
    elseif(ENABLE_HIP)
        set_source_files_properties(${_files} TARGET_DIRECTORY exaconstit_tests
                                    PROPERTIES LANGUAGE HIP)
    endif()
endfunction()


####################################
# Parallel mesh decomposition input ([Mesh] type = "parallel")
####################################
# These tests are part of the extensive suite (EXACONSTIT_ENABLE_EXTENSIVE_TESTS, defined in
# cmake/ExaConstitOptions.cmake, default OFF), so the default CI suite does not grow. Nothing
# here is built or registered when the option is off. Turn it on locally to run them:
#     cmake -DEXACONSTIT_ENABLE_EXTENSIVE_TESTS=ON ...
#     ctest -R parallel_mesh --output-on-failure
if(EXACONSTIT_ENABLE_EXTENSIVE_TESTS)
    # test_parallel_mesh_input checks the options (type = "parallel", floc as prefix), compares
    # the makeMesh PARALLEL branch with the serial FILE read rank by rank, and checks that
    # ref_ser/ref_par give the same refined mesh. It also has two helper tools used by the
    # mechanics comparison below (see the comment at the top of test_parallel_mesh_input.cpp).
    # In exaconstit_tests: suite ParallelMeshInput, tools parallel_mesh_write_case and
    # parallel_mesh_compare.
    exaconstit_add_test_sources(test_parallel_mesh_input.cpp)
    set_source_files_properties(test_parallel_mesh_input.cpp TARGET_DIRECTORY exaconstit_tests
                                PROPERTIES COMPILE_DEFINITIONS
                                EXACONSTIT_TEST_DATA_DIR="${CMAKE_SOURCE_DIR}/test/data")

    # A decomposition always has as many parts as ranks, so each rank count tests a different
    # partition (the test writes its own decomposition for the rank count it runs with)
    foreach(_np 1 2 3 4)
        if(NOT _np GREATER EXACONSTIT_TEST_MAX_MPI_TASKS)
            blt_add_test(NAME          test_parallel_mesh_input_np${_np}
                         COMMAND       exaconstit_tests --gtest_filter=ParallelMeshInput.*
                         NUM_MPI_TASKS ${_np})
        endif()
    endforeach()

    # mechanics on cube_tet.mesh read as a serial file and as a gzip decomposition must give
    # the same results. The tests form a chain through CTest fixtures (FIXTURES_SETUP /
    # FIXTURES_REQUIRED), which make CTest run them in order and skip a step whose
    # prerequisite failed:
    #   1. test_parallel_mesh_mechanics_setup writes, for each rank count, a decomposition and
    #      a pair of input decks into a scratch directory. It is not the test directory,
    #      because test_mechanics.py runs every .toml it finds there.
    #   2. test_parallel_mesh_mechanics_{serial,parallel}_np<N> run the real mechanics driver
    #      on each deck.
    #   3. test_parallel_mesh_mechanics_compare_np<N> compares the two runs' result files.
    # All mechanics runs share the scratch directory as working directory, and mechanics writes
    # per-rank log files there (mfem_logging_rank_<r>.log, utilities/unified_logger.hpp:688).
    # RESOURCE_LOCK parallel_mesh_case keeps CTest from running two of them at the same time
    # under ctest -j, so they cannot overwrite each other's logs.
    set(_pmi_case_dir ${CMAKE_CURRENT_BINARY_DIR}/parallel_mesh_mechanics)
    set(_pmi_rank_counts)
    foreach(_np 1 2)
        if(NOT _np GREATER EXACONSTIT_TEST_MAX_MPI_TASKS)
            list(APPEND _pmi_rank_counts ${_np})
        endif()
    endforeach()
    blt_add_test(NAME              test_parallel_mesh_mechanics_setup
                 COMMAND           exaconstit_tests --tool parallel_mesh_write_case
                                   ${_pmi_case_dir} ${_pmi_rank_counts}
                 NUM_MPI_TASKS     1)
    set_tests_properties(test_parallel_mesh_mechanics_setup PROPERTIES
                         FIXTURES_SETUP parallel_mesh_case)
    foreach(_np ${_pmi_rank_counts})
        foreach(_kind serial parallel)
            blt_add_test(NAME              test_parallel_mesh_mechanics_${_kind}_np${_np}
                         COMMAND           $<TARGET_FILE:mechanics> -opt ${_kind}_np${_np}.toml
                         NUM_MPI_TASKS     ${_np}
                         WORKING_DIRECTORY ${_pmi_case_dir})
            set_tests_properties(test_parallel_mesh_mechanics_${_kind}_np${_np} PROPERTIES
                                 FIXTURES_REQUIRED parallel_mesh_case
                                 FIXTURES_SETUP    parallel_mesh_runs_np${_np}
                                 RESOURCE_LOCK     parallel_mesh_case)
        endforeach()
        blt_add_test(NAME    test_parallel_mesh_mechanics_compare_np${_np}
                     COMMAND exaconstit_tests --tool parallel_mesh_compare
                             ${_pmi_case_dir}/results/serial_np${_np}
                             ${_pmi_case_dir}/results/parallel_np${_np}
                     NUM_MPI_TASKS 1)
        set_tests_properties(test_parallel_mesh_mechanics_compare_np${_np} PROPERTIES
                             FIXTURES_REQUIRED "parallel_mesh_case;parallel_mesh_runs_np${_np}")
    endforeach()

    # The wrong-rank-count abort: running the 2-part decomposition on 1 rank must stop in
    # makeMesh (verifyParallelMeshParts in simulation_state.cpp) with the "exactly as many MPI
    # ranks as it has parts" message. The run ends with MPI_Abort, so the test passes on the
    # message (PASS_REGULAR_EXPRESSION ignores the exit code) rather than on the exit status.
    # It stops before any result file is written, so the parallel_np2 results stay untouched.
    if("2" IN_LIST _pmi_rank_counts)
        blt_add_test(NAME              test_parallel_mesh_mechanics_rank_mismatch
                     COMMAND           $<TARGET_FILE:mechanics> -opt parallel_np2.toml
                     NUM_MPI_TASKS     1
                     WORKING_DIRECTORY ${_pmi_case_dir})
        set_tests_properties(test_parallel_mesh_mechanics_rank_mismatch PROPERTIES
                             FIXTURES_REQUIRED       parallel_mesh_case
                             RESOURCE_LOCK           parallel_mesh_case
                             PASS_REGULAR_EXPRESSION
                                 "exactly as many MPI ranks as it has parts")
    endif()

    # VizPointMap: which quadrature point value each visualization node receives, for zone and
    # quadrature output, on curved hex and tet meshes with a partial (one material) region.
    # In exaconstit_tests (parameterized suite HexAndTet/VizPointMapTest)
    exaconstit_add_test_sources(test_viz_point_map.cpp)
    foreach(_np 1 2)
        if(NOT _np GREATER EXACONSTIT_TEST_MAX_MPI_TASKS)
            blt_add_test(NAME          test_viz_point_map_np${_np}
                         COMMAND       exaconstit_tests --gtest_filter=HexAndTet/VizPointMapTest.*
                         NUM_MPI_TASKS ${_np})
        endif()
    endforeach()

    # Volume statistics: the exact combination of region statistics (CombineStatistics) and
    # the statistics / histogram rows, against a direct computation on random weighted samples
    # In exaconstit_tests (suite VolumeStatistics)
    exaconstit_add_test_sources(test_volume_statistics.cpp)
    blt_add_test(NAME          test_volume_statistics
                 COMMAND       exaconstit_tests --gtest_filter=VolumeStatistics.*
                 NUM_MPI_TASKS 1)

    # Per-point kinematics of the UMAT model (utilities/kinematics_kernels.hpp) against the host
    # strain measures, and exact deformation gradients from ElementJacobians + GradCalc on a
    # curved element
    blt_add_executable(NAME       test_kinematics_kernels
                       SOURCES    test_kinematics_kernels.cpp
                       OUTPUT_DIR ${TEST_OUTPUT_DIR}
                       DEPENDS_ON ${EXACONSTIT_TEST_DEPENDS} gtest)
    blt_add_test(NAME          test_kinematics_kernels
                 COMMAND       test_kinematics_kernels
                 NUM_MPI_TASKS 1)

    # User functions from shared libraries: [Materials.State_Vars] register_function and
    # initialize_function (success and failure cases); see test/user_functions/CMakeLists.txt.
    add_subdirectory(user_functions)

    # UMAT interfaces: the standard and batched UMAT calls of the same material give the same
    # results, also split over two regions on 2 ranks; see test/umat/CMakeLists.txt
    add_subdirectory(umat)

    # One HDF5 file of post-processing output (Conduit, so only with Axom); see
    # test/hdf5_output/CMakeLists.txt
    if(ENABLE_AXOM)
        add_subdirectory(hdf5_output)
    endif()
endif()

####################################
# Checkpoint/restart tests (Axom Sidre)
####################################
if(ENABLE_AXOM)
    # In exaconstit_tests: the mesh round trip through the checkpoint mesh I/O, including a case
    # with empty ranks (suite restart_mesh_roundtrip), and the SimulationState checkpoint: write,
    # delete the input files, restart, compare bitwise (suite restart_simulation_state)
    exaconstit_add_test_sources(test_restart_mesh_roundtrip.cpp test_restart_e2e.cpp)

    foreach(_np 1 2 3 4)
        if(NOT _np GREATER EXACONSTIT_TEST_MAX_MPI_TASKS)
            blt_add_test(NAME          test_restart_mesh_roundtrip_np${_np}
                         COMMAND       exaconstit_tests --gtest_filter=restart_mesh_roundtrip.*
                         NUM_MPI_TASKS ${_np})
        endif()
    endforeach()

    foreach(_np 2 3)
        if(NOT _np GREATER EXACONSTIT_TEST_MAX_MPI_TASKS)
            blt_add_test(NAME          test_restart_e2e_np${_np}
                         COMMAND       exaconstit_tests --gtest_filter=restart_simulation_state.*
                         NUM_MPI_TASKS ${_np})
        endif()
    endforeach()

    # The two checkpoint tools below only need Axom (Sidre). In a GPU build Axom refuses
    # axom::Array in a file compiled by the host compiler, and BLT compiles a source as CUDA/HIP
    # only when the GPU target is a direct dependency, so name it here.
    set(_restart_tool_depends axom)
    if(ENABLE_CUDA AND ${BLT_VERSION} VERSION_GREATER_EQUAL 0.6.0)
        list(APPEND _restart_tool_depends blt::cuda_runtime blt::cuda)
    elseif(ENABLE_CUDA)
        list(APPEND _restart_tool_depends cuda cuda_runtime)
    endif()
    if(ENABLE_HIP)
        list(APPEND _restart_tool_depends blt::hip blt::hip_runtime)
    endif()

    # Diagnostic: lists how each quadrature function is stored in a checkpoint rank file
    blt_add_executable(NAME       inspect_restart_rank_file
                       SOURCES    ${CMAKE_SOURCE_DIR}/scripts/restart/inspect_restart_rank_file.cpp
                       OUTPUT_DIR ${TEST_OUTPUT_DIR}
                       DEPENDS_ON ${_restart_tool_depends})

    # Compares two checkpoint directories view by view (bitwise by default)
    blt_add_executable(NAME       compare_restart_checkpoints
                       SOURCES    ${CMAKE_SOURCE_DIR}/scripts/restart/compare_restart_checkpoints.cpp
                       OUTPUT_DIR ${TEST_OUTPUT_DIR}
                       DEPENDS_ON ${_restart_tool_depends})

    # Restart outputs (a short case of test_restart_runs.py, part of the default suite):
    # checkpoints go inside the run's output folder, and restarts keep the visualization files
    # written before them (ParaView and VisIt, and Conduit when MFEM has it; also restarting
    # from an earlier checkpoint)
    # The Conduit files are read with h5py
    set(_restart_outputs_conduit "")
    if(MFEM_USE_CONDUIT)
        execute_process(COMMAND ${PYTHON_EXECUTABLE} -c "import h5py"
                        RESULT_VARIABLE _restart_outputs_h5py OUTPUT_QUIET ERROR_QUIET)
        if(_restart_outputs_h5py EQUAL 0)
            set(_restart_outputs_conduit "--conduit")
            message(STATUS "test_restart_outputs: checking the Conduit visualization output")
        else()
            message(STATUS "test_restart_outputs: no h5py for ${PYTHON_EXECUTABLE}, so the "
                           "Conduit visualization output is not checked")
        endif()
    else()
        message(STATUS "test_restart_outputs: MFEM has no Conduit, so the Conduit "
                       "visualization output is not checked")
    endif()
    set(_restart_outputs_np 2)
    if(_restart_outputs_np GREATER EXACONSTIT_TEST_MAX_MPI_TASKS)
        set(_restart_outputs_np ${EXACONSTIT_TEST_MAX_MPI_TASKS})
    endif()
    set(_restart_outputs_mpiexec "${MPIEXEC_EXECUTABLE}")
    if(NOT _restart_outputs_mpiexec)
        set(_restart_outputs_mpiexec "mpirun")
    endif()
    add_test(NAME test_restart_outputs
             COMMAND ${PYTHON_EXECUTABLE} ${CMAKE_SOURCE_DIR}/test/test_restart_runs.py
                     --cases outputs
                     ${_restart_outputs_conduit}
                     --nxyz 4
                     --np ${_restart_outputs_np}
                     --always-mpiexec
                     --mpiexec ${_restart_outputs_mpiexec}
                     --exe $<TARGET_FILE:mechanics>
                     --compare-tool $<TARGET_FILE:compare_restart_checkpoints>
                     --workdir ${CMAKE_BINARY_DIR}/test/restart_outputs
             WORKING_DIRECTORY ${CMAKE_BINARY_DIR}/test)
    set_tests_properties(test_restart_outputs PROPERTIES
                         LABELS "restart"
                         PROCESSORS ${_restart_outputs_np})

    # Restart tests on real runs (test_restart_runs.py): cyclic loading chained every 1 and 2
    # cycles, long monotonic tension chained halfway, a run with empty ranks, restarts from past
    # reference checkpoints, and a negative control. They take 10-15 minutes on 8 ranks, so they
    # are not part of the default (CI) test suite. Developers working on the restart code must
    # enable them locally with -DEXACONSTIT_ENABLE_LONG_TESTS=ON and make sure they pass:
    #     ctest -L long --output-on-failure
    option(EXACONSTIT_ENABLE_LONG_TESTS
           "Register the long-running tests (run-level restart tests); not for CI" OFF)
    set(EXACONSTIT_RESTART_RUN_TEST_NP 8 CACHE STRING
        "MPI ranks for test_restart_runs (capped at EXACONSTIT_TEST_MAX_MPI_TASKS)")
    if(EXACONSTIT_ENABLE_LONG_TESTS)
        set(_restart_runs_np ${EXACONSTIT_RESTART_RUN_TEST_NP})
        if(_restart_runs_np GREATER EXACONSTIT_TEST_MAX_MPI_TASKS)
            message(STATUS "test_restart_runs: using ${EXACONSTIT_TEST_MAX_MPI_TASKS} MPI ranks "
                           "instead of ${EXACONSTIT_RESTART_RUN_TEST_NP} "
                           "(EXACONSTIT_TEST_MAX_MPI_TASKS)")
            set(_restart_runs_np ${EXACONSTIT_TEST_MAX_MPI_TASKS})
        endif()
        set(_restart_runs_mpiexec "${MPIEXEC_EXECUTABLE}")
        if(NOT _restart_runs_mpiexec)
            set(_restart_runs_mpiexec "mpirun")
        endif()
        add_custom_command(TARGET compare_restart_checkpoints POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy
            ${CMAKE_SOURCE_DIR}/test/test_restart_runs.py
            $<TARGET_FILE_DIR:test_grad_oper>/../test/test_restart_runs.py)
        add_test(NAME test_restart_runs
                 COMMAND ${PYTHON_EXECUTABLE} test_restart_runs.py
                         --np ${_restart_runs_np}
                         --mpiexec ${_restart_runs_mpiexec}
                         --exe $<TARGET_FILE:mechanics>
                         --compare-tool $<TARGET_FILE:compare_restart_checkpoints>
                 WORKING_DIRECTORY ${CMAKE_BINARY_DIR}/test)
        set_tests_properties(test_restart_runs PROPERTIES
                             LABELS "restart;long"
                             PROCESSORS ${_restart_runs_np}
                             RESOURCE_LOCK restart_runs
                             TIMEOUT 3600)

        # GPU builds also run the same tests on the device. Restored data is written on the
        # host, so this checks that it reaches the device, and that GPU runs are bitwise
        # reproducible across restarts. EA is the default since it is the fastest GPU assembly
        # for these runs.
        if(ENABLE_CUDA OR ENABLE_HIP)
            set(EXACONSTIT_RESTART_RUN_TEST_GPU_ASSEMBLY "EA" CACHE STRING
                "Assembly used by test_restart_runs_gpu (FULL, PA or EA)")
            add_test(NAME test_restart_runs_gpu
                     COMMAND ${PYTHON_EXECUTABLE} test_restart_runs.py
                             --np ${_restart_runs_np}
                             --rtmodel GPU
                             --assembly ${EXACONSTIT_RESTART_RUN_TEST_GPU_ASSEMBLY}
                             --mpiexec ${_restart_runs_mpiexec}
                             --exe $<TARGET_FILE:mechanics>
                             --compare-tool $<TARGET_FILE:compare_restart_checkpoints>
                             --workdir ${CMAKE_BINARY_DIR}/test/restart_runs_gpu
                     WORKING_DIRECTORY ${CMAKE_BINARY_DIR}/test)
            set_tests_properties(test_restart_runs_gpu PROPERTIES
                                 LABELS "restart;long;gpu"
                                 PROCESSORS ${_restart_runs_np}
                                 RESOURCE_LOCK restart_runs
                                 TIMEOUT 7200)
        endif()
    endif()
endif()

if (NOT DEFINED PYTHON_EXECUTABLE)
        message(FATAL_ERROR "cmake: PYTHON_EXECUTABLE must be defined if running test suite current value: ${PYTHON_EXECUTABLE}")
endif()

## Borrowed from Conduit https://github.com/LLNL/conduit
## The license file can be found under 
##------------------------------------------------------------------------------
## - Adds a python based unit test
##
## add_python_test( TEST test)
##------------------------------------------------------------------------------
function(add_python_test )
    set(options)
    set(singleValueArgs TEST )
    set(multiValueArgs )

    # parse our arguments
    cmake_parse_arguments(args
                         "${options}"
                         "${singleValueArgs}"
                         "${multiValueArgs}" ${ARGN} )

    message(STATUS " [*] Adding Python-based Unit Test: ${args_TEST}")
    add_test(NAME ${args_TEST} COMMAND
             ${PYTHON_EXECUTABLE} ${args_TEST})

    # use proper env var path sep for current platform
    if(WIN32)
        set(ENV_PATH_SEP "\\;")
    else()
        set(ENV_PATH_SEP ":")
    endif()
    # make sure python can pick up the modules we built
    # if python path is already set -- we need to append to it
    # this is important for running in spack's build-env
    set(py_path "")
    if(DEFINED ENV{PYTHONPATH})
        set(py_path "$ENV{PYTHONPATH}${ENV_PATH_SEP}")
    endif()
    set_property(TEST ${args_TEST}
                 PROPERTY
                 ENVIRONMENT "PYTHONPATH=${py_path}${CMAKE_BINARY_DIR}/python-modules/${ENV_PATH_SEP}${CMAKE_CURRENT_SOURCE_DIR}")
    if(WIN32)
        # proper path to dlls for vstudio and proper path for non config based gen (nmake, etc)
        set_property(TEST ${args_TEST}
                     APPEND
                     PROPERTY
                     ENVIRONMENT "PATH=${CMAKE_BINARY_DIR}/bin/${ENV_PATH_SEP}${CMAKE_BINARY_DIR}/bin/$<CONFIG>/${ENV_PATH_SEP}$ENV{PATH}")
    endif()

    # set folder if passed
    if( DEFINED args_FOLDER )
        blt_set_target_folder(TARGET ${args_TEST} FOLDER ${args_FOLDER})
    endif()

endfunction(add_python_test)

####################################
# Add Python Module Tests
####################################
set(PYTHON_MODULE_TESTS test_mechanics.py)


foreach(TEST ${PYTHON_MODULE_TESTS})
    add_python_test(TEST ${TEST}
                    FOLDER ${TEST_OUTPUT_DIR})
endforeach()

# A hack more or less to get the test config files into the problem
add_custom_command(TARGET test_grad_oper PRE_BUILD
                   COMMAND ${CMAKE_COMMAND} -E copy_directory
                       ${CMAKE_SOURCE_DIR}/test/data/ $<TARGET_FILE_DIR:test_grad_oper>/../test/)

add_custom_command(TARGET test_grad_oper POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy
    ${CMAKE_SOURCE_DIR}/test/test_mechanics.py $<TARGET_FILE_DIR:test_grad_oper>/../test/test_mechanics.py
)
