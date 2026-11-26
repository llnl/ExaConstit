#------------------------------------------------------------------------------
# Microstructure generator tests
#
# Each module has its own test_<module>.cmake next to this file; they are all included below,
# so adding a module's tests never edits a shared test file. In a .cmake file use:
#
#   ms_add_gtest(NAME          test_mesh
#                SOURCES       test_mesh.cpp
#                DEPENDS_ON    ms_mesh            # only the modules under test
#                NUM_MPI_TASKS 1 2 3 4)           # optional; omit for a serial test
#
# The sources are compiled into exaconstit_tests, the one executable of the C++ tests (see
# test/exaconstit_tests.hpp: no main() in a test file, MPI and HYPRE are started by its main).
# NAME names the ctest entries: with NUM_MPI_TASKS one test test_mesh_np<N> is registered per
# rank count up to EXACONSTIT_TEST_MAX_MPI_TASKS, without it a single test named NAME. Each
# entry runs exaconstit_tests with a --gtest_filter selecting the test suites (the first argument
# of TEST(...)) of the given sources, so a suite name must not be used by another test file.
#
# Test gating: these tests belong to the extensive (non-CI) suite. When
# EXACONSTIT_ENABLE_EXTENSIVE_TESTS is OFF (cmake/ExaConstitOptions.cmake, the default) this file
# returns immediately: no test executable is built and nothing is registered with ctest, so the
# default build and the default `ctest` suite are unchanged. The gate lives here rather than
# around add_subdirectory in the top-level CMakeLists.txt so that all microstructure test logic
# stays in one file.
#------------------------------------------------------------------------------

if(NOT EXACONSTIT_ENABLE_EXTENSIVE_TESTS)
    message(STATUS "Microstructure tests are not built "
                   "(set EXACONSTIT_ENABLE_EXTENSIVE_TESTS=ON to build and run them)")
    return()
endif()

# Defined in test/CMakeLists.txt (before the restart and parallel mesh tests); the fallback only
# matters if that changes
if(NOT DEFINED EXACONSTIT_TEST_MAX_MPI_TASKS)
    set(EXACONSTIT_TEST_MAX_MPI_TASKS 4)
endif()

#------------------------------------------------------------------------------
# ms_test_filter(<out_var> <src...>)
#
# The --gtest_filter value selecting every test suite of the given sources: "Suite.*" for each
# distinct suite named in a TEST(Suite, Name) line, joined with ":". Stops the configure if a
# source has no TEST line (its tests would never run). The sources become configure
# dependencies, so editing one re-runs CMake and the filter follows its suites.
#------------------------------------------------------------------------------
function(ms_test_filter OUT_VAR)
    set(_suites)
    foreach(_src ${ARGN})
        get_filename_component(_abs ${_src} ABSOLUTE BASE_DIR ${CMAKE_CURRENT_SOURCE_DIR})
        # Re-run CMake when the file changes, so a new or renamed suite reaches the filter
        set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${_abs})
        file(STRINGS ${_abs} _test_lines REGEX "^[ \t]*TEST\\([ \t]*[A-Za-z0-9_]+[ \t]*,")
        if(NOT _test_lines)
            message(FATAL_ERROR "ms_add_gtest: no TEST(Suite, Name) line found in ${_src}")
        endif()
        foreach(_line ${_test_lines})
            string(REGEX REPLACE "^[ \t]*TEST\\([ \t]*([A-Za-z0-9_]+).*" "\\1" _suite "${_line}")
            list(APPEND _suites ${_suite})
        endforeach()
    endforeach()
    list(REMOVE_DUPLICATES _suites)
    list(TRANSFORM _suites APPEND ".*")
    list(JOIN _suites ":" _filter)
    set(${OUT_VAR} "${_filter}" PARENT_SCOPE)
endfunction()

#------------------------------------------------------------------------------
# ms_test_compile_definitions(<name> <definition...>)
# ms_test_compile_options(<name> <option...>)
#
# Compile definitions (for example a data directory) or options for the sources of the test
# <name> of ms_add_gtest only: they share exaconstit_tests with every other test file, so these
# are source file properties, not target properties.
#------------------------------------------------------------------------------
function(ms_test_compile_definitions NAME)
    get_property(_sources GLOBAL PROPERTY MS_TEST_SOURCES_${NAME})
    if(NOT _sources)
        message(FATAL_ERROR "ms_test_compile_definitions: no ms_add_gtest test named ${NAME}")
    endif()
    set_property(SOURCE ${_sources} TARGET_DIRECTORY exaconstit_tests APPEND
                 PROPERTY COMPILE_DEFINITIONS ${ARGN})
endfunction()

function(ms_test_compile_options NAME)
    get_property(_sources GLOBAL PROPERTY MS_TEST_SOURCES_${NAME})
    if(NOT _sources)
        message(FATAL_ERROR "ms_test_compile_options: no ms_add_gtest test named ${NAME}")
    endif()
    set_property(SOURCE ${_sources} TARGET_DIRECTORY exaconstit_tests APPEND
                 PROPERTY COMPILE_OPTIONS ${ARGN})
endfunction()

#------------------------------------------------------------------------------
# ms_add_gtest(NAME <name> SOURCES <src...> [DEPENDS_ON <targets...>] [NUM_MPI_TASKS <n...>])
#
# Compiles the sources into exaconstit_tests, links it against ms_core and the listed ms_*
# modules, and registers the ctest entries (label "microstructure") that run
# the sources' test suites. MPI variants above EXACONSTIT_TEST_MAX_MPI_TASKS are skipped.
#------------------------------------------------------------------------------
function(ms_add_gtest)
    # Not the usual arg_ prefix: the BLT macros called below parse into arg_* in this scope
    cmake_parse_arguments(_ms "" "NAME" "SOURCES;DEPENDS_ON;NUM_MPI_TASKS" ${ARGN})

    if(NOT _ms_NAME OR NOT _ms_SOURCES)
        message(FATAL_ERROR "ms_add_gtest requires NAME and SOURCES")
    endif()

    exaconstit_add_test_sources(${_ms_SOURCES})
    # Remembered for ms_test_compile_definitions / ms_test_compile_options
    set(_abs_sources)
    foreach(_src ${_ms_SOURCES})
        get_filename_component(_abs ${_src} ABSOLUTE BASE_DIR ${CMAKE_CURRENT_SOURCE_DIR})
        list(APPEND _abs_sources ${_abs})
    endforeach()
    set_property(GLOBAL PROPERTY MS_TEST_SOURCES_${_ms_NAME} ${_abs_sources})
    # The ms_* libraries bring MICROSTRUCTURE_DEPENDS with them (BLT DEPENDS_ON), and
    # exaconstit_tests already links ExaConstit's third-party libraries
    target_link_libraries(exaconstit_tests PRIVATE ms_core ${_ms_DEPENDS_ON})
    ms_test_filter(_ms_filter ${_ms_SOURCES})

    if(_ms_NUM_MPI_TASKS)
        # One ctest entry per rank count; blt_add_test wraps the command in mpirun -np <N>
        foreach(_np ${_ms_NUM_MPI_TASKS})
            if(NOT _np GREATER EXACONSTIT_TEST_MAX_MPI_TASKS)
                blt_add_test(NAME          ${_ms_NAME}_np${_np}
                             COMMAND       exaconstit_tests --gtest_filter=${_ms_filter}
                             NUM_MPI_TASKS ${_np})
                set_tests_properties(${_ms_NAME}_np${_np} PROPERTIES LABELS "microstructure")
            endif()
        endforeach()
    else()
        # Serial test: run without mpirun
        blt_add_test(NAME    ${_ms_NAME}
                     COMMAND exaconstit_tests --gtest_filter=${_ms_filter})
        set_tests_properties(${_ms_NAME} PROPERTIES LABELS "microstructure")
    endif()
endfunction()

#------------------------------------------------------------------------------
# Include every per-module test file, in sorted order so the configure output is reproducible.
# CONFIGURE_DEPENDS re-runs the glob at build time, so a new test_<module>.cmake is picked up.
#------------------------------------------------------------------------------
file(GLOB MS_TEST_CMAKE_FILES CONFIGURE_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/*.cmake)
list(SORT MS_TEST_CMAKE_FILES)
foreach(_ms_test_file ${MS_TEST_CMAKE_FILES})
    include(${_ms_test_file})
endforeach()
