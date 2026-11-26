#pragma once

/**
 * @file exaconstit_tests.hpp
 * @brief Shared pieces of exaconstit_tests, the one executable holding the C++ tests
 *
 * The C++ tests added on top of the exaconstit-dev branch (all but test_grad_oper) are compiled
 * into one executable, exaconstit_tests, instead of one executable per test file. Every test
 * executable links all of ExaConstit and its libraries, which takes from tens of MB (CPU builds)
 * to about half a GB (GPU builds), so one shared executable keeps build directories small. Its
 * main (exaconstit_tests_main.cpp) starts MPI and HYPRE, creates the one mfem::Device of the
 * process (left unconfigured, which runs on the host, or configured with --device <config>) and
 * runs the tests that --gtest_filter selects; each ctest entry runs it with the filter of one
 * test file:
 *     mpirun -np 2 exaconstit_tests --gtest_filter='restart_mesh_roundtrip.*'
 * A filter that matches no test fails.
 *
 * Rules for a test file:
 * - no main, and never initialize or finalize MPI or HYPRE, or create an mfem::Device (main does,
 *   once; a test that configures the device itself uses exaconstit::test::Device());
 * - no file-scope objects owning MPI or MFEM resources (they would outlive MPI), and helpers in
 *   an anonymous namespace, since all test files share one program;
 * - read command line input (an input deck, a case name) that follows gtest's flags with
 *   exaconstit::test::Arguments();
 * - a helper program the tests run (to write an input file, for example) is registered with
 *   EXACONSTIT_TEST_TOOL and runs as `exaconstit_tests --tool <name> <its arguments>`, before
 *   MPI is started: a tool that needs MPI initializes it itself.
 * The test files are compiled straight into the executable (exaconstit_add_test_sources in
 * test/CMakeLists.txt); in a static library the linker would drop their TESTs and tools.
 */

#include <string>
#include <vector>

namespace mfem {
class Device;
}

namespace exaconstit::test {

/**
 * @brief Command line arguments left after gtest has taken its own flags
 *
 * @return The arguments in order, without the program name (empty if there are none)
 */
const std::vector<std::string>& Arguments();

/**
 * @brief The process's mfem::Device, owned by main
 *
 * @return The device: configured with the --device <config> given on the command line, or else
 * unconfigured (MFEM then runs on the host), so that a test can configure it. MFEM allows one
 * Device object per process, configured at most once.
 */
mfem::Device& Device();

/// A helper program: called with its own argc / argv (argv[0] is the tool's name)
using ToolMain = int (*)(int argc, char* argv[]);

/**
 * @brief Make a helper program available as `exaconstit_tests --tool <name>`
 *
 * @param name Name given after --tool
 * @param tool_main The program's main function
 * @return true (so the registration can initialize a static variable)
 */
bool RegisterTool(const char* name, ToolMain tool_main);

} // namespace exaconstit::test

/**
 * @brief Register a helper program at startup (at file scope)
 *
 * @param name Name given after --tool (a string literal)
 * @param tool_main The program's main function, int f(int argc, char* argv[])
 */
#define EXACONSTIT_TEST_TOOL(name, tool_main)                                                 \
    namespace {                                                                               \
    [[maybe_unused]] const bool EXACONSTIT_TEST_CONCAT(exaconstit_test_tool_, __LINE__) =     \
        exaconstit::test::RegisterTool(name, tool_main);                                      \
    }

/// Helpers giving each EXACONSTIT_TEST_TOOL registration its own variable name
#define EXACONSTIT_TEST_CONCAT(a, b) EXACONSTIT_TEST_CONCAT_IMPL(a, b)
#define EXACONSTIT_TEST_CONCAT_IMPL(a, b) a##b
