/**
 * @file exaconstit_tests_main.cpp
 * @brief main of exaconstit_tests: starts MPI and HYPRE, then runs the selected tests or a tool
 *
 * See exaconstit_tests.hpp. Usage:
 *     exaconstit_tests [gtest flags] [--device <config>] [test arguments]
 *         run the tests --gtest_filter selects, on the MFEM device <config> (default: the host)
 *     exaconstit_tests --tool <name> [tool arguments]
 *         run a registered helper program
 */

#include "exaconstit_tests.hpp"

#include "mfem.hpp"

#include <cstdlib>
#include <cstring>
#include <iostream>
#include <map>
#include <string>
#include <vector>

#include <gtest/gtest.h>

namespace exaconstit::test {

namespace {

/// Arguments after gtest's flags, filled by main before the tests run
std::vector<std::string>& StoredArguments() {
    static std::vector<std::string> arguments;
    return arguments;
}

/// The device main creates, while the tests run
mfem::Device* g_device = nullptr;

/// Registered helper programs, by name (a function-local static, so registrations from other
/// files' static initializers find it constructed)
std::map<std::string, ToolMain>& Tools() {
    static std::map<std::string, ToolMain> tools;
    return tools;
}

} // namespace

const std::vector<std::string>& Arguments() {
    return StoredArguments();
}

mfem::Device& Device() {
    if (g_device == nullptr) {
        std::cerr << "exaconstit_tests: Device() called outside the tests" << std::endl;
        std::abort();
    }
    return *g_device;
}

bool RegisterTool(const char* name, ToolMain tool_main) {
    if (Tools().count(name) > 0) {
        std::cerr << "exaconstit_tests: two tools are registered as '" << name << "'"
                  << std::endl;
        std::abort();
    }
    Tools()[name] = tool_main;
    return true;
}

} // namespace exaconstit::test

int main(int argc, char* argv[]) {
    // A tool is a program of its own: it runs before MPI, HYPRE or a device are set up, and
    // starts MPI itself if it needs it
    if (argc >= 2 && std::strcmp(argv[1], "--tool") == 0) {
        auto& tools = exaconstit::test::Tools();
        const auto tool = (argc >= 3) ? tools.find(argv[2]) : tools.end();
        if (tool == tools.end()) {
            std::cerr << "usage: exaconstit_tests --tool <name> [arguments]; tools:";
            for (const auto& entry : tools) {
                std::cerr << " " << entry.first;
            }
            std::cerr << std::endl;
            return 2;
        }
        // The tool sees its own name as argv[0]
        return tool->second(argc - 2, argv + 2);
    }

    // MPI stays initialized for the whole run and is finalized at exit by MFEM, after HYPRE
    mfem::Mpi::Init(argc, argv);
    mfem::Hypre::Init();

    ::testing::InitGoogleTest(&argc, argv);
    // What is left after gtest's flags: "--device <config>" here, the rest for the tests
    std::string device_config;
    for (int i = 1; i < argc; i++) {
        if (std::strcmp(argv[i], "--device") == 0 && i + 1 < argc) {
            device_config = argv[++i];
        } else {
            exaconstit::test::StoredArguments().emplace_back(argv[i]);
        }
    }

    // One device for the whole process (MFEM allows one). Without --device it stays
    // unconfigured: MFEM runs on the host, and a test may configure it once. Once configured
    // (here or by a test), it releases the memory it manages when main returns, before HYPRE
    // and MPI are finalized and, in a build where MFEM uses Umpire, before Umpire's own objects
    // are gone.
    mfem::Device device;
    if (!device_config.empty()) {
        device.Configure(device_config);
    }
    exaconstit::test::g_device = &device;

    const int result = RUN_ALL_TESTS();
    exaconstit::test::g_device = nullptr;
    // A filter matching no test (a renamed suite, a file left out of the build) must not pass
    if (::testing::UnitTest::GetInstance()->test_to_run_count() == 0 &&
        !::testing::GTEST_FLAG(list_tests)) {
        std::cerr << "exaconstit_tests: no test matches the --gtest_filter given" << std::endl;
        return 1;
    }
    return result;
}
