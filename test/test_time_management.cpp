#include "sim_state/simulation_state.hpp"

#include <cmath>
#include <vector>

#include <gtest/gtest.h>

/**
 * @file test_time_management.cpp
 * @brief Retried steps of FIXED and CUSTOM time stepping (TimeManagement::UpdateDeltaTime())
 *
 * A step that fails is retried with dt * 0.25; once a retry converges, the rest of the user's step
 * is done in sub-steps of that size and the schedule then continues. The tests drive the time
 * manager by hand (success / failure of each attempt) and check the times, the custom dt index,
 * the end at t_final and the checkpoint guard.
 */

namespace {

ExaOptions CustomOptions(const std::vector<double>& dt_values) {
    ExaOptions options;
    options.time.time_type = TimeStepType::CUSTOM;
    TimeOptions::CustomTimeOptions custom;
    custom.nsteps = static_cast<int>(dt_values.size());
    custom.dt_values = dt_values;
    options.time.custom_time = custom;
    return options;
}

ExaOptions FixedOptions(const double dt, const double t_final) {
    ExaOptions options;
    options.time.time_type = TimeStepType::FIXED;
    TimeOptions::FixedTimeOptions fixed;
    fixed.dt = dt;
    fixed.t_final = t_final;
    options.time.fixed_time = fixed;
    return options;
}

/// Successful attempts until the tracker leaves SUBSTEP; returns the number of SUBSTEP results
int FinishSubSteps(TimeManagement& tm) {
    int sub_steps = 0;
    while (tm.UpdateDeltaTime(1, true) == TimeStep::SUBSTEP) {
        ++sub_steps;
        EXPECT_FALSE(tm.IsCheckpointSafe());
        EXPECT_LT(sub_steps, 1000);
        if (sub_steps >= 1000) {
            break;
        }
    }
    return sub_steps;
}

constexpr double TOL = 1e-12;

} // namespace

// Custom steps of 1: step 2 fails once, is finished in 4 sub-steps of 0.25, then step 3 (the next
// line of the schedule) follows
TEST(time_management, custom_retry_mid_run) {
    auto options = CustomOptions({1.0, 1.0, 1.0, 1.0});
    TimeManagement tm(options);
    EXPECT_EQ(tm.UpdateDeltaTime(1, true), TimeStep::NORMAL); // step 1 done
    EXPECT_NEAR(tm.GetTime(), 2.0, TOL);
    EXPECT_EQ(tm.UpdateDeltaTime(1, false), TimeStep::RETRIAL); // step 2 fails
    EXPECT_NEAR(tm.GetDeltaTime(), 0.25, TOL);
    EXPECT_NEAR(tm.GetTime(), 1.25, TOL);
    // The retry converges; 3 more sub-steps of 0.25 reach t = 2, then step 3 is scheduled
    EXPECT_EQ(FinishSubSteps(tm), 3);
    EXPECT_TRUE(tm.IsCheckpointSafe());
    EXPECT_EQ(tm.GetSimulationCycle(), 2u);
    EXPECT_NEAR(tm.GetDeltaTime(), 1.0, TOL);
    EXPECT_NEAR(tm.GetTime(), 3.0, TOL);
}

// Two failures in a row: 16 sub-steps of 1/16
TEST(time_management, custom_two_failures) {
    auto options = CustomOptions({1.0, 1.0, 1.0});
    TimeManagement tm(options);
    EXPECT_EQ(tm.UpdateDeltaTime(1, true), TimeStep::NORMAL);
    EXPECT_EQ(tm.UpdateDeltaTime(1, false), TimeStep::RETRIAL);
    EXPECT_EQ(tm.UpdateDeltaTime(1, false), TimeStep::RETRIAL);
    EXPECT_NEAR(tm.GetDeltaTime(), 1.0 / 16.0, TOL);
    EXPECT_NEAR(tm.GetTime(), 1.0 + 1.0 / 16.0, TOL);
    EXPECT_EQ(FinishSubSteps(tm), 15);
    EXPECT_EQ(tm.GetSimulationCycle(), 2u);
    EXPECT_NEAR(tm.GetTime(), 3.0, TOL);
}

// A failure on the final step: the sub-steps end at t_final and the run is finished, with no
// further step and no read past the end of the custom list
TEST(time_management, custom_retry_final_step) {
    auto options = CustomOptions({1.0, 1.0});
    TimeManagement tm(options);
    EXPECT_EQ(tm.UpdateDeltaTime(1, true), TimeStep::FINAL); // step 1 done, step 2 is the last
    EXPECT_NEAR(tm.GetTime(), 2.0, TOL);
    EXPECT_EQ(tm.UpdateDeltaTime(1, false), TimeStep::RETRIAL);
    EXPECT_NEAR(tm.GetTime(), 1.25, TOL);
    int sub_steps = 0;
    TimeStep state = TimeStep::SUBSTEP;
    while ((state = tm.UpdateDeltaTime(1, true)) == TimeStep::SUBSTEP) {
        ++sub_steps;
        ASSERT_LT(sub_steps, 10);
    }
    EXPECT_EQ(sub_steps, 3);
    EXPECT_EQ(state, TimeStep::FINISHED);
    EXPECT_TRUE(tm.IsFinished());
    EXPECT_NEAR(tm.GetTime(), 2.0, TOL);
    EXPECT_EQ(tm.GetCheckpointState().completed_cycles, 2u);
}

// The same with fixed steps: no extra zero-length step after t_final
TEST(time_management, fixed_retry_final_step) {
    auto options = FixedOptions(0.5, 1.0);
    TimeManagement tm(options);
    EXPECT_EQ(tm.UpdateDeltaTime(1, true), TimeStep::FINAL);
    EXPECT_EQ(tm.UpdateDeltaTime(1, false), TimeStep::RETRIAL);
    EXPECT_NEAR(tm.GetDeltaTime(), 0.125, TOL);
    TimeStep state = TimeStep::SUBSTEP;
    int sub_steps = 0;
    while ((state = tm.UpdateDeltaTime(1, true)) == TimeStep::SUBSTEP) {
        ++sub_steps;
        ASSERT_LT(sub_steps, 10);
    }
    EXPECT_EQ(sub_steps, 3);
    EXPECT_EQ(state, TimeStep::FINISHED);
    EXPECT_NEAR(tm.GetTime(), 1.0, TOL);
}

// A fixed step retried mid-run returns to the fixed dt afterwards
TEST(time_management, fixed_retry_mid_run) {
    auto options = FixedOptions(0.5, 2.0);
    TimeManagement tm(options);
    EXPECT_EQ(tm.UpdateDeltaTime(1, true), TimeStep::NORMAL);
    EXPECT_EQ(tm.UpdateDeltaTime(1, false), TimeStep::RETRIAL);
    EXPECT_EQ(FinishSubSteps(tm), 3);
    EXPECT_NEAR(tm.GetDeltaTime(), 0.5, TOL);
    EXPECT_NEAR(tm.GetTime(), 1.5, TOL);
}

// A sub-step that fails is not cut again: the step fails
TEST(time_management, custom_failure_in_sub_step) {
    auto options = CustomOptions({1.0, 1.0, 1.0});
    TimeManagement tm(options);
    EXPECT_EQ(tm.UpdateDeltaTime(1, true), TimeStep::NORMAL);
    EXPECT_EQ(tm.UpdateDeltaTime(1, false), TimeStep::RETRIAL);
    EXPECT_EQ(tm.UpdateDeltaTime(1, true), TimeStep::SUBSTEP);
    EXPECT_FALSE(tm.IsCheckpointSafe());
    EXPECT_EQ(tm.UpdateDeltaTime(1, false), TimeStep::FAILED);
}

// Steps without failures are unchanged: the custom list in order, FINISHED after the last
TEST(time_management, custom_no_failure) {
    auto options = CustomOptions({0.5, 0.25, 1.0});
    TimeManagement tm(options);
    EXPECT_EQ(tm.UpdateDeltaTime(1, true), TimeStep::NORMAL);
    EXPECT_NEAR(tm.GetDeltaTime(), 0.25, TOL);
    EXPECT_EQ(tm.UpdateDeltaTime(1, true), TimeStep::FINAL);
    EXPECT_NEAR(tm.GetDeltaTime(), 1.0, TOL);
    EXPECT_EQ(tm.UpdateDeltaTime(1, true), TimeStep::FINISHED);
    EXPECT_NEAR(tm.GetTime(), 1.75, TOL);
    EXPECT_EQ(tm.GetCheckpointState().completed_cycles, 3u);
}
