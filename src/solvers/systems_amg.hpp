#pragma once

#include "mfem.hpp"

/**
 * @file systems_amg.hpp
 * @brief BoomerAMG for vector fields that keeps its component map across operator changes
 *
 * `mfem::HypreBoomerAMG::SetSystemsOptions(dim, order_bynodes)` builds the map from each DOF to
 * its velocity component from the operator's current height. Called before the first
 * SetOperator(), the height is 0, so for byNODES ordering (ExaConstit's default) hypre receives
 * no map and assumes interleaved (byVDIM) components; every later SetOperator() also resets the
 * hypre object. This class applies the systems options again after each SetOperator(), before
 * hypre's setup (which runs at the first Mult()).
 */
class SystemsBoomerAMG : public mfem::HypreBoomerAMG {
public:
    /**
     * @param dim           Number of vector components
     * @param order_bynodes Whether the DOFs are ordered by nodes (component blocks)
     */
    SystemsBoomerAMG(int dim, bool order_bynodes) : m_dim(dim), m_order_bynodes(order_bynodes) {
        SetSystemsOptions(m_dim, m_order_bynodes);
    }

    void SetOperator(const mfem::Operator& op) override {
        mfem::HypreBoomerAMG::SetOperator(op);
        SetSystemsOptions(m_dim, m_order_bynodes);
        // SetSystemsOptions() resets the aggressive coarsening and the strength threshold;
        // re-apply what was asked for
        ApplyLeanCoarsening();
    }

    /**
     * @brief Coarsening that keeps the hierarchy small, kept across operator changes
     *
     * @param aggressive_levels   Levels with aggressive coarsening, from the finest (0: none)
     * @param max_interp_elements Largest number of interpolation entries per row (0: hypre's
     *                            default)
     * @param strong_threshold    Strength-of-connection threshold (0: the systems default of
     *                            SetSystemsOptions(), 0.5)
     *
     * Used for periodic RVEs (SetPeriodicCoarsening()).
     */
    void SetLeanCoarsening(int aggressive_levels,
                           int max_interp_elements,
                           double strong_threshold = 0.0) {
        m_aggressive_levels = aggressive_levels;
        m_max_interp_elements = max_interp_elements;
        m_strong_threshold = strong_threshold;
        ApplyLeanCoarsening();
    }

    /// Periodic RVEs: AMG levels with aggressive coarsening, from the finest (hypre on the host)
    static constexpr int PERIODIC_AGGRESSIVE_LEVELS = 1;
    /// Periodic RVEs: largest number of interpolation entries per row (hypre on the host)
    static constexpr int PERIODIC_MAX_INTERP_ELEMENTS = 3;
    /// Periodic RVEs: strength-of-connection threshold (the systems default is 0.5)
    static constexpr double PERIODIC_STRONG_THRESHOLD = 0.25;

    /**
     * @brief The lean coarsening used for periodic RVEs (SystemDriver::SetupPeriodic())
     *
     * The wrap-around couplings of a periodic operator make the default hierarchy denser than for
     * the same mesh without periodicity. With hypre on the host: aggressive coarsening on the
     * finest level, at most three interpolation entries per row and a strength threshold of 0.25;
     * the hierarchy is then about as large as the non-periodic one. The threshold and the third
     * entry per row were measured on hex, tet and Voronoi RVEs with the rigid-mode correction:
     * about the same iterations, less run time and memory than 0.5 / 2.
     *
     * With hypre on a GPU, only the threshold. There MFEM's defaults coarsen with PMIS and turn
     * aggressive coarsening off on purpose (HypreBoomerAMG::SetDefaultOptions()), and hypre's
     * device version of the aggressive level's interpolation differs from the host one: the host
     * settings on top of PMIS gave several times the CG iterations and a longer run than the
     * threshold alone, which in turn ran a little faster than MFEM's GPU defaults.
     */
    void SetPeriodicCoarsening() {
        if (mfem::HypreUsingGPU()) {
            SetLeanCoarsening(0, 0, PERIODIC_STRONG_THRESHOLD);
        } else {
            SetLeanCoarsening(PERIODIC_AGGRESSIVE_LEVELS,
                              PERIODIC_MAX_INTERP_ELEMENTS,
                              PERIODIC_STRONG_THRESHOLD);
        }
    }

private:
    void ApplyLeanCoarsening() {
        if (m_aggressive_levels > 0) {
            SetAggressiveCoarsening(m_aggressive_levels);
        }
        if (m_max_interp_elements > 0) {
            HYPRE_BoomerAMGSetPMaxElmts(*this, m_max_interp_elements);
        }
        if (m_strong_threshold > 0.0) {
            HYPRE_BoomerAMGSetStrongThreshold(*this, m_strong_threshold);
        }
    }

    int m_dim;
    bool m_order_bynodes;
    int m_aggressive_levels = 0;
    int m_max_interp_elements = 0;
    double m_strong_threshold = 0.0;
};
