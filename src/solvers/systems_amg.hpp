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
    }

private:
    int m_dim;
    bool m_order_bynodes;
};
