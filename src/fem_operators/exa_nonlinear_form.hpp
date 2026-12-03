#pragma once

#include "mfem.hpp"

#include <cstddef>
#include <memory>

/**
 * @file exa_nonlinear_form.hpp
 * @brief A ParNonlinearForm whose full-assembly gradient can stay local
 *
 * With full assembly, mfem::ParNonlinearForm::GetGradient() assembles the local (L-DOF) gradient
 * A_l from the element matrices and then the parallel matrix K = P^T A_l P (P: the prolongation
 * from true DOFs to L-DOFs), which it keeps. A solver that needs a different assembled matrix,
 * such as the condensed periodic matrix Z^T K Z, would hold K and that matrix together.
 *
 * With deferred parallel assembly on, GetGradient() assembles only A_l and returns K with its
 * essential rows and columns eliminated as a matrix-free operator (P^T A_l P, one local sparse
 * product and two prolongations per application). AssembleRAP(T) then forms T^T A_l T for any
 * T with the L-DOF rows of P (T = P gives K, T = P Z the condensed matrix), so the only parallel
 * matrix held is the one the solver uses. Off (the default), the form behaves as its base class.
 */
class ExaParNonlinearForm : public mfem::ParNonlinearForm {
public:
    using mfem::ParNonlinearForm::ParNonlinearForm;

    /// Full assembly: keep the gradient local (see the file documentation)
    void SetDeferredParallelAssembly(bool deferred) {
        m_deferred = deferred;
    }

    bool DeferredParallelAssembly() const {
        return m_deferred;
    }

    /// The gradient at x; with deferred parallel assembly, the matrix-free K_e
    mfem::Operator& GetGradient(const mfem::Vector& x) const override;

    /**
     * @brief T^T A_l T for the local gradient of the last GetGradient() (collective)
     *
     * @param T L-DOFs x columns, with the row partition of the prolongation P
     * @return The parallel matrix, without essential elimination (owned by the caller)
     */
    std::unique_ptr<mfem::HypreParMatrix> AssembleRAP(const mfem::HypreParMatrix& T) const;

    /**
     * @brief Bytes of the gradient storage on this rank (memory report)
     *
     * `element_matrices`: the element matrices of element and full assembly (one dense
     * 3 n_nodes x 3 n_nodes matrix per element, from the sizes); `assembled`: with full assembly,
     * the local gradient A_l and the parallel matrix K the form keeps (none with deferred
     * parallel assembly). Both 0 with partial assembly, whose data the integrator holds.
     */
    struct GradientMemory {
        std::size_t element_matrices = 0;
        std::size_t assembled = 0;
    };
    GradientMemory GradientBytes() const;

    /// The prolongation P (L-DOFs x true DOFs) as a parallel matrix
    mfem::HypreParMatrix& GetProlongationMatrix() const {
        return *ParFESpace()->Dof_TrueDof_Matrix();
    }

private:
    /// K_e = P^T A_l P with the essential rows and columns eliminated, applied matrix-free
    class LocalGradient : public mfem::Operator {
    public:
        LocalGradient(const ExaParNonlinearForm& form) : m_form(form) {}

        void SetMatrix(const mfem::SparseMatrix& A_l);
        const mfem::SparseMatrix& GetMatrix() const {
            return *m_A_l;
        }
        void Mult(const mfem::Vector& x, mfem::Vector& y) const override;
        void MultTranspose(const mfem::Vector& x, mfem::Vector& y) const override;
        /// diag(P^T A_l P) = P^T diag(A_l) (each L-DOF of a rank maps to one true DOF); 1 on the
        /// essential DOFs
        void AssembleDiagonal(mfem::Vector& diag) const override;

    private:
        void Apply(const mfem::Vector& x, mfem::Vector& y, bool transpose) const;

        const ExaParNonlinearForm& m_form;
        const mfem::SparseMatrix* m_A_l = nullptr;
        mutable mfem::Vector m_x_e, m_x_l, m_y_l;
    };

    bool m_deferred = false;
    mutable std::unique_ptr<LocalGradient> m_local_gradient;
};
