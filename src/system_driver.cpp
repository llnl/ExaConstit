
#include "system_driver.hpp"

#include "boundary_conditions/BCData.hpp"
#include "boundary_conditions/BCManager.hpp"
#include "solvers/trust_region_solver.hpp"
#include "utilities/mechanics_kernels.hpp"
#include "utilities/mechanics_log.hpp"
#include "utilities/unified_logger.hpp"

#include "mfem.hpp"
#include "mfem/general/forall.hpp"

#include "ECMech_const.h"
#include "RAJA/RAJA.hpp"

#include <algorithm>
#include <iostream>
#include <iterator>
#include <limits>
#include <map>
#include <sstream>
#include <utility>

/**
 * @brief Dirichlet boundary condition function for MFEM integration
 *
 * @param attr_id Boundary attribute identifier from the mesh
 * @param y Output vector where boundary condition values will be set
 *
 * @details This function serves as the interface between MFEM's boundary condition
 * system and ExaConstit's boundary condition management. It is used as a callback
 * function during finite element assembly to apply Dirichlet boundary conditions.
 *
 * The function:
 * 1. Gets the singleton BCManager instance
 * 2. Retrieves the appropriate BCData instance for the given boundary attribute
 * 3. Applies the boundary condition values to the output vector
 *
 * This function is typically passed to MFEM's VectorFunctionRestrictedCoefficient
 * or similar boundary condition mechanisms during system setup.
 *
 * @note The attr_id corresponds to mesh boundary attributes and must match the
 * boundary IDs used during BCManager initialization.
 */
void DirBdrFunc(int attr_id, mfem::Vector& y) {
    BCManager& bcManager = BCManager::GetInstance();
    BCData& bc = bcManager.GetBCInstance(attr_id);

    bc.SetDirBCs(y);
}

namespace {

void GetTrueDofsParallel(const mfem::ParGridFunction& gf, mfem::Vector& true_dofs) {
    // used to do something like:
    // gf.GetTrueDofs(true_dofs);
    // but looks like there are issues with that on the GPUs with newer versions of MFEM
    gf.ParallelAverage(true_dofs);
}

/**
 * @brief Helper function to find mesh bounding box for velocity gradient calculations
 *
 * @tparam T Device execution policy type (CPU/GPU)
 * @param space_dim Spatial dimension of the problem (2D or 3D)
 * @param nnodes Number of nodes in the mesh
 * @param class_device Device execution policy instance
 * @param nodes Pointer to mesh node coordinates vector
 * @param origin Output vector containing min and max coordinates [min_x, min_y, min_z, max_x,
 * max_y, max_z]
 *
 * @details Calculates the minimum and maximum coordinates of the mesh nodes across all
 * spatial dimensions. This information is needed for velocity gradient boundary conditions
 * that require knowledge of the mesh extent.
 *
 * The function:
 * 1. Handles the MFEM node ordering (xxx..., yyy..., zzz... rather than xyz, xyz...)
 * 2. Uses device-compatible reduction operations for GPU execution
 * 3. Performs MPI reductions to find global min/max across all processes
 * 4. Stores results in the origin vector with min values first, then max values
 *
 * @note This is a template function to support different device execution policies.
 * The "NVCC is the bane of my existence" comment refers to CUDA compiler limitations
 * that necessitated this template approach.
 */
template <class T>
void min_max_helper(const int space_dim,
                    const size_t nnodes,
                    const T& class_device,
                    mfem::Vector* const nodes,
                    mfem::Vector& origin) {
    // Our nodes are by default saved in xxx..., yyy..., zzz... ordering rather
    // than xyz, xyz, ...
    // So, the below should get us a device reference that can be used.
    const auto X = mfem::Reshape(nodes->Read(), nnodes, space_dim);
    mfem::Vector min_origin(space_dim);
    min_origin = std::numeric_limits<double>::max();
    mfem::Vector max_origin(space_dim);
    max_origin = -std::numeric_limits<double>::max();

    min_origin.HostReadWrite();
    max_origin.HostReadWrite();
    // We need to calculate the minimum point in the mesh to get the correct velocity gradient
    // across the part.
    RAJA::RangeSegment default_range(0, static_cast<long>(nnodes));
    if (class_device == RTModel::CPU) {
        for (int j = 0; j < space_dim; j++) {
            RAJA::ReduceMin<RAJA::seq_reduce, double> seq_min(std::numeric_limits<double>::max());
            RAJA::ReduceMax<RAJA::seq_reduce, double> seq_max(-std::numeric_limits<double>::max());
            RAJA::forall<RAJA::seq_exec>(default_range, [=](int i) {
                seq_min.min(X(i, j));
                seq_max.max(X(i, j));
            });
            min_origin(j) = seq_min.get();
            max_origin(j) = seq_max.get();
        }
    }
#if defined(RAJA_ENABLE_OPENMP)
    if (class_device == RTModel::OPENMP) {
        for (int j = 0; j < space_dim; j++) {
            RAJA::ReduceMin<RAJA::omp_reduce_ordered, double> omp_min(
                std::numeric_limits<double>::max());
            RAJA::ReduceMax<RAJA::omp_reduce_ordered, double> omp_max(
                -std::numeric_limits<double>::max());
            RAJA::forall<RAJA::omp_parallel_for_exec>(default_range, [=](int i) {
                omp_min.min(X(i, j));
                omp_max.max(X(i, j));
            });
            min_origin(j) = omp_min.get();
            max_origin(j) = omp_max.get();
        }
    }
#endif
#if defined(RAJA_ENABLE_CUDA) || defined(RAJA_ENABLE_HIP)
    if (class_device == RTModel::GPU) {
#if defined(RAJA_ENABLE_CUDA)
        using gpu_reduce = RAJA::cuda_reduce;
        using gpu_policy = RAJA::cuda_exec<1024>;
#else
        using gpu_reduce = RAJA::hip_reduce;
        using gpu_policy = RAJA::hip_exec<1024>;
#endif
        for (int j = 0; j < space_dim; j++) {
            RAJA::ReduceMin<gpu_reduce, double> gpu_min(std::numeric_limits<double>::max());
            RAJA::ReduceMax<gpu_reduce, double> gpu_max(-std::numeric_limits<double>::max());
            RAJA::forall<gpu_policy>(default_range, [=] RAJA_DEVICE(int i) {
                gpu_min.min(X(i, j));
                gpu_max.max(X(i, j));
            });
            min_origin(j) = gpu_min.get();
            max_origin(j) = gpu_max.get();
        }
    }
#endif
    MPI_Allreduce(min_origin.HostRead(),
                  origin.HostReadWrite(),
                  space_dim,
                  MPI_DOUBLE,
                  MPI_MIN,
                  MPI_COMM_WORLD);
    MPI_Allreduce(max_origin.HostRead(),
                  &origin.HostReadWrite()[space_dim],
                  space_dim,
                  MPI_DOUBLE,
                  MPI_MAX,
                  MPI_COMM_WORLD);
} // End of finding max and min locations
} // namespace

bool is_vgrad_option_flag(const std::shared_ptr<SimulationState> sim_state) {
    const auto& bo = sim_state->GetOptions().boundary_conditions;
    if (bo.vgrad_bcs.size() > 0) {
        if (bo.vgrad_bcs[0].origin) {
            return true;
        }
    }
    return false;
}

bool is_expt_mono_flag(const std::shared_ptr<SimulationState> sim_state) {
    return sim_state->GetOptions().boundary_conditions.mono_def_bcs;
}

SystemDriver::SystemDriver(std::shared_ptr<SimulationState> sim_state)
    : class_device(sim_state->GetOptions().solvers.rtmodel),
      vgrad_origin_flag(is_vgrad_option_flag(sim_state)),
      mono_def_flag(is_expt_mono_flag(sim_state)), m_sim_state(sim_state) {
    CALI_CXX_MARK_SCOPE("system_driver_init");
    m_memory_report = exaconstit::memory::CaliperIsRunning();

    const auto& options = sim_state->GetOptions();

    auto mesh = m_sim_state->GetMesh();
    auto fe_space = m_sim_state->GetMeshParFiniteElementSpace();
    const int space_dim = mesh->SpaceDimension();
    // set the size of the essential boundary conditions attribute array
    ess_bdr["total"] = mfem::Array<int>();
    ess_bdr["total"].SetSize(mesh->bdr_attributes.Max());
    ess_bdr["total"] = 0;
    ess_bdr["ess_vel"] = mfem::Array<int>();
    ess_bdr["ess_vel"].SetSize(mesh->bdr_attributes.Max());
    ess_bdr["ess_vel"] = 0;
    ess_bdr["ess_vgrad"] = mfem::Array<int>();
    ess_bdr["ess_vgrad"].SetSize(mesh->bdr_attributes.Max());
    ess_bdr["ess_vgrad"] = 0;

    ess_bdr_component["total"] = mfem::Array2D<bool>();
    ess_bdr_component["total"].SetSize(mesh->bdr_attributes.Max(), space_dim);
    ess_bdr_component["total"] = false;
    ess_bdr_component["ess_vel"] = mfem::Array2D<bool>();
    ess_bdr_component["ess_vel"].SetSize(mesh->bdr_attributes.Max(), space_dim);
    ess_bdr_component["ess_vel"] = false;
    ess_bdr_component["ess_vgrad"] = mfem::Array2D<bool>();
    ess_bdr_component["ess_vgrad"].SetSize(mesh->bdr_attributes.Max(), space_dim);
    ess_bdr_component["ess_vgrad"] = false;

    ess_bdr_scale.SetSize(mesh->bdr_attributes.Max(), space_dim);
    ess_bdr_scale = 0.0;
    ess_velocity_gradient.SetSize(space_dim * space_dim, mfem::Device::GetMemoryType());
    ess_velocity_gradient.UseDevice(true);

    vgrad_origin.SetSize(space_dim, mfem::Device::GetMemoryType());
    vgrad_origin.UseDevice(true);
    if (vgrad_origin_flag) {
        // Written on the host through HostWrite(): `vgrad_origin = 0.0` would run on the device
        // (UseDevice) and leave the host copy stale for the element writes below.
        // already checked if this exists
        auto origin = sim_state->GetOptions().boundary_conditions.vgrad_bcs[0].origin;
        double* origin_h = vgrad_origin.HostWrite();
        origin_h[0] = (*origin)[0];
        origin_h[1] = (*origin)[1];
        origin_h[2] = (*origin)[2];
    }

    // Set things to the initial step
    BCManager::GetInstance().GetUpdateStep(1);
    BCManager::GetInstance().UpdateBCData(
        ess_bdr, ess_bdr_scale, ess_velocity_gradient, ess_bdr_component);
    mech_operator = std::make_shared<NonlinearMechOperator>(
        ess_bdr["total"], ess_bdr_component["total"], m_sim_state);
    model = mech_operator->GetModel();

    if (mono_def_flag) {
        const auto nodes = mesh->GetNodes();
        const int nnodes = nodes->Size() / space_dim;
        mfem::Vector origin(space_dim * 2, mfem::Device::GetMemoryType());
        origin.UseDevice(true);
        origin = 0.0;
        // Just scoping variable usage so we can reuse variables if we'd want to
        // CUDA once again is limiting us from writing normal C++
        // code so had to move to a helper function for this part...
        min_max_helper(space_dim, static_cast<size_t>(nnodes), class_device, nodes, origin);

        mfem::Array<int> ess_vdofs, ess_tdofs, ess_true_dofs;
        ess_vdofs.SetSize(fe_space->GetVSize());
        ess_vdofs = 0;
        // We need to set the ess_vdofs doing something like ess_vdofs[i] = -1;
        // However, the compiler thinks ess_vdofs is const when trying to do this in
        // the later loop, so we turn to lambda fcns to do this so the compiler picks
        // the right mfem::Array::operator[](int i) fcn.
        auto f = [&ess_vdofs](int i) {
            ess_vdofs[i] = -1;
        };
        const auto X = mfem::Reshape(nodes->HostRead(), nnodes, space_dim);
        // For this we would need to set up the true dofs at start of simulation
        // before anything actually moves
        // X's dofs would be at global min(x, z)
        // Y's dofs would be at global min(x, y, z)
        // Z's dofs would be at global min(z) | global max(z)
        RAJA::RangeSegment default_range(0, nnodes);
        RAJA::forall<RAJA::seq_exec>(default_range, [=](int i) {
            const double x_diff_min = std::abs(X(i, 0) - origin(0));
            const double y_diff_min = std::abs(X(i, 1) - origin(1));
            const double z_diff_min = std::abs(X(i, 2) - origin(2));
            const double z_diff_max = std::abs(X(i, 2) - origin(5));
            if (x_diff_min < 1e-12 && z_diff_min < 1e-12) {
                auto dof = fe_space->DofToVDof(i, 0);
                f(dof);
            }
            if (x_diff_min < 1e-12 && y_diff_min < 1e-12 && z_diff_min < 1e-12) {
                auto dof = fe_space->DofToVDof(i, 1);
                f(dof);
            }
            if (z_diff_min < 1e-12 || z_diff_max < 1e-12) {
                auto dof = fe_space->DofToVDof(i, 2);
                f(dof);
            }
        }); // end loop over nodes
        // Taken from mfem::FiniteElementSpace::GetEssentialTrueDofs(...)
        fe_space->Synchronize(ess_vdofs);
        fe_space->GetRestrictionMatrix()->BooleanMult(ess_vdofs, ess_tdofs);
        fe_space->MarkerToList(ess_tdofs, ess_true_dofs);
        mech_operator->UpdateEssTDofs(ess_true_dofs, mono_def_flag);
    }

    ess_bdr_func = std::make_unique<mfem::VectorFunctionRestrictedCoefficient>(
        space_dim, DirBdrFunc, ess_bdr["ess_vel"], ess_bdr_scale);

    // With EA or PA assembly no global matrix is formed, so the preconditioner is ExaConstit's
    // own Jacobi or block Jacobi smoother (NonlinearMechOperator::GetPAPreconditioner()).
    auto& linear_solvers = options.solvers.linear_solver;
    if (options.solvers.assembly != AssemblyType::FULL) {
        J_prec = mech_operator->GetPAPreconditioner();
    } else {
        if (linear_solvers.preconditioner == PreconditionerType::AMG) {
            const int problem_dim = m_sim_state->GetMesh()->SpaceDimension();
            const bool order_bynodes = (fe_space->GetOrdering() == mfem::Ordering::byNODES);
            // Systems AMG with the velocity's component map, re-applied at every SetOperator()
            // (solvers/systems_amg.hpp)
            auto prec_amg = std::make_shared<SystemsBoomerAMG>(problem_dim, order_bynodes);
            prec_amg->SetPrintLevel(linear_solvers.print_level);
            J_prec = prec_amg;
        } else if (linear_solvers.preconditioner == PreconditionerType::ILU) {
            auto J_hypreEuclid = std::make_shared<mfem::HypreEuclid>(fe_space->GetComm());
            J_prec = J_hypreEuclid;
        } else if (linear_solvers.preconditioner == PreconditionerType::L1GS) {
            auto J_hypreSmoother = std::make_shared<mfem::HypreSmoother>();
            J_hypreSmoother->SetType(mfem::HypreSmoother::l1GS);
            J_hypreSmoother->SetPositiveDiagonal(true);
            J_prec = J_hypreSmoother;
        } else if (linear_solvers.preconditioner == PreconditionerType::CHEBYSHEV) {
            auto J_hypreSmoother = std::make_shared<mfem::HypreSmoother>();
            J_hypreSmoother->SetType(mfem::HypreSmoother::Chebyshev);
            J_prec = J_hypreSmoother;
        } else if (linear_solvers.preconditioner == PreconditionerType::AMGF) {
            // Periodic BCs only (options validation): built in SetupPeriodic(), which knows C
            J_prec = nullptr;
        } else {
            auto J_hypreSmoother = std::make_shared<mfem::HypreSmoother>();
            J_hypreSmoother->SetType(mfem::HypreSmoother::l1Jacobi);
            J_hypreSmoother->SetPositiveDiagonal(true);
            J_prec = J_hypreSmoother;
        }
    }

    if (linear_solvers.solver_type == LinearSolverType::GMRES) {
        J_solver = std::make_shared<mfem::GMRESSolver>(fe_space->GetComm());
    } else if (linear_solvers.solver_type == LinearSolverType::CG) {
        J_solver = std::make_shared<mfem::CGSolver>(fe_space->GetComm());
    } else if (linear_solvers.solver_type == LinearSolverType::BICGSTAB) {
        J_solver = std::make_shared<mfem::BiCGSTABSolver>(fe_space->GetComm());
    } else {
        J_solver = std::make_shared<mfem::MINRESSolver>(fe_space->GetComm());
    }

    // The relative tolerance should be at this point or smaller
    J_solver->SetRelTol(linear_solvers.rel_tol);
    // The absolute tolerance could probably get even smaller then this
    J_solver->SetAbsTol(linear_solvers.abs_tol);
    J_solver->SetMaxIter(linear_solvers.max_iter);
    J_solver->SetPrintLevel(linear_solvers.print_level);
    if (J_prec) { // AMGF: set in SetupPeriodic()
        J_solver->SetPreconditioner(*J_prec);
    }

    auto nonlinear_solver = options.solvers.nonlinear_solver;
    newton_iter = nonlinear_solver.iter;
    m_periodic_warm_start = nonlinear_solver.periodic_warm_start;
    if (nonlinear_solver.nl_solver == NonlinearSolverType::NR) {
        newton_solver = std::make_unique<ExaNewtonSolver>(
            m_sim_state->GetMeshParFiniteElementSpace()->GetComm());
    } else if (nonlinear_solver.nl_solver == NonlinearSolverType::NRLS) {
        newton_solver = std::make_unique<ExaNewtonLSSolver>(
            m_sim_state->GetMeshParFiniteElementSpace()->GetComm());
    } else if (nonlinear_solver.nl_solver == NonlinearSolverType::TRDOG) {
        // Build the trust-region dogleg solver and configure delta-control
        // parameters from the parsed TOML options. If the user did not supply
        // a [trust_region] sub-table, the solver's internal defaults (matching
        // SNLS's TrDeltaControl defaults) are used.
        auto tr_solver = std::make_unique<ExaTrustRegionSolver>(
            m_sim_state->GetMeshParFiniteElementSpace()->GetComm());

        if (nonlinear_solver.trust_region.has_value()) {
            const auto& tr_opts = nonlinear_solver.trust_region.value();
            TrDeltaControl ctrl;
            ctrl.deltaInit = tr_opts.delta_init;
            ctrl.deltaMin = tr_opts.delta_min;
            ctrl.deltaMax = tr_opts.delta_max;
            ctrl.xiLG = tr_opts.xi_lg;
            ctrl.xiUG = tr_opts.xi_ug;
            ctrl.xiLO = tr_opts.xi_lo;
            ctrl.xiUO = tr_opts.xi_uo;
            ctrl.xiIncDelta = tr_opts.xi_inc;
            ctrl.xiDecDelta = tr_opts.xi_dec;
            ctrl.xiForcedIncDelta = tr_opts.xi_forced_inc;
            ctrl.rejectResIncrease = tr_opts.reject_increase;
            tr_solver->SetTrustRegionControl(ctrl);
        }

        newton_solver = std::move(tr_solver);

        // Sanity check: TRDOG requires gradient transpose support (J^T*r). For
        // PA mode, this requires the native PA transpose kernels in the
        // integrator. EA and FULL always support transpose. We warn rather than
        // hard-fail here because PA support exists once the kernels are wired.
        if (options.solvers.assembly == AssemblyType::PA) {
            mfem::out << "Note: TRDOG with PA assembly requires native PA transpose "
                      << "kernels in the gradient operator.\n";
        }
    }

    // Set the newton solve parameters
    newton_solver->iterative_mode = true;
    newton_solver->SetSolver(J_solver);
    newton_solver->SetOperator(mech_operator);
    // SetPrintLevel also makes sure only rank 0 prints the nonlinear solver output
    newton_solver->SetPrintLevel(nonlinear_solver.print_info);
    newton_solver->SetRelTol(nonlinear_solver.rel_tol);
    newton_solver->SetAbsTol(nonlinear_solver.abs_tol);
    newton_solver->SetMaxIter(nonlinear_solver.iter);
    // The TRDOG solver does not use the adaptive tolerance (SolverOptions::validate warns).
    if (linear_solvers.adaptive_rel_tol &&
        nonlinear_solver.nl_solver != NonlinearSolverType::TRDOG) {
        newton_solver->SetAdaptiveLinearTolerance(linear_solvers.rel_tol,
                                                  linear_solvers.max_rel_tol);
    }

    if (options.mesh.periodicity) {
        SetupPeriodic();
    }
}

exaconstit::periodic::PeriodicityMask SystemDriver::PeriodicMaskOfEntry(int entry) const {
    using namespace exaconstit::periodic;
    const auto& options = m_sim_state->GetOptions();
    const auto& periodic_bcs = options.boundary_conditions.periodic_bcs;
    if (periodic_bcs.empty()) {
        return PeriodicityMask::Full();
    }
    // Attribute -> box face from the geometry; both faces of a pair need the same code
    PeriodicityMask mask;
    PeriodicBox box(*m_sim_state->GetRefCoords(), options.mesh.periodic_tolerance);
    // Messages name the boundary attributes and component codes as written in the deck and the
    // faces by axis and side (x minimum, ...), not by the internal face numbers
    std::array<int, 6> code_of_face = {-1, -1, -1, -1, -1, -1};
    std::array<int, 6> attribute_of_face = {-1, -1, -1, -1, -1, -1};
    const auto& bc = periodic_bcs[entry];
    for (size_t i = 0; i < bc.essential_ids.size(); i++) {
        const int face = box.GetFaceOfAttribute(bc.essential_ids[i]);
        MFEM_VERIFY(face >= 0,
                    "BCs.periodic_bcs: boundary attribute " << bc.essential_ids[i]
                                                            << " is not on a box face");
        MFEM_VERIFY(code_of_face[face] < 0 || code_of_face[face] == bc.essential_comps[i],
                    "BCs.periodic_bcs: boundary attributes "
                        << attribute_of_face[face] << " and " << bc.essential_ids[i]
                        << " both lie on the " << PeriodicBox::FaceName(face)
                        << " face of the box but have different component codes ("
                        << code_of_face[face] << " and " << bc.essential_comps[i] << ")");
        code_of_face[face] = bc.essential_comps[i];
        attribute_of_face[face] = bc.essential_ids[i];
    }
    auto face_listing = [&](int face) {
        std::ostringstream text;
        text << "the " << PeriodicBox::FaceName(face) << " face";
        if (code_of_face[face] < 0) {
            text << " is not listed";
        } else {
            text << " (boundary attribute " << attribute_of_face[face] << ") has code "
                 << code_of_face[face];
        }
        return text.str();
    };
    for (int axis = 0; axis < 3; axis++) {
        const int lo = code_of_face[2 * axis], hi = code_of_face[2 * axis + 1];
        MFEM_VERIFY(lo == hi,
                    "BCs.periodic_bcs: list both "
                        << "xyz"[axis] << " faces of the box with the same component code: "
                        << face_listing(2 * axis) << ", " << face_listing(2 * axis + 1));
        std::array<bool, 3> comps = {false, false, false};
        if (lo > 0) {
            BCData::GetComponents(lo, comps);
        }
        mask.face_pair[axis] = comps;
    }
    return mask;
}

int SystemDriver::PeriodicEntryOfCurrentStep() const {
    // Entry k of [[BCs.periodic_bcs]] is active from update_steps[k] on (one entry: all steps)
    const auto& bcs = m_sim_state->GetOptions().boundary_conditions;
    if (bcs.periodic_bcs.size() <= 1) {
        return 0;
    }
    const int step = std::max(1, BCManager::GetInstance().GetCurrentStep());
    int entry = 0;
    for (size_t k = 0; k < bcs.update_steps.size() && k < bcs.periodic_bcs.size(); k++) {
        if (bcs.update_steps[k] <= step) {
            entry = static_cast<int>(k);
        }
    }
    return entry;
}

namespace {
/// Name of the periodic BC multipliers among SimulationState's solver checkpoint vectors
constexpr const char* PERIODIC_MULTIPLIERS_CHECKPOINT_NAME = "periodic_multipliers";
} // namespace

void SystemDriver::SetupPeriodic() {
    CALI_CXX_MARK_SCOPE("system_driver_periodic_setup");
    const long peak_before_kb = m_memory_report ? exaconstit::memory::PeakResidentKb() : 0;
    using namespace exaconstit::periodic;
    const auto& options = m_sim_state->GetOptions();
    auto fe_space = m_sim_state->GetMeshParFiniteElementSpace();
    auto ref_coords = m_sim_state->GetRefCoords();

    m_periodic_entry = PeriodicEntryOfCurrentStep();
    m_periodic = std::make_unique<PeriodicConstraints>(*fe_space,
                                                       *ref_coords,
                                                       PeriodicMaskOfEntry(m_periodic_entry),
                                                       options.mesh.periodic_tolerance);
    m_periodic_operator = std::make_shared<ConstrainedMechOperator>(*mech_operator, *m_periodic);
    if (options.solvers.linear_solver.preconditioner == PreconditionerType::AMGF) {
        m_periodic_amgf = std::make_shared<PeriodicAMGF>(*m_periodic,
                                                         fe_space->GetVDim(),
                                                         fe_space->GetOrdering() ==
                                                             mfem::Ordering::byNODES,
                                                         options.solvers.linear_solver.print_level);
        J_prec = m_periodic_amgf;
    }
    const auto& linear_solver = options.solvers.linear_solver;
    // Periodic RVEs: a coarser AMG hierarchy (SystemsBoomerAMG::SetPeriodicCoarsening())
    if (auto* amg = dynamic_cast<SystemsBoomerAMG*>(J_prec.get())) {
        amg->SetPeriodicCoarsening();
    }
    // Full assembly: keep the tangent local and assemble only the matrix the periodic solver
    // preconditions with (the condensed matrix or K_gamma), not K as well
    DeferredGradient deferred;
    if (options.solvers.assembly == AssemblyType::FULL) {
        mech_operator->SetDeferredFullAssembly(true);
        deferred.assemble_rap = [this](const mfem::HypreParMatrix& T) {
            return mech_operator->AssembleGradientRAP(T);
        };
        deferred.prolongation = &mech_operator->GetProlongationMatrix();
    }
    if (linear_solver.periodic_formulation == PeriodicFormulation::CONDENSED) {
        // Condense the non-mortar velocities (theory manual §14.7). Newton's linear solver
        // becomes the condensed solve, which runs J_solver on the SPD condensed system with the
        // user's hypre preconditioner (full assembly) or (block) Jacobi on its diagonal (EA / PA).
        const bool full = options.solvers.assembly == AssemblyType::FULL;
        CondensedSaddlePointSolver::NodeBlocks node_blocks;
        if (!full && linear_solver.preconditioner == PreconditionerType::BLOCK_JACOBI) {
            node_blocks = [this]() -> const mfem::Vector& {
                return mech_operator->GetNodeBlocks();
            };
        }
        m_periodic_condensed = std::make_shared<CondensedSaddlePointSolver>(
            *m_periodic, J_solver, full ? J_prec : nullptr, node_blocks);
        m_periodic_condensed->SetDeferredGradient(deferred);
        m_periodic_condensed->SetRelTol(linear_solver.rel_tol);
        m_periodic_condensed->SetAbsTol(linear_solver.abs_tol);
        m_periodic_condensed->SetMaxIter(linear_solver.max_iter);
        if (options.solvers.nonlinear_solver.nl_solver == NonlinearSolverType::TRDOG) {
            // The trust region works on the condensed residual: its merit is a force residual
            // with the constraint eliminated (theory manual §14.9)
            m_periodic_condensed_residual = std::make_shared<CondensedMechOperator>(
                *m_periodic_operator, *m_periodic_condensed);
            m_periodic_step_solver = std::make_shared<CondensedStepSolver>(*m_periodic_condensed);
            m_periodic_step_solver->SetRelTol(linear_solver.rel_tol);
            m_periodic_step_solver->SetAbsTol(linear_solver.abs_tol);
            m_periodic_step_solver->SetMaxIter(linear_solver.max_iter);
            newton_solver->SetSolver(m_periodic_step_solver);
        } else {
            newton_solver->SetSolver(m_periodic_condensed);
        }
        if (!full) {
            // The condensed solve builds its own Jacobi from K_e's diagonal or node blocks
            mech_operator->SetOwnPreconditionerSetup(false);
        }
    } else {
        // GMRES: block upper-triangular preconditioner; MINRES: block diagonal (symmetric)
        const bool gmres = linear_solver.solver_type == LinearSolverType::GMRES;
        m_periodic_prec = std::make_shared<SaddlePointPreconditioner>(
            *m_periodic, J_prec, gmres, linear_solver.periodic_augmentation);
        m_periodic_prec->SetDeferredGradient(deferred);
        J_solver->SetPreconditioner(*m_periodic_prec);
    }
    m_lambda.UseDevice(true);
    UpdatePeriodicBCs(); // essential DOFs (corners and velocity_bcs), sizes, lambda = 0
    if (m_periodic_amgf && m_sim_state->GetMPIID() == 0) {
        std::cout << "Periodic BCs: AMGF subspace of " << m_periodic_amgf->GetSubspaceSize()
                  << " of " << fe_space->GlobalTrueVSize() << " velocity DOFs\n";
    }
    if (m_sim_state->GetMPIID() == 0) {
        std::cout << "Periodic BCs: " << m_periodic->NumElementsWithoutMultiplier()
                  << " boundary elements without a multiplier, "
                  << m_periodic->NumExtendedElements()
                  << " covered by an extended neighbouring multiplier\n";
        if (m_periodic->NumNonMultilinearElements() > 0) {
            std::cout << "Periodic BCs: warning: " << m_periodic->NumNonMultilinearElements()
                      << " order-" << fe_space->GetMaxElementOrder()
                      << " boundary elements are not the (bi)linear map of their vertices (nodes "
                         "moved off their straight-sided positions); the constraint evaluates "
                         "their shape functions as if they were, so the patch test is not exact "
                         "on these elements\n";
        }
        if (m_periodic->NumMixedFaces() > 0) {
            std::cout << "Periodic BCs: warning: " << m_periodic->NumMixedFaces()
                      << " box faces are meshed with both triangles and quadrilaterals at order "
                      << fe_space->GetMaxElementOrder()
                      << "; their shared nodes are unity nodes in one and not in the other, so "
                         "the patch test is not exact on these faces\n";
        }
    }
    if (m_memory_report) {
        m_periodic_setup_peak_growth_kb = exaconstit::memory::PeakResidentKb() - peak_before_kb;
    }
}

void SystemDriver::ReportMemory() {
    CALI_CXX_MARK_SCOPE("system_driver_memory_report");
    m_memory_reported = true;
    using exaconstit::memory::VectorBytes;
    exaconstit::memory::MemoryReport report;
    auto fe_space = m_sim_state->GetMeshParFiniteElementSpace();
    report.AddCount("elements", m_sim_state->GetMesh()->GetNE());
    report.AddCount("velocity true DOFs", fe_space->GetTrueVSize());

    const SimulationState::MemoryUsage state = m_sim_state->MemoryBytes();
    report.AddHeading("mesh and fields");
    report.AddBytes("mesh, estimate", static_cast<double>(state.mesh));
    report.AddBytes("finite element spaces", static_cast<double>(state.fe_spaces));
    report.AddBytes("nodal fields", static_cast<double>(state.grid_functions));
    report.AddHeading("quadrature points");
    report.AddBytes("material state variables", static_cast<double>(state.state_variables));
    report.AddBytes("stress, tangent and other data", static_cast<double>(state.quadrature_data));

    const NonlinearMechOperator::MemoryUsage oper = mech_operator->MemoryBytes();
    report.AddHeading("stiffness and operator");
    report.AddBytes("element matrices (EA, FULL)", static_cast<double>(oper.element_matrices));
    report.AddBytes("assembled matrices (FULL)", static_cast<double>(oper.assembled_matrices));
    report.AddBytes("integrator geometry and stress", static_cast<double>(oper.integrator));
    report.AddBytes("operator work vectors", static_cast<double>(oper.work_vectors));

    report.AddHeading("solvers");
    report.AddBytes("Newton work vectors", static_cast<double>(newton_solver->MemoryBytes()));
    // The Krylov solver's vectors are the size of the operator it solves (with periodic BCs the
    // condensed or [v; lambda] system)
    const int krylov_vectors = exaconstit::memory::KrylovWorkVectorCount(J_solver.get());
    if (krylov_vectors >= 0) {
        report.AddBytes("Krylov work vectors, estimate",
                        static_cast<double>(krylov_vectors) * J_solver->Height() * sizeof(double));
    } else {
        report.AddNotCounted("Krylov work vectors");
    }
    if (oper.jacobi_preconditioner > 0) {
        report.AddBytes("preconditioner (Jacobi)", static_cast<double>(oper.jacobi_preconditioner));
    } else if (auto* amg = dynamic_cast<mfem::HypreBoomerAMG*>(J_prec.get())) {
        report.AddBytes("preconditioner (AMG hierarchy)",
                        static_cast<double>(exaconstit::memory::BoomerAMGBytes(*amg)));
    } else {
        report.AddNotCounted("preconditioner");
    }

    if (m_periodic) {
        AddPeriodicMemoryLines(report);
    }

    report.AddHeading("process");
    report.AddBytes("peak resident memory", exaconstit::memory::PeakResidentKb() * 1024.0);
    const double device_bytes = exaconstit::memory::DeviceMemoryInUseBytes();
    if (device_bytes >= 0.0) {
        report.AddBytes("device memory in use (whole GPU)", device_bytes);
    }
    report.Print(fe_space->GetComm(), std::cout, "Memory per rank after the first step");
}

void SystemDriver::AddPeriodicMemoryLines(exaconstit::memory::MemoryReport& report) const {
    using exaconstit::periodic::VectorBytes;
    std::size_t solver = 0, rigid = 0, tangent = 0;
    if (m_periodic_condensed) {
        solver = m_periodic_condensed->MemoryBytes();
        rigid = m_periodic_condensed->RigidModeBytes();
        tangent = m_periodic_condensed->CondensedMatrixBytes();
    } else if (m_periodic_prec) {
        solver = m_periodic_prec->MemoryBytes();
        rigid = m_periodic_prec->RigidModeBytes();
        tangent = m_periodic_prec->TangentMatrixBytes();
    }
    report.AddHeading("periodic BCs");
    report.AddCount("surface nodes", m_periodic->NumSurfaceNodes());
    report.AddCount("constraint rows", m_periodic->NumRows());
    report.AddBytes("constraint C, lists, integrals",
                    static_cast<double>(m_periodic->MemoryBytes()));
    report.AddBytes("constrained operator work vectors",
                    static_cast<double>(m_periodic_operator->MemoryBytes()));
    report.AddBytes("condensation / saddle preconditioner", static_cast<double>(solver));
    report.AddBytes("rigid-mode correction", static_cast<double>(rigid));
    report.AddBytes("condensed / augmented matrix, replaces K", static_cast<double>(tangent));
    report.AddBytes("lambda and its copies",
                    static_cast<double>(VectorBytes(m_lambda) + VectorBytes(m_lambda_start) +
                                        VectorBytes(m_lambda_before_corrector)));
    report.AddBytes("peak growth in the periodic setup, lower bound",
                    m_periodic_setup_peak_growth_kb * 1024.0);
}

void SystemDriver::UpdatePeriodicBCs() {
    // The essential DOFs are the pinned box corners and the [[BCs.velocity_bcs]] DOFs, which may
    // only act on faces / components that are not periodic. A node fixed by velocity_bcs that is
    // also tied (the perimeter of a non-periodic face) gives up its multiplier in that component.
    const int entry = PeriodicEntryOfCurrentStep();
    const exaconstit::periodic::PeriodicityMask mask = PeriodicMaskOfEntry(entry);
    {
        exaconstit::periodic::PeriodicBox box(*m_sim_state->GetRefCoords(),
                                              m_sim_state->GetOptions().mesh.periodic_tolerance);
        const auto& vel_marker = ess_bdr["ess_vel"];
        const auto& vel_comps = ess_bdr_component["ess_vel"];
        for (int a = 0; a < vel_marker.Size(); a++) {
            const int face = vel_marker[a] ? box.GetFaceOfAttribute(a + 1) : -1;
            for (int c = 0; face >= 0 && c < 3; c++) {
                MFEM_VERIFY(!(vel_comps(a, c) && mask.face_pair[face / 2][c]),
                            "BCs.velocity_bcs on boundary attribute "
                                << a + 1 << " fixes velocity component " << c + 1 << " ("
                                << "xyz"[c]
                                << "), which is periodic on that face (BCs.periodic_bcs)");
            }
        }
    }
    mfem::Array<int> velocity_tdofs;
    if (ess_bdr["ess_vel"].Sum() > 0) {
        m_sim_state->GetMeshParFiniteElementSpace()->GetEssentialTrueDofs(
            ess_bdr["ess_vel"], velocity_tdofs, ess_bdr_component["ess_vel"]);
    }

    const mfem::Array<int> old_rows = m_periodic->GetRowTrueDofs();
    mfem::Vector old_lambda(m_lambda);
    // One re-assembly of C from the cached pairing and integrals (a new [[BCs.periodic_bcs]]
    // entry, new velocity_bcs DOFs, or both)
    m_periodic->SetMaskAndOtherEssentialTrueDofs(mask, velocity_tdofs);
    m_periodic_entry = entry;
    if (m_periodic_amgf) {
        m_periodic_amgf->UpdateConstraints();
    }
    mech_operator->UpdateEssTDofs(m_periodic->GetEssentialTrueDofs(), true);
    m_periodic_operator->UpdateSizes();
    if (m_periodic_prec) {
        m_periodic_prec->UpdateConstraints();
    }
    if (m_periodic_condensed) {
        m_periodic_condensed->UpdateConstraints();
    }
    if (m_periodic_condensed_residual) {
        m_periodic_condensed_residual->UpdateSizes();
        newton_solver->SetOperator(m_periodic_condensed_residual);
    } else {
        newton_solver->SetOperator(m_periodic_operator);
    }

    // Carry lambda over to the rows that still exist (same multiplier true DOF)
    const mfem::Array<int>& new_rows = m_periodic->GetRowTrueDofs();
    std::map<int, double> previous;
    old_lambda.HostRead();
    for (int r = 0; r < old_rows.Size() && r < old_lambda.Size(); r++) {
        previous[old_rows[r]] = old_lambda(r);
    }
    m_lambda.SetSize(new_rows.Size());
    m_lambda.HostWrite();
    for (int r = 0; r < new_rows.Size(); r++) {
        const auto it = previous.find(new_rows[r]);
        m_lambda(r) = it != previous.end() ? it->second : 0.0;
    }
    m_lambda_start = m_lambda;
}

mfem::DenseMatrix SystemDriver::MacroscopicVelocityGradient() const {
    // ess_velocity_gradient holds L row by row (see the affine field in UpdateVelocity)
    mfem::DenseMatrix L(3);
    const double* v = ess_velocity_gradient.HostRead();
    for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 3; j++) {
            L(i, j) = v[3 * i + j];
        }
    }
    return L;
}

void SystemDriver::PeriodicRightHandSide(mfem::Vector& g) const {
    // g = C (Fbar_dot X) with Fbar_dot = Lbar Fbar, Fbar exact from the corners at the start of
    // the step (theory manual (3.8)); constant within the step so Newton has a fixed target
    mfem::DenseMatrix F_bar;
    m_periodic->MacroscopicDeformationGradient(*m_sim_state->GetTimeStartCoords(), F_bar);
    m_periodic_F_bar_dot.SetSize(3);
    mfem::Mult(MacroscopicVelocityGradient(), F_bar, m_periodic_F_bar_dot);
    m_periodic->RightHandSide(m_periodic_F_bar_dot, g);
}

void SystemDriver::UpdatePeriodicRightHandSide() const {
    mfem::Vector g;
    PeriodicRightHandSide(g);
    m_periodic_operator->SetConstraintRightHandSide(g);
}

void SystemDriver::ComputePeriodicDiagnostics(exaconstit::periodic::PeriodicSolverDiagnostics& out,
                                              mfem::ParGridFunction* fluctuation) const {
    CALI_CXX_MARK_SCOPE("system_driver_periodic_diagnostics");
    MFEM_VERIFY(m_periodic, "ComputePeriodicDiagnostics: not a periodic run");
    auto fe_space = m_sim_state->GetMeshParFiniteElementSpace();
    // The node / component views below assume ExaConstit's node-major velocity space
    MFEM_VERIFY(fe_space->GetOrdering() == mfem::Ordering::byNODES,
                "ComputePeriodicDiagnostics: the velocity space must be ordered byNODES");
    const MPI_Comm comm = fe_space->GetComm();
    const mfem::Vector& v = *m_sim_state->GetPrimalField();
    const int size = v.Size();
    const int nnodes = size / 3;
    const auto mem = mfem::Device::GetMemoryType();

    // F_bar from the corners at the end of the step, and the step's rate
    mfem::Vector anchor;
    m_periodic->MacroscopicDeformationGradient(
        *m_sim_state->GetCurrentCoords(), out.F_bar, &anchor);
    out.F_bar_dot = m_periodic_F_bar_dot;
    for (std::size_t j = 0; j < 3; j++) {
        for (std::size_t i = 0; i < 3; i++) {
            out.tied[j][i] = m_periodic->GetMask().face_pair[j][i];
        }
    }

    // Constraint residual C v - g (the operator's g, that of the step), overall and by axis.
    // Multiplier-sized (the rank's boundary rows): read on the host.
    {
        mfem::Vector r, g;
        m_periodic_operator->ConstraintResidual(v, r);
        m_periodic->RightHandSide(m_periodic_F_bar_dot, g);
        const double* r_h = r.HostRead();
        const double* g_h = g.HostRead();
        const double* G_h[3] = {m_periodic->GetCoordinateRows(0).HostRead(),
                                m_periodic->GetCoordinateRows(1).HostRead(),
                                m_periodic->GetCoordinateRows(2).HostRead()};
        // A row spans axis k when (C X_k)_r = (the row's jump of X_k) x (its weight) is not
        // round-off: the spanning entries of a row are its weight times a box length, the others
        // the round-off of D X_k - M X_k (not exactly 0 on non-matching faces, nor at p >= 2).
        // Relative to the row's largest entry, so a box aspect ratio below 1e8 is assumed.
        constexpr double SPAN_TOL = 1.0e-8;
        // residual, rhs, Cv, residual per axis
        double local[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
        for (int row = 0; row < r.Size(); row++) {
            const double res = std::abs(r_h[row]);
            local[0] = std::max(local[0], res);
            local[1] = std::max(local[1], std::abs(g_h[row]));
            local[2] = std::max(local[2], std::abs(r_h[row] + g_h[row]));
            const double row_scale = std::max(
                {std::abs(G_h[0][row]), std::abs(G_h[1][row]), std::abs(G_h[2][row])});
            for (int k = 0; k < 3; k++) {
                if (std::abs(G_h[k][row]) > SPAN_TOL * row_scale) {
                    local[3 + k] = std::max(local[3 + k], res);
                }
            }
        }
        double global[6];
        MPI_Allreduce(local, global, 6, MPI_DOUBLE, MPI_MAX, comm);
        out.constraint_residual_max = global[0];
        out.constraint_rhs_max = global[1];
        out.constraint_cv_max = global[2];
        for (std::size_t k = 0; k < 3; k++) {
            out.constraint_residual_axis_max[k] = global[3 + k];
        }
    }

    // Internal forces of the converged stresses on the end-of-step mesh, and their power
    mfem::Vector f_int(size, mem);
    f_int.UseDevice(true);
    mech_operator->ComputeInternalForce(f_int);
    out.internal_power = mfem::InnerProduct(comm, v, f_int);

    // Boundary forces b: the multipliers' forces on the free DOFs, -C_e^T lambda (the residual
    // is f_int + C_e^T lambda), and the reactions f_int on the essential DOFs (pinned corners and
    // velocity_bcs)
    mfem::Vector b(size, mem);
    b.UseDevice(true);
    m_periodic->GetJacobianBlock().MultTranspose(m_lambda, b);
    b.Neg();
    {
        const mfem::Array<int>& ess = m_periodic->GetEssentialTrueDofs();
        const auto ess_d = ess.Read();
        const auto f_d = f_int.Read();
        auto b_d = b.ReadWrite();
        mfem::forall(ess.Size(), [=] MFEM_HOST_DEVICE(int k) {
            b_d[ess_d[k]] = f_d[ess_d[k]];
        });
    }
    // M_ij = sum_a b_(a,i) x_(a,j) = b . y with y = x_j in component i and 0 elsewhere (f_int's
    // storage holds y from here on)
    mfem::Vector x(size, mem);
    x.UseDevice(true);
    m_sim_state->GetCurrentCoords()->GetTrueDofs(x);
    mfem::Vector& y = f_int;
    for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 3; j++) {
            const auto X = mfem::Reshape(x.Read(), nnodes, 3);
            auto Y = mfem::Reshape(y.Write(), nnodes, 3);
            mfem::forall(nnodes, [=] MFEM_HOST_DEVICE(int n) {
                for (int c = 0; c < 3; c++) {
                    Y(n, c) = (c == i) ? X(n, j) : 0.0;
                }
            });
            out.force_moment(i, j) = mfem::InnerProduct(comm, b, y);
        }
    }

    if (fluctuation) {
        // v_tilde = v - L_eff (x - x_0), L_eff = F_bar_dot F_bar^-1; b's storage holds it
        mfem::DenseMatrix F_inv(3), L_eff(3);
        mfem::CalcInverse(out.F_bar, F_inv);
        mfem::Mult(out.F_bar_dot, F_inv, L_eff);
        double L[9];
        double x0[3];
        for (int i = 0; i < 3; i++) {
            x0[i] = anchor(i);
            for (int j = 0; j < 3; j++) {
                L[3 * i + j] = L_eff(i, j);
            }
        }
        const auto V = mfem::Reshape(v.Read(), nnodes, 3);
        const auto X = mfem::Reshape(x.Read(), nnodes, 3);
        auto T = mfem::Reshape(b.Write(), nnodes, 3);
        mfem::forall(nnodes, [=] MFEM_HOST_DEVICE(int n) {
            for (int i = 0; i < 3; i++) {
                T(n, i) = V(n, i) - L[3 * i] * (X(n, 0) - x0[0]) -
                          L[3 * i + 1] * (X(n, 1) - x0[1]) - L[3 * i + 2] * (X(n, 2) - x0[2]);
            }
        });
        fluctuation->SetFromTrueDofs(b);
    }
}

const mfem::Array<int>& SystemDriver::GetEssTDofList() {
    return mech_operator->GetEssTDofList();
}

// Solve the Newton system
void SystemDriver::Solve() {
    mfem::Vector zero;
    auto x = m_sim_state->GetPrimalField();
    // This step's boundary data: the essential values UpdateVelocity() set (with periodic BCs the
    // pinned corners and the velocity_bcs DOFs). A retry restarts from the last converged
    // solution (RestartCycle()), which holds the previous step's boundary values, so they are put
    // back; and a boundary condition change step repeats its corrector (SolveInit()) at the
    // retry's dt, since the corrector depends on dt.
    const mfem::Array<int>& ess_tdofs = mech_operator->GetEssentialTrueDofs();
    mfem::Vector ess_values;
    ess_values.UseDevice(true);
    x->GetSubVector(ess_tdofs, ess_values);
    const bool corrector_step = m_corrector_step;
    m_corrector_step = false;
    if (m_periodic) {
        m_lambda_start = m_lambda;
        UpdatePeriodicRightHandSide();
    }
    if (m_periodic_amgf) {
        // A step's factors depend only on its own matrices, as in a restarted run
        m_periodic_amgf->NewStep();
    }
    // One Newton solve. With periodic BCs the unknowns are [v; lambda]; every attempt of the step
    // (also a retried, smaller time step) starts from the multipliers of the start of the step.
    auto run_newton = [&]() {
        if (!m_periodic) {
            newton_solver->Mult(zero, *x);
            return;
        }
        using exaconstit::periodic::CopyFromBlock;
        using exaconstit::periodic::CopyIntoBlock;
        const mfem::Array<int>& offsets = m_periodic_operator->GetBlockOffsets();
        mfem::Vector xb(offsets[2]);
        xb.UseDevice(true);
        CopyIntoBlock(xb, 0, *x);
        CopyIntoBlock(xb, offsets[1], m_lambda_start);
        if (m_periodic_condensed_residual) {
            // TRDOG on the condensed residual (theory manual §14.9). w is the free part of the
            // velocity: v = v_p + Z w satisfies the constraint for any w, with v_p the start made
            // to satisfy it; the solve starts at w = 0, and Recover() returns v and the
            // multipliers.
            m_periodic_condensed_residual->SetBase(xb);
            mfem::Vector w(offsets[1]);
            w.UseDevice(true);
            w = 0.0;
            newton_solver->Mult(zero, w);
            m_periodic_condensed_residual->Recover(w, xb);
        } else {
            newton_solver->Mult(zero, xb);
        }
        CopyFromBlock(xb, 0, *x);
        CopyFromBlock(xb, offsets[1], m_lambda);
    };
    // One attempt: Newton from the start of the step. A material model that throws (a failed
    // material point solve) or a Newton solve that does not converge is a failed attempt on
    // every rank.
    auto attempt = [&]() {
        bool succeed_t = false;
        try {
            run_newton();
            succeed_t = newton_solver->GetConverged();
        } catch (const std::exception& exc) {
            MFEM_WARNING_0(exc.what());
            succeed_t = false;
        } catch (...) {
            MFEM_WARNING_0("An unknown exception was thrown in the Newton solve");
            succeed_t = false;
        }
        bool succeed = false;
        MPI_Allreduce(&succeed_t, &succeed, 1, MPI_C_BOOL, MPI_LAND, MPI_COMM_WORLD);
        return succeed;
    };
    // A failed step is retried with dt scaled down (TimeManagement::UpdateDeltaTime()) for every
    // time-step type: [Time.Auto] then carries on from the smaller dt, while fixed and custom
    // steps finish the user's step with substeps of that size before returning to the schedule.
    bool converged = attempt();
    // A periodic warm start can overshoot (e.g. at a load reversal of a plastically deforming
    // RVE, theory manual §13.4): before cutting dt, retry the step once at the same dt with a
    // cold start, i.e. the last converged velocity with this step's boundary values and the
    // multipliers from before the warm start
    const bool warm_start = corrector_step && m_periodic;
    bool cold_retry = false;
    if (!converged && warm_start) {
        MFEM_WARNING_0("Periodic warm start: the step did not converge; retrying it at the same "
                       "dt with a cold start");
        cold_retry = true;
        m_sim_state->RestartCycle();
        x->SetSubVector(ess_tdofs, ess_values);
        m_lambda = m_lambda_before_corrector;
        m_lambda_start = m_lambda;
        if (m_periodic_amgf) {
            m_periodic_amgf->NewStep(); // as at the start of a step
        }
        converged = attempt();
    }
    const bool converged_before_dt_cut = converged;
    // The start of the last attempt in the dt-cut loop below: the warm start, repeated at the
    // smaller dt, unless it failed there (SolveInit())
    bool last_start_warm = true;
    TimeStep state = m_sim_state->UpdateDeltaTime(newton_solver->GetNumIterations(), converged);
    const bool retried = !converged;
    while (!converged && state == TimeStep::RETRIAL) {
        MFEM_WARNING_0(
            "Solution did not converge: retrying the step with dt scaled down (fixed and "
            "custom time steps then finish the step with sub-steps of that size)");
        if (m_sim_state->GetMPIID() == 0) {
            m_sim_state->PrintRetrialTimeStats();
        }
        m_sim_state->RestartCycle();
        x->SetSubVector(ess_tdofs, ess_values);
        if (corrector_step) {
            if (m_periodic) {
                m_lambda = m_lambda_before_corrector;
            }
            SolveInit();
            // false if the warm start failed and the attempt starts cold
            last_start_warm = m_corrector_step;
            m_corrector_step = false;
            // as UpdateVelocity() after the corrector in the driver loop
            x->SetSubVector(ess_tdofs, ess_values);
            if (m_periodic) {
                m_lambda_start = m_lambda;
            }
        }
        converged = attempt();
        state = m_sim_state->UpdateDeltaTime(newton_solver->GetNumIterations(), converged);
    }
    if (warm_start && converged && m_sim_state->GetMPIID() == 0) {
        std::cout << "Periodic warm start step converged: "
                  << (!cold_retry               ? "warm start"
                      : converged_before_dt_cut ? "cold-start retry at the same dt"
                      : last_start_warm         ? "warm start at a smaller dt"
                                                : "cold start at a smaller dt (the warm start "
                                                  "failed)")
                  << std::endl;
    }
    // A retry of a fixed / custom step that converged starts its sub-steps
    if (retried && converged && state == TimeStep::SUBSTEP && m_sim_state->GetMPIID() == 0) {
        m_sim_state->PrintSubStepTimeStats();
    }
    if (!converged) {
        MFEM_WARNING_0("Solution did not converge: the minimum dt or the maximum number of "
                       "retries was reached, or a sub-step of a retried step failed (sub-steps "
                       "are not retried again)");
    }

    // Just gotta be safe incase something in the solver wasn't playing nice and didn't swap things
    // back to the current configuration...
    // Once the system has finished solving, our current coordinates configuration are based on what
    // our converged velocity field ended up being equal to.
    if (m_sim_state->GetMPIID() == 0 && converged) {
        ess_bdr_func->SetTime(m_sim_state->GetTime());
    }
    MFEM_VERIFY_0(converged, "Newton Solver did not converge.");
    if (m_memory_report && !m_memory_reported) {
        ReportMemory();
    }
    if (m_periodic && m_sim_state->GetOptions().restart.write) {
        // The multipliers start the next step's Newton solve; checkpoints keep them
        // (RestoreSolverState()). A copy: m_lambda must not change before the checkpoint.
        m_sim_state->SetSolverCheckpointVector(
            PERIODIC_MULTIPLIERS_CHECKPOINT_NAME, m_lambda, m_periodic->GetRowTrueDofs());
    }
}

void SystemDriver::ResumeFromCheckpoint() {
    CALI_CXX_MARK_SCOPE("system_driver_resume_from_checkpoint");
    // Boundary conditions of the segment active after the last completed schedule step (see
    // the header for why replaying GetUpdateStep() is enough)
    bool bcs_updated = false;
    const int completed_steps = static_cast<int>(m_sim_state->GetSimulationCycle());
    for (int step = 1; step <= completed_steps; ++step) {
        if (BCManager::GetInstance().GetUpdateStep(step)) {
            bcs_updated = true;
        }
    }
    if (bcs_updated) {
        UpdateEssBdr();
    }
    // Then the solver state, on the constraint rows of that segment
    RestoreSolverState();
}

void SystemDriver::RestoreSolverState() {
    CALI_CXX_MARK_SCOPE("system_driver_periodic_restore");
    const auto* stored = m_sim_state->GetRestoredSolverCheckpointVector(
        PERIODIC_MULTIPLIERS_CHECKPOINT_NAME);
    // The same on every rank: every rank stores the vector (SetSolverCheckpointVector()), so
    // every rank file of a checkpoint holds the same names. MFEM_VERIFY on every rank, so no
    // rank goes on after a failed check.
    if (!m_periodic) {
        MFEM_VERIFY(stored == nullptr,
                    "The checkpoint was written by a run with periodic boundary conditions "
                    "([Mesh] periodicity = true), and this run has none: restart with the "
                    "periodicity and the [[BCs.periodic_bcs]] entries of the checkpointed run");
        return;
    }
    MFEM_VERIFY(stored != nullptr,
                "The checkpoint has no periodic boundary condition multipliers: it was written "
                "by a run without periodic boundary conditions, or by a version of ExaConstit "
                "that did not save them. A run with periodic boundary conditions can restart only "
                "from a checkpoint of a run with periodic boundary conditions.");
    // The keys are validation, not a remapping: a restart that ties the same DOFs has the rows
    // of the checkpoint in the same order (same rank count, mesh and periodicity mask, and
    // PeriodicConstraints::Assemble() is deterministic)
    const mfem::Array<int>& rows = m_periodic->GetRowTrueDofs();
    bool rows_match = stored->keys.Size() == rows.Size();
    const int* keys = stored->keys.HostRead();
    for (int r = 0; r < rows.Size() && rows_match; r++) {
        rows_match = keys[r] == rows[r];
    }
    bool all_match = false;
    MPI_Allreduce(&rows_match, &all_match, 1, MPI_C_BOOL, MPI_LAND, MPI_COMM_WORLD);
    MFEM_VERIFY(all_match,
                "The periodic boundary conditions at the restart step tie different face nodes "
                "or velocity components than in the checkpointed run. [[BCs.periodic_bcs]], "
                "velocity_bcs on non-periodic faces, the steps at which they change "
                "(update_steps / time_info) and Mesh.periodic_tolerance must stay as they were up "
                "to the restart step.");
    // Written on the host; the next device read copies the values over
    m_lambda.SetSize(rows.Size());
    const double* values = stored->values.HostRead();
    std::copy(values, values + rows.Size(), m_lambda.HostWrite());
    m_lambda_start = m_lambda;
}

// Solve the Newton system for the 1st time step
// It was found that for large meshes a ramp up to our desired applied BC might
// be needed.
void SystemDriver::SolveInit() const {
    if (m_periodic && !m_periodic_warm_start) {
        // Cold start (the default for periodic BCs): Solve() starts from the last converged
        // velocity with the new boundary values (UpdateVelocity()) and the last multipliers
        return;
    }
    m_corrector_step = true;
    if (m_periodic_amgf) {
        // As in Solve(): the corrector's factors depend only on this step's matrices
        m_periodic_amgf->NewStep();
    }
    if (m_periodic) {
        m_lambda_before_corrector = m_lambda;
    }
    const auto x = m_sim_state->GetPrimalField();
    const auto x_prev = m_sim_state->GetPrimalFieldPrev();
    mfem::Vector b(*x);
    b.UseDevice(true);

    mfem::Vector deltaF(*x);
    deltaF.UseDevice(true);
    b = 0.0;
    // Want our vector for everything not on the Ess BCs to be 0
    // This means when we do K * diffF = b we're actually do the following:
    // K_uc * (x - x_prev)_c = deltaF_u
    {
        deltaF = 0.0;
        auto I = mech_operator->GetEssentialTrueDofs().Read();
        auto size = mech_operator->GetEssentialTrueDofs().Size();
        // ReadWrite (not Write) since only the essential dofs are overwritten
        auto Y = deltaF.ReadWrite();
        auto XPREV = x_prev->Read();
        auto X = x->Read();
        mfem::forall(size, [=] MFEM_HOST_DEVICE(int i) {
            Y[I[i]] = X[I[i]] - XPREV[I[i]];
        });
    }
    if (m_periodic) {
        // Warm start with the periodic constraint (theory manual (13.2c),
        // periodic_bcs/periodic_warm_start.hpp); b holds R + K_full deltaF with the essential rows
        // zeroed. Gives dv (the new velocity is x_prev - dv, below) and updates lambda. A warm
        // start that fails (a material model that throws, or a tangent that is not positive
        // definite on the rigid body modes, RigidModeCorrection::SetOperator()) leaves the cold
        // start: the last converged velocity with this step's boundary values (UpdateVelocity())
        // and the last multipliers. Decided on every rank, as a Newton attempt in Solve(); the
        // solve writes copies, taken over only when it succeeded on every rank.
        mfem::Vector dv(x->Size()), lambda(m_lambda);
        dv.UseDevice(true);
        lambda.UseDevice(true);
        bool succeed_t = true;
        try {
            mfem::Operator& oper = mech_operator->GetUpdateBCsAction(*x_prev, deltaF, b);
            mfem::Vector v_target(*x_prev);
            v_target.UseDevice(true);
            v_target += deltaF;
            mfem::Vector g;
            PeriodicRightHandSide(g);
            exaconstit::periodic::SolvePeriodicWarmStart(
                *m_periodic,
                oper,
                b,
                v_target,
                g,
                lambda,
                dv,
                [this](mfem::Operator& A, const mfem::Vector& rhs, mfem::Vector& sol) {
                    newton_solver->CGSolver(A, rhs, sol);
                });
        } catch (const std::exception& exc) {
            MFEM_WARNING_0(exc.what());
            succeed_t = false;
        } catch (...) {
            MFEM_WARNING_0("An unknown exception was thrown in the periodic warm start");
            succeed_t = false;
        }
        bool succeed = false;
        MPI_Allreduce(&succeed_t, &succeed, 1, MPI_C_BOOL, MPI_LAND, MPI_COMM_WORLD);
        if (!succeed) {
            MFEM_WARNING_0("Periodic warm start failed: the step starts cold");
            m_lambda = m_lambda_before_corrector;
            m_corrector_step = false;
            return;
        }
        *x = dv;
        m_lambda = lambda;
    } else {
        mfem::Operator& oper = mech_operator->GetUpdateBCsAction(*x_prev, deltaF, b);
        x->operator=(0.0);
        // This will give us our -change in velocity
        // So, we want to add the previous velocity terms to it
        newton_solver->CGSolver(oper, b, *x);
    }
    auto X = x->ReadWrite();
    auto XPREV = x_prev->Read();
    mfem::forall(x->Size(), [=] MFEM_HOST_DEVICE(int i) {
        X[i] = -X[i] + XPREV[i];
    });
    m_sim_state->GetVelocity()->Distribute(*x);
}

void SystemDriver::UpdateEssBdr() {
    if (!mono_def_flag) {
        BCManager::GetInstance().UpdateBCData(
            ess_bdr, ess_bdr_scale, ess_velocity_gradient, ess_bdr_component);
        if (m_periodic) {
            // Periodic: the essential DOFs are the pinned corners and the velocity_bcs DOFs; the
            // velocity gradient BC acts through the corners and the constraint, not its faces
            UpdatePeriodicBCs();
        } else {
            mech_operator->UpdateEssTDofs(ess_bdr["total"], mono_def_flag);
        }
    }
}

// In the current form, we could honestly probably make use of velocity as our working array
void SystemDriver::UpdateVelocity() {
    auto fe_space = m_sim_state->GetMeshParFiniteElementSpace();
    auto mesh = m_sim_state->GetMesh();
    auto velocity = m_sim_state->GetVelocity();
    auto vel_tdofs = m_sim_state->GetPrimalField();

    if (ess_bdr["ess_vel"].Sum() > 0) {
        // Now that we're doing velocity based we can just overwrite our data with the ess_bdr_func
        velocity->ProjectBdrCoefficient(*ess_bdr_func); // don't need attr list as input
                                                        // pulled off the
                                                        // VectorFunctionRestrictedCoefficient
        // populate the solution vector, v_sol, with the true dofs entries in v_cur.
        GetTrueDofsParallel(*velocity, *vel_tdofs);
    }

    if (ess_bdr["ess_vgrad"].Sum() > 0 || m_periodic) {
        // Just scoping variable usage so we can reuse variables if we'd want to
        {
            const auto nodes = mesh->GetNodes();
            const int space_dim = mesh->SpaceDimension();
            const int nnodes = nodes->Size() / space_dim;

            // Our nodes are by default saved in xxx..., yyy..., zzz... ordering rather
            // than xyz, xyz, ...
            // So, the below should get us a device reference that can be used.
            const auto X = mfem::Reshape(nodes->Read(), nnodes, space_dim);
            const auto VGRAD = mfem::Reshape(ess_velocity_gradient.Read(), space_dim, space_dim);
            velocity->operator=(0.0);
            auto VT = mfem::Reshape(velocity->ReadWrite(), nnodes, space_dim);

            if (!vgrad_origin_flag) {
                vgrad_origin.HostReadWrite();
                // We need to calculate the minimum point in the mesh to get the correct velocity
                // gradient across the part.
                RAJA::RangeSegment default_range(0, nnodes);
                if (class_device == RTModel::CPU) {
                    for (int j = 0; j < space_dim; j++) {
                        RAJA::ReduceMin<RAJA::seq_reduce, double> seq_min(
                            std::numeric_limits<double>::max());
                        RAJA::forall<RAJA::seq_exec>(default_range, [=](int i) {
                            seq_min.min(X(i, j));
                        });
                        vgrad_origin(j) = seq_min.get();
                    }
                }
#if defined(RAJA_ENABLE_OPENMP)
                if (class_device == RTModel::OPENMP) {
                    for (int j = 0; j < space_dim; j++) {
                        RAJA::ReduceMin<RAJA::omp_reduce_ordered, double> omp_min(
                            std::numeric_limits<double>::max());
                        RAJA::forall<RAJA::omp_parallel_for_exec>(default_range, [=](int i) {
                            omp_min.min(X(i, j));
                        });
                        vgrad_origin(j) = omp_min.get();
                    }
                }
#endif
#if defined(RAJA_ENABLE_CUDA) || defined(RAJA_ENABLE_HIP)
                if (class_device == RTModel::GPU) {
#if defined(RAJA_ENABLE_CUDA)
                    using gpu_reduce = RAJA::cuda_reduce;
                    using gpu_policy = RAJA::cuda_exec<1024>;
#else
                    using gpu_reduce = RAJA::hip_reduce;
                    using gpu_policy = RAJA::hip_exec<1024>;
#endif
                    for (int j = 0; j < space_dim; j++) {
                        RAJA::ReduceMin<gpu_reduce, double> gpu_min(
                            std::numeric_limits<double>::max());
                        RAJA::forall<gpu_policy>(default_range, [=] RAJA_DEVICE(int i) {
                            gpu_min.min(X(i, j));
                        });
                        vgrad_origin(j) = gpu_min.get();
                    }
                }
#endif
            } // End if vgrad_origin_flag
            mfem::Vector origin(space_dim, mfem::Device::GetMemoryType());
            origin.UseDevice(true);
            MPI_Allreduce(vgrad_origin.HostRead(),
                          origin.HostReadWrite(),
                          space_dim,
                          MPI_DOUBLE,
                          MPI_MIN,
                          MPI_COMM_WORLD);
            const double* dmin_x = origin.Read();
            // We've now found our minimum points so we can now go and calculate everything.
            mfem::forall(nnodes, [=] MFEM_HOST_DEVICE(int i) {
                for (int ii = 0; ii < space_dim; ii++) {
                    for (int jj = 0; jj < space_dim; jj++) {
                        // mfem::Reshape assumes Fortran memory layout
                        // which is why everything is the transpose down below...
                        VT(i, ii) += VGRAD(jj, ii) * (X(i, jj) - dmin_x[jj]);
                    }
                }
            });
        }
        {
            mfem::Vector vel_tdof_tmp(*vel_tdofs);
            vel_tdof_tmp.UseDevice(true);
            vel_tdof_tmp = 0.0;
            GetTrueDofsParallel(*velocity, vel_tdof_tmp);

            mfem::Array<int> ess_tdofs(mech_operator->GetEssentialTrueDofs());
            if (m_periodic) {
                // Only the pinned corners follow the affine field v = Lbar (x - x0), except in
                // components a velocity_bcs table fixes there (those keep its value)
                mfem::Array<int> velocity_tdofs;
                if (ess_bdr["ess_vel"].Sum() > 0) {
                    fe_space->GetEssentialTrueDofs(
                        ess_bdr["ess_vel"], velocity_tdofs, ess_bdr_component["ess_vel"]);
                }
                velocity_tdofs.Sort();
                // Host reads through HostRead(): these arrays are also read on the device
                const mfem::Array<int>& corners = m_periodic->GetCornerTrueDofs();
                const int* corner_h = corners.HostRead();
                mfem::Array<int> pinned;
                for (int k = 0; k < corners.Size(); k++) {
                    if (velocity_tdofs.FindSorted(corner_h[k]) < 0) {
                        pinned.Append(corner_h[k]);
                    }
                }
                ess_tdofs = pinned;
            } else if (!mono_def_flag) {
                fe_space->GetEssentialTrueDofs(
                    ess_bdr["ess_vgrad"], ess_tdofs, ess_bdr_component["ess_vgrad"]);
            }
            auto I = ess_tdofs.Read();
            auto size = ess_tdofs.Size();
            auto Y = vel_tdofs->ReadWrite();
            const auto X = vel_tdof_tmp.Read();
            // vel_tdofs should already have the current solution
            mfem::forall(size, [=] MFEM_HOST_DEVICE(int i) {
                Y[I[i]] = X[I[i]];
            });
        }
    } // end of if constant strain rate
}

void SystemDriver::UpdateModel() {
    model->UpdateModelVars();
    m_sim_state->UpdateModel();
    m_sim_state->SetupModelVariables();

    auto def_grad = m_sim_state->GetQuadratureFunction("kinetic_grads");
    mech_operator->CalculateDeformationGradient(*def_grad.get());

    // Internal nodal forces of the converged stresses, for the surface force output
    if (m_sim_state->GetOptions().post_processing.surface_quantities.enabled) {
        mech_operator->ComputeInternalForce(*m_sim_state->GetInternalForce());
        m_sim_state->SetEssentialTrueDofs(mech_operator->GetEssentialTrueDofs());
    }
}