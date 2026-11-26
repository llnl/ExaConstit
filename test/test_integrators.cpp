/**
 * @file test_integrators.cpp
 * @brief Checks the partial (PA) and element (EA) assembly kernels of the mechanics integrators
 * against their element-by-element (legacy) tangent stiffness
 *
 * ExaNLFIntegrator and the B-bar ICExaNLFIntegrator (src/fem_operators/mechanics_integrators*)
 * compute the same tangent stiffness matrix K_e = int B^T C B dV of each element in three ways:
 * - AssembleElementGrad (legacy): an mfem::DenseMatrix per element, built with MFEM's dense
 *   matrix routines. This is the reference.
 * - AssembleGradEA (EA): all element matrices at once, stored in MFEM's EA layout.
 * - AssembleGradPA + AddMultGradPA / AddMultTransposeGradPA (PA): the action y = K_e x and
 *   y = K_e^T x without forming K_e, and AssembleGradDiagonalPA its diagonal.
 * - MultGradPARestricted: the PA action on L-vectors through the element restriction, which
 *   must equal R^T (AddMultGradPA) R bit for bit on the host.
 * - AssembleGradNodeBlocks: each element's 3x3 node blocks, for the block Jacobi
 *   preconditioner.
 * - The EA gradient of an mfem::NonlinearForm with UseNodeBlockGradient(), against the
 *   element-by-element EA gradient.
 *
 * The residual is checked the same way: AssemblePA + AddMultPA against AssembleElementVector.
 *
 * Each test fills the tangent_stiffness quadrature function with random, non-symmetric 6x6
 * matrices (a crystal plasticity tangent need not be symmetric, so K_e^T differs from K_e) and
 * the cauchy_stress_end quadrature function with random stresses, on a mesh whose nodes are
 * moved off a uniform grid (so the hexahedra are not parallelepipeds and their Jacobians vary
 * inside each element; the linear tetrahedra keep a constant Jacobian per element, but it
 * differs between elements), and requires the PA residual, the EA matrices, the PA actions and
 * the PA diagonal to agree with the legacy ones to a relative 1e-12. It then moves the mesh
 * again and repeats the checks with the same integrator, as happens between time steps.
 *
 * Meshes: hexahedra of order 1 and 2 (the auto mesh generator) and tetrahedra of order 1 and
 * 2 on test/data/cube_tet.mesh (the order 2 elements are curved, so their Jacobians also vary
 * inside each element). The materials are placeholders (one UMAT region), never evaluated.
 *
 * In exaconstit_tests (test/exaconstit_tests.hpp). Run on one MPI rank or more, with no
 * arguments on the CPU, or with `--gpu` after gtest's flags to run the kernels on the GPU (GPU
 * builds); CTest runs it on one rank:
 *     exaconstit_tests --gtest_filter='Meshes/IntegratorTest.*' [--gpu]
 */

#include "exaconstit_tests.hpp"

#include "fem_operators/mechanics_integrators.hpp"
#include "sim_state/simulation_state.hpp"

#include "mfem.hpp"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <iostream>
#include <memory>
#include <random>
#include <string>

#include <gtest/gtest.h>

namespace fs = std::filesystem;

namespace {

/** @brief Directory with the test input files (test/data in the source tree) */
const fs::path kDataDir = EXACONSTIT_TEST_DATA_DIR;

/** @brief Runtime model of the run, RTModel::GPU with `--gpu` (set by ConfigureTestDevice) */
RTModel g_rtmodel = RTModel::CPU;

/**
 * @brief Set the runtime model from `--gpu` and configure the process's mfem::Device for it
 *
 * @details The device gets 64-byte aligned host memory and the device memory type, and the
 * "cpu" backend, or with `--gpu` the RAJA GPU backend of the build. MFEM configures a device
 * once: if it is already configured (exaconstit_tests --device <config>, or an earlier test of
 * the same run), it is kept and the runtime model follows it instead, since the kernels of a
 * GPU runtime model read device memory and those of the CPU one host memory.
 */
void ConfigureTestDevice() {
    const auto& arguments = exaconstit::test::Arguments();
    const bool gpu = std::find(arguments.begin(), arguments.end(), "--gpu") != arguments.end();
    if (mfem::Device::IsConfigured()) {
        const bool device_gpu = mfem::Device::Allows(mfem::Backend::CUDA_MASK |
                                                     mfem::Backend::HIP_MASK);
        g_rtmodel = device_gpu ? RTModel::GPU : RTModel::CPU;
        if (device_gpu != gpu) {
            std::cerr << "test_integrators: the mfem::Device was already configured for the "
                      << (device_gpu ? "GPU" : "CPU") << "; running the kernels there" << std::endl;
        }
        return;
    }
    g_rtmodel = gpu ? RTModel::GPU : RTModel::CPU;
    std::string device_config = "cpu";
    if (gpu) {
#if defined(RAJA_ENABLE_CUDA)
        device_config = "raja-cuda";
#elif defined(RAJA_ENABLE_HIP)
        device_config = "raja-hip";
#endif
    }
    mfem::Device& device = exaconstit::test::Device();
    device.SetMemoryTypes(mfem::MemoryType::HOST_64, mfem::MemoryType::DEVICE);
    device.Configure(device_config);
}

/** @brief Mesh and integrator of one test */
struct IntegratorCase {
    /** @brief Test name suffix */
    std::string name;
    /** @brief Hexahedra from the auto mesh generator (true) or the cube_tet.mesh tetrahedra */
    bool hex;
    /** @brief Polynomial order of the mesh and the finite element space */
    int order;
    /** @brief B-bar integrator (ICExaNLFIntegrator) instead of ExaNLFIntegrator */
    bool bbar;
};

/**
 * @brief Options for a SimulationState with one placeholder material
 *
 * @param test_case Mesh to build
 * @return Options for a 3x3x3 hexahedral box or for test/data/cube_tet.mesh
 */
ExaOptions MakeOptions(const IntegratorCase& test_case) {
    ExaOptions options;
    options.basename = "integrators";
    if (test_case.hex) {
        options.mesh.mesh_type = MeshType::AUTO;
        options.mesh.nxyz = {3, 3, 3};
        options.mesh.mxyz = {1.0, 1.0, 1.0};
    } else {
        options.mesh.mesh_type = MeshType::FILE;
        options.mesh.mesh_file = kDataDir / "cube_tet.mesh";
    }
    options.mesh.order = test_case.order;
    options.time.time_type = TimeStepType::FIXED;
    options.time.fixed_time = TimeOptions::FixedTimeOptions{};
    options.time.fixed_time->dt = 0.1;
    options.time.fixed_time->t_final = 1.0;
    options.solvers.rtmodel = g_rtmodel;
    options.solvers.integ_model = test_case.bbar ? IntegrationModel::BBAR
                                                 : IntegrationModel::DEFAULT;
    MaterialOptions material;
    material.material_name = "material";
    material.region_id = 1;
    material.mech_type = MechType::UMAT;
    material.properties.num_props = 1;
    material.properties.properties = {1.0};
    material.state_vars.num_vars = 1;
    material.state_vars.initial_values = {0.0};
    options.materials.push_back(material);
    return options;
}

/**
 * @brief Move the mesh nodes smoothly off their original positions
 *
 * @param x Original position
 * @param y Moved position
 *
 * @details A displacement of at most 0.04 in each direction, small enough that every element
 * stays valid, but enough that the Jacobian varies inside every element.
 */
void PerturbNode(const mfem::Vector& x, mfem::Vector& y) {
    y = x;
    y[0] += 0.04 * std::sin(2.0 * M_PI * x[1]) * std::cos(M_PI * x[2]);
    y[1] += 0.04 * std::sin(2.0 * M_PI * x[2] + 0.3) * x[0];
    y[2] += 0.04 * std::cos(2.0 * M_PI * x[0]) * x[1];
}

/** @brief Largest absolute value of a vector, over all ranks */
double GlobalMaxAbs(const mfem::Vector& v) {
    const double local = v.Normlinf();
    double global = 0.0;
    MPI_Allreduce(&local, &global, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
    return global;
}

/** @brief Largest absolute difference of two vectors relative to the largest entry of a */
double RelativeDifference(const mfem::Vector& a, const mfem::Vector& b) {
    mfem::Vector diff(a.Size());
    diff = a;
    diff -= b;
    return GlobalMaxAbs(diff) / GlobalMaxAbs(a);
}

/** @brief Kernels against the legacy routines: the same sums in a different order */
constexpr double kKernelTolerance = 1e-12;

/** @brief The node-block EA gradient against the element-wise one: the same element matrices,
 * summed in a different order */
constexpr double kNodeBlockTolerance = 1e-13;

/** @brief Fill a vector with random values in [-1, 1] */
void RandomizeVector(mfem::Vector& v, std::mt19937& gen) {
    std::uniform_real_distribution<double> dist(-1.0, 1.0);
    double* data = v.HostWrite();
    for (int i = 0; i < v.Size(); i++) {
        data[i] = dist(gen);
    }
}

/**
 * @brief Random material data: a non-symmetric tangent and a stress
 *
 * @details The tangent gets a dominant diagonal, like a real one; a crystal plasticity tangent
 * need not be symmetric, so K_e^T differs from K_e.
 */
void SetRandomMaterialData(SimulationState& sim_state, std::mt19937& gen) {
    auto tangent = sim_state.GetQuadratureFunction("tangent_stiffness");
    RandomizeVector(*tangent, gen);
    double* data = tangent->HostReadWrite();
    for (int i = 0; i < tangent->Size(); i += 36) {
        for (int k = 0; k < 6; k++) {
            data[i + 7 * k] += 10.0;
        }
    }
    RandomizeVector(*sim_state.GetQuadratureFunction("cauchy_stress_end"), gen);
}

/**
 * @brief The legacy element vectors and matrices: the reference of every check
 *
 * @details Element dof i = node + nnodes * component, the E-vector layout of an element;
 * matrix(i, j, e) = row (test dof) i, column (trial dof) j of element e.
 */
struct LegacyData {
    int nelems = 0;
    int ndofs = 0;         ///< Element vector size, 3 * nodes per element
    int esize = 0;         ///< E-vector size, ndofs * nelems
    mfem::Vector residual; ///< Element residuals, E-vector
    mfem::Vector matrices; ///< Element matrices, (ndofs, ndofs, nelems), row index fastest
    bool sizes_match = true;
};

/** @brief Assemble the legacy element vectors and matrices of the integrator */
LegacyData AssembleLegacy(ExaNLFIntegrator& integrator, mfem::ParFiniteElementSpace& fes) {
    LegacyData data;
    data.nelems = fes.GetNE();
    data.ndofs = fes.GetTypicalFE()->GetDof() * fes.GetVDim();
    data.esize = data.ndofs * data.nelems;
    data.residual.SetSize(data.esize);
    data.matrices.SetSize(data.ndofs * data.ndofs * data.nelems);
    mfem::DenseMatrix elmat;
    mfem::Vector elfun, elvect;
    const int ndofs = data.ndofs;
    auto residual = mfem::Reshape(data.residual.HostWrite(), ndofs, data.nelems);
    auto matrices = mfem::Reshape(data.matrices.HostWrite(), ndofs, ndofs, data.nelems);
    for (int e = 0; e < data.nelems; e++) {
        mfem::ElementTransformation* trans = fes.GetElementTransformation(e);
        integrator.AssembleElementVector(*fes.GetFE(e), *trans, elfun, elvect);
        integrator.AssembleElementGrad(*fes.GetFE(e), *trans, elfun, elmat);
        if (elvect.Size() != ndofs || elmat.Height() != ndofs) {
            data.sizes_match = false;
            break;
        }
        for (int i = 0; i < ndofs; i++) {
            residual(i, e) = elvect(i);
        }
        for (int j = 0; j < ndofs; j++) {
            for (int i = 0; i < ndofs; i++) {
                matrices(i, j, e) = elmat(i, j);
            }
        }
    }
    return data;
}

/**
 * @brief Expect that an Add method adds y_ref to its output
 *
 * @param y_ref Expected sum
 * @param add Calls the method on the vector given
 * @param what Name of the check
 * @param gen Random number generator for the starting values
 *
 * @details The Add methods add into their output, so the output starts from random values y0
 * and y - y0 is compared with y_ref.
 */
template <typename Add>
void ExpectAdds(const mfem::Vector& y_ref, const Add& add, const char* what, std::mt19937& gen) {
    mfem::Vector y0(y_ref.Size()), y(y_ref.Size());
    y.UseDevice(true);
    RandomizeVector(y0, gen);
    y = y0;
    add(y);
    y -= y0;
    EXPECT_LE(RelativeDifference(y_ref, y), kKernelTolerance) << what;
}

/** @brief The PA residual (AssemblePA, AddMultPA) against AssembleElementVector */
void CheckResidualPA(ExaNLFIntegrator& integrator,
                     mfem::ParFiniteElementSpace& fes,
                     const LegacyData& legacy,
                     std::mt19937& gen) {
    mfem::Vector x_unused;
    integrator.AssemblePA(fes);
    ExpectAdds(
        legacy.residual,
        [&](mfem::Vector& v) {
            integrator.AddMultPA(x_unused, v);
        },
        "PA residual",
        gen);
}

/** @brief The EA matrices (AssembleGradEA) against AssembleElementGrad */
void CheckGradEA(ExaNLFIntegrator& integrator,
                 mfem::ParFiniteElementSpace& fes,
                 const LegacyData& legacy) {
    const int ndofs = legacy.ndofs;
    mfem::Vector x_unused;
    mfem::Vector ea(legacy.matrices.Size());
    ea.UseDevice(true);
    ea = 0.0;
    integrator.AssembleGradEA(x_unused, fes, ea);
    // ea_data(j, i, e) holds row i and column j: MFEM's EA layout, trial index fastest
    mfem::Vector ea_as_legacy(legacy.matrices.Size());
    const auto ea_data = mfem::Reshape(ea.HostRead(), ndofs, ndofs, legacy.nelems);
    auto out = mfem::Reshape(ea_as_legacy.HostWrite(), ndofs, ndofs, legacy.nelems);
    for (int e = 0; e < legacy.nelems; e++) {
        for (int j = 0; j < ndofs; j++) {
            for (int i = 0; i < ndofs; i++) {
                out(i, j, e) = ea_data(j, i, e);
            }
        }
    }
    EXPECT_LE(RelativeDifference(legacy.matrices, ea_as_legacy), kKernelTolerance) << "EA";
}

/** @brief The PA action, transpose action and diagonal against the legacy matrices */
void CheckGradPA(ExaNLFIntegrator& integrator,
                 mfem::ParFiniteElementSpace& fes,
                 const LegacyData& legacy,
                 std::mt19937& gen) {
    const int ndofs = legacy.ndofs;
    integrator.AssembleGradPA(fes);
    mfem::Vector x(legacy.esize);
    RandomizeVector(x, gen);
    mfem::Vector y_ref(legacy.esize), y_ref_t(legacy.esize), diag_ref(legacy.esize);
    const auto k = mfem::Reshape(legacy.matrices.HostRead(), ndofs, ndofs, legacy.nelems);
    const auto x_e = mfem::Reshape(x.HostRead(), ndofs, legacy.nelems);
    auto y = mfem::Reshape(y_ref.HostWrite(), ndofs, legacy.nelems);
    auto y_t = mfem::Reshape(y_ref_t.HostWrite(), ndofs, legacy.nelems);
    auto diag = mfem::Reshape(diag_ref.HostWrite(), ndofs, legacy.nelems);
    for (int e = 0; e < legacy.nelems; e++) {
        for (int i = 0; i < ndofs; i++) {
            double sum = 0.0;
            double sum_t = 0.0;
            for (int j = 0; j < ndofs; j++) {
                sum += k(i, j, e) * x_e(j, e);
                sum_t += k(j, i, e) * x_e(j, e);
            }
            y(i, e) = sum;
            y_t(i, e) = sum_t;
            diag(i, e) = k(i, i, e);
        }
    }
    ExpectAdds(
        y_ref,
        [&](mfem::Vector& v) {
            integrator.AddMultGradPA(x, v);
        },
        "PA action",
        gen);
    ExpectAdds(
        y_ref_t,
        [&](mfem::Vector& v) {
            integrator.AddMultTransposeGradPA(x, v);
        },
        "PA transpose action",
        gen);
    ExpectAdds(
        diag_ref,
        [&](mfem::Vector& v) {
            integrator.AssembleGradDiagonalPA(v);
        },
        "PA diagonal",
        gen);
}

/**
 * @brief The PA action through the element restriction (MultGradPARestricted) on L-vectors,
 * against R^T (AddMultGradPA) R
 *
 * @details On host backends the two must agree bit for bit: the same products, summed in the
 * same order as ElementRestriction::MultTranspose. On GPU and OpenMP backends
 * MultGradPARestricted must return false (MFEM then uses its E-vector path).
 */
void CheckRestrictedPA(ExaNLFIntegrator& integrator,
                       mfem::ParFiniteElementSpace& fes,
                       const LegacyData& legacy,
                       std::mt19937& gen) {
    const auto* elem_restrict = dynamic_cast<const mfem::ElementRestriction*>(
        fes.GetElementRestriction(mfem::ElementDofOrdering::NATIVE));
    ASSERT_NE(elem_restrict, nullptr);
    mfem::Vector x_l(fes.GetVSize()), xe(legacy.esize), ye(legacy.esize), y_ref_l(fes.GetVSize()),
        y_l(fes.GetVSize());
    for (mfem::Vector* v : {&x_l, &xe, &ye, &y_ref_l, &y_l}) {
        v->UseDevice(true);
    }
    RandomizeVector(x_l, gen);
    const bool host = !mfem::Device::Allows(mfem::Backend::DEVICE_MASK | mfem::Backend::OMP_MASK);
    for (const bool transpose : {false, true}) {
        elem_restrict->Mult(x_l, xe);
        ye = 0.0;
        if (transpose) {
            integrator.AddMultTransposeGradPA(xe, ye);
        } else {
            integrator.AddMultGradPA(xe, ye);
        }
        elem_restrict->MultTranspose(ye, y_ref_l);
        // MultGradPARestricted overwrites y_l, so its starting value must not matter
        y_l = 1.0e30;
        EXPECT_EQ(integrator.MultGradPARestricted(*elem_restrict, x_l, ye, y_l, transpose), host);
        if (host) {
            EXPECT_EQ(RelativeDifference(y_ref_l, y_l), 0.0)
                << (transpose ? "restricted PA transpose action" : "restricted PA action");
        }
    }
}

/**
 * @brief The node blocks of the block Jacobi preconditioner (AssembleGradNodeBlocks) against
 * the legacy matrices
 *
 * @details Three shifted diagonals of each element's 3x3 node blocks: entry (node a, component
 * c) of shift s is K_e(a c, a (c + s) mod 3). Shift 0 is the diagonal, so it must equal
 * AssembleGradDiagonalPA bit for bit.
 */
void CheckNodeBlocks(ExaNLFIntegrator& integrator, const LegacyData& legacy) {
    const int ndofs = legacy.ndofs;
    const int nnodes = ndofs / 3;
    mfem::Vector blocks(3 * legacy.esize);
    blocks.UseDevice(true);
    blocks = 0.0;
    integrator.AssembleGradNodeBlocks(blocks);
    mfem::Vector blocks_ref(3 * legacy.esize);
    const auto k = mfem::Reshape(legacy.matrices.HostRead(), ndofs, ndofs, legacy.nelems);
    auto ref = mfem::Reshape(blocks_ref.HostWrite(), ndofs, legacy.nelems, 3);
    for (int e = 0; e < legacy.nelems; e++) {
        for (int shift = 0; shift < 3; shift++) {
            for (int c = 0; c < 3; c++) {
                for (int a = 0; a < nnodes; a++) {
                    const int row = a + nnodes * c;
                    const int col = a + nnodes * ((c + shift) % 3);
                    ref(row, e, shift) = k(row, col, e);
                }
            }
        }
    }
    EXPECT_LE(RelativeDifference(blocks_ref, blocks), kKernelTolerance) << "node blocks";
    mfem::Vector shift0(blocks, 0, legacy.esize), diag(legacy.esize);
    diag.UseDevice(true);
    diag = 0.0;
    integrator.AssembleGradDiagonalPA(diag);
    EXPECT_EQ(RelativeDifference(diag, shift0), 0.0) << "node blocks shift 0 vs diagonal";
}

/**
 * @brief The EA gradient of an mfem::NonlinearForm through the node-block matrix
 * (UseNodeBlockGradient) against the element-wise EA gradient
 *
 * @details Mult and MultTranspose on L-vectors agree up to rounding. The diagonals agree bit
 * for bit: both add each diagonal entry's element contributions in element order.
 */
void CheckNodeBlockGradient(ExaNLFIntegrator& integrator,
                            mfem::ParFiniteElementSpace& fes,
                            std::mt19937& gen) {
    mfem::Vector x_l(fes.GetVSize()), y_ea(fes.GetVSize()), y_nb(fes.GetVSize());
    for (mfem::Vector* v : {&x_l, &y_ea, &y_nb}) {
        v->UseDevice(true);
    }
    RandomizeVector(x_l, gen);
    mfem::NonlinearForm form_ea(&fes), form_nb(&fes);
    for (mfem::NonlinearForm* form : {&form_ea, &form_nb}) {
        form->UseExternalIntegrators();
        form->AddDomainIntegrator(&integrator);
        form->SetAssemblyLevel(mfem::AssemblyLevel::ELEMENT, mfem::ElementDofOrdering::NATIVE);
    }
    form_nb.UseNodeBlockGradient();
    form_ea.Setup();
    form_nb.Setup();
    mfem::Operator& grad_ea = form_ea.GetGradient(x_l);
    mfem::Operator& grad_nb = form_nb.GetGradient(x_l);
    grad_ea.Mult(x_l, y_ea);
    grad_nb.Mult(x_l, y_nb);
    EXPECT_LE(RelativeDifference(y_ea, y_nb), kNodeBlockTolerance) << "node-block EA action";
    grad_ea.MultTranspose(x_l, y_ea);
    grad_nb.MultTranspose(x_l, y_nb);
    EXPECT_LE(RelativeDifference(y_ea, y_nb), kNodeBlockTolerance)
        << "node-block EA transpose action";
    grad_ea.AssembleDiagonal(y_ea);
    grad_nb.AssembleDiagonal(y_nb);
    EXPECT_EQ(RelativeDifference(y_ea, y_nb), 0.0) << "node-block EA diagonal";
}

/**
 * @brief Compare the PA and EA kernels of an integrator with its element-by-element ones
 *
 * @param integrator Integrator under test
 * @param fes Finite element space of the mesh
 * @param sim_state Simulation state holding the tangent_stiffness and cauchy_stress_end data
 * @param gen Random number generator for the material data and the input vectors
 *
 * @details Sets random material data (SetRandomMaterialData), then calls the kernels in the
 * order of a Newton iteration: the residual first (AssemblePA, which also copies the mesh
 * Jacobians the gradient kernels use), then the gradient (EA, PA), each check against the
 * legacy element vectors and matrices.
 */
void CheckKernels(ExaNLFIntegrator& integrator,
                  mfem::ParFiniteElementSpace& fes,
                  SimulationState& sim_state,
                  std::mt19937& gen) {
    SetRandomMaterialData(sim_state, gen);
    const LegacyData legacy = AssembleLegacy(integrator, fes);
    // Not ASSERT: every rank must reach the MPI reductions of the checks
    EXPECT_TRUE(legacy.sizes_match) << "element vector or matrix size";
    CheckResidualPA(integrator, fes, legacy, gen);
    CheckGradEA(integrator, fes, legacy);
    CheckGradPA(integrator, fes, legacy, gen);
    CheckRestrictedPA(integrator, fes, legacy, gen);
    CheckNodeBlocks(integrator, legacy);
    CheckNodeBlockGradient(integrator, fes, gen);
}

class IntegratorTest : public ::testing::TestWithParam<IntegratorCase> {
protected:
    /// Once, before the first case: the runtime model and device of the run
    static void SetUpTestSuite() {
        ConfigureTestDevice();
    }
};

/**
 * @brief PA and EA kernels against the element-by-element ones, on a mesh that moves
 *
 * @details The kernels are checked twice with the same integrator, moving the mesh in
 * between, as a time step does: the second check fails if the PA or EA kernels keep using the
 * Jacobians of the first mesh.
 */
TEST_P(IntegratorTest, MatchesElementByElement) {
    const IntegratorCase& test_case = GetParam();
    ExaOptions options = MakeOptions(test_case);
    auto sim_state = std::make_shared<SimulationState>(options);
    auto mesh = sim_state->GetMesh();
    auto fes = sim_state->GetMeshParFiniteElementSpace();

    std::unique_ptr<ExaNLFIntegrator> integrator;
    if (test_case.bbar) {
        integrator = std::make_unique<ICExaNLFIntegrator>(sim_state);
    } else {
        integrator = std::make_unique<ExaNLFIntegrator>(sim_state);
    }

    std::mt19937 gen(17);
    for (int pass = 0; pass < 2; pass++) {
        SCOPED_TRACE(pass == 0 ? "first mesh" : "moved mesh");
        mesh->Transform(PerturbNode);
        mesh->NodesUpdated();
        CheckKernels(*integrator, *fes, *sim_state, gen);
    }
}

INSTANTIATE_TEST_SUITE_P(Meshes,
                         IntegratorTest,
                         ::testing::Values(IntegratorCase{"hex_p1", true, 1, false},
                                           IntegratorCase{"hex_p2", true, 2, false},
                                           IntegratorCase{"tet_p1", false, 1, false},
                                           IntegratorCase{"tet_p2", false, 2, false},
                                           IntegratorCase{"hex_p1_bbar", true, 1, true},
                                           IntegratorCase{"hex_p2_bbar", true, 2, true},
                                           IntegratorCase{"tet_p1_bbar", false, 1, true},
                                           IntegratorCase{"tet_p2_bbar", false, 2, true}),
                         [](const ::testing::TestParamInfo<IntegratorCase>& info) {
                             return info.param.name;
                         });

} // namespace
