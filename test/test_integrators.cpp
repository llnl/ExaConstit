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
 * Run on one MPI rank or more, with no arguments on the CPU, or with `--gpu` to run the kernels
 * on the GPU (GPU builds). CTest runs it on one rank.
 */

#include "fem_operators/mechanics_integrators.hpp"
#include "sim_state/simulation_state.hpp"

#include "mfem.hpp"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <memory>
#include <random>
#include <string>

#include <gtest/gtest.h>

namespace fs = std::filesystem;

namespace {

/** @brief Directory with the test input files (test/data in the source tree) */
const fs::path kDataDir = EXACONSTIT_TEST_DATA_DIR;

/** @brief Runtime model of the run, RTModel::GPU with `--gpu` */
RTModel g_rtmodel = RTModel::CPU;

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

/** @brief Fill a quadrature function with random values in [-1, 1] */
void Randomize(mfem::expt::PartialQuadratureFunction& qf, std::mt19937& gen) {
    std::uniform_real_distribution<double> dist(-1.0, 1.0);
    double* data = qf.HostWrite();
    for (int i = 0; i < qf.Size(); i++) {
        data[i] = dist(gen);
    }
}

/**
 * @brief Compare the PA and EA kernels of an integrator with its element-by-element ones
 *
 * @param integrator Integrator under test
 * @param fes Finite element space of the mesh
 * @param sim_state Simulation state holding the tangent_stiffness and cauchy_stress_end data
 * @param gen Random number generator for the material data and the input vector
 *
 * @details Sets a random non-symmetric tangent (with a dominant diagonal, like a real one) and
 * a random stress, then calls the kernels in the order of a Newton iteration: the residual
 * (AssemblePA, which also copies the mesh Jacobians the gradient kernels use), then the
 * gradient (EA, PA). Checks, to a relative 1e-12 against AssembleElementVector and
 * AssembleElementGrad: the PA residual, the EA matrices, the PA action and transpose action
 * on a random E-vector, and the PA diagonal.
 */
void CheckKernels(ExaNLFIntegrator& integrator,
                  mfem::ParFiniteElementSpace& fes,
                  SimulationState& sim_state,
                  std::mt19937& gen) {
    auto tangent = sim_state.GetQuadratureFunction("tangent_stiffness");
    Randomize(*tangent, gen);
    {
        double* data = tangent->HostReadWrite();
        for (int i = 0; i < tangent->Size(); i += 36) {
            for (int k = 0; k < 6; k++) {
                data[i + 7 * k] += 10.0;
            }
        }
    }
    Randomize(*sim_state.GetQuadratureFunction("cauchy_stress_end"), gen);

    const int nelems = fes.GetNE();
    const int ndofs = fes.GetTypicalFE()->GetDof() * fes.GetVDim();
    const int esize = ndofs * nelems;

    // Reference: legacy element vectors and matrices. elmat(i, j) = row (test dof) i, column
    // (trial dof) j, with element dof i = node + nnodes * component, the E-vector layout of an
    // element
    mfem::Vector residual_ref(esize);
    mfem::Vector legacy(ndofs * ndofs * nelems);
    bool sizes_match = true;
    {
        mfem::DenseMatrix elmat;
        mfem::Vector elfun, elvect;
        double* h_res = residual_ref.HostWrite();
        double* h_legacy = legacy.HostWrite();
        for (int e = 0; e < nelems; e++) {
            mfem::ElementTransformation* trans = fes.GetElementTransformation(e);
            integrator.AssembleElementVector(*fes.GetFE(e), *trans, elfun, elvect);
            integrator.AssembleElementGrad(*fes.GetFE(e), *trans, elfun, elmat);
            if (elvect.Size() != ndofs || elmat.Height() != ndofs) {
                sizes_match = false;
                break;
            }
            for (int i = 0; i < ndofs; i++) {
                h_res[i + ndofs * e] = elvect(i);
            }
            for (int j = 0; j < ndofs; j++) {
                for (int i = 0; i < ndofs; i++) {
                    h_legacy[i + ndofs * (j + ndofs * e)] = elmat(i, j);
                }
            }
        }
    }
    // Not ASSERT: every rank must reach the MPI reductions below
    EXPECT_TRUE(sizes_match) << "element vector or matrix size";

    mfem::Vector y(esize);
    y.UseDevice(true);
    mfem::Vector x_unused;
    // The Add methods add into y: start from random values y0 and compare y - y0
    mfem::Vector y0(esize);
    {
        std::uniform_real_distribution<double> dist(-1.0, 1.0);
        double* h_y0 = y0.HostWrite();
        for (int i = 0; i < esize; i++) {
            h_y0[i] = dist(gen);
        }
    }
    const auto added = [&](const mfem::Vector& y_ref, const auto& add, const char* what) {
        y = y0;
        add(y);
        y -= y0;
        EXPECT_LE(RelativeDifference(y_ref, y), 1e-12) << what;
    };

    // Residual first, as in a Newton iteration
    integrator.AssemblePA(fes);
    added(
        residual_ref,
        [&](mfem::Vector& v) {
            integrator.AddMultPA(x_unused, v);
        },
        "PA residual");

    // EA: ea_data(j, i, e) holds row i and column j (MFEM's EA layout, trial index fastest)
    {
        mfem::Vector ea(ndofs * ndofs * nelems);
        ea.UseDevice(true);
        ea = 0.0;
        integrator.AssembleGradEA(x_unused, fes, ea);
        mfem::Vector ea_as_legacy(legacy.Size());
        const double* h_ea = ea.HostRead();
        double* h_out = ea_as_legacy.HostWrite();
        for (int e = 0; e < nelems; e++) {
            for (int j = 0; j < ndofs; j++) {
                for (int i = 0; i < ndofs; i++) {
                    h_out[i + ndofs * (j + ndofs * e)] = h_ea[j + ndofs * (i + ndofs * e)];
                }
            }
        }
        EXPECT_LE(RelativeDifference(legacy, ea_as_legacy), 1e-12) << "EA";
    }

    // PA: actions on a random E-vector and the diagonal
    integrator.AssembleGradPA(fes);

    mfem::Vector x(esize);
    {
        std::uniform_real_distribution<double> dist(-1.0, 1.0);
        double* h_x = x.HostWrite();
        for (int i = 0; i < esize; i++) {
            h_x[i] = dist(gen);
        }
    }
    mfem::Vector y_ref(esize), y_ref_t(esize), diag_ref(esize);
    {
        const double* h_legacy = legacy.HostRead();
        const double* h_x = x.HostRead();
        double* h_y = y_ref.HostWrite();
        double* h_yt = y_ref_t.HostWrite();
        double* h_d = diag_ref.HostWrite();
        for (int e = 0; e < nelems; e++) {
            const double* k_e = h_legacy + ndofs * ndofs * e;
            const double* x_e = h_x + ndofs * e;
            for (int i = 0; i < ndofs; i++) {
                double sum = 0.0;
                double sum_t = 0.0;
                for (int j = 0; j < ndofs; j++) {
                    sum += k_e[i + ndofs * j] * x_e[j];
                    sum_t += k_e[j + ndofs * i] * x_e[j];
                }
                h_y[i + ndofs * e] = sum;
                h_yt[i + ndofs * e] = sum_t;
                h_d[i + ndofs * e] = k_e[i + ndofs * i];
            }
        }
    }

    added(
        y_ref,
        [&](mfem::Vector& v) {
            integrator.AddMultGradPA(x, v);
        },
        "PA action");
    added(
        y_ref_t,
        [&](mfem::Vector& v) {
            integrator.AddMultTransposeGradPA(x, v);
        },
        "PA transpose action");
    added(
        diag_ref,
        [&](mfem::Vector& v) {
            integrator.AssembleGradDiagonalPA(v);
        },
        "PA diagonal");

    // PA through the element restriction (MultGradPARestricted, the fused gather/scatter) on
    // L-vectors, against R^T (AddMultGradPA) R
    {
        const auto* er = dynamic_cast<const mfem::ElementRestriction*>(
            fes.GetElementRestriction(mfem::ElementDofOrdering::NATIVE));
        ASSERT_NE(er, nullptr);
        mfem::Vector x_l(fes.GetVSize()), xe(esize), ye(esize), y_ref_l(fes.GetVSize()),
            y_l(fes.GetVSize());
        x_l.UseDevice(true);
        xe.UseDevice(true);
        ye.UseDevice(true);
        y_ref_l.UseDevice(true);
        y_l.UseDevice(true);
        {
            std::uniform_real_distribution<double> dist(-1.0, 1.0);
            double* h_x = x_l.HostWrite();
            for (int i = 0; i < x_l.Size(); i++) {
                h_x[i] = dist(gen);
            }
        }
        // host backends only (GPU / OpenMP: false, MFEM's E-vector path is used)
        const bool host = !mfem::Device::Allows(mfem::Backend::DEVICE_MASK |
                                                mfem::Backend::OMP_MASK);
        for (const bool transpose : {false, true}) {
            er->Mult(x_l, xe);
            ye = 0.0;
            if (transpose) {
                integrator.AddMultTransposeGradPA(xe, ye);
            } else {
                integrator.AddMultGradPA(xe, ye);
            }
            er->MultTranspose(ye, y_ref_l);
            y_l = 1.0e30; // overwritten
            EXPECT_EQ(integrator.MultGradPARestricted(*er, x_l, ye, y_l, transpose), host);
            if (!host) {
                continue;
            }
            // bitwise: same products, same summation order as R^T
            EXPECT_EQ(RelativeDifference(y_ref_l, y_l), 0.0)
                << (transpose ? "restricted PA transpose action" : "restricted PA action");
        }
    }

    // Node blocks for the block Jacobi preconditioner (AssembleGradNodeBlocks): three shifted
    // diagonals of each element's 3x3 node blocks, against the legacy element matrices; shift 0
    // is the PA diagonal
    {
        const int nn = ndofs / 3;
        mfem::Vector blocks(3 * esize);
        blocks.UseDevice(true);
        blocks = 0.0;
        integrator.AssembleGradNodeBlocks(blocks);
        mfem::Vector blocks_ref(3 * esize);
        const double* h_legacy = legacy.HostRead();
        double* h_ref = blocks_ref.HostWrite();
        for (int e = 0; e < nelems; e++) {
            const double* k_e = h_legacy + ndofs * ndofs * e;
            for (int sft = 0; sft < 3; sft++) {
                for (int c = 0; c < 3; c++) {
                    for (int a = 0; a < nn; a++) {
                        const int row = a + nn * c;
                        const int col = a + nn * ((c + sft) % 3);
                        h_ref[sft * esize + row + ndofs * e] = k_e[row + ndofs * col];
                    }
                }
            }
        }
        EXPECT_LE(RelativeDifference(blocks_ref, blocks), 1e-12) << "node blocks";
        mfem::Vector shift0(blocks, 0, esize), diag0(esize);
        diag0.UseDevice(true);
        diag0 = 0.0;
        integrator.AssembleGradDiagonalPA(diag0);
        EXPECT_EQ(RelativeDifference(diag0, shift0), 0.0) << "node blocks shift 0 vs diagonal";
    }

    // EA gradient through the node-block matrix (NonlinearForm::UseNodeBlockGradient) against
    // the element-wise EA gradient: Mult, MultTranspose and the diagonal on L-vectors
    {
        mfem::Vector x_l(fes.GetVSize()), y_ea(fes.GetVSize()), y_nb(fes.GetVSize());
        x_l.UseDevice(true);
        y_ea.UseDevice(true);
        y_nb.UseDevice(true);
        {
            std::uniform_real_distribution<double> dist(-1.0, 1.0);
            double* h_x = x_l.HostWrite();
            for (int i = 0; i < x_l.Size(); i++) {
                h_x[i] = dist(gen);
            }
        }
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
        EXPECT_LE(RelativeDifference(y_ea, y_nb), 1e-13) << "node-block EA action";
        grad_ea.MultTranspose(x_l, y_ea);
        grad_nb.MultTranspose(x_l, y_nb);
        EXPECT_LE(RelativeDifference(y_ea, y_nb), 1e-13) << "node-block EA transpose action";
        grad_ea.AssembleDiagonal(y_ea);
        grad_nb.AssembleDiagonal(y_nb);
        // both add each diagonal entry's element contributions in element order
        EXPECT_EQ(RelativeDifference(y_ea, y_nb), 0.0) << "node-block EA diagonal";
    }
}

class IntegratorTest : public ::testing::TestWithParam<IntegratorCase> {};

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

int main(int argc, char* argv[]) {
    MPI_Init(&argc, &argv);
    ::testing::InitGoogleTest(&argc, argv);
    std::string device_config = "cpu";
    for (int k = 1; k < argc; k++) {
        if (std::string(argv[k]) == "--gpu") {
            g_rtmodel = RTModel::GPU;
#if defined(RAJA_ENABLE_CUDA)
            device_config = "raja-cuda";
#elif defined(RAJA_ENABLE_HIP)
            device_config = "raja-hip";
#endif
        }
    }
    mfem::Device device;
    device.SetMemoryTypes(mfem::MemoryType::HOST_64, mfem::MemoryType::DEVICE);
    device.Configure(device_config.c_str());
    const int result = RUN_ALL_TESTS();
    MPI_Finalize();
    return result;
}
