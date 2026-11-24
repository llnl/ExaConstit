# Partial and Element Assembly of the Tangent Stiffness in ExaConstit

## Abstract

Each Newton iteration of an ExaConstit simulation solves a linear system whose matrix is the
material part of the tangent stiffness, built from the algorithmic tangent of the constitutive
model. Krylov methods solve this system and apply the matrix in every iteration, so outside
the constitutive update that application is the dominant cost of the solver. This document
derives the operator that ExaConstit applies and describes how it is evaluated without
assembling the classical global sparse matrix. Two representations are used:

- **Partial assembly (PA)** keeps only quadrature point data and applies the operator on the
  fly.
- **Element assembly (EA)** stores one dense matrix per element, optionally summed into a
  rank-local sparse matrix of 3 × 3 node blocks.

The derivation starts from the weak form of the updated Lagrangian velocity formulation. It
writes the discrete residual and its linearization in index notation and states which terms
of the exact linearization are left out. It then reduces the pointwise work to the six
independent components of the symmetric velocity gradient, and applies the Jacobian of the
element map through its adjugate. The resulting kernels are given as commented pseudocode:

- the general PA kernel, sum factorization for hexahedra and a block-batched kernel for
  tetrahedra;
- the EA element matrix assembly and the node-block matrix.

Each kernel comes with its operation count, its memory traffic and its setup cost. The B-bar
integrator, the transpose used by the trust-region solver, and the diagonal and node-block
preconditioners reuse the same pointwise operations.

## Contents

1. [Introduction](#1-introduction)
2. [Notation and background](#2-notation-and-background)
3. [Continuum problem and its linearization](#3-continuum-problem-and-its-linearization)
4. [Finite element discretization](#4-finite-element-discretization)
5. [Pointwise algebra shared by all kernels](#5-pointwise-algebra-shared-by-all-kernels)
6. [Partial assembly](#6-partial-assembly)
7. [Element assembly](#7-element-assembly)
8. [Preconditioner data from the integrator](#8-preconditioner-data-from-the-integrator)
9. [The B-bar integrator](#9-the-b-bar-integrator)
10. [Cost model](#10-cost-model)
11. [Verification](#11-verification)
12. [Choosing an assembly level](#12-choosing-an-assembly-level)
13. [Conclusions](#13-conclusions)

[References](#references) · [Appendix A: data layouts](#appendix-a-data-layouts) ·
[Appendix B: where the code lives](#appendix-b-where-the-code-lives)

## 1. Introduction

ExaConstit is a finite element code for the micromechanics of polycrystals. At every
quadrature point its material models (most often from ExaCMech, or user UMATs) return two
things: the Cauchy stress at the end of the time step, and the derivative of that stress with
respect to the deformation rate. The global problem is solved with Newton's method. Each
Newton step requires the solution of a linear system

$$
\mathbf{K}\,\Delta\mathbf{v} = -\mathbf{r},
\tag{1.1}
$$

where $\mathbf{r}$ is the residual of the discrete momentum balance, $\mathbf{K}$ the tangent
stiffness and $\Delta\mathbf{v}$ the correction of the nodal velocities. $\mathbf{K}$ is in
general not symmetric (Section 3.3). The natural Krylov methods [11] are therefore GMRES and
BiCGSTAB, both available in ExaConstit. Conjugate gradients and MINRES are also offered. They
assume a symmetric operator and have no convergence guarantee here, but they work in practice
when the tangent is close to symmetric. Every Krylov method only needs the action
$\mathbf{y} = \mathbf{K}\mathbf{u}$ of the operator on a vector $\mathbf{u}$, plus a
preconditioner. That action is applied once per Krylov iteration, and a linear solve takes
tens to thousands of iterations depending on the mesh, the material and the preconditioner.
Its cost and memory therefore set the speed of the solver outside the material model.

The classical approach assembles $\mathbf{K}$ into a global sparse matrix (in ExaConstit,
assembly level FULL, a hypre matrix). MFEM [1] and the CEED project [2] made two alternatives
practical on GPUs:

- **Partial assembly (PA)** is matrix-free. It stores only data at the quadrature points (here
  the 6 × 6 material tangent and the Jacobian of the element map) and applies $\mathbf{K}$
  element by element, recomputing the strain operator on the fly.
- **Element assembly (EA)** stores the dense matrix of every element and applies them as a
  batch of small matrix-vector products. ExaConstit can also sum the element matrices once per
  Newton iteration into a rank-local sparse matrix of 3 × 3 node blocks.

Both ideas are old. Gupta and Mohraz [31] gave the partial assembly formulation of
numerically integrated stiffness used here. Gupta [32] gave an efficient numerical
integration of the element stiffness matrices themselves, which underlies the element
assembly. ExaConstit's original implementation followed these two papers.

Applying a finite element operator element by element inside an iterative solver, without
the global matrix, goes back to the conjugate gradient solvers of Fried [15]. Hughes, Levit and
Winget [16] and Winget and Hughes [17] developed element-by-element solution algorithms, with
element-by-element approximate factorization preconditioners, for structural, solid and
nonlinear problems. Ortiz, Pinsky and Taylor [27] gave unconditionally stable
element-by-element algorithms for dynamics, and Carey and Jiang [18] linear and nonlinear
element-by-element schemes. Hughes, Ferencz and Hallquist [28] applied the approach to
large-scale implicit solid mechanics on vector hardware.
These methods store element matrices and apply them in each iteration: element assembly in
the terminology used here.

Evaluating the operator from quadrature point data, with the reference gradients computed by
sum factorization, originates in spectral methods [3]. It was carried to spectral elements
[19, 4] and to fast quadrature for $hp$ elements by Melenk, Gerdes and Schwab [20]. Vos,
Sherwin and Kirby [21] compared global matrices, element matrices and sum factorization
across polynomial orders. Matrix-free operator evaluation was then developed for nonlinear
solvers [22], cell-based operators [5] and discontinuous Galerkin operators [23]. On GPUs,
matrix-free high-order operators [29, 30] and element integration and assembly [24, 25]
followed. The CEED project [2, 26] and MFEM [1] made these partial and element assembly levels
available on GPUs. Matrix-free methods for finite-strain solid mechanics have also been
developed, e.g. for hyperelasticity with geometric multigrid [8] and with $p$-multigrid on GPUs
[40].

This document describes the specific operators of ExaConstit:

- Sections 3 and 4 derive the operator and state exactly what it contains.
- Section 5 develops the pointwise algebra that all kernels share.
- Sections 6 to 9 describe the kernels.
- Section 10 compares their costs with a simple model; Section 12 draws the practical
  conclusions.

The cost figures of Section 10 are model predictions from operation and byte counts, not
measurements.

## 2. Notation and background

### 2.1 Conventions

**Indices.** All indices start at 0, as in the code:

- Cartesian components $i, j, k, l, m, c, d \in \{0, 1, 2\}$, with $x, y, z \mapsto 0, 1, 2$;
- Voigt indices $\alpha, \beta \in \{0, \dots, 5\}$;
- element nodes $a, b \in \{0, \dots, n_n - 1\}$;
- quadrature points $q \in \{0, \dots, n_q - 1\}$.

**Summation.** A Cartesian index repeated in a product is summed over $\{0, 1, 2\}$
(Einstein convention). Sums over nodes, points and Voigt indices are always written
explicitly. A Cartesian index that appears under an explicit $\sum$ is governed by that sum
alone; for example $\sum_k \mathbb{C}_{ijkk} L_{kk}$ is one sum over $k$.

**Typefaces.**

- Bold symbols are vectors, matrices and second-order tensors.
- Blackboard symbols ($\mathbb{C}$, $\mathbb{E}$) are fourth-order tensors.
- Upright subscripts T, L, E name the three vector types of Section 4.3. The superscript
  $^{\mathsf T}$ is the transpose.
- The double contraction of two second-order tensors is
  $\boldsymbol{\sigma} : \boldsymbol{\tau} = \sigma_{ij}\tau_{ij}$.
- $\operatorname{sym}\mathbf{L} = \tfrac12(\mathbf{L} + \mathbf{L}^{\mathsf T})$ and
  $\operatorname{skw}\mathbf{L} = \tfrac12(\mathbf{L} - \mathbf{L}^{\mathsf T})$.
- $\mathbf{1}$ is the identity tensor.

**Pseudocode.** `A[i][j]` denotes the logical entry $(i, j)$ of an array. The memory layouts
are those of Appendix A. The reference shape derivatives are `dN[q][a][k]`
$= \partial N_a/\partial\xi_k$ at point $q$. Inside code for one fixed point, $q$ is dropped
and they are written `dN[a][k]`.

### 2.2 Symbols

| Symbol | Meaning |
|---|---|
| $\Omega_{n}$, $\Omega_{n+1}$ | Body at the start and the end of the time step |
| $\Gamma_D^{i}$ | Part of the boundary on which velocity component $i$ is prescribed |
| $\Delta t$ | Time step, $t_{n+1} = t_n + \Delta t$ |
| $\mathbf{x}$, $\mathbf{x}_n$ | Position at the end and at the start of the step, $\mathbf{x} = \mathbf{x}_n + \Delta t\,\mathbf{v}$ |
| $\mathbf{v}$, $\mathbf{w}$ | Velocity at $t_{n+1}$ (the unknown) and test function (virtual velocity) |
| $\mathbf{L} = \partial \mathbf{v} / \partial \mathbf{x}$ | Velocity gradient on $\Omega_{n+1}$, $L_{ij} = \partial v_i / \partial x_j$ |
| $\mathbf{D} = \operatorname{sym}\mathbf{L}$, $\mathbf{W} = \operatorname{skw}\mathbf{L}$ | Deformation rate and spin |
| $\boldsymbol{\sigma}$ | Cauchy stress at $t_{n+1}$, symmetric |
| $\mathbb{C}$ | Material tangent $\partial\boldsymbol\sigma/\partial\mathbf{D}$ (Eq. (3.3)) |
| $\mathbf{C}$ | Its 6 × 6 Voigt matrix (Section 3.4) |
| $\mathbb{E}$ | Elastic stiffness (used only in estimates) |
| $\boldsymbol{\xi}$, $\hat\Omega$ | Reference coordinates and reference element ($[0,1]^3$ or the unit tetrahedron) |
| $\Omega^e$ | Element $e$ in the configuration $\Omega_{n+1}$ |
| $N_a(\boldsymbol{\xi})$ | Shape function of element node $a$ |
| $\mathbf{J}$ | Jacobian of the element map, $J_{jk} = \partial x_j / \partial \xi_k$ |
| $\det\mathbf{J}$, $\operatorname{adj}\mathbf{J}$ | Its determinant and adjugate, $\operatorname{adj}\mathbf{J} = \det\mathbf{J}\;\mathbf{J}^{-1}$ |
| $\boldsymbol{\xi}_q$, $\omega_q$ | Quadrature points and weights on $\hat\Omega$ |
| $n_e$, $n_n$, $n_q$, $p$ | Elements, nodes per element, points per element, polynomial order |
| $\mathbf{u}$, $\mathbf{y}$ | Input and output of an operator application in a Krylov iteration |
| $u^e_{ac}$, $y^e_{ac}$ | Their element vectors: component $c$ at node $a$ of element $e$ |
| $\mathbf{K}^e$ | Element tangent stiffness, size $3n_n \times 3n_n$ |
| $\mathbf{P}$, $\mathbf{R}$ | Parallel prolongation and element restriction (Section 4.3) |

At a fixed element and quadrature point, the kernels drop the indices $e$ and $q$ of local
quantities ($\mathbf{J}$, $\mathbf{C}$, $\det\mathbf{J}$). The weight keeps its index,
$\omega_q$.

### 2.3 GPU execution in brief

Sections 6 to 8 refer to how the kernels run on a GPU:

- **Threads and blocks.** A GPU kernel runs many threads grouped into thread blocks. The
  threads of a block run on one multiprocessor and can exchange data through a small, fast
  shared memory. They can also wait for each other at a barrier, written `sync` in the
  pseudocode.
- **Warps and coalescing.** Threads execute in groups of 32 (a warp; 64 on some AMD GPUs). A
  memory read is fastest when consecutive threads read consecutive addresses (coalesced
  access).
- **Registers and occupancy.** Local variables live in registers. A kernel that needs many
  registers per thread limits how many threads can be resident at once (occupancy), and with
  it the ability to hide memory latency.
- **Atomics.** An atomic operation is an indivisible read-modify-write, used when several
  threads add into one location. It serializes conflicting updates and makes the order of
  summation, and therefore the rounding, depend on thread scheduling. None of the kernels
  below uses atomics, so all kernel results are reproducible from run to run.

On the CPU the same kernels run as ordinary loops. Each MPI rank processes its own elements.

## 3. Continuum problem and its linearization

### 3.1 Strong and weak form

ExaConstit solves quasi-static momentum balance without body forces on the configuration at
the end of the time step:

$$
\frac{\partial \sigma_{ij}}{\partial x_j} = 0 \ \text{in } \Omega_{n+1}, \qquad
v_i = \bar v_i \ \text{on } \Gamma_D^{i}, \qquad
\sigma_{ij} n_j = 0 \ \text{on } \partial\Omega_{n+1} \setminus \Gamma_D^{i},
\tag{3.1}
$$

where $\bar v_i$ are the prescribed velocity components, $\mathbf{n}$ is the outward normal,
and the traction condition for component $i$ holds wherever that component is not prescribed.
These are the boundary conditions ExaConstit supports. Multiply by a test function with
$w_i = 0$ on $\Gamma_D^{i}$ and integrate by parts. The weak form is then: find $\mathbf{v}$
with $v_i = \bar v_i$ on $\Gamma_D^{i}$ such that

$$
\mathcal{G}(\mathbf{v}; \mathbf{w}) \equiv \int_{\Omega_{n+1}} \frac{\partial w_i}{\partial
x_j}\, \sigma_{ij}\, \mathrm{d}\Omega = 0
\quad \text{for all admissible } \mathbf{w}.
\tag{3.2}
$$

Since $\boldsymbol{\sigma}$ is symmetric, only $\operatorname{sym}(\partial\mathbf{w}/\partial
\mathbf{x})$ contributes.

### 3.2 Updated Lagrangian velocity formulation

The unknown is the velocity $\mathbf{v}$ at $t_{n+1}$. The end-of-step coordinates follow from
it by $\mathbf{x} = \mathbf{x}_n + \Delta t\,\mathbf{v}$. The mesh is moved to $\mathbf{x}$
before every residual evaluation, so all gradients and integrals of (3.2) are taken on
$\Omega_{n+1}$. At every quadrature point the material model receives the kinematics of the
step: for ExaCMech the velocity gradient $\mathbf{L}$ on $\Omega_{n+1}$, i.e. $\mathbf{D}$ and
$\mathbf{W}$; for UMATs the deformation gradients and strain increments that the Abaqus
interface defines. It returns the stress $\boldsymbol\sigma$ at $t_{n+1}$, the updated state
variables and the tangent

$$
\mathbb{C}_{ijkl} = \frac{\partial \sigma_{ij}}{\partial D_{kl}} .
\tag{3.3}
$$

$\mathbb{C}$ is the algorithmic (consistent) tangent of the discrete constitutive update [9],
not the continuum tangent. The spin $\mathbf{W}$ is held fixed. Because $\mathbf{D}$ is
symmetric, (3.3) is understood as the minor-symmetrized derivative: $D_{kl}$ and $D_{lk}$ are
differentiated as independent variables and the result is symmetrized in $(k, l)$. Its Voigt
form is given in Section 3.4.

**Tangent contract for material models.** Whatever model fills it, the `tangent_stiffness`
quadrature function must hold, at every point:

1. $\partial\boldsymbol\sigma_{n+1}/\partial\mathbf{D}$ at fixed spin, for the discrete update
   actually performed, in the frame of the end-of-step stress (the laboratory frame for
   ExaCMech; for UMATs, Abaqus's corotational convention after the incremental rotation).
   ExaConstit uses it as returned and adds no objective-rate terms (such as
   $\boldsymbol\sigma\mathbf{W} - \mathbf{W}\boldsymbol\sigma$ or
   $\boldsymbol\sigma\operatorname{tr}\mathbf{D}$). Terms of that kind that a model includes
   overlap the geometric terms that Section 3.3 omits;
2. as the 6 × 6 matrix $\mathbf{C}$ of Section 3.4: Voigt order $xx, yy, zz, yz, xz, xy$;
   columns that are derivatives with respect to engineering shear strains (no factor 2 and no
   $\sqrt2$ Mandel factors on the stress side); stored column-major, entry
   $C_{\alpha\beta}$ at offset $\alpha + 6\beta$;
3. per unit deformation rate, so $\mathbf{C}$ has units of stress times time. A model that
   returns the derivative with respect to the strain increment $\mathbf{D}\,\Delta t$ (as
   ExaCMech and Abaqus UMATs do) is multiplied by $\Delta t$.

ExaConstit performs these conversions for its two model interfaces:

- **ExaCMech:** `kernel_postprocessing` in `src/models/mechanics_ecmech.cpp` multiplies by
  $\Delta t$ and transposes ExaCMech's row-major output. ExaCMech converts from its internal
  deviatoric basis itself.
- **UMAT:** `AbaqusTangentToExaConstit` (defined in `src/utilities/kinematics_kernels.hpp`,
  called from `src/models/mechanics_umat.cpp`) reorders the shear
  components from the Abaqus order $xy, xz, yz$ and multiplies by $\Delta t$.

### 3.3 Linearization

The operator that ExaConstit uses is the directional derivative of (3.2) in the direction
$\Delta\mathbf{v}$ through the stress alone:

$$
\mathcal{G}'(\mathbf{v}; \mathbf{w})[\Delta\mathbf{v}] \approx
\int_{\Omega_{n+1}} \frac{\partial w_i}{\partial x_j}\, \mathbb{C}_{ijkl}\,
\frac{\partial \Delta v_k}{\partial x_l}\, \mathrm{d}\Omega .
\tag{3.4}
$$

Because of the minor symmetry, only $\operatorname{sym}(\partial\Delta\mathbf{v}/\partial
\mathbf{x})$, i.e. $\Delta\mathbf{D}$, enters. This is the material tangent stiffness.

The geometric contributions are not included. They come from moving the integration domain
with the velocity correction: since $\mathbf{x} = \mathbf{x}_n + \Delta t\,\mathbf{v}$, a
correction changes $\partial/\partial\mathbf{x}$ and $\mathrm{d}\Omega$ in (3.2). These terms
form the geometric (initial stress) stiffness. In the updated Lagrangian formulation the
configuration is updated every step, and a correction moves the mesh by only
$\Delta t\,\Delta\mathbf{v}$. The geometric terms are therefore of order
$\Delta t\,|\boldsymbol\sigma|$, against $\mathbb{C} \approx \Delta t\,\mathbb{E}$ for an elastic
increment, i.e. smaller by about $|\boldsymbol\sigma|/|\mathbb{E}| \sim 10^{-3}$. They are minor
for the problems ExaConstit targets.

The same tangent is used by the trust-region dogleg solver (`nl_solver = "TRDOG"`), whose
Cauchy point uses $\mathbf{K}^{\mathsf T}\mathbf{r}$ as the gradient of the merit function
$\tfrac12|\mathbf{r}|^2$ [10].

$\mathbb{C}$ has the minor symmetries (Section 3.4) but in general not the major one
($\mathbb{C}_{ijkl} \neq \mathbb{C}_{klij}$ for most crystal plasticity tangents), so
$\mathbf{K}$ is not symmetric in general.

### 3.4 Voigt representation of the tangent

The minor symmetries $\mathbb{C}_{ijkl} = \mathbb{C}_{jikl} = \mathbb{C}_{ijlk}$ leave 36 of
the 81 components independent. Let

$$
\nu(i, j) = \begin{cases} i & i = j, \\ 6 - i - j & i \neq j, \end{cases}
\tag{3.5}
$$

be the Voigt index, which maps $xx, yy, zz, yz, xz, xy$ to $0, \dots, 5$. (For $i \neq j$ the
pairs $(1,2)$, $(0,2)$, $(0,1)$ have $i + j = 3, 2, 1$.) The Voigt matrix is
$C_{\nu(i,j)\,\nu(k,l)} = \mathbb{C}_{ijkl}$. For any second-order tensor $\mathbf{L}$, which
need not be symmetric, define the engineering strain vector

$$
\boldsymbol{\varepsilon}(\mathbf{L}) = \big(L_{00},\, L_{11},\, L_{22},\, L_{12} + L_{21},\,
L_{02} + L_{20},\, L_{01} + L_{10}\big)^{\mathsf T}.
\tag{3.6}
$$

Splitting the contraction into normal and shear terms and using the minor symmetries gives

$$
\mathbb{C}_{ijkl} L_{kl}
= \sum_{k} \mathbb{C}_{ijkk} L_{kk} + \sum_{k<l} \mathbb{C}_{ijkl} (L_{kl} + L_{lk})
= \sum_{\beta=0}^{5} C_{\nu(i,j)\,\beta}\, \varepsilon_\beta(\mathbf{L}).
\tag{3.7}
$$

So $\mathbb{C} : \mathbf{L}$ is symmetric and depends only on the six numbers
$\boldsymbol{\varepsilon}(\mathbf{L})$. Its six independent components cost 36 multiply-adds,
against 54 for the same six components from the full tensor and 81 for all nine. The columns
of $\mathbf{C}$ with $\beta \ge 3$ are derivatives with respect to engineering shear strains
$\gamma = 2D_{kl}$; the stress side carries no factor.

## 4. Finite element discretization

### 4.1 Elements and quadrature

The velocity is approximated with continuous Lagrange elements of order $p$ (hexahedra or
tetrahedra) on $\Omega_{n+1}$. On element $e$, with nodal coordinates $\mathbf{x}^e_a$, the
element map, the velocity and the test function are

$$
\mathbf{x}(\boldsymbol{\xi}) = \sum_{a} N_a(\boldsymbol{\xi})\, \mathbf{x}^e_a, \qquad
v_c = \sum_{a} N_a\, v^e_{ac}, \qquad
w_c = \sum_{a} N_a\, w^e_{ac},
\tag{4.1}
$$

where $v^e_{ac}$ and $w^e_{ac}$ are the nodal values. The chain rule gives the physical
gradients through the inverse Jacobian:

$$
\frac{\partial N_a}{\partial x_j} = \frac{\partial N_a}{\partial \xi_k}\, (J^{-1})_{kj},
\qquad J_{jk} = \frac{\partial x_j}{\partial \xi_k}
= \sum_a \frac{\partial N_a}{\partial \xi_k}\, x^e_{aj}.
\tag{4.2}
$$

Element integrals of an integrand $\psi$ are evaluated with a quadrature rule on
$\hat\Omega$ that is exact for polynomials of degree $2p + 1$:

$$
\int_{\Omega^e} \psi\, \mathrm{d}\Omega \approx \sum_{q} \omega_q\,
\det\mathbf{J}(\boldsymbol{\xi}_q)\, \psi(\mathbf{x}(\boldsymbol{\xi}_q)).
\tag{4.3}
$$

The rule integrates the stiffness of affine elements with constant $\mathbb{C}$ exactly (full
integration). Since the material state and $\mathbb{C}$ vary from point to point anyway, it
is also the set of points on which the state, the stress and the tangent are stored. The
integrators and the material models therefore see the same points.

- **Hexahedra:** the tensor Gauss-Legendre rule with $p + 1$ points per direction, so
  $n_q = (p+1)^3$: 8 points at $p = 1$ and 27 at $p = 2$.
- **Tetrahedra:** MFEM's rules of degree 3 and 5 have 8 and 14 points. Linear tetrahedra have
  a constant $\partial N_a/\partial\mathbf{x}$, but their material state still varies over the
  8 points.

### 4.2 Element residual and element tangent

Inserting (4.1) to (4.3) into (3.2) gives the element residual, the internal force of element
$e$:

$$
f^e_{ac} = \sum_{q} \omega_q \det\mathbf{J}_q\,
\frac{\partial N_a}{\partial x_j}\bigg|_q\, \sigma_{cj}\big|_q .
\tag{4.4}
$$

Inserting them into (3.4) gives the element tangent

$$
K^e_{ac,\,bd} = \sum_q \omega_q \det\mathbf{J}_q\,
\frac{\partial N_a}{\partial x_j}\bigg|_q\, \mathbb{C}_{cjdl}\big|_q\,
\frac{\partial N_b}{\partial x_l}\bigg|_q ,
\tag{4.5}
$$

whose row $(a, c)$ is node $a$, component $c$ of the test side and whose column $(b, d)$ is
node $b$, component $d$ of the trial side. Rows and columns are ordered as in the code, with
$(a, c) \mapsto a + n_n c$.

In matrix form,
$\mathbf{K}^e = \sum_q \omega_q \det\mathbf{J}_q\, \mathbf{B}_q^{\mathsf T}\mathbf{C}_q
\mathbf{B}_q$. Here $\mathbf{B}_q$ is the $6 \times 3n_n$ matrix that maps the nodal
velocities to the engineering strain rates at the point. Its column $(b, d)$ is
$\boldsymbol{\varepsilon}$ of (3.6) for a unit velocity of node $b$ in direction $d$:

$$
\big[\mathbf{B}_q\big]_{\nu(d,l),\,(b,d)} = \frac{\partial N_b}{\partial x_l}\bigg|_q
\quad (l = 0, 1, 2), \quad \text{all other entries zero}.
\tag{4.6}
$$

The action of $\mathbf{K}^e$ on an element vector $\mathbf{u}^e$ is

$$
y^e_{ac} = \sum_q \omega_q \det\mathbf{J}_q\, \frac{\partial N_a}{\partial x_j}\bigg|_q\,
\mathbb{C}_{cjkl}\big|_q\, L_{kl}[\mathbf{u}^e]\big|_q,
\qquad
L_{kl}[\mathbf{u}^e] = \sum_b u^e_{bk}\, \frac{\partial N_b}{\partial x_l}.
\tag{4.7}
$$

### 4.3 Vector types and the global operator

Three kinds of vectors appear, following MFEM [1]:

- A **T-vector** $\mathbf{u}_\mathrm{T}$ holds each globally unique ("true") degree of freedom
  once. This is what the Krylov solver works with.
- An **L-vector** $\mathbf{u}_\mathrm{L}$ holds every degree of freedom touched by one MPI
  rank's elements, including copies of those shared with other ranks. The parallel
  prolongation $\mathbf{P}$ copies true dofs into it, $\mathbf{u}_\mathrm{L} =
  \mathbf{P}\mathbf{u}_\mathrm{T}$, and $\mathbf{P}^{\mathsf T}$ sums the copies back. For the
  conforming meshes used here, $\mathbf{P}$ only copies.
- An **E-vector** $\mathbf{u}_\mathrm{E}$ stores, element after element, the $n_n \times 3$
  nodal values $u^e_{ac}$, so a node shared by several elements appears once for each of
  them. The element
  restriction $\mathbf{R}$ is the gather $\mathbf{u}_\mathrm{E} = \mathbf{R}\mathbf{u}_\mathrm{L}$,
  and $\mathbf{R}^{\mathsf T}$ the corresponding scatter-add.

With these, the global residual and tangent are

$$
\mathbf{r} = \mathbf{P}^{\mathsf T}\mathbf{R}^{\mathsf T}\, \mathbf{f}_\mathrm{E},
\qquad
\mathbf{K} = \mathbf{P}^{\mathsf T}\mathbf{R}^{\mathsf T}\,
\operatorname{blockdiag}_e(\mathbf{K}^e)\, \mathbf{R}\,\mathbf{P},
\tag{4.8}
$$

where $\mathbf{f}_\mathrm{E}$ is the E-vector of the element residuals (4.4) and
$\operatorname{blockdiag}_e(\mathbf{K}^e)$ the block-diagonal matrix of all element matrices.
$\mathbf{R}^{\mathsf T}\operatorname{blockdiag}_e(\mathbf{K}^e)\mathbf{R}$ is the classical
assembly of a rank's stiffness matrix, and $\mathbf{P}^{\mathsf T}(\cdot)\mathbf{P}$ its
parallel assembly.

![Data flow of one operator application](partial_element_assembly_figures/fig1_data_flow.png)

*Figure 1. One application of $\mathbf{K}$ to a Krylov vector. The general PA path goes from
the T-vector through the L- and E-vectors to the quadrature points and back; EA's batched
product replaces the steps at the points by $\mathbf{K}^e\mathbf{u}^e$ (Section 7.2). On the
host without OpenMP, the restricted PA path and the fused EA path (Sections 6.6, 7.2) fold
$\mathbf{R}$ and $\mathbf{R}^{\mathsf T}$ into the kernel; on GPUs the fused EA path folds in
$\mathbf{R}$ only. The node-block matrix (Section 7.3) replaces everything between the two
L-vectors by one sparse product.*

Essential boundary conditions are applied to the T-vector operator. MFEM's constrained
operator eliminates the rows and columns of the constrained true dofs and puts ones on their
diagonal. Changes of the prescribed velocities between steps are handled before the first
Newton iteration (`NonlinearMechOperator::GetUpdateBCsAction`). PA and EA differ only in how
they apply $\operatorname{blockdiag}_e(\mathbf{K}^e)$, and in how much of $\mathbf{R}$ and
$\mathbf{R}^{\mathsf T}$ they fold into that step.

## 5. Pointwise algebra shared by all kernels

### 5.1 Gradients through the adjugate

Forming $\mathbf{J}^{-1}$ requires the adjugate anyway, plus one reciprocal of
$\det\mathbf{J}$ and nine multiplications. Working with the adjugate directly saves those
multiplications and the registers that would hold $\mathbf{J}^{-1}$. It also lets all powers
of $\det\mathbf{J}$ in an integrand be collected into one scalar factor. With
$\mathbf{J}^{-1} = \operatorname{adj}\mathbf{J}/\det\mathbf{J}$, (4.2) becomes

$$
\frac{\partial N_a}{\partial x_j} = \frac{g_{aj}}{\det\mathbf{J}},
\qquad
g_{aj} \equiv \frac{\partial N_a}{\partial \xi_k} (\operatorname{adj}\mathbf{J})_{kj},
\tag{5.1}
$$

where $g_{aj} = \det\mathbf{J}\,\partial N_a/\partial x_j$ is the $\det\mathbf{J}$-scaled shape
gradient. Likewise the velocity gradient of an element vector is

$$
\hat L_{ck} \equiv \sum_a u^e_{ac}\, \frac{\partial N_a}{\partial \xi_k},
\qquad
\tilde L_{cj} \equiv \det\mathbf{J}\, L_{cj} = \hat L_{ck}\, (\operatorname{adj}\mathbf{J})_{kj}
= \sum_a u^e_{ac}\, g_{aj},
\tag{5.2}
$$

with $\hat{\mathbf L}$ the gradient in reference coordinates and $\tilde{\mathbf L}$ the
scaled physical one. `exaconstit::kernel::Adjugate3D` computes the adjugate and the
determinant together from the nine stored entries of $\mathbf{J}$, in about 30 floating point
operations.

### 5.2 The tangent action at one point in five steps

Substitute (5.1) and (5.2) into (4.7). Three factors of $\det\mathbf{J}$ appear: $+1$ from the
volume element, $-1$ from the test gradient and $-1$ from $\mathbf{L}$. They combine into a
single factor $1/\det\mathbf{J}$, the only division per point:

$$
y^e_{ac} = \sum_q \frac{\partial N_a}{\partial \xi_k}\bigg|_q\, \hat S_{kc}\big|_q,
\qquad
\hat S_{kc} = (\operatorname{adj}\mathbf{J})_{kj}\, \tilde S_{jc},
\qquad
\tilde S_{ij} = \frac{\omega_q}{\det\mathbf{J}}\, \mathbb{C}_{ijkl}\tilde L_{kl}.
\tag{5.3}
$$

$\hat{\mathbf S}$ is a "reference stress": the stress-like quantity $\tilde{\mathbf S}$ pulled
back with the adjugate. The residual (Section 6.2) is built from the same kind of object with
the stress itself in place of $\tilde{\mathbf S}$. This is the partial assembly formulation of
Gupta and Mohraz [31]. At each point the kernels evaluate (5.3) in five steps:

| Step | Operation | Helper in the code | Multiply-adds |
|---|---|---|---|
| 1 | $\hat L_{ck} = \sum_a u^e_{ac}\, \partial N_a/\partial\xi_k$ | `ReferenceGradient` | $9 n_n$ |
| 2 | $\tilde L_{cj} = \hat L_{ck} (\operatorname{adj}\mathbf{J})_{kj}$ | `ScaledVelocityGradient` | 27 |
| 3 | $\tilde S_{ij} = (\omega_q/\det\mathbf{J}) \sum_\beta C_{\nu(i,j)\beta}\, \varepsilon_\beta(\tilde{\mathbf{L}})$ | `VoigtTangentAction` | 36, plus 9 for $\boldsymbol\varepsilon$ and the scaling |
| 4 | $\hat S_{kc} = (\operatorname{adj}\mathbf{J})_{kj}\, \tilde S_{jc}$ | `ReferenceStress` | 27 |
| 5 | $y^e_{ac} \mathrel{+}= \partial N_a/\partial \xi_k\; \hat S_{kc}$ | `AddReferenceGradientTranspose` | $9 n_n$ |

Steps 1 and 5 use only the reference shape derivatives $\partial N_a / \partial \xi_k$ at the
points. These are the same for every element and are stored once. Steps 2 to 4, with the
adjugate, cost about 120 multiply-adds per point, independent of the element. They need only
the nine entries of $\mathbf{J}$ and the 36 entries of $\mathbf{C}$ at the point.

The transpose $\mathbf{K}^{e\,\mathsf T}$, needed by the trust-region dogleg solver, has the
same form with $\mathbf{C}^{\mathsf T}$ in step 3. Steps 1, 2, 4 and 5 are unchanged, and the
choice is a compile-time template parameter, so the loops have no branch on it.

```text
// One quadrature point q of element e: add the contribution of q to y_e = K^e u_e.
// Inputs: dN[a][k] = dN_a/dxi_k at q (same for every element), J (3x3) at (q, e),
//         C (6x6 Voigt matrix) at (q, e), weight omega_q, element vector u_e[a][c].
(adj, detJ) = Adjugate3D(J)                       // adj = detJ * J^-1, no division
for k, c:  Lhat[c][k] = sum_a u_e[a][c] * dN[a][k]       // step 1: reference gradient
for c, j:  Lt[c][j] = sum_k Lhat[c][k] * adj[k][j]       // step 2: Lt = detJ * L
eps = (Lt[0][0], Lt[1][1], Lt[2][2],                     // engineering strain, Eq. (3.6)
       Lt[1][2] + Lt[2][1], Lt[0][2] + Lt[2][0], Lt[0][1] + Lt[1][0])
sv  = (omega_q / detJ) * (TRANSPOSE ? C^T : C) * eps     // step 3: 36 multiply-adds
St[i][j] = sv[nu(i, j)]                                  // symmetric 3x3 from 6 values
for k, c:  Shat[k][c] = sum_j adj[k][j] * St[j][c]       // step 4: reference stress
for a, c:  y_e[a][c] += sum_k dN[a][k] * Shat[k][c]      // step 5: transposed gradient
```

### 5.3 Element matrices in node blocks

EA, the Jacobi diagonal and the node blocks need entries of $\mathbf{K}^e$ themselves. Let
$\tilde{\boldsymbol\varepsilon}^{(b,d)} \in \mathbb{R}^6$ be $\det\mathbf{J}$ times column
$(b, d)$ of $\mathbf{B}_q$, i.e. the scaled engineering strain of a unit velocity of node $b$
in direction $d$. By (4.6) and (5.1), its three nonzero entries are
$\tilde\varepsilon^{(b,d)}_{\nu(d,l)} = g_{bl}$ for $l = 0, 1, 2$. The $3 \times 3$ block of
(4.5) that couples test node $a$ to trial node $b$ is then

$$
K^e_{ac,\,bd} = \sum_q \frac{\omega_q}{\det\mathbf{J}_q} \sum_{\alpha,\beta}
\tilde\varepsilon^{(a,c)}_\alpha\, C_{\alpha\beta}\, \tilde\varepsilon^{(b,d)}_\beta .
\tag{5.4}
$$

As in Gupta's efficient integration of element stiffness matrices [32], the structure of
$\mathbf{B}_q$ is used instead of forming it. The work on the test node is shared by all trial
nodes by contracting in two steps. At point
$q$, form the $3 \times 6$ matrix

$$
M^{(a)}_{c\beta} = \frac{\omega_q}{\det\mathbf{J}} \sum_{\alpha}
\tilde\varepsilon^{(a,c)}_\alpha\, C_{\alpha\beta}
= \frac{\omega_q}{\det\mathbf{J}}\, g_{al}\, C_{\nu(c,l)\,\beta},
\qquad\text{then}\qquad
K^e_{ac,\,bd} \mathrel{+}= M^{(a)}_{c\,\nu(d,l)}\, g_{bl}.
\tag{5.5}
$$

`TestNodeTangent` forms $\mathbf{M}^{(a)}$ once per test node and point (54 multiply-adds).
`AddTangentBlock` adds one block per trial node (27 multiply-adds).

## 6. Partial assembly

### 6.1 Stored data

PA, in the formulation of Gupta and Mohraz [31], stores no matrix. At every quadrature point of
every element the kernels read:

- the 36 entries of $\mathbf{C}_q$ from the `tangent_stiffness` quadrature function, written
  by the material models;
- the 9 entries of $\mathbf{J}_q$, copied from the mesh's geometric factors once per Newton
  iteration, because the mesh moves with $\mathbf{v}$.

They also read the quadrature weights and the reference shape derivatives (for hexahedra, the
1D shape function tables), which are the same for all elements.

### 6.2 Residual

With (5.1), the factor $\det\mathbf{J}$ cancels in (4.4):

$$
f^e_{ac} = \sum_q \frac{\partial N_a}{\partial \xi_m}\bigg|_q\, \hat\sigma_{mc}\big|_q,
\qquad \hat\sigma_{mc} = \omega_q\, (\operatorname{adj}\mathbf{J})_{mj}\, \sigma_{jc},
\tag{6.1}
$$

the counterpart of (5.3) with the stress in place of $\tilde{\mathbf S}$. It is computed in
two passes:

```text
// AssemblePA: one thread per (element e, point q)
for (e, q) in parallel:
    (adj, detJ) = Adjugate3D(J[e][q])
    sigma = symmetric 3x3 from the Voigt stress at (q, e)
    for m, c:  sighat[e][q][m][c] = omega_q * sum_j adj[m][j] * sigma[j][c]

// AddMultPA: one thread per (element e, node a); sums kept in registers
for (e, a) in parallel:
    f = (0, 0, 0)
    for q, m, c:  f[c] += dN[q][a][m] * sighat[e][q][m][c]
    for c:  f_E[e][a][c] += f[c]                       // one write per entry
```

### 6.3 General tangent kernel

`ApplyTangentPA` runs one thread per element and applies the five steps of Section 5.2 at each
point:

```text
// ApplyTangentPA: y_E += blockdiag(K^e) u_E, any element type
for e in parallel:
    for q in 0..n_q-1:
        five steps of Section 5.2 with u_e = u_E[e], adding into y_E[e]
```

It costs about $n_q(18 n_n + 120)$ multiply-adds, i.e. $2 n_q (18 n_n + 120)$ floating point
operations, per element. For hexahedra this is $\mathcal{O}(p^6)$, since both $n_n$ and $n_q$
grow as $(p+1)^3$. It serves every element without a specialized kernel: hexahedra of order 3
and higher, and other element geometries. On a GPU it uses the hardware poorly, for three
reasons:

- one thread per element gives few threads;
- each thread has a large working set, so registers run short;
- neighbouring threads read tangents $36 \cdot 8 \cdot n_q$ bytes apart, so the reads do not
  coalesce.

The two specialized kernels below avoid this.

### 6.4 Sum factorization for hexahedra

The shape functions of a hexahedron are products of 1D Lagrange polynomials $\ell$, and its
quadrature points form a tensor grid:

$$
N_a(\boldsymbol\xi) = \ell_{a_0}(\xi_0)\,\ell_{a_1}(\xi_1)\,\ell_{a_2}(\xi_2),
\qquad \boldsymbol\xi_q = (\hat\xi_{q_0}, \hat\xi_{q_1}, \hat\xi_{q_2}),
\tag{6.2}
$$

with multi-indices $a = (a_0, a_1, a_2)$, $q = (q_0, q_1, q_2)$ and
$a_i, q_i \in \{0, \dots, n_1 - 1\}$, where $n_1 = p + 1$ is the number of nodes and of points
per direction. Let $\phi_{q_i a_i} = \ell_{a_i}(\hat\xi_{q_i})$ and
$\phi'_{q_i a_i} = \ell'_{a_i}(\hat\xi_{q_i})$ be the 1D tables of values and derivatives. Step
1 at all points of the element then factors into three nested 1D contractions
[3, 4, 5, 19, 20]. For
the derivative in direction 0,

$$
\hat L_{c0}(q) = \sum_{a_2} \phi_{q_2 a_2} \sum_{a_1} \phi_{q_1 a_1} \sum_{a_0}
\phi'_{q_0 a_0}\, u^e_{a c},
\tag{6.3}
$$

and likewise for directions 1 and 2 with the derivative table in position 1 or 2. Step 5 is
the transpose of step 1 and factors the same way, in reverse order. Each contraction costs
$\mathcal{O}(n_1^4)$ operations per element instead of the $\mathcal{O}(n_1^6)$ of the
nodes-times-points sum. Only five intermediate table combinations are needed: two after the
contraction in direction 0 ($\phi$ or $\phi'$), and three after the one in direction 1
($\phi\phi$, $\phi'\phi$, $\phi\phi'$).

At $p = 1$ and 2 the saving is modest: a factor of 1.2 and 2.3 in operations (Section 10).
On GPUs the kernel is designed mainly for its thread layout. The kernel covers orders 1 and 2, where
$n_q = (p+1)^3$, so there are as many points as nodes per direction. Each element gets an
$n_1 \times n_1$ tile of GPU threads, one per column $(q_0, q_1)$ of points, and each thread
walks its column in $q_2$. A thread block holds NBZ elements: 8 at $p = 1$, which makes 32
threads (one warp), and 7 at $p = 2$, which makes 63 threads (just under two warps). This is
the batching MFEM uses for its small 2D kernels.

![Sum factorization](partial_element_assembly_figures/fig2_sum_factorization.png)

*Figure 2. Sum factorization of step 1 for a quadratic hexahedron ($n_1 = 3$). Each stage
contracts one direction with the 1D tables $\phi$, $\phi'$ and keeps the other two indices.
After the third contraction the reference gradient is known at every point, steps 2 to 4 are
applied, and the transposed contractions return the result to the nodes.*

```text
// ApplyTangentPAHexKernel<n1, NBZ>: NBZ elements per thread block; thread (qx, qy) of an
// element owns the column of points (qx, qy, *). Nodes are in lexicographic order
// a = ax + n1 (ay + n1 az), mapped from MFEM's native order by the element's dof map.
shared Phi[n1][n1], dPhi[n1][n1]           // 1D tables phi, phi', loaded once per block
shared U[3][n1][n1][n1]                    // element input U[c][az][ay][ax]
shared T1[3][2][n1][n1][n1]                // after the direction-0 contraction
shared T2[3][3][n1][n1][n1]                // after the transposed direction-2 contraction
load U from the element input; sync
// direction 0:  T1[c][0 or 1][az][ay][qx] = sum_ax (Phi or dPhi)[qx][ax] * U[c][az][ay][ax]
sync
// direction 1, per column (qx, qy), in registers:
//   t2[c][PP | DP | PD][az] = sum_ay (Phi or dPhi)[qy][ay] * T1[c][..][az][ay][qx]
//   (PP: phi in x and y, DP: phi' in x, PD: phi' in y)
r2 = 0
for qz in 0..n1-1:
    // direction 2 gives the reference gradient at point (qx, qy, qz):
    Lhat[c][0] = sum_az Phi[qz][az]  * t2[c][DP][az]      // d/dxi_0
    Lhat[c][1] = sum_az Phi[qz][az]  * t2[c][PD][az]      // d/dxi_1
    Lhat[c][2] = sum_az dPhi[qz][az] * t2[c][PP][az]      // d/dxi_2
    steps 2-4 of Section 5.2 at the point -> reference stress Shat[k][c]
    // transposed direction 2, accumulated along the column:
    r2[c][0][az] += Phi[qz][az] * Shat[0][c];  r2[c][1][az] += Phi[qz][az] * Shat[1][c]
    r2[c][2][az] += dPhi[qz][az] * Shat[2][c]
T2[c][k][az][qy][qx] = r2[c][k][az]; sync
// transposed direction 1:
T1[c][1][az][ay][qx] = sum_qy Phi[qy][ay] * T2[c][0][az][qy][qx]
T1[c][0][az][ay][qx] = sum_qy (dPhi[qy][ay] * T2[c][1][az][qy][qx] + Phi[qy][ay] * T2[c][2][az][qy][qx])
sync
// transposed direction 0, added into the element output once per entry:
y_e(a, c) += sum_qx (dPhi[qx][ax] * T1[c][1][az][ay][qx] + Phi[qx][ax] * T1[c][0][az][ay][qx])
```

The six contractions cost $48 n_1^4$ multiply-adds per element, and the pointwise steps about
$120 n_1^3$. On the host the same code runs as ordinary loops over one element at a time. The
per-column arrays then hold all columns of the element, with the column index last, so that
the compiler vectorizes the pointwise step across columns.

### 6.5 Block-batched kernel for tetrahedra

Simplices have no tensor structure. `ApplyTangentPABatchedKernel` handles linear tetrahedra
($n_n = 4$, $n_q = 8$) and quadratic ones ($n_n = 10$, $n_q = 14$). It assigns one thread to
each quadrature point and batches several elements into a block: 16 linear tetrahedra make
128 threads, 8 quadratic ones 112.

```text
// ApplyTangentPABatchedKernel<n_n, n_q, NBZ>; element slot z of the block, 0 <= z < NBZ
shared dN[n_q][n_n][3]                    // reference shape derivatives, once per block
shared U[NBZ][3][n_n]                     // input of the block's elements
shared Shat_s[NBZ][n_q][3][3]             // reference stress of every point
load dN (slot 0) and U[z] (threads of slot z, one entry each); sync
thread (point q, slot z):
    steps 1-4 of Section 5.2 at point q -> Shat_s[z][q]
sync
thread (node a, slot z):                  // step 5 gathered by node, not scattered by point
    yv[c] = sum_q sum_k dN[q][a][k] * Shat_s[z][q][k][c]
    element output(a, c) += yv[c]         // one write per entry
```

Step 5 is reorganized from "each point adds to every node" to "each node sums over all
points". Every output entry is then written exactly once, without atomics.

### 6.6 Folding the restriction into the kernel on the host

On the host without OpenMP, the hexahedral and tetrahedral kernels can read their input
straight from the L-vector through the gather map of $\mathbf{R}$, and add their output
straight into the L-vector. This computes
$\mathbf{R}^{\mathsf T}\operatorname{blockdiag}_e(\mathbf{K}^e)\mathbf{R}\,\mathbf{u}_\mathrm{L}$
in one pass and removes the two E-vectors. Because the elements run in order, every entry of
the result receives its element contributions in the same order as the separate scatter, and
the result is bitwise identical. On GPUs the elements do not run in order, and MFEM's separate
gather is faster than one inside the kernel, so the E-vector path is kept there.

## 7. Element assembly

### 7.1 Assembling the element matrices

EA stores $\mathbf{K}^e$ for every element, $9 n_n^2$ values each, as the element-by-element
methods do [16, 17, 18], built on the device as in [24, 25]. It uses (5.5), one $3 \times 3$
block at a time:

```text
// AssembleTangentEAChunks<CHUNK>: one thread per (element e, test node a, chunk of trial nodes)
for (e, a, chunk) in parallel:
    blocks[CHUNK][3][3] = 0                          // kept in registers
    for q in 0..n_q-1:
        (adj, detJ) = Adjugate3D(J[e][q])
        g_a = scaled shape gradient of node a        // g_a[l] = sum_k dN[a][k] adj[k][l]
        M   = TestNodeTangent(C[e][q], g_a, omega_q / detJ)   // 3x6: once per test node and point
        for b in chunk:
            g_b = scaled shape gradient of node b
            AddTangentBlock(M, g_b, blocks[b])       // blocks[b][c][d] += sum_l M[c][nu(d,l)] g_b[l]
    for b in chunk, c, d:
        ea_data(b + n_n d, a + n_n c, e) += blocks[b][c][d]      // each entry written once
```

A chunk of trial nodes shares the test node's $\mathbf{M}^{(a)}$. Larger chunks repeat that
work less often but need more registers per thread. On GPUs a chunk holds 9 trial nodes. On
the host it holds 27, all the nodes of a quadratic hexahedron.

MFEM's element kernels read the matrix as `ea_data(trial, test, element)`, with the trial
index fastest. Storing $\mathbf{K}^e$ that way makes MFEM apply $\mathbf{K}$ rather than
$\mathbf{K}^{\mathsf T}$, which matters because the tangent is not symmetric.

### 7.2 Applying the element matrices

MFEM applies $\operatorname{blockdiag}_e(\mathbf{K}^e)$ together with $\mathbf{R}$ and
$\mathbf{R}^{\mathsf T}$ in one of three ways:

1. **Node-block matrix** (option `ea_node_blocks`, Section 7.3), when enabled.
2. **Fused gather.** For moderately sized elements, each element's input entries are gathered
   from the L-vector inside the batched matrix-vector product, so there is no input E-vector.
   On the host the products are also added straight into the result in element order, so
   there is no output E-vector either.
3. **Batched product.** Otherwise: $\mathbf{R}$, a batched product over all element matrices,
   then $\mathbf{R}^{\mathsf T}$.

Paths 2 and 3 are forms of the local matrix approach, which Markall et al. [33] compared with
global assembly on CPUs and GPUs. Each path is deterministic. The three agree with each other
to rounding, not bit for bit.
The size limits and backends of each path are listed in Appendix B.

### 7.3 Node-block matrix

Summing the element matrices gives a rank-local sparse matrix $\mathbf{A}$ whose nonzeros come
in $3 \times 3$ blocks, one per pair of local nodes $(I, I')$ that share an element:

$$
\mathbf{A}_{II'} = \sum_{e \,\ni\, I, I'} \mathbf{K}^e_{\lambda(e,I)\,\lambda(e,I')},
\tag{7.1}
$$

where $\lambda(e, I)$ is the element node of local node $I$ in element $e$, and
$\mathbf{K}^e_{ab}$ is the block of test node $a$ and trial node $b$.

The construction combines three published ideas:

- **Gather lists.** Element matrices are summed through precomputed per-block gather lists,
  without atomics or coloring. This is a form of the assembly by nonzero entries from element
  data in global memory of Cecka, Lew and Darve [24, Section 4.2], who keep one list per
  scalar nonzero. PETSc's on-device COO assembly
  likewise avoids data races and atomics by preparing the insertion pattern in advance [39].
- **Node-blocked storage.** Multi-component operators are stored as dense node blocks, as in
  the block AIJ (BAIJ) format of PETSc [34]. Gropp, Kaushik, Keyes and Smith showed that this
  structural blocking reduces the index loads and the memory bandwidth required by the sparse
  product [41, 35]. It is register blocking in the sense of Im, Yelick and Vuduc [36]. Only the
  matrix is blocked here: ExaConstit's vectors are ordered by nodes, not interlaced by
  component as in [35].
- **Blocked sliced ELLPACK.** On GPUs, block rows are stored in sliced ELLPACK order with
  explicit dense blocks, as in BELLPACK [37], with the slicing of [6, 38].

**Assembly.** The block structure, and for each block the list of element blocks that sum to
it, are built once on the host. In every Newton iteration `NodeBlockMatrix::Assemble` sums
each block over its list, in element order. It uses one thread per block entry and no atomics,
so the result is independent of thread scheduling.

**Storage.** The values are stored in sliced ELLPACK order [6, 7, 37, 38]:

- consecutive block rows are grouped in slices of $n_s$ rows;
- every row is padded to the longest row of its slice;
- a slice stores its blocks position by position: position 0 of all its rows, then position
  1, and so on.

With $n_s = 32$ on GPUs, consecutive threads (one per block row) read consecutive values. With
$n_s = 1$ on the host the format is block CSR.

![Sliced ELLPACK](partial_element_assembly_figures/fig3_sliced_ellpack.png)

*Figure 3. Sliced ELLPACK storage of the node-block matrix, drawn with $n_s = 4$ (32 on GPUs).
Left: block rows padded to the longest row of their slice. Right: the order of the block
positions of slice 0: position 0 of all its rows first, then position 1. Within one position,
entry $m$ of the blocks is stored contiguously across the rows of the slice, so the threads of
consecutive rows read consecutive values. Column indices are a separate array, one per
position.*

```text
// NodeBlockMatrix::Apply: y_L = A u_L, one thread per local node (block row) I
for I in parallel:
    acc = (0, 0, 0)
    for kk in 0..(padded length of the slice of I) - 1:
        Ip = column of block kk of row I;  if Ip < 0: continue  // padding
        acc += A_block(I, kk) * u_L[Ip]                          // 3x3 times 3-vector
    y_L[I] = acc
```

Each block is the sum of the contributions of all elements that share the two nodes and is
stored once. A Krylov iteration therefore reads fewer values than the element matrices hold
(Section 10), in a single pass without E-vectors. The element matrices remain allocated,
because the blocks are summed from them in every Newton iteration. The node-block matrix
therefore adds to the memory of EA instead of replacing it. It requires that no degree of
freedom is stored with reversed orientation in the gather map, which holds for the $H^1$
spaces used here.

## 8. Preconditioner data from the integrator

The Jacobi preconditioner needs $\operatorname{diag}\mathbf{K}$, and the block Jacobi
preconditioner needs the diagonal $3 \times 3$ node blocks $\mathbf{A}_{II}$ of (7.1).
Neither requires the full element matrices. For each element node $a$,
`AssembleTangentNodeBlocks` builds the diagonal block $\mathbf{K}^e_{aa}$ with (5.5), taking
$a$ as both the test and the trial node:

```text
// AssembleTangentNodeBlocks: one thread per (element e, node a)
for (e, a) in parallel:
    block[3][3] = 0
    for q:
        (adj, detJ) = Adjugate3D(J[e][q]);  g_a = scaled shape gradient of node a
        M = TestNodeTangent(C[e][q], g_a, omega_q / detJ)
        AddTangentBlock(M, g_a, block)
    for t in 0..nshifts-1, c in 0..2:
        out[t](a, c, e) += block[c][(c + t) mod 3]    // shifted diagonal t of the block
```

Shifted diagonal $t$ (an integer shift, not a time) holds the entries $(c, (c + t) \bmod 3)$ of each
block, i.e. one entry
per row. Each therefore has the layout of an E-vector, and the same $\mathbf{R}^{\mathsf T}$
and $\mathbf{P}^{\mathsf T}$ that sum the diagonal over elements and ranks also sum the full
blocks ($t = 0, 1, 2$). This works because, on conforming meshes, $\mathbf{P}$ only copies
values. The block Jacobi smoother inverts the summed blocks. It replaces the rows and columns
of constrained degrees of freedom by those of the identity.

Which kernel supplies the data:

- **Block Jacobi:** `AssembleTangentNodeBlocks` provides the blocks in both PA and EA mode.
- **Jacobi in PA mode:** the diagonal comes from the same kernel with one shift
  (`AssembleGradDiagonalPA`). This is the exact diagonal of the PA operator.
- **Jacobi in EA mode:** MFEM takes the diagonal from the stored element matrices or the
  node-block matrix.

## 9. The B-bar integrator

Plastic flow in crystals is isochoric. With low-order elements, the incompressibility it
imposes at every quadrature point locks the volumetric response. Selective and
mean-dilatation integration [12, 13] remove the locking. ExaConstit offers the B-bar
formulation of Hughes [14], which replaces the volumetric part of the strain rate at each
point by its element average. Let

$$
\frac{\partial \bar N_a}{\partial x_k} = \frac{1}{|\Omega^e|} \int_{\Omega^e}
\frac{\partial N_a}{\partial x_k}\, \mathrm{d}\Omega,
\qquad |\Omega^e| = \sum_q \omega_q \det\mathbf{J}_q,
\tag{9.1}
$$

be the element-averaged shape gradients, and
$\overline{\operatorname{tr}\mathbf{L}}[\mathbf{z}^e] = \sum_a z^e_{ak}\, \partial\bar N_a/\partial
x_k$ the averaged divergence of an element vector $\mathbf{z}^e$: the velocity $\mathbf{v}^e$
for the constitutive update, the Krylov vector $\mathbf{u}^e$ for the tangent action. The B-bar
velocity gradient is

$$
\bar{\mathbf{L}} = \mathbf{L} + \tfrac13 \big(\overline{\operatorname{tr}\mathbf{L}} -
\operatorname{tr}\mathbf{L}\big)\mathbf{1} .
\tag{9.2}
$$

Correspondingly, the B-bar strain matrix $\bar{\mathbf{B}}_q$ differs from $\mathbf{B}_q$ of
(4.6) in its normal rows. To each of the three normal components of column $(b, d)$ it adds

$$
h_{bd} = \tfrac13 \Big(\frac{\partial \bar N_b}{\partial x_d} - \frac{\partial N_b}{\partial
x_d}\Big)
\tag{9.3}
$$

(times $\det\mathbf{J}$ in the scaled kernels; `BBarShift` in the code). The test side is the
transpose. For the Voigt vector $\mathbf{s}$ of a symmetric tensor $\mathbf{S}$,

$$
\bar{\mathbf{B}}_q^{\mathsf T}\mathbf{s} = \mathbf{B}_q^{\mathsf T}\operatorname{dev}(\mathbf{s})
+ \tfrac13 \operatorname{tr}(\mathbf{S})\, \bar{\boldsymbol{\gamma}},
\qquad
\operatorname{dev}\mathbf{S} = \mathbf{S} - \tfrac13\operatorname{tr}(\mathbf{S})\,\mathbf{1},
\tag{9.4}
$$

where $\operatorname{dev}(\mathbf{s})$ is the Voigt vector of $\operatorname{dev}\mathbf{S}$, and
$\bar{\boldsymbol{\gamma}} \in \mathbb{R}^{3n_n}$ has the entries
$\bar\gamma_{(b,d)} = \partial\bar N_b/\partial x_d$ (unscaled, unlike $g_{bd}$). The
deviatoric part goes through the
point's gradients, the mean part through the averaged ones.

The B-bar versions of the operators follow:

- **Residual:** a separate single-pass kernel, one thread per (element, node), computes
  $f^e_{ac} = \sum_q \omega_q \det\mathbf{J}_q \big(\partial N_a/\partial x_j\,\sigma_{cj} +
  h_{ac}\operatorname{tr}\boldsymbol\sigma\big)$ directly from the stress. Its setup computes the
  averaged gradients (9.1).
- **PA tangent action:** step 2 replaces the trace of $\tilde{\mathbf{L}}$ by
  $\det\mathbf{J}\,\overline{\operatorname{tr}\mathbf{L}}$. After step 3, the trace of
  $\tilde{\mathbf{S}}$ is removed, and
  $y^e_{ac} \mathrel{+}= \det\mathbf{J}\,\tfrac13\operatorname{tr}(\tilde{\mathbf S})\,
  \partial\bar N_a/\partial x_c$ is added at each point.
- **EA and node blocks:** both scaled strains of (5.4) get the shift (9.3).
- **Material models:** ExaCMech models receive the same $\bar{\mathbf{L}}$, so the residual,
  the tangent and the constitutive update are consistent. UMATs instead receive an F-bar
  deformation gradient, for which $\bar{\mathbf{B}}^{\mathsf T}\mathbf{C}\bar{\mathbf{B}}$ is
  only an approximation of the linearization.

All tangent kernels take $\partial\bar N_a/\partial x_k$ as an optional input. The B-bar terms
are a compile-time option in the specialized kernels. For linear tetrahedra
$\partial N_a/\partial\mathbf{x}$ is constant in the element, so $h \equiv 0$ and B-bar
changes nothing.

## 10. Cost model

The tables count, per element:

- floating point operations, with a multiply-add counted as two;
- bytes of operator data read, in 8-byte doubles plus 4-byte indices.

The input and output vectors, which every method reads and writes, are counted separately at
the end. The node-block figures assume a structured mesh interior:

- **Hexahedra, $p = 1$:** a node couples to 27 nodes, and there are as many nodes as elements.
- **Hexahedra, $p = 2$:** an element owns 512 blocks.
- **Tetrahedra:** from a subdivision of cubes into six tetrahedra. At $p = 1$ each node couples
  to 15 nodes and there are six times as many elements as nodes. At $p = 2$ there are about 38
  blocks per element.

The node-block bytes exclude the padding of sliced ELLPACK. With $n_s = 32$ on GPUs a slice
pads to its longest row, and every padding position still costs a 4-byte column read. At
$p = 2$ the row lengths are 125, 75, 45 and 27 for vertex, edge, face and interior nodes.

**Application of $\mathbf{K}$** (once per Krylov iteration):

| Element | $n_n$ | $n_q$ | PA general (flop) | PA specialized (flop) | EA (flop) | Node blocks (flop) | PA data (B) | EA data (B) | Node-block data (B) |
|---|---|---|---|---|---|---|---|---|---|
| Hexahedron, $p = 1$ | 8 | 8 | 4,200 | 3,500 (sum factorization) | 1,150 | 490 | 2,880 | 4,610 | 2,050 |
| Hexahedron, $p = 2$ | 27 | 27 | 32,700 | 14,300 (sum factorization) | 13,100 | 9,200 | 9,720 | 52,500 | 38,900 |
| Tetrahedron, $p = 1$ | 4 | 8 | 3,100 | 3,100 (batched) | 290 | 45 | 2,880 | 1,150 | 190 |
| Tetrahedron, $p = 2$ | 10 | 14 | 8,400 | 8,400 (batched) | 1,800 | ≈ 690 | 5,040 | 7,200 | ≈ 2,910 |

How the figures are computed:

- **PA data:** $8 \cdot (36 + 9) \cdot n_q$ bytes, the tangent and the Jacobian at every point.
- **EA data:** $8 \cdot (3 n_n)^2$ bytes.
- **Node blocks:** 76 bytes and 18 flop per block (nine values, one column index).
- **For comparison, FULL:** a scalar CSR matrix needs about $3 \cdot 81 \cdot 12 \approx
  2{,}900$ bytes per element at $p = 1$ and $512 \cdot 9 \cdot 12 \approx 55{,}000$ bytes per
  element at $p = 2$.

**Setup** (once per Newton iteration, for EA and the node blocks):

| Element | EA matrices, host (flop) | EA matrices, GPU (flop) |
|---|---|---|
| Hexahedron, $p = 1$ | 47,000 | 47,000 |
| Hexahedron, $p = 2$ | 1,530,000 | 1,760,000 |
| Tetrahedron, $p = 1$ | 14,000 | 14,000 |
| Tetrahedron, $p = 2$ | 123,000 | 145,000 |

The setup count is $n_n n_q \big[n_\mathrm{ch}(63\ \text{MA} + 30\ \text{flop}) + 36\,n_n\ \text{MA}\big]$,
with $n_\mathrm{ch} = \lceil n_n/\mathrm{CHUNK}\rceil$ chunks per test node. Its parts are:

- the adjugate (about 30 flop);
- $\mathbf{g}_a$ and $\mathbf{M}^{(a)}$ per chunk and point (63 multiply-adds);
- $\mathbf{g}_b$ and the block per trial node (36 multiply-adds).

Summing the node blocks then reads every element matrix once more. PA has no setup beyond
copying the Jacobians.

What the tables imply:

- **Arithmetic intensity.** EA and the node-block matrix do 2 flop per 8-byte value, i.e.
  0.25 flop per byte of operator data. PA does 1.1 to 1.7 flop per byte with the specialized
  kernels. Both figures are below the FP64 machine balance of current data-centre GPUs and
  CPUs, which is of order 5 to 15 flop per byte. All three methods are therefore limited by
  memory bandwidth on such hardware, and the one that reads the fewest bytes per application
  is fastest. PA becomes limited by arithmetic only on processors with reduced FP64
  throughput, whose balance is near or below 1 flop per byte.
- **Linear hexahedra.** The node-block matrix reads the least per application: 2.05 kB,
  against 2.88 kB plus at least 0.77 kB of E-vector traffic for PA. It also computes the
  least. Its price is the setup, which reads and writes about 15 kB per element: the tangent
  and Jacobians, the element matrices written and read back, and the blocks. Its 47 kflop
  (about 3 flop per byte) keep it bandwidth-limited, so the setup costs about as much as four
  PA applications. Each
  node-block application saves about 1.6 kB against PA, so the setup is recovered after about
  ten Krylov iterations. The element matrices are also kept in memory in addition to the
  blocks.
- **Quadratic hexahedra.** PA reads 4 to 5 times less operator data per application than EA
  or the node blocks. Under the bandwidth model EA is therefore slower in every Krylov
  iteration and never recovers its setup of 1.5 to 1.8 Mflop per element. PA also needs much
  less memory. It is the method of choice, and EA runs out of memory first as the mesh grows.
- **Tetrahedra.** For linear tetrahedra, EA (1.15 kB) and above all the node-block matrix
  (0.19 kB) read far less than PA (2.88 kB); the setup (about 5 kB per element) is recovered
  within a few applications. For quadratic tetrahedra EA reads more than PA (7.2 against
  5.0 kB), while the node-block matrix still reads less (about 2.9 kB).
- **Vector traffic.** The E-vector paths also move at least $4 \cdot 24 n_n$ bytes per element
  per application: the gather, the kernel input and output, and the scatter. Zeroing the
  output and its read-modify-write add more. For linear hexahedra that is at least 768 B, a
  quarter of PA's operator data. The node-block matrix and the host paths that fold
  $\mathbf{R}$ into the kernel (Sections 6.6 and 7.2) avoid it entirely. The GPU fused EA
  path avoids only the input half.
- **Material state.** Every level also keeps the material state at every point: the history
  variables at the start and end of the step, the stress and the tangent. For crystal
  plasticity this usually exceeds the operator data of PA. EA's memory is its element matrices
  in addition to PA's data, not instead of it.

## 11. Verification

`test/test_integrators.cpp` compares every kernel with the element-by-element integrators
`AssembleElementVector` and `AssembleElementGrad`, which build the residual and $\mathbf{K}^e$
with MFEM's dense matrix routines. The tangent quadrature function is filled with random,
nonsymmetric 6 × 6 matrices, so a missing or wrong transpose cannot go unnoticed, and the
stress with random values. The mesh nodes are moved off a uniform grid, so the hexahedra are
not parallelepipeds and their Jacobians vary within each element. After the first round of
checks the mesh is moved again and the checks are repeated with the same integrator, as
happens between time steps; stale Jacobians would fail this.

The test covers:

- hexahedra and tetrahedra of orders 1 and 2, standard and B-bar (the quadratic tetrahedra are
  curved);
- the residual;
- the tangent action and its transpose, through E-vectors and through the restricted host
  path;
- the diagonal and the node blocks;
- the EA element matrices and the node-block matrix;
- the CPU and, in GPU builds, the GPU backend.

The required agreement is a relative $10^{-12}$ (maximum difference over the maximum entry),
and $10^{-13}$ between the node-block matrix and the element-wise EA gradient. The restricted
host path must agree bit for bit with the E-vector path.

The reference integrators share the strain-matrix and Voigt conventions of the kernels, so the
test cannot detect an error common to both. Those conventions are fixed by Section 3.4 and by
the material model interfaces. A finite-difference check of $\mathbf{K}$ against the residual
would test them independently and would also measure the size of the geometric terms of
Section 3.3. It is
not part of the test suite yet. `test/test_block_jacobi.cpp` tests the block Jacobi smoother
built from the node blocks.

## 12. Choosing an assembly level

The cost model of Section 10 suggests:

- **PA** for quadratic hexahedra, and whenever memory is the limit: it stores the least and
  needs no setup.
- **EA with `ea_node_blocks = true`** for linear hexahedra and for tetrahedra of order 1 and
  2. It reads the least data per Krylov iteration. The price is the assembly once per Newton
  iteration and the memory of the element matrices. The assembly pays off when a linear solve
  takes more than about ten iterations for linear hexahedra and quadratic tetrahedra, or a few
  for linear tetrahedra.
- **FULL** (a hypre matrix) when a preconditioner that needs the assembled matrix is wanted:
  algebraic multigrid, ILU, l1 Gauss-Seidel or Chebyshev. The matrix holds about as many
  bytes as PA's data at $p = 1$ and several times more at $p = 2$, and its assembly is more
  expensive than EA's. A better preconditioner can still reduce the total time by reducing
  the number of iterations.

Every level applies the same operator (3.4). The choice changes the cost and the memory, not
the result beyond rounding. Measurements on the target hardware should confirm the choice.

## 13. Conclusions

ExaConstit's tangent stiffness is the material part of the linearization of the updated
Lagrangian weak form. Three facts make it cheap to apply without a global matrix:

- the minor symmetries of the tangent reduce its action to six strain components and a 6 × 6
  matrix;
- the adjugate of the Jacobian collects all inverse-Jacobian factors into one division per
  point;
- the element matrix splits into $3 \times 3$ node blocks built from a per-test-node
  contraction.

On these, partial assembly builds a sum-factorized hexahedral kernel and a batched simplex
kernel, and element assembly builds a chunked element matrix assembly and a deterministic
node-block sparse matrix. The same pointwise steps also provide the transpose, the B-bar
variant, and the diagonal and node blocks for preconditioning. The kernels are verified
against element-by-element reference integrators on distorted and curved meshes.

The cost model predicts that on data-centre GPUs and CPUs all variants are limited by memory
bandwidth. The best choice is then the one that reads the least data: the node-block matrix
for linear elements and quadratic tetrahedra, and partial assembly for quadratic hexahedra.
A finite-difference verification of the tangent is a natural
next step.

## References

1. R. Anderson, J. Andrej, A. Barker, J. Bramwell, J.-S. Camier, J. Cerveny, V. Dobrev,
   Y. Dudouit, A. Fisher, Tz. Kolev, W. Pazner, M. Stowell, V. Tomov, I. Akkerman, J. Dahm,
   D. Medina, S. Zampini, "MFEM: A modular finite element methods library", *Computers &
   Mathematics with Applications* 81 (2021) 42–74, doi:10.1016/j.camwa.2020.06.009.
2. A. Abdelfattah, V. Barra, N. Beams, R. Bleile, J. Brown, J.-S. Camier, R. Carson,
   N. Chalmers, V. Dobrev, Y. Dudouit, P. Fischer, A. Karakus, S. Kerkemeier, T. Kolev,
   Y.-H. Lan, E. Merzari, M. Min, M. Phillips, T. Rathnayake, R. Rieben, T. Stitt,
   A. Tomboulides, S. Tomov, V. Tomov, A. Vargas, T. Warburton, K. Weiss, "GPU algorithms for
   efficient exascale discretizations", *Parallel Computing* 108 (2021) 102841,
   doi:10.1016/j.parco.2021.102841.
3. S. A. Orszag, "Spectral methods for problems in complex geometries", *Journal of
   Computational Physics* 37 (1980) 70–92, doi:10.1016/0021-9991(80)90005-4.
4. M. O. Deville, P. F. Fischer, E. H. Mund, *High-Order Methods for Incompressible Fluid
   Flow*, Cambridge University Press (2002), doi:10.1017/CBO9780511546792.
5. M. Kronbichler, K. Kormann, "A generic interface for parallel cell-based finite element
   operator application", *Computers & Fluids* 63 (2012) 135–147,
   doi:10.1016/j.compfluid.2012.04.012.
6. A. Monakov, A. Lokhmotov, A. Avetisyan, "Automatically tuning sparse matrix-vector
   multiplication for GPU architectures", in *High Performance Embedded Architectures and
   Compilers (HiPEAC 2010)*, Lecture Notes in Computer Science 5952, Springer (2010) 111–125,
   doi:10.1007/978-3-642-11515-8_10.
7. N. Bell, M. Garland, "Implementing sparse matrix-vector multiplication on
   throughput-oriented processors", in *Proceedings of the Conference on High Performance
   Computing Networking, Storage and Analysis (SC '09)*, ACM (2009) 1–11,
   doi:10.1145/1654059.1654078.
8. D. Davydov, J.-P. Pelteret, D. Arndt, M. Kronbichler, P. Steinmann, "A matrix-free approach
   for finite-strain hyperelastic problems using geometric multigrid", *International Journal
   for Numerical Methods in Engineering* 121 (2020) 2874–2895, doi:10.1002/nme.6336.
9. J. C. Simo, R. L. Taylor, "Consistent tangent operators for rate-independent
   elastoplasticity", *Computer Methods in Applied Mechanics and Engineering* 48 (1985)
   101–118, doi:10.1016/0045-7825(85)90070-2.
10. J. Nocedal, S. J. Wright, *Numerical Optimization*, 2nd ed., Springer (2006),
    doi:10.1007/978-0-387-40065-5.
11. Y. Saad, *Iterative Methods for Sparse Linear Systems*, 2nd ed., SIAM (2003),
    doi:10.1137/1.9780898718003.
12. J. C. Nagtegaal, D. M. Parks, J. R. Rice, "On numerically accurate finite element solutions
    in the fully plastic range", *Computer Methods in Applied Mechanics and Engineering* 4
    (1974) 153–177, doi:10.1016/0045-7825(74)90032-2.
13. J. C. Simo, R. L. Taylor, K. S. Pister, "Variational and projection methods for the volume
    constraint in finite deformation elasto-plasticity", *Computer Methods in Applied
    Mechanics and Engineering* 51 (1985) 177–208, doi:10.1016/0045-7825(85)90033-7.
14. T. J. R. Hughes, "Generalization of selective integration procedures to anisotropic and
    nonlinear media", *International Journal for Numerical Methods in Engineering* 15 (1980)
    1413–1418, doi:10.1002/nme.1620150914.
15. I. Fried, "More on gradient iterative methods in finite-element analysis", *AIAA Journal* 7
    (1969) 565–567, doi:10.2514/3.5166.
16. T. J. R. Hughes, I. Levit, J. Winget, "An element-by-element solution algorithm for problems
    of structural and solid mechanics", *Computer Methods in Applied Mechanics and Engineering*
    36 (1983) 241–254, doi:10.1016/0045-7825(83)90115-9.
17. J. M. Winget, T. J. R. Hughes, "Solution algorithms for nonlinear transient heat conduction
    analysis employing element-by-element iterative strategies", *Computer Methods in Applied
    Mechanics and Engineering* 52 (1985) 711–815, doi:10.1016/0045-7825(85)90015-5.
18. G. F. Carey, B.-N. Jiang, "Element-by-element linear and nonlinear solution schemes",
    *Communications in Applied Numerical Methods* 2 (1986) 145–153, doi:10.1002/cnm.1630020205.
19. A. T. Patera, "A spectral element method for fluid dynamics: laminar flow in a channel
    expansion", *Journal of Computational Physics* 54 (1984) 468–488,
    doi:10.1016/0021-9991(84)90128-1.
20. J. M. Melenk, K. Gerdes, C. Schwab, "Fully discrete hp-finite elements: fast quadrature",
    *Computer Methods in Applied Mechanics and Engineering* 190 (2001) 4339–4364,
    doi:10.1016/S0045-7825(00)00322-4.
21. P. E. J. Vos, S. J. Sherwin, R. M. Kirby, "From h to p efficiently: implementing finite and
    spectral/hp element methods to achieve optimal performance for low- and high-order
    discretisations", *Journal of Computational Physics* 229 (2010) 5161–5181,
    doi:10.1016/j.jcp.2010.03.031.
22. J. Brown, "Efficient nonlinear solvers for nodal high-order finite elements in 3D", *Journal
    of Scientific Computing* 45 (2010) 48–63, doi:10.1007/s10915-010-9396-8.
23. M. Kronbichler, K. Kormann, "Fast matrix-free evaluation of discontinuous Galerkin finite
    element operators", *ACM Transactions on Mathematical Software* 45 (2019) 1–40,
    doi:10.1145/3325864.
24. C. Cecka, A. J. Lew, E. Darve, "Assembly of finite element methods on graphics processors",
    *International Journal for Numerical Methods in Engineering* 85 (2011) 640–669,
    doi:10.1002/nme.2989.
25. M. G. Knepley, A. R. Terrel, "Finite element integration on GPUs", *ACM Transactions on
    Mathematical Software* 39 (2013) 1–13, doi:10.1145/2427023.2427027.
26. J. Brown, A. Abdelfattah, V. Barra, N. Beams, J.-S. Camier, V. Dobrev, Y. Dudouit,
    L. Ghaffari, T. Kolev, D. Medina, W. Pazner, T. Ratnayaka, J. Thompson, S. Tomov, "libCEED:
    Fast algebra for high-order element-based discretizations", *Journal of Open Source Software*
    6 (2021) 2945, doi:10.21105/joss.02945.
27. M. Ortiz, P. M. Pinsky, R. L. Taylor, "Unconditionally stable element-by-element algorithms
    for dynamic problems", *Computer Methods in Applied Mechanics and Engineering* 36 (1983)
    223–239, doi:10.1016/0045-7825(83)90114-7.
28. T. J. R. Hughes, R. M. Ferencz, J. O. Hallquist, "Large-scale vectorized implicit
    calculations in solid mechanics on a Cray X-MP/48 utilizing EBE preconditioned conjugate
    gradients", *Computer Methods in Applied Mechanics and Engineering* 61 (1987) 215–248,
    doi:10.1016/0045-7825(87)90005-3.
29. A. Klöckner, T. Warburton, J. Bridge, J. S. Hesthaven, "Nodal discontinuous Galerkin methods
    on graphics processors", *Journal of Computational Physics* 228 (2009) 7863–7882,
    doi:10.1016/j.jcp.2009.06.041.
30. K. Świrydowicz, N. Chalmers, A. Karakus, T. Warburton, "Acceleration of tensor-product
    operations for high-order finite element methods", *International Journal of High
    Performance Computing Applications* 33 (2019) 735–757, doi:10.1177/1094342018816368.
31. A. K. Gupta, B. Mohraz, "A method of computing numerically integrated stiffness matrices",
    *International Journal for Numerical Methods in Engineering* 5 (1972) 83–89,
    doi:10.1002/nme.1620050108.
32. A. K. Gupta, "Efficient numerical integration of element stiffness matrices",
    *International Journal for Numerical Methods in Engineering* 19 (1983) 1410–1413,
    doi:10.1002/nme.1620190910.
33. G. R. Markall, A. Slemmer, D. A. Ham, P. H. J. Kelly, C. D. Cantwell, S. J. Sherwin, "Finite
    element assembly strategies on multi-core and many-core architectures", *International
    Journal for Numerical Methods in Fluids* 71 (2013) 80–97, doi:10.1002/fld.3648.
34. S. Balay, W. D. Gropp, L. C. McInnes, B. F. Smith, "Efficient management of parallelism in
    object-oriented numerical software libraries", in *Modern Software Tools for Scientific
    Computing*, Birkhäuser (1997) 163–202, doi:10.1007/978-1-4612-1986-6_8.
35. W. D. Gropp, D. K. Kaushik, D. E. Keyes, B. F. Smith, "Performance modeling and tuning of an
    unstructured mesh CFD application", in *Proceedings of the ACM/IEEE SC 2000 Conference*
    (2000) 34, doi:10.1109/SC.2000.10059.
36. E.-J. Im, K. Yelick, R. Vuduc, "Sparsity: optimization framework for sparse matrix
    kernels", *International Journal of High Performance Computing Applications* 18 (2004)
    135–158, doi:10.1177/1094342004041296.
37. J. W. Choi, A. Singh, R. W. Vuduc, "Model-driven autotuning of sparse matrix-vector
    multiply on GPUs", in *Proceedings of the 15th ACM SIGPLAN Symposium on Principles and
    Practice of Parallel Programming (PPoPP '10)* (2010) 115–126, doi:10.1145/1693453.1693471.
38. M. Kreutzer, G. Hager, G. Wellein, H. Fehske, A. R. Bishop, "A unified sparse matrix data
    format for efficient general sparse matrix-vector multiplication on modern processors with
    wide SIMD units", *SIAM Journal on Scientific Computing* 36 (2014) C401–C423,
    doi:10.1137/130930352.
39. R. T. Mills, M. F. Adams, S. Balay, J. Brown, J. Faibussowitsch, T. Isaac, M. G. Knepley,
    T. Munson, H. Suh, S. Zampini, H. Zhang, J. Zhang, "PETSc/TAO developments for GPU-based
    early exascale systems", *International Journal of High Performance Computing
    Applications* 39 (2025) 306–325, doi:10.1177/10943420241303710, arXiv:2406.08646.
40. J. Brown, V. Barra, N. Beams, L. Ghaffari, M. Knepley, W. Moses, R. Shakeri, K. Stengel,
    J. L. Thompson, J. Zhang, "Performance portable solid mechanics via matrix-free
    $p$-multigrid", arXiv:2204.01722 (2022), doi:10.48550/arXiv.2204.01722.
41. W. D. Gropp, D. K. Kaushik, D. E. Keyes, B. F. Smith, "Towards realistic performance bounds
    for implicit CFD codes", in *Parallel Computational Fluid Dynamics 1999*, Elsevier (2000)
    241–248, doi:10.1016/B978-044482851-4.50030-X.

## Appendix A: data layouts

All arrays are column major (first index fastest). The kernels access them through RAJA views
(`ColumnMajorView`) and `mfem::Reshape`.

| Array | Layout | Contents |
|---|---|---|
| `grad` | $(n_n, 3, n_q)$ | $\partial N_a/\partial\xi_k$ at each point |
| `jacobian` | $(3, 3, n_q, n_e)$ | $J_{jk}$ |
| `tangent_stiffness` | $(6, 6, n_q, n_e)$ | $C_{\alpha\beta}$ at offset $\alpha + 6\beta$ |
| `cauchy_stress_end` | $(6, n_q, n_e)$ | $\boldsymbol\sigma$ in Voigt order $xx, yy, zz, yz, xz, xy$ |
| `dmat` (residual PA) | $(3, 3, n_q, n_e)$ | $\hat\sigma_{mc}$ of Eq. (6.1) |
| E-vectors | $(n_n, 3, n_e)$ | $u^e_{ac}$ |
| `ea_data` | $(3n_n, 3n_n, n_e)$ | $K^e_{ac,\,bd}$ at index $(b + n_n d,\ a + n_n c,\ e)$: trial index fastest |
| Node blocks of the preconditioner | $(n_n, 3, n_e, 3)$ | shifted diagonal $t$: $K^e_{ac,\,a((c+t) \bmod 3)}$ |
| Element-averaged gradients (B-bar) | $(n_n, 3, n_e)$ | $\partial\bar N_a/\partial x_k$ |

UMAT tangents arrive in Abaqus order ($xx, yy, zz, xy, xz, yz$) and are reordered to the
Voigt order above.

## Appendix B: where the code lives

| File | Contents |
|---|---|
| `src/fem_operators/mechanics_integrators_kernels.hpp` | Pointwise helpers of Sections 5 and 9 (`ReferenceGradient`, `VoigtTangentAction`, `TestNodeTangent`, `BBarShift`, ...) and the element input/output modes (`ElementIO`) |
| `src/fem_operators/mechanics_integrators_pa.cpp` | Residual PA, general and batched tangent kernels, the restricted host path (`MultGradPARestricted`), diagonal and node blocks |
| `src/fem_operators/mechanics_integrators_tensor.cpp`, `.hpp` | Sum factorization kernel for hexahedra |
| `src/fem_operators/mechanics_integrators_ea.cpp` | EA element matrix assembly |
| `src/fem_operators/mechanics_integrators.cpp` | Element-by-element reference integrators |
| `src/fem_operators/mechanics_operator.cpp` | Newton operator: residual, gradient, preconditioner setup |
| `src/fem_operators/mechanics_operator_ext.cpp` | Jacobi and block Jacobi smoothers |
| `src/utilities/mechanics_kernels.hpp` | `Adjugate3D`, velocity gradients, B-bar and F-bar averages |
| `src/models/mechanics_ecmech.cpp`, `mechanics_umat.cpp` | Tangent conversion of the two model interfaces (Section 3.2) |
| `src/utilities/kinematics_kernels.hpp` | `AbaqusTangentToExaConstit` (UMAT tangent conversion) |
| MFEM `fem/nonlinearform_ext.cpp` | EA application paths and `NodeBlockMatrix` |

Size limits and backends of the fused EA path in MFEM:

- on CUDA and HIP devices, with MFEM's native batched products (not MAGMA), for elements with
  at most 128 vector dofs: the input is gathered inside the product; the output still goes
  through an E-vector;
- on the host without OpenMP, for up to 384 vector dofs: the input is gathered and the output
  added into the result directly.
