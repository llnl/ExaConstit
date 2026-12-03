# Mortar Periodic Boundary Conditions for Velocity-Primal Updated-Lagrangian Computational Homogenization

## A Unified Theory Reference for ExaConstit

> **The theory document.** This is the single, self-contained mathematical
> reference for mortar-based periodic boundary conditions (PBC) as deployed in
> ExaConstit — LLNL's GPU-targeted finite-strain crystal-plasticity finite-element
> code (MFEM / RAJA / ExaCMech). It supersedes and unifies the separate design notes
> that preceded it; it is meant to stand alone, so that nothing outside it (and
> outside the published literature it cites) is needed to understand the
> formulation. How to use the periodic boundary conditions is in
> `doc/periodic_bcs.md`; the code map and the rules for changing the code are in
> `developers_guide.md` (Periodic Boundary Conditions) and in the doxygen of
> `src/periodic_bcs/`.
>
> **What this document covers.** The continuum homogenization problem and why
> periodicity is the right boundary condition for a heterogeneous body (§1, §4); the
> velocity-primal updated-Lagrangian backbone that distinguishes ExaConstit from the
> displacement-primal literature (§3); the two enforcement conventions and the choice
> between them (§5); the mortar variational form and the discrete constraint operator
> (§6); the dual-basis algebra in full, with the simplex unification and every
> explicit low-order basis verified term by term (§7); the higher-order obstruction,
> its sharp dimension-dependent statement, and the feasible/quasi-dual relaxations
> with explicit transformation matrices (§8); the low-order-refined (LOR) projection
> ExaConstit actually uses for higher order (§9); the hierarchical wirebasket
> structure and the crosspoint modifications that keep the system non-singular (§10);
> matching and non-matching face assembly including polygon clipping (§11);
> component-restricted and partially-periodic constraints (§12); the saddle-point
> system, its indefiniteness, its preconditioning, and the warm-start projection
> (§13); the augmented-Lagrangian reformulation and AMG-with-filtering, the
> performance path (§14); and the consistency diagnostics that certify correctness
> (§15). A worked example (§16), a summary (§17), and the bibliography (§18) close it.
>
> **Audience.** A reader with a standard nonlinear-finite-element background — weak
> forms, isoparametric elements, Newton linearization, parallel assembly — but no
> prior mortar, dual-basis, or RVE-homogenization exposure. Every specialized idea is
> built up from that footing, with the intermediate algebra shown rather than cited.
>
> **Citations.** All citations point to the published literature — papers, books, and
> software projects — listed in §18. Sources are given inline in author-year form at
> the point of use, e.g. (Wohlmuth 2000), and each major section closes with a
> *Sources* note collecting the primary references for that section's results. Apart
> from the user guide and the developer documentation named above, it refers to no
> other document; the theory is complete on its own.

---

## How to read this document

For orientation read §0 (symbols), §1 (why mortar PBC at all), §3 (the
velocity-primal updated-Lagrangian backbone — the conceptual core), and §15
(diagnostics). The dual-basis algebra (§7), the higher-order theory (§8–§9), the
crosspoint structure (§10), and the solver theory (§13–§14) are the technical heart
and reward sequential reading. §11–§12 (face assembly, component restriction) and
§16–§18 (worked example, summary, references) are reference material. Where the
development uses a short label for one of several alternatives — for instance the two
enforcement conventions or the four preconditioning paths — §0.2 tabulates every
such label in one place; each is also defined at first use.

---

# §0. Symbols, notation, and labels

## §0.1 Symbol glossary

This table is the reference for every symbol used below; it is placed first
deliberately. Kinematic and configuration conventions are also spelled out in prose
in §2.

### Configurations and kinematics

| Symbol | Meaning |
|---|---|
| $\Omega_0,\ \Omega^{(n)}$ | Reference (undeformed) and current (deformed, load step $n$) configurations of the RVE. $\Omega_0$ is an axis-aligned box $[0,L]^3$ in the Day-1 scope. |
| $\partial\Omega_0$ | Boundary of the reference cell. |
| $X,\ x$ | Reference and current position; the motion is $x=\varphi(X,t)$. |
| $u$ | Displacement, $u=x-X$. |
| $v$ | Spatial velocity, $v=\dot x$; **ExaConstit's primal unknown.** |
| $F$ | Microscopic deformation gradient, $F=\partial x/\partial X=I+\partial u/\partial X$. |
| $L$ | Microscopic spatial velocity gradient, $L=\dot FF^{-1}=\partial v/\partial x$. |
| $J$ | Jacobian determinant $\det F$ (a face-element Jacobian where context makes that clear). |
| $N$ | Outward unit normal on $\partial\Omega_0$. |
| $F_{\text{rel}}^{(n)}$ | Relative deformation gradient over a step, $\partial x^{(n+1)}/\partial x^{(n)}$. |

### Macroscopic (homogenized) quantities — overbarred

| Symbol | Meaning |
|---|---|
| $\bar F,\ \bar F^{(n)}$ | Macroscopic deformation gradient; the step-$n$ value computed **exactly** from the known macroscopic state (not integrated; §3.1). |
| $\bar L,\ \bar L^{(n)}$ | Macroscopic (affine) spatial velocity gradient, $\bar L=\dot{\bar F}\bar F^{-1}$; the user-supplied loading rate. |
| $\dot{\bar F}$ | Macroscopic deformation-gradient rate, $\dot{\bar F}=\bar L\bar F$ (used only in §15 diagnostics). |
| $\bar P$ | Macroscopic first Piola–Kirchhoff stress. |
| $\langle a\rangle$ | Reference-cell volume average, $\langle a\rangle=\lvert\Omega_0\rvert^{-1}\int_{\Omega_0}a\,dV$. |

### Fields and the additive split

| Symbol | Meaning |
|---|---|
| $u_{\text{lin}}$ | Affine (macroscopic) displacement, $u_{\text{lin}}(X)=(\bar F-I)X$. |
| $\tilde u$ | Periodic fluctuation displacement, $\tilde u=u-u_{\text{lin}}$. |
| $v_{\text{lin}}$ | Affine velocity, $v_{\text{lin}}(x)=\bar L(x-x_0)$. |
| $\tilde v$ | Fluctuation velocity, $\tilde v=v-v_{\text{lin}}$. |
| $x_0$ | Origin of the affine field (default: mesh minimum corner). |

### Mortar geometry and the constraint

| Symbol | Meaning |
|---|---|
| $\Gamma^-,\ \Gamma^+$ | Nonmortar ("$-$", "B") and mortar ("$+$", "A") sides of a periodic face pair. Multiplier rows live on $\Gamma^-$. |
| $\Gamma_0,\ \Gamma^{(n)}$ | A face pair integrated on the reference vs current configuration. |
| $\Pi$ | Periodic map $\Gamma^-\to\Gamma^+$; a translation by $L\hat e_k$ for an axis-aligned box. |
| $(X^+,X^-)$ | A homologous reference pair, $X^+=X^-+L\hat e_k$. |
| $N_j,\ N_j^\pm$ | FE shape functions; $\pm$ denotes the trace on $\Gamma^\pm$. |
| $M_i,\ \mu_i$ | Dual (biorthogonal) multiplier basis functions on $\Gamma^-$ (also written $\Phi_i$ at higher order). |
| $\Lambda,\ \Lambda_h$ | Continuous and discrete Lagrange-multiplier spaces. |
| $\lambda$ | Lagrange multipliers, one per constraint row; physically the periodic-traction reactions on $\Gamma^-$. |
| $[w]$ | Periodic jump operator, $[w]=w\circ\Pi-w\rvert_{\Gamma^-}$. |
| $D$ | Nonmortar mass matrix, $D_{ij}=\int_{\Gamma^-}\mu_iN_j^-\,d\Gamma$; diagonal for the dual basis. |
| $A^m$ | Mortar coupling matrix, $A^m_{ik}=\int_{\Gamma^-}\mu_i(N_k^+\!\circ\Pi)\,d\Gamma$. |
| $C$ | Assembled constraint operator, $C=[-D\mid A^m\mid 0]$; rows = multipliers, cols = TDOFs. |
| $g,\ g^{(n)}$ | Constraint right-hand side; zero in the fluctuation-primal convention, nonzero in total-primal. |
| $P_{\text{proj}}=D^{-1}A^m$ | The discrete mortar projection operator (constant- and linear-reproducing). |

### Dual-basis construction

| Symbol | Meaning |
|---|---|
| $E$ | A single nonmortar face/edge element (integration domain for the dual basis). |
| $\lvert E\rvert,\ \lvert T\rvert$ | Measure of an element / simplex (length, area, or volume). |
| $\lambda_i$ | Barycentric coordinates on a simplex (the $P_1$ shapes there). |
| $d$ | Spatial dimension of the face/volume element ($d=1$ line, $2$ triangle/quad, $3$ tet). |
| $n_{\text{loc}}$ | Number of local shape functions on $E$. |
| $M^{FE}$ | Element FE mass matrix, $M^{FE}_{kj}=\int_E N_kN_j\,dE$. |
| $s$ | Lumped shape-integral vector, $s_j=\int_E N_j\,dE$. Its sign governs dual-basis existence. |
| $A$ | Dual-coefficient matrix, $M_i=\sum_jA_{ij}N_j$, with $A=\mathrm{diag}(s)(M^{FE})^{-1}$. |
| $T_e,\ \tilde A_e$ | Popp basis-transformation matrix and the resulting feasible-dual coefficient matrix. |
| $\mathbf 1$ | The all-ones vector (length $n_{\text{loc}}$). |

### Solver algebra

| Symbol | Meaning |
|---|---|
| $K,\ K^{(n)}$ | Tangent-stiffness operator (linear-elastic or consistent crystal-plasticity tangent). |
| $K_e,\ K_{\text{full}}$ | Corner-eliminated and full (un-eliminated) stiffness; the distinction matters for RHS construction (§5.3, §13.4). |
| $K_\gamma$ | Augmented stiffness: $K+\gamma C^TC$ in §14.1; ExaConstit uses the weighted $K_e+\gamma C_e^T\hat S^{-1}C_e$ (§14.2). |
| $\hat S,\ \hat S_\gamma$ | Dual Schur complement $CK^{-1}C^T$ and its augmented form; in the code $\hat S$ is the diagonal approximation $\mathrm{diag}(C_e\,\mathrm{diag}(K_e)^{-1}C_e^T)$. |
| $\mathcal N,\ R,\ j(r)$ | Condensation (§14.7): the non-mortar DOFs that carry a multiplier (one per constraint row: the row's own node and component), all other velocity DOFs, and the non-mortar DOF of row $r$. |
| $E_{\mathcal N},\ C_{\mathcal N},\ L$ | Injection of the rows into their non-mortar DOFs; the non-mortar columns of $C_e$, $C_{\mathcal N}=-D_{\mathcal N}(I-L)$ with $L$ nilpotent. |
| $Y,\ Q,\ Z,\ \Pi_R$ | $Y=C_{\mathcal N}^{-1}C_R$, $Q=E_{\mathcal N}C_{\mathcal N}^{-1}$, the null-space basis $Z=\Pi_R-E_{\mathcal N}Y$ ($C_eZ=0$), and the identity on the kept DOFs. |
| $B_n,\ G_{mn},\ V_s,\ P_s,\ R_s$ | Node blocks of $K_e$; the per-component weights of node $m$ on node $n$; the block-Jacobi weights; the component shift $c\to c+s$ and its row pairing (§14.7). |
| $\gamma$ | Augmentation parameter. |
| $r_K,\ r_\lambda$ | Equilibrium and constraint residuals. |
| $P,\ P^{-1}$ | Preconditioner and its applied inverse. |
| $\beta$ | Bulk-AMG quality constant in the AMGF condition-number bound $2(\beta+3)$. |
| $\rho$ | AMG asymptotic convergence factor per V-cycle. |
| TDOF | True degree of freedom — uniquely-owned global unknown after parallel partitioning. |
| LDOF | Local degree of freedom — includes shared/ghost copies. |
| $\mathrm{vdim}$ | Vector dimension of the FE space (3 for 3D displacement/velocity). |

### Recurring scalars, diagnostics, and discrete objects

| Symbol | Meaning |
|---|---|
| $p$ | Polynomial order of the primal FE space. |
| $h$ | Mesh size. |
| $\eta_{\text{HM}}$ | Hill–Mandel power-balance residual — the primary constraint-correctness diagnostic (§15.2). |
| $s_{\text{corner}}^{P_2}$ | Lumped corner weight of a $P_2$ simplex, $=(2-d)/[(d+1)(d+2)]\,\lvert T\rvert$ (§8.3). |
| patch test | Homogeneous RVE under uniform loading must give zero fluctuation to machine precision. |
| wirebasket | Union of the RVE box edges; the middle level of the corner/edge/face hierarchy (§10). |
| crosspoint | A point where a face meets an edge or corner; where the dual basis is modified (§10). |
| LOR | Low-order refinement — order-1 multiplier on a uniformly refined boundary submesh (§9). |
| $T_h,\ T_{h/p}$ | A mesh at size $h$ and its $p$-fold uniform refinement. |
| $R$ | The surface projector $V_h^{\text{parent}}\to V_h^{\text{submesh}}$ (a permutation; §9.5). |

## §0.2 Labels for alternatives, in one place

Several places in the theory present a small menu of alternatives and refer to them
by a short label. Every label is defined at first use in the body; this table
collects them so no reference is ever orphaned.

### Enforcement conventions (§5)

| Label | Descriptive name | Primal unknown | Essential condition | Constraint RHS |
|---|---|---|---|---|
| Method A | uniform-traction (Lopes variant A) | displacement | — | traction-type |
| Method B | uniform-traction dual (Lopes variant B) | displacement | — | traction-type |
| **Method C** | **fluctuation-primal** | fluctuation $\tilde u$ / $\tilde v$ | $\tilde u_c=0$ | homogeneous, $C\tilde u=0$ |
| **Method D** | **total-primal** (ExaConstit's choice) | total $u$ / $v$ | $u_c=(\bar F-I)X_c$ | nonzero, $Cv=g^{(n)}$ |

Methods A and B are the uniform-traction family from Lopes et al. (2021), listed for
completeness; ExaConstit uses periodic (not uniform-traction) conditions, so the
relevant pair is C versus D, and the choice is D (§5.2).

### Mortar integration-domain choice (§3.4)

| Label | Domain of integration | Matrix entries | Used by ExaConstit? |
|---|---|---|---|
| **Choice A** | reference faces $\Gamma_0$ | constant in time, exact biorthogonality on axis-aligned faces | **Yes** |
| Choice B | current faces $\Gamma^{(n)}$ | recomputed each step; needs rebiorthogonalization | No (documented fallback for non-axis-aligned RVEs) |

### Higher-order dual strategies (§8–§9)

| Label | Strategy | Status in ExaConstit |
|---|---|---|
| strict dual | closed-form biorthogonal dual where the lumped diagonal is positive | used for $p=1$ |
| feasible dual | biorthogonal on a Popp-transformed basis (§8.5) | not implemented |
| quasi-dual | relaxed dimension, $\dim M_h<\dim W_h$ (§8.4) | not implemented |
| **LOR** | order-$p$ dual on the LOR boundary (§9.7): multipliers in the LOR space, biorthogonal to the order-$p$ shapes | **used for $p\ge2$** (box-edge rows stay LOR linear) |

### p/1 LOR stabilization remedies (§9.3)

| Label | Remedy | Default? |
|---|---|---|
| R1 | Belgacem crosspoint modification | yes, per order-$p$ element (§9.7) |
| R2 | $p/(p-2)$ multiplier pairing | no (suboptimal, locking-prone) |
| R3 | Barbosa–Hughes residual stabilization | not implemented |

### Preconditioning / solver paths (§14.3)

| Label | Approach | Priority |
|---|---|---|
| Path A | AMG-with-filtering on $K$ | `preconditioner = "AMGF"` with `periodic_augmentation = 0` |
| Path B | AMGF on the dual Schur complement | documented alternative |
| Path C | block upper-triangular preconditioner | implemented: the GMRES form of §14.2 |
| Path D | augmented (weighted, §14.2) + AMGF on $K_\gamma$ | available, not recommended (slower and larger than Path E at every size measured) |
| **Path E** | condensation of the non-mortar velocities, any Krylov solver on an SPD system (§14.7) | **default** |

### The transfer-argument chain (§3.6)

The labels L1–L7 in §3.6 are the seven links of the reasoning chain that justifies
reusing displacement-primal mortar machinery in the velocity-primal UL setting; they
are stated and defined in full in §3.6 and are not used elsewhere. (They are distinct
from the LOR-stability remedies R1–R3 above.)

---

# §1. Why mortar PBC, and why for a *heterogeneous* body

The reason ExaConstit needs mortar periodic boundary conditions is specific and
physical: **polycrystalline microstructures are heterogeneous, and the meshes that
resolve them do not — and should not be forced to — match across opposite faces of
the representative volume element (RVE).** The case rests entirely on single-RVE
microscale physics; it is *not* an FE² macro–micro coupling argument. ExaConstit may
be driven by a macroscopic loading schedule, but everything in this section stands
on the heterogeneity of the body and the non-conformity of its mesh. This is worth
stating up front because the mortar method is often introduced through its original
domain-decomposition motivation (gluing independently-meshed subdomains), and the
homogenization motivation is genuinely different and stronger.

## §1.1 What periodicity is supposed to do, and the alternatives

Computational homogenization replaces a microscopically heterogeneous material with
an effective one whose constitutive response is obtained by solving a boundary-value
problem on an RVE and reading back volume averages (Hill 1963; Miehe 2003; Geers,
Kouznetsova & Brekelmans 2010). At a macroscopic material point the macro solver
supplies a deformation measure — for ExaConstit the macroscopic velocity gradient
$\bar L$ (equivalently the rate $\dot{\bar F}$) — and expects back the volume-averaged
stress $\bar P=\langle P\rangle$ and the consistent tangent $\langle\partial
P/\partial F\rangle$.

The macroscopic deformation can be imposed on the RVE in three classical ways, and
it is worth laying out all three because the case for periodicity is partly a case
*against* the other two:

- **Affine / Taylor / linear-displacement (Dirichlet) conditions.** Prescribe
  $u=(\bar F-I)X$ on the entire boundary $\partial\Omega_0$. This is the simplest to
  implement (a pure Dirichlet condition) and it satisfies the average theorem
  trivially. But it forces the boundary to deform affinely, suppressing the
  fluctuation there entirely. The boundary layer is artificially stiff, and the
  homogenized stiffness is an *upper bound* on the true effective stiffness (the
  Voigt-like end of the bracketing). For a heterogeneous RVE the over-stiffening can
  be severe, and it converges to the true response only as the RVE size grows much
  larger than the correlation length of the microstructure.

- **Uniform-traction (Neumann) conditions.** Prescribe $t=\bar PN$ on
  $\partial\Omega_0$. This frees the boundary completely and gives a *lower bound* on
  the effective stiffness (the Reuss-like end). It under-constrains the RVE — rigid
  modes must be removed separately — and, like the Dirichlet case, converges to the
  truth only for large RVEs. Lopes et al. (2021) develop an efficient mortar-style
  enforcement of uniform traction as well (their variants A and B; see the §0.2
  labels table), which is why the same paper is a reference for both the traction and
  periodic families; ExaConstit uses the periodic family.

- **Periodic conditions.** Prescribe $u(X^+)-u(X^-)=(\bar F-I)(X^+-X^-)$ on
  homologous boundary pairs, equivalently periodicity of the fluctuation
  $\tilde u=u-(\bar F-I)X$. Periodicity *brackets* the Dirichlet and Neumann
  estimates from between: for a given RVE size the periodic effective properties are
  closest to the bulk limit, and they converge fastest as the RVE grows (Miehe 2003;
  Geers, Kouznetsova & Brekelmans 2010). This is the standard recommendation across
  the homogenization literature and is ExaConstit's choice.

So far this comparison applies to any material, homogeneous or not. The geometric
complication that *forces* the mortar machinery — rather than allowing the simpler
node-coupling implementation of periodicity — is specific to heterogeneity, and it
arrives in two distinct ways.

## §1.2 First obstruction: the meshes do not match

A grain-resolved polycrystal RVE is meshed by a tool — Neper, gmsh, NETGEN, Tetgen —
that conforms elements to grain boundaries so that each grain is represented
faithfully. The grain morphology intersecting the $x=0$ face has no reason whatever
to mirror the morphology intersecting the $x=L$ face; the two surface meshes differ
in node positions, in element counts, and in connectivity. The classical
"node-coupled" implementation of periodicity — find each node on $\Gamma^-$, find its
homologous partner on $\Gamma^+$, and write one algebraic constraint
$u(X^-)=u(X^+)-(\bar F-I)(X^+-X^-)$ per pair — has no partners to find. There is no
node on $\Gamma^+$ at the periodic image of a given $\Gamma^-$ node.

The failure modes of node-coupling on a non-matching mesh are worth enumerating,
because the benign-looking one is the dangerous one:

1. **No partner found (loud failure).** If the matching tolerance is tight, many
   $\Gamma^-$ nodes have no $\Gamma^+$ partner and the setup aborts or silently drops
   their constraints — leaving the boundary partly unconstrained, which shows up as a
   gross violation of $\langle F\rangle=\bar F$.
2. **Wrong partner accepted (quiet failure).** If the tolerance is loosened to find
   partners, a $\Gamma^-$ node gets matched to a *nearby but wrong* $\Gamma^+$ node.
   The constraint is then subtly wrong — it couples points that are not periodic
   images — yet the system still assembles, still converges, and produces a wrong
   answer that can pass a cursory check. This is the failure that motivates a method
   which never needs node-to-node partners at all.
3. **Interpolated coupling (partial fix, new problems).** One can interpolate the
   $\Gamma^+$ field at each $\Gamma^-$ node's image, which removes the partner
   problem but introduces a one-sided (non-mortar/mortar) asymmetry, can violate the patch test if the
   interpolation is not constant-reproducing, and still imposes the coupling
   *pointwise*, which §1.3 argues is wrong for a heterogeneous body regardless of how
   the interpolation is done.

The mortar method was created precisely to couple non-matching meshes across an
interface, originally for spectral-element domain decomposition (Bernardi, Maday &
Patera 1994). It enforces the coupling *integrally* — testing the jump against a
multiplier space — rather than pointwise, so non-conformity is handled by quadrature
and projection rather than by a node-matching search. Reis & Pires (2014) brought
this idea to RVE periodicity directly, in their title's words "for the enforcement of
periodic boundary conditions on arbitrarily generated meshes," which is exactly the
non-matching grain-resolved case.

## §1.3 Second obstruction: pointwise coupling over-constrains a heterogeneous body

The subtler point — and the one most often missed — is that **even where the meshes
happen to match node-for-node, pointwise node-coupling is the wrong model for a
heterogeneous body.** This is not a statement about implementation convenience; it is
a statement about what periodicity should mean physically at the boundary of a
heterogeneous cell.

Strong pointwise identification of opposite-face displacements forces the fluctuation
field to agree node-for-node across the boundary: $\tilde u(X^-)=\tilde u(X^+)$ at
every homologous node. For a *homogeneous* body this over-constraint is harmless,
because the periodic fluctuation is smooth and slowly varying near the boundary
anyway, so demanding pointwise equality costs nothing. For a *heterogeneous* body the
fluctuation carries structure inherited from the microstructure right up to the
boundary: a stiff grain abutting the $\Gamma^-$ face pulls the local fluctuation one
way, while whatever grain happens to abut the homologous point on $\Gamma^+$ pulls it
another way. Demanding pointwise equality of two *different* near-boundary
microstructures over-constrains the problem — it forces a fictitious compatibility
between unrelated local fields. The consequence is an artificial boundary layer of
spurious traction, and that boundary layer pollutes precisely the volume-averaged
stress $\langle P\rangle$ that the homogenization exists to measure.

The physically correct statement is weaker: periodicity should hold *in a weak
(integral) sense*, tested against a finite-dimensional space of multipliers, so that
the boundary is free to accommodate the two distinct microstructures it actually
separates. To write this down we need one piece of notation. Let $\Pi$ denote the
**periodic map** that carries each point of the nonmortar face $\Gamma^-$ to its
homologous point on the mortar face $\Gamma^+$; for an axis-aligned box it is simply
the rigid translation by $L\hat e_k$ along the axis $\hat e_k$ joining the two faces,
so that $\Pi(X^-)=X^-+L\hat e_k=X^+$. The composition $\tilde u\circ\Pi$ is then the
ordinary "evaluate-at-the-other-face" operation: $(\tilde u\circ\Pi)(X^-)=\tilde
u(X^+)$ is the value of the fluctuation at the periodic image of $X^-$. With that,
the mortar method replaces the pointwise condition $\tilde u(X^-)=\tilde u(X^+)$ with
the integral (weak) condition
$$
\int_{\Gamma^-}\mu\cdot\big(\underbrace{\tilde u\circ\Pi-\tilde u\rvert_{\Gamma^-}}_{\text{periodicity gap on }\Gamma^-}\big)\,d\Gamma=0
\qquad\text{for all test functions }\mu\in\Lambda.
\tag{1.1}
$$
Reading the pieces: the quantity in parentheses is the **periodicity gap** — the
difference between the fluctuation at the mortar image and at the nonmortar point,
which the pointwise condition would force to zero everywhere. The symbol $\mu$ is a
vector-valued **test function** (a Lagrange multiplier, physically a surface traction
work-conjugate to the gap), drawn from a finite-dimensional **multiplier space**
$\Lambda$ living on the nonmortar face $\Gamma^-$. This is exactly the same move a
mechanics/FEM reader knows from imposing a constraint weakly in a mixed formulation:
instead of demanding the gap vanish at every point, we demand that its weighted
integral against every admissible test function vanish — i.e. the gap is required to
be $L^2$-orthogonal to $\Lambda$, not to vanish pointwise. (If $\Lambda$ were the
infinite-dimensional space of all $L^2$ functions, (1.1) would recover pointwise
periodicity; with a finite-dimensional $\Lambda$ it enforces periodicity only in the
projected sense, which is what frees the heterogeneous boundary.)

The richer $\Lambda$ is, the closer the weak condition approaches the pointwise one;
the choice of $\Lambda$ is therefore the methodological lever (developed in §6), and a
*dual* (biorthogonal) basis — defined and constructed in §7 — is the choice that
makes the constraint algebra sparse and locally invertible (Wohlmuth 2000), tractable
at production scale. The weak enforcement is not a relaxation of accuracy; it is the
*correct* enforcement for a heterogeneous cell, and it happens to also solve the
non-matching-mesh problem of §1.2 in the same stroke.

## §1.4 The lineage and ExaConstit's extension

The pieces assemble historically as follows. The mortar element method is due to
Bernardi, Maday & Patera (1994), as a non-overlapping domain-decomposition technique
with the multiplier taken in the trace space (the "standard" mortar method). The
dual-basis form — taking the multiplier in a space biorthogonal to the trace,
yielding a diagonal coupling matrix and a sparse Schur complement — is due to Wohlmuth
(2000, 2001). The application to RVE periodic homogenization is due to Reis & Pires
(2014), with the efficient unified treatment of both periodic and uniform-traction
conditions, and the four-variant enumeration this document's §5 draws on, due to
Lopes, Ferreira & Andrade Pires (2021). All of that work is *total-Lagrangian and
displacement-primal*: the unknown is displacement on a fixed reference mesh.

ExaConstit inherits that lineage and extends it, as §3 develops in full, to a
**velocity-primal updated-Lagrangian finite-strain crystal-plasticity** solver — a
combination not present in the prior literature, where the unknown is the spatial
velocity on a mesh that advances each step, and the constitutive response is per-grain
crystal plasticity (the UL kinematics following the standard treatments of Bonet &
Wood 2008 and Belytschko, Liu & Moran 2014). The central claim that makes the
extension sound — that the displacement-primal mortar construction transfers verbatim
because the constraint matrix is configuration-blind and primal-blind — is the subject
of §3.3 and §3.6.

## §1.5 What a correct implementation must achieve

The criteria below are the targets the rest of the document builds toward; they also
double as the acceptance tests an implementation must pass.

1. **Topology identification.** Identify the periodic face / edge / corner topology
   of the RVE boundary, sorting boundary entities into the corner/edge/face
   hierarchy (§10).
2. **Constraint assembly.** Build a constraint operator $C$ enforcing weak
   periodicity of the fluctuation, with correct treatment of the crosspoints where
   faces meet edges and corners (§10).
3. **Rigid-body control.** Pin enough modes to remove rigid-body translation always,
   and rotation wherever the active constraint set leaves it unconstrained (§12).
4. **Equilibrium embedding.** Embed the constraint into equilibrium as a
   Lagrange-multiplier saddle-point system (§13), solvable by an indefinite-aware
   Krylov method with an effective preconditioner (§14).
5. **Patch test.** Reproduce a uniform macroscopic state exactly: a homogeneous RVE
   under uniform macroscopic loading must produce zero fluctuation to machine
   precision.
6. **Consistency.** Reproduce $\langle F\rangle=\bar F$ to machine precision and pass
   the Hill–Mandel power-balance check $\eta_{\text{HM}}<10^{-10}$ (§15).

> **Sources.** Homogenization framing and the bracketing of effective properties:
> Hill (1963); Miehe (2003); Geers, Kouznetsova & Brekelmans (2010). Mortar lineage:
> Bernardi, Maday & Patera (1994); Wohlmuth (2000, 2001); Reis & Pires (2014); Lopes,
> Ferreira & Andrade Pires (2021). Updated-Lagrangian finite-strain kinematics for the
> bulk: Bonet & Wood (2008); Belytschko, Liu & Moran (2014).

---

# §2. Notation and kinematic conventions

The symbol glossary is §0.1; this section states the conventions in prose so the
derivations that follow read cleanly, and it fixes several sign and ordering
conventions whose violation is a recurring source of error.

## §2.1 Configurations and the motion

$\Omega_0\subset\mathbb R^3$ is the reference (undeformed) RVE, taken in the Day-1
scope as an axis-aligned box $[0,L]^3$; $\Omega^{(n)}$ is the current configuration at
load step $n$. The motion is $x=\varphi(X,t)$, the displacement $u=x-X$, and the
deformation gradient $F=\partial x/\partial X=I+\partial u/\partial X$. The spatial
velocity is $v=\dot x$ (material time derivative at fixed $X$), and the spatial
velocity gradient is $L=\dot FF^{-1}=\partial v/\partial x$. The reference and current
descriptions are related by $F$ throughout; quantities "per reference volume" (first
Piola–Kirchhoff stress $P$, reference volume averages) versus "per current volume"
(Cauchy stress $\sigma$, spatial gradients) are distinguished where it matters, with
$P=J\sigma F^{-T}$ the standard Piola transform.

## §2.2 The additive split and the jump condition

The displacement decomposes as
$$
u(X)=\underbrace{(\bar F-I)X}_{u_{\text{lin}}(X)}+\tilde u(X),
$$
an affine macroscopic part $u_{\text{lin}}$ that reproduces $\bar F$ exactly
($\nabla_Xu_{\text{lin}}=\bar F-I$, a constant field) plus a fluctuation $\tilde u$
required to be $\Omega_0$-periodic. The choice of origin in $u_{\text{lin}}$ is a
convention: writing $u_{\text{lin}}=(\bar F-I)(X-X_0)$ shifts the field by a rigid
translation $(\bar F-I)X_0$, which is absorbed into the corner pinning; the default
$X_0=0$ (or the mesh minimum corner) is used unless noted, and getting $X_0$ wrong is
a documented setup trap. Periodicity of $\tilde u$ is equivalent to the jump condition
on the total displacement,
$$
u(X^+)-u(X^-)=(\bar F-I)(X^+-X^-),
\tag{2.1}
$$
for every homologous pair $(X^+,X^-)$ on opposite faces, related by the lattice
translation $X^+=X^-+L\hat e_k$ along axis $\hat e_k$. The fluctuation $\tilde u$ is
what the FE solver computes; discretizing its periodicity on non-matching meshes is
the entire task. Equation (2.1) is the displacement form; §3 derives the
velocity-primal spatial form ExaConstit actually enforces.

## §2.3 Mortar sides and the +/- convention

Each periodic face pair has a *nonmortar* side ($\Gamma^-$, sometimes labeled "B")
carrying the multiplier rows, and a *mortar* side ($\Gamma^+$, "A") supplying the
values fed into each constraint. The dual multiplier basis lives on $\Gamma^-$. A
caution that has caused real confusion across papers and code: the +/- *letter*
assignment is not universal. Some treatments, including notation followed in parts of
the ExaConstit prototype after Lopes et al. (2021), use "+" for the nonmortar
(multiplier-bearing) side; others use "-". The *words* nonmortar and mortar are
unambiguous and are what this document uses; wherever a symbol $\Gamma^\pm$ appears,
the controlling statement is "$\Gamma^-$ is the nonmortar side, where the multipliers
live." When reading any external source, verify which side carries the multiplier
before transcribing a sign.

## §2.4 TDOF, LDOF, and the operator view of K

A *true* degree of freedom (TDOF) is the uniquely-owned global unknown after parallel
partitioning; a *local* degree of freedom (LDOF) includes shared and ghost copies.
The constraint columns are indexed by TDOFs, and the multiplier rows by nonmortar
TDOFs (times active components). The tangent-stiffness $K$ is treated strictly as an
`mfem::Operator`: it is *applied* (matrix–vector products and a diagonal extraction),
never necessarily gathered into an explicit sparse matrix. This is not a stylistic
choice — it is what keeps the GPU-resident partial-assembly (PA) and element-assembly
(EA) paths available, since those forms never materialize a global sparse matrix. The
constraint operator $C$ is matrix-free in the same sense: it exposes a forward apply,
a transpose apply, and a weighted-row-square-sum (for the Schur diagonal, §13.2). A
fully-assembled `HypreParMatrix` form of $K$ is retained for debugging and for the
direct-solver subspace of §14, but the formulation never *requires* it.

## §2.5 Node ordering: byNODES vs byVDIM

ExaConstit's velocity space uses node-major ("byNODES") ordering: all $x$-components,
then all $y$, then all $z$. The constraint code supports both orderings: it maps a node
and a component to a true DOF through MFEM's `DofToVDof` and the space's ordering, never
through a hard-coded stride. (A hand-written stride is the classic trap: with the wrong
ordering it puts an $x$-constraint partly on $y$, and nothing fails.) The pairing and
assembly tests run both DOF orderings.

## §2.6 Steps versus iterations

Superscripts $(n)$, $(n{+}1)$ index load steps. "Step" without qualification means a
*load step* (one advance of the macroscopic state and the mesh); "iteration" means a
*Newton iteration* within a step; "Krylov iteration" is the inner linear solve. The
distinction matters for the warm-start discussion (§13.4), which operates between
steps, and for the inner-solver mode (§13.2), which operates within an iteration.

> **Sources.** Continuum kinematics and the Piola transform: Bonet & Wood (2008);
> Belytschko, Liu & Moran (2014). The dual-side multiplier convention: Wohlmuth
> (2000). The periodic split and jump condition in the homogenization context: Miehe
> (2003); Reis & Pires (2014); Lopes, Ferreira & Andrade Pires (2021).

---

# §3. The velocity-primal updated-Lagrangian backbone

Almost every published treatment of mortar PBC for homogenization is written in a
*total-Lagrangian, displacement-primal* setting: the unknown is the displacement $u$
on the fixed reference configuration $\Omega_0$, and periodicity is the
displacement-jump condition (2.1). ExaConstit is not that code. It is
**velocity-primal and updated-Lagrangian** (UL): the primal unknown is the spatial
velocity $v$ on the *current* configuration $\Omega^{(n)}$, and the mesh advances each
step. This section establishes — in full, with every step shown — why the
displacement-primal mortar machinery (the dual basis, the constraint matrix, the
saddle-point structure) transfers *verbatim* to that setting, the only change being
the right-hand side of the constraint. This is the conceptual core of the whole
scheme; the rest of the document is the apparatus that makes it work at scale.

A reader coming from a total-Lagrangian background may wonder why the distinction
matters at all. It matters because the constraint is a statement about the boundary
geometry, and in UL the boundary geometry *moves*. If the constraint had to be
re-derived or re-assembled on the deforming mesh every step, the method would be far
more expensive and far more fragile. The content of this section is that it does not:
the constraint is built once, on the reference faces, and reused unchanged for the
life of the simulation, even as the mesh deforms — and the argument for why that is
legitimate is precise and checkable.

## §3.1 ExaConstit's primal field and configuration discipline

ExaConstit solves quasi-static balance of linear momentum for the spatial velocity
field $v(x,t)=\dot x$ on the current configuration $\Omega^{(n)}$. A load step
advances the mesh by an explicit update of the nodal coordinates,
$$
x^{(n+1)}=x^{(n)}+v^{(n+1)}\,\Delta t,
$$
where $\Delta t$ is the step size and $v^{(n+1)}$ the converged velocity for the step.
The constitutive integrator (per-grain crystal plasticity) sees the **relative
deformation gradient** over the step,
$$
F_{\text{rel}}^{(n)}=\frac{\partial x^{(n+1)}}{\partial x^{(n)}},
$$
i.e. the gradient of the new configuration with respect to the configuration at the
start of the step (the standard UL kinematic object; Bonet & Wood 2008, §
finite-deformation update; Belytschko, Liu & Moran 2014). Macroscopic loading enters
through a prescribed macroscopic spatial velocity gradient $\bar L^{(n)}$ — the affine
rate of deformation the RVE is being driven at — which ExaConstit already supports for
non-periodic runs through its essential velocity-gradient boundary-condition path.

**The macroscopic deformation gradient is known exactly, not time-integrated.** This
is a point to state with care, because the natural-looking alternative is wrong.
ExaConstit retains the original (reference) mesh and knows the displacement field of
every node exactly at every step; the macroscopic deformation gradient
$\bar F^{(n)}$ is therefore *computed directly and exactly* from the known kinematics
at step $n$. It is **not** accumulated by a forward-Euler time-integration rule of the
form
$$
\bar F^{(n+1)}\overset{\text{(rejected)}}{=}\bar F^{(n)}+\bar L^{(n)}\bar F^{(n)}\,\Delta t .
$$
Using such an incremental update as the *state-advance mechanism* would let local
truncation error accumulate step over step in the very quantity that scales the
constraint right-hand side, and over a long load history that drift would corrupt the
imposed macroscopic state. Because the displacement is known exactly, there is no
reason to integrate; $\bar F^{(n)}$ is read off exactly. The continuous rate relation
behind that rejected update,
$$
\dot{\bar F}=\bar L\,\bar F,
\tag{3.1}
$$
is itself perfectly correct — it is the definition $\bar L=\dot{\bar F}\bar F^{-1}$
rearranged — and it *is* used in this document, but in exactly one place: the
consistency diagnostics of §15. There, $\bar F^{(n)}$ is the previous step's
**exact** deformation gradient and $\dot{\bar F}^{(n)}$ is formed from it and the
affine velocity gradient $\bar L^{(n)}$ via (3.1), so the diagnostic measures the true
power balance and no integration error is carried forward. The distinction — exact
$\bar F$ for the state, rate relation (3.1) only for diagnostics — is the corrected
treatment and is used consistently below.

**Reference discipline.** The discipline that makes everything else work is this:
*the constraint is formulated and assembled once on the reference faces $\Gamma_0$,
and never rebuilt as the mesh moves.* Here $\Gamma_0$ denotes a periodic face pair in
the reference configuration $\Omega_0$ (as opposed to $\Gamma^{(n)}$, the same pair
carried to the current configuration $\Omega^{(n)}$). The justification is §3.3–§3.4;
the operational realization — the boundary classifier caches the initial face geometry
and downstream code reads from that cache, never from the live mesh — is §3.5.

## §3.2 From displacement periodicity to the spatial velocity constraint

We now derive the constraint ExaConstit actually enforces, starting from the
displacement form (2.1) and differentiating in time. Every step is shown.

Begin with the displacement-form periodicity (2.1), valid at the converged
equilibrium of a step: for a homologous reference pair $(X^+,X^-)$ (recall
$X^+=X^-+L\hat e_k$, the two points being the same material point's periodic images
on opposite faces),
$$
u(X^+)-u(X^-)=(\bar F-I)(X^+-X^-).
$$
Take the material time derivative of both sides (the derivative following a fixed
material point, denoted $\dot{(\;)}$). The reference pair $(X^+,X^-)$ is fixed in time
— these are material points, not moving spatial locations — so the offset $X^+-X^-$ is
constant and the right-hand side differentiates to give only $\dot{\bar F}$:
$$
\dot u(X^+)-\dot u(X^-)=\dot{\bar F}\,(X^+-X^-).
\tag{3.2}
$$
The material time derivative of displacement at a material point *is* the spatial
velocity at that point's current location: $\dot u(X^\pm)=\dot{(x^\pm-X^\pm)}=\dot
x^\pm=v(x^\pm(t))$, since $X^\pm$ is constant in time. Here $x^\pm(t)$ is the current
position of the material point that sits at $X^\pm$ in the reference configuration.
Substituting,
$$
v(x^+)-v(x^-)=\dot{\bar F}\,(X^+-X^-).
\tag{3.3}
$$
This is already a usable velocity constraint, but it is awkward: the left side is in
current-configuration velocities while the right side carries a reference-configuration
offset $X^+-X^-$. To put it in fully spatial (current-configuration) form, we express
the reference offset in terms of the *current* offset of the homologous pair. Compute
that current offset using (2.1) at converged equilibrium:
$$
\begin{aligned}
x^+-x^-
&=\big(X^++u(X^+)\big)-\big(X^-+u(X^-)\big) && (\text{since }x=X+u)\\
&=(X^+-X^-)+\big[u(X^+)-u(X^-)\big] && (\text{regroup})\\
&=(X^+-X^-)+(\bar F-I)(X^+-X^-) && (\text{apply (2.1)})\\
&=\bar F\,(X^+-X^-). && (\text{combine }I+(\bar F-I)=\bar F)
\end{aligned}
\tag{3.4}
$$
So the current offset of a homologous pair is the reference offset mapped by the
macroscopic deformation gradient — a clean, exact relation at convergence. Inverting,
$X^+-X^-=\bar F^{-1}(x^+-x^-)$. Substitute this into (3.3) and use the definition
$\bar L=\dot{\bar F}\bar F^{-1}$ of the macroscopic velocity gradient:
$$
v(x^+)-v(x^-)=\dot{\bar F}\,(X^+-X^-)=\dot{\bar F}\,\bar F^{-1}(x^+-x^-)=\bar L\,(x^+-x^-).
$$
That is, the constraint ExaConstit enforces is
$$
\boxed{\,v(x^+)-v(x^-)=\bar L\,(x^+-x^-)\,.}
\tag{3.5}
$$
In words: across a periodic face pair, the *jump in spatial velocity* equals the
macroscopic velocity gradient $\bar L$ acting on the *current* offset between the two
homologous points. Both the velocities $v(x^\pm)$ and the positions $x^\pm$ are
current-configuration quantities, and $\bar L^{(n)}$ is the user-supplied loading
rate. This is the velocity-primal analogue of the displacement jump (2.1), and it is
the same form ExaConstit's existing essential velocity-gradient machinery already uses
for non-mortar loading — which is part of why the mortar constraint slots into the
existing solver cleanly.

Two remarks fix the precise status of (3.5):

- **It is exact at convergence, at any strain magnitude.** The one place the
  derivation used an approximation-free identity was step (3.4), which invoked the
  converged periodicity (2.1). Once a step has converged, (3.5) is an *exact* statement
  in current-configuration quantities, with no residual reference to $\bar F$. There is
  no small-strain assumption anywhere; the result holds for finite deformation.

- **Off-equilibrium it is only approximate, and that is handled deliberately.** During
  a non-converged Newton iteration the fluctuation is not yet periodic, so (2.1) does
  not hold exactly, so the current offset $x^+-x^-$ used in (3.4) is itself only
  approximate. If the discrete right-hand side were built from the *live* current
  offset each iteration, Newton would be chasing a target that moves with its own
  iterate, degrading convergence. The remedy (§3.4) is to build the right-hand side
  from the tracked macroscopic state alone — the exact $\bar F^{(n)}$ and the
  prescribed $\bar L^{(n)}$ — so it is fixed within a step and the iteration converges
  to (3.5) cleanly.

## §3.3 The constraint operator is configuration-blind and primal-blind

This subsection is the crux. It explains why the displacement-primal mortar
construction can be reused, without algebraic modification, inside a velocity-primal
UL solver. The argument has two halves, which we name and prove in turn.

**Half one: configuration-blindness.** The discrete mortar constraint matrix has
entries (derived in full in §6) of the form
$$
C^A_{ij}=\int_{\Gamma_0}M_i(X)\,N_j(X)\,d\Gamma_0,
\tag{3.6}
$$
a pure geometric integral over a *reference* face $\Gamma_0$ of a multiplier shape
function $M_i$ against a finite-element shape function $N_j$. (The coupling to the
mortar side, $A^m$, has the same character; §6.) The point to notice is what is
*absent* from (3.6): there is no displacement $u$, no velocity $v$, no stress, no
material state — no field variable of any kind. The integrand is built entirely from
shape functions evaluated on a fixed reference geometry. Therefore, once $\Gamma_0$ is
fixed at simulation start, the numbers $C^A_{ij}$ are determined once and for all. The
mesh advancing under updated Lagrangian — the nodes moving to $x^{(n)}$, $x^{(n+1)}$,
… — does not change $C^A_{ij}$, because the integral is taken over the reference face
$\Gamma_0$, not over the current face $\Gamma^{(n)}$. We say the matrix is
*configuration-blind*: it does not see the deformation. Build it once; store the
sparse operator; reuse it for the entire run.

**Half two: primal-blindness.** The matrix $C^A$ is a linear operator acting on a
vector of true degrees of freedom (TDOFs). A TDOF vector is just an array of nodal
coefficients; the matrix does not "know" what physical field those coefficients
represent. The same array slots could hold total displacement $u$, spatial velocity
$v$, a displacement increment $\Delta u$, or anything else defined on the same
finite-element space. The action
$$
[C^A w]_i=\sum_j C^A_{ij}\,w_j
$$
is pure linear algebra and is identical whatever $w$ stands for. Consequently the
*same* matrix $C^A$ that, fed a displacement vector, encodes the displacement-form
constraint $C^A u=g^{\text{TL}}$ in a total-Lagrangian framework will, fed a velocity
vector, encode the velocity-form constraint $C^A v=g^{(n)}$ in the updated-Lagrangian
framework — provided the right-hand side $g$ is set appropriately for the field being
constrained. We say the matrix is *primal-blind*: it is indifferent to which primal
field it acts on.

Putting the two halves together, the discrete velocity constraint is
$$
C^A v=g^{(n)},\qquad
g^{(n)}_i=\bar L^{(n)}\cdot\!\int_{\Gamma_0}M_i(X)\,\big(x^{+}(X)-x^{-}(X)\big)\,d\Gamma_0,
\tag{3.7}
$$
the *same* configuration-blind matrix $C^A$, paired with an updated-Lagrangian
right-hand side $g^{(n)}$ that carries the per-step macroscopic loading. (The
practical, Newton-robust way to form $g^{(n)}$ from the *reference* offset and the
tracked macroscopic state, rather than the live current offset, is §3.4.) Here $M_i$
is the $i$-th multiplier shape on $\Gamma^-$, and $x^\pm(X)$ are the current positions
of the homologous reference points — but note that in the robust form of §3.4 the
right-hand side is rewritten so that only reference quantities and the tracked
$(\bar F^{(n)},\bar L^{(n)})$ appear.

The recipe for ExaConstit follows immediately: (1) build $C^A$ once on the reference
faces $\Gamma_0$ — the faces are flat because $\Gamma_0$ is axis-aligned, and the
dual basis is built per face element from that element's own mass matrix (§7.1, (7.3)),
so biorthogonality (§7) holds exactly on every element, including quadrilaterals that
are not parallelograms; (2) apply $C^A$ to *velocity* TDOFs; (3) refresh the right-hand
side $g^{(n)}$ each step from the macroscopic state; (4) let the mesh advance under UL
— $C^A$ is untouched because it is configuration-blind. This is operationally identical
to what the displacement-primal homogenization papers (Reis & Pires 2014; Lopes,
Ferreira & Andrade Pires 2021) do, except that the TDOFs are interpreted as velocity
and the right-hand side is built in spatial-rate form. The *technique* is established;
its *application to a UL velocity-primal crystal-plasticity bulk* is the new
combination (§3.6).

## §3.4 Reference versus current integration; why reference integration is exact here

There are two defensible choices for the domain over which the discrete mortar weak
form is integrated. We label them as in §0.2 and weigh them in full, because the
choice is what licenses the configuration-blindness of §3.3.

**Choice A — reference integration.** Integrate the mortar form over the reference
faces $\Gamma_0$. The matrix entries are (3.6); they are constant in time.

**Choice B — current integration.** Integrate over the current faces $\Gamma^{(n)}$.
The matrix entries would then change every step, and the dual basis would have to be
re-biorthogonalized against the moving geometry every step.

Both choices converge to the same continuous constraint as the mesh is refined; this
is the standard a-priori convergence theory of the mortar method (Wohlmuth 2000;
Bernardi, Maday & Patera 1994). They are not equally practical. Choice A is correct
for ExaConstit for two reasons, one of cost and one of exactness.

The cost reason is immediate: Choice A assembles the constraint once for the whole
run; Choice B reassembles it every step. For a long crystal-plasticity load history
that is the difference between a one-time setup cost and a recurring per-step cost on
the boundary.

The exactness reason is more fundamental and is specific to the axis-aligned RVE. The
dual basis (§7) achieves its defining biorthogonality property — the property that
makes the nonmortar coupling matrix $D$ diagonal and the whole method tractable — when
it is integrated against the finite-element shapes on an element whose Jacobian (the
local stretch of the reference-to-physical map) is constant over the element, or when it
is built per element from that element's own mass matrix (7.3). On an axis-aligned
reference face every face element is flat and fixed in time. Triangles and parallelogram
quadrilaterals have a constant Jacobian, so for them one closed-form dual per element
type suffices; general flat quadrilaterals (unstructured or perturbed hexahedral meshes,
the refined sub-quadrilaterals of a perturbed order-2 mesh) do not, and ExaConstit
therefore computes the dual coefficients $A=\mathrm{diag}(s)(M^{FE})^{-1}$ per element
with the element's own Jacobian. This is a one-time setup cost, and Choice A keeps exact
biorthogonality. Choice B integrates on the deformed face $\Gamma^{(n)}$, whose face elements
are in general distorted non-uniformly by the deformation; the Jacobian is no longer
constant over an element, exact biorthogonality is lost, and one would be forced into
the more expensive *consistent biorthogonalization* of Lamichhane & Wohlmuth (2007),
which rebuilds the dual basis against the actual (distorted) geometry so that
biorthogonality holds on the true Jacobians. That consistent-biorthogonalization route
is exactly the documented fallback for a *non-axis-aligned* reference RVE (where even
$\Gamma_0$ has non-constant face Jacobians); but ExaConstit's Day-1 scope is
axis-aligned RVEs, where Choice A is both exact and free, so it is the default.

**The right-hand side, by contrast, must be current-configuration aware** — but in a
controlled way. The macroscopic loading is a spatial-rate quantity ($\bar L^{(n)}$),
so the right-hand side $g^{(n)}$ that drives the constraint genuinely changes each
step. The robust way to form it avoids the live boundary field entirely. Rewrite the
right-hand side using the reference offset and the tracked macroscopic state: from
(3.4) the current offset is $x^+-x^-=\bar F^{(n)}(X^+-X^-)$, so
$$
g^{(n)}_i=\bar L^{(n)}\!\int_{\Gamma_0}\!M_i\,(x^+-x^-)\,d\Gamma_0
        =\bar L^{(n)}\bar F^{(n)}\!\int_{\Gamma_0}\!M_i\,(X^+-X^-)\,d\Gamma_0
        =\dot{\bar F}^{(n)}\!\int_{\Gamma_0}\!M_i\,(X^+-X^-)\,d\Gamma_0,
\tag{3.8}
$$
where in the last step we used the rate relation $\dot{\bar F}^{(n)}=\bar L^{(n)}\bar
F^{(n)}$ (3.1) with the **exact** $\bar F^{(n)}$ of §3.1. The integral
$\int_{\Gamma_0}M_i(X^+-X^-)\,d\Gamma_0$ is a *reference geometric factor* — it depends
only on the fixed reference geometry and is precomputed once and cached. So $g^{(n)}$
is assembled each step as (cached reference factor) $\times$ (the current
$\dot{\bar F}^{(n)}$), with no dependence on the unconverged live boundary field. This
is what makes the right-hand side deterministic within a step and keeps Newton from
chasing a moving target (the off-equilibrium subtlety of §3.2). Building $g^{(n)}$ from
the *live* current offset instead would reintroduce that dependence and is a documented
pitfall.

## §3.5 The classifier as a reference-configuration cache

"Build $C$ on $\Gamma_0$" does not require carrying a second, separate reference mesh
alongside the moving one. Instead, the boundary classifier — the object that walks the
boundary at startup and sorts boundary entities into the corner / edge / face
hierarchy (§10) — caches the *initial* coordinates of each boundary face element at
construction time and never updates them. Every downstream consumer that needs face
geometry (the Jacobian computations, the per-quadrature-point loops that build $D$ and
$A^m$, the reference geometric factors for the right-hand side) reads from those
cached reference arrays, never from the live deforming mesh. In this sense the
classifier *is* the reference-face cache; the reference configuration persists as
cached data, not as a duplicate mesh.

What is frozen at construction: the sparsity pattern of $C$ (the periodic pair list,
the TDOF maps, the Wohlmuth crosspoint boundary tags of §10), the numerical values of
$C$ (the reference integrals (3.6)), the per-element dual-coefficient matrices (§7),
the non-conforming clipping topology if used (§11), and the per-row reference
geometric factors that feed the right-hand side (the integrals in (3.8)). What is
recomputed each step: the current $\bar L^{(n)}$ (from the loading schedule), the exact
$\bar F^{(n)}$ (§3.1), and the rate $\dot{\bar F}^{(n)}=\bar L^{(n)}\bar F^{(n)}$ that
scales the right-hand side. The memory cost of the cache is one small array of corner
coordinates per boundary face element — of order $n^2$ for an $n^3$-element RVE, i.e.
a surface-sized structure, negligible against the volume problem.

## §3.6 What is established, what is novel, and why the combination holds

It is worth stating plainly which ingredients are inherited from the literature and
which are new, because the novelty is precisely in the *combination*, and the argument
that the combination is sound is the load-bearing claim of this document.

**Established and reused.** (i) Reference-integrated mortar PBC with the Wohlmuth dual
basis for homogenization, from Reis & Pires (2014) and Lopes, Ferreira & Andrade Pires
(2021) — both total-Lagrangian and displacement-primal. (ii) The Wohlmuth dual basis
with corner/edge modifications (Wohlmuth 2000, 2001). (iii) Updated-Lagrangian
finite-strain crystal plasticity for the bulk equilibrium (Bonet & Wood 2008;
Belytschko, Liu & Moran 2014). (iv) The saddle-point embedding and its Krylov solution
(Benzi, Golub & Liesen 2005).

**Novel — the combination.** Applying reference-integration mortar PBC to a
*velocity-primal updated-Lagrangian crystal-plasticity* solver. To the best of a
literature search, no published work combines (a) mortar PBC, (b) a UL velocity-primal
bulk formulation, and (c) finite-strain crystal plasticity. The homogenization papers
that use mortar PBC are total-Lagrangian and displacement-primal (Reis & Pires 2014;
Lopes et al. 2021); the UL crystal-plasticity codes that exist typically enforce
periodicity by constrained-node (multi-point constraint) coupling or by spectral (FFT) methods, not
by mortar.
The specific new ingredients are the *primal-blind matrix-construction argument*
(§3.3, which is what lets the displacement-primal matrix be reused verbatim on
velocity TDOFs), the *classifier-as-reference-cache* realization (§3.5), and the use of
the *exactly-known* $\bar F^{(n)}$ to form the spatial-rate right-hand side (§3.1,
§3.4).

**Why it holds — the reasoning chain (L1–L7).** The argument is tight enough to lay
out as a chain of seven links, each independently checkable. These labels are local to
this subsection.

- **(L1)** The continuous velocity constraint (3.5) is well-defined on the current
  configuration regardless of which formulation the bulk uses — it is a statement
  about boundary velocities and positions only.
- **(L2)** The mortar weak form admits two integration-domain choices (reference,
  current; §3.4), and both produce convergent discrete approximations to the same
  continuous constraint (Wohlmuth 2000).
- **(L3)** Choice A (reference integration) preserves *exact* biorthogonality on
  axis-aligned RVE faces, because the reference face Jacobian is constant per element —
  the same property every reference-integrated RVE-PBC mortar treatment exploits.
- **(L4)** Under Choice A the matrix entries (3.6) are configuration-blind geometric
  integrals; the matrix is therefore built once and reused for the run's lifetime, no
  matter how the mesh advances.
- **(L5)** The operator action $C^A v$ on velocity TDOFs is pure linear algebra; the
  matrix is primal-blind, indifferent to whether its argument is $u$ or $v$. Hence the
  literature's matrix construction transfers verbatim to the velocity-primal setting.
- **(L6)** The right-hand side is refreshed per step from the current $\bar L^{(n)}$
  and the exact $\bar F^{(n)}$ via (3.8), giving the discrete velocity constraint
  $C^A v=g^{(n)}$.
- **(L7)** The resulting discrete approximation inherits the standard mortar
  convergence properties (Wohlmuth 2000; Bernardi, Maday & Patera 1994).

The places this argument could fail are exactly the assumptions it leans on, and each
has a known, bounded mitigation: severe element distortion that would invalidate the
reference-geometry caching (detected by the Hill–Mandel diagnostic, §15); a
non-axis-aligned RVE that breaks exact biorthogonality under reference integration
(handled by consistent biorthogonalization, Lamichhane & Wohlmuth 2007); an origin
offset $X_0\ne0$ in the affine field (a parser convention, §2.2); and the
off-equilibrium right-hand-side subtlety (handled by the reference-factor form (3.8)).
None undermines the chain.

> **Sources.** Updated-Lagrangian finite-strain kinematics and the relative
> deformation gradient: Bonet & Wood (2008); Belytschko, Liu & Moran (2014).
> Reference-integrated mortar PBC for homogenization, displacement-primal:
> Reis & Pires (2014); Lopes, Ferreira & Andrade Pires (2021). Dual-basis mortar and
> its convergence theory: Wohlmuth (2000, 2001); Bernardi, Maday & Patera (1994).
> Consistent biorthogonalization on distorted geometry: Lamichhane & Wohlmuth (2007).
> Saddle-point embedding: Benzi, Golub & Liesen (2005).

---

# §4. The continuum homogenization problem and the role of PBC

With the velocity-primal backbone established, we step back to the continuum problem
the constraint discretizes, so that the role of $C$ in the larger homogenization cycle
is unambiguous. This section is mostly framing; the one piece of mathematics it sets
up — the Hill–Mandel macrohomogeneity condition — is derived in full in §15, where it
doubles as the specification of the primary numerical diagnostic.

## §4.1 The homogenization cycle

At a single macroscopic material point, the macroscale solver and the RVE
boundary-value problem exchange information in a four-step cycle:

1. **Apply the macroscopic state.** The macro solver supplies a macroscopic
   deformation measure — for ExaConstit the macroscopic velocity gradient $\bar L$
   (equivalently the rate $\dot{\bar F}$) — and the RVE problem must be set up so that
   the volume-averaged microscopic deformation reproduces it. This is the step PBC
   implements.
2. **Solve micro-equilibrium.** Solve balance of momentum on the RVE under whatever
   constitutive law lives in it — here, per-grain finite-strain crystal plasticity,
   integrated by the constitutive kernel grain by grain.
3. **Read back homogenized stress.** Compute $\bar P=\langle P\rangle_{\Omega_0}$, the
   reference-volume average of the microscopic first Piola–Kirchhoff stress $P$. (§15.3
   gives an alternative, often cheaper, route via the Lagrange multipliers.)
4. **Read back the homogenized tangent.** Compute $\langle\partial P/\partial
   F\rangle$, the effective tangent modulus the macro Newton iteration needs. (This
   is a sensitivity of step 2's solution to the imposed state; its construction is an
   implementation concern beyond this theory document.)

Steps 1, 3, and 4 all touch the boundary constraint: step 1 *is* the constraint, and
steps 3–4 read quantities whose correctness depends on the constraint being right.
That is why the diagnostics of §15 are framed as checks on the constraint.

## §4.2 The average theorem and the three boundary-condition families

The legitimacy of step 1 rests on the **average theorem**: under suitable boundary
conditions, the volume average of the microscopic deformation gradient equals the
prescribed macroscopic one,
$$
\langle F\rangle_{\Omega_0}:=\frac{1}{\lvert\Omega_0\rvert}\int_{\Omega_0}F\,dV=\bar F .
$$
This holds for each of the three boundary-condition families introduced in §1.1 —
affine-displacement, uniform-traction, and periodic — and §15.1 proves it explicitly
for the periodic case (the proof is a divergence-theorem argument showing the
fluctuation contributes nothing to the average). The families differ not in whether
they satisfy the average theorem but in *how much boundary fluctuation they permit*,
which is what makes periodic conditions the accurate choice for a heterogeneous cell
(§1.1): affine suppresses the boundary fluctuation (over-stiff, upper bound),
uniform-traction frees it entirely (over-compliant, lower bound), and periodic permits
exactly the fluctuation a periodic medium would have (bracketed between, fastest
convergence in RVE size).

## §4.3 The Hill–Mandel macrohomogeneity condition

The deeper consistency requirement that ties the scales together is the **Hill–Mandel
macrohomogeneity condition** (Hill 1972; Mandel 1972), also called the
micro-macro energy/power equivalence. It states that the macroscopic stress *power*
must equal the volume average of the microscopic stress power:
$$
\bar P:\dot{\bar F}=\big\langle P:\dot F\big\rangle_{\Omega_0},
\tag{4.1}
$$
where the colon ":" denotes the double contraction $A:B=\sum_{ij}A_{ij}B_{ij}$ (the
work-conjugate pairing of a stress with a deformation-gradient rate, giving power per
unit reference volume), and $\langle\cdot\rangle_{\Omega_0}$ is again the reference
volume average. The left side is the macroscopic stress power computed from the
homogenized quantities; the right side is the average of the microscopic stress power
actually expended in the cell. Equation (4.1) demands they agree — that the
homogenization neither creates nor destroys energy at the scale transition.

For periodic boundary conditions, (4.1) holds *identically* once the constraint is
satisfied. The reason, made precise in §15.2, is that the difference between the two
sides reduces by the divergence theorem to a boundary integral pairing the boundary
traction against the boundary fluctuation; for periodic conditions the traction is
anti-periodic (equal and opposite on homologous points of opposite faces) while the
fluctuation is periodic (equal on those points), so their pairing cancels face by
face. The cancellation is not approximate — it is exact whenever the discrete
periodicity is exactly enforced — which is what makes the *residual* of (4.1) such a
sensitive probe: any error in the constraint leaves a nonzero residual. ExaConstit
monitors that residual, the Hill–Mandel number $\eta_{\text{HM}}$, every step (§15.2),
and it is the single most informative scalar diagnostic of constraint correctness.

The fluctuation field $\tilde u$ (or, in the velocity-primal setting, its rate) is the
unknown the FE solver computes; discretizing its periodicity on a non-matching
grain-resolved mesh — for the reasons §1 laid out — is the task the mortar method
performs, and §6 onward is the construction.

> **Sources.** Average theorem and the macrohomogeneity condition: Hill (1963, 1972);
> Mandel (1972). Bracketing of effective properties by BC family and convergence in
> RVE size: Miehe (2003); Geers, Kouznetsova & Brekelmans (2010). The periodic
> formulation in the homogenization context: Reis & Pires (2014); Lopes, Ferreira &
> Andrade Pires (2021).

---

# §5. Two enforcement conventions: fluctuation-primal and total-primal

There are two mathematically valid ways to assemble the mortar PBC system, and
confusing them is a classic source of silent error — the characteristic symptom is
$\langle F\rangle$ deviating from $\bar F$ by an order-one amount while the solver
otherwise looks healthy (it converges, residuals drop). The two conventions differ in
*which field is the primal unknown* and therefore in what the essential (Dirichlet)
condition and the constraint right-hand side look like. Lopes, Ferreira & Andrade
Pires (2021, §3.3) enumerate four variants, labeled A–D; variants A and B are the
uniform-traction family and B/A are not used here, so the relevant pair is C versus D
(see the §0.2 labels table). We name them by what they do rather than by letter,
because the letters carry no mnemonic.

## §5.1 The fluctuation-primal convention (Method C)

In the fluctuation-primal convention the primal unknown is the fluctuation itself —
$\tilde u$ in displacement language, or in the UL setting the fluctuation velocity
$\tilde v=v-v_{\text{lin}}$, where $v_{\text{lin}}(x)=\bar L(x-x_0)$ is the affine
velocity field (the macroscopic velocity gradient $\bar L$ acting on the position
relative to the origin $x_0$). The structure is:

- **Equilibrium** is solved for the fluctuation, with the affine part entering as a
  known offset (a body-force-like contribution on the right-hand side).
- **The essential condition** pins the fluctuation to zero at the chosen corner nodes:
  $\tilde u_c=0$ (the subscript $c$ denotes the constrained/essential corner DOFs).
- **The constraint** is *homogeneous*: $C\tilde u=0$ (or $C\tilde v=0$). The
  right-hand side $g$ is zero, because the affine part has been removed from the
  primal field, so what remains must be exactly periodic.

This convention is natural when the FE infrastructure treats the fluctuation as the
field directly — for example a hand-written assembly that takes the affine part as a
fixed contribution. It is awkward in a standard FE code that works on the *total*
field, because the affine part must be added back consistently everywhere downstream
and double-counting is easy to introduce. In ExaConstit specifically it would mean
carrying $\tilde v$ as the iterate while synthesizing the total velocity $v=\tilde
v+v_{\text{lin}}$ for every downstream consumer — the end-of-step coordinate update,
the constitutive integrator, and all post-processing expect the *total* velocity — so
it adds a synthesis step at every interface. ExaConstit retains it as a documented
fallback (§5.2 explains when it would be invoked), not the default.

## §5.2 The total-primal convention (Method D; ExaConstit's choice)

In the total-primal convention the primal unknown is the total field — $u$, or in UL
the total velocity $v$. The structure is:

- **Equilibrium** is solved for the total field directly. The internal-force /
  tangent closure $F_{\text{int}}(v)$, $K=\partial F_{\text{int}}/\partial v$ is a
  direct delegation to the mechanics operator, with no addition of an affine part
  inside it.
- **The essential condition** pins the corner nodes to their *affine* value:
  $u_c=(\bar F-I)X_c$, or in UL $v_c=\bar L^{(n)}x_c^{(n)}$ (the affine velocity at the
  corner's current position).
- **The constraint** carries a *nonzero* right-hand side: $Cv=g^{(n)}$ with $g^{(n)}$
  from (3.8). The right-hand side is nonzero precisely because the total field
  includes the affine part, which is not itself periodic — only the fluctuation is.

This is the convention ExaConstit uses, following Lopes, Ferreira & Andrade Pires
(2021, Remark 1), who apply the affine field to the whole domain as the first-stage
state. Four concrete reasons drive the choice:

1. **Primal-field compatibility.** ExaConstit's primal field is the total velocity;
   every downstream consumer expects the total velocity. Total-primal avoids
   maintaining and synthesizing a separate fluctuation iterate.
2. **Patch-test consistency.** The validated linear-elastic patch-test path uses the
   total-primal convention with the affine field as the initial iterate; keeping
   production on the same convention means the patch test exercises the same code
   path.
3. **Localized API surface.** Total-primal requires exactly one addition to the
   saddle-point machinery — the ability to install a nonzero constraint right-hand
   side $g$ — and the default ($g=0$) reproduces the homogeneous (fluctuation-primal)
   behavior, so existing zero-RHS tests do not regress.
4. **No closure complication.** Because the $K$ closure is a direct delegation, it
   never needs to know the per-step macroscopic state. The fluctuation-primal
   convention would force the closure to add $v_{\text{lin}}$ to its argument before
   delegating, coupling it to $\bar L^{(n)}$ and $x_0$.

The cost total-primal accepts is the small saddle-system extension (the nonzero $g$)
and the macroscopic-state tracking needed to form $g$ from $\dot{\bar F}=\bar L\bar F$
(with $\bar F$ exact, §3.1). Both are small and contained. If a difficult material
configuration ever made the nonzero-RHS Krylov solve misbehave, the fluctuation-primal
fallback is available through an internal change of variable that does not alter the
saddle-system structure.

## §5.3 The dual reading and the un-eliminated-K right-hand side

A subtlety that has bitten implementers and is worth deriving in full, because the
same mechanism recurs in the warm-start projection of §13.3. After the corner
(essential) DOFs are eliminated from the system — their columns in $C$ zeroed because
their values are prescribed — the total-primal constraint reads $C\,\delta v=0$ on the
remaining free DOFs, while the *primal-level* interpretation of the field remains
total ($v=v_{\text{lin}}+\delta v$). The two readings are equivalent up to the affine
offset, and an implementation is consistent as long as both halves agree on the sign
convention.

The trap is in how the right-hand side of the linear solve is formed. Set up the
notation: partition the DOFs into free ($u$, for *unconstrained*) and corner ($c$,
*constrained/essential*), and write the stiffness in $2\times2$ block form
$$
K=\begin{bmatrix}K_{uu}&K_{uc}\\K_{cu}&K_{cc}\end{bmatrix},
$$
where $K_{uu}$ couples free DOFs to free DOFs, $K_{uc}$ couples free DOFs to corner
DOFs, and so on. Let $K_{\text{full}}$ denote this full stiffness, and let $K_e$ denote
the *corner-eliminated* stiffness — $K$ with its corner rows and columns zeroed and a
unit placed on the corner diagonal, the standard way of building a Dirichlet condition
into the operator. Consider the linear-elastic single-step case, where for a
*homogeneous* RVE the affine field $u_{\text{lin}}$ is itself the exact equilibrium
solution. The right-hand side of the saddle solve is $r_1=K_{\text{full}}\,u_{\text{lin}}$
with the corner entries zeroed *afterward* — and it **must** be formed with
$K_{\text{full}}$, not $K_e$. Here is why, shown explicitly. Evaluate
$K_{\text{full}}\,u_{\text{lin}}$ at the free rows:
$$
\big(K_{\text{full}}\,u_{\text{lin}}\big)_{\text{free}}
=K_{uu}\,u_{\text{lin},\text{free}}+K_{uc}\,u_{\text{lin},c}.
$$
For a homogeneous RVE under a uniform macroscopic state, the affine field is the exact
solution, so the free-row force balance holds: the sum on the right is zero. The two
terms cancel — $K_{uu}u_{\text{lin},\text{free}}$ is balanced by the corner-coupling
term $K_{uc}u_{\text{lin},c}$. Now suppose one instead (incorrectly) formed the
right-hand side with the eliminated operator, $r_1=K_e\,u_{\text{lin}}$. Elimination
has zeroed the $K_{uc}$ block, so at the free rows one gets
$$
\big(K_e\,u_{\text{lin}}\big)_{\text{free}}=K_{uu}\,u_{\text{lin},\text{free}},
$$
which is **not** zero in general, because the cancelling corner-coupling term has been
removed. The spurious nonzero residual then drives the saddle solve to push the free
DOFs *away* from $u_{\text{lin}}$ in order to "fix" a residual that should not be there.
The visible symptom, seen in a heterogeneous-RVE visualization, is free DOFs moving in
the direction *opposite* to $u_{\text{lin}}$ while the corner DOFs sit correctly at
their prescribed affine values. The fix is to keep two stiffness handles — the full
$K_{\text{full}}$ for forming the right-hand side, and the eliminated $K_e$ for the
saddle-point top-left block — and to zero the corner entries of $r_1$ only *after*
applying $K_{\text{full}}$. This same full-versus-eliminated distinction reappears, for
the same reason, in the between-step warm-start of §13.3.

> **Sources.** The four-variant enumeration and the Method-D (total-primal) choice with
> the affine field applied to the whole domain: Lopes, Ferreira & Andrade Pires (2021,
> §3.3, Remark 1). The displacement-fluctuation formulation underlying the
> fluctuation-primal convention: Miehe (2003).

---

# §6. The mortar method: variational form and discrete constraint rows

This section derives the rows of the constraint matrix $C$ from the continuous mortar
weak form, carrying out the substitution in full. The development is written in
displacement language for readability; by the primal-blind argument of §3.3, every
formula transfers verbatim to the velocity-primal setting by reinterpreting the TDOF
vector as velocity and updating the right-hand side per (3.8).

## §6.1 The continuous variational (weak) form

Recall from §1.3 and §2.3 the setup: a periodic face pair has a mortar side $\Gamma^+$
and a nonmortar side $\Gamma^-$, related by the periodic map $\Pi:\Gamma^-\to\Gamma^+$
(the translation carrying each nonmortar point to its homologous mortar point;
defined at (1.1)). The strong (pointwise) fluctuation periodicity $\tilde
u(X)=\tilde u(\Pi(X))$ on $\Gamma^-$ is too strong to hold on non-matching traces, so
it is enforced weakly against a multiplier space $\Lambda$, repeating (1.1):
$$
\int_{\Gamma^-}\mu\cdot[\tilde u]\,d\Gamma=0\quad\forall\,\mu\in\Lambda,
\qquad\text{where } [\tilde u]:=\tilde u\circ\Pi-\tilde u\rvert_{\Gamma^-}
$$
is the periodicity gap (the "jump" across the periodic pair). The full RVE problem,
written as a mixed (saddle-point) variational problem, is: find the displacement
$u\in V$ and the multiplier $\lambda\in\Lambda$ such that
$$
\begin{aligned}
a(u,w)-\langle\lambda,[w]\rangle_{\Gamma^-}&=\langle f,w\rangle && \text{for all test displacements }w\in V,\\
\langle\mu,[u]\rangle_{\Gamma^-}&=0 && \text{for all test multipliers }\mu\in\Lambda.
\end{aligned}
\tag{6.1}
$$
Defining the pieces in CSM/FEM terms: $V$ is the displacement trial/test space (the
usual vector $H^1$-conforming FE space); $a(u,w)$ is the equilibrium bilinear form —
for linear elasticity $a(u,w)=\int_\Omega\varepsilon(w):\mathbb C:\varepsilon(u)\,dV$
with $\mathbb C$ the elastic modulus and $\varepsilon$ the small-strain operator, and
in the nonlinear case it is the consistent tangent form (the directional derivative of
the internal force); $\langle f,w\rangle$ is the external-load functional (zero in the
pure-PBC RVE problem with no body force, the macroscopic loading entering through the
constraint and the corner conditions instead); $\langle\cdot,\cdot\rangle_{\Gamma^-}$
is the $L^2$ inner product on the nonmortar face, $\langle a,b\rangle_{\Gamma^-}=\int_{\Gamma^-}a\cdot
b\,d\Gamma$; and $[w]$ is the periodicity gap of the test displacement, defined exactly
as $[\tilde u]$ above. The first line of (6.1) is equilibrium augmented by the
constraint reaction (the term $-\langle\lambda,[w]\rangle$ is the virtual work of the
periodic traction $\lambda$ against the test gap); the second line is the weak
periodicity itself. This is the standard Lagrange-multiplier mixed form a reader will
recognize from constrained variational mechanics; the multiplier $\lambda$ plays the
role of the surface traction enforcing the periodic tie. Discretized, (6.1) becomes
the saddle-point linear system of §13.

## §6.2 Discretization: deriving the entries of D and A^m

Discretize $V$ by a vector $H^1$-conforming finite-element space $V_h$ of polynomial
order $p$ and vector dimension $\mathrm{vdim}=d$. On the nonmortar trace $\Gamma^-$
the FE shape functions are $\{N_j^-\}$; on the mortar trace $\Gamma^+$ they are
$\{N_k^+\}$. Choose the discrete multiplier space $\Lambda_h$ spanned by multiplier
functions $\{\mu_i\}$ defined on $\Gamma^-$; for the dual-basis method (§7) these are
the dual basis of $\{N_j^-\}$, but the derivation here does not yet need that choice.

Expand the discrete displacement on the pair in the FE basis,
$u_h=\sum_jN_j^-\,u_j^-+\sum_kN_k^+\,u_k^++(\text{interior terms})$, where $u_j^-$ and
$u_k^+$ are the nodal coefficients on the nonmortar and mortar sides. Substitute into
the discrete weak periodicity $\langle\mu_i,[u_h]\rangle_{\Gamma^-}=0$ and expand the
gap $[u_h]=u_h\circ\Pi-u_h\rvert_{\Gamma^-}$. The interior terms do not touch
$\Gamma^-$ and drop out; the mortar terms appear through the composition with $\Pi$
(evaluated at the periodic image), and the nonmortar terms appear directly:
$$
\langle\mu_i,[u_h]\rangle_{\Gamma^-}
=\underbrace{\sum_k\Big(\int_{\Gamma^-}\mu_i\,(N_k^+\!\circ\Pi)\,d\Gamma\Big)u_k^+}_{\text{mortar contribution}}
-\underbrace{\sum_j\Big(\int_{\Gamma^-}\mu_i\,N_j^-\,d\Gamma\Big)u_j^-}_{\text{nonmortar contribution}}=0.
\tag{6.2}
$$
The two parenthesized integrals are the element-level coupling matrices. Define
$$
D_{ij}:=\int_{\Gamma^-}\mu_i\,N_j^-\,d\Gamma,
\qquad
A^m_{ik}:=\int_{\Gamma^-}\mu_i\,(N_k^+\!\circ\Pi)\,d\Gamma.
\tag{6.3}
$$
In words: $D$ (the "nonmortar matrix") pairs each multiplier $\mu_i$ with each
nonmortar shape $N_j^-$ over the nonmortar face — it is a mass-matrix-like object on
$\Gamma^-$. And $A^m$ (the "mortar matrix") pairs each multiplier $\mu_i$ with each
mortar shape *evaluated at the periodic image* $N_k^+\circ\Pi$ — the composition with
$\Pi$ is the only place the opposite face enters. With these, (6.2) reads, per spatial
component,
$$
A^m\,u^+-D\,u^-=0.
\tag{6.4}
$$
Assembling over all multiplier rows and ordering the displacement columns as
[nonmortar DOFs $\mid$ mortar DOFs $\mid$ interior DOFs], the constraint operator has
the signed block form
$$
C=[\,-D\ \mid\ A^m\ \mid\ 0\,],
\tag{6.5}
$$
where the interior block is zero (the periodicity constraint involves only boundary
values) and the signs encode "$A^m u^+=D u^-$" from (6.4). For a vector-valued field
each spatial component receives its own copy of this structure, stacked
block-diagonally (so the full $C$ has $d$ times as many rows and columns as the scalar
version). The constraint equation in operator form is then $Cu=0$ in the
fluctuation-primal convention, or $Cv=g^{(n)}$ in the velocity-primal total-primal
convention (§5.2).

## §6.3 Why a dual basis makes D diagonal

The choice of $\Lambda_h$ is the methodological lever, and its consequence is the
sparsity of $D$. Two choices bracket the options:

- **Standard mortar** (Bernardi, Maday & Patera 1994): take the multipliers equal to
  the nonmortar trace shapes, $\mu_i=N_i^-$. Then $D_{ij}=\int_{\Gamma^-}N_i^-N_j^-\,d\Gamma$
  is the full nonmortar-side FE mass matrix — symmetric and banded, but *not*
  diagonal. Eliminating the multiplier then requires inverting this mass matrix, and
  the resulting constraint-block Schur complement is correspondingly denser and, in
  3D, more ill-conditioned.

- **Dual mortar** (Wohlmuth 2000): choose the multipliers $\mu_i$ *biorthogonal* to
  the nonmortar shapes (the construction is §7), meaning $\int_{\Gamma^-}\mu_iN_j^-\,d\Gamma=0$
  for $i\ne j$. Then $D$ is **diagonal** by construction. The multiplier condenses
  element-locally (no mass-matrix inversion needed), and the Schur complement is sparse
  with a bandwidth set only by the mortar coupling $A^m$.

Both choices carry the *same* optimal a-priori error rates (Wohlmuth 2000), so the
dual basis costs nothing in accuracy and buys a diagonal $D$ and a sparse Schur
complement — which is what makes the method tractable at production 3D scale. The
construction of the dual basis, with the property that makes $D$ diagonal, is §7.

## §6.4 Geometric realization of the integrals, and the D-vs-A^m domain split

The integral $D_{ij}$ in (6.3) involves only nonmortar-side data, so it is computed by
a standard Gauss quadrature loop over each nonmortar face element. The integral
$A^m_{ik}$ is the harder one, because the integrand $N_k^+\circ\Pi$ requires the mortar
shape evaluated at the periodic *image* of each nonmortar quadrature point. The basic
algorithm: place a Gauss rule on the nonmortar face element's reference domain; for
each quadrature point, map it to the physical point on $\Gamma^-$, apply $\Pi$ to get
its image on $\Gamma^+$, find the mortar element containing that image, invert the
mortar element's reference-to-physical map to get the image's mortar reference
coordinate, and evaluate the mortar shape $N_k^+$ there. The multiplier $\mu_i$ and
nonmortar shape are evaluated at the nonmortar reference point; the mortar shape is
evaluated at the mapped image point. Quadrature always lives on the nonmortar element,
consistent with the weak form (6.1) integrating over $\Gamma^-$.

Two structural points carry forward to the non-conforming case (§11) and are best
established now:

- **$A^m$'s integration domain is the nonmortar element**, sub-divided when a single
  nonmortar element overlaps several mortar elements (so that the mortar-shape
  discontinuities at mortar-element boundaries are integrated exactly; this is the
  polygon-clipping construction of §11.2).
- **The $D$-versus-$A^m$ domain split.** $D$ is accumulated over each *full* nonmortar
  element, never sub-divided. This matters because the dual-basis biorthogonality
  identity (§7) holds when the multiplier is integrated against the shapes over the
  *whole* element; integrating $D$ piecewise over sub-regions would violate the
  identity and compound rounding error. $A^m$, by contrast, is accumulated over the
  *overlap* sub-regions with each mortar element. Keeping these two on different
  integration domains is a structural invariant of the assembler, not an optimization —
  a point that becomes load-bearing in the clipped non-conforming assembler (§11.2).

For axis-aligned periodic boundaries the geometry simplifies: in 2D a nonmortar point
at $(x,0)$ maps under $\Pi$ to $(x,L)$ and the mortar lookup is a 1D parameter search;
in 3D a point at $(x,0,z)$ on the $y=0$ face maps to $(x,L,z)$ and the lookup is a
two-parameter search on the mortar quad (or a barycentric search on a mortar triangle).
ExaConstit integrates every pair the same way, matching or not: each non-mortar
element is clipped against each overlapping mortar element in the face plane, and the
mortar shapes are evaluated at the image of each quadrature point through the inverse
of the mortar element's plane map (exact for triangles, Newton for quadrilaterals).
The search and the clipping are described in §11.2.

## §6.5 The conforming case

When the opposite faces happen to match node-for-node, every nonmortar Gauss point
maps to a mortar element at the parametrically-corresponding location (modulo the
orientation reversal of opposite faces, discussed in §11.1). In that case, for the
biorthogonal dual basis, the coupling matrices collapse to
$$
D_{ii}=\int_{\Gamma^-}N_i^-\,d\Gamma,\qquad
A^m_{ik}=\Big(\int_{\Gamma^-}N_i^-\,d\Gamma\Big)\delta_{ik},
$$
where $\delta_{ik}$ is the Kronecker delta (1 if $i=k$, else 0). After the implicit row
scaling by $D^{-1}$, each constraint row reduces to a $+1$ on the nonmortar DOF and a
$-1$ on its matched mortar partner — exactly the node-coupled periodicity a hand-written
matching-mesh implementation would produce. This is a *property* the general
(clipped) assembly reproduces on matching faces, not a separate code path, and it is a
correctness baseline: build a trivially conforming RVE, confirm $C$ has the
signed-identity structure (up to the crosspoint modifications of §10), and run the
patch test. ExaConstit's unit tests check it in the form "periodic fields satisfy
$Cu=0$ on matching meshes" (the `MortarAssembly` tests).

> **Sources.** The mortar weak form and the standard-vs-dual multiplier choice:
> Bernardi, Maday & Patera (1994); Wohlmuth (2000). The mortar/nonmortar coupling
> matrices and segment integration: Wohlmuth (2000); Puso (2004); Puso & Laursen
> (2004). The periodic-homogenization specialization: Reis & Pires (2014); Lopes,
> Ferreira & Andrade Pires (2021).

---

# §7. The dual basis: derivation, simplex unification, explicit formulas

The dual basis is the algebraic core of the dual-mortar method (Wohlmuth 2000). This
section derives it from the biorthogonality requirement, carries out the simplex
construction in full (including the Sherman–Morrison inversion, shown step by step),
gives every low-order explicit basis with term-by-term verification, and explains the
conditioning payoff that motivates the whole construction. The level of detail is
deliberate: the dual basis is where the method's tractability comes from, and the
constructions are short enough to show completely.

## §7.1 Derivation from biorthogonality

The defining property of the dual basis $\{M_i\}$, relative to the FE shape functions
$\{N_j\}$ on a single nonmortar face/edge element $E$, is the **biorthogonality
condition**
$$
\int_E M_i\,N_j\,dE=\delta_{ij}\int_E N_j\,dE,\qquad i,j=1,\dots,n_{\text{loc}},
\tag{7.1}
$$
where $n_{\text{loc}}$ is the number of shape functions on $E$ and $\delta_{ij}$ is the
Kronecker delta. Read this carefully, because it is subtler than ordinary
orthogonality: the right-hand side is *not* zero on the diagonal — it is the plain
shape integral $\int_E N_j\,dE$. So (7.1) says "$M_i$ is orthogonal to $N_j$ for
$i\ne j$, and on the diagonal $M_i$ integrates against $N_i$ to give the same value as
$N_i$ integrates against the constant 1." This is the condition that will make the
nonmortar coupling matrix $D$ from (6.3) diagonal, with $D_{ii}=\int_E N_i\,dE$.

To construct such $M_i$, expand each dual function in the *same* shape functions (so
that $M_i$ has the same local support as the FE basis — this is what keeps $D$ sparse
and the multiplier element-condensable):
$$
M_i=\sum_j A_{ij}\,N_j,
\tag{7.2}
$$
with $A_{ij}$ an unknown coefficient matrix. Substitute (7.2) into the biorthogonality
condition (7.1):
$$
\int_E\Big(\sum_k A_{ik}N_k\Big)N_j\,dE
=\sum_k A_{ik}\underbrace{\int_E N_kN_j\,dE}_{=:\,M^{FE}_{kj}}
=\delta_{ij}\underbrace{\int_E N_j\,dE}_{=:\,s_j}.
$$
Here we have named two standard objects: $M^{FE}_{kj}=\int_E N_kN_j\,dE$ is the
**element mass matrix** (the integral of products of shape functions — a standard FE
object), and $s_j=\int_E N_j\,dE$ is the **lumped shape-integral vector** (the integral
of each shape function alone; equivalently the row sums of the consistent mass matrix,
i.e. the "lumped mass"). In matrix form the equation above is $A\,M^{FE}=\mathrm{diag}(s)$,
where $\mathrm{diag}(s)$ is the diagonal matrix with the $s_j$ on its diagonal. Solving
for the coefficient matrix,
$$
A=\mathrm{diag}(s)\,(M^{FE})^{-1}.
\tag{7.3}
$$
This is the constructive recipe (Wohlmuth 2000): form the element mass matrix, invert
it, scale by the lumped diagonal, and read off the dual coefficients; then (7.2) gives
the dual basis. Two consequences are immediate and important.

**Local support and diagonal $D$.** Because each $M_i$ is a combination of the shapes
on the single element $E$, it has exactly the support $N_i$ has. The nonmortar coupling
matrix from (6.3) is then $D_{ij}=\int_E M_iN_j\,dE=\delta_{ij}s_j$ by (7.1) — diagonal,
with $D_{ii}=s_i$. This is the diagonal $D$ promised in §6.3.

**Partition of unity.** The dual basis sums to one, $\sum_iM_i\equiv1$ on $E$, exactly
as the FE shapes do. *Proof.* For each $j$, integrate $\sum_iM_i$ against $N_j$:
$\int_E(\sum_iM_i)N_j\,dE=\sum_i\int_EM_iN_j\,dE=s_j$ (only the $i=j$ term survives, by
(7.1)). But also $\int_E1\cdot N_j\,dE=s_j$. So $\sum_iM_i$ and the constant function 1
have equal integrals against every shape $N_j$; since both lie in the span of
$\{N_j\}$, they are equal pointwise. $\square$ Partition of unity is what guarantees
*constant reproduction*: it is the algebraic reason a uniform field passes through the
constraint unchanged, which is the patch test (§1.5). Concretely, if the fluctuation is
constant on both faces, the periodicity gap is constant and (1.1) is satisfied
automatically because $\int_{\Gamma^-}\mu_i\cdot\text{const}\,d\Gamma$ is consistent
across the dual basis.

## §7.2 Simplex unification, in full

For the linear simplex elements — the 2-node line (`line-2`), the 3-node triangle
(`tri-3`), and the 4-node tetrahedron (`tet-4`) — the construction (7.3) collapses to a
single closed-form formula valid in every dimension. The collapse is worth doing in
full, because it is the cleanest derivation in the theory and it shows the
Sherman–Morrison step explicitly.

Let $d$ be the simplex dimension ($d=1,2,3$ for line/triangle/tet) so the element has
$n_{\text{loc}}=d+1$ vertices, and let the shape functions be the barycentric
coordinates $N_i=\lambda_i$ (the standard $P_1$ simplex shapes, each equal to 1 at its
own vertex and 0 at the others). The exact integrals of barycentric monomials over a
simplex of measure $\lvert E\rvert$ are classical (Strang & Fix 1973):
$$
\int_E\lambda_i\,dE=\frac{\lvert E\rvert}{d+1},\qquad
\int_E\lambda_i^2\,dE=\frac{2\lvert E\rvert}{(d+1)(d+2)},\qquad
\int_E\lambda_i\lambda_j\,dE=\frac{\lvert E\rvert}{(d+1)(d+2)}\ \ (i\ne j).
\tag{7.4}
$$
From these, the lumped vector is $s_j=\int_E\lambda_j=\lvert E\rvert/(d+1)$ for every
$j$, so $\mathrm{diag}(s)=\frac{\lvert E\rvert}{d+1}I$ with $I$ the identity. The mass
matrix has all diagonal entries equal to $\int\lambda_i^2=2\lvert E\rvert/[(d+1)(d+2)]$
and all off-diagonal entries equal to $\int\lambda_i\lambda_j=\lvert E\rvert/[(d+1)(d+2)]$,
i.e. with the shorthand $\alpha=\lvert E\rvert/[(d+1)(d+2)]$,
$$
M^{FE}=\alpha\,(\mathbf 1\mathbf 1^T+I),
$$
where $\mathbf 1$ is the all-ones vector of length $d+1$, so $\mathbf 1\mathbf 1^T$ is
the all-ones matrix and $\mathbf 1\mathbf 1^T+I$ has 2 on the diagonal and 1
off-diagonal — matching $M^{FE}/\alpha$. Now invert. The **Sherman–Morrison formula**
gives the inverse of an identity plus a rank-one update: for the matrix
$I+\mathbf 1\mathbf 1^T$ (taking the general $(I+uv^T)^{-1}=I-\frac{uv^T}{1+v^Tu}$ with
$u=v=\mathbf 1$ and $v^Tu=\mathbf 1^T\mathbf 1=d+1$),
$$
(I+\mathbf 1\mathbf 1^T)^{-1}=I-\frac{\mathbf 1\mathbf 1^T}{1+(d+1)}=I-\frac{\mathbf 1\mathbf 1^T}{d+2}.
$$
Therefore
$$
(M^{FE})^{-1}=\frac1\alpha\Big(I-\frac{1}{d+2}\mathbf 1\mathbf 1^T\Big).
\tag{7.5}
$$
Assemble the dual coefficient matrix from (7.3):
$$
\begin{aligned}
A=\mathrm{diag}(s)\,(M^{FE})^{-1}
&=\frac{\lvert E\rvert}{d+1}\cdot\frac1\alpha\Big(I-\frac{1}{d+2}\mathbf 1\mathbf 1^T\Big)\\
&=(d+2)\Big(I-\frac{1}{d+2}\mathbf 1\mathbf 1^T\Big) && \Big(\text{using }\tfrac{\lvert E\rvert}{(d+1)\alpha}=d+2\Big)\\
&=(d+2)I-\mathbf 1\mathbf 1^T.
\end{aligned}
\tag{7.6}
$$
So the coefficient matrix has diagonal entries $A_{ii}=(d+2)-1=d+1$ and off-diagonal
entries $A_{ij}=-1$. Substituting back into the expansion (7.2) and using
$\sum_jN_j=1$:
$$
M_i=\sum_jA_{ij}N_j=(d+1)N_i-\sum_{j\ne i}N_j=(d+1)N_i-(1-N_i)=\boxed{(d+2)N_i-1}.
\tag{7.7}
$$
This single closed form covers all three linear simplex face/edge types (it is the
linear-simplex special case of the higher-order treatment in Lamichhane & Wohlmuth
2007):
$$
\text{line-2}\,(d{=}1):\ M_i=3N_i-1;\quad
\text{tri-3}\,(d{=}2):\ M_i=4\lambda_i-1;\quad
\text{tet-4}\,(d{=}3):\ M_i=5\lambda_i-1.
$$
Each is locally supported, has diagonal $D_{ii}=\lvert E\rvert/(d+1)$, and reproduces
constants exactly. One code path — "evaluate $(d+2)N_i-1$" — serves all three. (The
tensor-product hypercube dual of §7.4 does *not* collapse to (7.7); it has its own
product structure.)

## §7.3 Explicit low-order duals, verified term by term

It is worth verifying the formula (7.7) against the biorthogonality definition (7.1)
explicitly in the low-order cases, both as a check and because the integrals recur in
§8.

**`line-2`.** On the reference segment $\xi\in[-1,1]$ (measure $\lvert E\rvert=2$), the
shapes are $N_1=(1-\xi)/2$, $N_2=(1+\xi)/2$. By (7.7), $M_i=3N_i-1$, i.e.
$M_1=(1-3\xi)/2$ and $M_2=(1+3\xi)/2$ (these match the explicit forms in Lopes,
Ferreira & Andrade Pires 2021, Appendix C). Verify biorthogonality directly; the line
measure on $[-1,1]$ is $d\xi$:
$$
\int_{-1}^{1}M_1N_1\,d\xi=\frac14\int_{-1}^{1}(1-3\xi)(1-\xi)\,d\xi
=\frac14\int_{-1}^{1}(1-4\xi+3\xi^2)\,d\xi=\frac14\big[2-0+2\big]=1,
$$
$$
\int_{-1}^{1}M_1N_2\,d\xi=\frac14\int_{-1}^{1}(1-3\xi)(1+\xi)\,d\xi
=\frac14\int_{-1}^{1}(1-2\xi-3\xi^2)\,d\xi=\frac14\big[2-0-2\big]=0.
$$
And $\int_{-1}^1N_1\,d\xi=1$, so the diagonal value $\int M_1N_1=1$ equals $\int N_1$,
confirming $D_{11}=s_1$ as (7.1) requires. The computations for $M_2$ are symmetric.

**`tri-3`.** In barycentric coordinates with $N_i=\lambda_i$ and (7.7) giving
$M_i=4\lambda_i-1$, verify with the $d=2$ integrals from (7.4)
($\int\lambda_i=\lvert E\rvert/3$, $\int\lambda_i^2=2\lvert E\rvert/12=\lvert E\rvert/6$,
$\int\lambda_i\lambda_j=\lvert E\rvert/12$):
$$
\int_E M_1N_1\,dE=4\!\int_E\lambda_1^2\,dE-\!\int_E\lambda_1\,dE
=4\cdot\frac{\lvert E\rvert}{6}-\frac{\lvert E\rvert}{3}
=\frac{2\lvert E\rvert}{3}-\frac{\lvert E\rvert}{3}=\frac{\lvert E\rvert}{3}=\int_E N_1,
$$
$$
\int_E M_1N_2\,dE=4\!\int_E\lambda_1\lambda_2\,dE-\!\int_E\lambda_2\,dE
=4\cdot\frac{\lvert E\rvert}{12}-\frac{\lvert E\rvert}{3}
=\frac{\lvert E\rvert}{3}-\frac{\lvert E\rvert}{3}=0.
$$
Partition of unity: $\sum_iM_i=4(\lambda_1+\lambda_2+\lambda_3)-3=4\cdot1-3=1$.

**`tet-4`.** With $M_i=5\lambda_i-1$ and the $d=3$ integrals from (7.4)
($\int\lambda_i=\lvert E\rvert/4$, $\int\lambda_i^2=2\lvert E\rvert/20=\lvert E\rvert/10$,
$\int\lambda_i\lambda_j=\lvert E\rvert/20$):
$$
\int_E M_1N_1\,dE=5\cdot\frac{\lvert E\rvert}{10}-\frac{\lvert E\rvert}{4}=\frac{\lvert E\rvert}{2}-\frac{\lvert E\rvert}{4}=\frac{\lvert E\rvert}{4}=\int_E N_1,
\qquad
\int_E M_1N_2\,dE=5\cdot\frac{\lvert E\rvert}{20}-\frac{\lvert E\rvert}{4}=0.
$$
The `tet-4` dual is needed only for *volume* mortar (e.g. coupling across an internal
interface between two tet meshes); for periodic BC on a tetrahedral RVE the periodic
*faces* are triangles and use the `tri-3` dual. It is recorded here because it falls
out of the same unified formula (7.7).

## §7.4 The quad-4 dual as a tensor product

The bilinear 4-node quadrilateral (`quad-4`), the face element of a hexahedral mesh, is
the tensor product of two `line-2` elements, and its dual basis is correspondingly the
tensor product of the line-2 duals (the explicit forms appear in Lopes, Ferreira &
Andrade Pires 2021, Appendix C). On the reference square $(\xi,\eta)\in[-1,1]^2$, label
the four nodes by index pairs $(p,q)$ with $p,q\in\{1,2\}$, and set
$$
M^{\text{quad4}}_{(p,q)}(\xi,\eta)=M^{\text{line2}}_p(\xi)\,M^{\text{line2}}_q(\eta).
$$
Biorthogonality follows from the 1D result and the fact that the integral over the
square factors into a product of 1D integrals (Fubini's theorem):
$$
\iint M^{\text{quad4}}_{(p,q)}\,N^{\text{quad4}}_{(p',q')}\,d\xi\,d\eta
=\Big(\int M^{\text{line2}}_p N^{\text{line2}}_{p'}\,d\xi\Big)\Big(\int M^{\text{line2}}_q N^{\text{line2}}_{q'}\,d\eta\Big)
=\delta_{pp'}\delta_{qq'},
$$
which is the 2D biorthogonality (Kronecker delta in the index pair). Partition of unity
likewise factors: $\sum_{p,q}M^{\text{quad4}}_{(p,q)}=\big(\sum_pM^{\text{line2}}_p(\xi)\big)\big(\sum_qM^{\text{line2}}_q(\eta)\big)=1\cdot1=1$.
Expanding node $(1,1)$ explicitly,
$M^{\text{quad4}}_{(1,1)}=\frac{1-3\xi}{2}\cdot\frac{1-3\eta}{2}=\frac14(1-3\xi-3\eta+9\xi\eta)$;
the other three follow by sign changes. For a mixed mesh (some hexes with `quad-4`
faces, some tets with `tri-3` faces) the dual is selected per face from the
*face-element* type, so the assembler dispatches on the face geometry.

## §7.5 Why biorthogonality matters: conditioning and the Schur complement

The payoff of all this is structural and is the reason the dual basis is used at all.
With $D$ diagonal: its inverse $D^{-1}$ is just the reciprocals $1/s_i$ (no linear
solve); the multiplier can be condensed element-locally where desired (since solving
$D\lambda=\text{rhs}$ is trivial); and the constraint-block Schur complement that the
saddle-point preconditioner needs (§13.2), $\hat S=C\,\mathrm{diag}(K)^{-1}C^T$, has a
sparsity pattern dictated by $A^m$ alone rather than by a dense mass-matrix inverse.
In Wohlmuth's framing (Wohlmuth 2000): with the dual basis the mortar projection is a
diagonal operation, whereas with the standard mortar basis a (mass-matrix) linear
system must be solved. At 3D production scale, and especially under mesh refinement,
that difference is decisive — the standard mortar method (Bernardi, Maday & Patera
1994) yields a non-diagonal $D$ and a much denser, more ill-conditioned Schur
complement that scales poorly.

One observation sets up §8. The construction (7.3) requires $(M^{FE})^{-1}$ to exist
and, for the resulting dual to be usable, the lumped diagonal $s_j=\int_E N_j$ must be
*positive* for every shape (it is the diagonal $D_{ii}$, a "mass," and a zero or
negative mass is meaningless and breaks the partition-of-unity/biorthogonality
balance). For every linear element above, $s_j=\lvert E\rvert/(d+1)>0$ trivially. At
higher polynomial order this positivity is no longer automatic, and its failure is the
obstruction that §8 analyzes.

> **Sources.** The dual-basis construction (7.1)–(7.3) and the diagonal-$D$/sparse-Schur
> payoff: Wohlmuth (2000, 2001). The linear-simplex closed form (7.7) as a special
> case of the higher-order construction: Lamichhane & Wohlmuth (2007). Simplex
> integration formulas (7.4): Strang & Fix (1973). Explicit low-order dual forms:
> Lopes, Ferreira & Andrade Pires (2021, Appendix C). Standard (non-dual) mortar for
> contrast: Bernardi, Maday & Patera (1994).

---

# §8. The higher-order obstruction and its resolutions

The strict construction (7.3) works whenever the lumped diagonal $s_j$ is positive for
every shape. At polynomial order $p\ge2$ this is no longer guaranteed: on simplices it
fails in a way that *depends on dimension*, and on serendipity elements it fails
outright. This section proves the obstruction sharply, carries out the one
higher-order case that *does* succeed (the quadratic line), and surveys the two
standard relaxations with their explicit transformation matrices. For ExaConstit the
practical resolution is the low-order-refined projection of §9; this section is the
theory that explains *why* LOR is preferred over the per-element-type dual
constructions.

## §8.1 The quadratic line dual exists, in closed form

In one dimension the strict biorthogonal dual exists at every polynomial order. We
work the quadratic case (`line-3`) in full, because it grounds the tensor-product
higher-order duals and because contrasting it with the triangle and tet in §8.3 is
what reveals the dimension dependence. The reference segment is $\xi\in[-1,1]$
($\lvert E\rvert=2$), with the three Lagrange shapes for the 3-node line (corner nodes
at $\xi=\mp1$, mid-edge node at $\xi=0$):
$$
N_1=\tfrac12\xi(\xi-1)\ (\text{left corner}),\quad
N_2=\tfrac12\xi(\xi+1)\ (\text{right corner}),\quad
N_3=1-\xi^2\ (\text{mid-edge}).
$$
The lumped shape integrals (the $s_j$ of §7.1, here computed directly) are
$$
s_1=\int_{-1}^{1}\tfrac12\xi(\xi-1)\,d\xi=\tfrac13,\quad
s_2=\tfrac13,\quad
s_3=\int_{-1}^{1}(1-\xi^2)\,d\xi=\tfrac43,
\tag{8.1}
$$
and the point to note — anticipating §8.2 — is that *all three are positive*, which is
exactly the condition under which the strict dual exists. The element mass matrix works
out (computing $\int N_iN_j$ for the quadratic shapes) to
$$
M^{FE}=\frac{1}{15}\begin{bmatrix}4&-1&2\\-1&4&2\\2&2&16\end{bmatrix},
$$
and the construction $A=\mathrm{diag}(s)(M^{FE})^{-1}$ from (7.3), followed by
$M_i=\sum_jA_{ij}N_j$, yields the closed-form quadratic dual (Lamichhane & Wohlmuth
2002):
$$
M_1=\tfrac{5}{24}(5\xi^2-2\xi-1),\quad
M_2=\tfrac{5}{24}(5\xi^2+2\xi-1),\quad
M_3=\tfrac{5}{12}(3-5\xi^2).
\tag{8.2}
$$
These satisfy strict biorthogonality (expanding $\int_{-1}^1M_1N_1\,d\xi$ term by term
gives $\tfrac13=s_1$, and $\int M_1N_2=\int M_1N_3=0$), and partition of unity:
$M_1+M_2+M_3=\tfrac{5}{24}(10\xi^2-2)+\tfrac{5}{12}(3-5\xi^2)=1$ after collecting terms.
One subtlety appears here that was absent in the linear case: the quadratic dual is
*discontinuous across element boundaries* (Lamichhane & Wohlmuth 2002) — it is locally
supported, but its end-node values differ between adjacent elements. This is harmless
for the mortar saddle point, because the multiplier is an $L^2$ object on the interface
(it need not be continuous), but it forecloses certain smoothness-based stabilizations;
a quartic correction restores continuity if it is ever required (Lamichhane & Wohlmuth
2002). The tensor products $\Phi^{\text{quad9}}_{(i,j)}=M_i(\xi)M_j(\eta)$ and the
triple product for `hex-27` give the closed-form strict duals for the *full-Lagrangian*
biquadratic and triquadratic elements (those with the interior bubble node), by the
same Fubini factorization as in §7.4.

## §8.2 The lumped-positivity criterion, with proof

The general principle is clean and gives a one-line diagnostic.

**Proposition (lumped positivity).** The strict biorthogonal, locally-supported dual
basis of (7.3) exists if and only if the lumped diagonal $s_j=\int_E N_j\,dE$ is
nonzero for every shape $N_j$ (and, to be a usable "mass," positive).

*Proof.* On the diagonal, the biorthogonality condition (7.1) requires $\int_E
M_jN_j=s_j$, so $s_j$ is precisely the diagonal entry $D_{jj}$ the construction must
produce. Suppose $s_j=0$ for some $j$. Integrate the partition-of-unity statement
$\sum_iM_i=1$ against $N_j$: the right-hand side is $\int_E1\cdot N_j=s_j=0$, while the
left-hand side is $\sum_i\int_E M_iN_j=\int_E M_jN_j$ (the off-diagonal terms vanish by
biorthogonality), which the diagonal condition wants to equal $s_j$. These are
consistent only if $\int_E M_jN_j=0$, contradicting the requirement that the diagonal
target be the (now-zero, hence degenerate) "mass" — the multiplier $M_j$ can no longer
both be biorthogonal and reproduce constants. Hence $s_j=0$ makes the strict
locally-supported construction impossible. Conversely, if every $s_j>0$, the matrix
$\mathrm{diag}(s)(M^{FE})^{-1}$ is well-defined and the resulting $A$ produces a valid
dual basis. $\square$

So the diagnostic is: compute $s_j$ for every shape on the reference element; if any
vanishes or is negative, the strict locally-supported dual does not exist and a
relaxation is required. This is a check one can run symbolically, per element type,
once.

## §8.3 The dimension-dependent simplex pattern, derived

Now apply the criterion to the quadratic simplex corner shape, where the result is
sharper than the usual textbook statement. The $P_2$ corner shape on a simplex is
$N_{\text{corner}}=\lambda(2\lambda-1)$ (the quadratic Lagrange shape that is 1 at its
vertex, 0 at the other vertices and at all mid-edge nodes). Compute its lumped integral
on a $d$-simplex using the barycentric integrals (7.4):
$$
\begin{aligned}
s_{\text{corner}}^{P_2}
&=\int_E\lambda(2\lambda-1)\,dE
=2\int_E\lambda^2\,dE-\int_E\lambda\,dE\\
&=2\cdot\frac{2\lvert T\rvert}{(d+1)(d+2)}-\frac{\lvert T\rvert}{d+1}
=\frac{4\lvert T\rvert}{(d+1)(d+2)}-\frac{(d+2)\lvert T\rvert}{(d+1)(d+2)}\\
&=\frac{2-d}{(d+1)(d+2)}\,\lvert T\rvert,
\end{aligned}
\tag{8.3}
$$
where $\lvert T\rvert$ is the simplex measure. The crucial feature is that the **sign
depends on the dimension $d$** through the factor $(2-d)$:

- **$d=1$ (the `line-3` corner):** $s^{P_2}_{\text{corner}}=\frac{1}{2\cdot3}\lvert
  T\rvert=+\tfrac{1}{6}\lvert T\rvert>0$ (on $[-1,1]$ with $\lvert T\rvert=2$ this is
  $\tfrac13$, matching (8.1)). The strict dual exists — consistent with §8.1.
- **$d=2$ (the `tri-6` corner):** $s^{P_2}_{\text{corner}}=\frac{2-2}{\cdots}\lvert
  T\rvert=0$ *exactly*. The corner lumped weight vanishes — the knife-edge case. The
  geometric reason is that $\lambda(2\lambda-1)$ is antisymmetric about
  $\lambda=\tfrac12$, so its integral over the triangle cancels exactly.
- **$d=3$ (the `tet-10` corner):** $s^{P_2}_{\text{corner}}=\frac{2-3}{4\cdot5}\lvert
  T\rvert=-\tfrac{1}{20}\lvert T\rvert<0$ — genuinely *negative*, not zero. The
  two-dimensional vanishing does not generalize; in three dimensions the corner
  integral flips sign.

This is sharper than the common statement "higher-order simplices fail
biorthogonality." Only the 2D simplex fails by *vanishing*; the 3D simplex fails by
*sign reversal*, which makes `tet-10` structurally more like a serendipity element
than like `tri-6`. The serendipity elements fail by negativity directly: the `quad-8`
corner shape has lumped weight $-\lvert E\rvert/12<0$ (Lamichhane & Wohlmuth 2004), and
`hex-20` likewise; these elements lack the interior bubble node that, in the
full-Lagrangian `quad-9`/`hex-27`, absorbs the mass that would otherwise drive the
corner integral non-positive (the `quad-9` corner has lumped weight
$\tfrac13\cdot\tfrac13=\tfrac19>0$, by the tensor product). The predictive rule is the
one from §8.2: check the lumped integrals; a vanishing one (`tri-6`) or a negative one
(`tet-10`, serendipity) means the strict dual is unavailable.

A finer point on consistency, for completeness: even when a biorthogonal dual *can* be
built, full polynomial reproduction (so that the multiplier space contains $P_{p-1}$,
which is needed for the optimal convergence *rate* rather than just stability) requires
the FE nodes to be Gauss–Lobatto spaced (Oswald & Wohlmuth 2001). Equispaced nodes —
the usual default for `tri-6`/`tet-10` — give a dual that loses one order of
consistency; at $p=2$ this is often invisible in practice but it degrades at $p\ge3$.

## §8.4 Two relaxations: feasible and quasi-dual

When the strict construction fails, two well-developed relaxations recover a usable
biorthogonal structure on a *modified* basis.

**Feasible dual basis** (Lamichhane & Wohlmuth 2007). Keep the multiplier-space
dimension equal to the trace-space dimension, but biorthogonalize against a *modified*
primal basis $\tilde N=T_eN$ obtained by a local, element-wise re-coupling of the
shapes — concretely, redistributing some mid-edge shape weight into the adjacent
corner shapes so that the modified lumped weights $\tilde s_j=\int_E\tilde N_j$ are all
positive. Polynomial reproduction is preserved by construction, and the support
enlargement is bounded (a small, fixed patch). This is the construction underlying the
Popp transformation of §8.5.

**Quasi-dual basis** (Lamichhane, Stevenson & Wohlmuth 2005). Relax the dimension
instead: let $\dim M_h<\dim W_h$, with strict biorthogonality holding only on a smaller
index set. The coupling matrix $D$ stays diagonal on the active block (so element-local
condensation still works), but some primal modes are not directly constrained and are
instead controlled indirectly through a continuous-mortar argument. This is the natural
route for cubic-and-higher tetrahedra and serendipity hexahedra, where even the
feasible construction would require an impractical amount of support enlargement.

For the element types ExaConstit cares about, the feasible variant covers `tri-6`,
`quad-8`, and `quad-9`; the quasi-dual is reserved for cubic+ tetrahedra. But — to
preview §9 — ExaConstit does not in fact use either of these per-element-type
constructions as its default higher-order route; it uses LOR, for reasons §9.4 makes
explicit.

## §8.5 The Popp–Wohlmuth–Gee–Wall basis transformation, explicit

The practical implementation of feasible higher-order duals — the one used in the
contact-mechanics codes BACI/4C and MOOSE — is the basis transformation of Popp,
Wohlmuth, Gee & Wall (2012). For each nonmortar element with FE shape vector $N$ (of
length $n_{\text{loc}}$), one defines a transformation matrix $T_e$ such that the
modified shapes $\tilde N=T_eN$ have positive lumped integrals, then builds the
feasible dual on $\tilde N$ by the standard recipe: $\tilde A_e=\mathrm{diag}(\tilde
s)(\tilde M^{FE})^{-1}$ with $\tilde M^{FE}_{ij}=\int_E\tilde N_i\tilde N_j$ and
$\Phi_i=\sum_j\tilde A_{ij}\tilde N_j$. Combining, the element-level dual is
$$
\Phi=\tilde A_e\,T_e\,N=\mathrm{diag}(\tilde s)\,\big(T_eM^{FE}T_e^{T}\big)^{-1}\,T_e\,N,
$$
which is biorthogonal on $\tilde N$ but not on the original $N$ — this is exactly what
"feasible" means. The pattern of $T_e$ is "each corner absorbs a fixed fraction of each
adjacent mid-edge shape."

For the 6-node triangle `tri-6` (corners 1–3, mid-edges 4–6, with edge $k$ adjacent to
the two corners it connects), each corner absorbs one-half of each adjacent mid-edge
shape, $\tilde N_i^{\text{corner}}=N_i^{\text{corner}}+\tfrac12\sum_{k\in E(i)}N_k^{\text{edge}}$
and $\tilde N_k^{\text{edge}}=\tfrac12N_k^{\text{edge}}$, giving the transformation
matrix and the resulting feasible-dual coefficient matrix (Popp, Wohlmuth, Gee & Wall
2012)
$$
T^{\text{tri6}}=\begin{bmatrix}
1&0&0&\tfrac12&0&\tfrac12\\
0&1&0&\tfrac12&\tfrac12&0\\
0&0&1&0&\tfrac12&\tfrac12\\
0&0&0&\tfrac12&0&0\\
0&0&0&0&\tfrac12&0\\
0&0&0&0&0&\tfrac12
\end{bmatrix},
\qquad
\tilde A^{\text{tri6}}=\begin{bmatrix}
3&0&0&0&-\tfrac12&-\tfrac12\\
0&3&0&-\tfrac12&0&-\tfrac12\\
0&0&3&-\tfrac12&-\tfrac12&0\\
0&0&0&1&0&0\\
0&0&0&0&1&0\\
0&0&0&0&0&1
\end{bmatrix}.
$$
The corner rows of $\tilde A^{\text{tri6}}$ have diagonal coefficient 3 and couplings
$-\tfrac12$ to the two adjacent mid-edges; the row sums are 1 (so partition of unity,
hence constant reproduction, is preserved), and the construction reproduces $P_1$
exactly, which is sufficient for the optimal $H^1$ rate at $p=2$. For the 8-node
serendipity quadrilateral `quad-8`, each corner absorbs one-quarter of each adjacent
mid-edge, giving corner-row diagonal coefficient $9/4$ and couplings $-\tfrac34$ (Popp,
Wohlmuth, Gee & Wall 2012); `hex-20` parallels `quad-8` with three adjacent mid-edges
per corner. The full-Lagrangian `quad-9`/`hex-27` need no transformation (the strict
tensor product of §8.1 works), and `tet-10`'s dual lives on its `tri-6` faces and
reduces to the triangle case above.

The higher-order analogue of the §10 crosspoint modification is more delicate than the
linear case: a boundary node's multiplier weight must be folded into interior
neighbors with *barycentric* weights $\sigma_r$ chosen to reproduce $P_{p-1}$ (the
unique weights solving $\sum_r\sigma_r\,q(\ell_r)=q(n)$ for all $q\in P_1$, where $n$ is
the boundary node and $\ell_r$ the interior neighbors), giving the modification
$M_{\ell_r}\leftarrow M_{\ell_r}+\sigma_r M_n$, $M_n\leftarrow0$ (Lamichhane, Stevenson
& Wohlmuth 2005). Naively assigning weight 1 to a single neighbor — the linear-case
recipe — loses $P_1$ reproduction and degrades the rate. Each element-type/order
combination therefore needs its own table of modifications; this per-type proliferation
is exactly the cost that motivates the LOR alternative (§9). For the feasible
higher-order dual the convergence rates match the standard mortar method —
$O(h^p)$ in the energy ($H^1$) norm, $O(h^{p+1})$ in $L^2$, $O(h^p)$ for the multiplier
— provided quadrature is exact to degree $2p+1$ (Wohlmuth, Popp, Gee & Wall 2012;
Popp, Wohlmuth, Gee & Wall 2012). So the dual relaxation costs no consistency; it costs
implementation surface area.

> **Sources.** The quadratic line dual and its discontinuity/quartic correction:
> Lamichhane & Wohlmuth (2002). The lumped-positivity criterion and the feasible dual:
> Lamichhane & Wohlmuth (2007). The serendipity (negative-corner) case: Lamichhane &
> Wohlmuth (2004). The quasi-dual relaxation: Lamichhane, Stevenson & Wohlmuth (2005).
> The basis-transformation matrices and convergence rates: Popp, Wohlmuth, Gee & Wall
> (2012); Wohlmuth, Popp, Gee & Wall (2012). Gauss–Lobatto reproduction condition:
> Oswald & Wohlmuth (2001). Simplex integrals: Strang & Fix (1973).

---

# §9. Low-order-refined (LOR) projection for higher-order primal fields

ExaConstit's route to higher-order ($p\ge2$) primal fields is *not* the
per-element-type feasible dual of §8.5. It is **low-order refinement (LOR)**: keep the
volume problem at order $p$, but build the constraint using an order-1 multiplier space
defined on a *uniformly refined* boundary submesh. This reuses the entire linear
dual-basis machinery of §7 with no higher-order dual construction at all. It is the
design the Tribol contact library uses for high-order contact in MFEM (Chin 2023), and
it is idiomatic to the LLNL/MFEM ecosystem.

## §9.1 The LOR coincidence property

The geometric fact that makes LOR exact (rather than an approximation) is the
coincidence between the Lagrange nodes of a $P_p$ element and the vertices of a
uniformly refined mesh. The same correspondence underlies low-order-refined
preconditioners for high-order matrix-free continuous and discontinuous Galerkin
discretizations (Pazner 2020), and Kolev & Pazner (2022) construct transfer operators
between a high-order space and its LOR space that are conservative, constant preserving
and high-order accurate (proved for affine geometries):
$$
\{\text{Lagrange nodes of }P_p\text{ on element }T_h\}
=\{\text{vertices of }T_{h/p}\},
\tag{9.1}
$$
where $T_{h/p}$ is the element $T_h$ subdivided by $p$-fold uniform refinement. For
$p=2$: a `tri-3` face refined once into 4 sub-triangles (by connecting the three
mid-edge points) has vertices that are exactly the 3 corner + 3 mid-edge nodes of a
`tri-6`; a `quad-4` refined into 4 sub-quads has exactly the 9 nodes of a `quad-9`.
The consequence is that any continuous $P_p$ field on the boundary has a unique
piecewise-linear representation on the refined mesh with *identical nodal values* — the
map between the two coefficient vectors is a permutation (a relabeling of which node is
which), not an interpolation. The *nodal values* coincide; the functions do not (the LOR
interpolant of a $P_p$ trace is not the trace).

## §9.2 The linear dual transports to the refined mesh without modification

Build the multiplier space as order-1 piecewise-linears on the refined boundary submesh
$T_{h/p}$. On each refined sub-element the *linear* dual basis of §7 satisfies
biorthogonality exactly — it is just `line-2`/`tri-3`/`quad-4` duals on the small
sub-elements:
$$
\int_{E_{\text{LOR}}}M^{(1)}_i\,N^{(1),\text{LOR}}_j\,d\Gamma
=\delta_{ij}\int_{E_{\text{LOR}}}N^{(1),\text{LOR}}_j\,d\Gamma,
$$
where the superscript $(1)$ marks order-1 quantities on the refined ("LOR")
sub-elements. The constraint matrix is then assembled exactly as in §6, with the
multiplier rows indexed by refined-mesh vertices and the displacement columns indexed
by the original $P_p$ TDOFs. **No higher-order dual derivation is needed** — the
validated linear machinery does all the work, on the refined mesh. This is the entire
appeal: the hard $p\ge2$ case is reduced to the already-validated $p=1$ case.

This holds on matching faces, where both sides make the same error. On non-matching
faces a constraint built from the LOR shapes alone fails the patch test (§9.7);
ExaConstit therefore uses the multipliers of §9.7.

## §9.3 Stability and convergence of the p/1 pairing

Pairing an order-$p$ displacement with an order-1 multiplier (the "$p/1$" pairing) is
not automatically inf-sup stable (Brivadis, Buffa, Wohlmuth & Wunderlich 2015). The
inf-sup — or LBB — condition is the standard well-posedness requirement for a mixed
(saddle-point) problem: it demands that the multiplier space not be "too rich" relative
to the primal space, so that the constraint cannot lock the primal field. When it is
violated the symptoms are spurious oscillations in the multiplier $\lambda$ near
crosspoints and a mesh-dependent inf-sup constant, which degrades the energy-norm
convergence from the optimal $O(h^p)$ toward $O(h^{3/2})$ at $p\ge2$. Three remedies
exist (labeled as in §0.2):

- **R1 — Belgacem crosspoint modification.** Zero the vertex multiplier shapes near
  crosspoints and redistribute their weight by barycentric reproduction — the §10
  modification. Recovers stability while keeping the multiplier at order 1. This is
  ExaConstit's default. The modification acts on each order-$p$ parent as a whole, with
  the refined-element edges as the neighbour graph: a dropped unity node hands its
  $\psi$ to its kept unity neighbours, a dropped non-unity node is removed (§9.7,
  "Crosspoint modification (§10) with $U$").
- **R2 — $p/(p{-}2)$ pairing.** Drop the multiplier order further (for $p=2$, a
  piecewise-constant multiplier). Provably stable, but suboptimal in the multiplier and
  prone to volumetric-locking concerns for elasticity; generally unsuitable here.
- **R3 — Barbosa–Hughes residual stabilization.** Add a consistent stabilization term
  to the saddle-point block with a parameter $\gamma_\beta=O(1/(\lambda_{\text{Lamé}}+2\mu))$
  (mesh-independent, material-dependent), which restores stability for any
  $L^2$-conforming multiplier including the LOR $P_1$ on $P_2$ displacement (Gustafsson,
  Råback & Videman 2022; the technique is analyzed for elliptic interface problems by
  Acharya & Patel 2019).

Crucially, **for RVE homogenization the inf-sup degradation is benign for the
engineering quantities of interest.** The outputs that matter — the effective tangent
moduli and the homogenized stress — are volume averages, and they converge at the bulk
rate even when the multiplier is mismatched in order, provided the saddle point is
well-posed (i.e. a crosspoint modification or stabilization is in place so the system
is not singular). ExaConstit's default is therefore unstabilized LOR with the §10
crosspoint modifications (R1); Barbosa–Hughes stabilization (R3) is not implemented.

## §9.4 Why LOR, and not the Popp basis transformation

The §8.5 basis transformation is the theoretically optimal higher-order mortar — full
$O(h^p)$ rates with no stabilization. ExaConstit nonetheless chooses LOR, for four
reasons:

1. **Per-element-type derivation cost.** The basis transformation needs a separate
   transformation matrix and a separate set of crosspoint modifications for each of
   `tri-6`, `quad-8`, `quad-9`, `hex-20`, `hex-27`. LOR needs none — it reuses the
   linear duals.
2. **Ecosystem precedent.** LOR on a refined boundary submesh is exactly the mechanism
   Tribol uses for high-order contact in MFEM (Chin 2023), so it aligns with existing,
   tested infrastructure; the basis transformation has no MFEM precedent.
3. **The QoIs tolerate it.** As §9.3 argued, the homogenized moduli converge at the
   bulk rate regardless of the multiplier-order mismatch, so the optimal-rate advantage
   of the basis transformation is not realized in the quantities ExaConstit reports.
4. **Future compatibility.** If optimal rates were ever needed, the basis
   transformation is additive — a different assembler variant, selected by a flag — and
   the LOR machinery does not preclude adding it later.

The cost–benefit therefore favors LOR decisively for a production crystal-plasticity
code whose deliverables are homogenized moduli, not $H^1$ error norms.

## §9.5 The surface projector: a permutation between two TDOF spaces

The clean way to implement LOR — and the way that unifies the $p=1$ and $p\ge2$ code
paths into one — is to introduce a **surface projector**, a discrete operator
$$
R:V_h^{\text{(parent)}}\longrightarrow V_h^{\text{(submesh)}},
$$
defined by "trace and evaluate": $Ru$ is the function in the boundary-submesh FE space
that agrees with the parent field's boundary trace at every submesh Lagrange node. By
the coincidence (9.1), every submesh Lagrange node *is* a parent boundary Lagrange
node, so in the Lagrange (nodal) basis $R$ is simply a **permutation matrix** — each
row has a single unit entry, picking out the parent DOF that coincides with that submesh
node. At $p=1$ (an unrefined submesh) $R$ is the restriction that selects the parent
boundary TDOFs; at $p=2$ (a once-refined submesh) it is that same restriction extended
to the mid-edge and centroid nodes — still a permutation, just with more rows.

ExaConstit gets the permutation from MFEM's own maps: the boundary `ParSubMesh` maps
each surface node to its parent velocity DOF, and MFEM numbers the LOR vertices like the
order-$p$ nodes, so no coordinates are matched. The constraint's columns are the
parent's global velocity true DOFs from the start, so there is no separate projector at
run time and no projection of $\mathrm{diag}(K)$; the Schur diagonal (§13.3) is a
product of $C_e$ with $1/\mathrm{diag}(K_e)$. Owners of shared surface nodes are the
same in the submesh and the parent space, so no exchange is needed for the non-mortar
block. At run time the constraint matrix–vector product is structurally identical to
the $p=1$ case — there is no separate higher-order code path inside the solver. The
*theory* is just (9.1) plus the observation that a permutation, like the constraint
matrix itself, is configuration-blind.

## §9.6 The tetrahedral p=2 target

The Day-1 higher-order target is the quadratic tetrahedron ($p=2$ on tets), because
Neper-generated polycrystal meshes are most accurate at $p=2$: the mid-edge nodes
capture the bending modes of slip-dominated grain deformation that linear tets resolve
poorly. A `tri-3` boundary face refines into 4 sub-triangles whose 6 vertices are
exactly the `tri-6` Lagrange nodes; the coincidence (9.1) holds exactly for
straight-sided tets, and placing the mid-edge nodes at the geometric edge midpoints
matches the LOR sub-triangle vertices to machine precision for flat faces. The
wirebasket decomposition (§10), the component filter (§12) and the Newton solvers run
unchanged on the refined boundary; the multipliers are those of §9.7. B-bar (an
element-volume-average device for near-incompressibility) works at $p=2$ with periodic
BCs (the average deformation gradient written by ExaConstit is weighted by the current
volume, so with B-bar at $p=2$ it differs from $\bar F$ by the covariance of $F$ with
$\det F$, a few $10^{-6}$ in the regression decks; the reference-volume average matches
$\bar F$ to round-off). Hexahedral $p=2$ (`quad-9` faces refined into 4 `quad-4`
sub-quads) works the same way and is tested.

> **Sources.** Low-order-refined discretizations and HO–LOR transfer: Pazner (2020);
> Kolev & Pazner (2022).
> The LLNL/MFEM precedent for projecting high-order fields onto a low-order-refined
> contact mesh: Chin (2023). The p/1 inf-sup instability: Brivadis, Buffa, Wohlmuth &
> Wunderlich (2015). Barbosa–Hughes stabilization for mortar elasticity: Gustafsson,
> Råback & Videman (2022); Acharya & Patel (2019). IGA/spline duals for context:
> Wunderlich et al. (2019).

## §9.7 Multipliers biorthogonal to the order-$p$ traces

ExaConstit uses this construction, the *order-$p$ dual*, for every $p\ge2$; at $p=1$ it is §7's
dual. This section gives the construction, shows why it passes the patch test, and reports a
refinement study of its convergence. In brief: on **matching** faces it converges at the
optimal rates for $p=1\dots4$, hexahedra and tetrahedra; on **non-matching** faces it is
optimal for $p\le2$, and for $p\ge3$ the rate is capped near $h^2$ in $H^1$ by an error that
sits in a band of width $h$ along the box edges. The open items are collected at the end.

**Why: where a uniform traction goes.** Under a uniform pressure the consistent nodal
loads of a 6-node triangle are **zero at the three corners and a third of the force at
each mid-side node**; those of a 9-node quadrilateral are all positive ($1/36$ at the
corners, $1/9$ at the mid-sides, $4/9$ at the centre, on a parallelogram). Multipliers
built from the LOR shapes alone (§9.2) distribute the same force like four 3-node
triangles: $1/12$ at the corners and $1/4$ at the mid-sides. On matching faces both
sides of the constraint make the same mistake and it cancels; on non-matching faces the
two sides disagree on where a uniform traction goes, and even a homogeneous RVE gets a
spurious fluctuation (measured: $\|u-u_{\text{lin}}\|_\infty=4.6\times10^{-4}$ on a
perturbed $4^3$ hex mesh at $p=2$, growing under refinement). In the notation of §9.2:
the coincidence (9.1) makes the *nodal values* of the order-$p$ trace and of its LOR
interpolant identical, but not the *functions*, so a constraint built from the LOR
shapes ($D$ and $M$ from $N^{\text{LOR}}$) tests the interpolant, and its forces
$\int M_iN^{\text{LOR}}_j$ are not the stiffness's consistent nodal forces
$\int N^{(p)}_j\,t$. LOR as in §9.2 is exact on matching faces only.

### The construction

Keep the multiplier functions in the LOR space, but make them biorthogonal to the
*order-$p$* shapes. On each order-$p$ face element $E$ (the *parent*, $n$ nodes) let
$\phi_k$ be the LOR hat functions restricted to $E$ (one per node, piecewise linear on the
$p^2$ refined elements) and $N_j=N^{(p)}_j$ the order-$p$ shapes. Seek
$\psi_i=\sum_kA_{ik}\phi_k$ with $\int_E\psi_iN_j=\delta_{ij}d_j$. Testing gives
$\sum_kA_{ik}X_{kj}=\delta_{ij}d_j$, that is
$$
X_{kj}=\int_E\phi_kN_j,\qquad A=\mathrm{diag}(d)\,X^{-1},\qquad
\psi_i=\sum_kA_{ik}\phi_k .
\tag{9.7a}
$$
$X$ is the $n\times n$ cross (mixed) mass matrix between the two bases of the same node set;
it is computed per parent from the LOR refinement and is non-symmetric in general. Each
multiplier then tests exactly one node's velocity, which is what keeps $D$ diagonal.

**The choice of $d$.** Biorthogonality fixes $\psi$ only up to the scaling $d_j>0$. The
scaling is the node's consistent load share where it has one,
$$
d_j=\int_EN_j\ \ \text{if}\ \int_{\hat E}\hat N_j>0\ \ (\text{the unity nodes } U),
\qquad
d_j=\int_E\phi_j\ \ \text{if}\ \int_{\hat E}\hat N_j=0 ,
\tag{9.7b}
$$
decided once on the reference element $\hat E$. Every node of `quad-p` (all $p$), of `tri-3`,
`tri-10` and `tri-15` is in $U$ (with MFEM's nodes every $\int\hat N_j>0$; checked numerically
for $p\le4$); the only nodes outside $U$ are the three vertices of `tri-6`. On a `tri-6` of area
$A$ this gives $d=A/12$ at the corners and $A/3$ at the mid-sides. Any positive value at the
corners keeps $D$ diagonal; $\int_E\phi_j$ keeps those rows on the scale of the others. Orders
whose shape functions have negative integrals are rejected. The constraint is then
$$
D_{ij}=\int_{\Gamma^-}\psi_iN^{(p)}_j=\delta_{ij}\sum_{E\ni i}d^E_i,\qquad
M_{im}=\int_{\Gamma^-}\psi_i\,(N^{(p)+}_m\circ\Pi),
$$
so $D$ stays diagonal and the condensation $v_{\text{nm}}=D^{-1}(Mv_m+g)$ (§14.7)
is unchanged. $M$ is integrated on the clipped LOR polygons as before (§11.2); only the
functions integrated change (the order-$p$ shapes of the parents, at the parent
reference point of each quadrature point).

Why (9.7b) and not $d_j=\int_E\phi_j$ everywhere (which also gives a diagonal $D$): the
patch test below needs the coefficients $c_j$ of $1=\sum_jc_j\psi_j$ to be the same on every
element sharing node $j$. With $d_j=\int_E\phi_j$, $c_j=\int_EN_j/\int_E\phi_j$ is a reference
ratio on affine elements but varies from element to element on non-parallelogram
quadrilaterals. With (9.7b) every $c_j$ is 0 or 1 on every element. For the same reason a
box face must not mix triangles and quadrilaterals at $p\ge2$: a node shared by a `tri-6`
corner ($c=0$) and a `quad-9` ($c=1$) has no single $\lambda_j$ that balances a uniform
traction, so the patch test is not exact there (setup reports such faces).

**Why no partition of unity.** The classical dual basis (§7) asks for $\sum_i\psi_i=1$
over *all* nodes, which forces $d_j=\int_EN_j$ at every node. At a `tri-6` corner that is
$0$: the row would vanish and $D$ would be singular. This is the obstruction to a `tri-6`
dual that §8.5 removes by a basis transformation of the primal shapes (Popp, Wohlmuth, Gee &
Wall 2012). Here the primal shapes are left alone and the partition of unity is required
only over $U$, which is all the patch test needs (next paragraph); the corners get a positive
$d$ of their own and take no part in reproducing constants.

### Constants and the patch test

Since $\mathrm{span}\,\psi=\mathrm{span}\,\phi\ni1$, write $1=\sum_jc_j\psi_j$ on $E$.
Testing with $N_k$ and using $\sum_jN_j=1$ gives $\int_EN_k=c_kd_k$, so by (9.7b) $c_k=1$
on $U$ and $c_k=0$ off $U$ (where $\int_EN_k=0$):
$$
\sum_{i\in U}\psi_i=1\quad\text{on every }E .
\tag{9.7c}
$$
(9.7c) is exactly why the patch test holds. Consequences: (i) for an affine velocity the
jump is constant, so every row gives $Cv=g$ with $g_i=W_i\,(\bar L\,(\Pi X-X))_c$,
$W_i=\int\psi_i$ (§11.2 unchanged); (ii) a constant traction $t$ is balanced exactly,
with the consistent nodal forces on both sides; (iii) summing the rows of $U$ gives
$\int(\text{jump})=0$, hence $\langle F\rangle=\bar F$ (§15.1). In the homogeneous patch
test each node type gets:

| node | multiplier $\lambda_j$ | force on the non-mortar node, $d_j\lambda_j$ |
|---|---|---|
| unity node ($U$: all but the `tri-6` corners) | $t$ | $t\int N^{(p)}_j$, its consistent share |
| `tri-6` corner (not in $U$) | $0$ | $0=t\int N^{(2)}_j$ |
| box-edge node (edge rows, below) | $0$ | delivered by the face rows |

On the mortar side the forces are $(M^T\lambda)_m=t\int N^{(p)+}_m\circ\Pi$, again the
consistent ones, so the homogeneous RVE is solved by the affine field, on matching and
non-matching faces alike. The refinement study below confirms (iii) to round-off
($|\langle F\rangle-\bar F|\le2\times10^{-14}$ in every run).

### $d>0$ on every valid element

Triangles: the map is affine, so $\int_EN_j=2|E|\int_{\hat E}\hat N_j$, and $\int_E\phi_j>0$.
Quadrilaterals with MFEM's Gauss–Lobatto–Legendre (GLL) nodes: $N_j=\ell_a(\xi)\ell_b(\eta)$
with $\ell_a$ the 1D Lagrange polynomials on the $p+1$ GLL points, and for a planar bilinear
map $\det J$ is affine in $(\xi,\eta)$. For $p\ge2$ the $(p+1)$-point GLL rule is exact to
degree $2p-1\ge p+1$ in each direction, so it integrates $\ell_a(\xi)\ell_b(\eta)\det J$
exactly, and its points are the nodes, where $\ell_a\ell_b$ is 1 at node $j$ and 0 at the
others: $\int_EN_j=w_aw_b\det J(\text{node }j)$, with $w$ the GLL weights. (At $p=1$ the
shapes are non-negative, so $\int_EN_j>0$ directly.) That is positive whenever $\det J>0$ at
the nodes, i.e. on every valid (not inverted) element. At $p=2$, $w=(1/6,2/3,1/6)$ on $[0,1]$
gives $\det J/36$, $\det J/9$ and $4\det J/9$. So every quadrilateral node is in $U$ and the
setup's check $d_j>0$ can only fail on an inverted element.

### Invertibility and conditioning of $X$

Measured on single surface elements (the code's own assembly of $X$; biorthogonality error
$\le8\times10^{-16}$ in every case):

| face element | $p=1$ | $p=2$ | $p=3$ | $p=4$ |
|---|---|---|---|---|
| triangle, any shape (reference, equilateral, 1:100 needle, 170° obtuse) | 4.0 | 11.2 | 23.9 | 45.6 |
| quadrilateral: square, 1:100 rectangle, 60°/80° parallelogram | 9.0 | 26.9 | 42.2 | 61.7 |
| quadrilateral: general convex | 9.2 | 27.7 | 45.0 | 67.7 |
| quadrilateral: trapezoid, top edge 0.5 | 9.7 | 30.1 | 51.7 | 80.2 |
| quadrilateral: trapezoid, top edge 0.1 | 14.0 | 55.4 | 128 | 230 |
| quadrilateral: near-triangle (a vertex at 0.95 of the diagonal) | 13.1 | 57.6 | 166 | 371 |

($\mathrm{cond}_2(X)$.) On triangles $X$ is the reference matrix times the area, so its
condition number depends on $p$ only. On quadrilaterals it is one number per $p$ on every
parallelogram (constant Jacobian) and grows only as the element degenerates toward a
triangle. The coefficient matrix $A=\mathrm{diag}(d)X^{-1}$ is better conditioned
($\mathrm{cond}_2(A)\le11$ on all but the two most degenerate shapes, $\le48$ on those). No
proof of invertibility for every valid quadrilateral is offered; the setup aborts on a singular
$X$.

### Crosspoint modification (§10) with $U$, per order-$p$ element

The modification of §10 acts on each order-$p$ parent as a whole, with the edges of its
refined elements as the neighbour graph (not on each refined linear element separately). A
dropped node $b\in U$ hands $\psi_b$ to the kept $U$-nodes that share a refined-element edge
with it (else to all kept $U$-nodes of $E$), with equal weights summing to 1; a dropped node
$b\notin U$ ($c_b=0$) is removed without handing anything on. This keeps (9.7c) over the kept
nodes and biorthogonality among them: for kept $i\ne j$, $\int\tilde\psi_iN_j=0$ exactly, and
only couplings into the dropped, lower-level columns appear, which keep $L$ nilpotent in
§14.7. When $E$ has no kept $U$-node, a neighbouring $U$-node's multiplier is extended onto
$E$ as the constant 1 (§10, as at $p=1$). At $p=2$ on tets this hardly happens from the box
hierarchy alone (a face triangle cannot have all three mid-sides on box edges); it takes
ordinary essential BCs on the face. A corner `tri-6` with two sides on box edges keeps only
its third mid-side node, which receives both dropped mid-sides' $\psi$ and becomes the
constant 1 by (9.7c).

### Box edges

The 1D edge rows stay LOR-linear (§10.1). In the patch test they carry no force: the face
rows already deliver the consistent forces at every face node, including the edge nodes
(through the dropped columns, $\sum_i\lambda_i\int\tilde\psi_iN_b=t\int N_b$), and affine
fields satisfy the edge rows exactly. Beyond the patch test the edge rows test the LOR
interpolant of the edge trace, not the order-$p$ trace. On matching edges that is harmless
(both sides interpolate the same nodes); on non-matching edges it is a consistency error in
a band of width $h$ along the box edges. The study below measures its effect.

### Assumption

The order-$p$ shapes are evaluated at the parent reference point obtained by mapping the LOR
element's reference point through its vertices' parent reference nodes. This is exact when the
parent's order-$p$ map is the (bi)linear map of its vertices (straight-sided faces with nodes
at their standard positions, as `SetCurvature` produces): the refined element's own
(bi)linear map is then the parent's map restricted to it. Setup reports the parents for which
this does not hold.

### Accuracy: what is guaranteed

Constants are reproduced through $U$ (9.7c), so the patch test is exact on non-matching
faces. Linear functions are not reproduced globally ($c_k=\int_ExN_k/d_k$ depends on the
element), as with the LOR dual of §9.2. The multiplier space per element is the same LOR span,
but the global space is a different subspace of the broken LOR-$P_1$ space, so §9.3's
discussion does not carry over by itself. In the standard a priori analysis of mortar methods
(e.g. Wohlmuth 2000) the energy error is bounded by a best-approximation term for the
displacement plus a consistency term for the multiplier. Our estimate of the latter with
constants-only reproduction is $O(h^{3/2})$, below the optimal $h^p$ for $p\ge2$. Whether that bound is
sharp is the question the refinement study answers.

### Convergence

**Set-up.** Small-strain linear elasticity on the unit cube with a manufactured, smooth,
1-periodic exact solution $u^*=(\bar F-I)X+w(X)$ ($w$ a sum of products of sines, zero at the
corners and non-zero on every face) and a smoothly heterogeneous isotropic material
($\lambda,\mu$ varying by $\pm30\,\%$, so $\langle\sigma\rangle$ is not fixed by
$\langle F\rangle$); the analytic body force makes $u^*$ exact. Production path: order-$p$
$H^1$ space, the constraint assembly of this section, the condensed solve (§14.7) at relative
tolerance $10^{-12}$, total-primal convention (§5.2). Two families of straight-sided meshes of
$n^3$ hexahedra, or tetrahedra from the same $n^3$ cubes, $h=1/n$: *matching* (interior distorted by a periodic map,
opposite faces identical) and *non-matching* (every box face planar, but the two faces of each
pair mapped differently, so all face pairs and all twelve box edges are non-matching; the map
is smooth, so elements tend to parallelograms under refinement). $p=1\dots4$, $n$ up to 64
($p=1$), 32 ($p=2,3$), 16 ($p=4$); a memory limit left out hex $p=3$, $n=32$ and hex $p=4$
non-matching, $n=16$. Measured: the $L^2$ and $H^1$-seminorm errors of $u_h-u^*$; the same as
RMS densities in the *edge band* (elements within $h$ of two box faces) and the rest (*core*);
and the traction error at the box-edge and face-interior nodes (reaction $Ku_h-f$ against the
consistent nodal forces of the exact traction). Checks in every run: $|\langle F\rangle-\bar
F|\le2\times10^{-14}$, $\|Cu_h-g\|_\infty\le2\times10^{-17}$, and the saddle-point solve agrees
with the condensed one to all printed digits.

**Rates** on the finest pair of levels (optimal: $L^2$ $p+1$, $H^1$ $p$, traction $p$):

| elem | $p$ | levels $n$ | $L^2$ matching | $L^2$ non-matching | $H^1$ matching | $H^1$ non-matching | $H^1$ edge band, non-matching | traction at edge nodes, non-matching |
|---|---|---|---|---|---|---|---|---|
| hex | 1 | 32→64 | 2.00 | 2.00 | 1.00 | 1.00 | 1.03 | 1.02 |
| hex | 2 | 16→32 | 2.99 | 2.98 | 2.00 | 2.01 | 1.90 | 1.24 |
| hex | 3 | 8→16 | 3.96 | 3.00 | 2.97 | 2.54 | 1.26 | 0.87 |
| hex | 4 | 8→16 (nm 4→8) | 4.95 | 1.99 | 3.96 | 1.94 | 1.01 | 0.83 |
| tet | 1 | 32→64 | 1.98 | 1.99 | 1.00 | 1.00 | 1.02 | 1.07 |
| tet | 2 | 16→32 | 3.02 | 2.96 | 1.98 | 1.98 | 1.91 | 1.82 |
| tet | 3 | 16→32 | 4.03 | 3.10 | 2.99 | 1.94 | 1.08 | 1.06 |
| tet | 4 | 8→16 | 5.01 | 3.01 | 3.92 | 2.21 | 1.22 | 1.10 |

![Error against h for p = 1–4, hexahedra (top) and tetrahedra (bottom), H1 seminorm (left) and L2 (right); solid: matching, dashed and open: non-matching; dotted: the optimal slopes](periodic_bcs_figures/order_p_err_vs_h.png)

- **Matching faces: optimal for every $p$ and both element shapes**, in the displacement and
  in the traction at edge and face nodes alike. This is expected: on matching faces the
  constraint is strong periodicity and the method is conforming. ExaConstit's generated
  meshes are of this kind.
- **Non-matching faces, $p\le2$: optimal in the displacement.** At $p=2$ the error is within
  4 % ($H^1$) and 17 % ($L^2$) of the matching mesh's at the finest level. The pessimistic
  $h^{3/2}$ of "Accuracy" is not what happens on these meshes.
- **Non-matching faces, $p\ge3$: not optimal.** The $H^1$ rate falls from about $p$ on coarse
  meshes to about 2 on the finest (hex $p=3$ 2.85, 2.83, 2.54; tet $p=3$ 2.11, 2.83, 2.65,
  1.94), the $L^2$ rate to about 3. At the finest level the non-matching $H^1$ error is 1.5×
  (hex $p=3$) to 9× (tet $p=4$) the matching one. Higher $p$ still lowers the error per degree
  of freedom over the measured range, but by less with every refinement.
- **Tetrahedra are pre-asymptotic on coarse meshes**: tet $p=1$ reaches its $H^1$ rate 1 only
  on the finest levels (0.78, 0.94, 0.99, 1.00 from $n=4$ on), tet $p=2$ its rate 2 only at
  $n=32$ (1.53 → 1.98).

**Where the $p\ge3$ loss sits.** The edge-band density converges at rate about 1 for $p\ge3$
on non-matching meshes, while the hexahedral core keeps close to $p$ (2.95 at $p=3$, 3.40 at
$p=4$). A local $H^1$ error of order $h$ on a band of measure of order $h^2$ contributes
$(h^2\cdot h^2)^{1/2}=h^2$ to the global $H^1$ error, which is the cap observed. On matching
meshes band and core converge together.

![RMS H1 error density in the band along the box edges (dashed, open) and in the core (solid); matching (left) and non-matching (right)](periodic_bcs_figures/order_p_band_vs_core.png)

The traction error says the same: matching, edge and face nodes converge at rate $p$; non-
matching, the box-edge nodes converge at about 1 for $p\ge3$ (and lag already at hex $p=2$,
1.24), and the face nodes degrade too (1.0–1.5).

![Traction error at the box-edge nodes (dashed, open) and the face-interior nodes (solid); matching (left) and non-matching (right)](periodic_bcs_figures/order_p_traction_edge_vs_face.png)

The band contains both the LOR-linear edge rows and the crosspoint-modified face multipliers
next to the box edges; the study locates the loss in the band but does not separate the two.
For tet $p=3$ the core rate also drops at the last level (2.80 → 1.93), which fits either
pollution of the whole domain by the band error or a consistency limit of the face
multipliers (constants-only reproduction).

**Inf-sup evidence.** A discrete inf-sup estimate in the spirit of Chapelle & Bathe (1993):
$\beta_h^2=\lambda_{\min}(W^{-1/2}C_eA_{H^1}^{-1}C_e^TW^{-1/2})$ with $A_{H^1}$ the $H^1$ norm
matrix (corners eliminated) and $W=h\,\mathrm{diag}(\int\psi_i)$ a mesh-dependent $H^{-1/2}$
norm of the multipliers, for the face rows (the edge rows have no natural norm of this kind).
On matching meshes $\beta_h$ is flat from $n=4$ for every $p$. On non-matching meshes it
decreases on coarse meshes with the decrease shrinking level by level: at $p=2$ (hex)
$-0.064,-0.055,-0.009$ from $n=2$ to 16 (0.57 → 0.44), at $p=3$ (hex, $n\le8$) $-0.06,-0.006$;
hex $p=1$ is still drifting at $n=16$ ($-0.25,-0.11,-0.04$; 1.13 → 0.73), slowing by a factor
of about 0.4 per level. $\beta_h$ decreases with $p$ (hex matching 0.89, 0.58, 0.40, 0.31 for
$p=1\dots4$). This is evidence of stability under refinement, not a proof: few levels (two at
$p=4$), unknown norm constants.

![Face-row inf-sup estimate against n; solid: matching, dashed and open: non-matching](periodic_bcs_figures/order_p_infsup_vs_n.png)

### Open items

1. **Box-edge rows at $p\ge3$ on non-matching faces.** The rate loss is in the edge band. The
   first remedy to try is order-$p$ edge rows (the 1D version of (9.7a), biorthogonal to the
   order-$p$ edge traces); if the cap remains, the crosspoint modification next to the box
   edges, then linear reproduction of the face multipliers. The deciding measurement: the
   $p=3,4$ non-matching study with order-$p$ edge rows (or on meshes whose box edges match
   while the face interiors do not). For $p\le2$ no change is needed for the displacement; the
   edge-node tractions lag at $p=2$.
2. **Inf-sup.** No proof; the estimate is flat on matching meshes, levelling off at $p\ge2$ on
   non-matching ones, and still drifting slowly at hex $p=1$ non-matching at $n=16$.
3. **Invertibility of $X$** on general quadrilaterals is measured (table above), not proved.
4. **Not measured:** curved faces (excluded by the Assumption), mixed triangle/quadrilateral
   faces, partial periodicity, finite deformation and plasticity, non-matching meshes whose
   elements do not tend to parallelograms, hex $p=3$ beyond $n=16$ and hex $p=4$ non-matching
   beyond $n=8$.

**Related literature.** Dual multipliers for quadratic elements by basis transformation
(Popp, Wohlmuth, Gee & Wall 2012) and the a priori framework for quadratic elements
(Wohlmuth, Popp, Gee & Wall 2012); higher-order dual multiplier spaces (Lamichhane & Wohlmuth
2002; Lamichhane, Stevenson & Wohlmuth 2005); the dual mortar method and its a priori estimate
(Wohlmuth 2000); the numerical inf-sup test (Chapelle & Bathe 1993). The construction
(9.7a)–(9.7b), LOR-space multipliers made biorthogonal to the order-$p$ shapes without a full
partition of unity, was not found in the sources checked for this section (their full texts
were not available; only their bibliographic records and abstracts were, checked on Crossref).

---

# §10. The hierarchical wirebasket structure and Wohlmuth crosspoint modifications

The dual basis of §7 places nonzero multiplier weight at *every* nonmortar node,
including nodes that are already handled by another condition — a corner node fixed by
an essential (Dirichlet) condition, or an edge node already constrained at the
lower-dimensional edge level. Left unmodified, the multiplier rows for those nodes are
redundant or inconsistent, and the failure is not benign: it produces a *singular*
constraint-block Schur complement, which makes the saddle-point preconditioner
ill-defined (Wohlmuth 2000). The Wohlmuth crosspoint modification repairs this by
adjusting the dual basis on the elements adjacent to crosspoints so that (i) the
redundant multiplier rows are dropped, (ii) partition of unity — hence constant
reproduction and the patch test — is preserved, and (iii) biorthogonality is relaxed
only in a controlled, local way. The crosspoints are organized by a dimensional
hierarchy, the *wirebasket*.

## §10.1 The wirebasket hierarchy

For a box RVE the boundary $\partial\Omega_0$ decomposes into three levels of
geometric entity, and the periodicity is applied level by level so that each level
complements the others without double-constraining any DOF:

- **Corners** — the 8 vertices of the box. These are pinned by essential conditions
  to remove rigid-body translation (and, under full periodicity, rotation): 8 corners
  $\times$ 3 components $=24$ essential TDOFs at full periodicity. In the total-primal
  convention they are pinned to the affine value $v_c=\bar L x_c$ (§5.2).
- **Edges** — the 12 edges of the box. Collectively these form the "wirebasket" (the
  wireframe of the cube). Opposite edges are tied by a 1D (`line-2`) mortar, with the
  corner-end elements modified (§10.2) so the corner DOFs, already pinned, get no
  spurious edge multiplier row.
- **Faces** — the 6 faces of the box. Opposite faces are tied by a 2D mortar
  (`quad-4` on a hex mesh, `tri-3` on a tet mesh), with the edge-adjacent and
  corner-adjacent face elements modified (§10.3) so the edge and corner DOFs, already
  handled at their own levels, get no spurious face multiplier row.

The assignment of which side of each pair is mortar versus nonmortar is made
consistently across levels, so that every boundary DOF is constrained exactly once, at
the lowest-dimensional entity it belongs to (a corner DOF by the corner essential
condition, an edge-interior DOF by the edge mortar, a face-interior DOF by the face
mortar). This "constrain once, at the lowest dimension" rule is the organizing
principle the modifications enforce.

## §10.2 The line-2 modification, derived

Consider a nonmortar edge element whose node 1 is a box corner (an essential DOF,
already pinned) and whose node 2 is an interior edge node. The unmodified `line-2` dual
from §7.3 is $M_1=(1-3\xi)/2$, $M_2=(1+3\xi)/2$. The Wohlmuth-modified dual on this
corner-adjacent element replaces these with
$$
M_1^{\text{mod}}\equiv0,\qquad M_2^{\text{mod}}\equiv1.
\tag{10.1}
$$
That is: the corner node's multiplier is set identically to zero (so it contributes no
constraint row — correct, since the corner is already pinned), and the interior node's
multiplier is set to the constant 1 on this element. Check the three required
properties.

*Partition of unity* is preserved: $M_1^{\text{mod}}+M_2^{\text{mod}}=0+1=1$.

*Constant reproduction* is preserved: a constant field $c$ tested against
$M_2^{\text{mod}}=1$ gives $\int_E c\cdot1\,d\Gamma=c\lvert E\rvert$, the same as
against the original $N_1+N_2=1$ — so a uniform fluctuation still passes the constraint
unchanged, and the patch test still holds.

*Biorthogonality is relaxed in a controlled way*: the modified multiplier is no longer
biorthogonal to the shapes, since $\int_E M_2^{\text{mod}}N_1\,d\Gamma=\int_E
N_1\,d\Gamma=\lvert E\rvert/3\ne0$. This nonzero off-diagonal entry is *intentional* —
it routes the coupling that would have gone to the (now-dropped) corner multiplier into
the interior node's row instead, which is precisely what removes the redundancy with
the corner essential condition. Without the modification, the corner multiplier row,
after the corner column of $C$ is zeroed by the essential condition, would become an
all-zero row; an all-zero constraint row gives the Schur complement $\hat S$ a zero
diagonal entry, and the diagonal-of-Schur preconditioner (§13.2) would divide by zero.
So (10.1) is not a refinement — it is required for a non-singular system (Wohlmuth
2000).

## §10.3 The triangle and quadrilateral face modifications

The same idea extends to the 2D face elements, classified by how the element touches
the face boundary (an edge or a corner of the face). For a `tri-3` **edge-adjacent**
element — one vertex sits on a face-boundary edge and must be dropped (say vertex 1) —
solving the constraints (partition of unity together with the controlled off-diagonal
biorthogonality targets) yields a redistribution of vertex 1's weight onto the other
two:
$$
M_2^{\text{mod}}=\tfrac12+b(\lambda_2-\lambda_3),\qquad
M_3^{\text{mod}}=\tfrac12-b(\lambda_2-\lambda_3),
$$
with the constant $b$ fixed by the target integral; the dropped vertex contributes no
row. For a `tri-3` **corner-adjacent** element (touching a face corner), the involved
vertices' multipliers are set to the constant, in direct analogy with (10.1). The
`quad-4` case uses the tensor-product analogue of the line-2 modification along the
affected edges and at the affected corners. In every case partition of unity and
constant reproduction are preserved (so the patch test is unaffected) and
biorthogonality is relaxed only on the modified boundary-adjacent elements — a
controlled, local, quasi-dual relaxation. At higher order the redistribution must use
the barycentric $P_{p-1}$-reproducing weights described in §8.5 rather than the naive
constant. Under ExaConstit's LOR route the modification acts on each order-$p$ parent
as a whole, with the refined-element edges as the neighbour graph: a dropped unity node
hands its $\psi$ to its kept unity neighbours, and a dropped non-unity node is removed
(§9.7, "Crosspoint modification (§10) with $U$").

## §10.4 The nullspace of C, and what the corner pinning must remove

Two facts about the nullspace of the assembled constraint operator $C$ govern what the
corner pinning is responsible for.

**Constants are not in the nullspace.** A spatially constant field does not satisfy
$Cw=0$ in general, because the periodic constraint relates *opposite faces* to each
other, not a field to itself; a constant produces a nonzero jump structure once the
affine offset is included. This is the algebraic reason the total-primal convention
needs a nonzero right-hand side (§5.2): the affine field $v_{\text{lin}}$ produces
$Cv_{\text{lin}}=g\ne0$.

**Periodic fields that vanish at the corners are in the nullspace.** These are exactly
the admissible fluctuation modes the constraint is meant to permit — they are periodic
(so $C$ annihilates them) and corner-free (so the essential conditions do not touch
them).

Rigid-body *translation* is removed by pinning the corners: pinning any single corner
in all three components suffices to remove translation, and the standard choice pins
all 8 corners to their affine values, which over-determines translation harmlessly and,
at full periodicity, also removes rigid-body rotation as a byproduct of the
multi-corner pinning. Under a *reduced* constraint set (the component-restricted case
of §12), some rotation modes can survive and must be pinned explicitly — a point §12.3
returns to.

> **Sources.** The dual-basis crosspoint modification and its necessity for a
> non-singular Schur complement: Wohlmuth (2000, 2001). The higher-order
> ($P_{p-1}$-reproducing) crosspoint weights: Lamichhane, Stevenson & Wohlmuth (2005);
> the curved-interface treatment of boundary modifications: Flemisch & Wohlmuth (2007).

---

# §11. Matching and non-matching faces

The mortar method exists for non-matching meshes (§1.2), but ExaConstit supports both
matching ("conforming") and non-matching ("non-conforming") periodic face pairs. It
integrates both the same way (the clipping of §11.2); the matching case is a property
the general assembly reproduces and a correctness baseline, not a separate path.

## §11.1 The conforming case and the orientation involution

When the opposite faces match node-for-node, the constraint reduces to the
signed-identity node coupling of §6.5. But even here one geometric
subtlety must be handled correctly: **opposite-normal periodic faces never have the
identity node ordering.** Finite-element face elements are conventionally ordered
counter-clockwise as seen from *outside* the volume. For the $+x$ and $-x$ faces of a
box, "outside" points in opposite directions, so the in-plane node ordering is mirrored
between the two faces. Matching the two faces by physical in-plane position therefore
produces a non-identity permutation: the involution $(0,3,2,1)$ for a `quad`–`quad`
pair (the anti-diagonal node mapping) and $(0,2,1)$ for a `tri`–`tri` pair. This is a
geometric fact of opposite-normal pairs, not a mesh-generator quirk; any
counter-clockwise-from-outward-normal convention produces it.

The correct assembler accounts for this in exactly one place: it maps the nonmortar
reference quadrature point into the mortar element's *own* reference frame through the
permutation-defined affine map (for the $(0,3,2,1)$ involution this swaps the two
in-plane parametric axes), then evaluates the standard mortar shape functions there.
The shape values that come back are *already* indexed by mortar local node, because a
shape function is by definition 1 at its own reference vertex and 0 at the others —
evaluating it in the mortar's frame gives the right value at the right physical point.
**No further reordering of the resulting shape values is needed, and applying one is a
bug.** Applying a *second* permutation to the shape values double-counts the
permutation: the value computed for mortar-local node $\text{perm}[\ell]$ then gets
scattered into the column for mortar-local node $\ell$, which mismatches whenever the
permutation is non-identity. This bug is invisible on the very coarsest mesh — there
every face element is corner-tagged and its modified dual is the constant $M\equiv1$
(§10.2), which makes the row insensitive to how the mortar shape values are permuted
among themselves — and only appears on finer meshes where edge-tagged elements carry
non-constant modified duals; its signature is a constraint-row sum that is off by a
characteristic factor at corner-adjacent rows. The theory point is simply that the
orientation permutation is applied to the *point map*, never twice, and never to the
shape values. ExaConstit never forms an orientation permutation at all: it maps each
quadrature point through the inverse of the mortar element's plane map (§6.4), which
gives each mortar shape value at the right physical point by construction.

## §11.2 The non-conforming case: clipping and the domain split

For non-matching faces the mortar integral $A^m$ (§6.3) must be sub-divided so that the
discontinuities in the mortar shape functions — which occur at mortar-element
boundaries that, on a non-matching mesh, fall in the interior of a nonmortar element —
are integrated exactly. The robust construction is:

1. **Broad phase.** For each nonmortar face element, find the candidate mortar elements
   whose projection overlaps it. ExaConstit uses a rendezvous on a uniform grid of tiles
   per face pair: each pair of overlapping bounding boxes is tested by exactly one tile,
   so the search is not all-pairs, and no tree is built.
2. **Clip.** Clip the nonmortar element against each candidate mortar element to find
   their polygonal overlap, using a convex polygon-clipping algorithm (Sutherland &
   Hodgman 1974); ExaConstit uses Axom's `primal::clip` of the two convex polygons.
3. **Triangulate and integrate.** Fan-triangulate each clipped overlap polygon and
   place a quadrature rule on each sub-triangle. Evaluate the mortar shape at the
   sub-triangle quadrature points mapped into the mortar reference frame (through the
   inverse of the mortar element's plane map), and the nonmortar shape and dual at the
   points mapped into the nonmortar frame.

The structural invariant from §6.4 — the **$D$-versus-$A^m$ domain split** — is now
load-bearing. $D$ is accumulated over each *full* nonmortar element, because the
biorthogonality identity (7.1) holds when the multiplier is integrated against the
shapes over the *whole* element; integrating $D$ piecewise over the clip sub-regions
would break that identity and compound rounding error. $A^m$, by contrast, is
accumulated over the clipped *overlap* sub-regions. The clipped pipeline must preserve
this split as a code-structural property — a separate pass over the full nonmortar
element for $D$, then a pass over its sub-triangles for $A^m$ — not as an
afterthought.

The integrand's polynomial degree on a sub-triangle is re-counted from the parent
element type: a `quad-4` bilinear-times-bilinear product is degree 4 in the
sub-triangle's barycentric coordinates; a `tri-3` linear-times-linear product is degree
2. Under-integrating here silently degrades the constraint, so the degree count is part
of the specification. ExaConstit uses MFEM's triangle rules of degree
$\max(8,\,2p+4)$ on each overlap triangle and rules of degree $\max(6,\,2p+2)$ on the
whole non-mortar element for $D$, which cover these degrees with margin.

Correctness on a non-matching mesh is checked by two *reference-free* properties of the
resulting discrete mortar projection $P_{\text{proj}}=D^{-1}A^m$ (the operator that
maps mortar nodal values to the equivalent nonmortar values): **constant reproduction**,
$P_{\text{proj}}\mathbf 1=\mathbf 1$ (equivalently the row-sum identity $A^m\mathbf
1=D\mathbf 1$, which fails immediately if the clipping missed or double-counted any
sub-region), and **linear reproduction**, $P_{\text{proj}}$ reproduces any in-plane
linear field exactly (which fails if any inverse map or sub-triangle Jacobian is
wrong). These two checks need no reference solution and localize most clipping bugs.
On matching meshes the clipped assembly must also reproduce the signed-identity
structure of §6.5: ExaConstit's tests check that periodic fields satisfy $Cu=0$ there.

## §11.3 Higher order together with non-conforming

The higher-order non-conforming case is the composition of §9 (LOR) and §11.2
(clipping): both are present at once. There is one path: the order-$p$ dual (§9.7) is
integrated on the clipped LOR overlaps. So "higher-order on a non-matching
grain-resolved mesh," the realistic production case, is handled by the two mechanisms
acting in series, with no special path. Its measured convergence (§9.7, "Convergence"):
optimal for $p\le2$ on non-matching faces, capped near $h^2$ in $H^1$ for $p\ge3$ by an error
along the non-matching box edges.

> **Sources.** Convex polygon clipping for the overlap integration: Sutherland & Hodgman
> (1974). Segment/segment mortar integration and its accuracy requirements: Puso (2004);
> Puso & Laursen (2004); the element-vs-segment integration trade-off is analyzed by
> Farah, Popp & Wall (2015). Triangle quadrature rules: Dunavant (1985).

---

# §12. Component-restricted and partially-periodic constraints

Full periodicity ties all three face pairs in all three components — the right default
for a fully-periodic microstructure, but the *wrong* default for several legitimate
loading protocols. ExaConstit therefore supports a per-pair, per-component constraint
filter, allowing fewer or varying DOFs to be tied. This is a first-class capability of
the formulation, not an implementation convenience.

## §12.1 Why partial periodicity is needed

Three concrete protocols require less than full periodicity:

- **Patch tests with free transverse contraction.** Uniaxial tension along one axis
  with the transverse directions free to contract by the Poisson effect: the load axis
  is tied, but tying the transverse components would prevent the contraction and
  corrupt the test.
- **Partially-periodic laminates.** A layered microstructure that is periodic in-plane
  but free in the through-thickness direction.
- **Mid-simulation constraint relaxation.** A load schedule that changes the
  periodicity status after a critical event — for instance releasing a constraint
  after the onset of localization, to study post-bifurcation response.

## §12.2 The two-axis filter

The filter has two orthogonal mechanisms, applied jointly. A **pair filter** governs
whole geometric groups: a face mortar pair is active if and only if its axis is among
the active axes, and an edge mortar group is active if and only if *both* of its
perpendicular axes are active. The edge rule is conservative for a structural reason —
the codimension-2 edge coupling assumes both perpendicular directions are periodic; a
single-perpendicular-axis edge would need a partial-edge code path that does not exist,
so the conservative choice is to drop the whole edge group if either perpendicular axis
is inactive. A **component filter** is finer-grained: within an active pair, the
constraint row for spatial component $c$ is emitted only if component $c$ is active. A
given constraint row survives if and only if it passes *both* filters — its geometric
pair is active and its spatial component is active.

With a code per face pair, the rule is applied per component: the edge group parallel
to axis $a$ ties component $c$ if and only if both face pairs perpendicular to $a$ tie
$c$. Where an edge group does not tie $c$, the face rows tie the face perimeter in $c$
themselves (the perimeter nodes keep their face multipliers); nothing is left
unconstrained.

The active set is specified per face-attribute group with a packed component code, the
same codes ExaConstit uses for every essential boundary condition (`essential_comps`,
decoded by `BCData::GetComponents`): 0=none, 1=X, 2=Y, 3=Z, 4=XY, 5=YZ, 6=XZ, 7=XYZ,
decoded to a component mask; both halves of
every active pair must be listed, with a pair-completeness check that aborts otherwise.
An empty specification synthesizes full periodicity, reproducing the fully-constrained
default exactly, so existing fully-periodic inputs need no changes.

## §12.3 Consequences for corner pinning and rigid-body modes

Under a reduced specification the corner pinning must change. An *anchor* corner (the
one at the minimum coordinate in every axis) is pinned in all three components
unconditionally, which removes rigid-body translation regardless of which pairs are
active. The remaining corners are pinned in every component that some face pair ties
(each corner touches one face of every pair, so no further condition is needed). A value
an ordinary velocity BC (`velocity_bcs`) sets on a corner takes precedence over the pin.
This is enough to remove translation in every case. Rotation is a different matter.
The rigid rotation about axis $a$ moves only the two other velocity components $b$ and $c$.
A component that is active on any face pair is pinned at every corner, which already blocks
every rotation that moves it. So a rotation about $a$ survives only when **neither $b$ nor $c$
is active on any pair** and no other boundary condition table fixes either of them. That is a
specification with a single active component, such as X-only, with nothing else on $y$ and
$z$. Any specification with two or more active components is rotation-free.

The symptom of a surviving rotation would be a singular saddle-point system and Newton
stagnation, rather than a clean error. The code therefore detects these cases at assembly
(one reduction of three flags) and adds one corner pin per free rotation: component $c$ at
the corner one box length from the anchor along $b$, set to its affine value like every
corner pin. That is a 3-2-1 support of the remaining rigid motion. Component $c$ has no
active constraint rows, so the extra pin never conflicts with $C$. It also costs nothing at
run time.

## §12.4 Operational note on mid-run changes

Changing the active specification mid-run re-assembles $C$ from the element integrals
kept since setup (no new search, no re-integration), recomputes the corner pins and the
three vectors $G_k=CX_k$ of the right-hand side, keeps the multipliers of the rows that
remain, and starts the step with the warm start of §13.4. The filter changes only
*which* rows are emitted; the underlying reference integrals (configuration-blind,
§3.3) are untouched. hypre builds the communication of the new $C$ from its nonzeros,
so a reduced specification also communicates less. The same path handles a change of
the ordinary velocity BCs on the non-periodic faces.

> **Sources.** This component-restriction capability is an ExaConstit design feature
> driven by the homogenization protocols above; the underlying mortar and corner-pinning
> theory it builds on is Wohlmuth (2000, 2001) and the homogenization framing of Miehe
> (2003) and Lopes, Ferreira & Andrade Pires (2021).

---

# §13. The saddle-point system and its solution

Embedding the periodicity constraint into equilibrium with Lagrange multipliers
produces, at each Newton iteration of each load step, a block linear system of
*saddle-point* type. This section sets up that system, explains why it is indefinite
and which Krylov methods are admissible, derives the block preconditioner, and works
out the between-step warm-start projection in full.

## §13.1 The block system and the combined residual

Discretizing the mixed weak form (6.1) and linearizing about the current iterate gives
the Newton step
$$
\begin{bmatrix}K&C^T\\ C&0\end{bmatrix}
\begin{bmatrix}\delta v\\ \delta\lambda\end{bmatrix}
=-\begin{bmatrix}r_K\\ r_\lambda\end{bmatrix},
\tag{13.1}
$$
with the pieces defined as follows. $K\in\mathbb R^{n_u\times n_u}$ is the tangent
stiffness ($n_u$ = number of displacement/velocity TDOFs) — for linear elasticity the
elastic stiffness, in production the consistent crystal-plasticity tangent. $C\in\mathbb
R^{n_\lambda\times n_u}$ is the constraint operator of §6 ($n_\lambda$ = number of
multiplier rows), and $C^T$ its transpose. The zero block in the $(2,2)$ position
reflects that the periodicity constraint carries no compliance term of its own (it is a
pure kinematic tie; a stabilized contact formulation would instead place a small
negative-definite block there). The unknowns are the Newton increments $\delta v$ in
the velocity and $\delta\lambda$ in the multiplier. The right-hand side is built from
the two residuals: the **equilibrium residual** $r_K=F_{\text{int}}(v)+C_e^T\lambda$
(the out-of-balance force, including the constraint reaction $C_e^T\lambda$; at
equilibrium $F_{\text{int}}=-C_e^T\lambda$) and the
**constraint residual** $r_\lambda=Cv-g$ (the amount by which periodicity is currently
violated).

Two practical points about convergence testing. First, the Newton convergence test
must use the **combined** residual $\sqrt{\lVert r_K\rVert^2+\lVert r_\lambda\rVert^2}$
— testing $\lVert r_K\rVert$ alone would let Newton declare convergence with the
constraint still violated. Second, $r_K$ *must* include the $+C_e^T\lambda$ reaction
term: at equilibrium the internal force is balanced by the constraint reaction,
$F_{\text{int}}=-C_e^T\lambda$, not by zero, so a residual that omits $C^T\lambda$ would
never drop to zero and Newton would stagnate at the problem's natural force scale.

## §13.2 Indefiniteness and the choice of Krylov method

The matrix in (13.1) is symmetric (when $K$ is symmetric) but **indefinite** — it has
eigenvalues of both signs, because the zero $(2,2)$ block prevents it from being
positive definite. The immediate consequence is that **the conjugate gradient method
(CG) cannot be used**: CG assumes positive definiteness and breaks down or diverges on
an indefinite system. The admissible Krylov methods (Benzi, Golub & Liesen 2005) are:

- **MINRES** (minimal residual) — the method of choice for a *symmetric* indefinite
  system. It uses a short three-term Lanczos recurrence, so it needs only a fixed,
  small number of stored vectors regardless of iteration count, and its residual norm
  decreases monotonically. It is the natural choice when $K$ is symmetric (associated
  flow, symmetric elastic tangent).
- **GMRES** (generalized minimal residual) — required when $K$ is *non-symmetric*,
  which is the production-relevant case: a non-associated crystal-plastic flow rule
  produces a non-symmetric consistent tangent, and so do anisotropic or
  kinematic-hardening tangents. GMRES handles non-symmetry robustly, at the cost of
  storing a growing Krylov basis (controlled by restarting).
- **BiCGStab** (stabilized biconjugate gradient) — a non-symmetric alternative with
  short recurrences (constant memory, unlike GMRES), but with a non-monotone residual
  that makes its convergence harder to diagnose. A fallback rather than a default.

The symmetry of $K$ is therefore not incidental information — it determines the
admissible solver. This matters acutely for the augmented system of §14: a
non-symmetric $K$ makes the augmented operator $K_\gamma$ non-symmetric, which
*mandates* GMRES; using MINRES or CG there would fail. With the saddle-point
formulation ExaConstit accepts MINRES, GMRES and BiCGSTAB (the user's choice) and
refuses only CG. It does not validate the pairing further: it does not detect a
non-symmetric tangent, and it does not refuse MINRES with a preconditioner that is not
symmetric positive definite (AMGF). Choosing MINRES with a non-symmetric tangent or with
AMGF is the user's responsibility; material models that are non-symmetric in theory are
often symmetric in practice, so the choice is left open, but no validation backs it.
The default formulation is not the saddle-point one but the condensation of §14.7, which
gives a symmetric positive definite system for a symmetric $K$ and admits CG. Finally, the inner Krylov solve is run in non-iterative mode
(zero initial guess for the *increment* $\delta v,\delta\lambda$), which is correct
because the increment bears no relation to the previous Newton iterate's increment; the
between-step warm-start (§13.4) operates at the field level, a different thing.

## §13.3 The block preconditioner and the Schur complement

An indefinite Krylov method still needs a good preconditioner to converge in a
practical number of iterations. The natural choice is **block-diagonal**:
$$
P^{-1}=\begin{bmatrix}M^{-1}(K)&0\\0&\hat S^{-1}\end{bmatrix},
\qquad \hat S=C K^{-1}C^T,
$$
where $M^{-1}(K)$ is an approximate inverse of the stiffness block and $\hat S$ is the
**dual Schur complement** — the operator that, after eliminating $\delta v$ from
(13.1), governs the multiplier. Physically $\hat S$ is the compliance of the
constraint modes (how much the multipliers move per unit constraint force). The exact
$\hat S$ is dense and expensive, so two approximations are made.

For the multiplier block, $\hat S$ is replaced by its diagonal, which is cheap
*because* the dual basis made $D$ diagonal (§7.5). The diagonal is computed without
ever forming $\hat S$: the constraint operator exposes a weighted-row-square-sum
operation $\text{out}_i=\sum_j C_{ij}^2\,w_j$, which with the weights $w=\mathrm{diag}(K)^{-1}$
returns exactly the diagonal of $C\,\mathrm{diag}(K)^{-1}C^T$. This is parallel-safe
precisely because the dual basis gives $C$ a predictable, local sparsity pattern.

For the stiffness block, $M^{-1}(K)$ is the diagonal of $K$ (Jacobi) at small scale —
extracted through the operator's diagonal-assembly interface, which works uniformly
across the partial-, element-, full-, and Hypre-matrix forms of $K$ — and at production
scale an algebraic-multigrid (AMG) V-cycle on the $K$ block (Henson & Yang 2002). The
AMG is told the displacement has three components per node, so it coarsens node-wise
rather than fragmenting the components, but it deliberately does *not* inject the
elastic rigid-body modes (the reason is §14.4). The operator $K$ is consumed only
through its apply and diagonal interfaces, never necessarily assembled into a global
sparse matrix — which is what preserves the GPU-resident assembly paths — and the
constraint operator is matrix-free in the same sense.

ExaConstit uses the block-diagonal form for MINRES and a block upper-triangular form for
GMRES (§14.2). $\hat S$ is computed as one product of the entrywise square of $C_e$ with
$1/\mathrm{diag}(K_e)$. With full assembly the velocity block is preconditioned through
the assembled augmented matrix $K_\gamma$ (§14.2); with EA / PA $K$ is used only through
its action and diagonal (or node blocks). In both cases the velocity-block
preconditioner is wrapped in the rigid-mode correction of §14.8.

## §13.4 Between-step warm-starting, derived

Because the constraint geometry does not change between load steps (it is
configuration-blind, §3.3) while the macroscopic loading advances, the previous step's
converged state is a natural starting point for the next step's Newton iteration — but
it is *misaligned*: the corner DOFs must jump to their new affine values
$\bar L^{(n+1)}x_c^{(n+1)}$, while the free DOFs still sit at their step-$n$ values.
Starting Newton cold from this misaligned state risks an out-of-basin first iterate
(for a hyperelastic or crystal-plastic material, possibly a non-physical state with
$\det F\le0$ that crashes the constitutive integrator). The warm-start projects the
boundary-condition change through the previous-step tangent to produce a consistent
initial iterate. Here is the derivation.

Write the change in the essential (corner) values as $\delta_F$: a vector that is zero
everywhere except at the essential TDOFs, where it equals
$\delta_F=v^{(n+1)}_{\text{ess}}-v^{(n)}_{\text{ess}}$ (the corner jump). Decompose the
sought Newton increment as $\Delta v=\delta_F+\Delta\tilde v$, where $\Delta\tilde v$ is
the free-DOF correction (zero at the corners, since $\delta_F$ already supplies the full
corner change). The unknowns are the total velocity and the multipliers (§5.2), so the
step-$n$ state enters with its reaction. Linearizing equilibrium about
$(v^{(n)},\lambda^{(n)})$, with leftover internal-force residual $R^{(n)}$ (zero if step $n$
converged cleanly),
$$
R^{(n)}+C_e^T\lambda^{(n)}+K(\delta_F+\Delta\tilde v)+C_e^T\Delta\lambda=0
\quad\Longrightarrow\quad
K_e\,\Delta\tilde v+C_e^T\Delta\lambda=-\big(R^{(n)}+K_{\text{full}}\,\delta_F+C_e^T\lambda^{(n)}\big).
\tag{13.2a}
$$
The constraint of the new step is $C v=g^{(n+1)}$, and $g$ changes from step to step
(§5.2), so $C v^{(n)}=g^{(n+1)}$ does not hold. Linearizing $C(v^{(n)}+\delta_F+\Delta\tilde v)=g^{(n+1)}$,
with $C\,\Delta\tilde v=C_e\,\Delta\tilde v$ because $\Delta\tilde v$ is zero at the corners,
$$
C_e\,\Delta\tilde v=-\big(C(v^{(n)}+\delta_F)-g^{(n+1)}\big).
\tag{13.2b}
$$
Stacking (13.2a)–(13.2b) gives the warm-start solve
$$
\begin{bmatrix}K_e&C_e^T\\ C_e&0\end{bmatrix}
\begin{bmatrix}\Delta\tilde v\\ \Delta\lambda\end{bmatrix}
=-\begin{bmatrix}R^{(n)}+K_{\text{full}}\,\delta_F+C_e^T\lambda^{(n)}\\ C(v^{(n)}+\delta_F)-g^{(n+1)}\end{bmatrix}.
\tag{13.2c}
$$
The code (`SolvePeriodicWarmStart`, called from `SystemDriver::SolveInit`) solves this system
for the negated increments: it
uses ExaConstit's sign convention, with the right-hand side unnegated. It then sets
$v=v^{(n)}-(\ldots)$ and $\lambda=\lambda^{(n)}-(\ldots)$. The corner entries get their new
values in the following velocity update.

The **same full-versus-eliminated distinction as §5.3 appears here**, for the same
reason: the top-left block uses the corner-eliminated $K_e$ (with the corner Dirichlet
built into its identity rows), but the term $K\,\delta_F$ on the right-hand side must be
formed with the *full, un-eliminated* $K_{\text{full}}$ — because $\delta_F$ is nonzero
at the corners, and the coupling $K_{uc}\,\delta_{F,c}$ between free rows and the corner
jump is precisely the change in free-row residual the warm-start must capture. Forming
it with $K_e$ would zero that coupling (the $K_{uc}$ block is gone) and leave a spurious
residual that drives the free DOFs the wrong way, exactly the failure analyzed in §5.3.
The implementation realizes the $K_{\text{full}}\,\delta_F$ action by temporarily
emptying the operator's essential-TDOF list (so the full operator is applied), then
restoring the list and zeroing the corner entries of the result. The warm-start initial
iterate is then $v^{(n+1,0)}=v^{(n)}+\delta_F+\Delta\tilde v$, with the corners exactly
at their new affine values and the free DOFs projected to approximate consistency. For
a *linear* $K$ this projection is the exact step (Newton then has nothing left to do).
For a *nonlinear* $K$ it is a first-order predictor built on the previous step's tangent,
and how much it helps depends on how well that tangent describes the new load.

**When ExaConstit runs it.** Only with `[Solvers.NR] periodic_warm_start = true`. By default
(`false`) a step on which the boundary conditions change starts cold: from the previous
converged velocity with the new corner values (and `velocity_bcs` values) and the previous
multipliers, and `SystemDriver::SolveInit` does nothing for a periodic run. With the option on,
`SolveInit` runs the warm start at every step on which the boundary conditions change, step 1
(from rest) included. If that step fails to converge (or its linear solve fails, as in the
rigid-mode check of §14.8), it is first retried once at the same $\Delta t$ with a cold start
(the multipliers from before the warm start); if that fails too, it is retried at a smaller
$\Delta t$ as any failed step, with the warm start repeated at the retry's $\Delta t$ (it
depends on $\Delta t$). The log says which start converged (`Periodic warm start step
converged: ...`).

**Measured effect.** Five decks with the same three-change load path (changes at steps 1, 4
and 7: tension along $z$, $xy$ shear, compression along $z$), each run with the warm start and
with it switched off (a cold start, as above; measured with a temporary switch in a scratch
build, before the option and the cold-start retry existed). Newton iterations at the change steps, summed over all attempts of the step:

| deck | step 1 warm / cold | step 4 warm / cold | step 7 warm / cold |
|---|---|---|---|
| $5^3$ RVE, 125 Voce grains, EA, MINRES, condensed | 4 / 17 | 4 / 5 | 8, diverged; retried at $\Delta t/4$: 4, then 3 sub-steps of 3 / 6 |
| the same, FULL assembly, CG + AMG, condensed | 4 / 17 | 4 / 5 | diverged; run aborted at iteration 18$^\dagger$ / 6 |
| the same, saddle point, GMRES | 4 / 17 | 4 / 5 | 25, diverged; retried at $\Delta t/4$: 4, then 3 sub-steps of 3 / 6 |
| $20^3$ polycrystal, 1000 grains, 4 ranks | 9 / **6** | 5 / 6 | 10 / **7** |
| $5^3$ RVE with at most 3 Newton iterations, automatic $\Delta t$ | 6 in 2 attempts / 12 in 4 attempts | 2 / 6 in 2 attempts$^*$ | 2 / 3$^*$ |

$^*$ After step 1 the two runs of the last deck have different $\Delta t$ histories, so these
two columns do not compare like with like. $^\dagger$ Fixed since: the failure now fails the
step, and the cold-start retry converges it.

So the warm start saved most at step 1 on the small RVEs (4 instead of 17 iterations) and
one iteration at the tension-to-shear change, but the cold start needed *fewer* iterations on
the polycrystal at steps 1 and 7. At the shear-to-compression reversal (step 7) the warm
start's first attempt diverged on all three $5^3$ decks (the same predictor in each: the
initial residual is identical); the two element-assembly decks recovered through a retry at a
quarter of the step, the FULL-assembly deck did not: the diverging iterate made the condensed
operator indefinite and the rigid-mode correction (§14.8) aborted the run before the retry
could start. The cold start took 6 iterations there, without a retry. Where the two runs
take the same steps their final average stresses agree to about 8 digits; where a retry
changed the step sequence they differ by 1–2 % (path-dependent plasticity).

Hence the default. The warm start is not a reliable saving: it saved iterations on the small
RVEs at the first step and at a change that continues the deformation, but it needed more on
the 1000-grain polycrystal, the case closest to production use, and it overshot at the load
reversal of every $5^3$ deck, where the previous step's tangent no longer describes the
response. So it is opt-in, for runs where it is measured to help (e.g. many steps from rest on
a small RVE), and a failed warm start costs one cold-start attempt at the same $\Delta t$ before
any $\Delta t$ cut. The FULL-assembly abort was a defect of the rigid-mode correction's
positive-definiteness check, which stopped the run instead of failing the step; it now fails
the step (§14.8). Supporting
all of this is a reference-frame discipline: any post-processing or visualization that
warps the mesh nodes must restore the reference configuration afterward, or the affine
field $u_{\text{lin}}=(\bar F-I)X$ gets re-applied to already-displaced coordinates and
grows spuriously step over step.

> **Sources.** Saddle-point structure, indefiniteness, and Krylov choice: Benzi, Golub
> & Liesen (2005); the constraint-preconditioning literature, e.g. Keller, Gould &
> Wathen (2000) and Murphy, Golub & Wathen (2000); the iterative-methods background of
> Saad (2003) and Trefethen & Bau (1997). Algebraic multigrid for the stiffness block:
> Henson & Yang (2002). The block preconditioning of saddle systems from mortar contact
> specifically: Wiesner et al. (2021).

---

# §14. Augmented-Lagrangian reformulation and AMG-with-filtering

The block-diagonal preconditioner of §13.3, with a diagonal approximation of the Schur
complement, is robust but can be slow on heterogeneous polycrystals: the Krylov
iteration count runs high, and the two residual blocks are badly imbalanced (the
equilibrium residual $\lVert r_K\rVert$ can exceed the constraint residual $\lVert
r_\lambda\rVert$ by one to six orders of magnitude). Two related techniques address
this — the augmented-Lagrangian reformulation, which repairs the Schur block, and
AMG-with-filtering, which repairs the stiffness block near the constraint boundary.
ExaConstit's default is the condensation of §14.7, which removes the multipliers from
the linear solve and works with every Krylov solver and preconditioner; the augmented
Lagrangian and AMGF (§14.1–14.3) are available on the saddle-point formulation and were
slower in the measurements.

## §14.1 The Powell–Hestenes augmented Lagrangian, derived

Augment the Lagrangian with a quadratic constraint-penalty term:
$$
L_\gamma(v,\lambda)=f(v)+\lambda^T(Cv-g)+\tfrac{\gamma}{2}\lVert Cv-g\rVert^2,
$$
where $f(v)$ is the (possibly nonlinear) strain energy, $\lambda^T(Cv-g)$ is the usual
multiplier coupling, $\tfrac{\gamma}{2}\lVert Cv-g\rVert^2$ is the penalty on constraint
violation, and $\gamma>0$ is the augmentation parameter. The construction is
simultaneously a Lagrangian and a penalty method, but with the **Powell–Hestenes
insight** (Hestenes 1969; Powell 1969) that the multiplier $\lambda$ is *retained* as a
genuine unknown, not eliminated. The payoff is that at the solution the constraint is
satisfied ($Cv-g=0$), so the penalty term vanishes and $L_\gamma$ agrees with the
unaugmented Lagrangian *for any value of $\gamma$* — the augmentation adds curvature in
the constraint-violating directions without biasing the solution. (Pure penalty, which
*does* eliminate $\lambda$, reaches the true solution only as $\gamma\to\infty$ and
wrecks the conditioning on the way; it is not used here.)

Taking the stationarity conditions of $L_\gamma$ — the KKT conditions for the augmented
problem — and linearizing for the Newton step gives
$$
\begin{bmatrix}K+\gamma C^TC&C^T\\ C&0\end{bmatrix}
\begin{bmatrix}\delta v\\ \delta\lambda\end{bmatrix}
=-\begin{bmatrix}r_K+\gamma C^Tr_\lambda\\ r_\lambda\end{bmatrix}.
\tag{14.1}
$$
Comparing with the unaugmented system (13.1): **only the $(1,1)$ block changes**, from
$K$ to the augmented stiffness $K_\gamma:=K+\gamma C^TC$; the off-diagonal blocks
$C,C^T$ and the zero $(2,2)$ block are unchanged, the multiplier $\lambda$ is still a
primary unknown, and the right-hand side picks up a $\gamma C^Tr_\lambda$ term.
Mechanically, $\gamma C^TC$ is a set of stiff springs of stiffness $\gamma$ that resist
constraint violation: on the constraint-satisfying subspace (the nullspace of $C$) they
contribute nothing, while on the constraint-violating subspace (the range of $C^T$)
they add energy proportional to the *square* of the violation. Because those springs
act only on the small constraint-mode subspace, $K_\gamma$ stays well-conditioned on the
overwhelming majority of DOFs even for large $\gamma$.

## §14.2 The central Schur identity and the trivial multiplier preconditioner

The reason the augmentation helps the *solver* (not just the formulation) is an exact
identity for the augmented Schur complement. Let $\hat S=CK^{-1}C^T$ be the unaugmented
dual Schur complement (§13.3) and $\hat S_\gamma=CK_\gamma^{-1}C^T$ the augmented one.
Applying the Sherman–Morrison–Woodbury matrix-inversion identity to
$K_\gamma^{-1}=(K+\gamma C^TC)^{-1}$ and substituting yields the remarkably clean result
$$
\hat S_\gamma^{-1}=\hat S^{-1}+\gamma I,
\tag{14.2}
$$
where $I$ is the identity on the multiplier space. In words: the inverse of the
augmented Schur complement is the inverse of the unaugmented one plus a $\gamma$-scaled
identity. The practical consequence is large. For sufficiently large $\gamma$ the
$\gamma I$ term dominates $\hat S^{-1}$, so the *trivial* preconditioner
$P_\lambda^{-1}=\gamma I$ approximates $\hat S_\gamma^{-1}$ with relative error of order
$\lVert\hat S^{-1}\rVert/\gamma=O(1/\gamma)$ — and is exact in the limit. The hard part
of saddle-point preconditioning (approximating the dense $\hat S^{-1}$) is thereby
replaced by a scalar multiply, at the price of having to precondition the modified
$(1,1)$ block $K_\gamma$ instead of $K$. The full augmented preconditioner is
$$
P_\gamma^{-1}=\begin{bmatrix}M_{\text{AMGF}}^{-1}(K_\gamma)&0\\0&\gamma I\end{bmatrix},
$$
with $M_{\text{AMGF}}^{-1}(K_\gamma)$ the AMG-with-filtering approximation of §14.3. A
good value of $\gamma$ sits where $K$ and $\gamma C^TC$ have comparable scale,
$$
\gamma=\alpha\,\frac{\operatorname{tr}(K)/n_u}{\operatorname{tr}(C^TC)/n_\lambda},
\qquad \alpha\in[0.1,10],
$$
computed once per step ($\alpha=1$ a reasonable default), where $\operatorname{tr}$
denotes the matrix trace and the ratio balances the average diagonal scale of the
stiffness against that of the constraint springs. Because $K_\gamma$ is non-symmetric
whenever $K$ is (non-associated flow), the augmented system is solved with GMRES (the
user's choice; see §13.2). For a single linearized Newton step
the inner solve returns the exact $(\delta v,\delta\lambda)$ with no outer
Powell–Hestenes multiplier iteration; that outer iteration is needed only if the inner
solve is deliberately under-resolved.

### In practice: what ExaConstit implements

In practice ExaConstit uses the augmentation only inside the preconditioner. The system
solved is the unaugmented (13.1); for GMRES the augmentation enters through the
equivalence $TJ=\begin{bmatrix}K_\gamma&C_e^T\\C_e&0\end{bmatrix}$ with
$T=\begin{bmatrix}I&\gamma C_e^T\hat S^{-1}\\0&I\end{bmatrix}$, which holds because the
$C_e$ rows are satisfied exactly, so both systems have the same solution.

The augmentation is weighted:
$$
K_\gamma=K_e+\gamma\,C_e^T\hat S^{-1}C_e,\qquad
\hat S=\mathrm{diag}\big(C_e\,\mathrm{diag}(K_e)^{-1}C_e^T\big).
$$
The weight gives the added term the local scale of $K$, so $\gamma$ is dimensionless and
independent of the length unit, the stiffness and the element size (graded meshes). The
trace-ratio formula above is not used. The default is $\gamma=3$ (the
`periodic_augmentation` option, $\ge0$), chosen from the preconditioner study shown in
the two figures below.

With this weighting the identity (14.2) reads $S_\gamma^{-1}=S_0^{-1}+\gamma\hat S^{-1}$
(Sherman–Morrison, $S_0=C_eK_e^{-1}C_e^T$), and the applied multiplier blocks are
$\gamma\hat S^{-1}$ for MINRES (block diagonal; Golub, Greif & Varah 2005) and
$-(1+\gamma)\hat S^{-1}$ for GMRES (block upper-triangular; Benzi & Olshanskii 2006),
not $\gamma I$. The augmentation needs an assembled $K$ (full assembly); with element or
partial assembly $\gamma=0$.

![Total Krylov iterations against the augmentation γ, single crystal on a 4³ mesh](periodic_bcs_figures/prec_gamma_moderate.png)

The first figure plots the total Krylov iterations of a 10-step single-crystal run on a
$4^3$ mesh against $\gamma$ for the AMG, ILU, L1GS, Chebyshev and Jacobi preconditioners,
with GMRES (left) and MINRES (right); with GMRES, AMG, L1GS and Chebyshev reach their
fewest iterations at $\gamma=3$, and ILU keeps improving with larger $\gamma$.

![Total Krylov iterations against the augmentation γ, 1000-grain RVE on a 10³ mesh](periodic_bcs_figures/prec_gamma_grains1000.png)

The second figure is the same study on a 1000-grain RVE ($10^3$ hexahedra, 5 steps),
where grey rings mark runs in which some linear solves hit the iteration cap or Newton
failed; with GMRES, AMG and L1GS are fastest at $\gamma=3$, ILU converges reliably only
at $\gamma=1$, and Chebyshev and Jacobi stall at every $\gamma$.

## §14.3 AMG with filtering on the stiffness block

The augmentation fixes the multiplier (Schur) block; AMG-with-filtering (AMGF) fixes
the conditioning of the stiffness block near the constraint boundary. AMGF
(Petrides et al. 2025) augments a standard algebraic-multigrid V-cycle with an *exact
direct solve on a small problematic subspace* — here, the displacement DOFs adjacent to
the periodicity boundary. In ExaConstit the subspace is every velocity DOF the constraint
couples (the box surface): 45 % of $n_u$ on a $10^3$ hex mesh, about $6/n$ of $n_u$ on an $n^3$
mesh for large $n$ (5 % only from $n\approx120$). Let $\Pi_{\text{sub}}$ be the
Boolean operator that injects that subspace (a tall matrix with one unit entry per
subspace DOF). The filtered subspace operator $\Pi_{\text{sub}}^TA\,\Pi_{\text{sub}}$ is
just the *principal submatrix* of $A$ on those DOFs (for the augmented block,
$\Pi_{\text{sub}}^TK_\gamma\Pi_{\text{sub}}=\Pi_{\text{sub}}^TK\Pi_{\text{sub}}+\gamma(C\Pi_{\text{sub}})^T(C\Pi_{\text{sub}})$,
assembled by two sparse products and a sum). The Petrides condition-number theorem
bounds the preconditioned condition number by $2(\beta+3)$, where $\beta$ depends *only*
on the AMG quality on the bulk operator with the boundary subspace filtered out. The
bound is *additive* in this sense: the boundary modes are handled exactly by the direct
solve, so only the bulk AMG quality enters $\beta$, and the troublesome
boundary-adjacent modes no longer pollute the bound. The direct solve on the small
subspace uses a sparse direct solver; the chosen backend is the native parallel direct
solver wrapping SuperLU_DIST. (MUMPS is rejected for lack of GPU support; STRUMPACK is
the documented backup.) The subspace factorization is computed once per Newton iteration
(the matrix changes with the tangent) and reused across that iteration's Krylov iterations.
Its column ordering (minimum degree on $A^TA+A$) is computed at the first factorization of
each time step and kept for the rest of the step while the pattern does not change, so that
a step's factors depend only on that step's matrices and a restarted run continues
bitwise. Without ParMETIS,
SuperLU_DIST gathers the subspace pattern on every rank to order it, which makes the direct
solve the part that scales worst (phase 6 measurements).

ExaConstit pursues two of the four integration paths tabulated in §0.2. **Path A** —
AMGF on $K$ — is the lower-risk infrastructure step: it tests whether the stiffness
block is the bottleneck, without yet introducing the augmentation. **Path D** — the
augmented Lagrangian (14.1) with AMGF on $K_\gamma$ — is the performance target: it
simultaneously repairs the stiffness-block conditioning (AMGF), the Schur-block
conditioning (the $\gamma I$ identity of (14.2)), and the residual imbalance (§14.5),
with a goal of tens of Krylov iterations per Newton step rather than the
thousands-to-tens-of-thousands the baseline can require on hard heterogeneous problems.
In the measurements Path D was slower and larger than the default Path E (§14.7) at
every size, so it is available but not recommended.

## §14.4 Why the AMG configuration omits the rigid-body modes

A point that is easy to get backwards. The deployed AMG configuration deliberately does
*not* enable the elasticity rigid-body-mode option, even though that option gives a
large convergence improvement on *pure-elasticity* benchmarks (Baker, Kolev & Yang 2010
report an asymptotic per-V-cycle convergence factor of about $\rho=0.07$ with the modes
versus $0.31$ without, on linear elasticity). On nonlinear crystal plasticity, injecting
the modes is counterproductive — empirically it drives the *outer* Newton iteration to
diverge once plastic flow initiates. The structural reasons are two. First, the
rigid-body modes are computed once at AMG setup from the undeformed coordinates and then
frozen; as plastic deformation accumulates and redirects the algebraically-smooth
near-null-space of the operator, the frozen elastic modes become progressively
unrepresentative. Second, the least-squares interpolation built on elastic rigid-body
modes is a poor model of the plastic operator. The robust configuration instead simply
informs AMG of the three-component system structure (so it coarsens node-wise), uses a
conservative strength-of-connection threshold, and combines an $\ell_1$-symmetric
Gauss–Seidel smoother with a Schwarz smoother on the finest levels — a combination that
converges across the whole plastic deformation history. AMGF *wraps* this configuration
unchanged; it does not modify the bulk-AMG tuning. (ExaConstit uses MFEM's systems
options with the velocity's component map, and for periodic RVEs a leaner hierarchy,
`SystemsBoomerAMG::SetPeriodicCoarsening()`: strength threshold 0.25 and, with hypre on
the CPU, aggressive coarsening on the finest level with at most three interpolation
entries per row; with hypre on a GPU only the threshold. The smoothers are MFEM's
defaults. Instead of AMG's rigid-body-mode option, the rigid body modes enter through
the coarse correction of §14.8, rebuilt from the current tangent at every Newton
iteration.)

## §14.5 The residual-imbalance problem and block scaling

The imbalance $\lVert r_K\rVert\gg\lVert r_\lambda\rVert$ is structural, not
accidental. The equilibrium residual $r_K$ is a *force* residual that accumulates
contributions from every interior integration point, so its norm scales roughly like
$\sqrt{n_u}$ times a per-point material residual. The constraint residual $r_\lambda$ is
a *kinematic* residual measuring periodicity violation on the boundary only, and it is
small because periodicity is nearly satisfied at the previous iterate. A joint
convergence test on $\sqrt{\lVert r_K\rVert^2+\lVert r_\lambda\rVert^2}$ is therefore
dominated by $r_K$ and over-solves the multiplier block, wasting iterations; in the
opposite regime (multiplier block the bottleneck) the joint norm can be deceptively
small while $\lambda$ is poorly converged. The augmented Lagrangian addresses the
*conditioning* side of this. A per-step **block-diagonal residual scaling**
$D_{\text{sc}}=\mathrm{diag}(d_uI,D_\lambda)$ would rebalance the two blocks to unit
magnitude at the start of each step. It would be applied as a symmetric conjugation, $\tilde A=D_{\text{sc}}^{-1}AD_{\text{sc}}^{-1}$,
$\tilde r=D_{\text{sc}}^{-1}r$, with the recovered increment $\Delta x=D_{\text{sc}}\Delta\tilde
x$; this preserves the symmetry of $A$, and it must be held constant through a step
(changing it mid-Newton would make successive scaled residuals incomparable and break
the line-search/trust-region logic). ExaConstit does not implement it: the default
condensed formulation (§14.7) has no multiplier block in its linear solve, and the
trust-region solver runs on the condensed force residual (§14.9). Newton's convergence
test uses the combined norm (§13.1).

## §14.6 Alternatives in the literature, for future consideration

ExaConstit's chosen path is the augmented-Lagrangian + AMGF route of §14.1–§14.3. It is
worth recording, without developing them, several other lines of work on saddle-point
solvers for mortar/contact-type systems, both to situate the choice and as pointers for
anyone who later wants to survey what else has been tried. These are *not* used in the
current design; they are signposts.

- **Constraint (block-triangular) preconditioners** that approximate the indefinite
  system by a factorization respecting the constraint block (Keller, Gould & Wathen
  2000; Murphy, Golub & Wathen 2000). Path C in the §0.2 table is of this family.
- **Saddle-point AMG that coarsens the coupled system directly**, rather than
  preconditioning the blocks separately, developed specifically for mortar contact
  (Wiesner et al. 2021). This is the most directly relevant alternative and would be the
  first place to look if the block approach proved inadequate.
- **DOF-condensation approaches** that eliminate the multiplier locally before solving,
  recently developed for contact saddle systems (Duan, An & Mo 2024a, 2024b). ExaConstit
  now uses the classical dual-mortar form of this idea by default (§14.7).
- **Domain-decomposition / substructuring solvers** — FETI-DP (Farhat et al. 2001) and
  balancing domain decomposition / BDD (Mandel 1993) — and the robust-coarse-space
  technology that supports them for heterogeneous PDE systems (Spillane et al. 2014).
  These are the natural route if the bulk AMG ever proves inadequate for very strong
  grain-to-grain contrast.
- **Adaptive smoothed aggregation AMG** (Brezina et al. 2005) and the augmented-Lagrangian
  background of Fortin & Glowinski (1983), as alternative algebraic-multigrid and
  outer-iteration strategies respectively.

All of these appear in §18 so the bibliography doubles as a literature map, even though
none is used inline in the current formulation.

> **Sources.** Augmented Lagrangian / method of multipliers: Hestenes (1969); Powell
> (1969); Fortin & Glowinski (1983). AMG-with-filtering and its condition-number bound:
> Petrides et al. (2025). The subspace-correction framework underlying it: Xu &
> Zikatanov (2002). Algebraic multigrid and the rigid-body-mode result: Henson & Yang
> (2002); Baker, Kolev & Yang (2010). Saddle-point and constraint preconditioning:
> Benzi, Golub & Liesen (2005); Keller, Gould & Wathen (2000); Murphy, Golub & Wathen
> (2000). Mortar-contact saddle-AMG and condensation alternatives: Wiesner et al.
> (2021); Duan, An & Mo (2024a, 2024b). Substructuring: Farhat et al. (2001); Mandel
> (1993); Spillane et al. (2014).

## §14.7 Condensation of the non-mortar velocities (the default solver path)

**The picture first.** Periodicity says that the velocity on one face of each periodic pair
(the non-mortar face) is determined by the velocity on the opposite face (the mortar face):
on matching meshes it is a copy, on non-matching ones a weighted average of the nearby
mortar nodes. So the non-mortar velocities are not really unknowns. If they are computed
from the mortar side every time a velocity is needed, the only unknowns left are the
interior and mortar-side velocities, the constraint holds by construction, and the
Lagrange multipliers drop out of the linear solve. What remains is an ordinary stiffness
problem, symmetric positive definite like a non-periodic one, which every Krylov solver
and preconditioner ExaConstit has can handle. This section makes that precise.

**Why it is needed.** The augmented-Lagrangian route of §14.1–§14.3 needs an assembled
stiffness matrix: AMG, AMGF and the $K_\gamma$ product all act on a `HypreParMatrix`. With
element or partial assembly (EA / PA, ExaConstit's GPU path) the only preconditioner is
the diagonal of $K$, and a diagonal preconditioner on the indefinite system (13.1) does
not converge on realistic polycrystals: on a $10^3$-element, 1000-grain RVE every linear
solve hits the iteration cap for every $\gamma$. The idea is old: with a dual basis the
constraint can be solved locally for the non-mortar side (Wohlmuth 2000; Popp, Gee & Wall
2009 do the same for dual-mortar contact). In linear-algebra terms it is the null-space
method for saddle-point systems (Benzi, Golub & Liesen 2005, §6).

**The non-mortar DOFs of the rows.** Every constraint row belongs to one node of a non-mortar face (or
non-reference box edge) and one velocity component: it is the multiplier of that node. The velocity DOF at
the same node and component is the row's **non-mortar DOF** $j(r)$; collect them in the set
$\mathcal N$ (one per row, all distinct: the non-mortar DOFs that carry a multiplier). All other velocity DOFs, including the
mortar side, the corners and every interior node, form the set $R$. Order the columns of
$C$ (with the essential columns removed, the matrix the code calls $C_e$) as
$[\,C_{\mathcal N}\;\;C_R\,]$. The square block $C_{\mathcal N}$ holds each row's coefficients on the non-mortar DOFs:
- its diagonal is $-D_{ii}=-\int\tilde M_i N_i$, the dual-basis entry of the row's own node,
  which is positive (§7);
- its only other entries come from rows of a higher level of the hierarchy reaching a
  non-mortar DOF of a lower level. A face row of $x^-$ touches, through $A^m$ and through the dropped
  perimeter nodes of $D$, the nodes on a non-reference box edge, which are the non-mortar
  DOFs of edge rows. Edge rows reach only the reference edge and the corners, and neither has
  non-mortar DOFs.

So $C_{\mathcal N}=-D_{\mathcal N}(I-L)$ with $D_{\mathcal N}$ diagonal and
$L=D_{\mathcal N}^{-1}O$ ($O$: those off-diagonal entries) **nilpotent**: a non-mortar DOF is
reached only from a strictly higher level, so $L^2=0$ for the face/edge/corner hierarchy, and
exactly
$$
C_{\mathcal N}^{-1}=-(I+L)\,D_{\mathcal N}^{-1},
\tag{14.7a}
$$
a sparse matrix with the sparsity of $C$ on the box surface. Nothing global is inverted.
*In floating point* the dual basis makes $D$ diagonal on the kept nodes of an element only
to round-off, so the computed $L$ also holds same-level entries of size $10^{-16}$. $L$ is
dimensionless (a ratio of integrals over the same element), so the code drops its entries
below $10^{-12}$, a cut independent of the length unit, the element size and the grading,
and then builds the series until $L^k=0$, stopping with an error past $k=3$ (the
hierarchy has $k\le 2$). The dropped entries change $C_eZ=0$ by at most $10^{-12}$,
relatively.

**The null-space basis.** Let $E_{\mathcal N}$ inject the multiplier space into the non-mortar DOFs
($E_{\mathcal N} e_r=e_{j(r)}$, an $n_u\times n_\lambda$ Boolean matrix) and define
$$
Q=E_{\mathcal N}\,C_{\mathcal N}^{-1},\qquad Z=I-Q\,C_e=\Pi_R-E_{\mathcal N}Y,\qquad
Y=C_{\mathcal N}^{-1}C_R ,
\tag{14.7b}
$$
where $\Pi_R$ is the identity on the kept DOFs (zero on $\mathcal N$). The second form holds because
the non-mortar columns of $C_{\mathcal N}^{-1}C_e$ are
$C_{\mathcal N}^{-1}C_{\mathcal N}=I$; it is the one the code uses, since it
stores no entry at all in a non-mortar row or column of $Z$ (and so none in $Z^TK_eZ$), where
$I-E_{\mathcal N}C_{\mathcal N}^{-1}C_e$ would store round-off. $Y$ has one row per constraint. Three properties
follow in one line each:
- $C_eQ=C_{\mathcal N} C_{\mathcal N}^{-1}=I$, so $C_eZ=C_e-C_e=0$: every $Zw$ satisfies the homogeneous
  constraint;
- $Q$ writes only non-mortar entries, so $(Zw)_R=w_R$: $Z$ keeps the $R$ entries;
- $Z E_{\mathcal N}=E_{\mathcal N}-QC_{\mathcal N}=0$: $Z$ ignores the non-mortar entries of
  $w$.

In words, $Zw$ takes the $R$ part of $w$ and fills in the non-mortar DOFs so that
periodicity holds: on matching meshes the non-mortar value is the mortar value, on non-matching ones the
mortar-side interpolation $D^{-1}A^m$.

**The condensed Newton step.** ExaConstit's Newton solves $J\,d=r$ with
$J=\begin{bmatrix}K_e&C_e^T\\C_e&0\end{bmatrix}$ and subtracts $d$ (§13.4). Write
$d=(d_v,d_\lambda)$ and $r=(r_v,r_\lambda)$. Then:
1. **Particular solution of the constraint:** $d_p=Q\,r_\lambda$, so $C_ed_p=r_\lambda$.
2. **Condensed SPD system:** $d_v=d_p+Zw$ satisfies the constraint row for every $w$. The
   rows of the equilibrium block that do not involve the multipliers are $Z^T(\cdot)$,
   since $Z^TC_e^T=(C_eZ)^T=0$:
   $$
   \big(Z^TK_eZ+\Pi_{\mathcal N}\Delta\big)\,w=Z^T\big(r_v-K_ed_p\big).
   \tag{14.7c}
   $$
   $Z^TK_eZ$ is zero on the non-mortar rows and columns. $\Pi_{\mathcal N}\Delta$ puts a positive diagonal
   there ($\Delta=\operatorname{diag}K_e$ on $\mathcal N$, so the scale matches the rest of the
   matrix), and the right-hand side is zero there too, so $w_{\mathcal N}=0$ and the term changes
   nothing else. On $R$ the matrix is $K_e$ restricted to the periodic velocity fields, so
   it is **symmetric positive definite** whenever $K_e$ is on those fields. CG applies, as
   do GMRES, MINRES and BiCGSTAB (ExaConstit offers all of them with
   `periodic_formulation = "CONDENSED"`, the default). Essential DOFs have no column in
   $C_e$, so $Ze_j=e_j$ for them and their identity rows of $K_e$ survive unchanged.
3. **Velocity:** $d_v=d_p+Zw$.
4. **Multipliers** from the non-mortar rows of the equilibrium block,
   $E_{\mathcal N}^T(K_ed_v+C_e^Td_\lambda)=E_{\mathcal N}^Tr_v$:
   $$
   d_\lambda=Q^T\big(r_v-K_ed_v\big).
   \tag{14.7d}
   $$

Steps 2 and 4 together are the whole equilibrium block, because $[\,Z\;\;E_{\mathcal N}\,]$ spans the
velocity space. The step is therefore the *exact* solution of (13.1) up to the Krylov
tolerance, and the Newton iteration, the warm start (13.2c) and the multiplier carry-over
are unchanged. One difference is useful: the constraint
row $C_ed_v=r_\lambda$ holds to round-off whatever the Krylov tolerance, because the Krylov
solver only chooses $w$.

**Cost.** Only constraint-sized matrices are stored: $E_{\mathcal N}^T$, $C_{\mathcal N}^{-1}$ and $Y$ (and the
Jacobi weights below), each with one row per constraint, so a rank without boundary DOFs
holds empty matrices. $Z$ is applied in factored form,
$Zx=\Pi_Rx-E_{\mathcal N}(Yx)$ and $Z^Tx=\Pi_Rx-Y^T(E_{\mathcal N}^Tx)$, and $Q$ as
$E_{\mathcal N}(C_{\mathcal N}^{-1}y)$.
- *EA and PA:* each Krylov iteration costs one $K_e$ product plus four sparse products on
  the surface.
- *Full assembly:* $Z^TK_eZ$ is one hypre RAP product per Newton iteration, with $Z$ built
  only for it. Every preconditioner (AMG with the systems options, ILU, L1GS, Chebyshev,
  Jacobi) applies to it; there is no multiplier block, augmentation or AMGF. The RAP adds
  fill only where a mortar node meets the neighbours of its non-mortar images, on the box surface.
  With full assembly the mechanics operator does not assemble $K$ (deferred assembly): the
  RAP product is formed from the element matrices, and the condensed matrix takes the place
  of $K$. The periodic run's peak memory was 1–10 % below that of the same run without
  periodic BCs in the scaling study.

**Preconditioning without a matrix (EA / PA).** The Jacobi preconditioner uses
$$
\operatorname{diag}(Z^TK_eZ)\approx (Z\circ Z)^T\operatorname{diag}K_e ,
\tag{14.7e}
$$
where $\circ$ multiplies entrywise. This is exact except for the products
$2Z_{aj}Z_{bj}(K_e)_{ab}$ of two non-mortar DOFs $a\ne b$ fed by the same column $j$ that share an
element: one mortar node feeding several neighbouring non-mortar nodes (non-matching faces),
or a box one element thick. It is an approximation inside a preconditioner, so it changes
the iteration count, not the answer. The nodal 3×3 block-Jacobi preconditioner uses the
node blocks of the condensed matrix in the same approximation,
$$
\tilde B_n = B_n + \sum_{m} G_{mn} B_m G_{mn},\qquad
G_{mn}=\operatorname{diag}_c Z_{(m,c),(n,c)} ,
\tag{14.7f}
$$
from the node blocks $B_m$ of $K_e$ (for kept $(n,c)$; non-mortar rows keep $\Delta$ on the
diagonal and nothing else). Each $\tilde B_n$ is symmetric positive definite, so the
preconditioner is too. With $Z=\Pi_R-E_{\mathcal N}Y$, the off-node part of the entry $(c,c+s)$ of all
blocks at once is one product with $V_s^T$ (since $Z=\Pi_R-E_{\mathcal N}Y$),
$V_s=Y\circ(R_sYP_s^T)$, where $P_s$ permutes component $c$ to $c+s$ within each node (the
components of a node are owned by one rank on conforming meshes) and
$R_s=E_{\mathcal N}^TP_sE_{\mathcal N}$ pairs the row of the non-mortar DOF $(m,c)$ with the
row of $(m,c+s)$. The $V_s$ have one row per
constraint.

**What it requires.** The non-mortar DOF of every row must be distinct, not essential, and have
a nonzero diagonal $D_{ii}$. The hierarchy of §12 guarantees all three: a node keeps its
multiplier only where no lower level constrains it, the corners and the other BCs' DOFs drop
their multipliers, and $D_{ii}>0$ for the dual basis. The code checks them at setup and
stops with a message if one fails. The multiplier extension (an element whose nodes all
dropped their multiplier, §12) adds entries to a *host* row on the dropped nodes. Those are
lower-level DOFs, so the extension does not change the structure.

**Communication.** $C_e$, $C_{\mathcal N}^{-1}$, $Y$ and $E_{\mathcal N}^T$ are `HypreParMatrix` objects. Their
products exchange only the box-surface values that cross ranks, like a product with $C$.

> **Sources.** Dual-basis condensation of the non-mortar side: Wohlmuth (2000); for
> dual-mortar contact, Popp, Gee & Wall (2009). Null-space methods for saddle-point
> systems: Benzi, Golub & Liesen (2005).

## §14.8 Rigid-mode coarse correction of the condensed solve

**The picture.** A non-periodic sample under the usual symmetry BCs is held against rigid motion
by whole faces. A periodic box is held only by its pinned corners (the pinning rules of §12.3):
in a component that is not periodic, a translation or a rotation costs only the energy of the few
pinned nodes. Those rigid body modes are near-null modes of the condensed matrix
$A = Z^TK_eZ + \Pi_{\mathcal N}\Delta$.
A point-wise preconditioner (Jacobi, block Jacobi) cannot represent a mode that spans the whole
box, and AMG represents it only approximately, so the Krylov solver spends a large share of its
iterations on a handful of modes. With periodicity in z only (uniaxial z loading, x and y free),
the condensed Jacobi needed 2.2 times the iterations of the symmetry-BC run before this
correction.

**The correction.** With the columns of $T$ the six rigid body modes (three translations, three
rotations about axes through the centroid), restricted to the DOFs the solve changes (not the
non-mortar DOFs, where $w=0$, and not the essential ones) and orthonormalized, the
preconditioner $B$ (AMG, Jacobi or block Jacobi) is replaced by the balanced form
$$
M = P + (I - PA)\,B\,(I - AP),\qquad P = T\,(T^TAT)^{-1}\,T^T .
\tag{14.8a}
$$
In words: $P r$ is the rigid motion that best fits the error of the residual $r$ in the energy
norm. $M$ first solves exactly for that rigid part, then lets $B$ handle the remainder. (Formally,
$PA$ is the $A$-orthogonal projection on $\operatorname{span}T$.) For symmetric positive definite
$A$ and $B$, $M$ is symmetric positive definite, and the effective condition number of $MA$ is
not larger than that of $BA$ (Tang, Nabben, Vuik & Erlangga 2009, who compare the balanced form
with deflation, for which Nabben & Vuik 2004 proved the bound): the correction cannot make the
iteration worse. $T$ is
orthonormalized once, when the constraint changes; a mode the selection removes (a zero column)
or one that depends on the others is dropped there, so $T^TAT$ is symmetric positive definite
($A$ is positive definite on the DOFs $T$ uses: the pins remove the rigid motions) and is
inverted by LU. The application uses $T^TA = (AT)^T$: with a non-symmetric tangent (GMRES on
the saddle point) $M$ is still a valid preconditioner, but no longer exact on
$\operatorname{span}T$.

**The application.** At every setup (every Newton iteration, from the current tangent) $AT$ is
computed and stored ($k$ products with $A$) and $E = T^TAT$ is formed with one global reduction of
$k^2$ values. An application of (14.8a) then takes four steps: $c = E^{-1}T^Tr$, the rigid part
of the error of $r$; $r_1 = r - (AT)\,c$; $z = Br_1$; and $Mr = z - T\,E^{-1}(AT)^Tz + T\,c$,
the rigid part of $z$ replaced by the exact one. That is one application of $B$, two dot kernels
(over $T$ and over $AT$), two update kernels, and two global reductions of $k\le 6$ values each:
$(AT)^Tz$ needs $z$, so the second reduction cannot join the first. The correction holds $2k+1$
velocity-sized vectors ($T$, $AT$ and the work vector $r_1$). This is the default form.

**The one-reduction form (build option).** Every preconditioner the correction wraps is linear and
does not change between two setups (Jacobi and block Jacobi; BoomerAMG, a fixed V-cycle; ILU,
$\ell_1$-Gauss–Seidel, $\ell_1$-Jacobi and Chebyshev from hypre; AMGF, a fixed product of an AMG
cycle and an exact subspace solve), so $B(r - ATc) = Br - (BAT)\,c$, and with
$G = (AT)^T B\,(AT)$
$$
Mr = z_0 - (BAT)\,c + T\,(c - d),\qquad z_0 = Br,\qquad
d = E^{-1}\big((AT)^Tz_0 - G\,c\big) .
\tag{14.8b}
$$
This is the same $M$ (only round-off differs): $(AT)^Tz = (AT)^Tz_0 - Gc$. $T^Tr$ and
$(AT)^Tz_0$ need nothing from each other, so their local dot products are summed over the ranks
together: one global reduction of $2k\le 12$ values per application instead of two of $k$. The
price is at setup: $BAT$ is computed and stored ($k$ more applications of $B$ per Newton
iteration; with AMG its setup moves there) and $G$ is reduced together with $E$; the work vector
gives way to the $k$ columns of $BAT$, so the correction holds $3k$ vectors. The local work of an
application does not shrink: both forms pass over $2k$ stored columns for the dots and $2k$ for
the updates.

ExaConstit builds the two-reduction form unless CMake is given
`-DEXACONSTIT_RIGID_MODE_ONE_REDUCTION=ON` (default `OFF`). Both forms give the same Krylov
iterations up to round-off. On a single workstation the one-reduction form did not measurably
change the time per Krylov iteration (a reduction is cheap there), and with FULL assembly and AMG
its six extra V-cycles per Newton iteration made short runs slower. It may pay off
where a global reduction is expensive relative to $k$ applications of $B$ per Newton iteration:
many ranks, many Krylov iterations per Newton iteration, and a cheap $B$ (Jacobi, block Jacobi).
The option exists to measure that on a large machine; it is removed again if it does not pay.

**Cost at scale.** The reductions come on top of the two or three of CG per iteration, and the
stored velocity-sized vectors ($2k+1$, or $3k$ with the build option) sit on every rank, also on
ranks without periodic boundary (about $13\times 8$ bytes per velocity DOF, or $18\times 8$;
1–2 % of an EA run's memory). These are the recorded exceptions to ExaConstit's memory and
communication rules for periodic code (`developers_guide.md`, Periodic Boundary Conditions).

**A tangent that is not positive definite.** $E$ has positive diagonal entries whenever $A$ is
positive definite on the modes. A diverging Newton iterate (seen at a load reversal of a
plastically deforming RVE, §13.4) can make the tangent indefinite; the setup then finds a
diagonal entry $\le 0$ and fails the linear solve with an exception, the same on every rank
($E$ is reduced). The Newton step counts as failed, and the step is retried as any failed step
(a cold start first if it was warm-started, then a smaller $\Delta t$; §13.4).

**Saddle-point formulation.** The velocity-block preconditioner of §14.2 is wrapped the same way,
with $A = K_\gamma$ and the modes on all non-essential velocity DOFs. Translations satisfy the
homogeneous constraint, so the augmentation leaves them near-null. Rotations satisfy it only in
the components the mask leaves free (§12.3); in the others they carry energy, and the correction
treats them like any other coarse direction.

**Not the AMG rigid-body option of §14.4.** That option builds AMG's interpolation from the
modes, frozen at setup, and hurt the Newton iteration once plastic flow starts. Here AMG is
unchanged, and the coarse matrix $T^TAT$ is rebuilt from the current tangent at every Newton
iteration. The modes are those of the reference configuration; any $T$ gives a correct
preconditioner, the modes only decide how much it helps.

**Effect** (30³ hexahedra, 1000-grain FCC RVE, periodicity in z, 4 ranks; local measurements):
EA with Jacobi went from 1554 to 538 CG iterations per solve (the symmetry-BC run: 713), and the
full-assembly AMG run from 60 to 50. The three translations alone gave 770 per solve with Jacobi,
so the rotations matter too.

> **Sources.** Deflated and balanced preconditioners: Nicolaides (1987); Mandel (1993); deflation
> compared with coarse-grid correction: Nabben & Vuik (2004); the comparison of Tang, Nabben, Vuik
> & Erlangga (2009) shows the balanced form is the robust one.

## §14.9 The trust-region solver on the condensed residual

**Why the saddle-point residual is the wrong merit.** The trust-region dogleg solver accepts or
rejects a step by comparing the actual and predicted decrease of $\tfrac12\|r\|^2$, and it measures
step lengths against a radius. On $r=[r_v;\,r_\lambda]$ the first block is a force and the second a
constraint violation (a velocity times an area): their ratio changes with the length unit, the
stiffness and the element size (§14.5), so the accepted steps would too.

**The merit on the velocities that satisfy the constraint.** (The merit is the quantity the trust
region tries to reduce, $\tfrac12\|r\|^2$.) The condensation of §14.7 gives it without that
mixture. With $v_p$ feasible ($C v_p = g$) and $v = v_p + Zw$, every $w$ is feasible, since
$C_e Z = 0$ (and $Z$ leaves the essential DOFs, which carry the corner values of $g$, unchanged).
Because $Z^T C_e^T = 0$, the multipliers drop out of the projected force residual:
$$
R(w) = Z^T F(v_p + Zw), \qquad \frac{\partial R}{\partial w} = Z^T K_e Z ,
\tag{14.9a}
$$
the condensed matrix of §14.7 (its non-mortar rows are empty and stay so: $R$ and every step are
zero there). The trust region runs on $\phi(w)=\tfrac12\|R(w)\|^2$, its steepest-descent direction
is $Z^T K_e^T Z\,R$ (the transpose of the tangent, as without periodicity), and its Newton step is
the condensed solve with its preconditioner, rigid-mode correction included.

**It is the residual norm.** With the multipliers
$$
\lambda^* = -Q^T F(v) ,
\tag{14.9b}
$$
the non-mortar rows of $F + C_e^T\lambda^*$ vanish ($C_{\mathcal N}^T\lambda^* = -E_{\mathcal N}^TF$),
and the kept rows are $\Pi_R F - Y^T E_{\mathcal N}^T F = Z^T F$. So at every feasible iterate
$$
r(v,\lambda^*) = \begin{bmatrix} Z^T F(v) \\ 0 \end{bmatrix},\qquad
\tfrac12\|r(v,\lambda^*)\|^2 = \phi(w) :
\tag{14.9c}
$$
the merit is the usual one at consistent multipliers. It is a force, as without periodicity, so
the trust region behaves the same in any length unit (with a radius given in that unit).

**The algorithm.** At the start of a time step, project once: $v_p = v - Q(Cv - g)$, which
satisfies the constraint exactly ($C_e Q = I$; $Q$ has no essential entries). Run the unchanged
trust-region solver on $w$ from $w = 0$. At the end, $v = v_p + Zw$ and $\lambda = \lambda^*$ from
(14.9b), the multipliers the Newton solver of §14.7 would converge to. Only the condensed
formulation supports it; with the saddle-point formulation the trust region is refused.

**Checks.** The patch tests verify (14.9c) at a non-converged feasible point to round-off, the
transpose $x\cdot(Jy) = y\cdot(J^Tx)$ of (14.9a), the Newton answer and multipliers on full and
z-only periodicity with assembled and matrix-free tangents, and the same iteration count for a box
1000 times larger. The `*_trdog` regression decks reach the Newton references to the Newton
tolerance.

> **Sources.** Trust-region methods and the dogleg step: Nocedal & Wright (2006), ch. 4; trust
> regions for nonlinear equations with the merit $\tfrac12\|r\|^2$: ch. 11. ExaConstit's solver
> and its radius control are documented in `src/solvers/trust_region_solver.hpp`.

---

# §15. Consistency diagnostics and stress recovery

A mortar PBC implementation can converge cleanly — residuals drop, Newton terminates —
and still be wrong, because the constraint can be self-consistent yet not enforce the
macroscopic state it was supposed to. The defenses are a small set of *physical*
checks, each derived from a conservation principle the correct implementation satisfies
identically, so that any nonzero residual localizes a class of bug. This section
derives the two promised results in full — the periodic average theorem (§4.2) and the
Hill–Mandel power balance (§4.3) — and gives the multiplier-based stress recovery. It
is the one place the rate form (3.1) is used, and it is used correctly: paired with the
*exact* previous-step deformation gradient.

**Implementation.** ExaConstit computes these checks when asked
(`[PostProcessing.volume_averages] periodic_diagnostics = true`; user guide
[`periodic_bcs.md`](periodic_bcs.md), "Is the result right?"), at the volume averages' output
steps, for the converged state at the end of the step $t_{n+1}$, on the end-of-step mesh
$x$ with the converged stresses (code: `src/periodic_bcs/periodic_diagnostics.hpp`,
`SystemDriver::ComputePeriodicDiagnostics()`). ExaConstit is updated-Lagrangian and its volume
averages are weighted by the *current* volume, $\langle\cdot\rangle_\Omega=\frac{1}{|\Omega|}
\sum_e\sum_q w_q\det J_{eq}(\cdot)$ with the current Jacobian, so the checks are stated in the
current configuration with the Cauchy stress $\sigma$, except $\eta_F$, which keeps the
reference weighting of (15.1). Precisely:

- $\bar F$ is the exact macroscopic deformation gradient read off the corner positions (§3.1),
  and $\dot{\bar F}=\bar L\bar F_n$ the rate the step's constraint right-hand side
  $g=C(\dot{\bar F}X)$ was built from. Since the corners move with the affine velocity,
  $\bar F_{n+1}=(I+\Delta t\,\bar L)\bar F_n$ exactly. The velocity gradient this imposes on the
  end-of-step geometry is $\bar L_\text{eff}=\dot{\bar F}\bar F_{n+1}^{-1}=\bar L(I+\Delta
  t\,\bar L)^{-1}$, not $\bar L$: with $Cx=C(\bar F_{n+1}X)$ (which holds up to the constraint
  residual accumulated over the steps), the field $\tilde v=v-\bar L_\text{eff}\,x$ satisfies
  $C\tilde v=Cv-g$, so $\tilde v$ is the discretely periodic fluctuation.
- $\eta_C=\max_r|(Cv-g)_r|/\max(\max_r|g_r|,\max_r|(Cv)_r|)$, the constraint itself (also per
  axis, over the rows whose tie spans that period).
- $\eta_F=\max_{(i,j)}|\langle F\rangle_{\Omega_0}-\bar F|_{ij}/\max_{ij}|\bar F_{ij}|$ over the
  entries whose face pair $j$ ties component $i$ (the proof of §15.1 cancels exactly those), with
  $\langle F\rangle_{\Omega_0}$ from (15.1): the weights $w_q\det J_{eq}/\det F_{eq}$ are the
  reference ones, since $\det J$ (current) $=\det F\,\det J$ (reference) at each point. The
  current-volume average $\langle F\rangle_\Omega$ (ExaConstit's `def_grad` output) equals
  $\bar F$ only up to the covariance of $F$ with $\det F$ over the RVE (a few $10^{-6}$ with
  B-bar at $p=2$ in the tests, round-off otherwise); $\eta_F$ is at round-off in every test.
- $\eta_\text{HM}=|v\cdot f_\text{int}/|\Omega|-\bar\sigma:\bar L_\text{eff}|/|\bar\sigma:\bar
  L_\text{eff}|$, with $\bar\sigma=\langle\sigma\rangle_\Omega$ and $f_\text{int}$ the internal
  force vector of the converged stresses, so $v\cdot f_\text{int}=\sum_q w_q\det J\,\sigma:\nabla
  v$ ($\bar Bv$ with B-bar): (15.2) in the current configuration. Because the mesh is
  isoparametric, $\sum_a x_a\otimes\nabla N_a=I$ at every point, hence $(\bar L_\text{eff}x)\cdot
  f_\text{int}=|\Omega|\,\bar\sigma:\bar L_\text{eff}$ exactly (B-bar included, an affine field's
  dilatation being constant) and the residual is $\tilde v\cdot f_\text{int}$. With the Newton
  residual $r=f_\text{int}+C_e^T\lambda$ on the free DOFs this is $-\lambda\cdot C_e\tilde v+
  \tilde v\cdot r$ plus the power of the reactions on the essential DOFs. The pinned corners
  contribute nothing ($\tilde v$ is a rigid translation there, and $\sum_a f_{\text{int},a}=0$);
  `velocity_bcs` on non-periodic faces contribute their power, as they should: the RVE is then
  not periodic, and the Hill–Mandel condition does not hold. So $\eta_\text{HM}$ is at the level
  of the Newton and constraint residuals in a periodic run, and at round-off for a homogeneous
  RVE ($\tilde v=0$).
- The multiplier stress (15.3) in the current configuration: $\bar\sigma_\lambda=\frac1{|\Omega|}
  \sum_a b_a\otimes x_a$, with $b=-C_e^T\lambda$ (the multipliers' forces; the residual is
  $f_\text{int}+C_e^T\lambda$) on the free DOFs and $b=f_\text{int}$ (the reactions) on the
  essential DOFs, and $\eta_S=\max_{ij}|\bar\sigma_\lambda-\bar\sigma|_{ij}/\max_{ij}|\bar
  \sigma_{ij}|$. The same isoparametric identity gives $\sum_a f_{\text{int},a}\otimes x_a=
  |\Omega|\bar\sigma$ exactly, so $\bar\sigma_\lambda-\bar\sigma=-\frac1{|\Omega|}\sum_{a\,
  \text{free}}r_a\otimes x_a$: it is meaningful for the condensed and the saddle-point
  formulations alike (the condensed solve recovers $\lambda$), and checks that the multipliers
  belong to the converged state.

The checks are written per output step, not acted on. The regression tests check them on every
periodic deck (`test/periodic_bcs/check_periodic_diagnostics.py`): $\bar F=\prod_k(I+\Delta
t_k\bar L)$ in the periodic columns, $\eta_F$ at round-off, $\eta_C$ at round-off (condensed) or
the Krylov tolerance (saddle point), $\eta_\text{HM}$ and
$\eta_S$ at the Newton tolerance's level, and $\eta_\text{HM}$ at round-off on a homogeneous RVE.

## §15.1 The volume-average deformation gradient, and the proof for periodic BC

The first diagnostic checks step 1 of the homogenization cycle (§4.1): does the
volume-averaged deformation actually equal the prescribed macroscopic one? Define the
discrete check
$$
\eta_F=\big\lVert\langle F\rangle_{\Omega_0}-\bar F\big\rVert,
\qquad
\langle F\rangle_{\Omega_0}=\frac{1}{\lvert\Omega_0\rvert}\sum_e\sum_q w_{eq}\,F(X_{eq}),
\tag{15.1}
$$
where the inner double sum is the quadrature approximation of the volume average — $e$
ranges over elements, $q$ over quadrature points, $w_{eq}$ is the quadrature weight
times the reference Jacobian determinant at point $(e,q)$, and $F(X_{eq})$ is the
deformation gradient evaluated there. A correct implementation has $\eta_F$ at the
level of solver tolerance times a problem-dependent constant. A large $\eta_F$ is the
unmistakable signature of the convention-mismatch error of §5 (the fluctuation-primal
right-hand side used with the total-primal field, or vice versa): the solver is
self-consistent, so residuals fall, but the average deformation is off by an order-one
amount.

That the check *should* pass for periodic boundary conditions is the **average
theorem**, which we now prove. Decompose the displacement into its affine (macroscopic)
and fluctuation parts, $u(X)=(\bar F-I)X+\tilde u(X)$, so the deformation gradient is
$F=\nabla_X u+I=\bar F+\nabla_X\tilde u$. Take the volume average:
$$
\langle F\rangle_{\Omega_0}
=\frac{1}{\lvert\Omega_0\rvert}\int_{\Omega_0}\big(\bar F+\nabla_X\tilde u\big)\,dV
=\bar F+\frac{1}{\lvert\Omega_0\rvert}\int_{\Omega_0}\nabla_X\tilde u\,dV.
$$
So the theorem holds if and only if the fluctuation contributes nothing to the average,
i.e. $\int_{\Omega_0}\nabla_X\tilde u\,dV=0$. Convert this volume integral to a surface
integral by the divergence theorem (applied component-wise: $\int_\Omega\partial_j\tilde
u_i\,dV=\int_{\partial\Omega}\tilde u_i\,N_j\,dS$, with $N_j$ the $j$-th component of the
outward reference unit normal):
$$
\int_{\Omega_0}\nabla_X\tilde u\,dV=\int_{\partial\Omega_0}\tilde u\otimes N\,dS,
$$
where $\otimes$ is the outer product (so the $(i,j)$ entry is $\tilde u_iN_j$). Now use
periodicity. The reference boundary $\partial\Omega_0$ is a union of opposite face pairs
$(\Gamma^+_k,\Gamma^-_k)$; on a homologous pair the outward normals are *opposite*,
$N^+=-N^-$, while the fluctuation is *periodic*, $\tilde u(X^+)=\tilde u(X^-)$ on
matched points (this is exactly the condition the mortar constraint enforces). The two
faces of each pair have equal area and matched points, so their contributions to the
surface integral are
$$
\int_{\Gamma^+_k}\tilde u\otimes N^+\,dS+\int_{\Gamma^-_k}\tilde u\otimes N^-\,dS
=\int_{\Gamma^-_k}\tilde u\otimes(N^++N^-)\,dS=0,
$$
since $N^++N^-=0$. Summing over all pairs, the whole boundary integral vanishes, hence
$\int_{\Omega_0}\nabla_X\tilde u\,dV=0$ and $\langle F\rangle_{\Omega_0}=\bar F$
exactly. $\square$ The proof makes plain *why* the diagnostic is sharp: the cancellation
is face-by-face and exact, so any breakdown of discrete periodicity (a missed
constraint row, a convention mismatch, a clipping error) leaves an uncancelled boundary
term and shows up directly in $\eta_F$.

## §15.2 The Hill–Mandel power balance, derived, and the rate form's one legitimate use

The second and most informative diagnostic is the discrete residual of the Hill–Mandel
condition (4.1). We first derive why it holds, then state the check.

Start from the difference between the average microscopic stress power and the
macroscopic stress power, and show it is a boundary pairing that periodicity kills.
Using $F=\bar F+\nabla_X\tilde u$ and $\dot F=\dot{\bar F}+\nabla_X\dot{\tilde u}$, and
writing $\langle\cdot\rangle$ for $\frac1{\lvert\Omega_0\rvert}\int_{\Omega_0}\cdot\,dV$,
$$
\langle P:\dot F\rangle-\bar P:\dot{\bar F}
=\langle P:\dot{\bar F}\rangle+\langle P:\nabla_X\dot{\tilde u}\rangle-\bar P:\dot{\bar F}.
$$
The homogenized stress is the average $\bar P=\langle P\rangle$ (this is the *definition*
used in step 3 of the cycle), so $\langle P:\dot{\bar F}\rangle=\langle P\rangle:\dot{\bar
F}=\bar P:\dot{\bar F}$ (since $\dot{\bar F}$ is spatially constant and pulls out of the
average). The first and third terms cancel, leaving
$$
\langle P:\dot F\rangle-\bar P:\dot{\bar F}=\langle P:\nabla_X\dot{\tilde u}\rangle
=\frac{1}{\lvert\Omega_0\rvert}\int_{\Omega_0}P:\nabla_X\dot{\tilde u}\,dV.
$$
Integrate by parts and use micro-equilibrium $\operatorname{Div}P=0$ (no body force in
the RVE problem), which annihilates the volume term and leaves only the boundary
traction pairing:
$$
\int_{\Omega_0}P:\nabla_X\dot{\tilde u}\,dV
=\int_{\partial\Omega_0}(PN)\cdot\dot{\tilde u}\,dS
=\int_{\partial\Omega_0}T\cdot\dot{\tilde u}\,dS,
$$
where $T=PN$ is the reference (first Piola–Kirchhoff) traction. On a homologous periodic
pair the traction is *anti-periodic* — $T^+=-T^-$ at matched points, the equilibrium
counterpart of the opposite normals — while the fluctuation rate is *periodic*,
$\dot{\tilde u}(X^+)=\dot{\tilde u}(X^-)$. So on each pair
$$
\int_{\Gamma^+_k}T\cdot\dot{\tilde u}\,dS+\int_{\Gamma^-_k}T\cdot\dot{\tilde u}\,dS
=\int_{\Gamma^-_k}(T^++T^-)\cdot\dot{\tilde u}\,dS=0,
$$
and summing over pairs gives zero. Hence $\langle P:\dot F\rangle=\bar P:\dot{\bar F}$
identically — the Hill–Mandel condition (4.1) — whenever discrete periodicity holds.
$\square$ As with the average theorem, the cancellation is exact and face-by-face, so
the *residual* of (4.1) is a sensitive probe of constraint correctness.

The discrete check is the normalized Hill–Mandel number
$$
\eta_{\text{HM}}=\frac{\big\lvert\langle P:\dot F\rangle_{\Omega_0}-\bar P:\dot{\bar F}\big\rvert}
{\big\lvert\bar P:\dot{\bar F}\big\rvert},
\tag{15.2}
$$
monitored every step; a correct implementation holds it near solver tolerance, and a
drift away from zero flags a constraint defect before it can corrupt the homogenized
moduli. **This is the one place the rate form (3.1) is used, and the place its correct
usage matters.** Evaluating (15.2) needs $\dot{\bar F}$. It is formed as
$\dot{\bar F}^{(n)}=\bar L^{(n)}\bar F^{(n)}$ via (3.1), with $\bar F^{(n)}$ the
*exact* previous-step deformation gradient of §3.1 (read off from the known
displacement, never forward-Euler integrated) and $\bar L^{(n)}$ the prescribed affine
velocity gradient. Because $\bar F^{(n)}$ is exact, no integration error contaminates
the diagnostic, and (3.1) appears only as the algebraic identity
$\bar L=\dot{\bar F}\bar F^{-1}$ rearranged — not as a state-advancing time integrator.
This is precisely the distinction §3.1 drew: exact $\bar F$ for the state, rate relation
only for this diagnostic.

## §15.3 Stress recovery from the Lagrange multipliers

The homogenized stress $\bar P$ (step 3 of the cycle) can be obtained two ways. The
direct route is the volume average $\bar P=\langle P\rangle_{\Omega_0}$ used in §15.2.
The alternative, often cheaper and sometimes more accurate, recovers $\bar P$ from the
converged Lagrange multipliers, which are physically the boundary tractions enforcing
periodicity. The macroscopic stress is a rank-one-style sum over the constrained
boundary,
$$
\bar P=\frac{1}{\lvert\Omega_0\rvert}\sum_{a\in\text{boundary}}\lambda_a\otimes X_a,
\tag{15.3}
$$
where $\lambda_a$ is the converged multiplier (a reference traction resultant) at
boundary node $a$, $X_a$ its reference position, and $\otimes$ the outer product
(Lopes, Ferreira & Andrade Pires 2021, eq. 37 and Appendix C). The equivalence of
(15.3) with the volume average is itself a consequence of the boundary pairing derived
in §15.2: the multipliers are the discrete tractions $T$, and (15.3) is the discrete
form of $\bar P=\frac1{\lvert\Omega_0\rvert}\int_{\partial\Omega_0}T\otimes X\,dS$, which
equals $\langle P\rangle$ by the same divergence-theorem identity. Agreement between the
two recovery routes — multiplier-based (15.3) and volume-average — is therefore a *third*
consistency diagnostic, independent of the first two, and a mismatch points specifically
at the multiplier scaling (for instance a forgotten $D^{-1}$ row scaling, or a
crosspoint-modified row whose weight was mis-accumulated).

## §15.4 The diagnostics as a layered defense

The three checks form a layered defense, each catching a different class of error: the
average-deformation check $\eta_F$ (15.1) catches convention mismatches and gross
constraint defects; the Hill–Mandel number $\eta_{\text{HM}}$ (15.2) catches energy
inconsistencies, including subtle ones like under-integrated clipping or a wrong dual
scaling that preserve $\eta_F$ but break the power balance; and the
stress-recovery agreement (15.3 versus volume average) catches multiplier-scaling
errors. Run together, every step, they convert silent wrongness into a localized,
attributable residual — which for a production homogenization code, whose outputs feed a
macroscale solver that cannot itself see into the RVE, is the difference between
trustworthy and merely convergent.

> **Sources.** Average theorem and the macrohomogeneity (Hill–Mandel) condition: Hill
> (1963, 1972); Mandel (1972). The fluctuation/affine split in the homogenization
> setting: Miehe (2003); Reis & Pires (2014). Multiplier-based stress recovery (15.3):
> Lopes, Ferreira & Andrade Pires (2021, eq. 37, Appendix C).

---

# §16. Worked example: a 2×2×2 hexahedral RVE under simple shear

A small fully-worked example fixes the moving parts and, as a bonus, exposes exactly
why the smallest possible mesh is a *poor* correctness test — a fact worth internalizing
before trusting any single-element check.

## §16.1 Setup

Take the unit reference cube $\Omega_0=[0,1]^3$ meshed by $2\times2\times2$ trilinear
hexahedra (so 27 nodes, 8 elements), homogeneous linear-elastic material (so the affine
field is the exact solution and the fluctuation is identically zero), and impose simple
shear through the macroscopic deformation gradient
$$
\bar F=\begin{bmatrix}1&\bar\gamma&0\\0&1&0\\0&0&1\end{bmatrix},
$$
with $\bar\gamma$ the shear amount. In the velocity-primal setting the loading is
$\bar L=\dot{\bar F}\bar F^{-1}$; for a single step from rest with shear rate
$\dot{\bar\gamma}$, $\bar L$ has the single nonzero entry $\bar L_{12}=\dot{\bar\gamma}$.

## §16.2 What the constraint produces

The $x=0$/$x=1$, $y=0$/$y=1$, and $z=0$/$z=1$ face pairs each have, on this matching
mesh, a $3\times3$ grid of nodes, coupled by the conforming signed-identity structure of
§6.5 with the orientation involution of §11.1. Take the $y$-pair (faces $y=0$ and
$y=1$): the constraint (3.5) requires, for each homologous node pair,
$v(x^+)-v(x^-)=\bar L(x^+-x^-)$ with $x^+-x^-=(0,1,0)^T$, so the only nonzero
right-hand-side component is in the $x$-velocity, of magnitude $\bar
L_{12}\cdot1=\dot{\bar\gamma}$. The corner nodes are pinned to their affine values
$v_c=\bar Lx_c$; the edge nodes are tied by the 1D `line-2` mortar; the face-interior
node of each face (the single center node) is tied by the 2D `quad-4` mortar. After the
crosspoint modifications of §10, every boundary DOF is constrained exactly once. Solving
the saddle system returns the affine velocity field $v=\bar Lx$ everywhere (zero
fluctuation, as expected for a homogeneous cell), the multipliers reproduce the constant
shear traction, and all three diagnostics of §15 return zero to rounding:
$\langle F\rangle=\bar F$, $\eta_{\text{HM}}=0$, and the two stress-recovery routes agree.

## §16.3 Why 2³ hides the orientation double-permute bug

Here is the cautionary part. On this $2\times2\times2$ mesh, *every* boundary face
element touches either a box edge or a box corner — there are no edge-interior face
elements, because each face has only a $2\times2$ element patch and all four of its
elements are corner-adjacent. By the §10 modifications, every one of those elements
carries the *constant* modified dual $M\equiv1$ on its retained nodes. And as §11.1
noted, a constant modified dual makes the constraint row *insensitive to the orientation
permutation of the mortar shape values* — permuting a set of identical contributions
among themselves changes nothing. So the orientation double-permute bug (applying the
$(0,3,2,1)$ involution twice, §11.1) is **completely invisible on the $2^3$ mesh**: the
diagnostics all pass, the field is exactly affine, everything looks correct.

The bug only appears once a face carries an *edge-interior* element with a non-constant
modified dual — which first happens at $3\times3\times3$ (a $3\times3$ element patch per
face has a center element touching no box edge, so its dual is the unmodified,
non-constant `quad-4` dual). On that mesh, the double-permute scatters the
center-element shape contributions into the wrong mortar columns, the constraint
row-sums deviate from the constant-reproduction identity $A^m\mathbf1=D\mathbf1$
(§11.2), and $\eta_F$ jumps to an order-one value. The lesson: **validate on at least a
$3\times3\times3$ mesh**, never on $2^3$ alone, and
make the constant- and linear-reproduction checks of §11.2 part of the standard gate —
they catch the double-permute at $3^3$ precisely because they probe the non-constant
rows that $2^3$ does not contain. A single-element or $2^3$ "it runs and the answer
looks affine" check is necessary but badly insufficient.

ExaConstit's assembly applies no orientation permutation (§11.1), so this particular bug
cannot occur there; the lesson — test on at least $3^3$ and with the reproduction
checks — stands, and the unit tests use $3^3$ to $8^3$ meshes. No regression test
reproduces the $2^3$ simple-shear example itself.

---

# §17. Summary and forward references

This document established the theory of mortar-based periodic boundary conditions for a
velocity-primal, updated-Lagrangian, finite-strain crystal-plasticity homogenization
code. The through-line: pointwise periodicity over-constrains a heterogeneous,
non-matching-meshed RVE (§1), so periodicity is enforced *weakly* against a dual
(biorthogonal) multiplier space (§6–§7); the resulting constraint operator is
configuration- and primal-blind (§3), which is what lets the established
displacement-primal mortar machinery transfer verbatim onto velocity TDOFs with only
the right-hand side changing; higher order is reached by low-order refinement rather
than per-element dual constructions (§8–§9); the box boundary is organized by a
wirebasket hierarchy with crosspoint modifications that keep the system non-singular
(§10); matching and non-matching faces are handled by one clipping assembler with a
domain-split invariant (§11); the constraint can be filtered per pair and per component
(§12); and each Newton step is solved by condensing the non-mortar velocities (§14.7),
with a rigid-mode coarse correction (§14.8); the saddle-point system with a block
preconditioner (§13), the augmented Lagrangian and AMGF (§14) remain available. All of
it is guarded by
physical consistency diagnostics derived from the average theorem and the Hill–Mandel
power balance (§15).

The two correctness points that pervade the document deserve restating because they are
the ones most easily gotten wrong. First, the macroscopic deformation gradient
$\bar F^{(n)}$ is known *exactly* from the retained reference mesh and is never
forward-Euler integrated; the rate form $\dot{\bar F}=\bar L\bar F$ appears only in the
§15 diagnostics, paired with that exact $\bar F^{(n)}$. Second, forming residuals and
warm-start projections requires keeping the *full* and *corner-eliminated* stiffness
operators distinct, because the free–corner coupling block $K_{uc}$ is exactly the term
that must (§5.3) or must not (the eliminated block in §13) be present — the same
distinction in two places.

How to use the periodic boundary conditions is in `doc/periodic_bcs.md`. The code map
and the rules for changing the code are in `developers_guide.md` (Periodic Boundary
Conditions) and in the doxygen of `src/periodic_bcs/`; the traps the theory points out
(the byNODES/byVDIM ordering, §2.5; the un-eliminated-$K$ right-hand side, §5.3 and
§13.4; the orientation double-permute, §11.1 and §16.3; the reference-frame restoration,
§13.4) are recorded in the source comments where the code guards against them.


---

# §18. References

Organized by topic. All entries are published papers, books, or software; this
bibliography is self-contained and doubles as a literature map for the alternatives
surveyed in §14.6 (those entries are included even though they are not used inline).

## §18.1 Mortar methods and dual/biorthogonal bases

- Bernardi, C., Maday, Y. & Patera, A. T. (1994). A new nonconforming approach to
  domain decomposition: the mortar element method. In *Nonlinear Partial Differential
  Equations and Their Applications* (Collège de France Seminar, Vol. XI), pp. 13–51.
  Pitman/Longman. — Origin of the mortar method; standard (non-dual) multiplier space.
- Wohlmuth, B. I. (2000). A mortar finite element method using dual spaces for the
  Lagrange multiplier. *SIAM Journal on Numerical Analysis* 38(3), 989–1012.
  DOI 10.1137/S0036142999350929. — The dual-basis construction; diagonal $D$; crosspoint
  modifications; optimal rates.
- Wohlmuth, B. I. (2001). *Discretization Methods and Iterative Solvers Based on Domain
  Decomposition*. Lecture Notes in Computational Science and Engineering, Vol. 17.
  Springer. — Book-length treatment of dual mortar and substructuring solvers.
- Lamichhane, B. P. & Wohlmuth, B. I. (2002). Higher order dual Lagrange multiplier
  spaces for mortar finite element discretizations. *Calcolo* 39(4), 219–237.
  DOI 10.1007/s100920200010. — The
  quadratic (`line-3`) dual (8.2), its discontinuity, and the quartic continuity
  correction.
- Lamichhane, B. P. & Wohlmuth, B. I. (2004). Mortar finite elements for interface
  problems. *Computing* / serendipity dual analysis; see also *M2AN* 38(1), 73–92. —
  The negative-corner-weight obstruction for serendipity (`quad-8`, `hex-20`) elements.
- Lamichhane, B. P., Stevenson, R. P. & Wohlmuth, B. I. (2005). Higher order mortar
  finite element methods in 3D with dual Lagrange multiplier bases. *Numerische
  Mathematik* 102(1), 93–121. DOI 10.1007/s00211-005-0636-z. — The quasi-dual relaxation and $P_{p-1}$-reproducing
  crosspoint weights.
- Lamichhane, B. P. & Wohlmuth, B. I. (2007). Biorthogonal dual basis functions and
  the feasible construction. *Numerische Mathematik* 107(1), 151–170. (Not found in a
  Crossref search; the DOI formerly listed here belongs to Lamichhane, Stevenson & Wohlmuth 2005.)
  — Lumped-positivity criterion; the feasible dual; the
  linear-simplex closed form (7.7) as a special case.
- Oswald, P. & Wohlmuth, B. I. (2001). On polynomial reproduction of dual FE bases. In
  *Domain Decomposition Methods in Science and Engineering*. — The Gauss–Lobatto nodal
  condition for full polynomial reproduction of the dual basis.
- Popp, A., Wohlmuth, B. I., Gee, M. W. & Wall, W. A. (2012). Dual quadratic mortar
  finite element methods for 3D finite deformation contact. *SIAM Journal on Scientific
  Computing* 34(4), B421–B446. DOI 10.1137/110848190. — The basis-transformation
  matrices $T_e$ (the `tri-6` and `quad-8` forms of §8.5).
- Wohlmuth, B. I., Popp, A., Gee, M. W. & Wall, W. A. (2012). An abstract framework for
  a priori estimates for contact problems in 3D with quadratic finite elements.
  *Computational Mechanics* 49(6), 735–747. DOI 10.1007/s00466-012-0704-z. — Convergence rates for quadratic dual mortar.
- Chapelle, D. & Bathe, K.-J. (1993). The inf-sup test. *Computers & Structures*
  47(4–5), 537–545. DOI 10.1016/0045-7949(93)90340-J. — The numerical inf-sup estimate
  behind §9.7's stability evidence.
- Flemisch, B. & Wohlmuth, B. I. (2007). Stable Lagrange multipliers for quadrilateral
  meshes of curved interfaces in 3D. *Computer Methods in Applied Mechanics and
  Engineering* 196(8), 1589–1602. — Boundary modifications on curved interfaces.
- Brivadis, E., Buffa, A., Wohlmuth, B. I. & Wunderlich, L. (2015). Isogeometric mortar
  methods. *Computer Methods in Applied Mechanics and Engineering* 284, 292–319. — The
  $p/1$ (and spline) inf-sup instability and crosspoint remedies.
- Wunderlich, L., Seitz, A., Alaydın, M. D., Wohlmuth, B. I. & Popp, A. (2019).
  Biorthogonal splines for optimal weak patch-coupling in isogeometric analysis with
  applications to finite deformation elasticity. *Computer Methods in Applied Mechanics
  and Engineering* 346, 197–224. arXiv:1806.11535. — Spline dual bases; patch coupling.
- Acharya, S. & Patel, A. (2019). Primal hybrid method for parabolic/elliptic interface
  problems. arXiv:1705.10519. — Background for residual stabilization of mortar
  interface problems.
- Gustafsson, T., Råback, P. & Videman, J. (2022). Stabilized mortar methods for
  elasticity. *Computer Methods in Applied Mechanics and Engineering* 404, 115795.
  arXiv:2209.02418. — Barbosa–Hughes-type stabilization (remedy R3 of §9.3).
- Pazner, W. (2020). Efficient low-order refined preconditioners for high-order
  matrix-free continuous and discontinuous Galerkin methods. *SIAM Journal on Scientific
  Computing* 42(5), A3055–A3083. DOI 10.1137/19M1282052. — Low-order-refined
  discretizations as preconditioners (§9.1).
- Kolev, T. & Pazner, W. (2022). Conservative and accurate solution transfer between
  high-order and low-order refined finite element spaces. *SIAM Journal on Scientific
  Computing* 44(1), A1–A27. DOI 10.1137/21M1403916. — Conservative, constant-preserving,
  high-order-accurate HO–LOR transfer (§9.1).
- Chin, K. (2023). Tribol: mortar contact in MFEM via low-order-refined surfaces. MFEM
  Community Workshop. — The LLNL/MFEM precedent for the LOR surface-projection approach
  (§9).

## §18.2 Computational homogenization and periodic boundary conditions

- Hill, R. (1963). Elastic properties of reinforced solids: some theoretical principles.
  *Journal of the Mechanics and Physics of Solids* 11(5), 357–372.
  DOI 10.1016/0022-5096(63)90036-X. — Average theorem; bounds.
- Hill, R. (1972). On constitutive macro-variables for heterogeneous solids at finite
  strain. *Proceedings of the Royal Society of London A* 326(1565), 131–147.
  DOI 10.1098/rspa.1972.0001. — The finite-strain macrohomogeneity (Hill–Mandel)
  condition.
- Mandel, J. (1972). *Plasticité Classique et Viscoplasticité*. CISM Courses and
  Lectures No. 97. Springer. — The Mandel side of the macrohomogeneity condition.
- Miehe, C. (2003). Computational micro-to-macro transitions for discretized
  micro-structures of heterogeneous materials at finite strains based on the
  minimization of averaged incremental energy. *Computer Methods in Applied Mechanics and
  Engineering* 192(5–6), 559–591. DOI 10.1016/S0045-7825(02)00564-9. — Fluctuation/affine split;
  BC families; computational homogenization framework.
- Geers, M. G. D., Kouznetsova, V. G. & Brekelmans, W. A. M. (2010). Multi-scale
  computational homogenization: trends and challenges. *Journal of Computational and
  Applied Mathematics* 234(7), 2175–2182. — Review; BC-family bracketing and RVE-size
  convergence.
- Reis, F. J. P. & Andrade Pires, F. M. (2014). An adaptive sub-incremental strategy
  for the solution of homogenization-based multi-scale problems. *Computer Methods in
  Applied Mechanics and Engineering* 274, 168–191. — Reference-integrated mortar PBC for
  homogenization, displacement-primal.
- Rodrigues Lopes, I. A., Ferreira, B. P. & Andrade Pires, F. M. (2021). On the efficient
  enforcement of uniform traction and mortar periodic boundary conditions in
  computational homogenisation.
  *Computer Methods in Applied Mechanics and Engineering* 384, 113930.
  DOI 10.1016/j.cma.2021.113930. — The four enforcement variants (A–D); the total-primal
  (Method D) choice; Remark 1; explicit dual forms (Appendix C); multiplier-based stress
  recovery (eq. 37).
- Nervi, S. & Idiart, M. I. (2015). [Periodic homogenization study].
  *International Journal of Plasticity* 65, 30–52. — Periodic homogenization in
  crystal-plasticity context.

## §18.3 Finite-deformation finite-element method and crystal plasticity

- Bonet, J. & Wood, R. D. (2008). *Nonlinear Continuum Mechanics for Finite Element
  Analysis* (2nd ed.). Cambridge University Press. — Updated-Lagrangian finite-strain
  kinematics; the relative deformation gradient.
- Belytschko, T., Liu, W. K., Moran, B. & Elkhodary, K. (2014). *Nonlinear Finite
  Elements for Continua and Structures* (2nd ed.). Wiley. — UL formulation; rate forms;
  the spatial velocity gradient.
- Hughes, T. J. R. (1980). Generalization of selective integration procedures to
  anisotropic and nonlinear media. *International Journal for Numerical Methods in
  Engineering* 15(9), 1413–1418. — B-bar method (the device rejected for higher-order
  LOR in §9.6).
- Strang, G. & Fix, G. J. (1973). *An Analysis of the Finite Element Method*.
  Prentice-Hall. — Exact integration formulas for barycentric monomials over simplices
  (7.4).

## §18.4 Mortar contact mechanics and computational geometry

- Puso, M. A. (2004). A 3D mortar method for solid mechanics. *International Journal for
  Numerical Methods in Engineering* 59(3), 315–336. — Segment-based 3D mortar
  integration.
- Puso, M. A. & Laursen, T. A. (2004). A mortar segment-to-segment contact method for
  large deformation solid mechanics. *Computer Methods in Applied Mechanics and
  Engineering* 193(6–8), 601–629. — The segment integration underlying the clipping
  assembler (§11.2).
- Popp, A., Gee, M. W. & Wall, W. A. (2009). A finite deformation mortar contact
  formulation using a primal–dual active set strategy. *International Journal for
  Numerical Methods in Engineering* 79(11), 1354–1391. DOI 10.1002/nme.2614. — Dual mortar
  in finite-deformation contact.
- Farah, P., Popp, A. & Wall, W. A. (2015). Segment-based vs. element-based integration
  for mortar methods in computational contact mechanics. *Computational Mechanics* 55,
  209–228. — The element-vs-segment integration trade-off referenced in §11.2.
- Sutherland, I. E. & Hodgman, G. W. (1974). Reentrant polygon clipping.
  *Communications of the ACM* 17(1), 32–42. DOI 10.1145/360767.360802. — The convex
  polygon-clipping algorithm for overlap integration.
- Dunavant, D. A. (1985). High degree efficient symmetrical Gaussian quadrature rules
  for the triangle. *International Journal for Numerical Methods in Engineering* 21(6),
  1129–1148. DOI 10.1002/nme.1620210612. — Triangle quadrature rules for sub-triangle
  integration.

## §18.5 Saddle-point systems, algebraic multigrid, and augmented Lagrangian

- Benzi, M., Golub, G. H. & Liesen, J. (2005). Numerical solution of saddle point
  problems. *Acta Numerica* 14, 1–137. — The reference survey: indefiniteness, Krylov
  choice, block preconditioning.
- Murphy, M. F., Golub, G. H. & Wathen, A. J. (2000). A note on preconditioning for
  indefinite linear systems. *SIAM Journal on Scientific Computing* 21(6), 1969–1972. —
  Block/constraint preconditioner spectra.
- Keller, C., Gould, N. I. M. & Wathen, A. J. (2000). Constraint preconditioning for
  indefinite linear systems. *SIAM Journal on Matrix Analysis and Applications* 21(4),
  1300–1317. — Constraint preconditioning (the Path C family; §14.6).
- Saad, Y. (2003). *Iterative Methods for Sparse Linear Systems* (2nd ed.). SIAM. —
  Krylov methods background (MINRES, GMRES, BiCGStab).
- Trefethen, L. N. & Bau, D. (1997). *Numerical Linear Algebra*. SIAM. — Background on
  iterative methods and conditioning.
- Nicolaides, R. A. (1987). Deflation of conjugate gradients with applications to boundary
  value problems. *SIAM Journal on Numerical Analysis* 24(2), 355–365. DOI 10.1137/0724027. —
  Deflation of near-null modes from CG (§14.8).
- Mandel, J. (1993). Balancing domain decomposition. *Communications in Numerical Methods in
  Engineering* 9(3), 233–241. DOI 10.1002/cnm.1640090307. — The balanced coarse correction
  (14.8a).
- Nabben, R. & Vuik, C. (2004). A comparison of deflation and coarse grid correction applied
  to porous media flow. *SIAM Journal on Numerical Analysis* 42(4), 1631–1647. DOI
  10.1137/S0036142903430451. — Deflation is never worse than the one-level preconditioner
  (§14.8).
- Nocedal, J. & Wright, S. J. (2006). *Numerical Optimization* (2nd ed.). Springer. DOI
  10.1007/978-0-387-40065-5. — Trust regions and the dogleg step (ch. 4), nonlinear equations
  (ch. 11) (§14.9).
- Tang, J. M., Nabben, R., Vuik, C. & Erlangga, Y. A. (2009). Comparison of two-level
  preconditioners derived from deflation, domain decomposition and multigrid methods.
  *Journal of Scientific Computing* 39(3), 340–370. DOI 10.1007/s10915-009-9272-6. — Shows the
  balanced form is robust and never worse than the one-level preconditioner (§14.8).
- Xu, J. & Zikatanov, L. (2002). The method of alternating projections and the method
  of subspace corrections in Hilbert space. *Journal of the American Mathematical
  Society* 15(3), 573–597. — The subspace-correction framework underlying AMGF.
- Hestenes, M. R. (1969). Multiplier and gradient methods. *Journal of Optimization
  Theory and Applications* 4(5), 303–320. — The augmented-Lagrangian (method of
  multipliers).
- Powell, M. J. D. (1969). A method for nonlinear constraints in minimization problems.
  In *Optimization* (R. Fletcher, ed.), pp. 283–298. Academic Press. — The companion
  Powell–Hestenes construction.
- Fortin, M. & Glowinski, R. (1983). *Augmented Lagrangian Methods: Applications to the
  Numerical Solution of Boundary-Value Problems*. North-Holland. — Augmented-Lagrangian
  background (§14.6).
- Henson, V. E. & Yang, U. M. (2002). BoomerAMG: a parallel algebraic multigrid solver
  and preconditioner. *Applied Numerical Mathematics* 41(1), 155–177. — The AMG used for
  the stiffness block.
- Baker, A. H., Kolev, T. V. & Yang, U. M. (2010). Improving algebraic multigrid
  interpolation operators for linear elasticity problems. *Numerical Linear Algebra with
  Applications* 17(2–3), 495–517. DOI 10.1002/nla.688. — The rigid-body-mode result
  ($\rho\approx0.07$ vs $0.31$) discussed and declined in §14.4.
- Petrides, S., Hartland, T., Kolev, T., Lee, C. S., Puso, M., Solberg, J., Chin, E. B.,
  Wang, J. & Petra, C. (2025). Algebraic Multigrid with Filtering: An Efficient
  Preconditioner for Interior Point Methods in Large-Scale Contact Mechanics Optimization.
  arXiv:2505.18576 (v2, 2026). — AMGF and the $2(\beta+3)$ condition-number bound (§14.3).
- Golub, G. H., Greif, C. & Varah, J. M. (2005). An algebraic analysis of a block diagonal
  preconditioner for saddle point systems. *SIAM Journal on Matrix Analysis and
  Applications* 27(3), 779–792. DOI 10.1137/04060679X. — The block-diagonal multiplier
  block $\gamma\hat S^{-1}$ for MINRES (§14.2).
- Benzi, M. & Olshanskii, M. A. (2006). An augmented Lagrangian-based approach to the Oseen
  problem. *SIAM Journal on Scientific Computing* 28(6), 2095–2113. DOI 10.1137/050646421. —
  The augmented block-triangular preconditioner for GMRES (§14.2).
- Hoefler, T., Siebert, C. & Lumsdaine, A. (2010). Scalable communication protocols for
  dynamic sparse data exchange. *Proceedings of the 15th ACM SIGPLAN Symposium on
  Principles and Practice of Parallel Programming (PPoPP '10)*, 159–168. DOI
  10.1145/1693453.1693476. — The sparse data exchange used at setup.
- Wiesner, T. A., Popp, A., Gee, M. W. & Wall, W. A. (2021). Algebraic multigrid methods
  for saddle point systems arising from mortar contact formulations. *International
  Journal for Numerical Methods in Engineering* 122(15), 3749–3779. arXiv:1912.09056. —
  Saddle-point AMG for mortar contact (the most directly relevant alternative; §14.6).
- Duan, Y., An, R. & Mo, C. (2024a). [Condensation/solver for contact saddle systems].
  arXiv:2409.14979. — DOF-condensation alternative (§14.6).
- Duan, Y., An, R. & Mo, C. (2024b). [Companion paper]. arXiv:2409.15165. — DOF-condensation
  alternative (§14.6).
- Farhat, C., Lesoinne, M., LeTallec, P., Pierson, K. & Rixen, D. (2001). FETI-DP: a
  dual–primal unified FETI method. *International Journal for Numerical Methods in
  Engineering* 50(7), 1523–1544. — Domain-decomposition substructuring (§14.6).
- Mandel, J. (1993). Balancing domain decomposition. *Communications in Numerical
  Methods in Engineering* 9(3), 233–241. — BDD substructuring (§14.6).
- Spillane, N., Dolean, V., Hauret, P., Nataf, F., Pechstein, C. & Scheichl, R. (2014).
  Abstract robust coarse spaces for systems of PDEs via generalized eigenproblems in the
  overlaps. *Numerische Mathematik* 126(4), 741–770. — Robust coarse spaces for
  heterogeneous systems (§14.6).
- Brezina, M., Falgout, R., MacLachlan, S., Manteuffel, T., McCormick, S. & Ruge, J.
  (2005). Adaptive smoothed aggregation (αSA) multigrid. *SIAM Review* 47(2), 317–346. —
  Adaptive AMG alternative (§14.6).

## §18.6 Software

- ExaConstit — GPU-targeted crystal-plasticity finite-element homogenization code.
  Lawrence Livermore National Laboratory. github.com/LLNL/ExaConstit.
- MFEM — modular finite-element methods library. mfem.org; documentation at
  docs.mfem.org. Provides the `ParSubMesh`, LOR (`fem/lor/`), and transfer-map
  infrastructure used by the surface projector (§9.5).
- PyMFEM — Python bindings for MFEM (prototyping).
- Tribol — interface/contact mechanics library for MFEM; the LOR-surface contact
  precedent (Chin 2023).
- Hypre / BoomerAMG — parallel algebraic multigrid (Henson & Yang 2002); the stiffness-
  block preconditioner.
- Axom — LLNL core infrastructure library; `primal` (computational geometry, polygon
  clipping) supports the non-conforming clipping pipeline (§11.2).
- SuperLU_DIST — distributed sparse direct solver; the AMGF subspace direct solve
  (§14.3). STRUMPACK — documented backup direct solver. MUMPS — considered and rejected
  (no GPU support).
- ExaCMech / SNLS — crystal-plasticity constitutive kernels and nonlinear local solvers.
- RAJA / Umpire / CHAI / CAMP / BLT — the RADIUSS performance-portability and build
  stack underlying the GPU execution model.
- Caliper — performance instrumentation.
- PETSc; Trilinos / MueLu; AMGCL — alternative solver ecosystems referenced for context
  in the solver discussion (§13–§14).

