# NFEM Solids: Code

This repository contains the teaching code for **NFEM for Solids**, a module at RWTH Aachen University created by Tim Brepols. Over seven exercises, you build a nonlinear finite element code for solid mechanics in Python, step by step: from a single 8-node hexahedral element to complete Newton–Raphson simulations that compare hyperelastic material models.

> **Self-study branch: exercise 7 of 7.** Each exercise starts from the solution of the previous one.
>
> - Previous: `git checkout exercise-6`

# Exercise 7: St. Venant–Kirchhoff vs. Neo-Hooke: uniaxial tension and compression

## Objective

In this exercise you will set up a complete finite element simulation of a homogeneous *uniaxial stress* test on a single-element cube and use it to compare two material models over a large stretch range in **tension** and **compression**:

1.  the **St. Venant–Kirchhoff** (SVK) model, the simplest extension of linear elasticity to finite strains,

2.  the compressible **Neo-Hookean** model implemented on the previous sheet.

You will complete the driver script `run()` (Dirichlet boundary conditions, the tension and compression load cases) and the plotting routine `plot_stress_stretch`, and then interpret the resulting stress–stretch curves. The goal is to understand *why* the SVK model, despite being geometrically exact, is unsuitable for problems involving large compressive strains.

## Notation and Setting

**Uniaxial stress state.** We load a unit cube ($`a = b = c = 1`$, one trilinear hexahedral element) along the $`x_{1}`$-axis. In a homogeneous uniaxial stress state the deformation gradient is diagonal,

```math
\mathbf{F} = \operatorname{diag}(\lambda_{1},\, \lambda_{\mathrm{t}},\, \lambda_{\mathrm{t}}),
\qquad
S_{11} \neq 0, \quad \text{all other } S_{IJ} = 0,
```

where $`\lambda_{1}`$ is the axial stretch and $`\lambda_{\mathrm{t}}`$ the transverse stretch that adjusts itself such that the lateral surfaces remain stress-free. The boundary conditions must therefore *suppress rigid body motions and enforce symmetry without constraining the lateral contraction*: the three faces $`X_{1}=0`$, $`X_{2}=0`$, $`X_{3}=0`$ are fixed only in their respective normal directions (symmetry conditions), while all remaining dofs stay free.

**Loading.** The load is applied as a Neumann boundary condition: a constant nominal traction $`q`$ (force per undeformed area) acts on the face $`X_{1} = a`$ in the positive $`x_{1}`$-direction for *tension* ($`q_{+} > 0`$) and in the negative $`x_{1}`$-direction for *compression* ($`q_{-} < 0`$). The solver applies the load incrementally and stores, per load step, the axial stretch $`\lambda_{1}`$ in `domain.stretch_lam` and the corresponding axial stress in `domain.stress_lam`.

**Remark (Reading the curves).** For the comparison it is convenient to plot the axial stress over the axial stretch $`\lambda_{1} \in (0, \infty)`$, where $`\lambda_{1} = 1`$ is the undeformed state, $`\lambda_{1} > 1`$ tension and $`0 < \lambda_{1} < 1`$ compression. A physically reasonable model must satisfy the growth conditions

```math
\psi \to \infty \quad \text{as} \quad J \to 0^{+}
\qquad\text{and}\qquad
\psi \to \infty \quad \text{as} \quad J \to \infty,
```

i.e. compressing the body to zero volume must cost infinite energy.

## Tasks

### Task 1: Dirichlet boundary conditions for uniaxial stress

Complete the corresponding TODO in `run()` (`scripts.fem_simu.main_el`):

1.  Sketch the unit cube with its 8 nodes and their global dof numbering ($`\mathrm{dof} = 3\,\cdot\,\mathrm{node} + i`$, $`i = 0,1,2`$ for $`x_{1}, x_{2}, x_{3}`$). Identify which nodes lie on the symmetry planes $`X_{1}=0`$, $`X_{2}=0`$ and $`X_{3}=0`$.

2.  Derive the list `dirichlet_idx` of *constrained* dofs: on each symmetry plane only the displacement component normal to that plane is set to zero.

3.  Collect the remaining dofs in `idx_tokeep` and assign both lists to `domain.dirichlet_idx` and `domain.idx_tokeep`.

### Task 2: Tension and compression load cases

Complete the two load-case TODOs in `run()`:

1.  **Tension:** assemble the nodal force vector with `get_force(domain, q_pos, f_direction_pos, region_Neumann)`, assign it to `domain.force`, solve with `mech.solve_problem(domain, solver_config)` and store `domain.stretch_lam` / `domain.stress_lam` as `stretch_tension` / `stress_tension`.

2.  **Compression:** repeat the procedure with `q_neg` and `f_direction_neg`.

3.  Concatenate the reversed compression arrays with the tension arrays into single monotonically ordered arrays `stretch` and `stress`, so that one continuous curve from $`\lambda_{1,\min} < 1`$ to $`\lambda_{1,\max} > 1`$ results.

### Task 3: Plot routine

Implement `plot_stress_stretch(stretch, stress, ax=None, **kwargs)` so that the stress–stretch curves from the simulations can be visualised and compared.

### Task 4: Comparison SVK vs. Neo-Hooke

Run the simulation twice: once with `mat = StVenantKirchhoff` and once with `mat = NeoHooke`. Plot both stretch-stress curves into one diagram.

1.  **Tension.** For which stretch range do the two models (and the small-strain solution $`\sigma = E\,\varepsilon`$) coincide? Where do they start to deviate noticeably?

2.  **Compression** Compare the compressive response of the two models: explain why the SVK stress softens and becomes non-monotone as $`\lambda_{1}`$ decreases, how this affects Newton–Raphson convergence, and why Neo-Hooke remains suitable for large compressive deformations.

---
## Requirements

- Python 3.11 or higher  
- Recommended: Create a virtual environment to keep dependencies isolated

Install required packages:

```bash
pip install -r requirements.txt
```

It is recommended to install the dependencies inside a virtual environment, for example:

```bash
python -m venv nfem_venv
source nfem_venv/bin/activate
pip install -r requirements.txt
```

> **NOTE**: the package `pypardiso` only works on Intel chips, instead `scikit-umfpack` can be used for Apple Silicon chips. The `requirements.txt` should handle this automatically, however you may need to check for additional dependencies.
---


## Running the code

To run the main program:

```bash
python -m scripts.fem_simu.main
```


---

## Contact

For questions regarding the implementation, please contact us at:

[domen.macek@ifam.rwth-aachen.de](mailto:domen.macek@ifam.rwth-aachen.de)
