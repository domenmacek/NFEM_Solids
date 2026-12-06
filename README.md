# NFEM Solids: Code

This repository contains the teaching code for **NFEM for Solids**, a module at RWTH Aachen University created by Tim Brepols. Over seven exercises, you build a nonlinear finite element code for solid mechanics in Python, step by step: from a single 8-node hexahedral element to complete Newton–Raphson simulations that compare hyperelastic material models.

> **Self-study branch: exercise 2 of 7.** Each exercise starts from the solution of the previous one.
>
> - Previous: `git checkout exercise-1`
> - Next: `git checkout exercise-3` (contains the solution of this exercise)

# Exercise 2: Kinematics

## Objective

In a finite-strain finite element formulation, the kinematic quantities are computed from the nodal motion of each element. Starting from the reference coordinates $`\mathbf{X}_I^e`$ and the nodal displacements $`\mathbf{d}_I^e`$, the current nodal coordinates $`\mathbf{x}_I^e`$ are formed and used to evaluate the deformation gradient $`\mathbf{F}^h`$ at the quadrature points. From this, the Green–Lagrange strain $`\mathbf{E}^h`$ provides a frame-indifferent measure of local deformation.

The goal of this exercise is to implement these kinematic quantities in Python code and verify them using homogeneous deformations with known analytical results.

## Notation and Setting

Consider a single element $`B_0^e`$ with $`n_{\mathrm{en}}`$ nodes. Following the notation of the lecture notes, local element nodes are indexed by $`I`$. Let $`\mathbf{X}_I^e \in \mathbb{R}^3`$ be the reference (material) coordinates of local node $`I`$ and let $`\mathbf{d}_I^e \in \mathbb{R}^3`$ be its nodal displacement vector, so the current (spatial) coordinates are

```math
\mathbf{x}_I^e \;=\; \mathbf{X}_I^e + \mathbf{d}_I^e .
```

The geometry is interpolated isoparametrically with shape functions $`N_I^e(\boldsymbol{\xi})`$. At a quadrature point $`q`$ the gradients of the shape functions with respect to the *physical coordinates of the reference configuration*, i.e. the material coordinates $`\mathbf{X}`$, are

```math
\operatorname{Grad} N_I^e
=
\begin{bmatrix}
N^e_{I,1} & N^e_{I,2} & N^e_{I,3}
\end{bmatrix}^{\intercal},
\qquad
N^e_{I,A} = \frac{\partial N_I^e}{\partial X_A},
\quad A=1,2,3 .
```

In the code skeleton these values are stored as `DxN[q, I, A]` $`= N^e_{I,A}|_{\boldsymbol{\xi}_q}`$. Displacement degrees of freedom are stored with three DOFs per node in a global vector $`\mathbf{d}`$, so local node $`I`$ owns the corresponding three entries in the element vector $`\mathbf{d}^e`$.

## Tasks

1.  **Implementation.**  
    Complete the two functions in the code. The driver `kinematics` loops over all elements and stores the results back into the `domain`; the worker `element_kinematics` computes $`\mathbf{F}^h`$ and $`\{\mathbf{E}^h\}`$ for one element at all of its quadrature points. Do not change the signatures or the expected return shapes.

    Use the lecture-note kinematics

    ```math
    \mathbf{F}^h = \mathbf{I} + \operatorname{Grad}\mathbf{u}^h,
    \qquad
    \mathbf{E}^h = \tfrac{1}{2}\!\left((\mathbf{F}^h)^{\intercal}\mathbf{F}^h
    - \mathbf{I}\right).
    ```

    In component form, when the current nodal coordinates $`\mathbf{x}_I^e = \mathbf{X}_I^e + \mathbf{d}_I^e`$ are used directly,

    ```math
    F^h_{iA}(q)
    = \sum_{I=1}^{n_{\mathrm{en}}} (x_I^e)_i\,N^e_{I,A}\big|_{q}
    = \sum_I (x_I^e)_i\,\texttt{DxN[q,I,A]} .
    ```

    Store the Green–Lagrange strain in the lecture-note Voigt convention

    ```math
    \{\mathbf{E}^h\} =
    \big[\,E^h_{11},\; E^h_{22},\; E^h_{33},\; 2E^h_{12},\; 2E^h_{23},\;
    2E^h_{13}\,\big]^{\intercal} .
    ```

2.  **Verification.**  
    Verify your implementation on a single 8-node hexahedral element subjected to homogeneous deformations, for which $`\mathbf{F}^h`$ and $`\{\mathbf{E}^h\}`$ are constant in space and known analytically:

    1.  *Uniaxial stretch*: prescribe the homogeneous deformation gradient $`\mathbf{F}_{\mathrm{ana}} = \operatorname{diag}(\lambda,1,1)`$ by setting the nodal displacements to $`\mathbf{d}_I^e = (\mathbf{F}_{\mathrm{ana}}-\mathbf{I})\mathbf{X}_I^e`$. Confirm the expected stretch and Green–Lagrange strain at every quadrature point.

    2.  *Simple shear*: prescribe $`\mathbf{F}_{\mathrm{ana}} = \mathbf{I}+\gamma\,\mathbf{e}_1\otimes \mathbf{e}_2`$ using $`\mathbf{d}_I^e = (\mathbf{F}_{\mathrm{ana}}-\mathbf{I})\mathbf{X}_I^e`$. Check that the shear component $`E^h_{12}`$ is nonzero while the normal strains match the analytical result.

    3.  *Rigid rotation*: prescribe a proper rotation $`\mathbf{F}_{\mathrm{ana}}=\mathbf{R}`$ about the $`z`$-axis using $`\mathbf{d}_I^e = (\mathbf{R}-\mathbf{I})\mathbf{X}_I^e`$ and confirm $`\mathbf{E}^h \approx \mathbf{0}`$ to machine precision, even though $`\mathbf{F}^h \neq \mathbf{I}`$.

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
