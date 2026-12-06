# NFEM Solids: Code

This repository contains the teaching code for **NFEM for Solids**, a module at RWTH Aachen University created by Tim Brepols. Over seven exercises, you build a nonlinear finite element code for solid mechanics in Python, step by step: from a single 8-node hexahedral element to complete Newton–Raphson simulations that compare hyperelastic material models.

> **Self-study branch: exercise 4 of 7.** Each exercise starts from the solution of the previous one.
>
> - Previous: `git checkout exercise-3`
> - Next: `git checkout exercise-5` (contains the solution of this exercise)

# Exercise 4: Element internal force vector, element tangent matrix

## Objective

In this exercise, you implement two element-level routines that are central to an implicit nonlinear finite element solver for 3D solid mechanics in a *Total Lagrangian* (TL) $`\mathbf{S},\mathbf{E}`$ setting:

- `element_F_int` — the element internal force vector $`\mathbf{f}^{e}_{\mathrm{int}}`$, and

- `element_K_T` — the element tangent matrix $`\mathbf{K}^{e}_{T}`$.

Both quantities are evaluated by quadrature over the parent element. The element tangent splits into material and geometric contributions,

```math
\mathbf{K}^{e}_{T}
= \mathbf{K}^{e}_{\mathrm{mat}} + \mathbf{K}^{e}_{\mathrm{geo}} .
```

The Python skeleton in `src/fe_engine/assembler.py` already contains the degree-of-freedom (DOF) bookkeeping; complete the parts marked `# TODO`.

## Notation and Setting

Consider one element $`B_0^e`$ with $`n_{\mathrm{en}}`$ nodes and $`n_{\mathrm{dof}}^{e}=3n_{\mathrm{en}}`$ local degrees of freedom. Quantities are evaluated at quadrature points $`\boldsymbol{\xi}_q`$, $`q=1,\ldots,n_q`$, with weights $`w_q`$ and geometric Jacobian determinant $`\det\mathbf{J}^{e}_q`$.

##### Kinematics and constitutive quantities.

At each quadrature point, the kinematics routine provides the deformation gradient $`\mathbf{F}^h`$ and the Green–Lagrange strain

```math
\mathbf{E}^h = \tfrac{1}{2}\!\left((\mathbf{F}^h)^{\intercal}\mathbf{F}^h
- \mathbf{I}\right).
```

The work-conjugate stress is the second Piola–Kirchhoff stress $`\mathbf{S}^h`$. The material model provides its Voigt vector $`\{\mathbf{S}^h\}`$ and the tangent matrix $`\mathbf{D}_{SE}`$, which represents $`\mathbb{C}_{SE}`$ in Voigt notation. Following the lecture-note convention,

```math
\{\mathbf{E}^h\} =
\begin{bmatrix} E^h_{11} & E^h_{22} & E^h_{33} & 2E^h_{12} & 2E^h_{23} & 2E^h_{13}\end{bmatrix}^{\intercal},
\qquad
\{\mathbf{S}^h\} =
\begin{bmatrix} S^h_{11} & S^h_{22} & S^h_{33} & S^h_{12} & S^h_{23} & S^h_{13}\end{bmatrix}^{\intercal}.
```

The shear ordering is $`(12,23,13)`$.

##### Strain–displacement matrix $`\mathbf{B}^{e}_{S}`$.

The variation of the Green–Lagrange strain is written in Voigt form as

```math
\{\delta\mathbf{E}^h\}=\mathbf{B}^{e}_{S}\,\delta\mathbf{d}^{e},
\qquad
\mathbf{B}^{e}_{S}=
\begin{bmatrix}
\mathbf{B}^{e}_{S,1} & \mathbf{B}^{e}_{S,2} & \cdots &
\mathbf{B}^{e}_{S,n_{\mathrm{en}}}
\end{bmatrix}.
```

For local node $`I`$, let

```math
\operatorname{Grad}N_I^e =
\begin{bmatrix} N^e_{I,1} & N^e_{I,2} & N^e_{I,3}\end{bmatrix}^{\intercal},
\qquad
N^e_{I,A}=\frac{\partial N_I^e}{\partial X_A}.
```

The corresponding $`6\times3`$ block of $`\mathbf{B}^{e}_{S}`$ is

```math
\tag{1}
\mathbf{B}^{e}_{S,I} =
\begin{bmatrix}
F^h_{11}N^e_{I,1} & F^h_{21}N^e_{I,1} & F^h_{31}N^e_{I,1} \\
F^h_{12}N^e_{I,2} & F^h_{22}N^e_{I,2} & F^h_{32}N^e_{I,2} \\
F^h_{13}N^e_{I,3} & F^h_{23}N^e_{I,3} & F^h_{33}N^e_{I,3} \\
F^h_{11}N^e_{I,2}+F^h_{12}N^e_{I,1} &
F^h_{21}N^e_{I,2}+F^h_{22}N^e_{I,1} &
F^h_{31}N^e_{I,2}+F^h_{32}N^e_{I,1} \\
F^h_{12}N^e_{I,3}+F^h_{13}N^e_{I,2} &
F^h_{22}N^e_{I,3}+F^h_{23}N^e_{I,2} &
F^h_{32}N^e_{I,3}+F^h_{33}N^e_{I,2} \\
F^h_{11}N^e_{I,3}+F^h_{13}N^e_{I,1} &
F^h_{21}N^e_{I,3}+F^h_{23}N^e_{I,1} &
F^h_{31}N^e_{I,3}+F^h_{33}N^e_{I,1}
\end{bmatrix}.
```

Thus $`\mathbf{B}^{e}_{S}\in\mathbb{R}^{6\times 3n_{\mathrm{en}}}`$.

##### Element internal force vector.

The element internal force vector in the $`\mathbf{S},\mathbf{E}`$ formulation is

```math
\tag{2}
\mathbf{f}^{e}_{\mathrm{int}}
= \int_{B_0^e} (\mathbf{B}^{e}_{S})^{\intercal}\{\mathbf{S}^h\}\,\mathrm{d}V
\approx
\sum_{q=1}^{n_q}
(\mathbf{B}^{e}_{S,q})^{\intercal}\{\mathbf{S}^h_q\}\,
\det\mathbf{J}^{e}_q\,w_q .
```

##### Material tangent contribution.

```math
\tag{3}
\mathbf{K}^{e}_{\mathrm{mat}}
= \int_{B_0^e} (\mathbf{B}^{e}_{S})^{\intercal}\mathbf{D}_{SE}\,
\mathbf{B}^{e}_{S}\,\mathrm{d}V
\approx
\sum_{q=1}^{n_q}
(\mathbf{B}^{e}_{S,q})^{\intercal}\mathbf{D}_{SE,q}\,
\mathbf{B}^{e}_{S,q}\,\det\mathbf{J}^{e}_q\,w_q .
```

##### Geometric tangent contribution.

Reassemble $`\mathbf{S}^h\in\mathbb{R}^{3\times3}`$ from the Voigt vector $`\{\mathbf{S}^h\}`$. For local nodes $`I`$ and $`K`$, the form is

```math
\tag{4}
\mathbf{K}^{e}_{\mathrm{geo},IK}
= \int_{B_0^e}
\left(\operatorname{Grad}N_I^e\right)^{\intercal}
\mathbf{S}^h\operatorname{Grad}N_K^e\,\mathbf{I}\,\mathrm{d}V .
```

After quadrature this becomes

```math
\mathbf{K}^{e}_{\mathrm{geo},IK}
\approx
\sum_{q=1}^{n_q}
\left(\operatorname{Grad}N_I^e\right)^{\intercal}_q
\mathbf{S}^h_q\left(\operatorname{Grad}N_K^e\right)_q\,
\mathbf{I}\,\det\mathbf{J}^{e}_q\,w_q .
```

##### DOF layout and assembly (given).

The local element vector uses a node-interleaved layout,

```math
\mathbf{d}^{e}=
\begin{bmatrix}
(\mathbf{d}^{e}_{1})^{\intercal} & (\mathbf{d}^{e}_{2})^{\intercal} & \cdots &
(\mathbf{d}^{e}_{n_{\mathrm{en}}})^{\intercal}
\end{bmatrix}^{\intercal}
\in\mathbb{R}^{3n_{\mathrm{en}}}.
```

In the code, local node $`I`$ with global id `ID_I` owns the three global DOFs $`3\,\texttt{ID\_I}`$, $`3\,\texttt{ID\_I}+1`$, and $`3\,\texttt{ID\_I}+2`$. The index list `dofs_i` and the COO arrays `Row`, `Col` are given. The sparse assembler expects the element tangent matrix as a flat value array in column-major order:

```math
\texttt{Row} = \mathrm{repeat}(\texttt{dofs\_i},n_{\mathrm{dof}}^{e}),\quad
\texttt{Col} = \mathrm{tile}(\texttt{dofs\_i},n_{\mathrm{dof}}^{e}),\quad
\texttt{values} = \texttt{K\_e.ravel(order='F')}.
```

## Tasks

Complete the skeleton in `src/fe_engine/assembler.py`. The DOF mapping, COO index arrays, and function signatures are given.

1.  **Strain–displacement matrix $`\mathbf{B}^{e}_{S}`$.** Implement Eq. (1) at every quadrature point and for every local node, using `el_DxN` for $`N^e_{I,A}`$ and `el_F` for $`\mathbf{F}^h`$. Pay attention to the Voigt row ordering $`(11,22,33,12,23,13)`$.

2.  **Internal force vector.** In `element_F_int`, evaluate $`(\mathbf{B}^{e}_{S})^{\intercal}\{\mathbf{S}^h\}`$ at each quadrature point and integrate according to Eq. (2). Return `dofs_i` and the internal force vector in the same node-interleaved layout.

3.  **Material tangent contribution.** Using $`\mathbf{B}^{e}_{S}`$ and the material tangent `el_D_SE` (the code storage of $`\mathbf{D}_{SE}`$), evaluate $`(\mathbf{B}^{e}_{S})^{\intercal}\mathbf{D}_{SE}\mathbf{B}^{e}_{S}`$ at each quadrature point and integrate according to Eq. (3).

4.  **Geometric tangent contribution.** Rebuild $`\mathbf{S}^h`$ from `el_PK2`, form $`(\operatorname{Grad}N_I^e)^{\intercal}\mathbf{S}^h \operatorname{Grad}N_K^e`$ for each node pair, multiply by $`\mathbf{I}`$, and integrate according to Eq. (4).

5.  **Assemble and flatten $`\mathbf{K}^{e}_{T}`$.** Add $`\mathbf{K}^{e}_{\mathrm{mat}}`$ and $`\mathbf{K}^{e}_{\mathrm{geo}}`$ in the node-interleaved layout. Return `Row`, `Col`, and `K_e.ravel(order='F')`.

6.  **Verification.** Run the `main.py` script to check the symmetry of the global tangent matrix, inspect its eigenvalues, and plot its sparsity pattern.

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
