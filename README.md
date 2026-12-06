# NFEM Solids: Code

This repository contains the teaching code for **NFEM for Solids**, a module at RWTH Aachen University created by Tim Brepols. Over seven exercises, you build a nonlinear finite element code for solid mechanics in Python, step by step: from a single 8-node hexahedral element to complete Newton–Raphson simulations that compare hyperelastic material models.

> **Self-study branch: exercise 3 of 7.** Each exercise starts from the solution of the previous one.
>
> - Previous: `git checkout exercise-2`
> - Next: `git checkout exercise-4` (contains the solution of this exercise)

# Exercise 3: Kinetics & St. Venant–Kirchhoff material model

## Objective

In the previous exercise, the element kinematics was implemented: the deformation gradient $`\mathbf{F}^h`$ and the Green–Lagrange strain $`\mathbf{E}^h`$ were computed at each quadrature point. This exercise continues with the material response in the reference configuration. In the $`\mathbf{S},\mathbf{E}`$ formulation used in the lecture notes, a hyperelastic material is defined by a free-energy density $`\psi(\mathbf{E})`$. Differentiating this energy with respect to $`\mathbf{E}`$ gives the second Piola–Kirchhoff stress $`\mathbf{S}^h`$, and differentiating once more gives the consistent material tangent $`\mathbb{C}_{SE}`$, represented in Voigt notation by $`\mathbf{D}_{SE}`$.

We use the St. Venant–Kirchhoff material model. Its Helmholtz free-energy density is quadratic in the Green–Lagrange strain,

```math
\psi(\mathbf{E})
= \frac{\lambda}{2}\,\big(\operatorname{tr}\mathbf{E}\big)^2
+ \mu\,\operatorname{tr}\!\big(\mathbf{E}^2\big),
\tag{Holzapfel, Eq. 6.151}
```

where $`\lambda`$ and $`\mu`$ are the Lamé constants. The goal is to implement this material law in the Python code, evaluate it at all quadrature points of an element, and verify the result with simple strain states.

## Notation and Setting

At a quadrature point, let $`\mathbf{E}^h\in\mathbb{R}^{3\times 3}`$ denote the symmetric Green–Lagrange strain tensor and let $`\mathbf{I}`$ be the second-order identity. The stress and material tangent are obtained by differentiating the free energy:

```math
\mathbf{S}^h = \frac{\partial \psi}{\partial \mathbf{E}}(\mathbf{E}^h),
\qquad
\mathbb{C}_{SE} = \frac{\partial \mathbf{S}}{\partial \mathbf{E}}
= \frac{\partial^2 \psi}{\partial \mathbf{E}^2} .
```

For the St. Venant–Kirchhoff model this gives

```math
\mathbf{S}^h
= \lambda\,\operatorname{tr}(\mathbf{E}^h)\,\mathbf{I}+2\mu\,\mathbf{E}^h,
\qquad
(\mathbb{C}_{SE})_{IJKL}
= \lambda\,\delta_{IJ}\delta_{KL}
+\mu\big(\delta_{IK}\delta_{JL}+\delta_{IL}\delta_{JK}\big).
```

We use the Voigt convention from the lecture notes. The strain vector contains engineering shear components, while the stress vector contains the tensor shear components:

```math
\{\mathbf{E}^h\}
= \big[\,E^h_{11},\;E^h_{22},\;E^h_{33},\;2E^h_{12},\;2E^h_{23},\;2E^h_{13}\,\big]^{\intercal},
\qquad
\{\mathbf{S}^h\}
= \big[\,S^h_{11},\;S^h_{22},\;S^h_{33},\;S^h_{12},\;S^h_{23},\;S^h_{13}\,\big]^{\intercal}.
```

In the code, these are stored as the vectors `E` and `PK2`. The Voigt representation of the tangent is denoted by $`\mathbf{D}_{SE}`$ in the lecture notes and stored in the code variable `D_SE`. It is defined by

```math
\{\mathbf{S}^h\} = \mathbf{D}_{SE}\,\{\mathbf{E}^h\}.
```

With the ordering $`(11,22,33,12,23,13)`$ this matrix is

```math
\mathbf{D}_{SE} =
\begin{bmatrix}
\lambda+2\mu & \lambda & \lambda & 0 & 0 & 0\\
\lambda & \lambda+2\mu & \lambda & 0 & 0 & 0\\
\lambda & \lambda & \lambda+2\mu & 0 & 0 & 0\\
0 & 0 & 0 & \mu & 0 & 0\\
0 & 0 & 0 & 0 & \mu & 0\\
0 & 0 & 0 & 0 & 0 & \mu
\end{bmatrix}.
```

The Lamé constants are computed from Young’s modulus $`E`$ and Poisson’s ratio $`\nu`$ as

```math
\lambda = \frac{E\,\nu}{(1+\nu)(1-2\nu)},
\qquad
\mu = \frac{E}{2(1+\nu)} .
```

## Tasks

1.  **Implementation.**  
    Complete the material model and the kinetics loops without changing the given function signatures or the expected return shapes.

    *(a) Material model.* Complete `StVenantKirchhoff`. For one quadrature-point strain vector `E`, compute the Lamé constants, assemble $`\mathbf{D}_{SE}`$, and return both `D_SE` and the stress vector `PK2`.

    *(b) Element kinetics loop.* Complete `element_kinetics`, which evaluates the material model at every quadrature point of one element, and `kinetics`, which loops over all elements and stores `PK2` and `D_SE` back on the `domain`.

    The material model is passed into `element_kinetics` as the callable `mat`. This keeps the constitutive law separate from the element loop, so another material model can be used without changing the loop structure.

2.  **Verification.**  
    Use $`E=210\,\mathrm{GPa}`$ and $`\nu=0.3`$. Verify the implementation against closed-form strain states at one quadrature point, and then repeat the same checks through the element-level kinetics loop.

    1.  *Zero strain.* For $`\{\mathbf{E}^h\}=\mathbf{0}`$, confirm $`\{\mathbf{S}^h\}=\mathbf{0}`$ while $`\mathbf{D}_{SE}`$, stored as `D_SE`, is the nonzero stiffness matrix above.

    2.  *Uniaxial strain.* For $`E^h_{11}=\varepsilon`$ and all other strain components zero, confirm $`S^h_{11}=(\lambda+2\mu)\varepsilon`$, $`S^h_{22}=S^h_{33}=\lambda\varepsilon`$, and all shear stresses vanish.

    3.  *Pure shear.* For $`E^h_{12}=\gamma`$ and all other strain components zero, the Voigt input has fourth component $`2\gamma`$. Confirm that the only nonzero shear stress is $`S^h_{12}=2\mu\gamma`$.

## Reference

Holzapfel, G. A. (2000). *Nonlinear Solid Mechanics: A Continuum Approach for Engineering*. John Wiley & Sons, Chichester. ISBN 978-0-471-82319-3. See Eq. (6.151).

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
