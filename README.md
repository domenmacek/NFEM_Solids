# NFEM Solids: Code

This repository contains the teaching code for **NFEM for Solids**, a module at RWTH Aachen University created by Tim Brepols. Over seven exercises, you build a nonlinear finite element code for solid mechanics in Python, step by step: from a single 8-node hexahedral element to complete Newton–Raphson simulations that compare hyperelastic material models.

> **Self-study branch: exercise 1 of 7.** Each exercise starts from the solution of the previous one.
>
> - Next: `git checkout exercise-2` (contains the solution of this exercise)

# Exercise 1: 8-Node Hexahedral Element

## Objective

In this exercise, you will implement the following functions:

- `GaussPoints()`

- `Hex()`

- `get_shapes_in_p()`

- `Hex8()`

The goal is to implement shape functions, shape function derivatives, Jacobians, and derivatives with respect to physical element coordinates for a linear 8-node hexahedral finite element.

## Reference Element

Following the lecture notes, the computations are carried out on a standard parent element. The parent coordinates are denoted by

```math
\boldsymbol{\xi}
=
\begin{bmatrix}
\xi \\ \eta \\ \zeta
\end{bmatrix}.
```

The parent element is defined by

```math
(\xi,\eta,\zeta)\in[-1,1]^3.
```

The local node numbering is

```math
\begin{array}{c|c}
\text{Node} & (\xi,\eta,\zeta)\\
\hline
1 & (-1,-1,-1)\\
2 & (+1,-1,-1)\\
3 & (+1,+1,-1)\\
4 & (-1,+1,-1)\\
5 & (-1,-1,+1)\\
6 & (+1,-1,+1)\\
7 & (+1,+1,+1)\\
8 & (-1,+1,+1)
\end{array}
```

## Function `GaussPoints()`

To numerically integrate quantities over the element volume, use a Gauss quadrature rule. For a linear Hex8 element, use a two-point Gauss rule in each coordinate direction. Let

```math
a=\frac{1}{\sqrt{3}}.
```

The complete three-dimensional quadrature rule contains the following discrete coordinates:

```math
\begin{array}{c|ccc|c}
p & \xi^{(p)} & \eta^{(p)} & \zeta^{(p)} & w^{(p)} \\
\hline
1 & -a & -a & -a & 1 \\
2 &  a & -a & -a & 1 \\
3 &  a &  a & -a & 1 \\
4 & -a &  a & -a & 1 \\
5 & -a & -a &  a & 1 \\
6 &  a & -a &  a & 1 \\
7 &  a &  a &  a & 1 \\
8 & -a &  a &  a & 1
\end{array}
```

### Task 1

Implement `GaussPoints()` such that it returns:

1.  the coordinates of all eight Gauss points,

2.  the corresponding integration weights.

## Function `Hex()`

For a Hex8 element, each shape function is obtained as a product of three linear factors in $`\xi`$, $`\eta`$, and $`\zeta`$. If the parent coordinates of node $`I`$ are denoted by $`(\xi_I,\eta_I,\zeta_I)`$, then

```math
N_I(\xi,\eta,\zeta)
=
\frac{1}{8}(1+\xi\xi_I)(1+\eta\eta_I)(1+\zeta\zeta_I),
\qquad I=1,\ldots,8.
```

Equivalently,

```math
\begin{aligned}
N_1 &= \frac{1}{8}(1-\xi)(1-\eta)(1-\zeta), &
N_2 &= \frac{1}{8}(1+\xi)(1-\eta)(1-\zeta), \\
N_3 &= \frac{1}{8}(1+\xi)(1+\eta)(1-\zeta), &
N_4 &= \frac{1}{8}(1-\xi)(1+\eta)(1-\zeta), \\
N_5 &= \frac{1}{8}(1-\xi)(1-\eta)(1+\zeta), &
N_6 &= \frac{1}{8}(1+\xi)(1-\eta)(1+\zeta), \\
N_7 &= \frac{1}{8}(1+\xi)(1+\eta)(1+\zeta), &
N_8 &= \frac{1}{8}(1-\xi)(1+\eta)(1+\zeta).
\end{aligned}
```

### Task 2

Implement the eight trilinear shape functions $`N_1,\ldots,N_8.`$

### Task 3

Compute the parent-coordinate derivatives and store them as follows:

1.  Compute

    ```math
    \frac{\partial N_i}{\partial \boldsymbol{\xi}}
    =
    \begin{pmatrix}
    \frac{\partial N_i}{\partial \xi} \\
    \frac{\partial N_i}{\partial \eta} \\
    \frac{\partial N_i}{\partial \zeta}
    \end{pmatrix}.
    ```

2.  Store the parent-coordinate derivatives in the matrix

    ```math
    \mathbf{D}_{\xi}N=
    \begin{bmatrix}
    \frac{\partial N_1}{\partial \xi} &
    \frac{\partial N_1}{\partial \eta} &
    \frac{\partial N_1}{\partial \zeta}
    \\
    \vdots & \vdots & \vdots
    \\
    \frac{\partial N_8}{\partial \xi} &
    \frac{\partial N_8}{\partial \eta} &
    \frac{\partial N_8}{\partial \zeta}
    \end{bmatrix}.
    ```

## Function `get_shapes_in_p()`

The values of the shape functions and their derivatives are needed at every Gauss point.

Suppose

```math
\mathbf{g}^{(p)}
=
(\xi^{(p)},\eta^{(p)},\zeta^{(p)})
```

is the coordinate vector of Gauss point $`p`$.

### Task 4

For every Gauss point:

1.  Evaluate the shape functions and the shape function derivatives.

2.  Store all values in arrays containing data for all integration points.

## Function `Hex8()`

Consider the physical nodal coordinates of element $`e`$

```math
\mathbf{X}^e_I=(X^e_{I1},X^e_{I2},X^e_{I3})^\intercal.
```

The isoparametric mapping from the parent element to the physical element is

```math
\mathbf{X}^h(\boldsymbol{\xi})
=
\sum_{I=1}^{8}
N_I(\boldsymbol{\xi})\,
\mathbf{X}^e_I.
```

### Jacobian Matrix

The Jacobian matrix is defined as

```math
\mathbf{J}^e(\boldsymbol{\xi})
=
\frac{\partial \mathbf{X}^h}{\partial \boldsymbol{\xi}}.
```

Its entries are obtained from the derivatives of the shape functions and the nodal coordinates. Componentwise,

```math
\frac{\partial X^h_A}{\partial \xi_j}
=
\sum_{I=1}^{8}X^e_{IA}\frac{\partial N_I}{\partial \xi_j},
\qquad A,j=1,2,3.
```

In matrix form,

```math
\mathbf{J}^e(\boldsymbol{\xi})
=
\sum_{I=1}^{8}
\mathbf{X}^e_I
\left(\frac{\partial N_I}{\partial \boldsymbol{\xi}}\right)^\intercal.
```

### Task 5

Implement the expression for the Jacobian matrix at each Gauss point.

### Determinant

The determinant $`\det(\mathbf{J}^e)`$ represents the local volume scaling between the parent element and the physical element. The determinant is needed when integrating over the physical element, because it transforms the parent-element volume measure into the physical volume measure:

```math
dV=\det(\mathbf{J}^e)\,d\widehat{V}.
```

For a valid element, the mapping must preserve orientation, so $`\det(\mathbf{J}^e)>0.`$

### Task 6

Compute $`\det(\mathbf{J}^e)`$ at each Gauss point and store the resulting values in an array.

### Transformation of Derivatives

The derivatives with respect to the physical element coordinates are required:

```math
\operatorname{Grad}N_I
=
\begin{pmatrix}
\frac{\partial N_I}{\partial X_1} \\
\frac{\partial N_I}{\partial X_2} \\
\frac{\partial N_I}{\partial X_3}
\end{pmatrix}.%^\intercal.
```

Using the chain rule,

```math
\frac{\partial N_I}{\partial \boldsymbol{\xi}}
=
(\mathbf{J}^e)^\intercal\operatorname{Grad}N_I,
\qquad
\operatorname{Grad}N_I
=
(\mathbf{J}^e)^{-\intercal}
\frac{\partial N_I}{\partial \boldsymbol{\xi}}.
```

### Task 7

Use the Jacobian transformation to:

1.  compute all shape function derivatives with respect to the physical element coordinates $`\mathbf{X}`$,

2.  store the resulting gradients for every shape function and every Gauss point.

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
