# NFEM Solids: Code

This repository contains the teaching code for **NFEM for Solids**, a module at RWTH Aachen University created by Tim Brepols. Over seven exercises, you build a nonlinear finite element code for solid mechanics in Python, step by step: from a single 8-node hexahedral element to complete Newton–Raphson simulations that compare hyperelastic material models.

> **Self-study branch: exercise 6 of 7.** Each exercise starts from the solution of the previous one.
>
> - Previous: `git checkout exercise-5`
> - Next: `git checkout exercise-7` (contains the solution of this exercise)

# Exercise 6: Neo-Hookean material model

## Objective

In this exercise you will implement the compressible, decoupled Neo-Hookean hyperelastic material model in two different ways and compare them:

1.  **analytically**, i.e. by coding the closed-form expressions for the second Piola–Kirchhoff stress tensor $`\boldsymbol{S}`$ and the consistent material tangent $`\mathbb{C}`$,

2.  **via automatic differentiation (AD)**, i.e. by implementing only the strain energy density $`\psi`$ and obtaining $`\boldsymbol{S}`$ and $`\mathbb{C}`$ as exact derivatives computed by JAX.

Complete the provided template `src.material.NeoHooke.py`; all required helper functions (Voigt conversions) are available in `src.fe_engine.voigt`.

## Notation and Setting

For hyperelastic materials the entire constitutive response follows from a single scalar function, the Helmholtz free energy (strain energy density) $`\psi`$. We consider a *compressible, decoupled* Neo-Hookean model, whose energy is split additively into a volumetric and an isochoric part,

```math
\psi(\boldsymbol{C}) = \psi_{\mathrm{vol}}(J) + \psi_{\mathrm{iso}}(\bar{\boldsymbol{C}}),
\tag{1}
```

with

```math
\psi_{\mathrm{vol}}(J) = \frac{K}{\xi^{2}}\left(J^{-\xi} + \xi \ln J - 1\right),
\qquad
\psi_{\mathrm{iso}}(\bar{\boldsymbol{C}}) = \frac{\mu}{2}\left(\operatorname{tr}\bar{\boldsymbol{C}} - 3\right),
\qquad \xi = -2.
\tag{2}
```

Here $`\boldsymbol{C} = \boldsymbol{F}^{\mathrm{T}}\boldsymbol{F} = 2\boldsymbol{E} + \boldsymbol{I}`$ denotes the right Cauchy–Green tensor, $`J = \det\boldsymbol{F} = \sqrt{\det\boldsymbol{C}}`$ the volume ratio and $`\bar{\boldsymbol{C}} = J^{-2/3}\boldsymbol{C}`$ its unimodular (volume-preserving) part. The bulk and shear moduli follow from Young’s modulus $`E`$ and Poisson’s ratio $`\nu`$ as

```math
K = \frac{E}{3(1-2\nu)}, \qquad \mu = \frac{E}{2(1+\nu)}.
```

The second Piola–Kirchhoff stress and the consistent material tangent are the first and second derivatives of the energy,

```math
\boldsymbol{S} = 2\frac{\partial \psi}{\partial \boldsymbol{C}} = \frac{\partial \psi}{\partial \boldsymbol{E}},
\qquad
\mathbb{C} = 4\frac{\partial^2 \psi}{\partial \boldsymbol{C}^2} = \frac{\partial^2 \psi}{\partial \boldsymbol{E}^2}.
\tag{3}
```

Carrying out these derivatives by hand for the split (1) yields the well-known volumetric/isochoric expressions (Holzapfel, *Nonlinear Solid Mechanics*, Sec. 6.4):

```math
\boldsymbol{S} = \boldsymbol{S}_{\mathrm{vol}} + \boldsymbol{S}_{\mathrm{iso}},
\qquad
\boldsymbol{S}_{\mathrm{vol}} = J\,p\,\boldsymbol{C}^{-1},
\qquad
\boldsymbol{S}_{\mathrm{iso}} = J^{-2/3}\,\mathbb{P} : \bar{\boldsymbol{S}},
```

with the hydrostatic pressure $`p = \mathrm{d}\psi_{\mathrm{vol}}/\mathrm{d}J`$, the fictitious stress $`\bar{\boldsymbol{S}} = 2\,\partial \psi_{\mathrm{iso}}/\partial \bar{\boldsymbol{C}} = \mu\,\boldsymbol{I}`$ and the deviatoric projection tensor $`\mathbb{P} = \mathbb{I} - \frac{1}{3}\,\boldsymbol{C}^{-1}\otimes\boldsymbol{C}`$. The tangent $`\mathbb{C} = \mathbb{C}_{\mathrm{vol}} + \mathbb{C}_{\mathrm{iso}}`$ follows analogously from the volumetric and isochoric contributions; the template file lists all required formulas next to the corresponding TODOs.

**Voigt notation.** The FE code works with the Green–Lagrange strain in Voigt form with engineering shear convention, $`\boldsymbol{E}_{p} = (E_{11},\, E_{22},\, E_{33},\, 2E_{12},\, 2E_{23},\, 2E_{13})^{\mathrm{T}}`$. The material routine therefore receives a $`(6,)`$ strain vector and must return the $`(6,)`$ stress vector $`\boldsymbol{S}_{v}`$ and the $`(6\times 6)`$ tangent matrix $`\boldsymbol{D}`$.

## Automatic Differentiation (Anthropic, 2026)

**Why?** Equation (3) shows that a hyperelastic model is *fully defined* by the scalar $`\psi`$ — stress and tangent are “only” derivatives. In practice, however, deriving $`\mathbb{C}`$ by hand is the most laborious and error-prone step of implementing a material model: it involves fourth-order tensors, projection operators and product/chain rules over several pages. A single sign error makes the Newton–Raphson scheme lose its quadratic convergence — a bug that is notoriously hard to trace. Moreover, every change to the model (a different volumetric function, an added anisotropic term) requires redoing the entire derivation.

**Three ways to compute a derivative.**

- **Numerical differentiation** (finite differences) approximates $`\partial f/\partial x \approx \big(f(x+h)-f(x)\big)/h`$. Simple, but only approximate: the result suffers from truncation error (too large $`h`$) and floating-point cancellation (too small $`h`$), and a full $`6\times 6`$ Hessian requires many function evaluations.
- **Symbolic differentiation** (computer algebra, e.g. `sympy`) manipulates the mathematical expression itself. Exact, but expressions can explode in size (“expression swell”) and the result must still be translated into efficient code.
- **Automatic differentiation** is the middle path: it differentiates the *program*. Every program is ultimately a composition of elementary operations ($`+`$, $`\times`$, $`\exp`$, $`\ln`$, $`\det`$, …) whose derivatives are known exactly. AD applies the chain rule systematically to this composition while the program runs. The result is **exact to machine precision** (no step size $`h`$!) at a cost of only a small constant factor over one function evaluation.

**Remark (Forward vs. reverse mode).** *Forward mode* propagates derivatives alongside the computation, input by input — cheap when a function has few inputs. *Reverse mode* (the generalisation of backpropagation) records the computation and sweeps backwards, producing the gradient with respect to *all* inputs in a single pass — cheap when a function has one output and many inputs. Our energy $`\psi:\mathbb{R}^{6}\to\mathbb{R}`$ is exactly this case, so `jax.grad` uses reverse mode; `jax.hessian` combines forward-over-reverse to obtain the $`6\times 6`$ tangent efficiently.

**Why AD for material modelling?** (i) Only the physics must be coded: you implement the scalar $`\psi`$ — roughly five lines — and receive $`\boldsymbol{S}`$ and $`\mathbb{C}`$ for free. (ii) Consistency by construction: the tangent is the exact derivative of the stress, so quadratic Newton convergence is guaranteed. (iii) Rapid model development: changing the energy requires no re-derivation. (iv) Exactness: no step-size tuning, no loss of significant digits. The analytical route nevertheless remains valuable — it is typically faster at run time, gives physical insight (volumetric/isochoric structure, projection tensors) and serves as an independent cross-check, which is exactly how we use both implementations in Task 3.

**How to use JAX.** JAX is a NumPy-compatible library with composable function transformations. The three you need:

| transformation   | input                             | output                                                   |
|:-----------------|:----------------------------------|:---------------------------------------------------------|
| `jax.grad(f)`    | $`f:\mathbb{R}^{6}\to\mathbb{R}`$ | $`\nabla f:\mathbb{R}^{6}\to\mathbb{R}^{6}`$             |
| `jax.hessian(f)` | $`f:\mathbb{R}^{6}\to\mathbb{R}`$ | $`\nabla^{2} f:\mathbb{R}^{6}\to\mathbb{R}^{6\times 6}`$ |
| `jax.jit(f)`     | any traceable function            | compiled (fast) version of $`f`$                         |

**Rules of the game.** For AD to trace through your code you must (i) use `jax.numpy` (`jnp`) instead of `numpy` inside the differentiated function, (ii) write *pure* functions (no in-place mutation of arrays, no side effects), and (iii) enable `float64`, since JAX defaults to `float32`, which is not accurate enough for consistent tangents. Constants such as $`K`$ and $`\mu`$ that should *not* be differentiated are bound beforehand, e.g. with `functools.partial(psi, K=K, mu=mu)`, so that the traced function depends on the strain vector only. Finally, `jax.jit` compiles the whole stress-and-tangent evaluation once and makes repeated calls (one per Gauss point per Newton iteration!) fast.

**Remark (Where do the factors 2 and 4 go?).** Since the helper `voigt_strain_to_C` builds $`\boldsymbol{C} = 2\boldsymbol{E} + \boldsymbol{I}`$ from the Voigt strains, differentiating $`\psi`$ with respect to $`\boldsymbol{E}_{p}`$ automatically absorbs the factors 2 and 4 in (3) via the chain rule — `jax.grad` returns $`\boldsymbol{S}_{v}`$ and `jax.hessian` returns $`\boldsymbol{D}`$ directly in Voigt form.

## Tasks

### Task 1: Analytical implementation

Complete the function `NeoHooke(E_p, mat_par)` in the template. Follow the TODOs:

1.  Compute $`K`$ and $`\mu`$ from `mat_par['E']` and `mat_par['nu']`; set $`\xi = -2`$.

2.  Build $`\boldsymbol{C} = 2\boldsymbol{E} + \boldsymbol{I}`$ from the Voigt strains, then $`\boldsymbol{C}^{-1}`$ and $`J = \sqrt{\det\boldsymbol{C}}`$.

3.  **Volumetric part:** evaluate $`p`$, $`\mathrm{d}p/\mathrm{d}J`$ and $`\bar{p} = p + J\,\mathrm{d}p/\mathrm{d}J`$ (6.167), then $`\boldsymbol{S}_{\mathrm{vol}} = J p\,\boldsymbol{C}^{-1}`$ and

    ```math
    \mathbb{C}_{\mathrm{vol}}
    = J\bar{p}\;\boldsymbol{C}^{-1}\otimes\boldsymbol{C}^{-1}
    - 2Jp\;\boldsymbol{C}^{-1}\odot\boldsymbol{C}^{-1},
    \qquad
    (\boldsymbol{A}\odot\boldsymbol{A})_{ABCD}
    = \tfrac{1}{2}\big(A_{AC}A_{BD} + A_{AD}A_{BC}\big).
    ```

4.  **Isochoric part:** build $`\mathbb{I}`$, the projection tensors $`\mathbb{P}`$ (6.84), $`\mathbb{P}^{\mathrm{T}}`$ (6.83) and $`\tilde{\mathbb{P}}`$ (6.179), the fictitious stress $`\bar{\boldsymbol{S}} = \mu\boldsymbol{I}`$, and from these $`\boldsymbol{S}_{\mathrm{iso}}`$ and $`\mathbb{C}_{\mathrm{iso}}`$. Note that $`\bar{\mathbb{C}} = \mathbb{0}`$ for this model.

5.  Assemble $`\boldsymbol{S}`$ and $`\mathbb{C}`$ (6.162) and convert both to Voigt form with the provided helpers.

### Task 2: Implementation via automatic differentiation

1.  Complete `psi_NeoHooke(E_p, K, mu, xi)`: build $`\boldsymbol{C}`$ with `voigt_strain_to_C`, compute $`J`$, and return $`\psi_{\mathrm{vol}} + \psi_{\mathrm{iso}}`$ from (2). Use `jnp` throughout.

2.  Complete `NeoHooke_ad(E_p, mat_par)`: compute $`K`$ and $`\mu`$, bind them with `functools.partial`, then obtain

    ```math
    \boldsymbol{S}_{v} = \texttt{jax.grad}(\psi)(\boldsymbol{E}_{p}),
    \qquad
    \boldsymbol{D} = \texttt{jax.hessian}(\psi)(\boldsymbol{E}_{p}).
    ```

3.  Create the JIT-compiled version `NeoHooke_AD = jax.jit(NeoHooke_ad)`.

### Task 3: Verification and comparison

1.  **Sanity check.** For $`\boldsymbol{E}_{p} = \boldsymbol{0}`$ both implementations must return zero stress. What must the tangent equal in this limit? Verify that $`\boldsymbol{D}(\boldsymbol{0})`$ reproduces the small-strain (Hookean) elasticity matrix built from $`K`$ and $`\mu`$.

2.  **Cross-check.** Evaluate both implementations for a random strain state with moderate magnitude, e.g. entries in $`[-0.1,\, 0.1]`$, and material parameters $`E = 210`$, $`\nu = 0.3`$. Confirm that stress and tangent agree to machine precision ($`\lVert \cdot \rVert_{\infty} < 10^{-10}`$).

References: G. A. Holzapfel, *Nonlinear Solid Mechanics* (Wiley); P. Steinmann et al., *Hyperelastic models for rubber-like materials* (Arch. Appl. Mech., DOI 10.1007/s00419-012-0610-z); JAX documentation, <https://jax.readthedocs.io>; Anthropic, *Claude* (large language model), <https://claude.ai> (accessed July 8, 2026).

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
