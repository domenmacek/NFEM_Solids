# NFEM Solids: Code

This repository contains the teaching code for **NFEM for Solids**, a module at RWTH Aachen University created by Tim Brepols. Over seven exercises, you build a nonlinear finite element code for solid mechanics in Python, step by step: from a single 8-node hexahedral element to complete Newton–Raphson simulations that compare hyperelastic material models.

> **Self-study branch: exercise 5 of 7.** Each exercise starts from the solution of the previous one.
>
> - Previous: `git checkout exercise-4`
> - Next: `git checkout exercise-6` (contains the solution of this exercise)

# Exercise 5: Newton-Raphson solver

## Objective

In this exercise, you implement a **Newton–Raphson solver with incremental load stepping** for the nonlinear finite element equilibrium problem. In the notation of the lecture notes, the assembled discrete equilibrium equation is written as

```math
\mathbf{r}_{S}(\mathbf{d})
= \mathbf{f}_{\mathrm{int}}(\mathbf{d})-\mathbf{f}_{\mathrm{ext}}
= \mathbf{0},
```

where $`\mathbf{d}`$ is the global vector of nodal displacement degrees of freedom. Because $`\mathbf{f}_{\mathrm{int}}`$ depends nonlinearly on $`\mathbf{d}`$, equilibrium is reached by Newton iterations. To improve robustness, the external load is applied gradually by means of a scalar load factor.

The implementation therefore proceeds from the local finite element routines to the global nonlinear solve: first assemble the residual vector and consistent tangent matrix on the free degrees of freedom, then use them to compute Newton corrections, update the displacement vector, and monitor convergence over all load steps.

## Notation and Setting

Let $`\mathbf{d}`$ collect all global nodal displacement degrees of freedom. Degrees of freedom are split into prescribed and free sets. A subscript $`(\cdot)_f`$ denotes the restriction to the free DOFs after applying Dirichlet boundary conditions, whereas $`(\cdot)_i`$ denotes the full assembled quantity before truncation.

##### Load factor.

The reference external load vector $`\mathbf{f}_{\mathrm{ext}}`$ is applied through a scalar load factor $`\lambda\in[0,1]`$. For $`n_{\lambda}`$ load increments, use the schedule

```math
\lambda_j = \frac{j}{n_{\lambda}},
\qquad j=0,1,\ldots,n_{\lambda},
```

so that $`\lambda_0=0`$ is the unloaded configuration and $`\lambda_{n_{\lambda}}=1`$ is the full load level.

##### Residual.

At a fixed load factor $`\lambda_j`$, equilibrium of the free DOFs requires

```math
\mathbf{r}_{S,f}(\mathbf{d};\lambda_j)
= \mathbf{f}_{\mathrm{int},f}(\mathbf{d})
- \lambda_j\mathbf{f}_{\mathrm{ext},f}
\overset{!}{=} \mathbf{0}.
```

Here $`\mathbf{r}_{S,f}`$ is the out-of-balance force vector used in the Newton iteration.

##### Consistent tangent and Newton step.

Linearising the residual at the current iterate $`\mathbf{d}^{(k)}`$ gives

```math
\mathbf{K}_{T,ff}^{(k)}
= \frac{\partial \mathbf{r}_{S,f}}{\partial \mathbf{d}_f}\bigg|_{\mathbf{d}^{(k)}}
= \frac{\partial \mathbf{f}_{\mathrm{int},f}}{\partial \mathbf{d}_f}\bigg|_{\mathbf{d}^{(k)}} .
```

The Newton correction $`\Delta\mathbf{d}^{(k)}`$ is obtained from

```math
\mathbf{K}_{T,ff}^{(k)}\Delta\mathbf{d}^{(k)}
= -\mathbf{r}_{S,f}^{(k)},
\qquad
\mathbf{d}^{(k+1)} = \mathbf{d}^{(k)} + \Delta\mathbf{d}^{(k)} .
```

##### Convergence measure.

At each load level, convergence is monitored with the relative residual norm

```math
\mathrm{conv\_test}
= \frac{\|\mathbf{r}_{S,f}\|}{\|\lambda_j\mathbf{f}_{\mathrm{ext},f}\|}
< \texttt{tol}.
```

The iteration must also stop if this quantity becomes non-finite (`NaN` or $`\infty`$) or if the maximum number of Newton iterations is reached without convergence.

##### Provided routines.

The following helper functions are already implemented and should only be called:

| **Routine**                         | **Returns / effect**                                                           |
|:------------------------------------|:-------------------------------------------------------------------------------|
| `assemble_F_int_F_ext(domain)`      | full vectors $`(\mathbf{f}_{\mathrm{int},i},\mathbf{f}_{\mathrm{ext},i})`$     |
| `truncate_F_int_F_ext(domain, ...)` | free-DOF vectors $`(\mathbf{f}_{\mathrm{int},f},\mathbf{f}_{\mathrm{ext},f})`$ |
| `assemble_K_T(domain)`              | full tangent matrix $`\mathbf{K}_{T,i}`$                                       |
| `truncate_K_T(domain, K_T_i)`       | free-DOF tangent matrix $`\mathbf{K}_{T,ff}`$                                  |
| `linear_spsolve(A, b)`              | sparse solve of $`\mathbf{A}\mathbf{x}=\mathbf{b}`$                            |
| `update_u(domain, du)`              | apply increment $`\Delta\mathbf{d}`$ and return updated displacements          |

##### Algorithm.

The implementation follows the load-stepping Newton scheme below.

**Algorithm: Newton–Raphson solver with incremental load stepping**

```text
build {λ_0 = 0, λ_1, ..., λ_nλ = 1}
d ← None
for each load factor λ_j, skipping λ_0:
    for k = 0, 1, ..., max_iternum:
        r_S,f , λ_j·f_ext,f ← get_r_f_F_ext_f(domain, λ_j)
        conv_test ← ‖r_S,f‖ / ‖λ_j·f_ext,f‖
        if conv_test < tol:
            break                       # converged; proceed to the next load step
        elif conv_test is not finite:
            raise FloatingPointError
        elif k == max_iternum:
            raise RuntimeError
        else:
            K_T,ff ← get_K_ff(domain)
            Δd ← linear_spsolve(K_T,ff, −r_S,f)
            d ← update_u(domain, Δd)
return d
```

## Tasks

Complete the code skeleton in `src/fe_engine/mech.py`; complete the parts marked `# TODO`.

1.  **Residual and scaled external force (`get_r_f_F_ext_f`).** Assemble the full internal and external force vectors. Apply the boundary conditions and scale the external load by the current load factor $`\lambda_j`$. Then form the free-DOF residual

    ```math
    \mathbf{r}_{S,f}
    = \mathbf{f}_{\mathrm{int},f}
    - \lambda_j\mathbf{f}_{\mathrm{ext},f} .
    ```

    Return $`\mathbf{r}_{S,f}`$ and the scaled external force vector $`\lambda_j\mathbf{f}_{\mathrm{ext},f}`$. If the internal force is returned in a sparse format, convert it to a dense one-dimensional array before subtracting.

2.  **Tangent matrix (`get_K_ff`).** Assemble the full tangent matrix $`\mathbf{K}_{T,i}`$ and truncate it to the free DOFs to obtain $`\mathbf{K}_{T,ff}`$. Return $`\mathbf{K}_{T,ff}`$.

3.  **Newton–Raphson loop (`NewtonRaphson`).** Implement the nested load-stepping and Newton-iteration loops:

    1.  Build $`n_{\lambda}+1`$ load factors on $`[0,1]`$ and initialise $`\mathbf{d}`$.

    2.  Loop over the nonzero load factors.

    3.  At each load level, evaluate $`\mathbf{r}_{S,f}`$, compute $`\mathrm{conv\_test}`$, and apply the exit checks in this order: convergence, non-finite residual norm, maximum iteration count.

    4.  If another Newton step is required, assemble $`\mathbf{K}_{T,ff}`$, solve $`\mathbf{K}_{T,ff}\Delta\mathbf{d}=-\mathbf{r}_{S,f}`$, and update the displacement vector.

    5.  Return the converged displacement vector $`\mathbf{d}`$.

4.  **Run and report.** Run the solver on the provided `domain`. Report the convergence history, i.e. the relative residual norm per Newton iteration, and the maximum nodal displacement magnitude. Then vary $`n_{\lambda}`$, for example $`1,2,5`$, and briefly comment on how the number of load steps affects the Newton iteration counts and robustness.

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
