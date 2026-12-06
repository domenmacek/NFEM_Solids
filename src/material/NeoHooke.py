"""
Author: Domen Macek
Affiliation: RWTH Aachen University / Institute of Applied Mechanics (IFAM)
Email: domen.macek@ifam.rwth-aachen.de

Created: 2026-04-29
Last Modified: 2026-07-08

License: MIT
"""

import jax
import jax.numpy as jnp
from jax import grad, hessian
from functools import partial
jax.config.update("jax_enable_x64", True)  # required for float64 precision


from numpy import array, zeros, append, size, reshape, transpose, matmul, identity, take, eye, sqrt, trace, outer
from numpy import float64, einsum
from numpy.linalg import det, inv
from numpy.typing import NDArray

from src.fe_engine.voigt import stress_tensor_to_voigt, voigt_to_strain_tensor, voigt_strain_to_C, tensor4_to_voigt



##########################################################################################
# analytical
##########################################################################################


def NeoHooke(E_p: NDArray[float64], mat_par: dict[str, float]) -> tuple[NDArray[float64], NDArray[float64]]:

    """
    (Compressible and decoupled) Neo-Hooke material model for 3D

    references: Nonlinear Solid Mechanics (A Continuum Approach for Engineering)                                               - G. A. Holzapfel (ISBN: 978-0-471-82319-3)
                Hyperelastic models for rubber-like materials: consistent tangent operators and suitability for Treloar’s data - P. Steinmann    (DOI 10.1007/s00419-012-0610-z)

    Helmholtz free energy:
        ψ(C) = ψ_vol(J) + ψ_iso(C_bar)

        with: ψ_vol(J)     = K * ξ^{-2} * (J^{-ξ} + ξ * ln(J) - 1)
              ψ_iso(C_bar) = μ/2 (tr(C_bar) - 3)

        so:   PK2_bar  = 2 * ∂ψ_iso(C_bar)/∂C_bar = μ * I
              C_SE_bar = 4 * J^{-4/3} * ∂²ψ_iso(C_bar)/∂C_bar²  (fourth-order zero tensor)


    variable           meaning                                                                                      formula number (from Nonlinear Solid Mechanics book)
    --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
    xi                 parameter for ψ_vol(J)                                                                       -

    E                  Young's modulus                                                                              -
    nu                 Poisson's ratio                                                                              -

    K                  bulk modulus                                                                                 -
    mu                 shear modulus                                                                                -

    C                  right Cauchy-Green strech tensor                                                             -
    C_inv              inverse of right Cauchy-Green stretch tensor                                                 -
    J                  determinant of deformation gradient                                                          -

    p                  hydrostatic pressure                                                                         (6.91)
    dpdJ               derivative of p wrt. J                                                                       -
    p_bar              scalar function                                                                              (6.167)

    PK2_vol            volumetric contribution to second Piola-Kirchhoff stress tensor                              (6.89)
    C_SE_vol           volumetric contribution to elasticity tensor                                                 (6.166)

    I4                 fourth-order identity tensor                                                                 (1.161)

    P                  fourth-order (deviatoric) projection tensor in Lagrangian description                        (6.84)
    P_T                transpose of fourth-order (deviatoric) projection tensor in Lagrangian description           (6.83)
    P_tilde            modified fourth-order (deviatoric) projection tensor in Lagrangian description               (6.179) with help of (6.165)

    PK2_bar            fictitious second Piola-Kirchhoff stress tensor                                              (6.91)
    PK2_iso            isochoric contribution to second Piola-Kirchhoff stress tensor                               (6.90)

    C_SE_bar           fictitious elasticity tensor                                                                 (6.169)
    C_SE_iso           isochoric contribution to elasticity tensor                                                  (6.171) with help of (6.172) & (6.179) and (6.169) for the Tr(⋅)

    PK2                second Piola-Kirchhoff stress tensor                                                         (6.88)
    C_SE               consistent material tangent operator                                                         (6.162)

    D_SE               Voigt-type representation of C_SE                                                            (NFEM script chapter 4.2)
    """

    # parameter ξ
    xi: float = -2

    # compute bulk and shear modulus from E and ν
    K: float = mat_par['E'] / (3 - 6 * mat_par['nu'])
    mu: float = mat_par['E'] / (2 + 2 * mat_par['nu'])

    # compute right Cauchy-Green stretch tensor, its inverse and determinant of F
    C: NDArray[float64] = 2 * voigt_to_strain_tensor(E_p) + eye(3)
    C_inv: NDArray[float64] = inv(C)
    J: float64 = sqrt(det(C))

    # volumetric part
    p: float64 = K/xi * (1/J - J**(-xi-1))
    dpdJ: float64 = K/xi * ((xi+1) * J**(-xi-2) - J**(-2))
    p_bar: float64 = p + J * dpdJ

    PK2_vol: NDArray[float64] = J * p * C_inv
    C_SE_vol: NDArray[float64] = J * p_bar * einsum('AB,CD->ABCD', C_inv, C_inv) - 2 * J * p * 1/2 * (einsum('AC,BD->ABCD', C_inv, C_inv) + einsum('AD,BC->ABCD', C_inv, C_inv))

    # isochoric part
    I4: NDArray[float64] = einsum('ik,jl->ijkl', eye(3), eye(3))

    P: NDArray[float64] = I4 - 1/3 * einsum('IJ,KL->IJKL', C_inv, C)
    P_T: NDArray[float64] = I4 - 1/3 * einsum('IJ,KL->IJKL', C, C_inv)
    P_tilde: NDArray[float64] = 1/2 * (einsum('AC,BD->ABCD', C_inv, C_inv) + einsum('AD,BC->ABCD', C_inv, C_inv)) - 1/3 * einsum('AB,CD->ABCD', C_inv, C_inv)

    PK2_bar: NDArray[float64] = mu * eye(3)
    PK2_iso: NDArray[float64] = J**(-2/3) * einsum('IJKL,KL->IJ', P, PK2_bar, optimize=True)

    C_SE_bar: NDArray[float64] = zeros((3, 3, 3, 3), dtype=float64)
    C_SE_iso: NDArray[float64] = - 2/3 * einsum('IJ,KL->IJKL', PK2_iso, C_inv) \
                                 + einsum('ABCD,CDKL->ABKL', P, einsum('EFIJ,IJKL->EFKL', C_SE_bar, P_T, optimize=True), optimize=True) \
                                 - 2/3 * einsum('IJ,KL->IJKL', C_inv, PK2_iso) \
                                 + 2/3 * J**(-2/3) * einsum('IJ,IJ->', PK2_bar, C) * P_tilde

    # second Piola-Kirchhoff stress tensor
    PK2: NDArray[float64] = PK2_vol + PK2_iso

    # full (fourth-order) consistent material tangent operator
    C_SE: NDArray[float64] = C_SE_vol + C_SE_iso

    # exploit minor symmetries and convert to Voigt notation
    D_SE: NDArray[float64] = tensor4_to_voigt(C_SE)

    return D_SE, stress_tensor_to_voigt(PK2)


##########################################################################################
# automatic differentiation
##########################################################################################

# ---------------------------------------------------------------------------
# Strain energy density  ψ(E_p)  — the ONLY physics you need to implement
# ---------------------------------------------------------------------------

def psi_NeoHooke(E_p: jax.Array, K: float, mu: float, xi: float = -2.0) -> jax.Array:
    """
    Compressible, decoupled Neo-Hooke strain energy density.

        ψ = ψ_vol(J) + ψ_iso(C_bar)

    with
        ψ_vol = K/ξ² * (J^{-ξ} + ξ ln J - 1)
        ψ_iso = μ/2 * (tr(C_bar) - 3)
    """
    C = voigt_strain_to_C(E_p)
    J = jnp.sqrt(jnp.linalg.det(C))

    # --- volumetric part ---
    psi_vol = K / xi**2 * (J**(-xi) + xi * jnp.log(J) - 1.0)

    # --- isochoric part ---
    C_bar = J**(-2.0/3.0) * C          # unimodular right Cauchy-Green tensor
    psi_iso = mu / 2.0 * (jnp.trace(C_bar) - 3.0)

    return psi_vol + psi_iso


# ---------------------------------------------------------------------------
# NeoHooke via automatic differentiation
# ---------------------------------------------------------------------------

def NeoHooke_ad(E_p: jax.Array, mat_par: dict):
    """
    Compressible, decoupled Neo-Hooke material — stresses and tangent via JAX AD.

    PK2  = ∂ψ/∂E_p   (gradient of ψ w.r.t. Green-Lagrange strains in Voigt form)
    D_SE = ∂²ψ/∂E_p² (Hessian  of ψ w.r.t. Green-Lagrange strains in Voigt form)

    The factor-of-2 / factor-of-4 relations between derivatives of ψ w.r.t. C
    and those w.r.t. E (= C/2 - I/2) are absorbed automatically because
    ∂ψ/∂E_p = 2 ∂ψ/∂C  and  ∂²ψ/∂E_p² = 4 ∂²ψ/∂C².

    Parameters
    ----------
    E_p      : (6,) Voigt Green-Lagrange strain, engineering shear convention
    mat_par  : dict with keys 'E' (Young's modulus) and 'nu' (Poisson's ratio)

    Returns
    -------
    D_SE     : (6,6) Voigt material tangent
    PK2_v    : (6,)  Voigt second Piola-Kirchhoff stress
    """
    
    E_mod: float64 = mat_par['E']
    nu:    float64 = mat_par['nu']
    K:     float64 = E_mod / (3.0 * (1.0 - 2.0 * nu))
    mu:    float64 = E_mod / (2.0 * (1.0 + nu))

    # Bind material constants so psi is a function of E_p only
    psi = partial(psi_NeoHooke, K=K, mu=mu)

    # --- PK2 stress: first derivative of ψ w.r.t. E_p ---
    # ∂ψ/∂E_p[α] gives PK2 directly in Voigt form (the ×2 from C=2E+I is
    # already captured by the chain rule through voigt_strain_to_C)
    grad_psi  = grad(psi)          # (6,) → scalar  ⟹  grad returns (6,)
    PK2_voigt = grad_psi(E_p)

    # --- Tangent: second derivative of ψ w.r.t. E_p ---
    hess_psi = hessian(psi)        # (6,) → scalar  ⟹  hessian returns (6,6)
    D_SE     = hess_psi(E_p)

    return D_SE, PK2_voigt


NeoHooke_AD = jax.jit(NeoHooke_ad)

