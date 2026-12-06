"""
Author: Domen Macek
Affiliation: RWTH Aachen University / Institute of Applied Mechanics (IFAM)
Email: domen.macek@ifam.rwth-aachen.de

Created: 2026-04-29
Last Modified: 2026-07-08

License: MIT


Programming Exercise: Neo-Hooke Material Model
================================================

In this exercise you will implement a (compressible and decoupled) Neo-Hooke
hyperelastic material model for 3D in two different ways:

    Part 1: Analytically, using the closed-form expressions for the second
            Piola-Kirchhoff stress tensor and the consistent material tangent.

    Part 2: Via automatic differentiation (JAX), where you only implement the
            strain energy density ψ and obtain stress and tangent by
            differentiation.

References:
    Nonlinear Solid Mechanics (A Continuum Approach for Engineering)
        - G. A. Holzapfel (ISBN: 978-0-471-82319-3)
    Hyperelastic models for rubber-like materials: consistent tangent
    operators and suitability for Treloar's data
        - P. Steinmann (DOI 10.1007/s00419-012-0610-z)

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
# Part 1: analytical implementation
##########################################################################################


def NeoHooke(E_p: NDArray[float64], mat_par: dict[str, float]) -> tuple[NDArray[float64], NDArray[float64]]:

    """
    (Compressible and decoupled) Neo-Hooke material model for 3D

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

    Parameters
    ----------
    E_p      : (6,) Voigt Green-Lagrange strain, engineering shear convention
    mat_par  : dict with keys 'E' (Young's modulus) and 'nu' (Poisson's ratio)

    Returns
    -------
    D_SE     : (6,6) Voigt material tangent
    PK2_v    : (6,)  Voigt second Piola-Kirchhoff stress
    """

    # TODO: set the parameter ξ (use ξ = -2)

    # TODO: compute the bulk modulus K and the shear modulus μ
    #       from Young's modulus E and Poisson's ratio ν
    
    # TODO: compute the right Cauchy-Green stretch tensor C from the Voigt
    #       Green-Lagrange strains E_p (hint: C = 2E + I, use
    #       voigt_to_strain_tensor to convert E_p to tensor form),
    #       its inverse C_inv, and the determinant of the deformation
    #       gradient J (hint: J = sqrt(det(C)))

    # -------------------- volumetric part --------------------

    # TODO: compute the hydrostatic pressure p = dψ_vol/dJ            
    #       and its derivative dpdJ = dp/dJ
    #       (hint: p = K/ξ * (1/J - J^{-ξ-1}))

    # TODO: compute the scalar function p_bar = p + J * dp/dJ        

    # TODO: compute the volumetric stress contribution
    #       PK2_vol = J * p * C⁻¹                                     

    # TODO: compute the volumetric part of the elasticity tensor      
    #       C_SE_vol = J * p_bar * (C⁻¹ ⊗ C⁻¹) - 2 * J * p * (C⁻¹ ⊙ C⁻¹)
    #       where (C⁻¹ ⊙ C⁻¹)_ABCD = 1/2 * (C⁻¹_AC C⁻¹_BD + C⁻¹_AD C⁻¹_BC)
    #       (hint: use einsum for the tensor products)

    # -------------------- isochoric part --------------------

    # TODO: build the fourth-order identity tensor I4                 
    #       (I4)_ijkl = δ_ik δ_jl

    # TODO: build the fourth-order deviatoric projection tensor
    #       P   = I4 - 1/3 * C⁻¹ ⊗ C                                  
    #       its transpose
    #       P_T = I4 - 1/3 * C ⊗ C⁻¹                                  
    #       and the modified projection tensor                        
    #       P_tilde = (C⁻¹ ⊙ C⁻¹) - 1/3 * C⁻¹ ⊗ C⁻¹

    # TODO: compute the fictitious second Piola-Kirchhoff stress
    #       PK2_bar = μ * I                                           
    #       and from it the isochoric stress contribution
    #       PK2_iso = J^{-2/3} * P : PK2_bar                          

    # TODO: define the fictitious elasticity tensor C_SE_bar          
    #       (for this Neo-Hooke model it is the fourth-order ZERO tensor)

    # TODO: compute the isochoric part of the elasticity tensor        
    #       C_SE_iso = - 2/3 * (PK2_iso ⊗ C⁻¹)
    #                  + P : C_SE_bar : P_T
    #                  - 2/3 * (C⁻¹ ⊗ PK2_iso)
    #                  + 2/3 * J^{-2/3} * (PK2_bar : C) * P_tilde

    # -------------------- assemble --------------------

    # TODO: assemble the second Piola-Kirchhoff stress tensor
    #       PK2 = PK2_vol + PK2_iso                                   (6.88)

    # TODO: assemble the full (fourth-order) consistent material tangent
    #       C_SE = C_SE_vol + C_SE_iso                                (6.162)

    # TODO: exploit the minor symmetries and convert C_SE to Voigt notation
    #       D_SE using tensor4_to_voigt, convert PK2 to Voigt notation
    #       using stress_tensor_to_voigt, and return (D_SE, PK2_voigt)

    raise NotImplementedError("Implement the analytical Neo-Hooke model")


##########################################################################################
# Part 2: automatic differentiation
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

    # TODO: compute the right Cauchy-Green tensor C from the Voigt strains
    #       (hint: use voigt_strain_to_C) and J = sqrt(det(C))
    #       (use jnp functions so JAX can differentiate through them!)

    # TODO: compute the volumetric part
    #       ψ_vol = K/ξ² * (J^{-ξ} + ξ * ln(J) - 1)

    # TODO: compute the unimodular right Cauchy-Green tensor
    #       C_bar = J^{-2/3} * C
    #       and the isochoric part
    #       ψ_iso = μ/2 * (tr(C_bar) - 3)

    # TODO: return ψ = ψ_vol + ψ_iso (a scalar jax.Array)

    raise NotImplementedError("Implement the Neo-Hooke strain energy density")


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

    # TODO: extract Young's modulus E and Poisson's ratio ν from mat_par and
    #       compute the bulk modulus K and shear modulus μ (same formulas as
    #       in Part 1)

    # TODO: bind the material constants K and μ to psi_NeoHooke so that ψ
    #       becomes a function of E_p only
    #       (hint: use functools.partial)

    # TODO: compute the PK2 stress in Voigt form as the FIRST derivative of ψ
    #       w.r.t. E_p
    #       (hint: use jax.grad — for a scalar function of a (6,) array it
    #       returns a (6,) array)

    # TODO: compute the material tangent D_SE as the SECOND derivative of ψ
    #       w.r.t. E_p
    #       (hint: use jax.hessian — it returns a (6,6) array)

    # TODO: return (D_SE, PK2_voigt)

    raise NotImplementedError("Implement the AD-based Neo-Hooke model")


# TODO: create a JIT-compiled version of NeoHooke_ad called NeoHooke_AD
#       (hint: use jax.jit)
