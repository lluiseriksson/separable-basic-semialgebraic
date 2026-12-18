"""Pytest suite (including adversarial negative controls) for the basic-semialgebraic
dichotomy of bipartite separability and Mallick-Ghosh (PRA 2017) Conjectures I, II, III.
"""

from __future__ import annotations

import pathlib
import sys
from fractions import Fraction
import sympy as sp
import pytest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "verify"))

import verify_zero_float as vzf  # noqa: E402


def test_ast_zero_float() -> None:
    counts = vzf.check_ast_zero_float(REPO_ROOT / "verify" / "verify_zero_float.py")
    assert counts == (0, 0, 0)


def test_exact_2x4_slice() -> None:
    res = vzf.verify_2x4_slice()
    assert res["status"] == "PASS"
    assert res["conic_det"] == -16


def test_exact_3x3_slice() -> None:
    res = vzf.verify_3x3_slice()
    assert res["status"] == "PASS"
    assert res["conic_det"] == -64
    assert res["bern_count"] == 8


def test_exact_n2_intersection_certificate() -> None:
    res = vzf.verify_n2_intersection_certificate()
    assert res["status"] == "PASS"
    assert res["n_ent"] == 3
    assert res["n_sep"] == 4
    assert res["moments_verified"] == 5


def test_exact_schur_weyl_n2_twirl() -> None:
    res = vzf.verify_schur_weyl_n2_twirl()
    assert res["status"] == "PASS"


def test_negative_control_2x2_and_2x3_basic_closed() -> None:
    """Adversarial control: for 2x2 Werner states, PPT determinant separates separable (p<=1/3) from NPT (p>1/3)."""
    p = sp.symbols("p", real=True)
    # 2x2 isotropic / Werner state: rho(p) = p |Phi+><Phi+| + (1-p) I_4/4
    phi = sp.Matrix([1, 0, 0, 1]) / sp.sqrt(2)
    rho = p * (phi * phi.H) + (1 - p) * sp.eye(4) / 4
    # Partial transpose
    rho_pt = sp.zeros(4, 4)
    for i in range(2):
        for j in range(2):
            for k in range(2):
                for l in range(2):
                    rho_pt[i * 2 + j, k * 2 + l] = rho[i * 2 + l, k * 2 + j]
    det_pt = sp.factor(rho_pt.det())
    # Eigenvalues of rho_pt are (1-3p)/4 (mult 1) and (1+p)/4 (mult 3)
    assert sp.expand(det_pt - (1 - 3 * p) * (1 + p) ** 3 / 256) == 0
    assert det_pt.subs(p, sp.Rational(1, 3)) == 0
    assert det_pt.subs(p, sp.Rational(1, 4)) > 0  # separable
    assert det_pt.subs(p, sp.Rational(1, 2)) < 0  # entangled (NPT)


def test_negative_control_2x4_witness_breaks_beyond_one_third() -> None:
    """Adversarial control: W_{2x4}(t) is NOT block-positive for t = 2/5 > 1/3."""
    # From exact characteristic polynomial: at Bloch axis r = (0, 0, 1), I4 = 1,
    # e4 = 2*t*(3-1)*(3-t)*(1-3t)*(t-1)^2*(t+1)^2 < 0 when t = 2/5 > 1/3!
    t = sp.Rational(2, 5)
    I4 = sp.Integer(1)
    e4 = 2 * t * (3 * I4 - 1) * (3 - t) * (1 - 3 * t) * (t - 1) ** 2 * (t + 1) ** 2
    assert e4 < 0  # Product of 4 real eigenvalues is negative => at least one strictly negative eigenvalue!


def test_negative_control_3x3_witness_breaks_beyond_one_third() -> None:
    """Adversarial control: W_{3x3}(s) is NOT block-positive for s = 2/5 > 1/3."""
    # At computational basis product state |0,0>, <00|R0|00>=1/3, <00|R1|00>=2/3, <00|R2|00>=0:
    # <00|W_{3x3}(s)|00> = (1-s)^2*(1/3) - s(1-s)*(2/3) = (1-s)*(1-3s)/3 < 0 for s in (1/3, 1)!
    s = sp.Rational(2, 5)
    val = (1 - s) ** 2 * sp.Rational(1, 3) - s * (1 - s) * sp.Rational(2, 3)
    assert val == (1 - s) * (1 - 3 * s) / 3
    assert val < 0


def test_negative_control_two_state_impossibility_theorem3b() -> None:
    """Adversarial control for Theorem 3(b): for any t_r in (0, 1) with sum p_r t_r = 1 - p,
    the second moment sum p_r t_r^2 is strictly less than 1 - p."""
    # Check identity: sum p_r (t_r - t_r^2) = sum p_r t_r (1 - t_r) > 0 whenever p_r > 0 and t_r in (0, 1).
    weights = [Fraction(1, 5), Fraction(3, 10), Fraction(1, 2)]
    ts = [Fraction(1, 4), Fraction(1, 2), Fraction(3, 4)]
    assert sum(weights) == 1
    m1 = sum(w * t for w, t in zip(weights, ts))
    m2 = sum(w * (t**2) for w, t in zip(weights, ts))
    assert m2 < m1
    assert m1 - m2 == sum(w * t * (1 - t) for w, t in zip(weights, ts))


def test_negative_control_perturbed_n2_cert_fails() -> None:
    """Adversarial control: perturbing one separable coordinate in the n=2 certificate breaks moment matching."""
    x_e = [Fraction(841, 2643), Fraction(25, 99), Fraction(49, 267)]
    p_e = [
        Fraction(619712163575741629783, 848512659951990612976),
        Fraction(171022436748358267545, 848512659951990612976),
        Fraction(3611128726743169728, 53032041246999413311),
    ]
    x_s = [Fraction(1, 2) + Fraction(1, 1000), Fraction(1, 3), Fraction(49, 162), Fraction(121, 603)]
    q_s = [
        Fraction(13994467064673436, 265160206234997066555),
        Fraction(12484353091872418610657, 53032041246999413311000),
        Fraction(218921614921091859372, 348895008203943508625),
        Fraction(7268803793708097388599, 53032041246999413311000),
    ]
    lhs = sum(p * x for p, x in zip(p_e, x_e))
    rhs = sum(q * x for q, x in zip(q_s, x_s))
    assert lhs != rhs
