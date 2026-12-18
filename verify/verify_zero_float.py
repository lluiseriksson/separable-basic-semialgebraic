"""Exact zero-float algebraic verification for the basic-semialgebraic dichotomy
of bipartite separability and Mallick-Ghosh (PRA 2017) Conjectures I, II, III.

Every computation uses exact rational / symbolic arithmetic (fractions.Fraction
and sympy over Q, Q(sqrt(2), sqrt(3), I), and QQ(s)). Zero floating-point
literals, zero float() casts, and zero floating-point libraries are used.
"""

from __future__ import annotations

import ast
import pathlib
from fractions import Fraction
import sympy as sp


def check_ast_zero_float(filepath: pathlib.Path) -> tuple[int, int, int]:
    """Return (float_literals, float_calls, float_imports) for filepath."""
    tree = ast.parse(filepath.read_text(encoding="utf-8"))
    float_lits = 0
    float_calls = 0
    float_imports = 0
    banned_mods = {"numpy", "scipy", "mpmath", "math", "cmath", "decimal"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, float):
            float_lits += 1
        elif isinstance(node, ast.Call):
            fn = node.func
            if isinstance(fn, ast.Name) and fn.id in {"float", "complex"}:
                float_calls += 1
            elif isinstance(fn, ast.Attribute) and fn.attr in {"evalf", "n"}:
                float_calls += 1
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] in banned_mods:
                    float_imports += 1
        elif isinstance(node, ast.ImportFrom):
            if node.module and node.module.split(".")[0] in banned_mods:
                float_imports += 1
    return float_lits, float_calls, float_imports


def verify_2x4_slice() -> dict[str, object]:
    """Certify all exact algebraic claims for the binary octahedral 2O slice in C^2 x C^4."""
    s2 = sp.sqrt(2)
    s3 = sp.sqrt(3)
    I = sp.I

    def ket8(entries: dict[tuple[int, int], sp.Expr]) -> sp.Matrix:
        v = sp.zeros(8, 1)
        for (a, b), val in entries.items():
            v[a * 4 + b, 0] = val
        return v

    E_bas = [
        ket8({(0, 0): 1, (1, 3): 1}) / s2,
        ket8({(0, 2): 1, (1, 1): 1}) / s2,
    ]
    T2_bas = [
        ket8({(0, 0): 1, (1, 3): -1}) / s2,
        ket8({(0, 1): s3, (1, 0): 1}) / 2,
        ket8({(0, 3): 1, (1, 2): s3}) / 2,
    ]
    T1_bas = [
        ket8({(0, 2): 1, (1, 1): -1}) / s2,
        ket8({(0, 1): 1, (1, 0): -s3}) / 2,
        ket8({(0, 3): s3, (1, 2): -1}) / 2,
    ]

    all_bas = E_bas + T2_bas + T1_bas
    for i in range(8):
        for j in range(8):
            ip = sp.simplify((all_bas[i].H * all_bas[j])[0])
            assert ip == (1 if i == j else 0), f"Not orthonormal at ({i},{j}): {ip}"

    PE = sum((v * v.H for v in E_bas), sp.zeros(8, 8))
    PT2 = sum((v * v.H for v in T2_bas), sp.zeros(8, 8))
    PT1 = sum((v * v.H for v in T1_bas), sp.zeros(8, 8))
    assert (PE + PT2 + PT1).applyfunc(sp.simplify) == sp.eye(8)
    assert sp.simplify(PE.trace()) == 2
    assert sp.simplify(PT2.trace()) == 3
    assert sp.simplify(PT1.trace()) == 3

    gz_2 = sp.diag(1, I)
    gz_4 = sp.diag(1, I, -1, -I)
    gz = sp.kronecker_product(gz_2, gz_4)

    Rx2 = sp.Matrix([[1, -I], [-I, 1]]) / s2
    Rx4 = sp.Matrix([
        [1, -I * s3, -s3, I],
        [-I * s3, -1, -I, -s3],
        [-s3, -I, -1, -I * s3],
        [I, -s3, -I * s3, 1],
    ]) / (2 * s2)
    gx = sp.kronecker_product(Rx2, Rx4)

    assert (Rx2.H * Rx2).applyfunc(sp.simplify) == sp.eye(2)
    assert (Rx4.H * Rx4).applyfunc(sp.simplify) == sp.eye(4)
    for g in (gz, gx):
        for P in (PE, PT2, PT1):
            diff = (g * P * g.H - P).applyfunc(lambda e: sp.simplify(sp.expand(e)))
            assert diff == sp.zeros(8, 8), "2O invariance failed"

    x, y, lam = sp.symbols("x y lam")
    rho = (x / 2) * PE + (y / 3) * PT2 + ((1 - x - y) / 3) * PT1
    rho_pt = sp.zeros(8, 8)
    for i in range(2):
        for j in range(4):
            for k in range(2):
                for l in range(4):
                    rho_pt[i * 4 + j, k * 4 + l] = rho[i * 4 + l, k * 4 + j]
    char_pt = sp.factor((lam * sp.eye(8) - rho_pt).det())
    expected_pt = sp.factor(
        (lam - (1 - 2 * x) / 4) ** 2
        * (lam - (3 - 4 * y) / 12) ** 3
        * (lam - (4 * x + 4 * y - 1) / 12) ** 3
    )
    assert sp.expand(char_pt - expected_pt) == 0, "2x4 PT charpoly mismatch"

    t, rx, ry, rz = sp.symbols("t rx ry rz", real=True)
    W24 = 2 * t * PE + t * (t - 1) * PT2 + (1 - t) * PT1
    rho_u = sp.Matrix([
        [(1 + rz) / 2, (rx - I * ry) / 2],
        [(rx + I * ry) / 2, (1 - rz) / 2],
    ])
    B4 = sp.zeros(4, 4)
    for j in range(4):
        for l in range(4):
            B4[j, l] = sp.expand(
                sum(rho_u[k, i] * W24[i * 4 + j, k * 4 + l] for i in range(2) for k in range(2))
            )

    char_4B = sp.expand((lam * sp.eye(4) - 4 * B4).det())
    I4 = rx**4 + ry**4 + rz**4
    e1 = 2 * (3 * t**2 - 2 * t + 3)
    e2 = 11 * t**4 - 12 * t**3 + 18 * t**2 - 12 * t + 11
    e3 = 2 * (t - 1) ** 2 * (t + 1) ** 2 * (3 * t**2 - 2 * t + 3)
    e4 = 2 * t * (3 * I4 - 1) * (3 - t) * (1 - 3 * t) * (t - 1) ** 2 * (t + 1) ** 2
    target_char = sp.expand(lam**4 - e1 * lam**3 + e2 * lam**2 - e3 * lam + e4)

    diff_char = sp.expand(char_4B - target_char)
    p_diff = sp.Poly(diff_char, rz)
    _, rem = sp.div(p_diff, sp.Poly(rz**2 - (1 - rx**2 - ry**2), rz), rz)
    assert sp.expand(rem.as_expr()) == 0, f"4B charpoly mod S^2 nonzero: {rem}"

    assert sp.expand(e1 - (6 * (t - sp.Rational(1, 3)) ** 2 + sp.Rational(16, 3))) == 0
    assert sp.expand(
        e2 - (5 * (t**2 - 1) ** 2 + 6 * (t - 1) ** 2 * (t**2 + 1) + 16 * t**2)
    ) == 0
    assert sp.expand(
        3 * (rx**4 + ry**4 + rz**4)
        - (rx**2 + ry**2 + rz**2) ** 2
        - ((rx**2 - ry**2) ** 2 + (ry**2 - rz**2) ** 2 + (rz**2 - rx**2) ** 2)
    ) == 0

    rho_u_vtx = sp.Matrix([
        [sp.Rational(1, 2) + 1 / (2 * s3), (1 - I) / (2 * s3)],
        [(1 + I) / (2 * s3), sp.Rational(1, 2) - 1 / (2 * s3)],
    ])
    B4_vtx = sp.zeros(4, 4)
    for j in range(4):
        for l in range(4):
            B4_vtx[j, l] = sp.expand(
                sum(rho_u_vtx[k, i] * W24[i * 4 + j, k * 4 + l] for i in range(2) for k in range(2))
            )
    v_t = sp.Matrix([
        2 * (2 + s3 - s3 * t),
        (1 + I) * ((3 + s3) + (s3 - 1) * t),
        2 * I * (s3 - (2 + s3) * t),
        (1 - I) * ((1 - s3) - (3 + s3) * t),
    ])
    assert (B4_vtx * v_t).applyfunc(lambda e: sp.simplify(sp.expand(e))) == sp.zeros(4, 1)

    nrm2 = sp.simplify((v_t.H * v_t)[0])
    rho_uv = sp.zeros(8, 8)
    for i in range(2):
        for k in range(2):
            for j in range(4):
                for l in range(4):
                    rho_uv[i * 4 + j, k * 4 + l] = rho_u_vtx[i, k] * v_t[j] * sp.conjugate(v_t[l])

    den_t = 3 * t**2 - 2 * t + 3
    xt = (1 - t) ** 2 / den_t
    yt = 2 / den_t
    zt = 2 * t**2 / den_t
    assert sp.simplify((rho_uv * PE).trace() / nrm2 - xt) == 0
    assert sp.simplify((rho_uv * PT2).trace() / nrm2 - yt) == 0
    assert sp.simplify((rho_uv * PT1).trace() / nrm2 - zt) == 0

    g24 = 9 * x**2 + 4 * x * y + 4 * y**2 - 6 * x - 4 * y + 1
    assert sp.expand(g24 - ((3 * x - 1) ** 2 - 4 * y * (1 - x - y))) == 0
    assert sp.simplify(g24.subs({x: xt, y: yt})) == 0
    Q24 = sp.Matrix([
        [9, 2, -3],
        [2, 4, -2],
        [-3, -2, 1],
    ])
    assert Q24.det() == -16

    basis_prods = [
        ((0, 0), (sp.Rational(1, 2), sp.Rational(1, 2))),
        ((0, 2), (sp.Rational(1, 2), sp.Integer(0))),
        ((0, 1), (sp.Integer(0), sp.Rational(3, 4))),
        ((0, 3), (sp.Integer(0), sp.Rational(1, 4))),
    ]
    for (a, b), (ex, ey) in basis_prods:
        ket = ket8({(a, b): 1})
        assert sp.simplify((ket.H * PE * ket)[0] - ex) == 0
        assert sp.simplify((ket.H * PT2 * ket)[0] - ey) == 0

    p_int = (sp.Rational(4, 9), sp.Rational(1, 2))
    assert g24.subs({x: p_int[0], y: p_int[1]}) == 0
    grad_p = (sp.diff(g24, x).subs({x: p_int[0], y: p_int[1]}),
              sp.diff(g24, y).subs({x: p_int[0], y: p_int[1]}))
    assert grad_p == (4, sp.Rational(16, 9)) and grad_p != (0, 0)
    w_int = [sp.Rational(31, 36), sp.Rational(1, 36), sp.Rational(3, 36), sp.Rational(1, 36)]
    assert sum(w_int) == 1 and all(w > 0 for w in w_int)
    assert sum(w * pt[0] for w, (_, pt) in zip(w_int, basis_prods)) == p_int[0]
    assert sum(w * pt[1] for w, (_, pt) in zip(w_int, basis_prods)) == p_int[1]
    v0, v1, v2, _ = [pt for _, pt in basis_prods]
    assert (v1[0] - v0[0]) * (v2[1] - v0[1]) - (v1[1] - v0[1]) * (v2[0] - v0[0]) != 0

    assert sp.factor(1 - 2 * xt) == (t + 1) ** 2 / den_t
    assert sp.factor(3 - 4 * yt) == (3 * t - 1) ** 2 / den_t
    assert sp.factor(4 * xt + 4 * yt - 1) == (t - 3) ** 2 / den_t

    return {
        "conic_det": int(Q24.det()),
        "p_int": p_int,
        "grad_p_int": grad_p,
        "status": "PASS",
    }


def bernstein_coeffs_exact(poly_expr: sp.Expr, var: sp.Symbol, deg: int,
                           a: sp.Rational, b: sp.Rational) -> list[sp.Rational]:
    """Exact Bernstein basis coefficients of poly_expr on [a, b]."""
    t = sp.Symbol("_t_bern")
    Q = sp.expand(sp.cancel((1 + t) ** deg * poly_expr.subs(var, (a + b * t) / (1 + t))))
    P = sp.Poly(Q, t)
    return [sp.Rational(P.coeff_monomial(t**k), sp.binomial(deg, k)) for k in range(deg + 1)]


def verify_3x3_slice() -> dict[str, object]:
    """Certify all exact algebraic claims for the G_{3x3} local-Clifford slice in C^3 x C^3,
    including the exact 5-term rational Hermitian SOS identity for ||u||^2 det(B_{3x3}(u; s))."""
    s = sp.symbols("s", real=True)
    x, y, lam = sp.symbols("x y lam")
    w = (-1 + sp.I * sp.sqrt(3)) / 2

    def ket_bell(k: int, l: int) -> sp.Matrix:
        vec = sp.zeros(9, 1)
        for j in range(3):
            vec[j * 3 + ((j + l) % 3), 0] = w ** (j * k) / sp.sqrt(3)
        return vec

    P = {(k, l): (ket_bell(k, l) * ket_bell(k, l).H).applyfunc(sp.simplify)
         for k in range(3) for l in range(3)}
    R0 = P[(0, 0)]
    R1 = (P[(1, 0)] + P[(0, 1)] + P[(2, 0)] + P[(0, 2)]).applyfunc(sp.simplify)
    R2 = (P[(1, 1)] + P[(2, 1)] + P[(2, 2)] + P[(1, 2)]).applyfunc(sp.simplify)

    for M in (R0, R1, R2):
        assert all(entry.is_rational for entry in M), "R_j not rational!"
    assert R0 + R1 + R2 == sp.eye(9)
    assert R0.trace() == 1 and R1.trace() == 4 and R2.trace() == 4

    X = sp.Matrix([[0, 0, 1], [1, 0, 0], [0, 1, 0]])
    Z = sp.diag(1, w, w**2)
    F = sp.Matrix([[1, 1, 1], [1, w, w**2], [1, w**2, w]]) / sp.sqrt(3)
    for U in (X, Z, F):
        UU = sp.kronecker_product(U, U.conjugate())
        for R in (R0, R1, R2):
            diff = (UU * R * UU.H - R).applyfunc(lambda e: sp.simplify(sp.expand(e)))
            assert diff == sp.zeros(9, 9), "G_{3x3} invariance failed"

    rho = x * R0 + (y / 4) * R1 + ((1 - x - y) / 4) * R2
    rho_pt = sp.zeros(9, 9)
    for i in range(3):
        for j in range(3):
            for k in range(3):
                for l in range(3):
                    rho_pt[i * 3 + j, k * 3 + l] = rho[i * 3 + l, k * 3 + j]
    char_pt = sp.factor((lam * sp.eye(9) - rho_pt).det())
    expected_pt = sp.factor(
        (lam - (1 - 3 * x) / 6) ** 3
        * (lam**2 - (3 * x + 1) / 6 * lam + (3 * x**2 - 6 * x * y + 6 * x - 6 * y**2 + 6 * y - 1) / 72) ** 3
    )
    assert sp.expand(char_pt - expected_pt) == 0, "3x3 PT charpoly mismatch"

    u0, u1, u2, vv0, vv1, vv2 = sp.symbols("u0 u1 u2 v0 v1 v2")
    W33 = (1 - s) ** 2 * R0 - s * (1 - s) * R1 + s * (s + 3) * R2
    uv = [u0, u1, u2]
    vvv = [vv0, vv1, vv2]
    B3 = sp.zeros(3, 3)
    for j in range(3):
        for l in range(3):
            expr = sp.Integer(0)
            for i in range(3):
                for k in range(3):
                    val = W33[i * 3 + j, k * 3 + l]
                    if val != 0:
                        expr += val * vvv[i] * uv[k]
            B3[j, l] = sp.expand(expr)

    N2 = u0 * vv0 + u1 * vv1 + u2 * vv2
    p0_u = u0**2 * vv0**2 + u1**2 * vv1**2 + u2**2 * vv2**2
    X_sq = (vv0 * u1 + vv1 * u2 + vv2 * u0) * (u0 * vv1 + u1 * vv2 + u2 * vv0)

    assert sp.expand(B3.trace() - (3 * s + 1) ** 2 * N2 / 3) == 0

    e2B = sp.expand((B3.trace() ** 2 - (B3 * B3).trace()) / 2)
    e2_expected = sp.expand(
        s * (27 * s**3 + 36 * s**2 + 27 * s - 2) * N2**2 / 9
        + 4 * s * (1 - 3 * s) * p0_u / 3
        + 8 * s * (1 - 3 * s) * X_sq / 9
    )
    assert sp.expand(e2B - e2_expected) == 0, "e2(B_{3x3}) identity failed"

    target_poly = sp.Poly(sp.expand(N2 * B3.det()), u0, u1, u2, vv0, vv1, vv2)

    def monoms(deg: int) -> list[tuple[int, int, int]]:
        return [(a0, a1, deg - a0 - a1) for a0 in range(deg + 1) for a1 in range(deg + 1 - a0)]

    M4, M2 = monoms(4), monoms(2)
    idx_M2 = {m: i for i, m in enumerate(M2)}
    pairs_22 = [(a, b) for a in M2 for b in M2]
    idx_22 = {p: i for i, p in enumerate(pairs_22)}
    pairs_44 = [(a, b) for a in M4 for b in M4]

    def add_t(a: tuple[int, int, int], b: tuple[int, int, int]) -> tuple[int, int, int]:
        return (a[0] + b[0], a[1] + b[1], a[2] + b[2])

    def z_ch(a: tuple[int, int, int], b: tuple[int, int, int]) -> int:
        return ((a[1] + 2 * a[2]) - (b[1] + 2 * b[2])) % 3

    m_c0 = [p for p in pairs_44 if z_ch(p[0], p[1]) == 0]
    idx_c0 = {p: i for i, p in enumerate(m_c0)}
    for mon, _ in target_poly.terms():
        assert (mon[:3], mon[3:]) in idx_c0

    def sym_rep2_sp(U: sp.Matrix) -> sp.Matrix:
        R = sp.zeros(6, 6)
        for col_i, a in enumerate(M2):
            poly = {(0, 0, 0): sp.Integer(1)}
            for k in range(3):
                for _ in range(a[k]):
                    nd: dict[tuple[int, int, int], sp.Expr] = {}
                    for m, c in poly.items():
                        for j in range(3):
                            if U[k, j] != 0:
                                nm = (m[0] + (1 if j == 0 else 0),
                                      m[1] + (1 if j == 1 else 0),
                                      m[2] + (1 if j == 2 else 0))
                                nd[nm] = nd.get(nm, sp.Integer(0)) + c * U[k, j]
                    poly = nd
            for m, c in poly.items():
                R[idx_M2[m], col_i] = sp.expand(c)
        return R.T

    def kron_sp(A: sp.Matrix, B: sp.Matrix) -> sp.Matrix:
        m, n = A.shape
        p, q = B.shape
        M = sp.zeros(m * p, n * q)
        for i in range(m):
            for j in range(n):
                if A[i, j] != 0:
                    for k in range(p):
                        for l in range(q):
                            if B[k, l] != 0:
                                M[i * p + k, j * q + l] = sp.expand(A[i, j] * B[k, l])
        return M

    R2_F = sym_rep2_sp(F)
    R2_Fc = R2_F.applyfunc(lambda e: sp.expand(e.subs(sp.I, -sp.I)))
    R22_F = kron_sp(R2_F, R2_Fc)
    R2_X = sym_rep2_sp(X)
    R22_X = kron_sp(R2_X, R2_X)
    F_pows = [sp.eye(36)]
    for _ in range(3):
        F_pows.append((F_pows[-1] * R22_F).applyfunc(sp.expand))

    def vec_mon(a: tuple[int, int, int], b: tuple[int, int, int]) -> sp.Matrix:
        v = sp.zeros(36, 1)
        v[idx_22[(a, b)], 0] = 1
        return v

    def orb_vec(a: tuple[int, int, int], b: tuple[int, int, int], k: int) -> sp.Matrix:
        e0 = vec_mon(a, b)
        e1 = R22_X.T * e0
        e2 = R22_X.T * e1
        return (e0 + (w**k) * e1 + (w ** (2 * k)) * e2).applyfunc(sp.expand)

    p0v = orb_vec((2, 0, 0), (2, 0, 0), 0)
    p1v = orb_vec((1, 1, 0), (1, 1, 0), 0)
    p2v = orb_vec((2, 0, 0), (0, 1, 1), 0)
    p3v = orb_vec((0, 1, 1), (2, 0, 0), 0)
    v10 = [
        orb_vec((2, 0, 0), (2, 0, 0), 1),
        orb_vec((1, 1, 0), (1, 1, 0), 1),
        orb_vec((2, 0, 0), (0, 1, 1), 1),
        orb_vec((0, 1, 1), (2, 0, 0), 1),
    ]
    v11 = [
        orb_vec((0, 0, 2), (0, 1, 1), 1),
        orb_vec((0, 0, 2), (2, 0, 0), 1),
        orb_vec((0, 1, 1), (0, 2, 0), 1),
        orb_vec((0, 1, 1), (1, 0, 1), 1),
    ]

    s3 = sp.sqrt(3)
    I = sp.I
    u_v0 = [
        sp.expand(2 * (s**2 * (3 * s3 + 6 * I) + s * (-6 * s3 + 16 * I) + 3 * s3 - 6 * I)),
        sp.expand(2 * (-3 * I * s**2 - 14 * I * s + I)),
        sp.expand(2 * (s**2 * (9 * s3 / 2 + 3 * I / 2) + s * (5 * s3 - 17 * I) - 3 * s3 / 2 + 15 * I / 2)),
        sp.Integer(0),
    ]
    u_v1 = [
        sp.expand(2 * (-3 * s3 * (s - 1) ** 2)),
        sp.expand(2 * (s**2 * (3 * s3 / 2 - 3 * I / 2) + s * (-3 * s3 - I) + 3 * s3 / 2 + 5 * I / 2)),
        sp.Integer(0),
        sp.expand(2 * (s**2 * (9 * s3 / 2 + 3 * I / 2) + s * (5 * s3 - 17 * I) - 3 * s3 / 2 + 15 * I / 2)),
    ]

    q00p = (8 * (p0v + p2v + p3v) - (3 * s + 1) ** 2 * (p0v + 2 * p1v)).applyfunc(sp.expand)
    q00m = (-p0v + 2 * p1v + p2v + p3v).applyfunc(sp.expand)
    q10_0 = ((s + 3) * v10[1] + (w**2) * (1 - s) * v10[0]).applyfunc(sp.expand)
    q11_0 = sum((u_v0[i] * v11[i] for i in range(4)), sp.zeros(36, 1)).applyfunc(sp.expand)
    q11_1 = sum((u_v1[i] * v11[i] for i in range(4)), sp.zeros(36, 1)).applyfunc(sp.expand)

    lut = [[-1] * 36 for _ in range(36)]
    for r, (ar, br) in enumerate(pairs_22):
        for c, (ac, bc) in enumerate(pairs_22):
            p_pair = (add_t(br, ac), add_t(ar, bc))
            if p_pair in idx_c0:
                lut[r][c] = idx_c0[p_pair]

    def conj_vec(v: sp.Matrix) -> sp.Matrix:
        return v.applyfunc(lambda e: sp.expand(e.subs(I, -I)))

    def sq_to_75(va: sp.Matrix, orbit_F: bool) -> list[sp.Expr]:
        pairs_vec = []
        if orbit_F:
            for Fm in F_pows:
                wa = (Fm.T * va).applyfunc(sp.expand)
                pairs_vec.append((conj_vec(wa), wa))
        else:
            pairs_vec.append((conj_vec(va), va))
        out = [sp.Integer(0)] * 75
        for ca, wb in pairs_vec:
            nz_a = [(r, ca[r, 0]) for r in range(36) if ca[r, 0] != 0]
            nz_b = [(c, wb[c, 0]) for c in range(36) if wb[c, 0] != 0]
            for r, val_a in nz_a:
                for c, val_b in nz_b:
                    idx = lut[r][c]
                    if idx >= 0:
                        out[idx] += val_a * val_b
        out = [sp.expand(e) for e in out]
        return [sp.expand((out[i] + out[idx_c0[(m_c0[i][1], m_c0[i][0])]]) / 2) for i in range(75)]

    cols = [
        sq_to_75(q00p, False),
        sq_to_75(q00m, False),
        sq_to_75(q10_0, True),
        sq_to_75(q11_0, True),
        sq_to_75(q11_1, True),
    ]

    D_s = 81 * s**4 - 396 * s**3 + 270 * s**2 - 316 * s + 105
    coeffs = [
        s * (6 * s**2 + 3 * s - 1) / (162 * (3 * s + 1)),
        4 * s * (27 * s**3 - 105 * s**2 + 9 * s + 5) / (81 * (3 * s + 1)),
        s * (9 * s - 1) * (3 * s**2 + 6 * s - 1) / (36 * (3 * s + 1)),
        s * (1 - 3 * s) * (103 - 57 * s + 45 * s**2 - 27 * s**3) / (432 * D_s),
        s * (-81 * s**4 - 540 * s**3 - 54 * s**2 + 516 * s - 97) / (432 * D_s),
    ]

    K = sp.QQ.frac_field(s)
    c_K = [K.from_sympy(c) for c in coeffs]
    for i, (a, bb) in enumerate(m_c0):
        lhs = K.zero
        for k in range(5):
            lhs = lhs + c_K[k] * K.from_sympy(cols[k][i])
        rhs = K.from_sympy(sp.expand(target_poly.coeff_monomial(a + bb)))
        assert lhs == rhs, f"3x3 5-term SOS mismatch at monomial {i}: {(a, bb)}"

    a_int, b_int = sp.Rational(1, 4), sp.Rational(27, 100)
    bern_checks = [
        ("6s^2+3s-1", 6 * s**2 + 3 * s - 1, 2),
        ("27s^3-105s^2+9s+5", 27 * s**3 - 105 * s**2 + 9 * s + 5, 3),
        ("9s-1", 9 * s - 1, 1),
        ("3s^2+6s-1", 3 * s**2 + 6 * s - 1, 2),
        ("1-3s", 1 - 3 * s, 1),
        ("103-57s+45s^2-27s^3", 103 - 57 * s + 45 * s**2 - 27 * s**3, 3),
        ("-81s^4-540s^3-54s^2+516s-97", -81 * s**4 - 540 * s**3 - 54 * s**2 + 516 * s - 97, 4),
        ("D(s)", D_s, 4),
    ]
    bern_mins = {}
    for name, pexpr, deg in bern_checks:
        bc = bernstein_coeffs_exact(pexpr, s, deg, a_int, b_int)
        assert all(c > 0 for c in bc), f"Bernstein positivity failed for {name}: {bc}"
        bern_mins[name] = min(bc)

    bc_e2 = bernstein_coeffs_exact(27 * s**3 + 36 * s**2 + 27 * s - 2, s, 3, a_int, b_int)
    assert all(c > 0 for c in bc_e2)

    q = sp.symbols("q", real=True)
    # Unnormalized vector u_unnorm = (1+s, s+i*q, s+i*q), with ||u_unnorm||^2 = 2*(1+s) mod q^2=(1-3s^2)/2
    u_un = sp.Matrix([1 + s, s + I * q, s + I * q])
    uu = sp.kronecker_product(u_un, u_un)

    def simp_q(expr: sp.Expr) -> sp.Expr:
        expr_e = sp.expand(expr)
        num, den = sp.fraction(sp.together(expr_e))
        _, rem_n = sp.div(sp.Poly(sp.expand(num), q), sp.Poly(q**2 - (1 - 3 * s**2) / 2, q), q)
        _, rem_d = sp.div(sp.Poly(sp.expand(den), q), sp.Poly(q**2 - (1 - 3 * s**2) / 2, q), q)
        return sp.simplify(rem_n.as_expr() / rem_d.as_expr())

    nrm2_u = simp_q((u_un.H * u_un)[0])
    assert nrm2_u == 2 * (1 + s)
    nrm4_u = nrm2_u**2
    xs = s**2
    ys = sp.Rational(3, 4) + s / 2 - sp.Rational(5, 4) * s**2
    zs = 1 - xs - ys
    assert simp_q((uu.H * R0 * uu)[0] / nrm4_u - xs) == 0
    assert simp_q((uu.H * R1 * uu)[0] / nrm4_u - ys) == 0
    assert simp_q((uu.H * R2 * uu)[0] / nrm4_u - zs) == 0
    assert simp_q((uu.H * W33 * uu)[0]) == 0

    g33 = (5 * x + 4 * y - 3) ** 2 - 4 * x
    assert sp.expand(g33.subs({x: xs, y: ys})) == 0
    Q33 = sp.Matrix([
        [25, 20, -17],
        [20, 16, -12],
        [-17, -12, 9],
    ])
    assert Q33.det() == -64

    ev1 = sp.expand((1 - 3 * xs) / 6)
    tr2 = sp.expand((3 * xs + 1) / 6)
    det2 = sp.expand((3 * xs**2 - 6 * xs * ys + 6 * xs - 6 * ys**2 + 6 * ys - 1) / 72)
    assert sp.expand(det2 - (3 * s**2 + 6 * s - 1) ** 2 / 576) == 0
    assert all(c > 0 for c in bernstein_coeffs_exact(ev1, s, 2, a_int, b_int))
    assert all(c > 0 for c in bernstein_coeffs_exact(tr2, s, 2, a_int, b_int))

    p_mu = (sp.Rational(1, 9), sp.Rational(4, 9))
    assert g33.subs({x: p_mu[0], y: p_mu[1]}) == 0
    grad_mu = (sp.diff(g33, x).subs({x: p_mu[0], y: p_mu[1]}),
               sp.diff(g33, y).subs({x: p_mu[0], y: p_mu[1]}))
    assert grad_mu == (sp.Rational(-32, 3), sp.Rational(-16, 3))

    def ket9(a: int, b: int) -> sp.Matrix:
        v = sp.zeros(9, 1)
        v[a * 3 + b, 0] = 1
        return v

    k00, k01 = ket9(0, 0), ket9(0, 1)
    assert ((k00.H * R0 * k00)[0], (k00.H * R1 * k00)[0]) == (sp.Rational(1, 3), sp.Rational(2, 3))
    assert ((k01.H * R0 * k01)[0], (k01.H * R1 * k01)[0]) == (sp.Integer(0), sp.Rational(1, 3))
    Q_verts = [
        (sp.Rational(1, 3), sp.Rational(2, 3)),
        (sp.Integer(0), sp.Rational(1, 3)),
        (sp.Integer(0), sp.Rational(3, 4)),
        (sp.Rational(1, 4), sp.Rational(3, 16)),
    ]
    w_mu = [sp.Rational(11, 78), sp.Rational(28, 78), sp.Rational(19, 78), sp.Rational(20, 78)]
    assert sum(w_mu) == 1 and all(w_k > 0 for w_k in w_mu)
    assert sum(w_k * qv[0] for w_k, qv in zip(w_mu, Q_verts)) == p_mu[0]
    assert sum(w_k * qv[1] for w_k, qv in zip(w_mu, Q_verts)) == p_mu[1]

    def orient(a_pt, b_pt, c_pt):
        return (b_pt[0] - a_pt[0]) * (c_pt[1] - a_pt[1]) - (b_pt[1] - a_pt[1]) * (c_pt[0] - a_pt[0])
    assert orient(Q_verts[0], Q_verts[1], Q_verts[2]) * orient(Q_verts[0], Q_verts[1], Q_verts[3]) < 0

    return {
        "conic_det": int(Q33.det()),
        "p_mu": p_mu,
        "grad_mu": grad_mu,
        "bern_count": len(bern_mins),
        "status": "PASS",
    }


def verify_n2_intersection_certificate() -> dict[str, object]:
    """Certify exact rational n=2 multi-copy convex-hull intersection in Pi_{2O} (3 ENT + 4 SEP),
    proving sharpness k_min(2) = 3 for Theorem 3(c)."""
    ent_pts = [
        (Fraction(841, 2643), Fraction(900001, 1321500), Fraction(1, 30)),
        (Fraction(25, 99), Fraction(36001, 49500), Fraction(1, 6)),
        (Fraction(49, 267), Fraction(266667, 356000), Fraction(3, 10)),
    ]
    ent_weights = [
        Fraction(619712163575741629783, 848512659951990612976),
        Fraction(171022436748358267545, 848512659951990612976),
        Fraction(3611128726743169728, 53032041246999413311),
    ]
    sep_pts = [
        (Fraction(1, 2), Fraction(1, 2), "basis |0,0>"),
        (Fraction(1, 3), Fraction(2, 3), "curve t=0"),
        (Fraction(49, 162), Fraction(25, 36), "curve t=1/15"),
        (Fraction(121, 603), Fraction(50, 67), "curve t=4/15"),
    ]
    sep_weights = [
        Fraction(13994467064673436, 265160206234997066555),
        Fraction(12484353091872418610657, 53032041246999413311000),
        Fraction(218921614921091859372, 348895008203943508625),
        Fraction(7268803793708097388599, 53032041246999413311000),
    ]

    assert sum(ent_weights) == 1 and all(p > 0 for p in ent_weights)
    assert sum(sep_weights) == 1 and all(q > 0 for q in sep_weights)

    for xv, yv, tv in ent_pts:
        zv = 1 - xv - yv
        assert xv > 0 and yv > 0 and zv > 0
        assert 1 - 2 * xv > 0 and 3 - 4 * yv > 0 and 4 * xv + 4 * yv - 1 > 0
        assert Fraction(0) <= tv <= Fraction(1, 3)
        w_val = 2 * tv * xv + tv * (tv - 1) * yv + (1 - tv) * zv
        assert w_val < 0, f"Not detected as entangled: {(xv, yv, tv)} -> {w_val}"

    assert sep_pts[0][:2] == (Fraction(1, 2), Fraction(1, 2))
    for (xv, yv, _), tv in zip(sep_pts[1:], [Fraction(0), Fraction(1, 15), Fraction(4, 15)]):
        den = 3 * tv**2 - 2 * tv + 3
        assert xv == (1 - tv) ** 2 / den and yv == Fraction(2) / den

    moments = [(1, 0), (0, 1), (2, 0), (1, 1), (0, 2)]
    for i_pow, j_pow in moments:
        lhs = sum(p * (xv**i_pow) * (yv**j_pow) for p, (xv, yv, _) in zip(ent_weights, ent_pts))
        rhs = sum(q * (xv**i_pow) * (yv**j_pow) for q, (xv, yv, _) in zip(sep_weights, sep_pts))
        assert lhs == rhs, f"Moment ({i_pow},{j_pow}) mismatch"

    return {
        "n_ent": len(ent_pts),
        "n_sep": len(sep_pts),
        "moments_verified": len(moments),
        "status": "PASS",
    }


def verify_schur_weyl_n2_twirl() -> dict[str, object]:
    """Certify exact Schur-Weyl two-copy local-unitary twirl identities."""
    d = sp.symbols("d", integer=True, positive=True)
    c_pp = sp.simplify((1 + 1 / d + 1 / d + 1) / 4)
    c_pm = sp.simplify((1 + 1 / d - 1 / d - 1) / 4)
    c_mp = sp.simplify((1 - 1 / d + 1 / d - 1) / 4)
    c_mm = sp.simplify((1 - 1 / d - 1 / d + 1) / 4)
    assert c_pp == (d + 1) / (2 * d)
    assert c_pm == 0 and c_mp == 0
    assert c_mm == (d - 1) / (2 * d)
    assert sp.simplify(c_pp + c_pm + c_mp + c_mm) == 1

    phi2 = sp.zeros(4, 1)
    phi2[0, 0] = 1 / sp.sqrt(2)
    phi2[3, 0] = 1 / sp.sqrt(2)
    rho2 = phi2 * phi2.H
    rho2_2 = sp.kronecker_product(rho2, rho2)
    perm = sp.zeros(16, 16)
    for a1 in range(2):
        for b1 in range(2):
            for a2 in range(2):
                for b2 in range(2):
                    src = ((a1 * 2 + b1) * 2 + a2) * 2 + b2
                    dst = ((a1 * 2 + a2) * 2 + b1) * 2 + b2
                    perm[dst, src] = 1
    rho_re = perm * rho2_2 * perm.T
    swap2 = sp.Matrix([
        [1, 0, 0, 0],
        [0, 0, 1, 0],
        [0, 1, 0, 0],
        [0, 0, 0, 1],
    ])
    Pi_p = (sp.eye(4) + swap2) / 2
    Pi_m = (sp.eye(4) - swap2) / 2
    assert (sp.kronecker_product(Pi_p, Pi_p) * rho_re).trace() == sp.Rational(3, 4)
    assert (sp.kronecker_product(Pi_p, Pi_m) * rho_re).trace() == 0
    assert (sp.kronecker_product(Pi_m, Pi_p) * rho_re).trace() == 0
    assert (sp.kronecker_product(Pi_m, Pi_m) * rho_re).trace() == sp.Rational(1, 4)

    return {"c_pp_d2": "3/4", "c_mm_d2": "1/4", "status": "PASS"}


def main() -> None:
    self_path = pathlib.Path(__file__).resolve()
    ast_counts = check_ast_zero_float(self_path)
    assert ast_counts == (0, 0, 0), f"AST zero-float violation: {ast_counts}"
    print(f"[AST] {self_path.name}: (float_lits, float_calls, float_imports) = {ast_counts}")

    r24 = verify_2x4_slice()
    print(f"[2x4] {r24}")

    r33 = verify_3x3_slice()
    print(f"[3x3] {r33}")

    rn2 = verify_n2_intersection_certificate()
    print(f"[n=2] {rn2}")

    rsw = verify_schur_weyl_n2_twirl()
    print(f"[SW2] {rsw}")

    print("ZERO_FLOAT_ALL_PASS")


if __name__ == "__main__":
    main()
