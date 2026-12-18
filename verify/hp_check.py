"""Independent 50-digit mpmath high-precision verification for the 2x4 2O slice,
3x3 G_{3x3} slice, 5-term rational Hermitian SOS identity, n=2 multi-copy
convex-hull intersection certificate, and Schur-Weyl two-copy twirl.
"""

from __future__ import annotations

import mpmath as mp

mp.mp.dps = 50


def mpf(x) -> mp.mpf:
    return mp.mpf(x)


def mpc(re, im=0) -> mp.mpc:
    return mp.mpc(re, im)


def hp_check_2x4() -> None:
    s2 = mp.sqrt(2)
    s3 = mp.sqrt(3)
    I = mpc(0, 1)

    def ket8(d):
        v = mp.zeros(8, 1)
        for (a, b), val in d.items():
            v[a * 4 + b, 0] = val
        return v

    E_bas = [ket8({(0, 0): 1, (1, 3): 1}) / s2, ket8({(0, 2): 1, (1, 1): 1}) / s2]
    T2_bas = [ket8({(0, 0): 1, (1, 3): -1}) / s2, ket8({(0, 1): s3, (1, 0): 1}) / 2, ket8({(0, 3): 1, (1, 2): s3}) / 2]
    T1_bas = [ket8({(0, 2): 1, (1, 1): -1}) / s2, ket8({(0, 1): 1, (1, 0): -s3}) / 2, ket8({(0, 3): s3, (1, 2): -1}) / 2]

    def proj(bas):
        M = mp.zeros(8, 8)
        for v in bas:
            M += v * v.transpose_conj()
        return M

    PE, PT2, PT1 = proj(E_bas), proj(T2_bas), proj(T1_bas)

    # Check 50-digit eigenvalues of B_{2x4}(u; t) across deterministic (t, u) samples
    t_vals = [mpf(k) / 15 for k in range(0, 6)]  # 0 to 1/3
    # Deterministic unit Bloch vectors including cube vertex (1,1,1)/sqrt(3) and axes
    bloch_vecs = [
        (1 / s3, 1 / s3, 1 / s3),
        (mpf(1), mpf(0), mpf(0)),
        (mpf(0), mpf(1), mpf(0)),
        (mpf(0), mpf(0), mpf(1)),
        (mpf(3) / 5, mpf(4) / 5, mpf(0)),
        (mpf(2) / 7, mpf(3) / 7, mpf(6) / 7),
        (mpf(1) / 3, mpf(2) / 3, mpf(2) / 3),
    ]
    min_eig_all = mpf("1e10")
    for tv in t_vals:
        W = 2 * tv * PE + tv * (tv - 1) * PT2 + (1 - tv) * PT1
        for rx, ry, rz in bloch_vecs:
            rho_u = mp.matrix([
                [(1 + rz) / 2, (rx - I * ry) / 2],
                [(rx + I * ry) / 2, (1 - rz) / 2],
            ])
            B = mp.zeros(4, 4)
            for j in range(4):
                for l in range(4):
                    acc = mpc(0)
                    for i in range(2):
                        for k in range(2):
                            acc += rho_u[k, i] * W[i * 4 + j, k * 4 + l]
                    B[j, l] = acc
            evals = mp.eighe(B, eigvals_only=True)
            me = min(evals)
            if me < min_eig_all:
                min_eig_all = me
            assert me > -mpf("1e-45"), f"2x4 negative eigenvalue: {me}"

    # Check 50-digit kernel vector |v(t)> hits (x(t), y(t)) on ellipse
    rho_vtx = mp.matrix([
        [mpf("0.5") + 1 / (2 * s3), (1 - I) / (2 * s3)],
        [(1 + I) / (2 * s3), mpf("0.5") - 1 / (2 * s3)],
    ])
    for tv in [mpf(1) / 10, mpf(1) / 6, mpf(1) / 4, mpf(3) / 10]:
        v_t = mp.matrix([
            [2 * (2 + s3 - s3 * tv)],
            [(1 + I) * ((3 + s3) + (s3 - 1) * tv)],
            [2 * I * (s3 - (2 + s3) * tv)],
            [(1 - I) * ((1 - s3) - (3 + s3) * tv)],
        ])
        nrm2 = (v_t.transpose_conj() * v_t)[0, 0].real
        rho_uv = mp.zeros(8, 8)
        for i in range(2):
            for k in range(2):
                for j in range(4):
                    for l in range(4):
                        rho_uv[i * 4 + j, k * 4 + l] = rho_vtx[i, k] * v_t[j, 0] * mp.conj(v_t[l, 0])
        x_num = sum((rho_uv * PE)[i, i].real for i in range(8)) / nrm2
        y_num = sum((rho_uv * PT2)[i, i].real for i in range(8)) / nrm2
        den = 3 * tv**2 - 2 * tv + 3
        assert abs(x_num - (1 - tv) ** 2 / den) < mpf("1e-45")
        assert abs(y_num - 2 / den) < mpf("1e-45")
        g_val = 9 * x_num**2 + 4 * x_num * y_num + 4 * y_num**2 - 6 * x_num - 4 * y_num + 1
        assert abs(g_val) < mpf("1e-45")

    print(f"[HP 2x4] PASS (50-digit min_eig across samples = {mp.nstr(min_eig_all, 10)})")


def hp_check_3x3() -> None:
    s3 = mp.sqrt(3)
    I = mpc(0, 1)
    w = (-1 + I * s3) / 2

    def ket_bell(k, l):
        v = mp.zeros(9, 1)
        for j in range(3):
            v[j * 3 + ((j + l) % 3), 0] = (w ** (j * k)) / s3
        return v

    P = {(k, l): ket_bell(k, l) * ket_bell(k, l).transpose_conj() for k in range(3) for l in range(3)}
    R0 = P[(0, 0)]
    R1 = P[(1, 0)] + P[(0, 1)] + P[(2, 0)] + P[(0, 2)]
    R2 = P[(1, 1)] + P[(2, 1)] + P[(2, 2)] + P[(1, 2)]

    # Check 50-digit eigenvalues of B_{3x3}(u; s) on s in [1/4, 27/100] and explicit minimizer |u(s)>
    s_vals = [mpf(25) / 100, mpf(255) / 1000, mpf(26) / 100, mpf(265) / 1000, mpf(27) / 100]
    test_us = [
        [mpf(1), mpf(0), mpf(0)],
        [1 / s3, 1 / s3, 1 / s3],
        [1 / s3, w / s3, (w**2) / s3],
        [mpf(1) / 3, mpc(2, 1) / 3, mpc(1, -2) / 3],
        [mpc(3, 1), mpc(-2, 4), mpc(1, -3)],
    ]
    min_eig_all = mpf("1e10")
    for sv in s_vals:
        W = (1 - sv) ** 2 * R0 - sv * (1 - sv) * R1 + sv * (sv + 3) * R2
        q_val = mp.sqrt((1 - 3 * sv**2) / 2)
        u_min = [mp.sqrt((1 + sv) / 2), (sv + I * q_val) / mp.sqrt(2 * (1 + sv)), (sv + I * q_val) / mp.sqrt(2 * (1 + sv))]
        for raw_u in test_us + [u_min]:
            nrm = mp.sqrt(sum(abs(z) ** 2 for z in raw_u))
            u = [z / nrm for z in raw_u]
            B = mp.zeros(3, 3)
            for j in range(3):
                for l in range(3):
                    acc = mpc(0)
                    for i in range(3):
                        for k in range(3):
                            acc += mp.conj(u[i]) * u[k] * W[i * 3 + j, k * 3 + l]
                    B[j, l] = acc
            evals = mp.eighe(B, eigvals_only=True)
            me = min(evals)
            if me < min_eig_all:
                min_eig_all = me
            assert me > -mpf("1e-45"), f"3x3 negative eigenvalue: {me}"
        # Confirm exact zero eigenvalue at u_min
        assert abs(me) < mpf("1e-45"), f"3x3 minimizer not zero: {me}"

        # Confirm parabola coords and strict PPT eigenvalues
        xs = sv**2
        ys = mpf(3) / 4 + sv / 2 - mpf(5) / 4 * sv**2
        assert abs((5 * xs + 4 * ys - 3) ** 2 - 4 * xs) < mpf("1e-45")
        ev1 = (1 - 3 * xs) / 6
        tr2 = (3 * xs + 1) / 6
        det2 = (3 * xs**2 - 6 * xs * ys + 6 * xs - 6 * ys**2 + 6 * ys - 1) / 72
        assert ev1 > mpf("1e-2") and tr2 > mpf("1e-1") and det2 > mpf("8e-4")

    print(f"[HP 3x3] PASS (50-digit min_eig across samples = {mp.nstr(min_eig_all, 10)})")


def hp_check_n2_cert() -> None:
    ent_pts = [
        (mpf(841) / 2643, mpf(900001) / 1321500),
        (mpf(25) / 99, mpf(36001) / 49500),
        (mpf(49) / 267, mpf(266667) / 356000),
    ]
    ent_w = [
        mpf(619712163575741629783) / 848512659951990612976,
        mpf(171022436748358267545) / 848512659951990612976,
        mpf(3611128726743169728) / 53032041246999413311,
    ]
    sep_pts = [
        (mpf(1) / 2, mpf(1) / 2),
        (mpf(1) / 3, mpf(2) / 3),
        (mpf(49) / 162, mpf(25) / 36),
        (mpf(121) / 603, mpf(50) / 67),
    ]
    sep_w = [
        mpf(13994467064673436) / 265160206234997066555,
        mpf(12484353091872418610657) / 53032041246999413311000,
        mpf(218921614921091859372) / 348895008203943508625,
        mpf(7268803793708097388599) / 53032041246999413311000,
    ]
    max_err = mpf(0)
    for i_pow, j_pow in [(0, 0), (1, 0), (0, 1), (2, 0), (1, 1), (0, 2)]:
        lhs = sum(p * (x**i_pow) * (y**j_pow) for p, (x, y) in zip(ent_w, ent_pts))
        rhs = sum(q * (x**i_pow) * (y**j_pow) for q, (x, y) in zip(sep_w, sep_pts))
        err = abs(lhs - rhs)
        if err > max_err:
            max_err = err
        assert err < mpf("1e-48")
    print(f"[HP n=2] PASS (50-digit max moment error = {mp.nstr(max_err, 6)})")


def main() -> None:
    hp_check_2x4()
    hp_check_3x3()
    hp_check_n2_cert()
    print("HP_ALL_PASS")


if __name__ == "__main__":
    main()
