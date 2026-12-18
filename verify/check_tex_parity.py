#!/usr/bin/env python3
"""Parse real LaTeX cells from paper/main.tex and verify 1-to-1 parity with
exact certificates, Lean 4 theorem inventory, and formatting/branding rules.
"""

from fractions import Fraction
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parent.parent
TEX_PATH = ROOT / "paper" / "main.tex"
LEAN_PATH = ROOT / "lean" / "SeparableDichotomy.lean"
AUDIT_PATH = ROOT / "lean" / "AuditAxioms.lean"


def parse_frac(s: str) -> Fraction:
    s = s.strip().replace(r"\,", "").replace(" ", "")
    if "/" in s:
        a, b = s.split("/", 1)
        return Fraction(int(a), int(b))
    return Fraction(int(s), 1)


def check_branding_and_style(tex: str) -> None:
    assert tex.count(r"\documentclass") == 1, "Expected exactly one \\documentclass"
    assert r"\author{Lluis Eriksson}" in tex, "Missing canonical \\author{Lluis Eriksson}"
    for bad, label in [
        ("Llu\u00eds", "accented Lluis"),
        (r"\'i", "TeX-accented i"),
        ("--", "double hyphen"),
        ("\u2013", "en-dash"),
        ("\u2014", "em-dash"),
    ]:
        assert bad not in tex, f"Forbidden {label!r} found in paper/main.tex"
    low = tex.lower()
    for bad in ("axiom-free", "no axioms"):
        assert bad not in low, f"Forbidden phrase {bad!r} found in paper/main.tex"
    print("[PARITY] Branding, single-documentclass, zero-dash, honest-axiom phrasing: PASS")


def check_table_n2cert(tex: str) -> None:
    m = re.search(r"\\label\{tab:n2cert\}(.*?)\\end\{table\}", tex, re.S)
    assert m, "Could not locate Table tab:n2cert"
    block = m.group(1)

    row_re = re.compile(
        r"\$\\(rho|sigma)_(\d+)\s*\\in\s*\\cal(?:Pt|S)\$\s*&\s*"
        r"\$\(\s*([0-9]+/[0-9]+)\s*,\\,\s*([0-9]+/[0-9]+)\s*\)\$\s*&\s*"
        r"\$([0-9]+)\s*/\s*([0-9]+)\$"
    )
    rows = row_re.findall(block)
    assert len(rows) == 7, f"Expected 7 rows in tab:n2cert, parsed {len(rows)}"

    ent = []
    sep = []
    for kind, idx, xs, ys, wn, wd in rows:
        item = (int(idx), parse_frac(xs), parse_frac(ys), Fraction(int(wn), int(wd)))
        if kind == "rho":
            ent.append(item)
        else:
            sep.append(item)
    assert len(ent) == 3 and len(sep) == 4, f"Unexpected counts: {len(ent)}, {len(sep)}"

    # Verify weight positivity and normalization
    assert all(w > 0 for _, _, _, w in ent)
    assert all(w > 0 for _, _, _, w in sep)
    assert sum(w for _, _, _, w in ent) == 1, "Entangled weights do not sum to 1"
    assert sum(w for _, _, _, w in sep) == 1, "Separable weights do not sum to 1"

    # Verify all 5 degree <= 2 moments match identically
    for name, fn in [
        ("x", lambda x, y: x),
        ("y", lambda x, y: y),
        ("x^2", lambda x, y: x * x),
        ("xy", lambda x, y: x * y),
        ("y^2", lambda x, y: y * y),
    ]:
        lhs = sum(w * fn(x, y) for _, x, y, w in ent)
        rhs = sum(w * fn(x, y) for _, x, y, w in sep)
        assert lhs == rhs, f"Moment {name} mismatch in parsed tab:n2cert: {lhs} != {rhs}"

    # Verify strict PPT hexagon for all 3 entangled rows
    for idx, x, y, _ in ent:
        assert 0 < x < Fraction(1, 2)
        assert 0 < y < Fraction(3, 4)
        assert Fraction(1, 4) < x + y < 1

    print("[PARITY] Table tab:n2cert parsed (3 PPT + 4 sep) and all 5 rational moments match: PASS")


def check_bernstein_table(tex: str) -> None:
    app = tex.split(r"\label{app:certificates}", 1)[1]
    m = re.search(r"\\begin\{align\*\}(.*?)\\end\{align\*\}", app, re.S)
    assert m, "Could not locate Bernstein expansions in Appendix A"
    block = m.group(1)

    # Join line continuations starting with &\qquad +
    cleaned = re.sub(r"\\\\\s*\n\s*&\\qquad\s*", " ", block)
    lines = [ln.strip() for ln in cleaned.split(r"\\") if "&:" in ln]
    assert len(lines) == 9, f"Expected 9 Bernstein lines in Appendix A, parsed {len(lines)}"

    def eval_poly_s(expr: str, s: Fraction) -> Fraction:
        # Strip optional "D(s) ="
        if "=" in expr:
            expr = expr.split("=", 1)[1]
        expr = expr.replace(" ", "")
        # Tokenize signed terms like +81s^4, -396s^3, +105
        terms = re.findall(r"[+-]?[^+-]+", expr)
        tot = Fraction(0)
        for t in terms:
            if "s^" in t:
                c_str, p_str = t.split("s^")
                c = 1 if c_str in ("", "+") else (-1 if c_str == "-" else int(c_str))
                tot += c * (s ** int(p_str))
            elif "s" in t:
                c_str = t.replace("s", "")
                c = 1 if c_str in ("", "+") else (-1 if c_str == "-" else int(c_str))
                tot += c * s
            else:
                tot += int(t)
        return tot

    def parse_homog_uv(rhs: str):
        rhs = rhs.replace(r"\quad", "").replace(".", "").replace(",", "").strip()
        terms = [t.strip() for t in rhs.split("+")]
        coeffs = []
        deg = None
        for t in terms:
            m_t = re.fullmatch(r"(\d+)\s*(?:u(?:\^(\d+))?)?\s*(?:v(?:\^(\d+))?)?", t)
            assert m_t, f"Could not parse Bernstein term {t!r}"
            c = int(m_t.group(1))
            assert c > 0, f"Non-positive Bernstein coefficient {c} in {t!r}"
            pu = 0 if "u" not in t else (int(m_t.group(2)) if m_t.group(2) else 1)
            pv = 0 if "v" not in t else (int(m_t.group(3)) if m_t.group(3) else 1)
            if deg is None:
                deg = pu + pv
            else:
                assert pu + pv == deg, f"Non-homogeneous degree in {rhs!r}"
            coeffs.append((c, pu, pv))
        return deg, coeffs

    test_uv = [(1, 0), (0, 1), (1, 1), (2, 3), (5, 7)]
    for ln in lines:
        lhs_str, rhs_str = ln.split("&:", 1)
        deg, coeffs = parse_homog_uv(rhs_str)
        # Check exact polynomial identity at deg + 1 distinct rational points (uniquely determines poly)
        for u, v in test_uv:
            s = Fraction(25 * u + 27 * v, 100 * (u + v))
            lhs_val = eval_poly_s(lhs_str, s) * ((100 * (u + v)) ** deg)
            rhs_val = sum(c * (u ** pu) * (v ** pv) for c, pu, pv in coeffs)
            assert lhs_val == rhs_val, f"Bernstein mismatch for {lhs_str!r} at (u,v)=({u},{v}): {lhs_val} != {rhs_val}"

    print("[PARITY] All 9 Appendix A Bernstein expansions parsed and verified identically: PASS")


def check_interior_convex_combinations(tex: str) -> None:
    # 2x4 P_int = (4/9, 1/2)
    m24 = re.search(
        r"\\frac\{4\}\{9\},\s*\\frac\{1\}\{2\}\s*\\Bigr\)\s*=\s*"
        r"\\frac\{(\d+)\}\{(\d+)\}\\Bigl\(\\frac\{1\}\{2\},\\frac\{1\}\{2\}\\Bigr\)\s*\+\s*"
        r"\\frac\{(\d+)\}\{(\d+)\}\\Bigl\(\\frac\{1\}\{2\},0\\Bigr\)\s*\+\s*"
        r"\\frac\{(\d+)\}\{(\d+)\}\\Bigl\(0,\\frac\{3\}\{4\}\\Bigr\)\s*\+\s*"
        r"\\frac\{(\d+)\}\{(\d+)\}\\Bigl\(0,\\frac\{1\}\{4\}\\Bigr\)",
        tex,
        re.S,
    )
    assert m24, "Could not parse P_int convex combination in paper/main.tex"
    w24 = [Fraction(int(m24.group(2 * i + 1)), int(m24.group(2 * i + 2))) for i in range(4)]
    pts24 = [(Fraction(1, 2), Fraction(1, 2)), (Fraction(1, 2), Fraction(0)), (Fraction(0), Fraction(3, 4)), (Fraction(0), Fraction(1, 4))]
    assert all(w > 0 for w in w24) and sum(w24) == 1
    assert sum(w * x for w, (x, _) in zip(w24, pts24)) == Fraction(4, 9)
    assert sum(w * y for w, (_, y) in zip(w24, pts24)) == Fraction(1, 2)

    # 3x3 mu = (1/9, 4/9)
    m33 = re.search(
        r"\\frac\{1\}\{9\},\\frac\{4\}\{9\}\s*\\Bigr\)\s*=\s*"
        r"\\frac\{(\d+)\}\{(\d+)\}\s*Q_1\s*\+\s*"
        r"\\frac\{(\d+)\}\{(\d+)\}\s*Q_2\s*\+\s*"
        r"\\frac\{(\d+)\}\{(\d+)\}\s*Q_3\s*\+\s*"
        r"\\frac\{(\d+)\}\{(\d+)\}\s*Q_4",
        tex,
        re.S,
    )
    assert m33, "Could not parse mu convex combination in paper/main.tex"
    w33 = [Fraction(int(m33.group(2 * i + 1)), int(m33.group(2 * i + 2))) for i in range(4)]
    pts33 = [(Fraction(1, 3), Fraction(2, 3)), (Fraction(0), Fraction(1, 3)), (Fraction(0), Fraction(3, 4)), (Fraction(1, 4), Fraction(3, 16))]
    assert all(w > 0 for w in w33) and sum(w33) == 1
    assert sum(w * x for w, (x, _) in zip(w33, pts33)) == Fraction(1, 9)
    assert sum(w * y for w, (_, y) in zip(w33, pts33)) == Fraction(4, 9)
    print("[PARITY] Interior point convex combinations P_int and mu parsed and verified: PASS")


def check_lean_table_parity(tex: str) -> None:
    lean_src = LEAN_PATH.read_text(encoding="utf-8")
    audit_src = AUDIT_PATH.read_text(encoding="utf-8")

    # Strip Lean block comments /- ... -/ and line comments -- ...
    lean_code = re.sub(r"/-.*?-/", "", lean_src, flags=re.S)
    lean_code = re.sub(r"--[^\n]*", "", lean_code)

    # Forbidden Lean tokens in code
    for tok in ("sorry", "admit", "native_decide"):
        assert re.search(rf"\b{tok}\b", lean_code) is None, f"Forbidden Lean token {tok!r}"
    assert re.search(r"^\s*axiom\b", lean_code, re.M) is None, "Custom axiom found in Lean file"

    lean_thms = set(re.findall(r"^\s*theorem\s+([A-Za-z0-9_]+)\b", lean_code, re.M))
    audit_thms = set(re.findall(r"#print\s+axioms\s+(?:[A-Za-z0-9_]+\.)?([A-Za-z0-9_]+)\b", audit_src))
    assert lean_thms == audit_thms, f"Audit mismatch: lean={lean_thms ^ audit_thms}"

    m = re.search(r"\\label\{tab:lean\}(.*?)\\end\{table\}", tex, re.S)
    assert m, "Could not locate Table tab:lean"
    block = m.group(1)
    # Extract first column entries between \midrule and \bottomrule
    body = block.split(r"\midrule", 1)[1].split(r"\bottomrule", 1)[0]
    tex_thms = set()
    for line in body.splitlines():
        if "&" not in line:
            continue
        col1 = line.split("&", 1)[0]
        # Rejoin \texttt{...}\allowbreak\texttt{...}
        col1 = col1.replace(r"}\allowbreak\texttt{", "")
        for name in re.findall(r"\\texttt\{([^}]+)\}", col1):
            tex_thms.add(name.replace(r"\_", "_"))

    assert tex_thms == lean_thms, f"Table tab:lean mismatch vs SeparableDichotomy.lean: diff={tex_thms ^ lean_thms}"
    print(f"[PARITY] All {len(lean_thms)} Lean theorems in Table tab:lean match SeparableDichotomy.lean & AuditAxioms.lean: PASS")


def main() -> None:
    tex = TEX_PATH.read_text(encoding="utf-8")
    check_branding_and_style(tex)
    check_table_n2cert(tex)
    check_bernstein_table(tex)
    check_interior_convex_combinations(tex)
    check_lean_table_parity(tex)
    print("TEX_PARITY_ALL_PASS")


if __name__ == "__main__":
    main()
