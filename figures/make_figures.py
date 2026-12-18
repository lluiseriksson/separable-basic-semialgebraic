"""Generate publication-grade vector PDF figures for the 2x4 (Pi_{2O}) and 3x3 (Pi_{3x3})
two-dimensional invariant slices using mpmath high-precision arithmetic.
"""

from __future__ import annotations

import pathlib
import mpmath as mp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
import numpy as np

mp.mp.dps = 50

OUT_DIR = pathlib.Path(__file__).resolve().parents[1] / "paper"
OUT_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 10,
    "axes.labelsize": 11,
    "axes.titlesize": 11,
    "legend.fontsize": 8.5,
    "figure.dpi": 300,
})


def make_fig1_2x4() -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.3), gridspec_kw={"width_ratios": [1.15, 1.0]})

    # PPT hexagon vertices: 0 <= x <= 1/2, 0 <= y <= 3/4, 1/4 <= x+y <= 1
    hex_pts = np.array([
        [0.0, 0.25],
        [0.25, 0.0],
        [0.5, 0.0],
        [0.5, 0.5],
        [0.25, 0.75],
        [0.0, 0.75],
    ])

    # Full ellipse g_{2x4}(x,y) = 9x^2 + 4xy + 4y^2 - 6x - 4y + 1 = 0
    # Parametrize via exact rational curve (x(t), y(t)) = ((1-t)^2, 2)/(3t^2-2t+3) for t in [-20, 20]
    ts_full = np.concatenate([
        np.linspace(-25.0, -0.01, 400),
        np.linspace(0.0, 1.0 / 3.0, 250),
        np.linspace(1.0 / 3.0, 25.0, 400),
    ])
    xs_full, ys_full = [], []
    for tv in ts_full:
        t = mp.mpf(str(tv))
        d = 3 * t * t - 2 * t + 3
        xs_full.append(float((1 - t) ** 2 / d))
        ys_full.append(float(2 / d))

    # Certified open separable-boundary arc t in [0, 1/3]
    ts_arc = [mp.mpf(k) / 300 for k in range(0, 101)]
    xs_arc = [float((1 - t) ** 2 / (3 * t * t - 2 * t + 3)) for t in ts_arc]
    ys_arc = [float(2 / (3 * t * t - 2 * t + 3)) for t in ts_arc]

    # PPT entangled crescent: above arc, bounded by (1/6, 3/4) -> (1/4, 3/4) -> (1/3, 2/3)
    cres_x = xs_arc + [0.25, xs_arc[0]]
    cres_y = ys_arc + [0.75, ys_arc[0]]

    # Exact separable inner parallelogram conv((1/2,1/2),(1/2,0),(0,1/4),(0,3/4))
    para_pts = np.array([[0.5, 0.5], [0.5, 0.0], [0.0, 0.25], [0.0, 0.75]])

    # Left panel: full slice
    ax1.add_patch(Polygon(hex_pts, closed=True, facecolor="#e8f1fa", edgecolor="#1b4f72", lw=1.6, label=r"PPT hexagon $\mathcal{P}_{2\times 4}\cap\Pi_{2O}$"))
    ax1.add_patch(Polygon(para_pts, closed=True, facecolor="#d4efdf", edgecolor="#1e8449", lw=1.1, ls="--", alpha=0.85, label=r"Basis product hull $\subset \mathcal{S}_{2\times 4}\cap\Pi_{2O}$"))
    ax1.fill(cres_x, cres_y, facecolor="#f5b7b1", edgecolor="#c0392b", lw=1.0, alpha=0.95, label=r"PPT entangled crescent $\tilde{\mathcal{P}}_{2\times 4}\cap\Pi_{2O}$")
    ax1.plot(xs_full, ys_full, color="#7d3c98", lw=1.3, ls=":", label=r"Irreducible ellipse $g_{2\times 4}(x,y)=0$")
    ax1.plot(xs_arc, ys_arc, color="#c0392b", lw=2.3, label=r"Certified boundary arc $t\in(0,\frac{1}{3})$")

    # Smooth interior crossing point P_int = (4/9, 1/2)
    ax1.scatter([4.0 / 9.0], [0.5], color="#117864", s=55, zorder=6, edgecolor="black", lw=0.8)
    ax1.annotate(r"$P_{\mathrm{int}}=(\frac{4}{9},\frac{1}{2})\in\mathrm{int}(\mathcal{S})$",
                 xy=(4.0 / 9.0, 0.5), xytext=(0.17, 0.43),
                 arrowprops=dict(arrowstyle="->", color="#117864", lw=1.0),
                 fontsize=8.5, color="#0e6251", fontweight="bold")
    ax1.scatter([1.0 / 6.0, 1.0 / 3.0], [0.75, 2.0 / 3.0], color="#c0392b", s=26, zorder=6)
    ax1.set_xlim(-0.03, 0.55)
    ax1.set_ylim(-0.04, 0.82)
    ax1.set_xlabel(r"$x = \mathrm{Tr}(P_E \rho)$")
    ax1.set_ylabel(r"$y = \mathrm{Tr}(P_{T_2} \rho)$")
    ax1.set_title(r"(a) Full $2O$-invariant slice $\Pi_{2O}$ in $\mathbb{C}^2\otimes\mathbb{C}^4$")
    ax1.legend(loc="lower left", frameon=True, framealpha=0.94)
    ax1.grid(True, alpha=0.25)

    # Right panel: zoom on the PPT entangled crescent + n=2 rational intersection certificate
    ax2.fill(cres_x, cres_y, facecolor="#f5b7b1", edgecolor="#c0392b", lw=1.0, alpha=0.85, label=r"PPT entangled crescent")
    ax2.plot(xs_arc, ys_arc, color="#c0392b", lw=2.3, label=r"Separable boundary $g_{2\times 4}=0$")
    ax2.plot([1.0 / 6.0, 0.25, 1.0 / 3.0], [0.75, 0.75, 2.0 / 3.0], color="#1b4f72", lw=1.6, label=r"PPT boundary $\partial\mathcal{P}$")

    # n=2 certificate points
    ent_x = [841 / 2643, 25 / 99, 49 / 267]
    ent_y = [900001 / 1321500, 36001 / 49500, 266667 / 356000]
    sep_x = [1 / 3, 49 / 162, 121 / 603]
    sep_y = [2 / 3, 25 / 36, 50 / 67]
    ax2.scatter(ent_x, ent_y, color="#922b21", marker="^", s=45, zorder=7, label=r"$n=2$ cert. PPT states ($\rho_1,\rho_2,\rho_3$)")
    ax2.scatter(sep_x, sep_y, color="#1e8449", marker="o", s=38, zorder=7, edgecolor="black", lw=0.6, label=r"$n=2$ cert. curve product states")

    ax2.set_xlim(0.155, 0.345)
    ax2.set_ylim(0.658, 0.760)
    ax2.set_xlabel(r"$x = \mathrm{Tr}(P_E \rho)$")
    ax2.set_ylabel(r"$y = \mathrm{Tr}(P_{T_2} \rho)$")
    ax2.set_title(r"(b) Zoom on $\tilde{\mathcal{P}}_{2\times 4}\cap\Pi_{2O}$ and $n=2$ certificate")
    ax2.legend(loc="lower left", frameon=True, framealpha=0.94)
    ax2.grid(True, alpha=0.25)

    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig1_2x4_slice.pdf", bbox_inches="tight")
    plt.close(fig)
    print("Saved paper/fig1_2x4_slice.pdf")


def make_fig2_3x3() -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.3), gridspec_kw={"width_ratios": [1.15, 1.0]})

    # PPT region in Pi_{3x3}: x >= 0, y >= 0, x+y <= 1, x <= 1/3, and 3x^2 - 6xy + 6x - 6y^2 + 6y - 1 >= 0
    # Boundary ellipse 6y^2 + 6(x-1)y - (3x^2 + 6x - 1) = 0 => y = (1-x)/2 +- sqrt(9x^2+6x+1 - 6)/...
    # Exact: y = (3(1-x) +- sqrt(9(1-x)^2 + 6(3x^2+6x-1))) / 6 = (3(1-x) +- sqrt(27x^2+18x+3)) / 6
    xs_pt = np.linspace(0.0, 1.0 / 3.0, 400)
    y_hi, y_lo = [], []
    for xv in xs_pt:
        x = mp.mpf(str(xv))
        disc = 27 * x * x + 18 * x + 3
        yp = (3 * (1 - x) + mp.sqrt(disc)) / 6
        ym = (3 * (1 - x) - mp.sqrt(disc)) / 6
        y_hi.append(float(min(yp, 1 - x)))
        y_lo.append(float(max(ym, mp.mpf(0))))

    # Full parabola g_{3x3}(x,y) = (5x + 4y - 3)^2 - 4x = 0 -> (x(s), y(s)) = (s^2, 3/4 + s/2 - 5s^2/4)
    ss_full = [mp.mpf(k) / 200 for k in range(-120, 121)]
    xp_full = [float(s * s) for s in ss_full]
    yp_full = [float(mp.mpf(3) / 4 + s / 2 - mp.mpf(5) / 4 * s * s) for s in ss_full]

    # Certified SOS open arc s in [1/4, 27/100]
    ss_cert = [mp.mpf("0.25") + mp.mpf("0.02") * k / 100 for k in range(101)]
    xp_cert = [float(s * s) for s in ss_cert]
    yp_cert = [float(mp.mpf(3) / 4 + s / 2 - mp.mpf(5) / 4 * s * s) for s in ss_cert]

    # Full PPT-boundary-to-(1/9,7/9) parabola arc s in [2/sqrt(3)-1, 1/3]
    s_min = 2 / mp.sqrt(3) - 1
    ss_arc = [s_min + (mp.mpf(1) / 3 - s_min) * k / 150 for k in range(151)]
    xp_arc = [float(s * s) for s in ss_arc]
    yp_arc = [float(mp.mpf(3) / 4 + s / 2 - mp.mpf(5) / 4 * s * s) for s in ss_arc]

    # Explicit separable quadrilateral conv(Q1, Q2, Q3, Q4)
    quad_pts = np.array([
        [0.0, 1.0 / 3.0],
        [0.25, 3.0 / 16.0],
        [1.0 / 3.0, 2.0 / 3.0],
        [0.0, 0.75],
    ])

    # Left panel: full Pi_{3x3}
    ax1.fill_between(xs_pt, y_lo, y_hi, color="#e8f1fa", edgecolor="#1b4f72", lw=1.5, label=r"PPT region $\mathcal{P}_{3\times 3}\cap\Pi_{3\times 3}$")
    ax1.add_patch(Polygon(quad_pts, closed=True, facecolor="#d4efdf", edgecolor="#1e8449", lw=1.1, ls="--", alpha=0.85, label=r"Product hull $\mathrm{conv}(Q_1,\dots,Q_4)\subset\mathcal{S}$"))

    # Shade certified PPT entangled wedge above s in [1/4, 27/100] up to PPT boundary
    y_pt_above_cert = []
    for xv in xp_cert:
        x = mp.mpf(str(xv))
        y_pt_above_cert.append(float((3 * (1 - x) + mp.sqrt(27 * x * x + 18 * x + 3)) / 6))
    ax1.fill_between(xp_cert, yp_cert, y_pt_above_cert, color="#f5b7b1", alpha=0.95, label=r"SOS-certified PPT entangled region")

    ax1.plot(xp_full, yp_full, color="#7d3c98", lw=1.3, ls=":", label=r"Irreducible parabola $g_{3\times 3}(x,y)=0$")
    ax1.plot(xp_arc, yp_arc, color="#e67e22", lw=1.6, alpha=0.75, label=r"Parabola arc $s\in(s_{\min},\frac{1}{3})$")
    ax1.plot(xp_cert, yp_cert, color="#c0392b", lw=2.6, label=r"Exact 5-term SOS arc $s\in[\frac{1}{4},\frac{27}{100}]$")

    # Smooth interior crossing point mu = I_9/9 = (1/9, 4/9)
    ax1.scatter([1.0 / 9.0], [4.0 / 9.0], color="#117864", s=55, zorder=6, edgecolor="black", lw=0.8)
    ax1.annotate(r"$\mu = I_9/9 = (\frac{1}{9},\frac{4}{9})\in\mathrm{int}(\mathcal{S})$",
                 xy=(1.0 / 9.0, 4.0 / 9.0), xytext=(0.135, 0.36),
                 arrowprops=dict(arrowstyle="->", color="#117864", lw=1.0),
                 fontsize=8.5, color="#0e6251", fontweight="bold")
    ax1.set_xlim(-0.02, 0.37)
    ax1.set_ylim(0.10, 0.90)
    ax1.set_xlabel(r"$x = \mathrm{Tr}(R_0 \rho)$")
    ax1.set_ylabel(r"$y = \mathrm{Tr}(R_1 \rho)$")
    ax1.set_title(r"(a) Full $G_{3\times 3}$-invariant slice $\Pi_{3\times 3}$ in $\mathbb{C}^3\otimes\mathbb{C}^3$")
    ax1.legend(loc="lower right", frameon=True, framealpha=0.94, fontsize=7.6)
    ax1.grid(True, alpha=0.25)

    # Right panel: zoom on the certified SOS open arc s in [1/4, 27/100] and strict PPT gap
    xs_z = np.linspace(0.055, 0.082, 200)
    y_pt_z = [float((3 * (1 - mp.mpf(str(xv))) + mp.sqrt(27 * mp.mpf(str(xv)) ** 2 + 18 * mp.mpf(str(xv)) + 3)) / 6) for xv in xs_z]
    ax2.plot(xs_z, y_pt_z, color="#1b4f72", lw=1.8, label=r"Upper PPT boundary $\partial\mathcal{P}_{3\times 3}$")
    ax2.fill_between(xp_cert, yp_cert, y_pt_above_cert, color="#f5b7b1", alpha=0.9, label=r"Certified PPT entangled strip")
    ax2.plot(xp_arc, yp_arc, color="#7d3c98", lw=1.2, ls=":")
    ax2.plot(xp_cert, yp_cert, color="#c0392b", lw=2.8, label=r"Exact 5-term SOS arc $s\in[\frac{1}{4},\frac{27}{100}]$")
    ax2.scatter([xp_cert[0], xp_cert[-1]], [yp_cert[0], yp_cert[-1]], color="#c0392b", s=38, zorder=7)
    ax2.annotate(r"$s=\frac{1}{4}$", xy=(xp_cert[0], yp_cert[0]), xytext=(0.058, 0.793),
                 arrowprops=dict(arrowstyle="->", color="#922b21", lw=0.9), fontsize=8.5, color="#922b21")
    ax2.annotate(r"$s=\frac{27}{100}$", xy=(xp_cert[-1], yp_cert[-1]), xytext=(0.0745, 0.791),
                 arrowprops=dict(arrowstyle="->", color="#922b21", lw=0.9), fontsize=8.5, color="#922b21")
    ax2.set_xlim(0.056, 0.081)
    ax2.set_ylim(0.788, 0.818)
    ax2.set_xlabel(r"$x = \mathrm{Tr}(R_0 \rho)$")
    ax2.set_ylabel(r"$y = \mathrm{Tr}(R_1 \rho)$")
    ax2.set_title(r"(b) Zoom on SOS-certified boundary arc $s\in[\frac{1}{4},\frac{27}{100}]$")
    ax2.legend(loc="lower right", frameon=True, framealpha=0.94, fontsize=8.0)
    ax2.grid(True, alpha=0.25)

    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig2_3x3_slice.pdf", bbox_inches="tight")
    plt.close(fig)
    print("Saved paper/fig2_3x3_slice.pdf")


if __name__ == "__main__":
    make_fig1_2x4()
    make_fig2_3x3()
