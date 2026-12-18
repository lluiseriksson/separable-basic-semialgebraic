# Basic Semialgebraic Dichotomy for Bipartite Separability and Resolution of the Mallick and Ghosh Conjectures

Author: **Lluis Eriksson**

This repository contains the paper (`paper/main.tex`, `paper/main.pdf`), publication figures (`figures/make_figures.py`), and four complementary verification layers for the complete all-dimension resolution of the basic-semialgebraic classification of bipartite separable states, Conjectures 4 and 5 of Chen and Djokovic (*J. Math. Phys.* **54**, 022201 (2013); `arXiv:1206.3775`), and Conjectures I, II, and III of Mallick and Ghosh (*Phys. Rev. A* **96**, 052323 (2017); `arXiv:1506.03985`).

## Main Results

1. **Exact Basic-Semialgebraic Dichotomy (Theorem 1):** For integers $d_A, d_B \ge 2$, the set of bipartite separable states $\mathcal{S}_{d_A, d_B}$ is a basic closed semialgebraic set in $\mathrm{Herm}_1(\mathbb{C}^{d_A}\otimes\mathbb{C}^{d_B})$ if and only if $d_A d_B \le 6$, refuting Conjectures 4 and 5 of Chen and Djokovic (2013) in every bipartite dimension $d_A d_B > 6$.
2. **Resolution of Mallick and Ghosh Conjectures I and II (Theorem 2):** For every $d_A, d_B \ge 2$ with $d_A d_B > 6$, every $K \ge 1$, and every finite copy tuple $(n_1,\dots,n_K)$, no fixed finite family of multi-copy Hermitian entanglement witnesses (and hence no fixed finite family of multi-copy MDI-EW operators) detects all PPT entangled states.
3. **Resolution of Conjecture III, Two-State Impossibility, and Exact Sharpness (Theorem 3):**
   - For all $d_A, d_B \ge 2$ with $d_A d_B > 6$ and all $n \in \mathbb{N}$, $\mathcal{S}'^{(n)}_{AB} \cap \tilde{\mathcal{P}}'^{(n)}_{AB} \neq \emptyset$.
   - The two-state convex-combination equation (Eq. (21) of `arXiv:1506.03985`) is false for every $n \ge 2$ and every bipartite dimension ($k_{\min}(n) \ge 3$ whenever $d_A d_B > 6$).
   - Exact sharpness $k_{\min}(2) = 3$ holds for $d_A \ge 2, d_B \ge 4$ (and $d_A \ge 4, d_B \ge 2$) via an explicit rational-coordinate, rational-weight three-state certificate (with computational-basis entries in $\mathbb{Q}(\sqrt{3})$) in the octahedral-invariant slice $\Pi_{2O}$.
4. **Universal Two-Copy Local-Unitary Twirl Separability (Theorem 4):** By Schur and Weyl duality, $\Phi_2(\rho) \in \mathcal{S}_{A_2 B_2}$ for every bipartite state $\rho$ and every $d_A, d_B \ge 2$, explaining why Conjecture III depends for $n \ge 2$ on restricting to the proper tensor-power convex hull $\mathcal{S}'^{(n)}_{AB} \subsetneq \mathcal{S}_{A_n B_n}$.

## Verification Layers

Each layer has a distinct, explicitly scoped role (see Tables 1 and 2 of `paper/main.pdf`):

```bash
# 1. Exact zero-float symbolic verification (matrices, charpolys, 5-seed SOS, rational moments) + AST (0,0,0) check
python verify/verify_zero_float.py

# 2. Independent 50-digit mpmath numerical cross-checks
python verify/hp_check.py

# 3. Full test suite with adversarial negative controls
pytest -W error -v

# 4. Exact TeX parity and formatting audit
python verify/check_tex_parity.py

# 5. Pure Init-only Lean 4.36.0 formalization of 15 subsidiary algebraic/rational theorems (axioms within {propext, Quot.sound})
cd lean && lake build && lake env lean -DwarningAsError=true AuditAxioms.lean
```

## License

MIT License (see `LICENSE`).
