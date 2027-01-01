# Methods Card: Robust Methods (`AnovaRobust`, `AncovaRobust`, `AnovaRepeatedMeasuresRobust`, `CorrelationRobust`, `RegressionLinearRobust`)

> **Tier 2 Analysis Specification** — Maps JASP UI options, pure-NumPy/SciPy `WRS2` trimmed-mean / median / bootstrap ANOVA, running-interval smoother ANCOVA, repeated-measures and mixed designs, percentage-bend and Winsorized correlations, and `MASS::rlm` M/MM linear regression in `jasp-robust` onto `jasp-stats` ([Chapter 1: Foundations, Moments, Quantiles & Normality](../../../../packages/jasp-stats/docs/methods/01-foundations-moments-quantiles-normality.md), [Chapter 2: Nonparametric Tests, Correlations, Post-Hoc & Resampling](../../../../packages/jasp-stats/docs/methods/02-nonparametric-correlations-posthoc-resampling.md), [Chapter 3: Linear, GLM, LMM & Time-Series Models](../../../../packages/jasp-stats/docs/methods/03-linear-glm-lmm-timeseries.md)).

- **Analysis ID(s):** `AnovaRobust`, `AncovaRobust`, `AnovaRepeatedMeasuresRobust`, `CorrelationRobust`, `RegressionLinearRobust`
- **Source:** `python/modules/jasp-robust/src/jasp_robust/anova_ancova.py`, `rm_anova.py`, `correlation.py`, `regression.py`, `_wrs2.py`, `_rlm.py`, `_common.py`, `_plots.py`
- **Core Engines:** Pure NumPy/SciPy WRS2 engine (`_wrs2.py`), pure NumPy/SciPy IRLS M/MM-estimation engine (`_rlm.py`), `jasp_stats` (`safe_var`, `safe_std`, `safe_cov_pair`, `safe_corrcoef_pair`, `p_adjust`, `bootstrap_ci`, `build_contrast_matrix`, `build_design_matrix`, `z_ci`), `jasp_graphs` (`_plots.py`)
- **Reference R Implementation:** `jaspRobust` + `WRS2 1.1` (`t1way`, `t1waybt`, `t2way`, `t3way`, `med1way`, `med2way`, `lincon`, `mcppb20`, `akp.effect`, `rmanova`, `rmanovab`, `rmmcp`, `pairdepb`, `bwtrim`, `sppba`, `sppbb`, `sppbi`, `ancova`, `ancboot`, `pbcor`, `wincor`), `MASS 7.3` (`rlm`, `psi.huber`, `psi.bisquare`, `psi.hampel`, `summary.rlm`, `confint.default`)

---

## 1. Statistical Models, Estimators & Formulas

### 1.1 Core Robust Location, Scale & Critical Value Primitives (`_wrs2.py`)

For a finite numeric sample $x_1, \dots, x_n$ with order statistics $x_{(1)} \le \dots \le x_{(n)}$ and symmetric trimming proportion $\gamma \in [0, 0.5)$ (`tr`, default `0.2`), let $g = \lfloor \gamma n \rfloor$ and effective trimmed sample size $h = n - 2g$:

```math
\bar{x}_t = \frac{1}{h} \sum_{i = g + 1}^{n - g} x_{(i)}, \qquad w_i = \min\!\bigl(\max(x_i, x_{(g + 1)}),\, x_{(n - g)}\bigr), \tag{1.1}
```

```math
s_w^2 = \frac{1}{n - 1} \sum_{i = 1}^{n} (w_i - \bar{w})^2, \qquad \mathrm{SE}(\bar{x}_t) = \frac{s_w}{(1 - 2\gamma)\sqrt{n}}, \qquad \mathrm{MAD}(x) = 1.4826 \cdot \mathrm{median}_i \lvert x_i - \tilde{x} \rvert. \tag{1.2}
```

- **Edge cases (`trimmed_mean`, `winval`, `winvar`, `wincov`, `trimse`, `r_mad`):** `trimmed_mean` reduces to the arithmetic mean when $\gamma \le 0$ or $g = 0$ and to the sample median when $\gamma \ge 0.5$ or $2g \ge n$; `winval` fills with the constant sample median when $2g \ge n$; `winvar`, `wincov`, `trimse`, and `r_mad` return `NaN` when $n < 2$.
- **Normal Winsorized SD consistency constant (`winvar_normal_const`):** With $z = \Phi^{-1}(1 - \gamma)$,

```math
c_\gamma = \sqrt{\max\!\bigl(0,\; (1 - 2\gamma) - 2 z \phi(z) + 2\gamma z^2\bigr)}, \tag{1.3}
```

  with $c_0 = 1$ and $c_{0.5} = 0$ ($c_{0.2} \approx 0.642106$).
- **Modified one-step M-estimator (`mom_est`, `bend = 2.24`):** Returns the sample mean of all $x_i$ satisfying $\lvert x_i - \tilde{x} \rvert \le 2.24 \cdot \mathrm{MAD}(x)$ (falling back to $\tilde{x}$ when $\mathrm{MAD}(x) = 0$ or no observations pass).
- **McKean–Schrader squared median SE (`msmedse`, requires $n \ge 3$):** With $z = \Phi^{-1}(0.995)$ and 1-based index $a = \max(1, \mathrm{round}((n + 1)/2 - z\sqrt{n/4}))$,

```math
\hat{v}_{\mathrm{med}} = \left(\frac{x_{(n - a + 1)} - x_{(a)}}{2z}\right)^2, \tag{1.4}
```

  raising an error when ties yield $x_{(n - a + 1)} - x_{(a)} = 0$.
- **Studentized Maximum Modulus critical value (`smm_crit`):** For family size $C$ and degrees of freedom $\nu \ge 1$, solves

```math
\int_0^\infty \bigl(2\Phi(q y / \sqrt{\nu}) - 1\bigr)^C f_{\chi_\nu}(y)\,dy = 1 - \alpha \tag{1.5}
```

  via adaptive quadrature (`scipy.integrate.quad`) and Brent root-finding (`scipy.optimize.brentq`), reducing to $t_{1 - \alpha/2, \nu}$ for $C \le 1$ and $\Phi^{-1}((1 + (1 - \alpha)^{1/C})/2)$ when $\nu \ge 10^5$.

### 1.2 Independent-Groups Robust ANOVA, Post-Hocs & Effect Sizes (`AnovaRobust`, `anova_ancova.py`, `_wrs2.py`)

For $J \ge 2$ independent groups with sizes $n_j$, trimmed counts $h_j = n_j - 2\lfloor \gamma n_j \rfloor \ge 2$, trimmed means $\bar{x}_{t,j}$, Winsorized variances $s_{w,j}^2$, and scaled variances $d_j = (n_j - 1) s_{w,j}^2 / (h_j(h_j - 1))$:

- **One-way heteroscedastic trimmed-mean ANOVA (`t1way`):** With inverse-variance weights $w_j = 1 / d_j$, $U = \sum_{j=1}^J w_j$, and weighted grand mean $\tilde{x} = \sum_{j=1}^J w_j \bar{x}_{t,j} / U$,

```math
F_t = \frac{\frac{1}{J - 1}\sum_{j = 1}^{J} w_j (\bar{x}_{t,j} - \tilde{x})^2}{1 + \frac{2(J - 2)}{J^2 - 1} B}, \qquad B = \sum_{j = 1}^{J} \frac{(1 - w_j / U)^2}{h_j - 1}, \qquad \nu_1 = J - 1, \quad \nu_2 = \frac{J^2 - 1}{3 B}, \tag{1.6}
```

  yielding $p = 1 - F_{\nu_1, \nu_2}(F_t)$ ($\nu_2 = \infty$ if $B = 0$).
- **Explanatory measure of effect size $\hat{\xi}$ (`explanatory_effect_size`):** For equal group sizes,

```math
\hat{\xi}^2 = \mathrm{clip}\!\left(\frac{\mathrm{Var}_j(\bar{x}_{t,j})}{s_{w,\mathrm{pooled}}^2 / c_\gamma^2},\; 0,\; 1\right), \qquad \hat{\xi} = \sqrt{\hat{\xi}^2}, \tag{1.7}
```

  using `ddof = 1` across group trimmed means. When group sizes are unequal, $\hat{\xi}^2$ is averaged over `nboot = 100` without-replacement subsamples of size $n_{\min} = \min_j n_j$ from each larger group (`seed = 1`).
- **One-way percentile $t$ bootstrap (`t1waybt`):** Centers each group $z_{ij} = x_{ij} - \bar{x}_{t,j}$, draws $B$ (`bootstrapSamples`, default `599`, `seed = 1`) within-group bootstrap resamples, evaluates $F_t^{\ast(b)}$ via `_t1way_core` (dropping resamples with zero Winsorized variance), and returns $p = \frac{1}{B_{\mathrm{eff}}}\sum_b \mathbb{I}(F_t^{\ast(b)} \ge F_t)$ together with $\hat{\xi}$ and variance explained $\hat{\xi}^2$.
- **Two-way & three-way trimmed-mean ANOVA (`t2way`, `t3way`):** Orders all complete factor cells row-major into trimmed-mean vector $\hat{\mu}_t \in \mathbb{R}^M$ and diagonal variance matrix $V = \mathrm{diag}(d_1, \dots, d_M)$. Contrast matrices are Kronecker products of adjacent-difference matrices $C_m \in \mathbb{R}^{(m - 1) \times m}$ (`_contrast_mat` via `jasp_stats.build_contrast_matrix(..., "repeated")`) and row vectors $\mathbf{1}_m^{\top}$. Each effect uses the Johansen (1980) Wald test (`_johansen_q_and_p`):

```math
Q = (C\hat{\mu}_t)^{\top} (C V C^{\top})^{-1} (C\hat{\mu}_t), \qquad P = V C^{\top} (C V C^{\top})^{-1} C, \qquad A = \sum_{m = 1}^{M} \frac{P_{mm}^2}{h_m - 1}, \tag{1.8}
```

```math
c(\alpha) = \chi^2_{r, 1 - \alpha} + \frac{\chi^2_{r, 1 - \alpha}}{2r} A \left(1 + \frac{3\chi^2_{r, 1 - \alpha}}{r + 2}\right), \qquad r = \mathrm{rank}(C), \tag{1.9}
```

  inverting $c(\alpha) = Q$ via `brentq` and rounding upward onto the `0.001` grid in $[0.001, 0.999]$ to match `WRS2::t2way` and `WRS2::t3way`.
- **One-way & two-way median ANOVA (`med1way`, `med2way`):**
  - `med1way`: With $w_j = 1 / \hat{v}_{\mathrm{med}, j}$ (`msmedse`) and $\tilde{m} = \sum_j w_j \tilde{x}_j / \sum_j w_j$, computes $F_{\mathrm{med}} = \frac{1}{J - 1}\sum_{j = 1}^{J} w_j (\tilde{x}_j - \tilde{m})^2$. Simulates `niter = 1000` null statistics from standard normal samples of identical group sizes (`seed = 123`), reporting the $\alpha = 0.05$ critical value (`f_sorted[round(0.95 * niter) - 1]`) and $p = \frac{1}{1000}\sum_b \mathbb{I}(F_{\mathrm{sim}}^{(b)} \ge F_{\mathrm{med}})$.
  - `med2way`: Matches `WRS2::med2way` (Wilcox, 2012) directly using cell medians $\tilde{x}_{jk}$, counts $h_{jk}$, and squared McKean–Schrader SEs $d_{jk} = \hat{v}_{\mathrm{med},jk}$. Main effects form row/column sums $R_j = \sum_k \tilde{x}_{jk}$ ($r_j = (\sum_k d_{jk})^{-1}$, $\hat{\nu}_j = (\sum_k d_{jk})^2 / \sum_k d_{jk}^2/(h_{jk} - 1)$, $B_a = \sum_j (1 - r_j/\sum r)^2 / \hat{\nu}_j$) and Welch–James adjusted $V_a = \frac{\sum_j r_j (R_j - \hat{R})^2}{(J - 1)(1 + 2(J - 2)B_a / (J^2 - 1))}$ with $p_A = 1 - F_{J - 1,\, 9\,999\,999}(V_a)$ (and symmetrically $V_b, p_B$). The interaction uses inverse-variance weights $D_{jk} = d_{jk}^{-1}$, weighted additive fit $\tilde{\tilde{x}}_{jk} = \frac{\sum_{j'} D_{j'k}\tilde{x}_{j'k}}{\sum_{j'} D_{j'k}} + \frac{\sum_{k'} D_{jk'}\tilde{x}_{jk'}}{\sum_{k'} D_{jk'}} - \frac{\sum_{j',k'} D_{j'k'}\tilde{x}_{j'k'}}{\sum_{j',k'} D_{j'k'}}$, and $V_{ab} = \sum_{j,k} D_{jk}(\tilde{x}_{jk} - \tilde{\tilde{x}}_{jk})^2 \sim \chi^2_{(J - 1)(K - 1)}$.
- **Pairwise post-hoc comparisons (`lincon`, `mcppb20`):** Over all $C = \binom{J}{2}$ factor-level pairs $(i, j)$:
  - `lincon` (`trimmedMeans`): Computes $\hat{\psi}_{ij} = \bar{x}_{t,i} - \bar{x}_{t,j}$, $\mathrm{SE}_{ij} = \sqrt{d_i + d_j}$, Yuen–Welch degrees of freedom

```math
\nu_{ij} = \frac{(r_1 + r_2)^2}{\frac{r_1^2}{h_i - 1} + \frac{r_2^2}{h_j - 1}}, \qquad r_k = \frac{d_k}{\max(d_i, d_j)}, \tag{1.10}
```

    raw two-sided $p_{ij} = 2(1 - F_{t_{\nu_{ij}}}(\lvert \hat{\psi}_{ij} \rvert / \mathrm{SE}_{ij}))$, simultaneous SMM confidence intervals $\hat{\psi}_{ij} \pm q_{\mathrm{SMM}}(\alpha, C, \nu_{ij})\mathrm{SE}_{ij}$, and `jasp_stats.p_adjust` corrections (Hochberg, Bonferroni, Holm).
  - `mcppb20` (`trimmedMeansBootstrap`): Resamples each group $B$ times (`seed = 1`), forms bootstrap trimmed-mean differences $\hat{\psi}_{ij}^{\ast(b)}$, sets $p^{\ast} = \hat{P}(\hat{\psi}_{ij}^{\ast} < 0) + \frac{1}{2}\hat{P}(\hat{\psi}_{ij}^{\ast} = 0)$ and $p_{ij} = 2\min(p^{\ast}, 1 - p^{\ast})$, and builds simultaneous percentile CIs using the `WRS2::mcppb20` critical $\alpha$ table for $\alpha = 0.05$ and $C \le 10$ (otherwise $\alpha / C$). In `anova_ancova.py`, this bootstrap $p$ value is displayed directly across each requested adjustment column.
- **Pairwise Algina–Keselman–Penfield robust standardized mean difference (`akp_effect`):** For one-way designs (`effectSizeTable = True`), computes the heteroscedastic (`eqvar = False`) standardized difference for every pair $(l_1, l_2)$:

```math
\hat{\delta}_{\mathrm{AKP}} = c_\gamma \frac{\bar{x}_{t,1} - \bar{x}_{t,2}}{s_{w,1}}, \tag{1.11}
```

  with 95% percentile bootstrap CI via `jasp_stats.bootstrap_ci(..., n_boot=200, method="percentile", paired=False, seed=1)` (reported in the table column labeled $\xi$).

### 1.3 Running-Interval Smoother Robust ANCOVA (`AncovaRobust`, `anova_ancova.py`, `_wrs2.py`)

When `covariates` is non-empty, `AncovaRobust` compares two independent groups ($g \in \lbrace 1, 2 \rbrace$) across a numeric covariate $x$ without assuming linearity or homoscedasticity (when `covariates` is empty, it delegates directly to `_run_anova_impl`):

- **Local neighborhoods & 5 covariate design points (`_near_mask`, `_select_ancova_eval_pts`):** For group $g$ and point $x_0$, observations are nearby if $\lvert x_{gi} - x_0 \rvert \le f_r \cdot s_g$ with $f_r = 1.0$ and $s_g = \mathrm{MAD}(x_g)$ (falling back to sample SD if $\mathrm{MAD} = 0$, or $10^{-12}$). Sorting $x_1$ and collecting all indices where both groups have $\ge 12$ nearby observations (`min_n = 12`), let $i_1$ and $i_5$ be the first and last valid 1-based indices; the five evaluation points are $x_{1,(i_1)}, x_{1,(i_2)}, x_{1,(i_3)}, x_{1,(i_4)}, x_{1,(i_5)}$ where $i_3 = \lfloor (i_1 + i_5)/2 \rfloor$, $i_2 = \lfloor (i_1 + i_3)/2 \rfloor$, and $i_4 = \lfloor (i_3 + i_5)/2 \rfloor$.
- **Analytic trimmed-mean ANCOVA (`ancova`):** At each design point $x_k$ ($k = 1, \dots, 5$), applies Yuen's two-sample trimmed-mean test (`_yuen_two_sample`) to the local response subsets $(y_{1,\mathcal{N}_1(x_k)}, y_{2,\mathcal{N}_2(x_k)})$, reporting $\Delta_k = \bar{y}_{t,1}(x_k) - \bar{y}_{t,2}(x_k)$, $\mathrm{SE}_k = \sqrt{d_{1k} + d_{2k}}$, $\lvert t_k \rvert$, two-sided $p_k$ on Yuen–Welch $\nu_k$, and simultaneous 95% SMM intervals $\Delta_k \pm q_{\mathrm{SMM}}(0.05, 5, \nu_k)\mathrm{SE}_k$.
- **Bootstrap ANCOVA (`ancboot`):** Centers local responses by their local trimmed means, resamples local pairs $B$ times (`seed = 1`) to obtain $\lvert t_k^{\ast(b)} \rvert$, takes $q_{0.95}$ as the 95th percentile of $\max_{k = 1, \dots, 5} \lvert t_k^{\ast(b)} \rvert$, forms simultaneous CIs $\Delta_k \pm q_{0.95}\mathrm{SE}_k$, reports signed $t_k$ and $p_k = \frac{1}{B}\sum_b \mathbb{I}(\lvert t_k^{\ast(b)} \rvert \ge \lvert t_k \rvert)$, and leaves the `SE` column blank (`None`, matching `WRS2::ancboot`).

### 1.4 Robust Repeated-Measures & Mixed ANOVA (`AnovaRepeatedMeasuresRobust`, `rm_anova.py`, `_wrs2.py`)

Given complete wide subject matrix $X \in \mathbb{R}^{n \times K}$ ($K \ge 2$ within-subject levels, $n \ge 3$ subjects) and optional between-subject factor with $J \ge 2$ groups:

- **One-way within-subjects trimmed-mean ANOVA (`rmanova`):** Let $W \in \mathbb{R}^{n \times K}$ be the column-wise $\gamma$ Winsorized matrix, $h = n - 2\lfloor \gamma n \rfloor \ge 2$, $\bar{x}_{t,k}$ the column trimmed means, $\bar{x}_t = \frac{1}{K}\sum_k \bar{x}_{t,k}$, and $Q_e = \sum_{i = 1}^{n} \sum_{k = 1}^{K} (W_{ik} - \bar{W}_{i\cdot} - \bar{W}_{\cdot k} + \bar{W}_{\cdot\cdot})^2$:

```math
F_t = \frac{h(h - 1)\sum_{k = 1}^{K} (\bar{x}_{t,k} - \bar{x}_t)^2}{Q_e}, \qquad \nu_1 = (K - 1)\hat{\varepsilon}_{\mathrm{HF}}, \qquad \nu_2 = (h - 1)\nu_1, \tag{1.12}
```

  where $\tilde{V}$ is the doubly centered sample covariance of $W$, $\hat{\varepsilon}_{\mathrm{GG}} = (\mathrm{tr}(\tilde{V}))^2 / ((K - 1)\sum_{a,b}\tilde{V}_{ab}^2)$, and Huynh–Feldt $\hat{\varepsilon}_{\mathrm{HF}} = \mathrm{clip}((n(K - 1)\hat{\varepsilon}_{\mathrm{GG}} - 2)/((K - 1)(n - 1 - (K - 1)\hat{\varepsilon}_{\mathrm{GG}})), 1/(K - 1), 1)$, giving $p = 1 - F_{\nu_1, \nu_2}(F_t)$.
- **One-way within-subjects bootstrap (`rmanovab`):** Centers each column by its trimmed mean, resamples whole subject rows $B$ times (`seed = 1`), recomputes $F_t^{\ast(b)}$ via `rmanova`, and reports $F_t$ with the $\alpha = 0.05$ bootstrap critical value (`p_value = None`; critical value displayed in a table footnote).
- **Mixed between-by-within trimmed-mean ANOVA (`bwtrim`):** For each between-subject group $j \in \lbrace 1, \dots, J \rbrace$, computes trimmed-mean vector $\hat{\mu}_{t,j} \in \mathbb{R}^K$ and scaled Winsorized covariance block $V_j = \frac{n_j - 1}{h_j(h_j - 1)}\mathrm{Cov}(W_j)$, assembles $V = \mathrm{blkdiag}(V_1, \dots, V_J)$, and evaluates Kronecker contrasts $C_A$, $C_B$, $C_{AB}$:

```math
Q = (C\hat{\mu}_t)^{\top} (C V C^{\top})^{-1} (C\hat{\mu}_t), \qquad M = V C^{\top} (C V C^{\top})^{-1} C, \qquad A = \frac{1}{2}\sum_{j = 1}^{J} \frac{\mathrm{tr}(M_j^2) + \mathrm{tr}(M_j)^2}{h_j - 1}, \tag{1.13}
```

```math
F = \frac{Q}{r + 2A - \frac{6A}{r + 2}}, \qquad \nu_1 = r, \qquad \nu_2 = \frac{r(r + 2)}{3A}, \tag{1.14}
```

  where $M_j$ is the $j$th $K \times K$ diagonal block of $M$ and $r = \mathrm{rank}(C)$.
- **Mixed between-by-within bootstrap (`sppba_sppbb_sppbi`):** Uses the modified one-step M-estimator (`mom_est`, `bend = 2.24`) across $B$ group-stratified subject row resamples (`seed = 1`) on pairwise between contrasts $\psi_A$ (differences of within-averaged group MOMs), pooled within-subject difference MOMs $\psi_B$, and interaction contrasts $\psi_{AB}$ (between-group differences of within-subject difference MOMs). Multivariate bootstrap $p$ values (`_multivariate_bootstrap_pvalue`) use $2\min(p^{\ast}, 1 - p^{\ast})$ when contrast dimension $d = 1$ and Mahalanobis depth $p = \frac{1}{B}\sum_b \mathbb{I}(D^2(\psi^{\ast(b)}, \bar{\psi}^{\ast}) \ge D^2(0, \bar{\psi}^{\ast}))$ with regularized covariance $\hat{\Sigma}_{\psi^{\ast}} + 10^{-12} I_d$ and pseudoinverse when $d > 1$. The displayed test statistic is the first contrast estimate (`obs[0]`).
- **Within-subjects post-hoc comparisons (`rmmcp`, `pairdepb`):** Over all $C = \binom{K}{2}$ within-level pairs $(i, j)$ on subject difference vectors $d_{s,ij} = x_{si} - x_{sj}$:
  - `rmmcp` (`trimmedMeans`): Reports $\hat{\psi}_{ij} = \bar{d}_{t,ij}$, $\mathrm{SE}_{ij} = \mathrm{trimse}(d_{ij})$, raw two-sided $p_{ij}$ from $t_{h - 1}$, Bonferroni simultaneous intervals $\hat{\psi}_{ij} \pm t_{1 - \alpha/(2C), h - 1}\mathrm{SE}_{ij}$, and `jasp_stats.p_adjust` columns.
  - `pairdepb` (`trimmedMeansBootstrap`): Resamples centered subject difference rows $B$ times (`seed = 1`), forms simultaneous max $t$ critical value $q_{1 - \alpha}$ from $\max_c \lvert t_{bc}^{\ast} \rvert$ for CIs $\hat{\psi}_c \pm q_{1 - \alpha}\mathrm{SE}_c$, computes raw $p_c = \frac{1}{B}\sum_b \mathbb{I}(\lvert t_{bc}^{\ast} \rvert \ge \lvert t_{\mathrm{obs}, c} \rvert)$, and applies `jasp_stats.p_adjust` for requested correction columns.

### 1.5 Robust Correlations (`CorrelationRobust`, `correlation.py`, `_wrs2.py`)

For each complete variable pair $(x, y)$ of length $n \ge 3$ with parameter $\beta = \gamma = \mathrm{trimProportion}$ (default `0.2`):

- **Percentage-bend correlation (`pbcor`, default):** Sets $m = \max(1, \min(n, \lfloor (1 - \beta) n \rfloor))$ and bending scale $\hat{\omega}_x$ equal to the $m$th order statistic of $\lvert x_i - \tilde{x} \rvert$. With $i_1 = \sum \mathbb{I}((x_i - \tilde{x})/\hat{\omega}_x < -1)$, $i_2 = \sum \mathbb{I}((x_i - \tilde{x})/\hat{\omega}_x > 1)$, one-step location $\hat{\theta}_{\mathrm{pb}, x} = (\hat{\omega}_x(i_2 - i_1) + \sum_{\lvert \psi_i \rvert \le 1} x_i)/(n - i_1 - i_2)$, and bent scores $a_i = \mathrm{clip}((x_i - \hat{\theta}_{\mathrm{pb}, x})/\hat{\omega}_x, -1, 1)$ (analogously $b_i$ for $y$):

```math
r_{\mathrm{pb}} = \frac{\sum_{i = 1}^{n} a_i b_i}{\sqrt{\sum_{i = 1}^{n} a_i^2 \sum_{i = 1}^{n} b_i^2}}, \qquad t = r_{\mathrm{pb}}\sqrt{\frac{n - 2}{1 - r_{\mathrm{pb}}^2}}, \qquad \nu = n - 2. \tag{1.15}
```

- **Winsorized correlation (`wincor`):** Winsorizes $x$ and $y$ independently at proportion $\gamma$ ($h = n - 2\lfloor \gamma n \rfloor \ge 3$) and computes

```math
r_w = \mathrm{cor}(w_x, w_y), \qquad t = r_w \sqrt{\frac{n - 2}{1 - r_w^2}}, \qquad \nu = h - 2. \tag{1.16}
```

- **Directional alternatives (`correlation.py`):** Evaluates $p = 2(1 - F_{t_\nu}(\lvert t \rvert))$ (`"twoSided"`), $p = 1 - F_{t_\nu}(t)$ (`"greater"`), or $p = F_{t_\nu}(t)$ (`"less"`), clamping $r \in [-1, 1]$ and handling $\lvert r \rvert = 1$ with $t = \pm \infty$.

### 1.6 Robust Linear Regression (`RegressionLinearRobust`, `regression.py`, `_rlm.py`)

Fits $y = X\beta + \varepsilon$ where $X \in \mathbb{R}^{n \times p}$ is constructed with `jasp_stats.build_design_matrix(..., contrast="treatment", intercept=True)` and column-norm scaled during optimization (`fit_rlm`):

- **IRLS M-estimation (`estimationMethod = "huber"` or `"bisquare"`):** Initializes at OLS $\hat{\beta}^{(0)}$ (`np.linalg.lstsq`) and runs up to `maxit = 20` iterations until $\sqrt{\sum (\Delta r_i)^2 / \max(\sum r_i^2, 10^{-20})} \le 10^{-4}$. At each step, updates scale $\hat{s} = \mathrm{median}_i(\lvert r_i \rvert) / 0.6745$, evaluates IRLS weights $w_i = \psi(u_i)/u_i$ at $u_i = r_i / \hat{s}$, and solves weighted least squares $(X^{\top} W X)\hat{\beta} = X^{\top} W y$:

```math
w_{\mathrm{Huber}}(u) = \min\!\left(1,\, \frac{k}{\lvert u \rvert}\right), \quad k = 1.345; \qquad w_{\mathrm{Bisquare}}(u) = \left(1 - \left(\frac{u}{c}\right)^2\right)^2 \mathbb{I}(\lvert u \rvert < c), \quad c = 4.685, \tag{1.17}
```

  with derivatives $\psi'_{\mathrm{Huber}}(u) = \mathbb{I}(\lvert u \rvert \le k)$ and $\psi'_{\mathrm{Bisquare}}(u) = (1 - (u/c)^2)(1 - 5(u/c)^2)\mathbb{I}(\lvert u \rvert < c)$. (`_rlm.py` also defines three-part redescending `psi_hampel` with $a = 2, b = 4, c = 8$.)
- **MM-estimation (`estimationMethod = "mm"`):** Computes a high-breakdown Tukey S-estimator (`_s_estimator_init`, $k_0 = 1.548$, target $E[\rho(Z)] = 0.5$) by searching all $\binom{n}{p}$ exact subsets of size $p$ when $p \le 3$ and $\binom{n}{p} < 5000$ or $\min(500p, 3000)$ random subsets of size $p$ (`seed = 1`) otherwise, followed by 30 bisquare refinement steps; then runs bisquare IRLS ($c = 4.685$) with the S-scale $\hat{s}$ held fixed.
- **Asymptotic covariance & Wald inference (`MASS:::summary.rlm`, `XtX` method):**

```math
s_{\mathrm{resid}}^2 = \frac{1}{n - p}\sum_{i = 1}^{n} (r_i w_i)^2, \qquad \kappa = 1 + \frac{p\,\widehat{\mathrm{Var}}(\psi'(u))}{n\,\overline{\psi'}(u)^2}, \qquad \hat{\sigma}_{\mathrm{asym}} = \frac{\sqrt{s_{\mathrm{resid}}^2}\,\kappa}{\overline{\psi'}(u)}, \tag{1.18}
```

  yielding $\mathrm{SE}(\hat{\beta}_j) = \hat{\sigma}_{\mathrm{asym}} \lVert R^{-1}_{j,\cdot} \rVert_2$ from $X = Q R$ (pseudoinverse fallback if singular), Wald $t_j = \hat{\beta}_j / \mathrm{SE}(\hat{\beta}_j)$, two-sided normal $p_j = 2(1 - \Phi(\lvert t_j \rvert))$, and normal CIs $\hat{\beta}_j \pm z_{1 - \alpha/2}\mathrm{SE}(\hat{\beta}_j)$ via `jasp_stats.z_ci`.

---

## 2. QML Option Mapping & Defaults

All trimming options use `QmlTrim` (`normalize_trim`): values in $(1, 50]$ are divided by `100` (converting percentages to proportions), invalid values fall back to `0.2`, and proportions are clamped to $[0, 0.4999]$.

### 2.1 `AnovaRobust` & `AncovaRobust` (`anova_ancova.py`)

| QML Option | Python Field | Default | Effect / Mapping |
|---|---|---|---|
| `dependent` | `dependent` | `""` | Numeric outcome column |
| `fixedFactors` | `fixed_factors` | `[]` | Grouping factors (`min_levels=2`; `AncovaRobust` adds `max_levels=2`) |
| `covariates` | `covariates` | `[]` | `AncovaRobust` only (`min_numeric_levels=2`); empty delegates to `AnovaRobust` |
| `robustMethod` | `robust_method` | `"trimmedMeans"` | `"trimmedMeans"`, `"trimmedMeansBootstrap"`, or `"medians"` |
| `trimProportion` | `trim_proportion` | `0.2` | Symmetric trimming proportion $\gamma$ |
| `bootstrapSamples` | `bootstrap_samples` | `599` | Number of resamples for `t1waybt`, `mcppb20`, `ancboot` |
| `descriptivesTable` | `descriptives_table` | `False` | Emit cell-level robust descriptives table |
| `effectSizeTable` | `effect_size_table` | `False` | `AnovaRobust` only: pairwise AKP effect sizes (1-way only) |
| `postHocTerms` | `post_hoc_terms` | `[]` | `AnovaRobust` only: factor terms for `lincon` / `mcppb20` |
| `postHocCorrectionHochberg` / `Bonferroni` / `Holm` | `post_hoc_correction_*` | `True` / `False` / `False` | Multiple-comparison adjustment columns (`jasp_stats.p_adjust`) |
| `postHocCi` / `postHocCiLevel` | `post_hoc_ci` / `post_hoc_ci_level` | `False` / `0.95` | Simultaneous post-hoc CI toggle and confidence level |
| `postHocSignificanceFlag` | `post_hoc_significance_flag` | `False` | Append significance star column (`*`, `**`, `***`) |
| `descriptivePlotHorizontalAxis` / `SeparateLines` / `SeparatePlot` | `descriptive_plot_*` | `""` / `""` / `""` | Interval plot (factor axis) or ANCOVA scatter (covariate axis) |
| `descriptivePlotErrorBar` / `Type` / `CiLevel` | `descriptive_plot_*` | `True` / `"ci"` / `0.95` | Error bar toggle, `"ci"` or `"se"`, and CI level |
| `normalizeErrorBarsDescriptives` | `normalize_error_bars_descriptives` | `True` | Accepted in base options (active in RM within-subject plots) |
| `rainCloudHorizontalAxis` / `SeparatePlots` / `HorizontalDisplay` / `YAxisLabel` | `rain_cloud_*` | `""` / `""` / `False` / `""` | Raincloud plot configuration |

### 2.2 `AnovaRepeatedMeasuresRobust` (`rm_anova.py`)

| QML Option | Python Field | Default | Effect / Mapping |
|---|---|---|---|
| `repeatedMeasuresFactors` / `Cells` | `repeated_measures_factors` / `cells` | `[]` / `[]` | Single within-subject factor (`>= 2` levels) and wide cell columns |
| `betweenSubjectFactors` | `between_subject_factors` | `[]` | Optional single between-subject factor (`min_levels=2`) |
| `robustMethod` | `robust_method` | `"trimmedMeans"` | `"trimmedMeans"` (`rmanova`/`bwtrim`) or `"trimmedMeansBootstrap"` (`rmanovab`/`sppba/b/i`) |
| `trimProportion` / `bootstrapSamples` | `trim_proportion` / `bootstrap_samples` | `0.2` / `599` | Trimming proportion and bootstrap sample count |
| `descriptivesTable` | `descriptives_table` | `False` | Cell-level robust descriptives table |
| `postHocTerms` / `Correction*` / `Ci` / `CiLevel` / `SignificanceFlag` | `post_hoc_*` | `[]`, Hochberg `True`, CI `False`/`0.95`, flag `False` | Within-subject `rmmcp` / `pairdepb` comparisons (CIs always displayed in RM post-hoc table) |
| `descriptivePlot*` / `normalizeErrorBarsDescriptives` | `descriptive_plot_*` / `normalize_*` | `""`, error bar `True`, `"ci"`, `0.95`, normalize `True` | Descriptives interval plots with optional Cousineau–Morey normalization |
| `rainCloud*` | `rain_cloud_*` | `""`, `""`, `False`, `""` | Raincloud plots over melted long data |

### 2.3 `CorrelationRobust` & `RegressionLinearRobust` (`correlation.py`, `regression.py`)

| Analysis | QML Option | Default | Effect / Mapping |
|---|---|---|---|
| `CorrelationRobust` | `variables` | `[]` | Numeric columns (`>= 2` required) |
| `CorrelationRobust` | `correlationMethod` | `"percentageBend"` | `"percentageBend"` (`pbcor`) or `"winsorized"` (`wincor`) |
| `CorrelationRobust` | `trimProportion` | `0.2` | Bending constant $\beta$ or Winsorizing proportion $\gamma$ |
| `CorrelationRobust` | `alternative` | `"twoSided"` | `"twoSided"`, `"greater"`, or `"less"` |
| `CorrelationRobust` | `sampleSize` / `significanceFlagged` / `descriptivesTable` / `scatterPlot` | `False` (all) | Extra pairwise `n` column, stars, variable descriptives, and scatter plots |
| `RegressionLinearRobust` | `dependent` / `covariates` / `factors` | `""` / `[]` / `[]` | Outcome, numeric predictors, and categorical factors (`min_levels=2`) |
| `RegressionLinearRobust` | `estimationMethod` | `"huber"` | `"huber"`, `"bisquare"`, or `"mm"` |
| `RegressionLinearRobust` | `coefficientEstimate` / `coefficientCi` / `coefficientCiLevel` | `True` / `False` / `0.95` | Main coefficient table toggle and Wald normal CI columns |
| `RegressionLinearRobust` | `descriptivesTable` / `descriptivesTrimProportion` | `False` / `0.2` | Robust descriptives for dependent and numeric covariates |
| `RegressionLinearRobust` | `residualVsFittedPlot` / `residualQqPlot` / `weightsPlot` | `False` (all) | Diagnostic Vega-Lite plots |

---

## 3. Data Preprocessing, Factor Ordering, Guardrails & Caching

- **Missing values & infinities:** `AnovaRobust`, `AncovaRobust`, `AnovaRepeatedMeasuresRobust`, and `RegressionLinearRobust` apply listwise complete-case deletion over the active model columns (`_extract_complete_df`, `_extract_rm_matrix`, `regression.py`). `CorrelationRobust` uses pairwise complete-case deletion inside each variable pair (`_step_corr_pair`) and univariate finite filtering for variable descriptives (`_step_corr_var_desc`). All five analyses explicitly reject `±Inf` via `has_infinity`.
- **Factor level ordering & D11 decoding:** Categorical factor levels are extracted once via `jasp.factor_levels(series, observed_only=True)` before filtering and filtered in-order after complete-case deletion (never alphabetically sorted). Column display names are decoded via `build_display_map` / `display_of` and node IDs are sanitized with `jasp.safe_slug_id`. Descriptives tables iterate factor combinations with the first factor varying fastest inside subsequent factors (matching R `interaction(f1, f2)`). Regression factors use treatment coding against the first canonical level via `jasp_stats.build_design_matrix(..., contrast="treatment", intercept=True)`.
- **Validation guardrails:**
  - `AnovaRobust`: Supports at most 3 factors for `trimmedMeans`, at most 2 for `medians`, and 1 for `trimmedMeansBootstrap`; requires complete non-empty cells in multi-way designs, $h_j \ge 2$ after trimming, positive Winsorized variance, and $n_j \ge 3$ with untied McKean–Schrader quantiles for `medians`. AKP effect sizes emit a warning callout if `len(factors) != 1`; post-hoc tables warn if `method == "medians"` or if a term is an interaction / not in `fixed_factors`.
  - `AncovaRobust`: Requires exactly 2 observed factor levels and at least 1 covariate design point with $\ge 12$ nearby observations in both groups.
  - `AnovaRepeatedMeasuresRobust`: Rejects `> 1` within-subject factor, `> 1` between-subject factor, or `robustMethod == "medians"` with error callouts; requires $K \ge 2$, $n \ge 3$, $h \ge 2$, and non-zero error variance $Q_e$; restricts post-hocs to the within-subject factor term.
  - `CorrelationRobust`: Requires $\ge 2$ variables, finite values, $\ge 3$ complete pairs, non-zero variance / bending scale, and $h \ge 3$ for Winsorized correlation.
  - `RegressionLinearRobust`: Requires dependent plus $\ge 1$ predictor, $\ge 3$ complete observations, finite values, positive variance for numeric variables, and $\ge 2$ observed factor levels; reports singular-matrix errors cleanly.
- **Content-addressed step caching (`@jasp.step(cache="auto")`):** All compute steps take minimal column projections (`data.select(...)`) and scalar/tuple parameters, looping outside steps for independent pairs/terms/cells: `_step_anova_fit`, `_step_ancova_fit`, `_step_posthoc_term`, `_step_akp_pair`, `_step_cell_descriptives`, `_step_rm_within`, `_step_rm_mixed`, `_step_rm_posthoc`, `_step_rm_cell_desc`, `_step_corr_pair`, `_step_corr_var_desc`, `_step_fit_rlm`, and `_step_reg_desc`. Bootstrap and Monte Carlo loops use fixed deterministic seeds (`seed = 1`, `seed = 123` for `med1way`) and poll `jasp.check_cancelled()` periodically.

---

## 4. Output Tables, Plots & Footnotes

| Analysis | Output Tables & Columns | Vega-Lite v6 Plots (`_plots.py`) | Key Footnotes |
|---|---|---|---|
| `AnovaRobust` | **Robust ANOVA** (`anovaRobustTable`: `Test Statistic`, optional `df1`/`df2` or `Critical Value`, `p`, optional `ξ` & `Var. Explained`, or `Effect` rows for 2/3-way); **Descriptives** (`n`, `Trimmed Mean`, `Median`, `Winsorized SD`, `MAD`); **Robust Effect Sizes** (`level1`, `level2`, `ξ`, 95% CI); **Post Hoc Comparisons** (`Difference`, optional CI, `p_Hochberg`/`p_Bonf`/`p_Holm`, optional stars) | `descriptivesPlotContainer` (interval plot with SE / Student $t$ CI bars); `rainCloudContainer` (half-violin KDE + boxplot + jittered points with `_row_id`) | Method & trimming %, `nboot`, $\xi$ definition, AKP citation, `WILCOX_CITATION` (Wilcox 2012) |
| `AncovaRobust` | **Robust ANCOVA** (`ancovaRobustTable`: `Covariate Value`, `n (Group 1)`, `n (Group 2)`, `Δ Trimmed Mean`, `SE`, 95% CI, `Test Statistic`, `p`); **Descriptives** (per cell & variable) | `descriptivesPlotContainer` (scatter + OLS regression line & CI band when covariate on x-axis, or interval plot); `rainCloudContainer` | Group 1 / Group 2 level labels, trimming %, `nboot`, `WILCOX_CITATION` |
| `AnovaRepeatedMeasuresRobust` | **Robust Repeated Measures ANOVA** (`rmRobustTable`: `Effect`, `Test Statistic`, optional `df1`/`df2`, `p`); **Descriptives**; **Post Hoc Comparisons** (`Δ Trimmed Mean`, CI, `p`, adjustment columns, optional stars) | `rmRobustDescriptivesPlotContainer` (optional Cousineau–Morey $\sqrt{K/(K - 1)}$ within-subject error bar normalization); `rmRobustRainCloudContainer` | Trimming %, `nboot`, `rmanovab` critical value rejection note ($\alpha = 0.05$, no $p$ value), `WILCOX_CITATION` |
| `CorrelationRobust` | **Robust Correlations** (`correlationTable`: `Variable 1`, `Variable 2`, optional `n`, `r`, `Test Statistic`, `p`, optional stars); **Descriptives** | `scatterPlotContainer` (pairwise scatter + linear trend + marginal KDEs) | Percentage-bend or Winsorized method, $\beta$ / trimming %, one-sided hypothesis direction, star thresholds (`* p < .05`, `** p < .01`, `*** p < .001`), `WILCOX_CITATION` |
| `RegressionLinearRobust` | **Robust Regression Coefficients** (`coefficientsTable`: `Term`, `Estimate`, `SE`, `t`, `p`, optional Wald CI); **Model Summary** (`n`, `Residual Scale`, `Downweighted Obs.`, `Converged`); **Descriptives** | `residualVsFittedPlot` (residuals vs. fitted + `y = 0` rule), `residualQqPlot` (normal Q–Q + reference line), `weightsPlot` (IRLS weight vs. observation index + `y = 1` rule, highlighting `w < 0.9999`) | Method label (`Huber M-estimation`, `Tukey Bisquare M-estimation`, `MM-estimation`), residual scale, IRLS convergence note, Venables & Ripley (2002) `MASS` citation |

---

## 5. Known Differences vs. Reference JASP R Modules & R Packages

1. **Bootstrap & Monte Carlo RNG streams:** `_wrs2.py` and `_rlm.py` use NumPy `default_rng(1)` (`default_rng(123)` in `med1way`) instead of R's Mersenne-Twister stream. Point estimates for deterministic procedures (`t1way` $F$/$p$, `t2way`, `t3way`, `med2way`, `lincon`, `rmanova`, `bwtrim`, `rmmcp`, `ancova`, `pbcor`, `wincor`, Huber/Bisquare `fit_rlm`) match `WRS2` and `MASS::rlm` to floating-point tolerance, whereas stochastic procedures (`t1waybt`, `mcppb20`, `akp_effect`, `med1way`, `rmanovab`, `pairdepb`, `sppba/b/i`, `ancboot`, unequal sample-size $\hat{\xi}$, and MM S-estimator random subsets) match distributionally with small Monte Carlo variance.
2. **Descriptives under `medians` in `AnovaRobust`:** When `robustMethod == "medians"`, `_emit_descriptives_table` sets effective trimming to `0.0` so the `Trimmed Mean` and `Winsorized SD` columns report the untrimmed mean and SD (with a footnote noting the untrimmed fallback), matching `jaspRobust` (R).
3. **Post-hoc & bootstrap blank cells:** Matching `jaspRobust` (R) and `WRS2`, `mcppb20` displays the bootstrap $p$ value directly in each requested adjustment column, `rmanovab` leaves the `p` column blank while reporting the $\alpha = 0.05$ critical value in a footnote, and `ancboot` leaves the `SE` column blank.
4. **Plot overlays (`_plots.py`):** Descriptives interval plots display arithmetic group means with standard or Cousineau–Morey SE / Student $t$ confidence intervals, and ANCOVA scatter plots overlay OLS regression lines with normal-theory CI bands rather than running-interval trimmed-mean smoother curves.
5. **Robust correlation & regression estimator scope:** `CorrelationRobust` implements `WRS2::pbcor` and `WRS2::wincor` only (no skipped correlation estimator). `RegressionLinearRobust` exposes Huber, Tukey Bisquare, and MM estimation in QML (`psi_hampel` is implemented in `_rlm.py` for completeness but not listed in `_METHOD_LABELS`), and computes two-sided normal $p$ values and normal Wald CIs (`MASS:::summary.rlm` `XtX` + `MASS:::confint.default`) rather than Student $t_{n - p}$ quantiles.
