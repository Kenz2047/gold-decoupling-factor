# PROJECT KNOWLEDGE BASE — PART 2 (sections 9–18)

Continues `KNOWLEDGE_BASE.md`. Same conventions: `[CODE]` = computed output,
`[INTERP]` = interpretation, `UNKNOWN` = not established.

---

## 9. ABLATION STUDY

### 9.1 Design — `12_ablation_test.py` `[CODE]`

Five variants, removing one ingredient at a time:

| Variant | Composition |
|---|---|
| 0 | Buy and hold |
| 1 | Momentum gate only (12-month cumulative return > 0) |
| 2 | Trailing volatility scaling × momentum gate — **no model** |
| 3 | Modelled volatility (RF, **no** alt data) × momentum |
| 4 | Modelled volatility (RF, **with** alt data) × momentum |

Comparing 4 vs 3 isolates alternative data; 3 vs 2 isolates machine learning; 2 vs 1
isolates volatility timing; 1 vs 0 isolates momentum.

### 9.2 Full results `[CODE]` — `results/ablation_results.csv`

| Period | Variant | n | CAGR | Vol | **Sharpe** | Max DD |
|---|---|---|---|---|---|---|
| full | 0_buy_and_hold | 750 | 7.36% | 15.27% | **0.3569** | −40.7% |
| full | 1_momentum_only | 750 | 6.10% | 12.03% | 0.3547 | −29.8% |
| full | 2_trailing_vol_plus_mom | 750 | 5.32% | 13.66% | 0.2583 | −36.1% |
| full | 3_modelled_vol_NO_altdata | 750 | 6.08% | 12.74% | 0.3337 | −30.0% |
| full | 4_modelled_vol_WITH_altdata | 750 | 6.91% | 14.04% | 0.3580 | −32.5% |
| pre-2022 | 0_buy_and_hold | 533 | 0.78% | 15.14% | 0.0130 | −40.7% |
| pre-2022 | 1_momentum_only | 533 | 0.29% | 10.69% | −0.0275 | −29.8% |
| pre-2022 | 2_trailing_vol_plus_mom | 533 | −0.50% | 11.94% | −0.0911 | −33.7% |
| pre-2022 | 3_modelled_vol_NO_altdata | 533 | 0.46% | 11.05% | −0.0114 | −30.0% |
| pre-2022 | 4_modelled_vol_WITH_altdata | 533 | 0.95% | 12.63% | 0.0286 | −32.5% |
| post-2022 | **0_buy_and_hold** | 217 | 25.41% | 15.48% | **1.1861** | −17.0% |
| post-2022 | 1_momentum_only | 217 | 21.83% | 14.72% | 1.0511 | −18.5% |
| post-2022 | 2_trailing_vol_plus_mom | 217 | 21.10% | 17.11% | 0.8691 | −29.4% |
| post-2022 | 3_modelled_vol_NO_altdata | 217 | 21.27% | 16.09% | 0.9325 | −24.1% |
| post-2022 | 4_modelled_vol_WITH_altdata | 217 | 23.07% | 16.93% | 0.9733 | −26.2% |

### 9.3 Decomposition — what each ingredient is worth `[CODE]`

| Ingredient | Full | Pre-2022 | Post-2022 |
|---|---|---|---|
| Buy and hold (baseline) | +0.357 | +0.013 | **+1.186** |
| + momentum gate | **−0.002** | −0.041 | **−0.135** |
| + volatility timing (no model) | **−0.096** | −0.064 | **−0.182** |
| + machine learning | +0.075 | +0.080 | +0.063 |
| + **ALTERNATIVE DATA** | **+0.024** | +0.040 | **+0.041** |
| = final | 0.358 | 0.029 | 0.973 |

`[INTERP]` **Every ingredient except machine learning subtracts value post-2022, and the
total never recovers to buy-and-hold.** The alternative-data contribution of +0.024 to
+0.041 is inside noise on 217 weekly observations. Note also that "machine learning" adding
+0.063–0.080 is recovering losses caused by the crude trailing-volatility estimator in
variant 2, not creating value over buy-and-hold.

### 9.4 The superseded version — preserve for the AI Usage form

Before the look-ahead and excess-return corrections, the same ablation reported:

| Ingredient | Full (old) | Post-2022 (old) |
|---|---|---|
| + momentum gate | **+0.35** | +0.16 |
| + volatility timing | **+0.19** | +0.26 |
| + machine learning | −0.08 | +0.06 |
| + alternative data | **−0.05** | +0.04 |
| = final | **1.02** | **1.94** |

`[INTERP]` The headline Sharpe of 1.02 / 1.94 was entirely artefact. See §18.5.

---

## 10. ALL NUMERICAL RESULTS — CENTRAL REGISTER

### 10.1 Erb & Harvey baseline `[CODE]`

**Chow tests** (`erb_harvey_chow_test.csv`):

| Spec | F | p | df1 | df2 | n_pre | n_post |
|---|---|---|---|---|---|---|
| 1_replication | **314.75** | 7.54e−77 | 2 | 326 | 277 | 53 |
| 2_extension | **122.71** | 3.39e−48 | 3 | 240 | 193 | 53 |
| 3_robustness_diff | 4.28 | 0.0057 | 3 | 239 | 192 | 53 |

**R² by period** (`erb_harvey_r_squared_comparison.csv`):

| Spec | Period | n | R² |
|---|---|---|---|
| 1_replication | 1997–Mar 2012 | 159 | **0.663** |
| 1_replication | full sample | 330 | 0.275 |
| 1_replication | pre-2022 | 277 | **0.820** |
| 1_replication | post-2022 | 53 | **0.119** |
| 2_extension | full sample | 246 | 0.177 |
| 2_extension | pre-2022 | 193 | **0.826** |
| 2_extension | post-2022 | 53 | 0.246 |
| 3_robustness_diff | full sample | 245 | 0.089 |
| 3_robustness_diff | pre-2022 | 192 | 0.122 |
| 3_robustness_diff | post-2022 | 53 | 0.108 |

`[INTERP]` R² collapses from **0.820 to 0.119**. Note that the first-difference spec has low
R² in *both* periods (0.122 / 0.108) — the high levels R² was largely a shared trend.

### 10.2 Stationarity and cointegration `[CODE]`

`break_adf_tests.csv`:

| Series | ADF | p | n | 5% crit | Conclusion |
|---|---|---|---|---|---|
| log real gold price (level) | −0.500 | 0.892 | 328 | −2.870 | I(1) |
| 10Y real yield (level) | −1.983 | 0.294 | 326 | −2.870 | I(1) |
| log real gold price (Δ) | −19.011 | 0.000 | 327 | −2.870 | I(0) |
| 10Y real yield (Δ) | −14.048 | 3.22e−26 | 326 | −2.870 | I(0) |

`break_cointegration_tests.csv`:

| Period | n | EG stat | p | 5% crit | Conclusion |
|---|---|---|---|---|---|
| full sample | 329 | +0.558 | 0.993 | −3.355 | **NOT cointegrated** |
| pre-Feb 2022 | 277 | −1.812 | 0.624 | −3.358 | **NOT cointegrated** |
| post-Feb 2022 | 52 | −0.821 | 0.932 | −3.459 | **NOT cointegrated** |

`var_granger_causality.csv` — p-values, row causes column:

| | log_dollar | log_real_gold | real_yield |
|---|---|---|---|
| log_dollar | — | 0.476 | 0.427 |
| log_real_gold | 0.734 | — | 0.111 |
| real_yield | 0.433 | **0.150** | — |

**No Granger causality anywhere at 5%.**

### 10.3 Endogenous break scan `[CODE]`

`break_endogenous_scan.csv` runs from 2003-02-28. Chow F rises monotonically through the
early sample (39.0 in Feb 2003 → 129.1 by Jan 2005). Previously established in-session:
**February 2022 F = 319.0 against a sample maximum of 338.0 — the 84th percentile, 6% below
the maximum.** `[INTERP]` The data locates a break in the 2020–2022 window; Feb 2022 is
strongly supported but is not the unique argmax.

### 10.4 The decoupling — every version `[CODE]`

| Script | Macro spec | Sample | Estimate | t | p |
|---|---|---|---|---|---|
| 15 | `macro_plus_momentum` (D_struct) | 54 months | +12.52%/yr | 1.91 | 0.0560 |
| 15 | `macro_plus_momentum` (D_oos) | 54 months | +7.40%/yr | 1.02 | 0.3075 |
| 16 | with momentum, level-panel sample | dummy only | +16.93%/yr | 3.53 | 0.0004 |
| 16 | + official levels | | +19.18%/yr | 2.40 | 0.0164 |
| 17 | **`pure_macro`** | 54 months | **+20.49%/yr** | **3.35** | **0.0008** |
| 21 | `pure_macro`, premium sample | 54 months | +21.31%/yr | 3.78 | 0.0002 |
| in-session | `pure_macro`, HAC 4 lags | 54 months | +20.5%/yr | 3.06 | 0.0022 |
| in-session | `pure_macro`, excl. 2026 | 47 months | **+25.0%/yr** | 4.92 | <0.0001 |
| in-session | `pure_macro`, 2026 only | 7 months | −10.0%/yr | −0.44 | 0.6607 |

**Why they differ:** (a) including `mom_12m` removes gold's own persistence and cuts the
estimate ~40%; (b) sample end-date — 2026 is a drawdown year; (c) HAC lag choice moves p
from 0.0008 (6 lags) to 0.0022 (4 lags) — robust either way; (d) script 16's panel is
restricted to months where IMF levels exist.

**Test that 2026 differs from 2022–25:** dummy −35.0%/yr, t = −1.57, **p = 0.116** —
suggestive, not conclusive, on 7 months.

**Rolling real-yield beta `[CODE]`:** 2019 −0.142 · 2021 −0.180 · 2022 −0.081 · 2023 −0.027
· 2024 −0.020 · 2025 −0.027 · 2026 −0.037 (last −0.055, p = 0.318). Pre-2022 full-sample
value −0.108 (p < 0.0001).

### 10.5 Cross-asset decoupling `[CODE]`

Same frozen `pure_macro` model, post-2022:

| Asset | Decoupling | t | p | pre-2022 R² |
|---|---|---|---|---|
| **Silver** | **+29.67%/yr** | 2.12 | **0.0342** | 0.376 |
| **Gold** | **+20.49%/yr** | 3.35 | **0.0008** | 0.377 |
| Platinum | +14.00% | 1.15 | 0.2500 | 0.402 |
| Copper | +7.95% | 1.21 | 0.2278 | 0.422 |
| S&P 500 | −2.00% | −0.29 | 0.7714 | 0.703 |
| Bitcoin | −47.60% | −2.06 | 0.0397 | 0.064 |
| **Gold − Silver spread** | **−7.92%/yr** | **−0.82** | **0.4128** | 0.268 |

**Annual decomposition `[CODE]`:**

| Year | Gold | Silver | Gold − Silver |
|---|---|---|---|
| 2022 | +29.3% | **+51.8%** | −20.9% |
| 2023 | +7.7% | −5.8% | +14.7% |
| 2024 | +30.3% | +38.9% | −7.5% |
| 2025 | +32.6% | **+65.8%** | −32.0% |
| 2026 | −5.8% | −14.4% | +9.3% |

**Sub-period test `[CODE]`:**

| Window | Gold | Silver | Spread | Spread p |
|---|---|---|---|---|
| 2022-02 → 2023-12 (n=23) | +18.3%, p=0.007 | +22.5%, p=0.120 | −2.8% | **0.7794** |
| 2024-01 → 2026-08 (n=31) | +22.1%, p=0.041 | +35.0%, p=0.145 | −11.7% | **0.4481** |
| full post-2022 (n=54) | +20.5%, p=0.002 | +29.7%, p=0.050 | −7.9% | **0.4270** |

**Silver's absorption of gold's decoupling `[CODE]`:** dummy alone +21.38%/yr (t=3.30);
controlling for silver returns +17.27%/yr (t=3.33). **Absorbed: 19.2%.** Silver β = +0.229
(t = 7.82).

### 10.6 Safe haven — `08_safe_haven_test.py` `[CODE]`

`a1_hedge` = average-day coefficient; `a_q1` = extreme 1% quantile interaction.

| Reference | Period | n | a1_hedge | a1_p | a_q1 | total_in_crash | Hedge | Safe haven |
|---|---|---|---|---|---|---|---|---|
| sp500 | full | 1179 | +0.1289 | 0.026 | +0.0122 | +0.0586 | no | no |
| sp500 | pre-2022 | 946 | +0.1112 | 0.108 | −0.1113 | +0.0044 | yes | weak |
| sp500 | post-2022 | 233 | +0.2042 | 0.050 | −0.1311 | +0.0703 | no | no |
| **us_treasuries** | full | 1179 | +0.1508 | **0.012** | +0.1192 | +0.1565 | no | no |
| **us_treasuries** | **pre-2022** | 946 | +0.1106 | 0.155 | +0.2137 | **+0.2990** | yes | no |
| **us_treasuries** | **post-2022** | 233 | +0.2804 | **0.0006** | −0.2347 | **−0.3061** | no | weak |
| eurostoxx | post-2022 | 233 | +0.1649 | 0.086 | +0.0343 | −0.0355 | no | weak |
| ftse100 | post-2022 | 233 | +0.1210 | 0.319 | −0.1786 | +0.0050 | yes | weak |
| usd_index | full | 1073 | −1.3645 | 4.17e−17 | −0.4729 | −1.8429 | yes | weak |
| usd_index | post-2022 | 232 | −1.2255 | 6.59e−08 | −0.2803 | −1.6800 | yes | weak |

**The headline:** gold vs US Treasuries in crash conditions **+0.299 → −0.306**, a change of
**−0.605**. Against the S&P 500 the equivalent change is +0.004 → +0.070, i.e. it
**deteriorated**.

### 10.7 SHAP attribution — `06_shap_attribution.py` `[CODE]`

**By theory** (`shap_theory_decomposition.csv`):

| Theory | n signals | Pre-2022 % | Post-2022 % | Change (pp) |
|---|---|---|---|---|
| geopolitical risk | 3 | 19.58 | **51.73** | **+32.15** |
| de-dollarisation | 6 | **49.98** | 18.49 | **−31.49** |
| us fiscal stress | 1 | 3.73 | 13.75 | +10.02 |
| western flows | 2 | 13.95 | 10.09 | −3.86 |
| asian physical demand | 3 | 12.76 | 5.94 | −6.82 |

**By signal** (`shap_importance_shares.csv`), largest movers:

| Signal | Pre-2022 % | Post-2022 % | Change (pp) |
|---|---|---|---|
| `news_volume` | 1.59 | 17.66 | **+16.07** |
| `news_sentiment` | 14.05 | **27.83** | +13.79 |
| `swap_spread` | 3.73 | 13.75 | +10.02 |
| `etf_flow_divergence` | 1.28 | 7.09 | +5.81 |
| `gpr` | 3.94 | 6.23 | +2.29 |
| `cb_gold_china` | 6.66 | 1.89 | −4.77 |
| `sge_lbma_premium` | 9.66 | 3.64 | −6.02 |
| `cftc_positioning` | 12.67 | 3.00 | −9.66 |
| `tic_india` | **28.23** | 3.02 | **−25.21** |

`[INTERP]` **This result is over-sold if presented as central.** SHAP reports *shares of
attributed importance* within a model. Script 15 established that total explanatory power
over the residual is ~10% and not statistically significant, so these are shares of very
little. Present as descriptive only.

### 10.8 Elasticities — the contribution `[CODE]`

**Stationarity** (`22_recycling_elasticity.py`):

| Series | Level p | Δ p | Order |
|---|---|---|---|
| log recycling | **0.0312** | 0.0590 | **I(0)** |
| log price | 0.9903 | 0.0000 | I(1) |
| log mine | 0.1426 | 0.0001 | I(1) |

**Differences specification** (`elasticity_asymmetry.csv`, n = 65 quarters, 18 post-2022):

| Series | e (full) | e pre-2022 | e post-2022 | Break | t | **p** |
|---|---|---|---|---|---|---|
| **Recycled — SUPPLY** | **+0.9155** | **+1.2958** | **+0.4457** | **−0.8500** | **−3.058** | **0.00223** |
| Mine — SUPPLY (control) | −0.1722 | −0.0574 | −0.3559 | −0.2985 | −1.391 | 0.1642 |
| Jewellery — DEMAND (control) | −1.1118 | −1.1558 | −1.0005 | +0.1552 | +0.308 | **0.7578** |
| Technology — DEMAND (control) | −0.0458 | −0.0821 | −0.0034 | +0.0787 | +0.694 | 0.4876 |

Full-sample significance: recycled t = +4.13, p < 0.0001, R² = 0.179; mine t = −1.47,
p = 0.140, R² = 0.026; jewellery t = −4.82, p < 0.0001.

**Triple interaction (price × post × supply):** −1.005, t = **−1.77**, **p = 0.0775**.

**Level vs responsiveness:** recycling mean 323 t/q pre-2022 (sd 62, n=48) → 324 t/q
post-2022 (sd 31, n=18). Level shift **+1.3 t/q, t = +0.07, p = 0.9480**.

**Rolling 24-quarter elasticity `[CODE]`** (`rolling_recycling_elasticity.csv`):

| Year | Mean e |
|---|---|
| 2016 | 1.375 |
| 2017 | **1.498** |
| 2018 | 1.443 |
| 2019 | 1.293 |
| 2020 | 1.161 |
| 2021 | 1.395 |
| 2022 | 1.034 |
| 2023 | 0.868 |
| 2024 | 0.929 |
| 2025 | 0.823 |
| 2026 | **0.674** |

Minimum **+0.625** in the window ending 2026-03-31. Pre-2022 mean **1.361**, post-2022 mean
**0.887**. Last observations: 2025-09-30 0.766 (t=2.18), 2025-12-31 0.678 (t=2.19),
2026-03-31 0.625 (t=2.24), 2026-06-30 0.723 (t=2.79).

**Link to the residual `[CODE]`:** β = **−0.0800**, t = **−2.96**, **p = 0.0031**,
**R² = 0.157**, n = 42 quarters.

**Retracted `[CODE]`:** the log-log *levels* specification gave e_full = +0.139, e_pre =
+0.409, e_post = +0.215, interaction p = 0.497, and a "missing recycling" figure of
**−81 t/quarter = −325 t/year, t = −4.97**. **All of this is mis-specified** (I(0) on I(1))
and is withdrawn.

### 10.9 Goldhub market-structure figures `[CODE]`

| Fact | Value |
|---|---|
| Above-ground stock, end-2025 | **219,891 t** |
| — Jewellery | 97,645 t (44%) |
| — Bars, coins and ETFs | 50,978 t (23%) |
| — Central banks | 38,666 t (18%) |
| — Other | 32,602 t (15%) |
| Stock growth 2021 → 2025 | +7.1% (205,347 → 219,891 t) |
| Gold price 2021 → 2025 | **+142%** (1,806 → 4,368) |
| CB stock accumulation, pre-2022 | 509 t/yr |
| CB stock accumulation, post-2022 | **1,022 t/yr (×2.01)** |
| Extra CB buying as % of world stock | **0.23%/yr** |
| Jewellery stock growth change | −227 t/yr |
| Total stock growth change | +263 t/yr (**+8%**) |
| Total demand, 16-year range | 1,000–1,300 t/quarter, **flat** |
| Mine production, pre → post 2022 | 836.5 → 936.6 t/q (**+12.0%**) |
| Recycling, pre → post 2022 | 323.1 → 324.4 t/q (**+0.4%**) |
| Producer hedging, pre → post | −1.2 → −5.4 t/q (latest −20 to −23) |
| AISC 2012 → Q1 2026 | 927 → **1,785 $/oz (+93%)** |
| AISC cost curve, Q1'26 median | 1,974 $/oz |
| AISC 90th percentile | 3,221 $/oz |
| **Production profitable at $4,500** | **98.7%** |
| Trading volume, gold | **$373.1bn/day** (OTC 179.8 + exchanges 186.1 + ETF 7.2) |
| — vs avg top-3 US stocks | 26.1 → **14×** |
| Gold volatility since 1971 | 19.63% |
| Gold volatility 1-year | **26.85%** |
| Gold volatility YTD 2026 | **31.24%** |
| Gold 10-year CAGR | 11.61% (vs MSCI US **15.05%**) |
| Gold YTD 2026 | **−7.81%** |

**Correlations, weekly Aug 2020 – Jul 2026 `[CODE]`:**

| Asset | Correlation with gold |
|---|---|
| **BBG Commodities** | **0.336** |
| MSCI EM | 0.312 |
| MSCI World ex US | 0.304 |
| BBG US Treasuries | 0.198 |
| BBG US Corporate | 0.197 |
| US Cash | 0.145 |
| MSCI US | 0.145 |

**Local premiums `[CODE]`:**

| Market | Pre-2022 | Post-2022 | Shift t | p |
|---|---|---|---|---|
| China (full history) | +3.77 $/oz (n=226) | +15.03 (n=54) | +2.16 | **0.0305** |
| China (post-2016 consistent) | +2.65 (n=1,529 days) | **+15.11** (n=1,157) | **+5.19** | **<0.0001** |
| China (return-purged) | −5.44 | +7.19 | +5.14 | **<0.0001** |
| India | +7.02 (n=121) | **−4.25** (n=54) | −2.15 | **0.0314** |

China % months in premium: 81.4% → 83.3%. India: **68.6% → 40.7%**.
China max +76.1 (Sep 2023), min −58.1 (Aug 2020). India max **+153.3 (Nov 2013**, the 80:20
import rule), min **−74.6 (May 2026** — a 14-year low).

**Formula-break test `[CODE]`:** before 19 Apr 2016 mean +4.33 (n=3,387), after +8.02
(n=2,686), t = **+2.90, p = 0.0037**.

**Contamination check `[CODE]`:** premium regressed on same-day gold return —
R² = 0.0005 (full, level), 0.0033 (post-2022, level), 0.0087 (full, change); **all negative
coefficients**. Shanghai's PM fix (≈06:30 London) precedes the London AM fix, so the
ordering runs opposite to the naive concern.

**Multi-currency `[CODE]`, same window:**

| Currency | Gain |
|---|---|
| **INR** | **+152.5%** |
| USD | +124.4% |
| EUR | +113.4% |
| GBP | +112.3% |
| **CNY** | **+105.0%** |

**Historical bull markets `[CODE]`:**

| Period | Start → End | Total | **Annualised** |
|---|---|---|---|
| 1971 → 1980 | $43 → $627 | +1,358% | **34.6%/yr** |
| 2000 → 2011 | $274 → $1,607 | +486% | 17.4%/yr |
| 2022 → 2026 peak | $1,774 → $5,149 | +190% | **30.5%/yr** |

Drawdowns after each peak: 1980→85 **−48%**; 2011→15 **−34%**; 2026 peak→Aug **−19.8%**.
2026 peak $5,405 on 29 Jan (LBMA PM); latest $4,336 on 7 Aug; YTD −0.4% on this series.

**ETF flows by region `[CODE]`, WGC:**

| Region | 1st-half mean | 2nd-half mean |
|---|---|---|
| North America | +3.3 t | **+0.2 t** |
| Europe | +3.0 t | **−1.2 t** |
| **Asia** | +0.2 t | **+1.7 t** |

N. America holdings 2,035 t vs 2,166 t peak (**−6%**).

**Futures positioning `[CODE]`:**

| Series | Pre-2022 mean | Post-2022 mean | Latest | Max |
|---|---|---|---|---|
| Money Manager net long | 289.9 t | 370.8 t (+28%) | 411.8 t | **904.2 t** |
| Other net long | 119.5 t | 243.3 t (+104%) | 181.2 t | 464.0 t |
| Comex price | $1,277 | $2,131 (+67%) | $4,095 | $5,242 |

Money Manager currently **−54% below its peak**; Other −61%.

Open interest, notional US$bn (n = 709 weekly):

| Venue | Pre-2022 | Post-2022 | Real terms (deflated by +67% price) |
|---|---|---|---|
| Comex | 68.8 | 127.4 (+85%) | ≈ **+11%** |
| **Shanghai (SFE)** | 12.5 | 29.7 (+138%) | ≈ **+42%** |
| TOCOM | 3.6 | 2.2 | latest **0** |

Shanghai share of world gold futures OI: **14.7% → 18.6% → 19.5%** latest.

**Official reserves by country, Q4 2021 → Q1 2026 `[CODE]`, tonnes:**

| Country | 2021 | 2026 | Change |
|---|---|---|---|
| China | 1,948 | 2,313 | **+365** |
| **Poland** | 231 | 582 | **+351 (×2.5)** |
| Turkey | 394 | 535 | +141 |
| India | 754 | 881 | +126 |
| Czech Republic | 11 | 77 | +66 |
| Qatar | 57 | 115 | +59 |
| Uzbekistan | 362 | 416 | +54 |
| Egypt | 81 | 130 | +49 |
| Brazil | 130 | 172 | +43 |
| Singapore | 154 | 194 | +40 |
| Kyrgyzstan | 10 | 48 | +38 |
| Libya | 117 | 147 | +30 |
| **Kazakhstan** | 402 | 354 | **−49** |
| Philippines | 159 | 134 | −25 |
| Thailand | 244 | 235 | −10 |

`[INTERP]` Caveat: the 2026 treemap rendered only 43 of 111 country leaves, so the total of
+1,343 t is **incomplete and must not be cited**. The individual large movers above are
reliable.

**Central Bank Gold Reserves Survey — intent to increase `[CODE]`:**

| Survey year | % intending to increase |
|---|---|
| 2019 | **8%** |
| 2020 | **20%** |
| 2021 | ~20% |
| 2022 (published 8 June, post-invasion) | **25%** |
| 2023 | 24% |

`[INTERP]` The shift is 2019 → 2020, i.e. **COVID, not the invasion**. Post-invasion the
move is only 21% → 25%. Intent shifts at COVID; price decouples at the invasion.

### 10.10 Signal selection out-of-sample — `20_signal_selection_oos.py` `[CODE]`

Selection on data to 2015-12-31 only; evaluation 2016–2026.

Selected for **gold**: `news_sentiment` (t=+2.97), `swap_spread` (+2.20),
`cofer_usd_share_chg` (+1.12).
Selected for **gold−silver**: `etf_flow_divergence` (t=+2.01), `tic_china` (+0.64),
`tic_india` (+0.45).

| Target | Spec | n sig | Period | n | OOS R² | Sharpe | Hit rate |
|---|---|---|---|---|---|---|---|
| gold | all_signals | 15 | 2016-2026 | 126 | **+0.0876** | 0.836 | 56.3% |
| gold | all_signals | 15 | post-2022 | 54 | +0.0111 | **1.395** | 61.1% |
| gold | top_3 | 3 | 2016-2026 | 126 | +0.0529 | 0.080 | 57.1% |
| gold | top_3 | 3 | post-2022 | 54 | −0.0005 | 0.239 | 61.1% |
| gold | top_1 | 1 | 2016-2026 | 126 | +0.0524 | 0.118 | 57.9% |
| gold | top_1 | 1 | post-2022 | 54 | −0.0258 | −0.218 | 63.0% |
| gold | a_priori_3 | 3 | 2016-2026 | 126 | +0.0629 | 0.793 | 58.7% |
| gold | a_priori_3 | 3 | post-2022 | 54 | −0.0293 | **1.752** | 61.1% |
| spread | all_signals | 15 | 2016-2026 | 126 | +0.0370 | 0.050 | 50.0% |
| spread | top_1 | 1 | 2016-2026 | 123 | **+0.0711** | 0.501 | 49.6% |
| spread | top_1 | 1 | post-2022 | 51 | +0.0255 | 0.401 | 52.9% |

**Red-flag checks that kill these `[CODE]`:**

| Check | Result |
|---|---|
| Base rate of up months, gold 2016-2026 | **57.0%** vs hit 56.4% → **−0.6pp** |
| Base rate, gold post-2022 | **61.8%** vs hit 61.1% → **−0.7pp** |
| Base rate, spread 2016-2026 | 50.0% vs 50.0% → **0.0** |
| Base rate, spread post-2022 | 49.1% vs 46.3% → **−2.8pp** |
| Mean position, all_signals post-2022 | +0.48, long **94.5%** of months |
| A constant-prediction model's R² vs the same benchmark | +0.0130 (2016-26), **+0.0395** (post-2022) |
| Gold buy-and-hold Sharpe, same windows | **0.87** (2016-26), **1.13** (post-2022) |

`[INTERP]` Post-2022 `all_signals` R² = +0.0111 is **worse than predicting a constant**
(+0.0395). The 2016-2026 Sharpe of 0.836 **loses** to buy-and-hold's 0.87. Hit rates are at
or below base rate everywhere. **The apparent success is a long bias in a rising market.**

### 10.11 Relative-value screen — `19` `[CODE]`

Full sample (n = 225), predicting next month's gold−silver spread:

| Signal | β_std | t | p | q | R² |
|---|---|---|---|---|---|
| **`etf_flow_divergence`** | **+0.164** | +3.28 | 0.0010 | **0.0102** | 0.027 |
| `gold_only_composite` | +0.059 | +1.08 | 0.280 | 0.779 | 0.003 |
| `sge_lbma_premium` | −0.141 | −1.06 | 0.288 | 0.779 | 0.020 |
| `cb_gold_buying` | −0.008 | −0.13 | 0.897 | 0.970 | 0.000 |
| `gdf_ew` | +0.007 | +0.10 | 0.920 | 0.970 | 0.000 |

Post-2022 (n = 54):

| Signal | β_std | t | p | q |
|---|---|---|---|---|
| `swiss_east_share` | **−0.202** | −2.40 | 0.0166 | **0.0849** |
| **`gdf_ew`** | **−0.198** | −2.39 | 0.0170 | **0.0849** |
| `gold_only_composite` | −0.155 | −1.57 | 0.115 | 0.385 |
| `etf_flow_divergence` | +0.204 | +1.13 | 0.258 | 0.515 |

`[INTERP]` The two post-2022 survivors have **negative** coefficients — the GDF predicts
gold *under*performing silver, the opposite of its a-priori +1 sign. On n = 54 an inverted
sign is noise, not a discovery. `etf_flow_divergence` on the full sample (n = 225, correct
sign, q = 0.010) is the **only robust predictive result in the project**, and R² is 2.7%.

---

## 11. TABLES — inventory

| # | Recommended title | Contents | Source file |
|---|---|---|---|
| T1 | Erb-Harvey R² by period and specification | 10 rows, 3 specs × 4 periods | `erb_harvey_r_squared_comparison.csv` |
| T2 | Chow tests for a February 2022 break | F, p, df, n | `erb_harvey_chow_test.csv` |
| T3 | Unit root and cointegration | ADF, Engle-Granger by period | `break_adf_tests.csv`, `break_cointegration_tests.csv` |
| T4 | Granger causality p-values | 3×3 matrix | `var_granger_causality.csv` |
| T5 | Alternative signal inventory | 15 signals, source, freq, lag, sign | `03_gdf_signals.py` + clean CSV |
| T6 | GDF standardisation comparison | 3 methods × drift, r, p | `gdf_standardisation_comparison.csv` |
| T7 | GDF variant diagnostics | EW / PCA / ENet × 3 periods | `gdf_diagnostics.csv` |
| T8 | Out-of-sample R² incremental value | 27 rows | `forecasting_incremental_value.csv` |
| T9 | Weekly backtest performance | 15 rows | `backtest_performance.csv` |
| T10 | Monthly backtest performance | 15 rows | `backtest_monthly_performance.csv` |
| T11 | Safe-haven coefficients | 15 rows, 5 references × 3 periods | `safe_haven_test.csv` |
| T12 | SHAP theory decomposition | 5 theories, pre/post/change | `shap_theory_decomposition.csv` |
| T13 | SHAP by signal | 15 signals | `shap_importance_shares.csv` |
| T14 | HAR volatility OOS R² | 18 rows | `har_volatility_results.csv` |
| T15 | Volatility spike AUC | 18 rows | `volatility_spike_results.csv` |
| T16 | Ablation decomposition | 15 rows | `ablation_results.csv` |
| T17 | Combined strategies | 15 rows | `combined_strategy_performance.csv` |
| T18 | Volatility-managed performance | 6 rows | `volatility_managed_performance.csv` |
| T19 | Residual attribution by family | pre/post × 5 families | `decoupling_partA_attribution.csv` |
| T20 | Interaction test | 5 families, δ, t, p, q | `decoupling_partA2_interaction.csv` |
| T21 | Does the decoupling predict returns | 6 rows, n_effective shown | `decoupling_partB_prediction.csv` |
| T22 | Signals predicting the residual | 2 rows, incremental adj R² | `decoupling_partC_forecast.csv` |
| T23 | Cointegration with official levels | EG, Johansen | `decoupling_levels_cointegration.csv`, `decoupling_levels_shift.csv` |
| T24 | Univariate attribution, 148 tests | all signals × horizons × periods | `residual_attribution_univariate.csv` |
| T25 | Gold-only signals vs gold-specific residual | pre/post | `gold_specific_part2_official.csv` |
| T26 | Monetary-hedge variables | pre/post, both metals | `gold_specific_part1_monetary.csv` |
| T27 | Relative-value screen | full + post-2022 | `relative_value_screen.csv` |
| T28 | Relative-value performance | 8 rows | `relative_value_performance.csv` |
| T29 | Signal selection OOS | 16 rows | `signal_selection_oos.csv` |
| T30 | Local premium test (pre-registered) | 22 rows | `local_premium_test.csv` |
| T31 | **Supply and demand elasticities** | 3 series, break, t, p | `elasticity_asymmetry.csv` |
| T32 | **Recycling elasticity + mine control** | 2 series | `recycling_elasticity.csv` |
| T33 | Rolling recycling elasticity | 42 quarters | `rolling_recycling_elasticity.csv` |
| T34 | Sell-side signal (pre-registered) | 16 rows | `sell_side_signal.csv` |
| T35 | Quarterly supply panel | 66 quarters, price/recycled/mine | `recycling_panel.csv` |
| T36 | Cross-asset decoupling | 7 assets | **NOT SAVED** — in-session only, `scratchpad/silver_test.py` |
| T37 | Above-ground stock by holder | 2010–2025 × 7 categories | `data/raw/goldhub/above-ground-gold-stocks.xlsx` |

**`[INTERP]` Priority for the report: T31, T32, T36, T21, T16, T14.**

---

## 12. FIGURES AND GRAPHS — inventory

`[CODE]` Existing PNG files in `results/`:

| # | File | Generated by | X axis | Y axis | Shows | Priority |
|---|---|---|---|---|---|---|
| F1 | `sanity_check_xau_vs_real_yield.png` | `01_data_collection.py` | Date | Gold price / real yield | Raw sanity check of the two core series | optional |
| F2 | `break_rolling_analysis.png` | `02b_structural_break_tests.py` | Date | Rolling R² and β | **Visual proof the relationship decays** | **essential** |
| F3 | `gdf_index.png` | `04_gdf_construction.py` | Date | GDF level | The composite index over time | useful |
| F4 | `gdf_standardisation_comparison.png` | `04b_standardisation_choice.py` | Date | 3 standardised series | Why median/MAD was chosen | optional |
| F5 | `shap_attribution.png` | `06_shap_attribution.py` | Signal / theory | SHAP share | Attribution shift pre/post 2022 | useful |
| F6 | `backtest_equity_curves.png` | `07_backtest.py` | Date | Cumulative growth (log) | Weekly strategies vs buy-and-hold | useful |
| F7 | `backtest_monthly_equity.png` | `07b_backtest_monthly.py` | Date | Cumulative growth | Monthly strategies | optional |
| F8 | `msvar_regimes.png` | `09_msvar_regime.py` | Date | P(regime 2) | Markov regime probabilities | useful |
| F9 | `volatility_managed.png` | `10_volatility_prediction.py` | Date | Equity + exposure | Vol-managed vs buy-and-hold, 2 panels | optional |
| F10 | `combined_strategy.png` | `11_combined_strategy.py` | Date | Cumulative growth (log) | 5 combined strategies | useful |

### 12.1 Figures that do NOT exist and should be created

`[INTERP]` The project's three strongest results have **no figure**:

| # | Proposed figure | Data source | Why essential |
|---|---|---|---|
| **F11** | Cross-asset decoupling bar chart | rerun `scratchpad/silver_test.py` | The silver control — the contribution |
| **F12** | Rolling recycling elasticity, 2016–2026 | `rolling_recycling_elasticity.csv` | The mechanism, monotone decline to an all-time low |
| **F13** | Total demand (bars) vs gold price (line), 66 quarters | `recycling_panel.csv` + Goldhub | Price triples, quantity flat — one image |
| **F14** | Above-ground stock composition | `above-ground-gold-stocks.xlsx` | 219,891 t and the 0.23%/yr arithmetic |
| **F15** | Recycling vs price scatter, pre/post 2022 with two fitted lines | `recycling_panel.csv` | The elasticity break, visually |

### 12.2 Recommended figure order for the report

1. **F13** — demand flat, price vertical *(sets up everything)*
2. **F2** — rolling R² decay *(the break is real)*
3. **F11** — cross-asset decoupling *(it is not gold-specific)*
4. **F15** — recycling elasticity break *(the mechanism)*
5. **F12** — rolling elasticity *(it is not a one-off)*
6. **F14** — stock composition *(why flows cannot matter)*

`[INTERP]` Six figures. F3, F5, F6, F8, F9, F10 are appendix material.

---

## 13. GRAPH EXTRACTION CHECKLIST

| Figure | Action | Source | Status |
|---|---|---|---|
| F2 | Already exists — export directly | `results/break_rolling_analysis.png` | ✅ ready |
| F6 | Already exists | `results/backtest_equity_curves.png` | ✅ ready |
| F5 | Already exists | `results/shap_attribution.png` | ✅ ready |
| F10 | Already exists | `results/combined_strategy.png` | ✅ ready |
| F11 | **Must create** — rerun and add a `matplotlib` bar chart | `scratchpad/silver_test.py` | ❌ **to do** |
| F12 | **Must create** — line plot | `results/rolling_recycling_elasticity.csv` | ❌ **to do** |
| F13 | **Must create** — stacked bar + secondary axis | `results/recycling_panel.csv` | ❌ **to do** |
| F14 | **Must create** — stacked area or bar | `data/raw/goldhub/above-ground-gold-stocks.xlsx` | ❌ **to do** |
| F15 | **Must create** — scatter with two regression lines | `results/recycling_panel.csv` | ❌ **to do** |

`[INTERP]` Five figures to create, all from CSVs that already exist. None requires new data.

---

## 14. CODE MAP

### 14.1 Shared modules

| File | Role | Key functions |
|---|---|---|
| `data_sources.py` | Audited fetchers, single source of truth | `fetch_lbma_gold_pm()`, `fetch_fed_tips_real_yield_10y()`, `fetch_fred_series()`, `weekly_gold_returns()`, `risk_free_rate()`, `fetch_local_gold_premium()`, `fetch_above_ground_stock()` |
| `price_features.py` | Price-derived features | `build_price_features()`, `fetch_ads_index()` — momentum, realised vol, Erb-Harvey valuation gap, ADS |
| `check_wrds_access.py` | WRDS connectivity test | run by the author only (credentials) |

### 14.2 Pipeline dependencies

```
data_sources.py ──┬──> 01_data_collection.py ──> data/clean/baseline_data.csv
                  │
                  ├──> 02, 02b, 02c  (baseline + break tests)
                  │
                  ├──> 03_gdf_signals.py ──> data/clean/gdf_signals_weekly.csv
                  │      ↑ 03b (CRSP ETF), 03c (Swiss), 03d (RavenPack)
                  │
                  ├──> 04_gdf_construction.py ──> data/clean/gdf_index_weekly.csv
                  │      ↑ 04b (standardisation choice)
                  │
                  ├──> 05, 06, 07, 07b   (forecasting, SHAP, backtests)
                  ├──> 08, 09            (safe haven, regimes)
                  ├──> 10, 11, 12        (volatility, combined, ablation)
                  ├──> 13, 14            (HAR, spikes)
                  ├──> 15, 16, 17, 18    (decoupling residual)
                  ├──> 19, 20, 21        (relative value, selection, premium)
                  └──> 22, 23, 24        (elasticity, asymmetry, sell-side)

price_features.py ──> 07, 07b
```

### 14.3 Outputs by script

| Script | Writes |
|---|---|
| 01 | `data/clean/baseline_data.csv`, `sanity_check_xau_vs_real_yield.png` |
| 02 | `erb_harvey_*.csv`, `spec1/2/3_*.txt` (10 files) |
| 02b | `break_*.csv` (4), `break_rolling_analysis.png` |
| 02c | `data/clean/erb_harvey_monthly_A_month_END.csv`, `_B_month_AVG.csv`, `audit_corrected_results.csv` |
| 03 | `data/clean/gdf_signals_weekly.csv` |
| 04 | `data/clean/gdf_index_weekly.csv`, `gdf_diagnostics.csv`, `gdf_enet_coefficients.csv`, `gdf_index.png` |
| 05 | `forecasting_results.csv`, `forecasting_incremental_value.csv` |
| 06 | `shap_*.csv` (3), `shap_attribution.png` |
| 07 | `backtest_performance.csv`, `backtest_equity_curves.png` |
| 07b | `backtest_monthly_performance.csv`, `backtest_monthly_equity.png` |
| 08 | `safe_haven_test.csv` |
| 09 | `msvar_regime_probabilities.csv`, `msvar_regimes.png` |
| 10 | `volatility_forecast_results.csv`, `volatility_managed_performance.csv`, `volatility_managed.png` |
| 11 | `combined_strategy_performance.csv`, `combined_strategy.png` |
| 12 | `ablation_results.csv` |
| 13 | `har_volatility_results.csv` |
| 14 | `volatility_spike_results.csv` |
| 15 | `decoupling_partA_attribution.csv`, `partA2`, `partB`, `partC` |
| 16 | `decoupling_levels_adf.csv`, `_cointegration.csv`, `_shift.csv` |
| 17 | `residual_attribution_univariate.csv` |
| 18 | `gold_specific_part1_monetary.csv`, `part2_official.csv` |
| 19 | `relative_value_screen.csv`, `relative_value_performance.csv` |
| 20 | `signal_selection_oos.csv` |
| 21 | `local_premium_test.csv` |
| 22 | `recycling_elasticity.csv`, `recycling_panel.csv` |
| 23 | `elasticity_asymmetry.csv`, `rolling_recycling_elasticity.csv` |
| 24 | `sell_side_signal.csv` |

**Total: 8,343 lines of Python across 34 files.**

### 14.4 Hard-coded data — flag for reproducibility

`[CODE]` Scripts **22** and **23** contain the 66-quarter Goldhub series as literal Python
lists (mine, recycled, jewellery, technology, price). **Verified against the live site on
11 Aug 2026: all 264 values match to 0.000.** `[INTERP]` This is a reproducibility weakness —
if Goldhub revises history, the scripts will not know. A loader reading
`GDT_Tables_Q2'26_EN.xlsx` would be better, but that file is **not downloaded**.

---

## 15. KEY FORMULAS

**Returns**
```
r_t = log(P_t / P_{t−1})                      # log return, all frequencies
R_cum = exp(Σ r_t) − 1                        # cumulative (NOT (1+r).cumprod on log returns)
```

**Excess returns and Sharpe**
```
x_t      = r_t − rf_t                          # rf = DGS3MO / 100 / periods_per_year
Sharpe   = mean(x_t) / sd(x_t) × √(periods per year)
CAGR     = exp(Σ (x_t + rf_t) / years) − 1     # growth on TOTAL, risk on EXCESS
MaxDD    = min( exp(cumsum(total)) / cummax(...) − 1 )
```

**Position and cost**
```
held_t     = position_{t−1}                    # lag: decided at t−1, earns r_t
turnover_t = |held_t − held_{t−1}|
net_t      = held_t × x_t − turnover_t × (COST_BPS / 10,000)
```

**Volatility targeting**
```
position_t = clip( TARGET_VOL / forecast_vol_t , upper = MAX_LEVERAGE )
```

**Realised volatility and HAR**
```
RV_t = Σ_{d ∈ week t} r_d²
log RV_{t+1} = c + β_d·log RV_t + β_w·mean(log RV, 4w) + β_m·mean(log RV, 13w) + ε
```

**Robust standardisation**
```
z_{i,t} = clip( (x_{i,t} − median_{0:t}(x_i)) / (1.4826 × MAD_{0:t}(x_i)), −4, +4 )
```

**Gold Decoupling Factor**
```
GDF_t = (1 / n_t) Σ_{i ∈ available(t)} sign_i × z_{i,t}
```

**Decoupling residuals**
```
D_struct_t = r_t − f_frozen(X_t)      f fitted ONLY on t < 2022-02, then frozen
D_oos_t    = r_t − f_expanding(X_t)   f refit each t, fitted strictly before t
```

**Supply elasticity with structural break**
```
Δlog Q_t = α + e·Δlog P_t + γ·post22_t + δ·(Δlog P_t × post22_t) + ε_t
e_pre  = e ;  e_post = e + δ ;  δ is the test
```

**Campbell-Thompson out-of-sample R²**
```
R²_OOS = 1 − Σ(y − ŷ)² / Σ(y − ŷ_naive)²      ŷ_naive = expanding mean, shifted
```

**Momentum**
```
mom_t = Σ_{k=0}^{51} r_{t−k}                   # 52-week cumulative log return
gate  = 1 if mom_{t−1} > 0 else 0              # LAGGED
```

**Benjamini-Hochberg FDR** — sort p ascending, `q_(i) = min over j ≥ i of ( p_(j) × n / j )`.

---

## 16. INTERPRETATIONS — what can and cannot be concluded

### 16.1 The decoupling

**Can conclude:** gold's return has exceeded a frozen pre-2022 macro model by 20.5%/yr,
p = 0.0008; the real-yield beta halved and is insignificant; this is robust to HAC lag
choice and stronger excluding 2026.

**Cannot conclude:** that the break is *exactly* February 2022 (the sup-Wald maximum is
elsewhere in 2020–22, Feb 2022 is at the 84th percentile); that the relationship is
permanently broken; that 2026 marks a return to the old regime (p = 0.116 on 7 months).

### 16.2 The silver control

**Can conclude:** silver decoupled contemporaneously and by a statistically
indistinguishable amount; copper and platinum did not; a gold-only mechanism cannot be the
primary driver.

**Cannot conclude:** that central banks were irrelevant (p = 0.413 is failure to reject, not
proof of equality, and 54 months give low power); that gold and silver decoupled for the
*same* reason — silver is 53–61% industrial with by-product supply, so two different
inelastic buyers could produce one signature.

### 16.3 The elasticity break

**Can conclude:** the price elasticity of recycling supply fell significantly
(p = 0.0022) while mine supply (p = 0.164), jewellery demand (p = 0.758) and technology
demand (p = 0.488) show no break; the *level* of recycling is unchanged (p = 0.948), so
this is responsiveness not volume; the rolling elasticity is at its lowest observed value;
it correlates with the decoupling residual (p = 0.0031, R² = 15.7%).

**Cannot conclude:** causation — the elasticity link is contemporaneous; that the supply
break is *significantly different* from the demand break at 5% (triple interaction
p = 0.078, only 10%); that this is unprecedented historically — the rolling window begins in
2016 and cannot reach the 2011–13 peak.

**Economic explanations `[INTERP]`:** a rise in holders' reservation price driven by
sanctions/confiscation risk; a wealth effect (holders richer, less need to monetise);
compositional change in who holds gold. **Statistical explanations:** 18 post-break quarters;
Metals Focus estimates rather than observations; possible revisions.

### 16.4 The forecasting failures

**Can conclude:** across 27 return specifications, both volatility targets, six residual
formulations and two pre-registered hypotheses, nothing forecasts out of sample after FDR
control; no strategy beats buy-and-hold on any sample.

**Cannot conclude:** that no data could ever forecast gold — only that **the public
alternative variables considered in this study, at these frequencies, do not**.

---

## 17. NEGATIVE AND NULL RESULTS — complete register

| # | Test | Result | Script |
|---|---|---|---|
| N1 | Return forecasting, 27 combinations | **0 positive OOS R²** | 05 |
| N2 | Directional accuracy, weekly | below base rate in **every** cell | 07 |
| N3 | Alt data added to HAR | −0.0003 to −0.0047 | 13 |
| N4 | Alt data added to spike AUC | −0.0014 to −0.0176 | 14 |
| N5 | Residual attribution, families | nothing survives FDR post-2022 | 15 |
| N6 | Decoupling predicts returns | best p = 0.056 on **8 effective obs** | 15 |
| N7 | Signals predict next month's residual | incremental −0.024 full; F p = 0.223 post | 15 |
| N8 | Cointegration with official gold levels | EG p = **0.961** | 16 |
| N9 | Cointegration with COFER | EG p = 0.402 | 16 |
| N10 | Johansen, three series | cannot reject r = 0 (26.6 < 29.8) | 16 |
| N11 | Official levels absorbing the dummy | **−13.3%** — the dummy *grows* | 16 |
| N12 | Two horizon-3 survivors | died on non-overlapping quarters (p = 0.71, 0.52) | 17 |
| N13 | Gold-only signals vs gold-specific residual | best q = 0.576 | 18 |
| N14 | Monetary-hedge variables, both metals | nothing survives | 18 |
| N15 | Relative-value strategy | Sharpe −0.46 post-2022 | 19 |
| N16 | Few signals vs many | inconsistent across targets | 20 |
| N17 | Signal-selection "success" | hit rates at/below base rate, R² worse than a constant | 20 |
| N18 | **Pre-registered:** premium explains residual | interaction p = 0.294, wrong sign | 21 |
| N19 | **Pre-registered:** reluctance forecasts | q = 0.203, wrong sign, Sharpe −0.24 | 24 |
| N20 | January seasonality | significant 2010-2026, **absent 1968-2009** | in-session |
| N21 | Any strategy beating buy-and-hold | **none, any sample** | 07–24 |
| N22 | Moreira-Muir volatility management | **wrong sign on gold** — see below | in-session |

**N22 detail `[CODE]`:** corr(lagged vol, return) = **+0.027** pre-2022, **+0.032**
post-2022 — Moreira-Muir requires this **negative**. Return after top-quintile volatility:
**+9.2%/yr** pre-2022, **+24.4%/yr** post-2022. Return after bottom quintile: −2.3%/yr,
+2.2%/yr. Post-2022 upside deviation 10.70% vs downside 10.24%; mean up week +1.866% vs
down week 1.551%; 55.8% of weeks positive. Momentum gate active **87.1%** of the time
post-2022. Max drawdown −43.6% pre-2022, −23.5% post-2022.

`[INTERP]` **The mechanism has the wrong sign for this asset class.** This is distinct from
Cederburg et al. (2020), who show the gains vanish out of sample from costs and estimation
error. Here the premise itself fails.

---

## 18. LIMITATIONS

### 18.1 Sample size and power
54 post-2022 months; 18 post-2022 quarters; 217 post-2022 weeks. Interaction tests are the
claims; subsample coefficients are description. Overlapping windows: the 3-month residual
horizon leaves n_effective = 17–18; the 6-month leaves **8**.

### 18.2 Data limitations
- **Central bank data captures 22–34% of estimated official demand** (WGC's own figure).
- `cb_gold_buying` σ falls **6.79 → 2.85** post-2022 — near-constant regressors cannot explain variance.
- Recycling is **partly estimated by Metals Focus**, not observed, and is revised.
- `india_demand_season` contains **no data** — pure calendar.
- `swap_spread` (`DSWP10`) **dies in 2016**; staleness-capped thereafter.
- Indian premium **retroactively restated January 2025** → attribution only.
- Chinese premium **changes formula 19 April 2016** → post-2016 only.
- LBMA historical prices **removed from Goldhub 18 March 2025** at ICE's request.

### 18.3 Frequency mismatch
Signals are monthly/quarterly; early targets were weekly. `[INTERP]` This was a design error
corrected from script 15 onward, but scripts 05–14 retain it.

### 18.4 Stationarity
Log recycling is I(0), log price I(1) — the levels regression is invalid and its results are
retracted. Gold price and real yield are both I(1) and **not cointegrated** in any period,
so levels regressions between them are spurious; only the first-difference spec is valid,
and its R² is 0.089–0.122.

### 18.5 Look-ahead risk — errors found and fixed `[CODE]`

| Error | Correction | Impact |
|---|---|---|
| Positions × same-week return (scripts 10, 11, 12) | lag one period | Sharpe **1.05 → 0.51** full, **1.57 → 0.94** post-2022 |
| Sharpe on raw not excess returns | subtract DGS3MO | **−0.26** post-2022 |
| Cash earning 0%, leverage free | apply to excess returns | included above |
| `mom_12m` inside the "macro" model | remove | decoupling **+12.5% → +20.5%/yr** |
| Release-lagged signals used for contemporaneous attribution | shift back by lag | specification |
| Family averaging cancelling opposite signs | test individually | specification |
| Log-log levels on I(0)/I(1) | differences | **−325 t/yr retracted** |
| Period-mean vs first/last comparison | first/last | positioning claim reversed |
| Notional OI read as activity | deflate by price | Shanghai **+60% → +42%** real |
| 4-year average volatility read as current | use YTD | **16% → 31.24%** |
| Full-sample quantile for spike labels | trailing 104-week quantile | avoided label leakage |
| Complete-case `dropna` | per-column standardisation | sample **403 → 950 weeks** |
| `dropna(axis=1, how='any')` on CB panel | chain-linking | removed spurious +79% |
| `tic_china` / `tic_india` sign | set to −1 | corrected |
| `(1+log_return).cumprod()` | `exp(cumsum())` | chart only |
| Forward-fill past series death | per-column last-valid cap | removed 10 fabricated years |
| Monthly-average gold vs month-end yield | consistent month-END | mean abs error $1.65 vs $25.92 |

### 18.6 Multiple testing
Roughly **400+ hypothesis tests** across the project. BH-FDR is applied within each screening
family. `[INTERP]` **The residual risk is researcher-level, not model-level:** each new test
was chosen after seeing the previous one fail. Two hypotheses (scripts 21 and 24) were
pre-registered specifically to address this. Five apparent discoveries were found and
falsified within the project.

### 18.7 Model selection bias `[CODE]`
`10_volatility_prediction.py` line ~158: `best_key = ("random_forest", "with_alt_data")` —
chosen **after** seeing out-of-sample scores. Scripts 11 and 12 inherit this choice.
**Not corrected.**

### 18.8 Unjustified hyperparameters `[CODE]`
`TARGET_VOL = 0.15`, `MAX_LEVERAGE = 1.5`, `VOL_WINDOW = 4`, `COST_BPS = 5`,
`MIN_TRAIN = 156`, `REFIT_EVERY = 13`, `SPIKE_QUANTILE = 0.80`, `TRAILING_WINDOW = 104`.
Not tuned, but not justified either.

### 18.9 Causal interpretation
All attribution results are **association**. Official buying and holder reluctance may both
respond to the same sanctions risk; nothing separates them. The elasticity–residual link is
contemporaneous, with the rolling window containing the scored quarter.

### 18.10 Transaction costs
5 bps single-leg, 10 bps two-leg, applied to turnover. **No financing cost on leverage above
1× beyond the excess-return convention; no market impact; no borrow cost for the short leg
in scripts 19 and 24.**

### 18.11 Regime dependence
Every conclusion is conditioned on a 54-month post-break window containing one extraordinary
bull market (+30.5%/yr, the fastest market-era gold rally on record) and one 19.8% drawdown.

---

*Sections 19–25 continue in `KNOWLEDGE_BASE_3.md`.*
