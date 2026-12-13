# PROJECT KNOWLEDGE BASE — Gold, Alternative Data, and the Post-2022 Regime

**Status:** internal technical dossier. Not a report. Not prose for submission.
**Compiled:** 11 August 2026
**Convention:** `[CODE]` = read directly from a script or a results file. `[INTERP]` = my
interpretation, not a computed output. `UNKNOWN` = not established anywhere in the project.

**Sections 1–8 are in this file. Sections 9–25 are in `KNOWLEDGE_BASE_2.md`.**

---

## 1. RESEARCH QUESTION AND PROJECT OBJECTIVE

### 1.1 Exact question, final version

> Can a composite index of alternative data explain and/or forecast gold (XAU/USD) in the
> regime that began in February 2022?

The composite is the **Gold Decoupling Factor (GDF)**.

### 1.2 Motivation

The inverse relationship between gold and US real yields held for roughly two decades and
broke after February 2022 (Russia's invasion of Ukraine and the freezing of Russian FX
reserves). Practitioner consensus attributes the break to central-bank gold accumulation.
The project set out to measure the break and test whether alternative data captures what
replaced the old relationship.

### 1.3 Hypotheses studied

| # | Hypothesis | Outcome |
|---|---|---|
| H1 | Gold's relationship to real yields broke at Feb 2022 | **Supported** |
| H2 | Alternative data forecasts gold returns post-2022 | **Rejected** |
| H3 | Alternative data explains the macro residual post-2022 | **Rejected** |
| H4 | Official (central-bank) demand drives the decoupling | **Not supported** (silver control) |
| H5 | The decoupling is a level shift, not a covariance phenomenon | **Supported** |
| H6 | Official accumulation as a *stock* cointegrates with the decoupling | **Rejected** |
| H7 | The Chinese local premium explains the residual (**pre-registered**) | **Refuted** |
| H8 | Recycling supply elasticity broke at Feb 2022 | **Supported** |
| H9 | Sell-side reluctance forecasts gold (**pre-registered**) | **Refuted** |

### 1.4 Evolution of the question

1. **v1** — Replicate Erb & Harvey (2013) "golden constant"; is gold mean-reverting to CPI?
2. **v2** — Did the gold/real-yield relationship break, and when?
3. **v3** — Build a composite alternative-data index (GDF) to forecast gold.
4. **v4** — Forecasting failed; can alternative data forecast *volatility* instead?
5. **v5** — Volatility failed against a proper HAR benchmark; can alternative data *explain*
   the macro residual rather than forecast returns?
6. **v6** — Attribution failed; is the decoupling even gold-specific? (silver control)
7. **v7** — Not gold-specific; gold is a **stock** market, so what does the *supply* side say?
8. **v8 (final)** — The reservation price of existing holders, measured through recycling
   supply elasticity.

---

## 2. COMPLETE DATASET INVENTORY

### 2.1 Price and macro (core)

| Variable | Source | Frequency | Coverage | Transformation | Units |
|---|---|---|---|---|---|
| `xau_usd` | LBMA Gold Price PM, official JSON | Daily | 1968– | log diff for returns | US$/oz |
| `real_yield_10y` | FRED `DFII10`; Fed GSW `TIPSY10` in scripts 02/02b | Daily | 2003– | first difference | % |
| `nominal_yield_10y` | FRED `DGS10` | Daily | 1962– | level, diff | % |
| `nominal_yield_2y` | FRED `DGS2` | Daily | 1976– | diff of (10Y−2Y) | % |
| `dollar_index` | FRED `DTWEXBGS` | Daily | 2006– | log diff | index |
| `vix` | FRED `VIXCLS` | Daily | 1990– | log diff | index |
| `cpi` | FRED `CPIAUCSL` | Monthly | 1947– | ratio gold/CPI | index |
| `swap_rate_10y` | FRED `DSWP10` | Daily | 2000–2016 | **dead series**, staleness-capped | % |
| `risk_free` | FRED `DGS3MO` | Daily | 1982– | ÷100 ÷ periods/yr | % → per-period |
| `TLT` | Yahoo Finance, `auto_adjust=True` | Daily | 2002– | log diff weekly | US$ |

**Time alignment `[CODE]`:** weekly grid is **W-FRI**; monthly is **ME** (month-end);
quarterly is **QE**. Gold weekly return at date *t* = `log(P_t / P_{t-1})` — the return
realised **during** week *t*.

**Missing-data policy `[CODE]`, `01_data_collection.py`:**
```python
last_valid = {col: merged[col].last_valid_index() for col in merged.columns}
merged = merged.ffill()
for col, last_date in last_valid.items():
    if last_date is not None:
        merged.loc[merged.index > last_date, col] = pd.NA
```
Forward-fill is capped at each column's last valid observation, so a discontinued series
(e.g. `DSWP10`, dead after 2016) cannot be carried forward indefinitely.

### 2.2 Goldhub (World Gold Council) — added late in the project

| Variable | File / page | Frequency | Coverage | Notes |
|---|---|---|---|---|
| Chinese premium/discount | `gold-premiums.xlsx` | Daily | 2003-04-25– | **Formula break 19 Apr 2016**; loader trims to post-2016 by default |
| Indian premium/discount | `gold-premiums.xlsx` | Daily | 2012-01-24– | **Retroactively restated Jan 2025** → attribution only |
| Above-ground stock by holder | `above-ground-gold-stocks.xlsx` | Annual | 2010–2025 | Jewellery / CB / Private Inv / Bars&Coins / ETFs / Other / Total |
| Quarterly demand by sector | Goldhub chart extraction | Quarterly | Q1'10–Q2'26 | Jewellery, Technology, Investment, Central banks |
| Quarterly supply | Goldhub chart extraction | Quarterly | Q1'10–Q2'26 | Mine production, Recycled gold, Net producer hedging |
| Gold price averages, 13 currencies | `Gold_price_averages_...xlsx` | Monthly/Q/A | 1978– | Not yet used in a script |

### 2.3 Preprocessing decisions `[CODE]`

- **Robust standardisation:** expanding **median / MAD × 1.4826**, winsorised at ±4.
  Chosen over expanding mean/std and rolling 5y after `04b_standardisation_choice.py`.
- **Expanding, not rolling:** a rolling window re-centres on the recent past and would
  absorb the post-2022 regime into the baseline — erasing the object of study.
- **Point-in-time activation:** every signal is activated on its **publication date**, not
  its reference-period end, via `asof_weekly()` in `03_gdf_signals.py`.
- **`max_staleness_days`:** a signal older than its cap is set to `NaN` rather than carried.

---

## 3. ALTERNATIVE DATA — ALL 15 SIGNALS

### 3.1 Full inventory `[CODE]`, from `data/clean/gdf_signals_weekly.csv`

| # | Signal | Source | Freq | First obs | n | Release lag (d) | A-priori sign |
|---|---|---|---|---|---|---|---|
| 1 | `gpr` | Caldara–Iacoviello Geopolitical Risk | Daily | 2004-01-02 | 1180 | 0 | +1 |
| 2 | `etf_flow_divergence` | CRSP GLD+IAU shares outstanding | Daily | 2005-02-25 | 1104 | 1 | −1 |
| 3 | `swap_spread` | FRED `DSWP10` / ACM term premium | Daily | 2004-01-02 | 1180 | 1 | +1 |
| 4 | `cftc_positioning` | CFTC Commitments of Traders | Weekly | 2006-06-16 | 1052 | 3 | +1 |
| 5 | `sge_lbma_premium` | Shanghai Gold Exchange vs LBMA | Daily | 2016-12-23 | 503 | 1 | +1 |
| 6 | `news_sentiment` | RavenPack (WRDS Cloud) | Daily | 2004-01-09 | 1177 | 0 | −1 |
| 7 | `news_volume` | RavenPack (WRDS Cloud) | Daily | 2004-01-09 | 1177 | 0 | +1 |
| 8 | `swiss_east_share` | Swiss Federal Customs Administration | Monthly | 2012-03-02 | 711 | 25 | +1 |
| 9 | `cofer_usd_share_chg` | IMF COFER | Quarterly | 2004-01-02 | 1180 | 100 | −1 |
| 10 | `india_demand_season` | Calendar lookup (`INDIA_DEMAND_SEASON[month]`) | — | 2004-01-02 | 1180 | 0 | +1 |
| 11 | `cb_gold_buying` | IMF IRFCL, chain-linked aggregate | Monthly | 2004-01-02 | 1180 | 30 | +1 |
| 12 | `cb_gold_china` | IMF IRFCL, China | Monthly | 2016-08-05 | 523 | 30 | +1 |
| 13 | `cb_gold_india` | IMF IRFCL, India | Monthly | 2008-12-05 | 923 | 30 | +1 |
| 14 | `tic_china` | US Treasury TIC | Monthly | 2004-01-02 | 1172 | 45 | −1 |
| 15 | `tic_india` | US Treasury TIC | Monthly | 2004-01-02 | 1129 | 45 | −1 |

### 3.2 Economic intuition and construction

**`gpr`** — Geopolitical risk raises safe-haven demand. Newspaper-based index, daily,
activated same-day (already public).

**`etf_flow_divergence`** — Western ETF investors *not* buying while gold rises is the
decoupling signature. Built on **shares outstanding**, not AUM, so it is price-independent.
Sign is **−1**: weaker flows = more decoupling.

**`swap_spread`** — 10Y swap spread / term premium as fiscal-and-duration stress, part of
the debasement narrative.

**`cftc_positioning`** — Speculative net length. **Sign ambiguous by construction**:
speculators react to price as well as anticipating it, so a crowded long reads as either
momentum (+) or reversal risk (−). Set to +1 but flagged; kept as a standalone feature in
`05_forecasting.py` so a model can learn its true sign.

**`cb_gold_buying`** — Chain-linked aggregate over 8 countries (CHN, IND, TUR, POL, SGP,
QAT, KAZ, CZE), 12-month % change. **Chain-linking is essential**: countries enter the IMF
panel at different dates, so a naive sum jumps when a new reporter appears. An earlier
version using `dropna(axis=1, how='any')` collapsed the basket to the Czech Republic alone
and produced a spurious +79% "growth".

**`cofer_usd_share_chg`** — 4-quarter change in the USD share of allocated FX reserves. The
most direct available measure of de-dollarisation. Level: 71.2% (2000) → 57.1% (2026Q1).

**`tic_china` / `tic_india`** — Foreign holdings of US Treasuries, 12-month % change. The
mirror image of the gold thesis: reserve managers rotating **out** of US paper. Sign is
**−1** (a fall is the gold-supportive signal). This sign was **initially inverted** and
corrected.

**`swiss_east_share`** — Share of Swiss refinery gold exports going to China, Hong Kong and
India. Built from ~600 MB of nested Swiss customs zips, commodity code WA2 = 13.2.

**`india_demand_season`** — **A pure calendar lookup**, `INDIA_DEMAND_SEASON[d.month]`.
Contains **zero data**. `[INTERP]` This should be treated as a control variable, not a
signal; it produced a spurious *t* = 5.89 in script 17 that vanished on non-overlapping
sampling.

### 3.3 Retained vs rejected

`[INTERP]` No signal was ever *removed* from the panel. Two were excluded from the composite:

| Signal | Status | Reason |
|---|---|---|
| `cb_gold_china`, `cb_gold_india` | **Excluded from composite** | Double-counted inside `cb_gold_buying`; `COMPOSITE_EXCLUDE` in `04_gdf_construction.py` |
| All 15 | **Retained in the panel** | Every one is reported, including those that never worked |

### 3.4 Signals that ever produced a surviving result

| Signal | Where | Result |
|---|---|---|
| `swiss_east_share` | Script 18, pre-2022, gold-specific residual | β_std = +0.259, q = 0.031 |
| `cofer_usd_share_chg` | Script 18, pre-2022, gold-specific residual | β_std = +0.136, q = 0.074 |
| `etf_flow_divergence` | Script 19, full sample, gold−silver spread | β_std = +0.164, q = 0.010, R² = 0.027 |
| `cftc_positioning` | Script 17, pre-2022 | q = 0.003–0.034 |

**All four are pre-2022 or full-sample. Nothing survives FDR post-2022 anywhere.**

### 3.5 The data-coverage problem `[CODE]` + WGC disclosure

My 7–8 country IRFCL basket captures **178–262 t/yr**. WGC reports **>1,000 t/yr** globally.
WGC states IMF IFS data covered **34% of its official-sector demand estimate for 2024, 22%
in Q1**. Widening to 27 countries changed almost nothing (198–262 t/yr), so this is a
**declared-vs-estimated** gap, not a country-selection error.

`[CODE]` Variance collapse: `cb_gold_buying` σ = **6.79 pre-2022 → 2.85 post-2022**. A
near-constant regressor cannot explain variance by construction.

---

## 4. GOLD DECOUPLING FACTOR (GDF)

### 4.1 Definition `[CODE]`, `04_gdf_construction.py`

Equal-weighted composite of sign-adjusted, robustly standardised signals:

```
z_{i,t} = clip( (x_{i,t} − median_{0:t}(x_i)) / (1.4826 × MAD_{0:t}(x_i)), −4, +4 )

GDF_t   = (1 / n_t) × Σ_{i ∈ available(t)} sign_i × z_{i,t}
```

where `n_t` = number of signals available at *t*, subject to `MIN_SIGNALS_FOR_COMPOSITE`.

### 4.2 Design decisions

- **Per-column standardisation, not complete-case.** Complete-case `dropna` cut the sample
  from **950 → 403 weeks**.
- **Average over available signals**, not all signals — one short series (central-bank gold
  starts 2016) would otherwise truncate the whole panel.
- **PCA rejected on evidence.** `04_gdf_construction.py` runs a PCA viability test; the
  expanding-window PCA and Elastic-Net variants produced **n = 0 usable observations**
  (`gdf_diagnostics.csv`).

### 4.3 Variants tested and results `[CODE]`

`results/gdf_diagnostics.csv` — correlation with next-week return:

| Variant | Full | Pre-2022 | Post-2022 |
|---|---|---|---|
| `gdf_ew` | −0.0250 (n=1077) | −0.0400 (n=845) | −0.0057 (n=232) |
| `gdf_pca_oos` | n = 0 | n = 0 | n = 0 |
| `gdf_enet_oos` | n = 0 | n = 0 | n = 0 |

`results/gdf_standardisation_comparison.csv`:

| Method | Drift range | pre r | pre p | post r | post p |
|---|---|---|---|---|---|
| expanding mean/std | 2.004 | +0.036 | 0.328 | +0.160 | **0.016** |
| **expanding median/MAD** (chosen) | **1.561** | −0.028 | 0.459 | −0.087 | 0.189 |
| rolling 5y mean/std | 2.244 | +0.036 | 0.326 | +0.135 | **0.041** |

`[INTERP]` The chosen method has the **lowest drift** but the **weakest correlation**. The
mean/std variants score better on correlation partly because outliers inflate the scale and
create apparent signal. Choosing on correlation would have been selecting on the outcome.

### 4.4 GDF as a predictor — every place it was tested

| Test | Script | Result |
|---|---|---|
| Correlation with next-week return | 04 | −0.006 post-2022 |
| Incremental OOS R² vs controls | 05 | **negative at every horizon** |
| Added to HAR volatility | 13 | 0.2686 vs 0.2689 (−0.0003) |
| Added to spike classification | 14 | 0.7213 vs 0.7389 (−0.018) |
| vs gold-specific residual | 18 | β_std = −0.087, p = 0.414 |
| vs gold−silver spread, predictive | 19 | β_std = −0.198, q = 0.085, **wrong sign** |

### 4.5 Limits `[INTERP]`

The GDF averages fifteen flow measures. Flows are ~2.2% of a 219,891 t stock. The index is
internally coherent and correctly built; it measures the wrong quantity for the question.

---

## 5. METHODOLOGY

### 5.1 Erb & Harvey replication — `02_baseline_erb_harvey.py`

| | |
|---|---|
| **Objective** | Test the "golden constant": does gold mean-revert to CPI? |
| **Spec 1** | `log(real gold price) ~ real_yield` — replication |
| **Spec 2** | + dollar index — extension |
| **Spec 3** | First differences — spurious-regression robustness |
| **Frequency** | Monthly |
| **Metrics** | R², Chow F, ADF, Engle-Granger |

### 5.2 Structural break tests — `02b_structural_break_tests.py`

ADF unit-root; Engle-Granger cointegration; **endogenous sup-Wald scan** over all candidate
break dates; rolling R²; VAR in differences with Granger causality.

### 5.3 Walk-forward forecasting — `05_forecasting.py`

| | |
|---|---|
| **Target** | `gold_ret.shift(-1).rolling(h).sum().shift(-(h-1))` — forward *h*-week return |
| **Horizons** | 1, 4, 13, 26 weeks |
| **Models** | Ridge (`RidgeCV`, α ∈ logspace(−3,3,13)), Random Forest, XGBoost |
| **Feature sets** | controls only / + GDF / + all signals |
| **Validation** | Expanding window, training cut at `i − horizon` |
| **Metric** | Campbell-Thompson OOS R² vs expanding mean |
| **Guards** | `MIN_SIGNAL_HISTORY = 2010-01-01`; effective-*n* floor |

`[CODE]` The training cut at `i − horizon` is essential: the target for week *i* is only
observed *h* weeks later, so training on it would be look-ahead.

### 5.4 HAR volatility — `13_har_volatility.py`

```
RV_t     = Σ (daily log returns)²  within week t
log RV_t = log(RV_t)
y_t      = log RV_{t+1}

log RV_{t+1} = c + β_d·log RV_t + β_w·mean(log RV, 4w) + β_m·mean(log RV, 13w) + ε
```

Estimated on **log** realised variance (RV is right-skewed). Expanding-window OLS, refit
every week. Benchmarks: expanding mean **and** random walk.

### 5.5 Decoupling residual — `15`, `17`, `18`, `21`, `24`

Two residuals, deliberately:

```
D_struct_t = r_t − f_frozen(X_t)     coefficients fitted ONLY on t < Feb-2022, then frozen
D_oos_t    = r_t − f_expanding(X_t)  refit each month, always fitted strictly before t
```

`[INTERP]` A continuously re-estimated model absorbs the new regime into its own
coefficients and erases the decoupling. `D_struct` is for measurement; `D_oos` is for any
predictive question, where `D_struct` would leak.

**Macro specifications:**

| Name | Variables |
|---|---|
| `pure_macro` (final) | Δreal yield, Δbreakeven, Δdollar, Δcurve, Δlog VIX |
| `macro_plus_momentum` (script 15) | the above **+ 12-month gold momentum** |

`[INTERP]` `mom_12m` is gold's own persistence, not a macro driver. Including it subtracts
the slow unexplained strength the thesis is about.

### 5.6 Supply elasticities — `22`, `23`

`[CODE]` ADF establishes the specification:

| Series | Level p | Diff p | Order |
|---|---|---|---|
| log recycling | **0.0312** | 0.0590 | **I(0)** |
| log price | 0.9903 | 0.0000 | I(1) |
| log mine | 0.1426 | 0.0001 | I(1) |

Log recycling is stationary, log price is not → a **log-log levels regression is
mis-specified**. Everything is estimated in **differences**:

```
Δlog Q_t = α + e·Δlog P_t + γ·post22_t + δ·(Δlog P_t × post22_t) + ε_t
```

δ is the claim. HAC, maxlags = 4.

### 5.7 Multiple testing

Benjamini-Hochberg FDR, applied **within** each family of hypotheses screened together
(by target × period × test block), not globally. Raw *p* and *q* both reported.

---

## 6. ALL EXPERIMENTS PERFORMED

| # | Script | Hypothesis | Method | Result | Decision |
|---|---|---|---|---|---|
| 01 | `01_data_collection.py` | — | FRED + LBMA ingestion | Panel built | **Infrastructure** |
| 02 | `02_baseline_erb_harvey.py` | Gold mean-reverts to CPI | 3 OLS specs + Chow | Break confirmed | **Retained** |
| 02b | `02b_structural_break_tests.py` | The regression is not spurious | ADF, EG, sup-Wald, VAR | Not cointegrated | **Retained** |
| 02c | `02c_data_audit_and_rerun.py` | Provenance audit | Two alignments A/B | Month-END adopted | **Retained** |
| 03 | `03_gdf_signals.py` | 15 signals are constructible point-in-time | `asof_weekly` | Panel built | **Retained** |
| 03b | `03b_wrds_etf_flows.py` | ETF flows via CRSP | Share-based flows | Built | **Retained** |
| 03c | `03c_swiss_exports.py` | Swiss East share | Customs pipeline | Built | **Retained** |
| 03d | `03d_ravenpack_*.py` | News sentiment/volume | WRDS Cloud, `GOLD_ID = 9768FE` | Built | **Retained** |
| 04 | `04_gdf_construction.py` | A common factor exists | PCA viability + EW composite | **PCA rejected**, EW kept | **Retained** |
| 04b | `04b_standardisation_choice.py` | Standardisation matters | 3 methods compared | median/MAD chosen | **Retained** |
| 05 | `05_forecasting.py` | Alt data forecasts returns | Walk-forward, 3 models × 4 horizons | **0/27 positive** | **Rejected** |
| 06 | `06_shap_attribution.py` | Which theory dominates? | SHAP TreeExplainer | Shares shift | **Exploratory** |
| 07 | `07_backtest.py` | Signals beat buy-and-hold weekly | Walk-forward long/flat | No | **Rejected** |
| 07b | `07b_backtest_monthly.py` | Same, monthly | Walk-forward long/flat | Mixed, hit rate < base | **Rejected** |
| 08 | `08_safe_haven_test.py` | Gold's safe-haven role changed | Baur-McDermott quantiles | Treasury flip | **Retained** |
| 09 | `09_msvar_regime.py` | Regimes are identifiable | Johansen, VAR, MarkovRegression | Regimes found | **Exploratory** |
| 10 | `10_volatility_prediction.py` | Alt data forecasts volatility | RF/Ridge walk-forward | Apparent gain | **Superseded by 13** |
| 11 | `11_combined_strategy.py` | Combining findings raises Sharpe | 5 strategies | No | **Rejected** |
| 12 | `12_ablation_test.py` | Which ingredient works? | 5-variant ablation | Alt data ≈ 0 | **Retained** |
| 13 | `13_har_volatility.py` | Alt data beats HAR | HAR + alt variants | **−0.002** | **Rejected** |
| 14 | `14_volatility_spikes.py` | Alt data predicts vol spikes | Walk-forward logistic, AUC | **−0.005 to −0.013** | **Rejected** |
| 15 | `15_decoupling_residual.py` | Alt data explains the residual | 2 residuals, families, FDR | Nothing survives | **Rejected** |
| 16 | `16_decoupling_levels.py` | Official stock cointegrates | EG + Johansen | **No cointegration** | **Rejected** |
| 17 | `17_residual_attribution_corrected.py` | Same, with 3 errors fixed | Individual signals, econ dating | 2 survivors → killed | **Rejected** |
| 18 | `18_gold_specific_vs_monetary.py` | Gold-only signals explain the gold-only residual | Silver-adjusted target | Nothing post-2022 | **Rejected** |
| 19 | `19_gold_relative_value.py` | Signals predict gold−silver | Walk-forward spread | Sharpe −0.46 post-2022 | **Rejected** |
| 20 | `20_signal_selection_oos.py` | Few good signals beat many | Selection ≤2015, eval 2016-26 | Inconsistent | **Rejected** |
| 21 | `21_local_premium_test.py` | **Pre-registered:** China premium explains residual | Attribution + predictive | Interaction p = 0.294 | **Refuted** |
| 22 | `22_recycling_elasticity.py` | Recycling elasticity broke | Differences + interaction | **p = 0.0022** | **RETAINED** |
| 23 | `23_elasticity_asymmetry.py` | Only the sell side broke | 3 controls + triple interaction | Confirmed | **RETAINED** |
| 24 | `24_sell_side_signal.py` | **Pre-registered:** reluctance forecasts | Lagged, FDR, traded | q = 0.203, wrong sign | **Refuted** |

---

## 7. PREDICTION EXPERIMENTS

### 7.1 Gold return prediction — `05_forecasting.py` `[CODE]`

**Result: 0 of 27 model × horizon × period combinations produced a positive OOS R².**

Incremental value of alternative data over controls (`forecasting_incremental_value.csv`),
selected rows:

| Horizon | Model | Period | Controls only | +GDF | +All signals | GDF gain | Signals gain |
|---|---|---|---|---|---|---|---|
| 1w | RF | full | −0.0160 | −0.0199 | −0.0069 | −0.0039 | +0.0091 |
| 1w | RF | post-2022 | −0.0244 | −0.0343 | −0.0151 | −0.0098 | +0.0093 |
| 1w | Ridge | full | −0.0009 | −0.0034 | −0.0458 | −0.0025 | −0.0449 |
| 1w | XGB | full | −0.0973 | −0.0906 | −0.0971 | +0.0067 | +0.0002 |
| 4w | RF | post-2022 | −0.0288 | −0.0608 | +0.0110 | −0.0320 | **+0.0398** |
| 13w | Ridge | full | −0.0438 | −0.0584 | −0.3278 | −0.0145 | **−0.2840** |
| 13w | Ridge | pre-2022 | −0.0588 | −0.0629 | −0.4145 | −0.0041 | **−0.3557** |
| 26w | XGB | full | −0.1677 | −0.2004 | −0.0646 | −0.0327 | +0.1031 |

`[INTERP]` Every "controls only" figure is already negative — the macro controls alone do
not beat the expanding mean. Adding signals mostly makes it worse, catastrophically so for
Ridge at long horizons where overlapping windows destroy the effective sample.

### 7.2 Direction prediction `[CODE]`

`07_backtest.py`, weekly:

| Period | Unconditional up-rate | erb_harvey | momentum_valuation | full_with_altdata |
|---|---|---|---|---|
| full (644w) | 54.7% | 50.9% (−3.7) | 48.9% (−5.7) | 49.4% (−5.3) |
| pre-2022 (427w) | 53.2% | 50.4% (−2.8) | 49.6% (−3.5) | 49.6% (−3.5) |
| post-2022 (217w) | **57.6%** | 52.1% (−5.5) | 47.5% (−10.1) | 48.8% (−8.8) |

`07b_backtest_monthly.py`: unconditional up-months **54.1%**; erb_harvey 52.0% (−2.0),
momentum_valuation 55.4% (**+1.4**), full_with_altdata 52.0% (−2.0), momentum_rule_12m
52.7% (−1.4).

**Every weekly cell is below the base rate.** The only positive edge anywhere is
`momentum_valuation` monthly at +1.4pp.

### 7.3 Volatility prediction

**`10_volatility_prediction.py` `[CODE]` — OOS R² vs expanding mean:**

| Model | Features | Period | OOS R² | corr |
|---|---|---|---|---|
| ridge | baseline vol only | post-2022 | −0.013 | 0.055 |
| ridge | with alt data | full | +0.004 | 0.167 |
| ridge | with alt data | post-2022 | −0.043 | 0.047 |
| RF | baseline vol only | full | +0.014 | 0.157 |
| RF | baseline vol only | post-2022 | **−0.063** | 0.026 |
| RF | with alt data | full | +0.038 | 0.224 |
| RF | with alt data | post-2022 | **+0.030** | 0.235 |

`[INTERP]` This is the +0.030 vs −0.063 result that appeared to show alt data working. It is
**an artefact of a weak benchmark** — see 7.4.

**`13_har_volatility.py` `[CODE]` — the proper benchmark:**

| Spec | Period | R² vs mean | R² vs random walk |
|---|---|---|---|
| **HAR (Corsi 2009)** | full | **0.2689** | 0.3813 |
| HAR | pre-2022 | 0.2853 | 0.3911 |
| HAR | post-2022 | 0.2240 | 0.3548 |
| HAR + news volume | full | 0.2667 (**−0.0022**) | 0.3794 |
| HAR + GPR | full | 0.2673 (−0.0016) | 0.3799 |
| HAR + GDF | full | 0.2686 (−0.0003) | 0.3810 |
| HAR + news + sentiment | full | 0.2668 (−0.0021) | 0.3795 |
| HAR + all news/alt | full | 0.2642 (**−0.0047**) | 0.3773 |

**Every alternative-data variant is worse than plain HAR at every horizon and period.**

### 7.4 Spike prediction — `14_volatility_spikes.py` `[CODE]`

Target: next week's realised variance above a **trailing** 104-week 80th percentile.
Metric: AUC.

| Spec | Full | Pre-2022 | Post-2022 |
|---|---|---|---|
| **HAR only** | **0.6873** | 0.6609 | **0.7389** |
| HAR + news level | 0.6826 (−0.0047) | 0.6578 | 0.7375 (−0.0014) |
| HAR + news CHANGE | 0.6854 (−0.0019) | 0.6574 | 0.7393 (+0.0004) |
| HAR + GPR change | 0.6832 (−0.0041) | 0.6547 | 0.7382 (−0.0007) |
| HAR + GDF | 0.6835 (−0.0038) | 0.6605 | 0.7213 (−0.0176) |
| HAR + all shocks | 0.6739 (**−0.0134**) | 0.6395 | 0.7420 (+0.0031) |

Spike rate: 22.3% full, 20.0% pre-2022, 28.1% post-2022.

### 7.5 Residual explanation

**Script 15 (families, `macro_plus_momentum` residual) `[CODE]`:**

Adjusted R² of the 5-family model: pre-2022 **0.0954**, post-2022 **0.0032**, full 0.0444.
Recovered raw R²: pre-2022 **12.4%**, post-2022 **9.7%** — the collapse in *adjusted* R² is
almost entirely the degrees-of-freedom penalty (5 regressors on 54 months costs 0.094).

Standardised coefficients, demeaned target:

| Period | Family | β_std | t | p | q (FDR) |
|---|---|---|---|---|---|
| pre-2022 | investment_flows | +0.200 | +3.40 | 0.001 | **0.005** |
| pre-2022 | geopolitical | **−0.271** | −3.15 | 0.002 | **0.008** |
| pre-2022 | physical_asian | +0.114 | +1.69 | 0.091 | 0.196 |
| post-2022 | us_fiscal_stress | −0.305 | −2.14 | 0.033 | 0.121 |
| post-2022 | official_demand | +0.132 | +1.19 | 0.233 | 0.436 |
| post-2022 | geopolitical | −0.058 | −0.30 | 0.764 | 0.818 |

**Nothing survives FDR post-2022.** Note `geopolitical` is **negative** pre-2022.

**Script 15 Part A2, interaction `[CODE]` (`decoupling_partA2_interaction.csv`):**

| Family | β pre | δ post | t | p | q |
|---|---|---|---|---|---|
| official_demand | −0.0011 | +0.0193 | 1.240 | 0.215 | 0.358 |
| investment_flows | +0.0098 | −0.0132 | −1.288 | 0.198 | 0.358 |
| physical_asian | +0.0070 | +0.0035 | 0.231 | 0.817 | 0.817 |
| geopolitical | −0.0156 | +0.0107 | 0.628 | 0.530 | 0.663 |
| us_fiscal_stress | −0.0004 | −0.0300 | −2.080 | 0.038 | 0.188 |

Joint F(all interactions = 0) = **2.227**.

**Script 15 Part B, does the decoupling predict returns `[CODE]`:**

| Horizon | Period | n | n_eff | β | t | p | R² | q |
|---|---|---|---|---|---|---|---|---|
| 1m | full | 162 | 162 | −0.0019 | −0.517 | 0.605 | 0.0013 | 0.857 |
| 1m | post-2022 | 53 | 53 | +0.0021 | +0.367 | 0.714 | 0.0023 | 0.857 |
| 3m | full | 160 | 53 | −0.0005 | −0.065 | 0.948 | 0.0000 | 0.948 |
| 6m | full | 157 | 26 | −0.0138 | −1.541 | 0.123 | 0.0103 | 0.370 |
| 6m | post-2022 | 48 | **8** | −0.0355 | −1.909 | 0.056 | 0.0676 | 0.337 |

`[INTERP]` The only p < 0.10 rests on **8 effective observations**.

**Script 15 Part C, do signals predict next month's residual `[CODE]`:**

| Period | n | adj R² persistence only | adj R² with signals | Incremental | F | p |
|---|---|---|---|---|---|---|
| full | 185 | +0.0053 | −0.0186 | **−0.0239** | 0.386 | 0.858 |
| post-2022 | 54 | −0.0120 | +0.0868 | +0.0988 | 1.454 | 0.223 |

**Script 17, corrected `[CODE]`** — decoupling magnitude by macro spec:

| Spec | In-sample R² | Post-2022 decoupling | t | p |
|---|---|---|---|---|
| `pure_macro` | 0.377 | **+20.49%/yr** | +3.35 | **0.0008** |
| `macro_plus_momentum` | 0.404 | +12.52%/yr | +1.91 | 0.0560 |

148 univariate tests run. Survivors at q < 0.10, `pure_macro`, **post-2022**:

| Signal | Horizon | n_eff | β_std | t | p | q | R² |
|---|---|---|---|---|---|---|---|
| `india_demand_season` | 3m | 18 | +0.450 | +5.89 | <0.0001 | <0.0001 | 0.202 |
| `tic_india` | 3m | 17 | +0.387 | +3.39 | 0.0007 | 0.0063 | 0.150 |

**Both killed by the non-overlapping check `[CODE]`:**

| Signal | Rolling 3m windows | **Non-overlapping quarters** |
|---|---|---|
| `india_demand_season` | p < 0.0001 | **p = 0.7148** |
| `tic_india` | p = 0.0007 | **p = 0.5150** |

And the seasonal pattern exists in **neither** period at monthly frequency (pre-2022
p = 0.571, post-2022 p = 0.284).

**Script 18 Part 2 `[CODE]`, gold-only signals vs the gold−silver residual:**

*pre-2022 (n = 175):*

| Signal | β_std | t | p | q | R² |
|---|---|---|---|---|---|
| `swiss_east_share` | **+0.259** | +2.85 | 0.0044 | **0.0308** | 0.067 |
| `cofer_usd_share_chg` | **+0.136** | +2.31 | 0.0211 | **0.0740** | 0.018 |
| `cb_gold_buying` | +0.050 | +0.82 | 0.411 | 0.690 | 0.003 |
| `tic_india` | −0.032 | −0.76 | 0.446 | 0.690 | 0.001 |
| `etf_flow_divergence` | +0.037 | +0.63 | 0.529 | 0.690 | 0.001 |
| `tic_china` | +0.014 | +0.42 | 0.677 | 0.690 | 0.000 |
| `gdf_ew` | +0.026 | +0.40 | 0.690 | 0.690 | 0.001 |

*post-2022 (n = 54):*

| Signal | β_std | t | p | q | R² |
|---|---|---|---|---|---|
| `tic_india` | −0.254 | −1.85 | 0.0640 | 0.576 | 0.065 |
| `swiss_east_share` | −0.081 | −1.11 | 0.269 | 0.747 | 0.007 |
| `gdf_ew` | −0.087 | −0.82 | 0.414 | 0.747 | 0.008 |
| `tic_china` | −0.083 | −0.79 | 0.429 | 0.747 | 0.007 |
| `cb_gold_china` | +0.067 | +0.57 | 0.571 | 0.747 | 0.004 |
| `cofer_usd_share_chg` | −0.072 | −0.47 | 0.637 | 0.747 | 0.005 |
| `cb_gold_buying` | **−0.050** | −0.46 | 0.643 | 0.747 | **0.003** |
| `sge_lbma_premium` | −0.051 | −0.37 | 0.714 | 0.747 | 0.003 |
| `etf_flow_divergence` | +0.063 | +0.32 | 0.747 | 0.747 | 0.004 |

`[INTERP]` This is the **fairest test the project's own thesis was given**: the gold−silver
residual isolates everything gold did that silver did not, which is the only channel through
which official reserve demand can operate. Central-bank buying scores R² = 0.003.

Also `[CODE]`: `cb_gold_buying` vs the **gold** residual pre-2022 is **negative and
significant**: β_std = −0.130, t = −2.72, p = 0.0065, q = 0.045.

**Script 21, pre-registered `[CODE]`:**

Contemporaneous, post-2022 (n = 54): `in_level` β_std = +0.270, p = 0.023, **q = 0.134**;
`cn_minus_in` β_std = −0.279, p = 0.038, q = 0.134; `cn_level` β_std = −0.148, p = 0.239.
**Nothing survives FDR.**

Predictive, post-2022: `cn_chg12` β_std = −0.225, p = 0.091, q = 0.233. Nothing survives.

Interaction — **the actual pre-registered claim**:

| Variable | β pre | δ post | t | p |
|---|---|---|---|---|
| `cn_level` | +0.00004 | −0.00038 | −1.05 | **0.294** |
| `cn_chg12` | −0.00006 | −0.00033 | −0.97 | **0.331** |

**Not significant, and negative — the opposite sign to the prediction.**

**Script 24, pre-registered `[CODE]`:**

| Target | Period | Best signal | β_std | p | q |
|---|---|---|---|---|---|
| gold return | full | etf | +0.061 | 0.201 | 0.397 |
| gold return | post-2022 | prem_chg12 | −0.108 | 0.388 | 0.771 |
| residual | full | prem_chg12 | −0.096 | 0.379 | 0.850 |
| residual | post-2022 | reluctance | **−0.245** | 0.125 | 0.203 |

**Nothing survives FDR. All post-2022 signs are negative — opposite to the prediction.**

### 7.6 Weekly vs monthly

| | Weekly (`07`) | Monthly (`07b`) |
|---|---|---|
| Sample | 644 weeks | 148 months |
| Best post-2022 Sharpe | buy_and_hold **1.133** | full_with_altdata **1.167** |
| Hit rate vs base | all below | momentum_valuation +1.4pp |

`[INTERP]` The monthly `full_with_altdata` Sharpe of 1.167 vs 0.965 for buy-and-hold is the
single most favourable number in the project. Its hit rate is **52.0% against a 54.1% base
rate**, so it is not directional skill — it was out of the market during bad months on 50
observations. **Do not present it as a positive result.**

---

## 8. TRADING STRATEGIES

### 8.1 Conventions `[CODE]` — after correction

- Positions **lagged one period**: a weight formed with information through *t* earns the
  return of *t+1*.
- Positions applied to **excess returns** (`gold − DGS3MO`), so idle cash earns the bill rate
  and leverage pays to finance itself.
- Costs: **5 bps** single-leg (scripts 07–12), **10 bps** two-leg (19, 24).
- Risk statistics on excess returns; growth statistics (CAGR, drawdown) on total returns.

### 8.2 Weekly backtest — `07_backtest.py` `[CODE]`

| Period | Strategy | n | Total ret | CAGR | Vol | **Sharpe** | Max DD |
|---|---|---|---|---|---|---|---|
| full | **buy_and_hold** | 644 | 294.2% | 11.71% | 14.48% | **0.632** | −23.7% |
| full | erb_harvey | 644 | 159.1% | 7.99% | 10.98% | 0.525 | −21.8% |
| full | momentum_valuation | 644 | 84.4% | 5.06% | 9.94% | 0.304 | −25.7% |
| full | full_with_altdata | 644 | 56.8% | 3.70% | 10.05% | **0.170** | −26.1% |
| full | full_with_altdata_gross | 644 | 73.6% | 4.55% | 10.05% | 0.252 | −24.9% |
| pre-2022 | buy_and_hold | 427 | 57.7% | 5.70% | 13.87% | 0.348 | −23.7% |
| pre-2022 | full_with_altdata | 427 | 0.1% | 0.01% | 8.53% | **−0.082** | −23.3% |
| post-2022 | **buy_and_hold** | 217 | 150.0% | 24.55% | 15.58% | **1.133** | −17.0% |
| post-2022 | erb_harvey | 217 | 107.7% | 19.14% | 12.35% | 1.070 | −10.1% |
| post-2022 | momentum_valuation | 217 | 58.7% | 11.70% | 12.04% | 0.563 | −13.8% |
| post-2022 | full_with_altdata | 217 | 56.7% | 11.36% | 12.52% | 0.517 | −22.0% |

Turnover of the full model: **16.4× per year**, cost drag **0.82%/yr**, average time
invested **48.1%**.

### 8.3 Monthly backtest — `07b_backtest_monthly.py` `[CODE]`

| Period | Strategy | n | Total ret | CAGR | Vol | **Sharpe** | Max DD |
|---|---|---|---|---|---|---|---|
| full | **buy_and_hold** | 148 | 261.2% | 10.98% | 14.47% | **0.586** | −20.1% |
| full | full_with_altdata | 148 | 129.6% | 6.97% | 10.44% | 0.460 | −21.3% |
| full | momentum_rule_12m | 148 | 141.6% | 7.41% | 12.37% | 0.422 | −19.3% |
| full | erb_harvey | 148 | 117.6% | 6.51% | 11.84% | 0.369 | −19.3% |
| full | momentum_valuation | 148 | 110.4% | 6.22% | 11.48% | 0.357 | −24.5% |
| pre-2022 | buy_and_hold | 98 | 58.6% | 5.81% | 13.59% | 0.362 | −20.1% |
| pre-2022 | full_with_altdata | 98 | −2.5% | −0.31% | 7.68% | **−0.134** | −21.3% |
| post-2022 | **full_with_altdata** | 50 | 135.5% | 22.82% | 13.91% | **1.167** | −13.0% |
| post-2022 | momentum_valuation | 50 | 108.0% | 19.22% | 13.67% | 0.970 | −13.0% |
| post-2022 | buy_and_hold | 50 | 127.8% | 21.85% | 16.00% | 0.965 | −15.6% |
| post-2022 | momentum_rule_12m | 50 | 109.2% | 19.38% | 15.12% | 0.886 | −13.0% |
| post-2022 | erb_harvey | 50 | 95.9% | 17.51% | 13.37% | 0.884 | −12.8% |

Turnover: erb_harvey 5.6×/yr, momentum_valuation 5.7×, full_with_altdata 4.1×,
momentum_rule_12m 2.0×. Invested: 58.8%, 56.8%, 45.3%, 64.9%.

### 8.4 Volatility-managed — `10_volatility_prediction.py` `[CODE]`

Position = `TARGET_VOL / forecast_vol`, capped at `MAX_LEVERAGE = 1.5`, `TARGET_VOL = 0.15`.

| Period | Strategy | n | Total ret | CAGR | Vol | Sharpe | Max DD |
|---|---|---|---|---|---|---|---|
| full | buy_and_hold | 751 | 188.5% | 7.61% | 15.29% | 0.372 | −40.7% |
| full | vol_managed | 750 | 247.5% | 9.02% | 17.09% | **0.409** | −39.4% |
| pre-2022 | buy_and_hold | 534 | 12.1% | 1.12% | 15.17% | 0.035 | −40.7% |
| pre-2022 | vol_managed | 533 | 23.6% | 2.09% | 16.50% | 0.090 | −39.4% |
| post-2022 | **buy_and_hold** | 217 | 157.2% | 25.41% | 15.48% | **1.186** | −17.0% |
| post-2022 | vol_managed | 217 | 181.0% | 28.10% | 18.36% | 1.115 | −23.3% |

Average exposure **1.15×**, turnover **2.3×/yr**.

`[INTERP]` The full-sample Sharpe edge (0.409 vs 0.372) comes with **higher** volatility
(17.1% vs 15.3%) and average leverage above 1. It is leverage in a rising market, not timing.

### 8.5 Combined strategies — `11_combined_strategy.py` `[CODE]`

| Period | Strategy | n | Total ret | CAGR | Vol | Sharpe | Max DD |
|---|---|---|---|---|---|---|---|
| full | A_gold_buy_hold | 751 | 178.8% | 7.36% | 15.26% | 0.357 | −40.7% |
| full | **B_gold_vol_managed** | 751 | 247.6% | 9.01% | 17.08% | **0.408** | −39.4% |
| full | C_vol_plus_momentum | 751 | 162.2% | 6.90% | 14.03% | 0.358 | −32.5% |
| full | D_gold_tsy_risk_parity | 751 | 47.1% | 2.71% | 15.53% | 0.066 | −46.1% |
| full | E_all_combined | 751 | 45.7% | 2.64% | 13.45% | 0.071 | −51.3% |
| pre-2022 | A | 534 | 8.4% | 0.79% | 15.13% | 0.013 | −40.7% |
| pre-2022 | E_all_combined | 534 | 27.8% | 2.42% | 12.70% | **0.142** | −24.5% |
| post-2022 | **A_gold_buy_hold** | 217 | 157.2% | 25.41% | 15.48% | **1.186** | −17.0% |
| post-2022 | B_gold_vol_managed | 217 | 181.0% | 28.10% | 18.36% | 1.115 | −23.3% |
| post-2022 | C_vol_plus_momentum | 217 | 137.8% | 23.07% | 16.93% | 0.973 | −26.2% |
| post-2022 | D_gold_tsy_risk_parity | 217 | 25.8% | 5.66% | 16.04% | 0.077 | −37.2% |
| post-2022 | E_all_combined | 217 | 14.0% | 3.19% | 15.17% | **−0.075** | −43.1% |

### 8.6 Relative value — `19_gold_relative_value.py` `[CODE]`

| Period | Strategy | n | CAGR | Vol | Sharpe | Max DD |
|---|---|---|---|---|---|---|
| full | gold_buy_hold | 165 | 6.39% | 15.80% | **0.392** | −38.6% |
| full | spread_passive | 165 | 2.54% | 19.46% | 0.129 | −50.2% |
| full | spread_signal_binary | 165 | 1.60% | 17.31% | 0.092 | −47.2% |
| full | spread_signal_scaled | 165 | 3.69% | 11.83% | 0.306 | −27.4% |
| post-2022 | **gold_buy_hold** | 54 | 19.66% | 16.97% | **1.058** | −22.9% |
| post-2022 | spread_passive | 54 | −2.48% | 21.37% | −0.118 | −44.9% |
| post-2022 | spread_signal_binary | 54 | −7.98% | 19.57% | **−0.425** | −47.2% |
| post-2022 | spread_signal_scaled | 54 | −5.52% | 12.23% | **−0.464** | −27.4% |

Spread volatility 21.86% vs gold 18.93%.

### 8.7 Sell-side signal — `24_sell_side_signal.py` `[CODE]`

| Period | Signal Sharpe | Gold buy-and-hold | Avg position | n |
|---|---|---|---|---|
| full | **−0.04** | +0.24 | −0.14 | 440 |
| post-2022 | **−0.24** | **+0.88** | +0.10 | 55 |

### 8.8 Conflicting buy-and-hold figures — preserved deliberately

| Source | Sample start | Full | Post-2022 | Why it differs |
|---|---|---|---|---|
| `07_backtest.py` | ~2013 (feature-driven) | 0.632 | 1.133 | Shorter sample, price+macro features drive `dropna` |
| `10/11/12` | 2008-12 | 0.357–0.372 | 1.186 | Longer sample includes the 2013–15 bear market |
| `19_gold_relative_value.py` | 2012-ish | 0.392 | 1.058 | Monthly, silver-constrained sample |
| `24_sell_side_signal.py` | 2005-ish | 0.24 | 0.88 | Monthly, longest sample |

`[INTERP]` **All four are correct for their own sample.** The differences are start-date
effects, not errors. Any report must state which sample a Sharpe refers to.

---

*Sections 9–25 continue in `KNOWLEDGE_BASE_2.md`.*
