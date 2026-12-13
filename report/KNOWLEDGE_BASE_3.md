# PROJECT KNOWLEDGE BASE — PART 3 (sections 19–25)

Continues `KNOWLEDGE_BASE_2.md`. `[CODE]` = computed, `[INTERP]` = interpretation,
`UNKNOWN` = not established, **VERIFY** = citation I could not confirm and must be checked
before use.

---

## 19. ROBUSTNESS CHECKS

### 19.1 Performed `[CODE]`

| # | Check | Where | Outcome |
|---|---|---|---|
| R1 | ADF unit-root on gold and real yield | 02b | Both I(1) — levels regression invalid |
| R2 | Engle-Granger cointegration, 3 periods | 02b | Not cointegrated anywhere |
| R3 | Johansen cointegration | 09, 16 | No cointegrating vector |
| R4 | First-difference specification as spurious-regression control | 02 spec 3 | R² collapses to 0.089–0.122 |
| R5 | Endogenous sup-Wald break scan (all candidate dates) | 02b | Feb 2022 at 84th percentile, F=319 vs max 338 |
| R6 | Two data alignments A (month-END) vs B (month-AVG) | 02c | Empirically resolved: $1.65 vs $25.92 mean abs error |
| R7 | Three standardisation methods | 04b | median/MAD chosen on drift, not on correlation |
| R8 | PCA viability test before building a factor | 04 | PCA rejected — no common factor |
| R9 | Expanding vs rolling window for standardisation | 04 | Expanding, to preserve the regime shift |
| R10 | Two residual definitions (frozen vs expanding) | 15 | Expanding absorbs ~40% of the decoupling |
| R11 | Unit-root test on the residual before regressing | 15 | Stationary — spurious-regression risk ruled out |
| R12 | Raw vs demeaned residual target | 15 | Identical (intercept absorbs the mean) |
| R13 | Benjamini-Hochberg FDR within screening families | 15, 17–24 | Applied throughout |
| R14 | Effective sample size reported for overlapping windows | 15, 17 | n_eff = n / horizon |
| R15 | Two macro specifications (with/without momentum) | 17 | +12.5% vs +20.5%/yr |
| R16 | Economic-period vs publication dating | 17 | Both run; attribution uses economic |
| R17 | Individual signals vs family aggregates | 17 | Both run; averaging can cancel signs |
| R18 | **Non-overlapping quarterly sampling** | in-session | **Killed both horizon-3 survivors** |
| R19 | Leave-one-quarter-out on the same survivors | in-session | Robust — but LOQO does not fix overlap |
| R20 | Seasonal pattern tested in both periods | in-session | Absent in both (p = 0.571, 0.284) |
| R21 | Timing test: do gold and silver decouple in the same years? | in-session | Yes, both sub-periods insignificant |
| R22 | Industrial-metal cross-section (copper, platinum) as control | in-session | Neither decouples |
| R23 | Mine supply as a control for the elasticity break | 22 | No break (p = 0.164) |
| R24 | Jewellery and technology demand as controls | 23 | No break (p = 0.758, 0.488) |
| R25 | Level vs slope decomposition of recycling | 23 | Level unchanged (p = 0.948) |
| R26 | Rolling elasticity — is 2022 unique? | 23 | Monotone decline to an all-time low |
| R27 | Triple interaction (supply vs demand break) | 23 | −1.005, p = 0.078 |
| R28 | Chinese premium formula-break test | in-session | Significant (p = 0.0037) → post-2016 only |
| R29 | Premium contamination by intraday drift | in-session | R² = 0.0005–0.0033, negative sign |
| R30 | Premium result after purging the return component | in-session | Survives (t = 5.14) |
| R31 | Selection window ≤ 2015, evaluation 2016–2026 | 20 | Honest out-of-sample selection |
| R32 | Base-rate comparison for every hit rate | 07, 07b, 20 | All at/below base rate |
| R33 | Constant-prediction benchmark for OOS R² | in-session | Model worse than a constant post-2022 |
| R34 | HAC lag sensitivity on the headline result | in-session | p = 0.0008 (6 lags) vs 0.0022 (4 lags) |
| R35 | Sample-end sensitivity (excluding 2026) | in-session | +20.5% → +25.0%/yr |
| R36 | Hard-coded Goldhub arrays vs live site | in-session | **264 values, max diff 0.000** |
| R37 | Widening the IMF country basket 8 → 27 | in-session | 178–262 → 198–262 t/yr — no change |
| R38 | Two pre-registered hypotheses | 21, 24 | Both refuted |

**38 robustness checks performed.**

### 19.2 Discussed but NOT executed `[INTERP]`

| # | Check | Why it matters | Status |
|---|---|---|---|
| U1 | **Power analysis** — what effect size could 54 months detect? | Converts "found nothing" into "can rule out effects > X" | **NOT DONE** — highest value |
| U2 | Bootstrap confidence interval on the +20.5%/yr headline | Only HAC standard errors exist | NOT DONE |
| U3 | Alternative break dates (2020-03, 2021-06) as sensitivity | Feb 2022 is not the sup-Wald argmax | NOT DONE |
| U4 | Full precious-metals panel (palladium, rhodium) | Extends the silver control | NOT DONE |
| U5 | Silver recycling elasticity as a parallel test | Would test whether the freeze is metal-specific | NOT DONE — data not obtained |
| U6 | Gold miners (equity) margin re-rating | AISC margin at 2.4× is a record | NOT DONE — 8th hunt, ~20% prior |
| U7 | Rolling elasticity extended back to 2011–13 peak | Would test uniqueness properly | **NOT POSSIBLE** — data starts 2010, 24q window starts 2016 |
| U8 | WGC estimated (not declared) CB demand as regressor | Tests the hypothesis on the best data | NOT DONE — file not downloaded; circularity risk |
| U9 | Fund-level / country-level ETF flows | 100+ funds available vs GLD+IAU | NOT DONE — file not downloaded |
| U10 | Mine production by country time series | Only 2025 cross-section obtained | NOT DONE — file not downloaded |
| U11 | Replicate Jermann (2025) structural model post-2022 | **VERIFY** the citation first | NOT DONE |
| U12 | Model-selection bias correction in scripts 10–12 | `best_key` chosen on OOS scores | NOT DONE |

---

## 20. SOURCES AND BIBLIOGRAPHY

### 20.1 Academic — PDFs held locally

| Source | Where used |
|---|---|
| **Erb, C. and Harvey, C. (2013)**, "The Golden Dilemma", *Financial Analysts Journal* — local file `Research_Papers/P113_The_golden_dilemma2012.pdf` | Scripts 02, 02c — the entire baseline |
| **Baur, D. and McDermott, T. (2010)**, "Is gold a safe haven? International evidence", *Journal of Banking & Finance* — local file `Research_Papers/Is_gold_a_safe_heaven_2009.pdf` | Script 08 — quantile interaction specification |

### 20.2 Academic — cited from method, **VERIFY page/volume before use**

| Source | Where used |
|---|---|
| **Corsi, F. (2009)**, "A Simple Approximate Long-Memory Model of Realized Volatility", *Journal of Financial Econometrics* 7(2) | Script 13 — the HAR benchmark |
| **Moreira, A. and Muir, T. (2017)**, "Volatility-Managed Portfolios", *Journal of Finance* 72(4) | Scripts 10, 11 — motivation; **refuted for gold** |
| **Cederburg, S., O'Doherty, M., Wang, F. and Yan, X. (2020)**, "On the performance of volatility-managed portfolios", *Journal of Financial Economics* | Script 10 — the built-in caveat |
| **Granger, C. and Newbold, P. (1974)**, "Spurious regressions in econometrics", *Journal of Econometrics* 2(2) | Scripts 02b, 16, 22 — why differences, not levels |
| **Benjamini, Y. and Hochberg, Y. (1995)**, "Controlling the false discovery rate", *JRSS Series B* 57(1) | Scripts 15, 17–24 |
| **Campbell, J. and Thompson, S. (2008)**, "Predicting Excess Stock Returns Out of Sample", *Review of Financial Studies* 21(4) | Script 05 — the OOS R² definition |
| **Gu, S., Kelly, B. and Xiu, D. (2020)**, "Empirical Asset Pricing via Machine Learning", *Review of Financial Studies* 33(5) | Script 05 — report all models, not the best |
| **Caldara, D. and Iacoviello, M. (2022)**, "Measuring Geopolitical Risk", *American Economic Review* 112(4) | Signal `gpr` |
| **Hong, H. and Stein, J. (1999)**, "A Unified Theory of Underreaction, Momentum Trading and Overreaction", *Journal of Finance* 54(6) | §16 — why slow diffusion is needed for alpha |
| **Hong, H., Lim, T. and Stein, J. (2000)**, "Bad News Travels Slowly", *Journal of Finance* 55(1) | Same |
| **Barsky, R. and Summers, L. (1988)**, "Gibson's Paradox and the Gold Standard", *Journal of Political Economy* 96(3) | The opportunity-cost mechanism |
| **Jermann, U. (2025)**, *Review of Financial Studies* — structural gold model | **VERIFY — could not confirm** |
| **Apergis, N. et al. (2019)**, MS-VECM applied to gold | **VERIFY — could not confirm** |

`[INTERP]` **Do not cite the last two without checking them.** They were mentioned in session
and I could not verify title, year or venue.

### 20.3 Data sources

| Source | Series | Access |
|---|---|---|
| **LBMA / ICE Benchmark Administration** | LBMA Gold Price PM, daily from 1968 | Official JSON endpoint |
| **Federal Reserve Board** | GSW / TIPSY10 real yield | `fetch_fed_tips_real_yield_10y()` |
| **FRED (St. Louis Fed)** | `DFII10`, `DGS10`, `DGS2`, `DGS3MO`, `DTWEXBGS`, `VIXCLS`, `CPIAUCSL`, `DSWP10` | `fredgraph.csv`, no key |
| **IMF IRFCL** | Official gold holdings, `IRFCLDT1_IRFCL56V_FTO`, sector `S1XS1311` | SDMX 2.1 API |
| **IMF COFER** | USD share of allocated reserves, key `G001.AFXRA.CI_USD.SHRO_PT.Q` | SDMX 2.1 API |
| **CRSP via WRDS** | GLD + IAU shares outstanding | `03b_wrds_etf_flows.py` |
| **RavenPack via WRDS Cloud** | Gold news volume and sentiment, `GOLD_ID = 9768FE` (CMDT), tables `rpna.rpa_full_global_macro_YYYY` | `03d_ravenpack_RUN_THIS.py` |
| **US Treasury TIC** | Major Foreign Holders, `mfhhis01.csv` | Direct CSV |
| **CFTC** | Commitments of Traders, gold | `03_gdf_signals.py` |
| **Swiss Federal Customs Administration** | Precious-metal exports, code WA2 = 13.2 | `03c_swiss_exports.py`, ~600 MB nested zips |
| **Shanghai Gold Exchange** | SGE benchmark, premium construction | via Goldhub |
| **Caldara–Iacoviello** | Geopolitical Risk Index | Public download |
| **Philadelphia Fed** | ADS Business Conditions Index | `price_features.py` |
| **Yahoo Finance** | TLT, SLV, PPLT, CPER, SPY, BTC-USD | `yfinance`, `auto_adjust=True` |
| **World Gold Council Goldhub** | 15 datasets — see §2.2 | Free account; `data/raw/goldhub/` |
| **Metals Focus / Refinitiv GFMS** | Underlying supply-demand and stock estimates | via Goldhub |

### 20.4 Institutional and practitioner — URLs retrieved in session

| Source | URL | Used for |
|---|---|---|
| WGC — Gold Return Attribution Model (GRAM) | https://www.gold.org/goldhub/tools/gold-return-attribution-model | Benchmark comparison: 5-yr rolling window + momentum factor |
| WGC — "Gold the safe haven versus silver the wildcard", 18 Mar 2026 | https://www.gold.org/goldhub/research/gold-safe-haven-versus-silver-wildcard | Gold 46/46/8 vs silver 53–61% industrial; **no macro model, no residual, no control** |
| WGC — Gold Demand Trends FY 2024, Central Banks | https://www.gold.org/goldhub/research/gold-demand-trends/gold-demand-trends-full-year-2024/central-banks | **IMF IFS = 34% of WGC estimate (22% in Q1)** |
| WGC — Central Bank Gold Reserves Survey | https://www.gold.org/goldhub/research/central-banks | Intent series 8% → 20% → 25% |
| WGC — Gold Mid-Year Outlook 2026 | https://www.gold.org/goldhub/research/gold-mid-year-outlook-2026 | GRAM H1'26: 70% explained, 30% "other factors" |
| J.P. Morgan AM — "Is Gold's Old Playbook Broken?" | https://am.jpmorgan.com/gb/en/asset-management/liq/insights/portfolio-insights/fixed-income/fixed-income-perspectives/is-golds-old-playbook-broken/ | Consensus framing |
| Apollo Academy — Gold and Rates Correlation Breakdown | https://www.apolloacademy.com/gold-and-rates-correlation-breakdown/ | Correlation −0.73 → 3–7% |
| RBC Wealth Management — "Gold's regime change?" | https://www.rbcwealthmanagement.com/en-us/insights/golds-regime-change | Consensus framing |
| Equiti — Silver Outperforms Gold in 2025 | https://www.equiti.com/sc-en/news/trade-reviews/silver-outperforming-gold/ | Silver +147.9% vs gold +64.7% in 2025 |
| Khaleej Times — UAE gold jewellery demand | https://www.khaleejtimes.com/business/uaes-gold-jewellery-demand-is-worlds-5th-largest | UAE per capita 5.07 g, 2nd worldwide |
| LBMA — Spotlight on Gold Recycling (Metals Focus, Apr 2022) | https://cdn.lbma.org.uk/downloads/Publications/2022/LBMA-Spotlight-on-Gold-Recycling.pdf | Recycling elasticity ≈ +3 benchmark |
| CME Group — Beyond Demand, Supply's Pivotal Role | https://www.cmegroup.com/insights/economic-research/2026/beyond-demand-supplys-pivotal-role-in-gold-silver-prices.html | Mine supply elasticity ≈ −0.82 (2010–22) |

### 20.5 Methodology PDFs held locally

`data/raw/goldhub/`: `Chinese_premium-discount_methodology.pdf` (read),
`Indian_premium-discount_methodology.pdf` (read), `historical_pricing_methodology.pdf`
(**not read**). Sixteen further Goldhub methodology notes exist and are **not downloaded**.

---

## 21. CLAIMS REQUIRING CITATIONS

| # | Claim | Source | Status |
|---|---|---|---|
| C1 | Gold mean-reverts to CPI ("golden constant") | Erb & Harvey (2013) | ✅ held locally |
| C2 | Safe-haven testing uses extreme-quantile interactions | Baur & McDermott (2010) | ✅ held locally |
| C3 | HAR is the standard realised-volatility benchmark | Corsi (2009) | ✅ VERIFY details |
| C4 | Volatility-managed portfolios raise Sharpe ratios | Moreira & Muir (2017) | ✅ VERIFY details |
| C5 | Those gains largely vanish out of sample | Cederburg et al. (2020) | ✅ VERIFY details |
| C6 | Regressions between I(1) series are spurious | Granger & Newbold (1974) | ✅ VERIFY details |
| C7 | FDR is the appropriate multiple-testing control | Benjamini & Hochberg (1995) | ✅ VERIFY details |
| C8 | OOS R² should be measured against the historical mean | Campbell & Thompson (2008) | ✅ VERIFY details |
| C9 | Report all models, not the best-performing one | Gu, Kelly & Xiu (2020) | ✅ VERIFY details |
| C10 | Geopolitical risk is measurable from newspaper text | Caldara & Iacoviello (2022) | ✅ VERIFY details |
| C11 | Tradable alpha requires slow information diffusion | Hong & Stein (1999); Hong, Lim & Stein (2000) | ✅ VERIFY details |
| C12 | Real yields drive gold through opportunity cost | Barsky & Summers (1988) | ✅ VERIFY details |
| C13 | **Real yields explained ~85% of gold variation 1990–2021** | Apollo Academy / practitioner | ⚠️ practitioner source only |
| C14 | **Correlation −0.73 pre-2022, 3–7% after** | Apollo Academy | ⚠️ practitioner source only |
| C15 | **Central banks bought 1,082 t (2022), 1,037 t (2023), ~1,045 t (2024)** | WGC Gold Demand Trends | ✅ WGC |
| C16 | **IMF IFS covers only 22–34% of WGC's official-demand estimate** | WGC FY2024 Central Banks | ✅ WGC — **critical for the limitations section** |
| C17 | **Above-ground stock 219,891 t; CB hold ~18%** | WGC Above-ground stock | ✅ WGC |
| C18 | **Recycling supply elasticity ≈ +3** | LBMA / Metals Focus (2022) | ⚠️ practitioner; my estimate is +0.92 |
| C19 | **Mine supply elasticity ≈ −0.82 (2010–22)** | CME Group (2026) | ⚠️ practitioner; my estimate −0.17 |
| C20 | **WGC's own jewellery demand elasticity ≈ −0.65** | WGC 2023 outlook | ⚠️ my estimate −1.11 (short-run, quarterly) |
| C21 | **GRAM uses a 5-year rolling window and a momentum factor** | WGC GRAM page + Mid-Year Outlook 2026 | ✅ WGC |
| C22 | **Silver is 53–61% industrial; 70–80% is by-product supply** | WGC silver note (Mar 2026) | ✅ WGC |
| C23 | **LBMA delisted Russian refiners in March 2022** | LBMA | ❌ **NOT VERIFIED — do not cite until checked** |
| C24 | Gold trades ~$373bn/day | WGC Trading volumes | ✅ WGC |
| C25 | Reservation demand determines the price of a non-consumed stock | Practitioner literature (Cobden Centre, In Gold We Trust) | ⚠️ **no peer-reviewed source found** |

`[INTERP]` **C18, C19 and C20 are the important ones for the contribution.** My estimates
differ materially from the published benchmarks. The differences are explicable — mine are
short-run quarterly elasticities in differences, theirs are long-run or differently
specified — but the report must state this rather than claim agreement.

---

## 22. CHRONOLOGY OF THE RESEARCH

| Phase | What happened | Outcome |
|---|---|---|
| **1. Setup** | Project scaffold, venv, git, LSEG attempted then abandoned (port 9737 timeout), Yahoo/FRED fallback | Infrastructure |
| **2. Baseline** | Erb-Harvey replication, three specifications | R² 0.663 in the original window |
| **3. First audit** | Questioned the data source: datahub series was a **monthly average** (World Bank Pink Sheet), regressed on month-end yields | Rebuilt on official LBMA daily; error $1.65 vs $25.92 |
| **4. Break testing** | Chow, ADF, Engle-Granger, sup-Wald, VAR | Break confirmed; **no cointegration, no Granger causality** |
| **5. Methodology review** | Read the Imperial documents and the author's slides; audited promised vs delivered | Reoriented toward the GDF |
| **6. Signal building** | 15 signals, point-in-time via `asof_weekly`, release lags, staleness caps | `gdf_signals_weekly.csv` |
| **7. Signal bugs found** | CB aggregate = Czech Republic only; TIC signs inverted; complete-case truncation 950→403; double-counting China/India | All fixed |
| **8. GDF construction** | PCA viability tested and **rejected**; equal-weighted composite; standardisation chosen on drift | `gdf_index_weekly.csv` |
| **9. Forecasting** | 3 models × 4 horizons × 3 feature sets | **0/27 positive OOS R²** |
| **10. Attribution** | SHAP by signal and by theory | Geopolitics 19.6% → 51.7% |
| **11. Backtests** | Weekly and monthly, long/flat | Nothing beats buy-and-hold |
| **12. Safe haven** | Baur-McDermott, 5 references | **Treasury flip +0.299 → −0.306** |
| **13. Pivot to volatility** | Moreira-Muir motivation | Apparent alt-data gain +0.030 |
| **14. HAR correction** | Proper Corsi benchmark | **The gain vanishes (−0.002)** — my own weak-benchmark error |
| **15. Ablation** | 5 variants | Alt data ≈ 0 |
| **16. Look-ahead discovered** | Positions × same-week return in scripts 10–12 | **Sharpe 1.05 → 0.51** |
| **17. Excess returns** | Risk-free rate never subtracted | −0.26 post-2022 |
| **18. Residual reframing** | Ask signals to *explain* not *forecast*; two residuals | Nothing survives FDR |
| **19. Stock hypothesis** | Levels and cointegration with official holdings | **No cointegration; dummy grows** |
| **20. Three specification errors** | Momentum inside the macro model; release-lagged attribution; family averaging | Decoupling **+12.5% → +20.5%/yr** |
| **21. Two false positives** | `india_demand_season` t = 5.89; `tic_india` | **Both die on non-overlapping quarters** |
| **22. Silver control** | Cross-asset decoupling | **Spread p = 0.413 — not gold-specific** |
| **23. Goldhub pass** | 15 datasets, 14 charts, 15 texts, 2 methodology PDFs | Stock = 219,891 t; recycling flat |
| **24. Stock/flow insight** | Flows are 2.2% of stock; CB extra = 0.23%/yr | Explains every prior null |
| **25. Pre-registration 1** | Chinese premium → residual | **Refuted (p = 0.294)** |
| **26. The contribution** | Recycling supply elasticity break | **−0.850, p = 0.0022** |
| **27. Asymmetry** | Mine, jewellery, technology controls | **Only the sell side breaks** |
| **28. Mechanism → outcome** | Rolling elasticity vs residual | **p = 0.0031, R² = 15.7%** |
| **29. Pre-registration 2** | Sell-side reluctance → returns | **Refuted (q = 0.203, wrong sign)** |

---

## 23. WHAT ACTUALLY WORKED

### 23.1 Strongest findings

| Finding | Evidence | Confidence |
|---|---|---|
| **Gold decoupled from macro by +20.5%/yr post-2022** | HAC t = 3.35, p = 0.0008; robust to lag choice and stronger excluding 2026 | **High** |
| **Recycling supply elasticity fell +1.296 → +0.446** | t = −3.06, p = 0.0022, with three controls showing no break | **High** |
| **The decoupling is not gold-specific** | Gold−silver spread p = 0.413 in both sub-periods; copper and platinum flat | **High** |
| **The elasticity explains the residual** | β = −0.080, t = −2.96, p = 0.0031, R² = 15.7% | **Moderate-high** (contemporaneous) |
| **Gold's safe-haven role vs Treasuries reversed** | +0.299 → −0.306, ten times the equity change | **High** |
| **Volatility is forecastable, returns are not** | HAR OOS R² 0.2689, spike AUC 0.739 vs 0/27 on returns | **High** |
| **Moreira-Muir has the wrong sign on gold** | corr(vol, return) = +0.03; +24.4%/yr after top-quintile vol | **High** |

### 23.2 Moderate findings

| Finding | Evidence | Caveat |
|---|---|---|
| Western ETF participation collapsed while gold doubled | N. America +3.3 → +0.2 t; Europe → −1.2 t; Asia +0.2 → +1.7 t | Descriptive |
| Official accumulation doubled but is 0.23% of stock/yr | 509 → 1,022 t/yr; total stock growth +8% | Arithmetic, not a test |
| Chinese premium quadrupled; Indian flipped to discount | China +2.65 → +15.11 (p < 0.0001, post-2016); India +7.02 → −4.25 (p = 0.031) | Survives 3 robustness checks |
| Gold rose 105–152% in every major currency | INR +152.5% → CNY +105.0% | Rules out a pure dollar story |
| Central bank *intent* shifted at COVID, not the invasion | 8% (2019) → 20% (2020) → 25% (2022) | 8 annual survey points |
| Two signals explained the gold-specific residual **pre-2022** | `swiss_east_share` q = 0.031; `cofer_usd_share_chg` q = 0.074 | Pre-period only; power differs |
| `etf_flow_divergence` predicts the gold−silver spread | β_std = +0.164, q = 0.010, n = 225, R² = 2.7% | **The only robust predictive result** |

### 23.3 Weak findings — report with explicit caveats

| Finding | Why weak |
|---|---|
| SHAP: geopolitics 19.6% → 51.7% | Shares of ~10% non-significant explanatory power |
| Monthly `full_with_altdata` Sharpe 1.167 vs 0.965 | Hit rate 52.0% vs 54.1% base rate, n = 50 |
| Triple interaction (supply vs demand break) | p = 0.078 — 10% only |
| Vol-managed Sharpe 0.409 vs 0.372 full sample | Higher volatility, avg leverage 1.15× |
| Markov regime identification | Exploratory; no downstream use |

### 23.4 Failed hypotheses

Alternative data forecasts gold returns · forecasts volatility beyond HAR · predicts
volatility spikes · explains the post-2022 residual · official demand cointegrates with the
decoupling as a stock · the Chinese premium explains the residual (pre-registered) ·
sell-side reluctance forecasts returns (pre-registered) · fewer good signals beat many ·
any strategy beats buy-and-hold.

---

## 24. OPEN QUESTIONS

| # | Question | Why it matters | Feasibility |
|---|---|---|---|
| Q1 | **What effect size could 54 months actually detect?** | Turns "found nothing" into a bounded claim | **Easy — do this first** |
| Q2 | Does silver's recycling elasticity show the same break? | Would show whether the freeze is metal-specific or monetary | Needs Silver Institute data |
| Q3 | Is the 2022 elasticity collapse unprecedented, or did 2011–13 do the same? | Uniqueness is asserted, not tested | **Impossible** with 2010-start data |
| Q4 | Does the elasticity break survive on WGC's *estimated* CB demand? | Tests the hypothesis on the best available data | Circularity risk — estimate derived from supply residuals |
| Q5 | What is the shared driver of gold and silver? | The residual is characterised but unidentified | Open |
| Q6 | Do gold miners re-rate on a structurally higher margin? | AISC margin at 2.4×, a record | Different asset class; ~20% prior |
| Q7 | Is the 2026 correction a regime end or a drawdown? | p = 0.116 on 7 months | Time will tell |
| Q8 | Would the result hold on fund-level ETF and country-level reserve data? | Both files exist and are undownloaded | Easy once downloaded |
| Q9 | Does the reservation-price channel appear in other non-consumed assets? | Would generalise the mechanism | Out of scope |
| Q10 | Can the WGC declared/estimated gap itself be modelled? | The gap *is* the unreported buying | Novel, hard |

---

## 25. FINAL MASTER TABLE

| Experiment | Hypothesis | Target | Features | Freq | Sample | Model/Method | Metric | Result | Conclusion | File |
|---|---|---|---|---|---|---|---|---|---|---|
| Erb-Harvey replication | Gold reverts to CPI | log real gold | real yield | M | 1997–2026, n=330 | OLS | R² | 0.663 (1997-2012) → 0.119 (post-2022) | Relationship broke | `02` |
| Chow test | Break at Feb 2022 | log real gold | real yield | M | n=330 | Chow F | F, p | **314.75, p=7.5e−77** | Break confirmed | `02` |
| Sup-Wald scan | Break date is Feb 2022 | log real gold | real yield | M | 2003–2026 | Endogenous scan | F | Feb-22 F=319 vs max 338 (84th pct) | Break in 2020–22 window | `02b` |
| ADF | Series are I(1) | levels | — | M | n=328 | ADF | p | 0.892, 0.294 → I(1) | Levels invalid | `02b` |
| Engle-Granger | Gold and yield cointegrate | levels | — | M | 3 periods | EG | p | 0.993 / 0.624 / 0.932 | **Not cointegrated** | `02b` |
| Granger causality | Yields cause gold | Δ log gold | Δ yield, Δ dollar | M | VAR | Granger | p | 0.150 (best) | **No causality** | `02b` |
| GDF construction | A common factor exists | — | 15 signals | W | 2004–2026 | PCA test + EW | — | **PCA rejected** | Equal weights | `04` |
| Standardisation choice | Method matters | — | 15 signals | W | — | 3 methods | drift, r | median/MAD lowest drift | Chosen on drift | `04b` |
| Return forecasting | Alt data forecasts returns | fwd 1/4/13/26w return | controls, GDF, signals | W | 2010–2026 | Ridge/RF/XGB walk-fwd | OOS R² | **0/27 positive** | **Rejected** | `05` |
| SHAP attribution | Which theory dominates | 1w return | 15 signals | W | pre/post | TreeExplainer | share | geopol 19.6→51.7% | Descriptive only | `06` |
| Weekly backtest | Signals beat B&H | position | controls+price+signals | W | n=644 | Long/flat walk-fwd | Sharpe | 0.170 vs **0.632** | **Rejected** | `07` |
| Monthly backtest | Same, monthly | position | same | M | n=148 | Long/flat | Sharpe | 0.460 vs **0.586** | **Rejected** | `07b` |
| Safe haven | Gold's role changed | gold return | equity/bond quantiles | W | 3 periods | Baur-McDermott | coefficient | **+0.299 → −0.306** vs UST | **Retained** | `08` |
| Regimes | Regimes identifiable | gold return | macro | M | 2006–2026 | MarkovRegression | P(regime) | 2 regimes found | Exploratory | `09` |
| Volatility forecast | Alt data forecasts vol | fwd 4w RV | vol lags + signals | W | n=751 | RF/Ridge | OOS R² | +0.030 post-2022 | **Superseded** | `10` |
| Combined strategies | Combining raises Sharpe | portfolio | vol, momentum, TLT | W | n=751 | 5 variants | Sharpe | best 0.408 vs **1.186** post-2022 B&H | **Rejected** | `11` |
| Ablation | Which ingredient works | portfolio | 5 variants | W | n=750 | Ablation | ΔSharpe | alt data **+0.024** | **Decorative** | `12` |
| HAR volatility | Alt data beats HAR | log RV(t+1) | HAR + alt | W | n=876 | Expanding OLS | OOS R² | **0.2689 vs 0.2642–0.2686** | **Rejected** | `13` |
| Volatility spikes | Alt data predicts jumps | RV > trailing p80 | HAR + news | W | n=826 | Walk-fwd logistic | AUC | **0.6873 vs 0.6739–0.6854** | **Rejected** | `14` |
| Residual attribution | Alt data explains residual | D_struct | 5 families | M | n=212 | HAC OLS + FDR | q | **nothing < 0.10 post-2022** | **Rejected** | `15` |
| Interaction test | Relationship changed | D_struct | families × post22 | M | n=212 | HAC OLS | q | best **0.188** | **Rejected** | `15` |
| Decoupling predicts | Residual forecasts returns | fwd 1/3/6m | D_oos z-score | M | n=162 | HAC OLS | p, n_eff | best p=0.056 on **8 obs** | **Rejected** | `15` |
| Cointegration, stocks | Official stock anchors price | cum. decoupling | CB level, COFER | M | n=242 | EG + Johansen | p | **0.961**, r=0 | **Rejected** | `16` |
| Level-shift absorption | Levels absorb the dummy | D_struct | post22 + levels | M | n=242 | HAC OLS | Δ dummy | **−13.3%** (grows) | **Rejected** | `16` |
| Corrected attribution | 3 errors fixed | D_struct (pure macro) | 15 individual signals | M | 148 tests | HAC OLS + FDR | q | 2 survivors at 3m | **Killed by R18** | `17` |
| Non-overlapping check | Survivors are real | D_struct | 2 signals | Q | n≈18 | HAC OLS | p | **0.715, 0.515** | **False positives** | in-session |
| Gold-specific residual | Gold-only signals explain gold-only move | gold − silver residual | 10 gold-only signals | M | n=54 | HAC OLS + FDR | q | best **0.576** | **Rejected** | `18` |
| Monetary hedge | Debasement variables explain | gold & silver residual | 7 macro-monetary | M | n=54 | HAC OLS + FDR | q | **nothing survives** | **Rejected** | `18` |
| Relative value | Signals predict the spread | fwd gold−silver | 10 gold-only | M | n=225 | HAC OLS + walk-fwd | Sharpe | **−0.46** post-2022 | **Rejected** | `19` |
| Signal selection | Few good > many noisy | fwd return | selected ≤2015 | M | n=126 | Walk-fwd, honest selection | R², hit | hit ≤ base rate | **Rejected** | `20` |
| **Premium (pre-reg)** | China premium explains residual | D_struct | premium level/change | M | n=54 | HAC OLS + FDR | interaction p | **0.294, wrong sign** | **Refuted** | `21` |
| **Recycling elasticity** | Elasticity broke at Feb 2022 | Δ log recycling | Δ log price × post22 | Q | n=65 | HAC OLS, differences | δ, p | **−0.850, p=0.0022** | **RETAINED** | `22` |
| Mine control | Geology should not break | Δ log mine | same | Q | n=65 | HAC OLS | δ, p | −0.298, **p=0.164** | **Control holds** | `22` |
| Jewellery control | Demand should not break | Δ log jewellery | same | Q | n=65 | HAC OLS | δ, p | +0.155, **p=0.758** | **Control holds** | `23` |
| Technology control | Same | Δ log technology | same | Q | n=65 | HAC OLS | δ, p | +0.079, **p=0.488** | **Control holds** | `23` |
| Supply vs demand break | The freeze is sell-side | stacked | triple interaction | Q | n=130 | HAC OLS | p | **0.078** | Suggestive | `23` |
| Level vs slope | Volume or responsiveness? | recycling level | post22 | Q | n=66 | HAC OLS | p | **0.948** | **Slope, not level** | `23` |
| Rolling elasticity | 2022 is not a one-off | Δ log recycling | Δ log price | Q | 24q window | Rolling OLS | e | **1.498 → 0.674** | Monotone decline | `23` |
| **Mechanism → outcome** | Elasticity explains decoupling | D_struct | rolling elasticity | Q | n=42 | HAC OLS | p, R² | **p=0.0031, R²=15.7%** | **RETAINED** | `23` |
| **Sell-side (pre-reg)** | Reluctance forecasts returns | fwd return, residual | premium + ETF, lagged | M | n=235 | HAC OLS + FDR + traded | q, Sharpe | **0.203, −0.24** | **Refuted** | `24` |
| Cross-asset control | Decoupling is gold-specific | 7 asset residuals | frozen macro | M | n=54 | HAC OLS | spread p | **0.413** | **Not gold-specific** | scratchpad |

---

## HOW TO USE THIS DOSSIER

1. **Every number here is traceable** to a script or a results file. Nothing is estimated
   from memory.
2. **Conflicting versions are preserved deliberately** — see §10.4 (five decoupling
   estimates) and §8.8 (four buy-and-hold Sharpes). Each is correct for its own sample.
   Always state which.
3. **`[INTERP]` marks my reading, not a computed output.** Do not cite it as a result.
4. **UNKNOWN / VERIFY / NOT VERIFIED** mark genuine gaps — especially **C23** (LBMA Russian
   refiner delisting) and the Jermann/Apergis citations, which must be checked before use.
5. **The five figures in §13 marked "to do"** are the highest-value remaining work, and all
   are buildable from CSVs that already exist.
6. **§19.2 U1 (power analysis)** is the single most valuable unexecuted check.
