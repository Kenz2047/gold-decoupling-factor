# Gold Decoupling Factor

**Can alternative data explain or forecast gold in the regime that began in February 2022?**

Kenza Driss · MSc Financial Technology, Imperial College London · Applied Project, 2026

For roughly two decades gold traded inverse to US 10-year real yields. That relationship broke
after February 2022 — Russia's invasion of Ukraine and the freezing of Russian FX reserves —
and practitioner consensus blamed central-bank gold accumulation. This project measures the
break, tests the consensus explanation, and tests whether fifteen alternative-data signals
capture whatever replaced the old relationship.

**Headline answers, in the order they matter:**

| | |
|---|---|
| The break is real | **+21.7% annualised decoupling** vs a frozen pre-break macro model (t = 3.92, p < 0.0001, n = 55) |
| Central-bank demand does not explain it | Official-demand family insignificant; gold−silver spread p = 0.413 in both sub-periods; copper and platinum flat |
| What does | **Recycling supply elasticity fell 1.296 → 0.446** (t = −3.06, p = 0.0022, n = 65) |
| It is responsiveness, not volume | The *level* of recycling is unchanged (p = 0.948); mine, jewellery and technology supply show no break |
| And it connects to the outcome | Rolling elasticity vs structural residual: p = 0.0031, **R² = 15.7%** |
| Alternative data does **not** forecast returns | 0 of 27 signal-horizon pairs survive FDR correction |
| Volatility, however, is forecastable | HAR out-of-sample R² = 0.269; spike classification AUC = 0.739 |

The economic reading: gold's post-2022 repricing looks less like new official buying than like
a change in the reservation price of existing holders. Scrap supply stopped responding to price.

---

## What this project found, and what it did not

Nine hypotheses were tested. **Six were rejected or refuted, including both of the two that
were pre-registered.**

| # | Hypothesis | Outcome |
|---|---|---|
| H1 | Gold's relationship to real yields broke at Feb 2022 | **Supported** |
| H2 | Alternative data forecasts gold returns post-2022 | Rejected |
| H3 | Alternative data explains the macro residual post-2022 | Rejected |
| H4 | Official (central-bank) demand drives the decoupling | Not supported (silver control) |
| H5 | The decoupling is a level shift, not a covariance phenomenon | **Supported** |
| H6 | Official accumulation as a *stock* cointegrates with the decoupling | Rejected |
| H7 | The Chinese local premium explains the residual (**pre-registered**) | Refuted |
| H8 | Recycling supply elasticity broke at Feb 2022 | **Supported** |
| H9 | Sell-side reluctance forecasts gold (**pre-registered**) | Refuted |

The research question moved eight times as results came in: replicate Erb & Harvey's "golden
constant" → date the break → build a composite index to forecast returns → forecast volatility
instead → explain the residual instead → test whether the phenomenon is even gold-specific →
turn to the supply side → the reservation price of existing holders. `KNOWLEDGE_BASE.md`
records every version, including the dead ends, with `[CODE]` and `[INTERP]` tags separating
what a script computed from what I concluded from it.

I am showing the rejections on purpose. A composite alternative-data index that forecast gold
returns would have been a more flattering result; it is not what the data says.

---

## Method

**Target** LBMA Gold Price PM (XAU/USD), weekly and monthly panels.

**Baseline** Erb & Harvey (2013) gold/real-yield specification, estimated pre-break and frozen.
The decoupling is the drift of realised gold against that frozen model's prediction.

**Break identification** Chow tests at the hypothesised date, plus an endogenous break scan so
the date is not assumed; ADF and cointegration tests on levels; rolling R² to show the break is
not a one-off quarter.

**Signals (15, five families)** official demand · investment flows · physical Asian demand ·
geopolitical risk · US fiscal stress. Sources include central-bank purchase data, CRSP-derived
GLD/IAU creations and redemptions via WRDS, RavenPack news sentiment and event counts, Swiss
precious-metal trade flows, the Caldara–Iacoviello GPR index, and the Shanghai local premium.

**Point-in-time discipline** every signal enters the weekly panel at a publication date, not a
reference-period date. Release lags are explicit and documented per signal in
`RELEASE_LAG_DAYS` (`03_gdf_signals.py`). No look-ahead.

**Index construction** elastic-net selection over standardised signals, with the standardisation
choice itself tested (`04b`) rather than assumed.

**Inference** HAC (Newey–West) standard errors throughout, lag count varied as a robustness
check. Benjamini–Hochberg FDR correction across the signal-horizon grid — this is what kills
H2, and it should.

**Forecast evaluation** out-of-sample only, against benchmarks chosen to be hard to beat:
buy-and-hold for returns, HAR for volatility. SHAP attribution on the tree models.

**Robustness** ~1,500 rows of test output across 24 analysis stages: specification variants,
sub-samples, 2026-excluded and 2026-only, alternative standardisations, ablations, asymmetry
controls, a silver/copper/platinum control for gold-specificity, and a Markov-switching regime
model.

---

## Honest limitations

- The elasticity-to-residual link is **contemporaneous**. This is not a causal claim and not a
  tradable signal.
- Recycling supply is quarterly: n = 65 for the elasticity test, n = 42 for the mechanism link.
  Small samples, and the HAC corrections are doing real work.
- The frozen-baseline decoupling estimate is sensitive to the baseline specification. Seven
  variants are reported in `results/decoupling_all_specs.csv`; the momentum-augmented
  expanding-window spec is insignificant (p = 0.192). I report all seven rather than the best one.
- Backtests of the alternative-data strategies **do not beat buy-and-hold** over the full
  sample. They are in `results/backtest_performance.csv` anyway, net and gross.

---

## Repository layout

```
01_data_collection.py            price and macro panel (FRED, LBMA, LSEG)
02_baseline_erb_harvey.py        Erb & Harvey replication and extension
02b_structural_break_tests.py    Chow, endogenous scan, ADF, cointegration, rolling R²
02c_data_audit_and_rerun.py      vintage audit, re-run under corrected data
03_gdf_signals.py                15 alternative-data signals, release-lag alignment
03b_wrds_etf_flows.py            GLD/IAU creations and redemptions from CRSP via WRDS
03c_swiss_exports.py             Swiss precious-metal trade flows
03d_ravenpack_*.py               RavenPack news sentiment and event counts via WRDS
04_gdf_construction.py           elastic-net index construction
04b_standardisation_choice.py    standardisation sensitivity
05_forecasting.py                return forecasts, FDR-corrected signal-horizon grid
06_shap_attribution.py           SHAP attribution
07_backtest.py / 07b_            weekly and monthly backtests, net and gross
08_safe_haven_test.py            gold vs Treasuries and equities, pre/post
09_msvar_regime.py               Markov-switching regime model
10_volatility_prediction.py      volatility forecasting
11_combined_strategy.py          combined strategy variants
12_ablation_test.py              signal-family ablations
13_har_volatility.py             HAR benchmark — the honest volatility comparison
14_volatility_spikes.py          spike classification
15_/16_decoupling_*.py           the decoupling measure, returns and levels
17_residual_attribution_*.py     signal-family attribution of the residual
18_gold_specific_vs_monetary.py  silver / copper / platinum control
19_gold_relative_value.py        relative-value tests
20_signal_selection_oos.py       out-of-sample signal selection
21_local_premium_test.py         pre-registered hypothesis 1 (refuted)
22_recycling_elasticity.py       the finding
23_elasticity_asymmetry.py       mine / jewellery / technology controls
24_sell_side_signal.py           pre-registered hypothesis 2 (refuted)

results/      every table and figure the report cites (~1,500 rows of test output)
KNOWLEDGE_BASE*.md               full technical dossier, all 25 sections
data_sources.py                  source registry
make_report_figures.py           figure generation
```

## Running it

```bash
pip install -r requirements.txt
```

Then run the numbered scripts in order. Each writes to `results/` and reads from `data/`.

**On the data.** The raw inputs are deliberately not in this repository. FRED, LBMA and the GPR
index are fetched automatically. CRSP and RavenPack come through **WRDS** and are licensed —
`03b` and `03d` will pull them if you have an institutional subscription, and redistributing
the extracts here would breach the licence. Five signals have no clean API and are manual
exports; `data/raw/README_manual_signals.md` gives the exact filename and column names each
loader expects, and `03_gdf_signals.py` reads whatever is present and skips the rest, so you can
add them one at a time. Derived results in `results/` are committed, so the findings are
inspectable without any data access at all.

## Licence

Code: MIT. The research write-up and the figures are coursework submitted for assessment at
Imperial College London; please cite rather than reuse.
