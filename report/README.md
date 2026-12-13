# REPORT FOLDER — everything needed to write the Applied Project

Assembled 12 August 2026. Submission deadline **16:00, 12 August 2026**.

## What is here

```
report/
├── README.md                    this index
├── KNOWLEDGE_BASE.md            sections 1–8    research question, data, signals, GDF, method, experiments, prediction, strategies
├── KNOWLEDGE_BASE_2.md          sections 9–18   ablation, ALL numbers, tables, figures, code map, formulas, nulls, limitations
├── KNOWLEDGE_BASE_3.md          sections 19–25  robustness, sources, citations, chronology, what worked, open questions, master table
├── make_report_figures.py       regenerates the five new figures
├── figures/                     11 PNG, 300 dpi
└── data/                        47 result CSVs
```

## Figures — recommended order for the report

| Order | File | What it shows | Key statistic in the caption |
|---|---|---|---|
| **1** | `F13_demand_flat_price_triples.png` | Demand flat for 16 years while the price triples | 1,000–1,300 t/quarter, price ×3 |
| **2** | `F02_rolling_r2_decay.png` | The macro relationship decaying | R² 0.820 → 0.119 |
| **3** | `F11_cross_asset_decoupling.png` | **Silver decoupled as much as gold** | spread p = 0.38 |
| **4** | `F15_recycling_elasticity_break.png` | **Holders stopped selling into strength** | +1.30 → +0.45, p = 0.0022 |
| **5** | `F12_rolling_elasticity.png` | The decline is monotone, not a one-off | 1.50 (2017) → 0.67 (2026) |
| **6** | `F14_stock_vs_flows.png` | 219,891 t exist; CB buying is 0.23%/yr | flows = 2.2% of stock |

**Appendix figures:** `F03_gdf_index.png`, `F05_shap_attribution.png`,
`F06_backtest_equity.png`, `F08_msvar_regimes.png`, `F10_combined_strategies.png`.

## The six questions and their answers

| Question | Answer | Evidence |
|---|---|---|
| Did the macro relationship break? | **Yes** | +20.5%/yr, HAC t = 3.35, p = 0.0008 |
| Do the alternative data explain it? | **No** | 15 signals, 7 methods, nothing survives FDR |
| Why not? | **They measure 2% of the market** | flows 2.2% of a 219,891 t stock |
| What does explain it? | **Holders' reluctance to sell** | elasticity +1.30 → +0.45, p = 0.0022 |
| Is the mechanism gold-specific? | **No** | gold − silver spread p = 0.38 |
| Can any of it be traded? | **No** | 7 tests incl. 2 pre-registered; nothing beats buy-and-hold |

## Before you write — five things to check

1. **Which sample a Sharpe refers to.** Four buy-and-hold figures exist (0.357 / 0.392 /
   0.632 / 0.24) and all are correct for their own window. See `KNOWLEDGE_BASE.md` §8.8.
2. **Which macro specification a decoupling figure refers to.** Five estimates exist
   (+12.5 / +16.9 / +20.5 / +21.3 / +25.0 %). See `KNOWLEDGE_BASE_2.md` §10.4.
3. **Data vintage.** The cross-asset figures were regenerated on 12 August and differ
   slightly from the 11 August run (silver +31.2% vs +29.7%, gold +21.7% vs +20.5%, spread
   p = 0.38 vs 0.41). Conclusions are identical; one extra day of prices moved the third
   decimal. **Quote the figure and the text from the same run.**
4. **Two citations are unverified** — Jermann (2025, RFS) and Apergis et al. (2019). Also
   the LBMA delisting of Russian refiners in March 2022. Do not cite without checking.
   See `KNOWLEDGE_BASE_3.md` §20.2 and §21 C23.
5. **My elasticity estimates differ from published benchmarks** (recycling +0.92 vs ≈+3;
   mine −0.17 vs ≈−0.82; jewellery −1.11 vs WGC's −0.65). Explicable — short-run quarterly
   in differences versus long-run — but say so rather than claim agreement.

## Submission requirements

| | |
|---|---|
| Format | **PDF only** — not Word, not an image, not PowerPoint |
| Filename | `2026-AP-FT.pdf` |
| Your name | **nowhere in the document** — anonymous marking |
| Structure | title page with word count · AI Usage and Reflections · Project Specification (1 p.) · contents · **main body 3,000 words** · references · appendices |
| Word count excludes | tables, table and figure titles, captions, contents, acknowledgements, references, appendices |
| Code | required only for software reports — **optional here** |
| Warning | **markers stop reading at 3,000 words**; the 10% allowance needs a footnote |
| Also required | alumni form, completed before submission |

## Suggested word budget

| Section | Words |
|---|---|
| The regime changed | 500 |
| What the alternative data cannot do | 700 |
| The mechanism: reluctance to sell | 800 |
| What it implies for allocation | 600 |
| Method and limitations | 400 |
| **Total** | **3,000** |

Put every number in a table. Tables are free.
