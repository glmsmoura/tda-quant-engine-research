# Inspirations — TDA for Market Stress and Crash Warning

Compiled: 2026-12-19

This document records public repositories, datasets, forum threads and papers
reviewed to sharpen the design of the TDA Quant Engine. It is a source of
design ideas, not a list of methods to copy. Numbers quoted from external
projects are their claims, not results reproduced here.

Related project documents: [CONTEXT.md](../CONTEXT.md),
[TODO.md](../TODO.md), [AGENTS.md](../AGENTS.md),
[ANALYSIS_PLAN.md](ANALYSIS_PLAN.md), [PHASE1_PLAN.md](PHASE1_PLAN.md),
[DATA.md](DATA.md).

## 1. Survey method

- GitHub search API plus repository metadata and READMEs (queries:
  topological data analysis + finance/crash/stock market; persistent homology
  + stock market; persistence landscape + finance; TDA + time series + finance).
- GitLab project search API ("topological data analysis").
- Bitbucket: web searches; no relevant finance/TDA repository surfaced.
- Hugging Face: dataset and model search APIs (persistent homology, topological
  data analysis, market crash, financial crisis, regime detection) and direct
  inspection of S&P 500 datasets.
- Forums: Math StackExchange, MathOverflow, Quantitative Finance StackExchange,
  Economics StackExchange.
- Literature: Gidea and Katz (2018) and follow-ups, replications/critiques, and
  a 2026 TMLR review of persistent homology for time series.

Coverage is representative rather than exhaustive; star counts and repository
contents change over time.

## 2. Repositories worth studying

### 2.1 crozol/05-tda-finance — closest to our research question

- URL: https://github.com/crozol/05-tda-finance
- Tests whether topological features detect crisis regimes better than realized
  volatility and the leading eigenvalue of the correlation matrix on the same
  leakage-free folds.
- Labels and crisis periods are fixed in advance; a window is labelled by its
  last day; 40-day windows, 5-day step.
- Provides purged/embargoed split schemes and a negative control in the tests:
  shuffled k-fold gives ROC-AUC ~0.97 to an unrelated feature, versus ~0.5 with
  purged folds.
- Reports a fixed analysis plan and treats five effective episodes
  qualitatively, without a p-value across episodes.
- Caveat: work in progress; no market results computed at the time of the
  survey.

Borrow: pre-registered analysis plan, purge/embargo evaluation, negative
control test, episode-level reporting, baseline contract.

### 2.2 mirkovicdev/CRASH-LANDSCAPES — honest detection-versus-prediction result

- URL: https://github.com/mirkovicdev/CRASH-LANDSCAPES
- Reproduction and extension of Gidea and Katz (2018) on four US indices,
  1992-2026, using ripser on 50-day clouds of daily log returns in R^4.
- Summarizes H1 diagrams with persistence landscape L^p norms (closed form
  L1 = sum (death - birth)^2 / 4).
- Main finding: the norm measures decoupling between indices, not crash size;
  the largest spike is the dot-com crash, not COVID.
- Out of sample for a worst-decile forward 20-day drawdown: topological norm
  AUC 0.62 vs realized volatility 0.66; the variance alarm has ~1.18x lift over
  base rate. The norm peak lags crash onset and gives little warning for the
  exogenous COVID shock.
- Borrow: honest negative reporting, lead/lag and AUC/lift tables, explicit
  separation between stress detection and crash prediction.

### 2.3 khshalnuaimi/tda-market-crashes — clean reproducible reproduction

- URL: https://github.com/khshalnuaimi/tda-market-crashes
- Reproduces Gidea and Katz with `pyproject.toml`, `uv.lock`, `tests/`,
  `examples/` and `CITATION.cff`.
- L2 norm of the H1 persistence landscape on 50-day windows for ^GSPC, ^DJI,
  ^IXIC and ^RUT (1995-2024).
- Reports peak timing per episode: dot-com peak lags onset by 4 days, GFC by
  50 days, COVID by 70 days.
- Positions the norm as an exploratory stress measure, not a reliable
  early-warning indicator.
- Borrow: repository layout, explicit peak/lead table, honest positioning,
  closed-form oracle for the landscape norm.

### 2.4 thomas-lanning/stock-market-crashes and giotto-ai/stock-market-crashes

- URLs: https://github.com/thomas-lanning/stock-market-crashes,
  https://github.com/giotto-ai/stock-market-crashes
- Formalize the "homological derivative": distance between persistence diagrams
  of consecutive sliding windows via landscape distance, Betti-curve distance,
  persistent-entropy distance and Wasserstein distance.
- Takens embedding with fixed or searched dimension/delay (default 3 and 2);
  31-day windows; causal min/max normalization with a 252-day trailing window.
- Compare TDA against Critical Slowing Down indicators (rolling variance and
  lag-1 autocorrelation).
- Caveat: demo/notebooks; evaluation against known historical crash dates is
  in-sample, not walk-forward, and automatic hyperparameter search must be kept
  inside training folds to avoid leakage.

Borrow: homological-derivative features, causal rolling normalization, CSD
comparison and explicit lead-window evaluation.

### 2.5 Yogesh-DataScientist/TDA-for-Market-Crash-Prediction

- URL: https://github.com/Yogesh-DataScientist/TDA-for-Market-Crash-Prediction
- TDA + CatBoost + SHAP on rolling 30-day windows; 9 TDA features plus market
  indicators; ablation study, PR-AUC/lift versus rare-event prevalence, missed
  episodes and a Streamlit dashboard.
- Reports PR-AUC 0.1547 against prevalence ~0.0346 and ROC-AUC 0.8365.
- Caveat: product-oriented README; temporal validation protocol needs an
  independent leakage audit before its numbers are trusted.

Borrow: PR-AUC/lift for rare events, ablation analysis, SHAP interpretability,
episode-level diagnostics. Do not borrow the protocol without auditing it.

### 2.6 DemetersSon83/BettiStreet — feature battery

- URL: https://github.com/DemetersSon83/BettiStreet
- GUDHI-based pipeline for time-delay embeddings, H0/H1 persistence diagrams,
  Betti curves, persistence images, summary statistics, total persistence,
  persistent entropy and Wasserstein distances between consecutive windows.
- Explicit prediction targets (return direction, regression, volatility regime)
  and walk-forward validation.
- Borrow: the checklist of topological representations to compare
  systematically.

### 2.7 TitzMite/TDA_Finance — normalized diagrams and correlation baselines

- URL: https://github.com/TitzMite/TDA_Finance
- Educational project on 24 large German stocks: rolling 100-day windows in
  R^24, H1 and H2, raw versus normalized diagrams, compared against average
  stock volatility and average pairwise correlation.
- Borrow: always compare raw and normalized diagrams, and always include
  correlation baselines.

### 2.8 gitiann/topological-portfolio-analysis — test-first reproduction

- URL: https://github.com/gitiann/topological-portfolio-analysis
- Reproduces Goel, Sharma and Kanniainen (2026): asset-level Takens embedding
  (d=3, delay=1), sub-windows, H0 landscape L1 norm, topological risk,
  portfolio quadratic program.
- 34 tests, CLI and characterization across FX, bonds, commodities, indices and
  crypto; explicitly states that portfolio outperformance cannot be evaluated
  without the paper's 462-asset universe.
- Borrow: test-first research reproduction and explicit statement of what
  cannot be tested.

### 2.9 ArystanK/PersistentHomology — synthetic oracles and from-scratch primitives

- URL: https://github.com/ArystanK/PersistentHomology
- From-scratch NumPy implementation of Vietoris-Rips, GF(2) boundary reduction,
  bottleneck and Wasserstein distances, Betti curves, persistence landscapes
  and persistence images; 140 tests.
- Worked examples with known topology: circle, clusters, annulus, two circles,
  figure-eight, H2 on a sphere, H1 on a torus, and periodic signal detection
  with Takens embeddings; Lorenz system examples.
- Borrow: synthetic ground-truth oracle matrix for Phase 1 tests.

### 2.10 Other repositories worth a look

- qlero/financial_crisis_prediction_homology — early reproduction of Gidea and
  Katz.
- roman-s8o/Detecting-stock-market-crashes-with-topological-data-analysis —
  Giotto-TDA notebook contrasting a naive baseline with TDA.
- quant-gambler/topological-market-structure — correlation-network TDA as a
  trading filter (Sharpe 0.67 vs 0.80 market; lower drawdown).
- oliverloyAT/LOY-TDA — "topological singularities" product-style framework;
  useful ideas, but claims need caution.
- Janeyaoo/Detecting-Change-Points-in-Multivariate-Stock-prices-Using-Topology-data-analysis
  — change-point detection via persistent homology (R).
- tdhadfield/M2R_TDA_FTS — Imperial course notebooks on Takens embeddings and
  financial time series.
- FatemehTarashi/awesome-tda — curated TDA resource list.
- Ecosystem: giotto-tda, scikit-tda, ripser.py, persim, gudhi.

## 3. Source landscape

| Source | What exists | Takeaway |
|---|---|---|
| GitHub | Many notebooks/demos (2019-2026); widely used TDA ecosystem | Mostly in-sample case studies; few use leakage-free temporal validation |
| GitLab | Generic TDA lectures, awesome-TDA, time-evolving networks | Sparse finance-specific work; opportunity for a rigorous public release |
| Bitbucket | Nothing relevant surfaced | Not a useful source for this project |
| Hugging Face | Many S&P 500 tabular datasets (daily/1-min, wide matrices, options/vol surface); no TDA-finance models | Useful only for data cross-checks; check licenses and survivorship |
| Math/MathOverflow | Applications of persistent homology, Takens embedding theory, delay embeddings for irregular sampling, filtration complexity | Good conceptual grounding for Phase 1 |
| Quant/Economics StackExchange | "Topological methods in finance" thread, turbulence-index references, CSD and crash-predictability discussions | Community is rightly skeptical; literature points, little reusable code |

Hugging Face datasets inspected include `jwigginton/timeseries-daily-sp500`,
`jwigginton/timeseries-1mn-sp500`, `NonCogito/S_and_P_500_dataset`,
`nick-carroll1/sp500`, `Hardy0102/quant-research-dataset`,
`syncster-data/historical-market-data` and `Adilbai/stock-dataset`. Only one
TDA-related dataset (`P2SAMAPA/p2-etf-persistent-homology-zigzag-results`) was
found and its card could not be verified. None of these should replace the
Quant500 + earnings pipeline; use them only as independent cross-checks.

## 4. Methodological findings from papers and forums

1. Detection is not prediction. Topological landscape norms often spike during
   and after a crash; peaks can lag onset. Report lead/lag explicitly.
2. Covariance/correlation can drive the topology. Mean landscape norms depend
   on the covariance matrix and can decrease when correlations rise; strong
   synchronization (e.g. March 2020) can suppress loops. Realized volatility and
   correlation baselines are mandatory.
3. Generalization is weak. Valdivia (2023) finds the Gidea-Katz pattern does
   not clearly extend to the 2018 trade war, COVID-19 or 2022; H0/H1/H2 and
   simpler diagram descriptors (height, width, inv = height * width) can behave
   differently across episodes.
4. Hyperparameters matter. Window size, embedding dimension and delay strongly
   affect norms (Katz and Biem, 2021). Freeze a primary configuration and report
   sensitivity as secondary analysis.
5. Exogenous shocks are different. Sudden news-driven crashes are unlikely to
   be anticipated by endogenous topological build-up; classify episodes.
6. Few episodes. There are only a handful of major drawdown episodes in 20+
   years; avoid treating highly correlated daily observations as independent and
   report episode-level results.
7. Critical slowing down is mixed. Empirical studies find CSD evidence for some
   crises (e.g. Black Monday 1987) and weak or insignificant evidence for
   others, so CSD indicators are useful baselines but not a settled answer.
8. Forums highlight the practical risks: fat tails, rare events and low signal
   make crash prediction hard; claims should be out-of-sample and modest.

Key sources: Gidea and Katz (2018); Ismail et al. (2020); Baitinger and Flegel
(2021); Valdivia (2023); Katz and Biem (2021); "Topological features of
multivariate distributions" (2021); MDPI Computers 2025 causal detector (F1 0.50,
mean lead ~34 days, misses two of four crises); Frontiers AMS 2022 PH + CSD;
Empirical Economics 2018 CSD study; Goel et al. (2026); "Persistent Homology
for Time Series: a Selective Review" (TMLR 2026).

## 5. What to borrow and what to do differently

Borrow:

- Pre-registered analysis plan and explicit rejection criteria for the thesis.
- Leakage-free walk-forward evaluation with purge and embargo.
- Negative-control tests showing that a naive shuffled split produces spurious
  AUC while purged evaluation does not.
- Baseline contract: realized volatility, VIX, mean pairwise correlation,
  leading correlation eigenvalue, CSD variance and lag-1 autocorrelation; GARCH
  as a later baseline.
- Homological-derivative features between consecutive windows, with strictly
  causal trailing normalization.
- Raw versus normalized diagrams; H0/H1/H2 and simple descriptors such as
  inv = height * width.
- Episode-level tables: detected/missed, lead/lag in days, AUC, PR-AUC, lift.
- Synthetic ground-truth oracles and property tests before market computation.

Do differently:

- Integrate earnings announcement alignment and cross-sectional data from the
  Quant500 universe, which none of the surveyed finance repositories do.
- Treat the thesis as falsifiable: reject it if TDA adds no incremental signal
  over the baseline suite in purged walk-forward folds.
- Keep the primary analysis narrow and pre-specified, with the wider feature
  battery and hyperparameter grid reported as sensitivity analyses.
- Report negative or mixed results honestly (the strongest external repos do).

## 6. Implications for Phase 1

- Write and freeze `docs/ANALYSIS_PLAN.md` before computing market TDA results.
- Build a synthetic lab with known topology and dynamical systems; use oracle
  tests for H0/H1/H2 persistence, landscape norms, entropy and Takens recovery.
- Implement causal Takens embedding, AMI/FNN diagnostics and sliding-window
  alignment.
- Implement a bounded feature battery: landscape norms, persistent entropy,
  Betti curves, total/max persistence, inv descriptors, raw vs normalized
  diagrams and homological-derivative distances; trailing causal normalization.
- Add baseline features (VIX, mean pairwise correlation, leading eigenvalue,
  CSD) if not already present, plus synthetic surrogate generators and a
  null/power calibration gate.
- Exit Phase 1 only when oracles, causality tests, null calibration, runtime
  budget and frozen feature schema all pass.

## 7. References

- Gidea and Katz (2018): https://arxiv.org/abs/1703.04385
- Ismail et al. (2020): https://ieeexplore.ieee.org/document/9250440
- Baitinger and Flegel (2021): https://link.springer.com/article/10.1007/s11408-020-00377-x
- Valdivia (2023): https://www.aimspress.com/article/doi/10.3934/QFE.2023019
- Katz and Biem (2021): https://www.sciencedirect.com/science/article/pii/S0378437121000881
- Covariance dependency (2021): https://www.sciencedirect.com/science/article/pii/S1007570421003087
- MDPI Computers (2025): https://www.mdpi.com/2073-431x/14/10/408
- Frontiers AMS (2022): https://www.frontiersin.org/articles/10.3389/fams.2022.940133/full
- Empirical Economics (2018): https://link.springer.com/article/10.1007/s00181-018-1527-3
- Persistent Homology for Time Series review (2026): http://www.laurentoudre.fr/publis/TMLR2026.pdf
- Quant StackExchange: https://quant.stackexchange.com/questions/7112/topological-methods-in-finance
- Math StackExchange: https://math.stackexchange.com/questions/1932207/applications-of-persistent-homology
- MathOverflow (Takens): https://mathoverflow.net/questions/304683
- Economics StackExchange: https://economics.stackexchange.com/questions/11748
