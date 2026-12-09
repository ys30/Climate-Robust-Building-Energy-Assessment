# v7.7 evidence lock and novelty positioning (2026-12-09)

## Verified execution evidence
Numbers below are from successful GitHub Actions logs, not an independent replication. Preserve frozen source artifacts; do not treat evaluation records as independent observations.

| Topic | Run | Artifact |
|---|---:|---:|
| Same-year ComStock | 48373502013 | 16320325352 |
| Cross-site BDG2 | 48368301299 | 16316352554 |
| Baseline risk forecast | 48373671456 | 16318563592 |
| Rolling risk forecast | 48376224795 | 16321171644 |
| Conditional date blocks | 48379614694 | 16323224627 |
| Interval score decomposition | 48380907448 | 16323905468 |
| BPA-derived FSU RSS | 48385223539 | 16324078721 |
| Weather/calendar adjustment | 48385651805 | 16325638288 |
| Selection audit | 48386243916 | 16326322914 |
| Matched ComStock half-years | 48388454434 | 16329473800 |
| Baseline-only intervals | 48393472171 | 16327638594 |

### Main evidence
- BDG2: 182 of 1,286 jointly eligible buildings; 205 attempted, 23 OpenDSM failures. Selection is material: area median 5,523 vs 12,190 m2 for success vs failure; completeness SMD 0.956/1.000 (2016/2017). No population representativeness claim.
- Within vs distinct-weather between-site daily correlation contrasts for five models: 0.260449, 0.151992, 0.109624, 0.152753, 0.162673; conditional 14-day block intervals [0.162428,0.320068], [0.095850,0.197771], [0.091336,0.160832], [0.102006,0.201609], [0.103060,0.195462]. Fixed cohort temporal uncertainty only; overlapping pairs not independent; shared weather only one site-pair stratum.
- ComStock 863 buildings, non-leap 2018 same-year experiment supports dependence without cross-year clock remapping. Matched half-year study: 432,384 portfolio records, 27,616 building-level evaluations. For 2018 report, 20-building raw daily portfolios, 12 counties: cross-minus-same VIF under literal policy 0.016403,-0.044382,0.046422,-0.020744; under no-leap -0.410653,2.361173,2.487579,1.827781 (M0/M1/M3/M4). Calendar truth unresolved. Do not infer climate effect.
- Baseline-only comparison: 4,820 matched evaluation records per method across levels, models and block lengths, 19,280 total. N=5, 30-day report, 7-day block, nominal 90%, nine sites, 204 records per model/method. M0/M1 coverage B0 .157330/.246885, B1 .372416/.420931, B2 .485981/.505842, U4 .328537/.283785. Interval scores B0 77.094235/59.606774, B1 57.079749/48.862983, B2 45.606841/42.938885, U4 61.156665/54.004848. B methods use purged quarter crossfit, U4 full-year fitted residuals and predicted report energy; same baseline information year, not identical estimator or residual type. Severe undercoverage persists. No standard compliance or genuine retrofit claim.
- Weather/calendar forward adjustment reduces within-site rho in all five models, but within-site cross-covariance increases for four weather models. Descriptive, not causal. Calendar proxies not verified campus schedules.
- Historical covariance forecasts show conditional benefits from shrinkage, not universal transferability. Do not select shrinkage on report results.

## Targeted public literature search, 2026-12-09
Search terms: building energy measurement verification portfolio savings uncertainty correlated buildings; cross-building correlated residuals bootstrap; baseline prediction error spatial correlation; Zou 2026 building data genome virtual intervention.
Access level: search-index abstracts/snippets and bibliographic records; attempts to open the 2017 eScholarship record and 2019 publisher full text were blocked. Not a systematic review. No full-text formula verification implied by this note.

| Record | Public link | Relevance / boundary |
|---|---|---|
| Granderson et al. 2014 | https://doi.org/10.1016/j.energy.2014.01.074 | Baseline predictive accuracy methodology precedes this work. |
| Granderson et al. 2015 | https://www.sciencedirect.com/science/article/abs/pii/S030626191500032X | Portfolio error cancellation and relative error reduction already studied. |
| Granderson et al. 2016 | https://doi.org/10.1016/j.apenergy.2016.04.049 | Comparative public and commercial M&V baselines precede this work. |
| Granderson et al. 2017 | https://www.sciencedirect.com/science/article/abs/pii/S0378778817300294 | Utility program data, portfolio aggregation of savings and uncertainty. Exact independence assumption needs full-text verification. |
| Touzani et al. 2019 | https://bies.lbl.gov/publications/evaluation-methods-assess-uncertainty | Underestimation of single-building savings uncertainty and hourly temporal autocorrelation already established; compare cross-validation and Guideline 14. |
| Multiple buildings EPC baseline selection (2021) | https://www.sciencedirect.com/science/article/pii/S0378778821004679 | Multiple-building M&V model selection precedes this work; inspect full text for aggregation scope. |
| Chen et al. 2025 (author metadata to verify) | https://doi.org/10.1016/j.energy.2025.139292 | Statistical framework for baseline and savings uncertainty. |
| Zou et al. 2026 | https://doi.org/10.1016/j.apenergy.2026.127784 | 639 BDG2 buildings, virtual weather-dependent control intervention and randomized switchback M&V; using BDG2 or virtual intervention is not novelty. |
| Probabilistic adaptive reference-day selection (2026) | https://www.sciencedirect.com/science/article/pii/S0378778826007243 | Distributional savings verification; inspect full text. |
| 2026 preprint | https://arxiv.org/abs/2607.25382 | Controlled numerical validation and Bayesian autocorrelated errors; peer review status not established. |

## Proposed contribution wording
We quantify the site structure of cross-building baseline residual dependence, distinguish variance inflation relative to independent aggregation from absolute cumulative portfolio error, and assess whether historical dependence improves future uncertainty prediction. The novelty claim is empirical and comparative, not the covariance identity, RSS algebra, discovery of undercoverage, or block bootstrap itself. No priority or first-ever claim pending fuller literature review.

## Outstanding gates
Full-text checks of closest studies, database coverage (Scopus/WoS if available), standard formula verification, matched results integrated into main text and supplement, figure/table source freeze, author declarations and archive DOI, fourth simulated review. Preserve sole-author UNM/no external funding convention subject to author verification. Do not submit yet.
