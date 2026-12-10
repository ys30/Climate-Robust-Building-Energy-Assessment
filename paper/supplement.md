# Supplementary material — revision v7.8.1

## S1. Cohort construction and exclusions
BDG2: 1,636 metadata entries, 1,578 electricity series, 1,334 initial training-eligible, 1,286 jointly eligible for training and reporting, 205 selected for five-model benchmark, 182 successful matched fits. Fourteen fit and nine reporting failures were recorded in the five-model pilot. Ten sites support harmonized portfolios, five support balanced N=20. Initial weather audit: 19 sites, none exceeded 1% outside expanded training support; expanded range is a research proxy, not ASHRAE Guideline 14.
ComStock: bounded S3 inventory, 14,811 candidate state/ID pairs, 2,579 metadata pairs after conflict filtering, 863 strict matches across 29 retained shared fields. Allocation geography is not simulated geography. The scaled run completed 863 four-model and 833 strict five-model buildings, 13,808 and 16,660 metric rows respectively. Selection is conditional on metadata availability and model success; no population representativeness claim.

## S2. Model and date conventions
M0 weekly profile; M1 fixed temperature hinges with 168 hour-of-week indicators and occupancy interactions; M2 OpenDSM 1.2.7 strict sufficiency; M3 seven-knot cubic spline and ridge alpha 1; M4 XGBoost 250 trees, max depth 4, learning rate .05, subsample .8, lambda 1, random seed 42. See repository source for exact transformations. Synthetic UTC tags are API conventions only. Literal and no-leap positional alignment are alternative hypotheses, not established physical clocks. Both remove Feb 29 and use shared month-day-hour labels within each policy; support can differ between policies. Full-year cross-year validation has no in-sample comparator. Quarter-hour aggregation and finite/nonnegative checks follow frozen code; the new half-year experiments additionally reject invalid quarter-hours before aggregation and require four valid quarters per hourly total.

## S3. Portfolio calculation and uncertainty
Daily residuals sum 24 valid hourly values. Raw portfolio SD divides by total training daily energy; normalized portfolio SD divides by building count. VIF is invariant to common scaling but can change when individual building scales differ. Fixed common dates within each county/site and policy/direction, at least 180 days; fixed complete seven-day blocks. Nested seeded permutations, 30 repeats, up to N=100. Balanced geography through each maximum size; weather-group bootstrap 5,000 draws, descriptive percentile intervals, leave-one-group-out and exploratory sign-test Holm adjustment. Overlapping subsets and shared weather-year directions are not independent observations. No-leap and literal results must both be retained. Main BDG2 harmonized intervals for M1–M4 at N=20 include one; original less restrictive analysis is a sensitivity, not a replacement.

## S4. Retrospective cumulative-error calibration
Rolling prior-only history, 30-day nonoverlapping target windows, shared model support, 7/14-day blocks, 90/95% nominal levels. U0 Gaussian independent, U1 independent blocks, U2 synchronized blocks, U3 recent 90-day synchronized blocks. Interval score uses width plus 2/alpha times distance outside interval. No true retrofit counterfactual; previous reporting residuals are known only in the pseudo-report setting. Screening thresholds and multipliers are fixed exploratory settings. Same-site accepted error is conditional on sites with at least one acceptance; pooled comparisons weight windows instead. Neither constitutes a prospective certification rule.

## S5. Supplementary figures
![Figure S1. Alternative simulation calendar conventions.](figures/figS1_calendar_sensitivity.png)

![Figure S2. Normalized daily portfolio-average SD by alternative calendar conventions, N=20. Neither convention is independently established.](figures/figS2_absolute_risk_calendar.png)

## S6. Data tables and reproduction
- tables/table_g2_balanced_vif.csv: 100 core balanced model/size/cell rows, estimates and intervals.
- tables/table_g3_calibration.csv: 20 matched model/method rows.
- tables/table_g4_screening.csv: 25 same-site screening contrasts.
- tables/table_comstock_models.csv: 20 direction/policy/model median rows.
- tables/frozen_source_manifest.csv: SHA256 of 19 input result files.
- extended/: full harmonized statistics, rolling calibration summary, screening sensitivity and model metrics.

Exact run IDs: BDG2 benchmark 47594732070; rolling calibration 47606661671; ComStock scaled 47754949463; portfolio 47767739504; harmonized 47856990600; screening 47867228426; freeze 47870642028; figures 47887127593. Code https://github.com/ys30/Climate-Robust-Building-Energy-Assessment . Data https://github.com/buds-lab/building-data-genome-project-2 and https://comstock.nlr.gov/page/datasets . Python 3.12, dependencies pinned in repository requirement files; run-specific workflows document commands. Artifact retention is finite; permanent archive pending.

## S7. Open review gates
Author declarations; remaining full-text literature comparison (Granderson 2017 exact aggregation assumptions still require independently verified full text; see evidence_novelty_lock_v77.md); Scopus/WoS coverage; independent simulation clock provenance; visual inspection of rendered figures; complete bibliographic metadata; journal selection and formatting. No unsupported novelty or IPMVP compliance claims.

## S8. Reviewer-requested statistical tables and eligibility audit
Run 47904962740: table_S2_risk_intervals_loo.csv (200 rows), table_S3_absolute_sd_and_vif.csv (50 rows), table_S4_paired_model_contrasts.csv (160 rows). Metric-specific complete-case group support; separately aggregated medians are not algebraically interchangeable. Daily SD is relative to training energy, not an annual savings confidence interval. Original BDG2 run 47594732070 logs contain 182 successful done records, each with baseline, model and reporting disqualification fields equal to the string `[]`. ComStock explicitly rejected all three; BDG2 explicitly rejected reporting and recorded the other two. No additional exclusions indicated by the recorded fields; no independent certification.


## S9. Spatial dependence and conditional temporal inference
The frozen five-model cohort contains 182 buildings across 12 sites. Of 16,471 possible pairs, 14,873 have sufficient common daily support (1,477 within-site; 13,296 distinct-weather between-site; 100 shared-weather between-site). The latter category represents only one site-pair stratum. Correlations are summarized first within strata and then by stratum medians. The bootstrap synchronously resamples circular date blocks across buildings, with 300 draws per model and block length. Intervals condition on the sampled sites and do not establish independent geographical replication. Circular resampling assumes sufficient temporal exchangeability; seasonal nonstationarity may invalidate that approximation.

| Model | Within minus distinct-weather correlation | 14-day conditional 95% interval |
|---|---:|---|
| M0 | 0.260449 | [0.162428, 0.320068] |
| M1 | 0.151992 | [0.095850, 0.197771] |
| M2 | 0.109624 | [0.091336, 0.160832] |
| M3 | 0.152753 | [0.102006, 0.201609] |
| M4 | 0.162673 | [0.103060, 0.195462] |

Seven- and 30-day block intervals also excluded zero. These are sensitivity configurations, not independent hypothesis tests. Pair inclusion uses common five-model support; the correlation implementation uses model-specific finite masks within eligible pairs.

## S10. Strict half-year ComStock sensitivity
All 863 candidates completed the non-leap 2018-only four-model benchmark. The matched half-year experiment intersects month-day-hour keys across years and both calendar policies, screens each quarter-hour before aggregation, and fixes the 2018 H1 training-energy normalization across cells. Both 2012 and 2018 report years are evaluated. OpenDSM is omitted because the half-year baseline fails its sufficiency gate. Across 863 buildings, 27,616 building-level evaluations and 432,384 portfolio records were produced. A record is not an independent sampling unit. For N=20, raw daily portfolios, 12 counties and 2018 reporting:

| Model | Cross-minus-same VIF, literal | Cross-minus-same VIF, no-leap | Cross-minus-same normalized portfolio SD, literal | Cross-minus-same normalized portfolio SD, no-leap |
|---|---:|---:|---:|---:|
| M0 | 0.016403 | -0.410653 | 0.000039 | 0.044306 |
| M1 | -0.044382 | 2.361173 | 0.002144 | 0.110786 |
| M3 | 0.046422 | 2.487579 | 0.003191 | 0.104652 |
| M4 | -0.020744 | 1.827781 | 0.001937 | 0.139267 |

SD is the aggregate raw daily residual standard deviation divided by fixed total baseline daily energy. Pair differences precede county aggregation. Neither policy is verified as the physical 2012 simulation clock. Same-year dependence does not establish that the older cross-year estimates are free of calendar artifacts.

## S11. Baseline-only uncertainty intervals
The quarter-crossfit residuals are generated entirely within 2016 with seven-day boundary purges; the first day of each new quarter is masked before contiguous block sampling to prevent crossing model boundaries. B0 uses an independent Gaussian approximation; B1 independently samples blocks per building; B2 uses synchronous block starts. Two thousand draws per configuration. U4 uses fitted residuals from the same baseline year, design-rank degrees of freedom, absolute adjacent-hour correlation, BPA-inspired factor 1.26 and RSS aggregation of individual halfwidths. U4 is centered at zero; B0–B2 preserve historical bias. Report predicted energy enters U4, but observed report residuals do not enter calibration. The matched window selection is retrospective. This is not a certified implementation of ASHRAE Guideline 14 or IPMVP.

4,820 matched evaluation records per method, 19,280 total, no additional exclusions. For N=5, seven-day blocks, 30-day targets, nominal 90%, nine sites and 204 records per model/method:

| Model | Method | Coverage | Interval score |
|---|---|---:|---:|
| M0 | B0 | 0.157330 | 77.094235 |
| M0 | B1 | 0.372416 | 57.079749 |
| M0 | B2 | 0.485981 | 45.606841 |
| M0 | U4 | 0.328537 | 61.156665 |
| M1 | B0 | 0.246885 | 59.606774 |
| M1 | B1 | 0.420931 | 48.862983 |
| M1 | B2 | 0.505842 | 42.938885 |
| M1 | U4 | 0.283785 | 54.004848 |

B2 versus B1 is the more direct dependence comparison because the residual estimator and block length agree. U4 and B2 share the baseline information year but not the residual estimator or centering. Severe undercoverage remains. Interval score decomposes into width and lower/upper miss penalties; the earlier rolling calibration decomposition verified the identity for all 48,200 records. Normalized cumulative errors use training mean daily energy as denominator, not observed savings.

## S12. Temporal transferability
Baseline-only covariance forecasts use diagonal, full, and fixed 0.5/0.25 off-diagonal shrinkage. Fixed nonoverlapping and sliding 30-day windows are evaluated separately. Full covariance is not universally superior; shrinkage is a sensitivity rather than a tuned recommendation. Overlapping sliding windows and portfolios cannot be counted as independent replications; support changes across strides, so differences between stride summaries are not matched comparisons. Cross-fitting uses held-out quarters within the baseline year, not a rolling-origin forecast.

## S13. Mechanism and selection diagnostics
The weather/calendar adjustment uses first-half-to-second-half 2017 evaluation and reverse sensitivity. Calendar harmonics and weekday indicators are proxies, not verified academic schedules. Joint adjustment decreases within-site correlation for all five models but increases the median within-site cross-covariance for the four weather-dependent models. Distinct-weather between-site correlation increases. Changes in marginal variances may explain divergence between correlation and covariance; no causal attribution is justified.

| Selection stage | Count |
|---|---:|
| Metadata entries | 1636 |
| Electricity series | 1578 |
| Training eligible | 1334 |
| Joint training/report eligibility | 1286 |
| Sampled | 205 |
| Retained | 182 |

The 23 unsuccessful OpenDSM candidates had median area 12,190 m2 versus 5,523 m2 for retained buildings. Standardized mean differences for completeness were 0.956 and 1.000 for 2016 and 2017. Final retention is 14.15% of jointly eligible buildings. Selection diagnostics are descriptive, not bias correction or population weights.

## S14. Revision provenance ledger
The following workflow runs and artifacts contain the added results. Workflow success is execution evidence, not independent reproduction. Artifact retention is finite.

| Experiment | Run | Artifact |
|---|---:|---:|
| Same-year ComStock | 48373502013 | 16320325352 |
| Cross-site BDG2 | 48368301299 | 16316352554 |
| Baseline risk forecast | 48373671456 | 16318563592 |
| Sliding risk forecast | 48376224795 | 16321171644 |
| Conditional date blocks | 48379614694 | 16323224627 |
| Interval score decomposition | 48380907448 | 16323905468 |
| BPA-derived FSU RSS | 48385223539 | 16324078721 |
| Weather/calendar adjustment | 48385651805 | 16325638288 |
| Selection audit | 48386243916 | 16326322914 |
| Matched ComStock | 48388454434 | 16329473800 |
| Baseline-only intervals | 48393472171 | 16327638594 |

The previous full-year tables and figures remain distinct from strict half-year results. Updated figure numbering, consolidated artifact hashes, rendered-document inspection, author confirmations, permanent DOI and full-text literature verification remain open. See docs/evidence_novelty_lock_v77.md.
