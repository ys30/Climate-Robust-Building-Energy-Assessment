# Supplementary material — working candidate

## S1. Cohort construction and exclusions
BDG2: 1,636 metadata entries, 1,578 electricity series, 1,334 initial training-eligible, 205 selected for five-model benchmark, 182 successful matched fits. Fourteen fit and nine reporting failures were recorded in the five-model pilot. Ten sites support harmonized portfolios, five support balanced N=20. Initial weather audit: 19 sites, none exceeded 1% outside expanded training support; expanded range is a research proxy, not ASHRAE Guideline 14.
ComStock: bounded S3 inventory, 14,811 candidate state/ID pairs, 2,579 metadata pairs after conflict filtering, 863 strict matches across 29 retained shared fields. Allocation geography is not simulated geography. The scaled run completed 863 four-model and 833 strict five-model buildings, 13,808 and 16,660 metric rows respectively. Selection is conditional on metadata availability and model success; no population representativeness claim.

## S2. Model and date conventions
M0 weekly profile; M1 fixed temperature hinges with 168 hour-of-week indicators and occupancy interactions; M2 OpenDSM 1.2.7 strict sufficiency; M3 seven-knot cubic spline and ridge alpha 1; M4 XGBoost 250 trees, max depth 4, learning rate .05, subsample .8, lambda 1, random seed 42. See repository source for exact transformations. Synthetic UTC tags are API conventions only. Literal and no-leap positional alignment are alternative hypotheses, not established physical clocks. Both remove Feb 29 and use shared month-day-hour labels within each policy; support can differ between policies. Full-year cross-year validation has no in-sample comparator. Quarter-hour aggregation and finite/nonnegative checks follow frozen code; finer quarter-hour quality checks are a future sensitivity.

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
Author declarations; remaining full-text literature comparison (Granderson 2017 independence assumption inspected in extracted text; see literature_audit_v52.md); Scopus/WoS coverage; independent simulation clock provenance; visual inspection of rendered figures; complete bibliographic metadata; journal selection and formatting. No unsupported novelty or IPMVP compliance claims.

## S8. Reviewer-requested statistical tables and eligibility audit
Run 47904962740: table_S2_risk_intervals_loo.csv (200 rows), table_S3_absolute_sd_and_vif.csv (50 rows), table_S4_paired_model_contrasts.csv (160 rows). Metric-specific complete-case group support; separately aggregated medians are not algebraically interchangeable. Daily SD is relative to training energy, not an annual savings confidence interval. Original BDG2 run 47594732070 logs contain 182 successful done records, each with baseline, model and reporting disqualification fields equal to the string `[]`. ComStock explicitly rejected all three; BDG2 explicitly rejected reporting and recorded the other two. No additional exclusions indicated by the recorded fields; no independent certification.
