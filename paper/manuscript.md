# Beyond Error Cancellation: Cross-Building Residual Dependence and Portfolio-Level Uncertainty in Building Energy Measurement and Verification

Yu Song

University of New Mexico, USA

Corresponding author: yusong1@unm.edu

## Abstract
Building-level energy baseline errors may cancel when aggregated, but cancellation of signed errors does not establish that portfolio uncertainty follows an independence assumption. This study examined synchronized residual dependence across five baseline models using observed electricity data from Building Data Genome Project 2 (BDG2) and matched candidate buildings from ComStock 2025 Release 2. The matched five-model cohorts comprised 182 observed and 833 simulated buildings. The analysis compared observed portfolio residual variance with the sum of individual residual variances, using nested portfolios and common reporting dates within geographical groups. At 20 buildings, the weather-group-equal median daily variance inflation factor (VIF) ranged from 2.25 to 3.94 in BDG2 and 5.24 to 8.92 across the two literal-clock ComStock transfer directions. With only five balanced BDG2 weather groups, only the simplest model had a descriptive 95% bootstrap interval entirely above one; all five ComStock models did under both calendar hypotheses. Prior-only synchronous block resampling improved interval scores relative to independent resampling in the reported BDG2 configuration, yet coverage was only 48–51% against a nominal 90% target. Exploratory reliability screening did not consistently transfer across datasets. These findings distinguish absolute prediction accuracy, signed error cancellation and portfolio residual risk, and motivate explicit dependence assessment rather than automatic independence assumptions. Simulated calendar provenance, limited independent geographical groups and the absence of verified retrofit counterfactuals constrain interpretation.

**Keywords:** energy baseline; measurement and verification; portfolio uncertainty; covariance; building energy; block bootstrap

## 1. Introduction
Measurement and verification (M&V) compares observed reporting-period energy use with a modeled counterfactual. Baseline prediction error contributes to uncertainty in estimated savings, particularly when several buildings are combined into a program-level estimate. The ability of individual errors to offset one another is useful but does not imply that uncertainty decreases at the rate expected under independent errors.

Prior work has evaluated public-domain baseline algorithms and aggregate prediction bias (Granderson and Price, 2014; Granderson et al., 2015, 2016), including utility program applications (Granderson et al., 2017). Temporal autocorrelation and inadequate savings-interval coverage are established concerns (Touzani et al., 2019). The contribution of this study is a scoped empirical comparison of synchronized cross-building residual variance against its independence reference, not the variance identity itself or the first portfolio uncertainty study. Granderson et al. (2017, Section 3, author manuscript p. 7) explicitly aggregate individual savings uncertainties by root-sum-of-squares assuming statistically independent building results, while correcting within-building temporal autocorrelation. The empirical daily VIF evaluates the analogous independence-reference variance for synchronized prediction residuals, not their fractional savings uncertainty (FSU) estimator itself. This provides a concrete literature-grounded motivation without asserting that all M&V methods assume independence. Chen et al. (2025) relate trusted savings to baseline error and reporting data volume; Zou et al. (2026) evaluate randomized M&V for switchable retrofits. Neither screening nor virtual intervention is claimed as novel here.

This study asks whether the independence-reference variance is exceeded as portfolios grow, whether this phenomenon persists across baseline families and observed/simulated cohorts, and whether dependence-preserving resampling improves retrospective cumulative-error intervals. Calendar and risk-screening analyses provide sensitivity and exploratory extensions.

## 2. Data and methods
### 2.1 Observed and simulated cohorts
BDG2 (Miller et al., 2020) electricity and weather records were audited for 2016 training and 2017 reporting. Of 1,636 metadata entries, 1,334 were training-eligible under the initial joint-completeness rule; the successful matched five-model benchmark retained 182 buildings from a selected 205-building cohort. This is a conditional development cohort, not a representative census. The harmonized portfolio analysis retained ten sites overall and five weather groups supporting 20-building comparisons.

ComStock 2025 Release 2 AMY 2012 and 2018 candidate pairs were screened on shared observed metadata fields and simulated geography. Of 14,811 initial state/ID matches, 863 (5.83% of initial matches) passed the strict retained-field comparison and subsequent selection. All 863 produced four-model fits; 833 (96.52% of the 863) completed the five-model design in both directions under both calendar conventions. Matching 29 retained shared metadata fields does not establish identical simulator inputs or a controlled weather-only intervention.

The 2012 load series contains 35,040 quarter-hour records despite the leap-year weather series having 8,784 hourly records. Literal-clock and no-leap positional alignment were evaluated separately without choosing an interpretation based on prediction accuracy. Quarter-hour end labels were aggregated to hourly intervals; weather end labels were shifted to interval starts. Cross-year fitting uses common month-day-hour labels and never trains and tests on the same full year. The physical simulation calendar remains unresolved. Literal-clock results are displayed first for readability, not because this convention has been independently validated. Quality screening of the aggregated hourly energy does not exclude all individual negative or nonfinite quarter-hour values before aggregation; this is a remaining data-quality sensitivity.

### 2.2 Baseline models and metrics
Five baseline families were evaluated: M0 weekly hour-of-week profiles; M1 TOWT-like linear temperature hinges and occupied-hour interactions; M2 OpenDSM HourlyModel v1.2.7; M3 GAM-like spline features and ridge regression; and M4 XGBoost. M1 and M3 are research approximations, not certified implementations. OpenDSM data sufficiency and fitting restrictions were retained; synthetic UTC tags used for its API are not evidence of physical timezone alignment.

Define hourly residual e = predicted energy minus observed energy. In a genuinely untreated reporting window this would equal baseline-induced savings error under the assumed counterfactual; here it is an observable prediction residual used as a proxy, not an observed error in actual retrofit savings. Actual treatment status is not verified for BDG2. Hourly CVRMSE is RMSE divided by mean observed reporting load; cumulative signed error is summed residual divided by summed observed load, with absolute cumulative error its magnitude. Daily residuals require 24 valid hourly records. Normalized daily residuals divide by 24 times the training-period mean hourly load.

**Table 1. Fixed baseline model configurations.**

| Model | Features and fitting |
|---|---|
| M0 | Training mean by 168 hour-of-week bins; fallback to overall training mean |
| M1 | 168 hour-of-week indicators; temperature centered at 18°C; hinges at 0, 10, 18, 25 and 32°C; temperature terms interacted with weekday 08:00–17:00 proxy; least squares, rcond 1e-10 |
| M2 | OpenDSM 1.2.7 HourlyModel defaults; temperature converted to Fahrenheit; positive observed loads; synthetic UTC labels |
| M3 | Seven training-quantile knots, cubic spline, linear extrapolation; hour-of-week one-hot and occupied spline interaction; ridge alpha=1 |
| M4 | Temperature, hour, weekday and hour-of-week; 250 trees, depth 4, learning rate .05, subsample .8, column sample 1, L2=1, seed 42, histogram tree method, squared error |

M3 and M4 fit targets divided by the mean training load and rescale predictions. BDG2 M0/M1/M3/M4 use positive training loads with valid temperatures; ComStock uses nonnegative aligned training loads, and common five-model evaluation excludes zero reporting loads. The BDG2 integration records baseline and fitted-model disqualification fields but explicitly rejects reporting disqualification; ComStock explicitly rejects all three. A retrospective audit of the original BDG2 training log (run 47594732070) found empty baseline, model and reporting disqualification lists for all 182 successful buildings. Thus no additional exclusion was indicated by these recorded fields, despite the different explicit rejection logic. This does not establish independent certification. No reporting load is a predictor.

### 2.3 Portfolio dependence
For a portfolio of N buildings with daily residual vector e, the independence-reference variance is the sum of marginal sample variances. The joint variance is the sample variance of the synchronized sum. Their ratio VIF = Var(sum e_i) / sum Var(e_i) equals one when the net covariance contribution is zero; this does not prove independence. The standard-deviation ratio is sqrt(VIF). Signed bias is not included in this variance ratio. More explicitly,

$V_{joint}=\sum_i s_i^2+2\sum_{i<j}s_{ij},\qquad V_{ind}=\sum_i s_i^2,$

$\mathrm{VIF}=V_{joint}/V_{ind}.$

For normalized daily residuals, the daily portfolio-average standard deviations are $\sqrt{V_{joint}}/N$ and $\sqrt{V_{ind}}/N$. For unnormalized residuals, the analogous quantities divide the aggregate energy standard deviation by total training mean daily energy. These are dimensionless relative daily variability measures, not 30-day or annual savings confidence intervals. The square-root identity holds within a portfolio, not necessarily between separately aggregated medians.

Within each site or simulated county and experimental cell, the harmonized analysis requires at least 180 dates with complete residuals for all eligible buildings and models. Up to thirty seeded permutations (not necessarily unique subsets, with a single full-size subset) produce nested prefixes at sizes 2, 5, 10, 20, 50 and 100 where supported. Weekly results use complete nonoverlapping seven-day blocks. Common dates are fixed within each geographical group and policy/direction cell, not across different calendar policies. Both raw and training-energy-normalized residuals are evaluated. The main comparison balances geographical membership across sizes through N=20, aggregates subset medians within sites/counties and then equal-weights weather groups. Descriptive 95% percentile intervals use 5,000 group bootstrap draws. Exact weather-file hash groups need not be independent; sign tests and Holm adjustment are exploratory. No pooled cross-dataset effect is estimated.

### 2.4 Cumulative-error calibration and exploratory screening
BDG2 retrospective rolling 30-day pseudo-report windows start after the first 181 reporting days. U0 uses independent Gaussian errors with historical mean bias, U1 independently resamples contiguous residual blocks per building, U2 synchronizes block starts across buildings, and U3 restricts synchronized resampling to the most recent 90 days. U0 retains historical mean bias; U1–U3 resample uncentered residual blocks, not centered deviations. U3 is recent-history conditioning, not weather-conditioned calibration. The reported configuration uses 1,000 draws, seven-day blocks, five-building portfolios and nominal 90% intervals on common supported windows. Interval score penalizes interval width and misses. Calibration summaries average window results within sites and then equally across sites; this differs from weather-group median aggregation for VIF. Target windows do not overlap within a portfolio, but portfolios share buildings and dates. Calibration uses only prior residuals, but these residuals would not be observable after a real intervention.

The exploratory screening score is max(abs(L),abs(U))/30, with L and U the U2 normalized cumulative-error interval endpoints. Actual exceedance is abs(cumulative normalized error)/30 greater than a tolerance. Fixed tolerances are 2%, 5% and 10% of training daily energy; acceptance uses tolerance multipliers 0.5, 1 and 2 or no screen. We compare retention, conditional accepted error, and same-accepted-site baseline error; pooled-window comparisons are sensitivity analyses. No operational certification is inferred.

## 3. Results
### 3.1 Portfolio variance inflation
In the harmonized BDG2 analysis, median normalized daily VIF rose monotonically from approximately 1.14–1.18 at two buildings to 2.25–3.94 at twenty across the five models (Figure 1). The N=20 estimates for M0 through M4 were 3.943, 2.997, 2.250, 2.999 and 2.976. Their descriptive intervals were [2.535,7.700], [0.803,7.448], [0.798,5.544], [0.801,7.441] and [0.762,7.322], respectively (Figure 2). Thus the stronger fixed-date sensitivity does not reproduce interval exclusion of one for all BDG2 models.

ComStock yielded 125,480 portfolio evaluation records across 57 counties and 52 exact paired weather-file hash groups. At N=20, ten weather groups supported the balanced comparison. Literal-clock forward VIF estimates were 8.920, 5.676, 7.282, 5.639 and 5.578; reverse estimates were 8.727, 5.236, 7.820, 5.328 and 5.838. All ComStock descriptive intervals at this scale exceeded one under both calendar hypotheses. The single-county N=100 case is not a population estimate. Results demonstrate conditional empirical replication rather than a universal scaling law.

![Figure 1. Weather-group-equal median normalized daily VIF by portfolio size, with balanced geography and fixed dates within each experimental cell.](figures/fig1_balanced_scaling.png)

![Figure 2. N=20 daily VIF with descriptive 95% weather-group bootstrap intervals; group independence is not established.](figures/fig2_cluster_intervals.png)

The companion statistical tables (run 47904962740) report daily portfolio SD and its independence reference, raw-energy-weighted and weekly VIF, paired model contrasts, weather-group counts, and leave-one-group-out ranges. At N=20, BDG2 normalized daily portfolio SD for M0–M4 was 16.50%, 8.55%, 9.31%, 8.59%, and 8.31%, versus independence-reference SD of 8.86%, 5.79%, 6.21%, 5.80%, and 5.72%. Although OpenDSM had the lowest median VIF, its absolute normalized SD exceeded M1, M3 and M4. ComStock literal-clock forward portfolio SD was 14.89%, 3.72%, 5.81%, 3.71%, and 3.19%, and reverse SD was 16.16%, 3.38%, 5.48%, 3.50%, and 3.18%. Under no-leap alignment, OpenDSM had the lowest SD among the temperature-dependent models in both directions (15.61% and 17.31%). These are separate descriptive medians, not paired superiority claims. Normalized weekly VIF at N=20 ranged from 1.73 to 2.98 in BDG2, 5.78 to 8.79 in literal-clock forward ComStock, and 4.98 to 8.64 in reverse ComStock. These summaries retain metric-specific valid support; comparisons across metrics should not be interpreted as paired unless their support matches (Table S3).

### 3.2 Prediction accuracy and calendar sensitivity
For 833 strict ComStock buildings under literal-clock alignment, XGBoost had the lowest median hourly CVRMSE in both transfer directions (9.35%, 9.67%), whereas TOWT-like had the lowest median absolute cumulative error (0.514%, 0.553%). These are marginal medians, not paired superiority tests. Alternative calendar conventions materially change hourly performance (Figure S1); accuracy cannot identify the correct convention independently.

![Figure 3. Median hourly CVRMSE and absolute cumulative energy error for 833 ComStock buildings under literal-clock alignment.](figures/fig3_model_accuracy.png)

### 3.3 Calibration
In the five-building, seven-day-block, nominal 90% BDG2 configuration, independent-block coverage was approximately 0.44–0.48 across models and synchronized-block coverage approximately 0.48–0.51. Synchronous intervals had lower interval scores than independent blocks in this configuration but remained substantially undercovered. Recent-history restriction did not consistently improve results. These findings support retaining cross-building dependence in uncertainty analysis, not treating synchronization alone as a calibrated solution.

![Figure 4. Matched BDG2 rolling 30-day nominal 90% interval coverage and interval score; N=5 and seven-day blocks.](figures/fig4_calibration.png)

### 3.4 Screening
At five buildings, 5% tolerance and unit multiplier, the same-accepted-site BDG2 error-rate difference for OpenDSM was -28.03 percentage points with 18.07% site-equal retention. In literal-clock ComStock the corresponding differences were +2.50 and +6.30 points with 85.59% and 70.77% retention. Pooled-window weighting can reverse the direction. Screening efficacy therefore depends on dataset, model and weighting, and no universal threshold is supported.

![Figure 5. Same-accepted-site error-rate change under exploratory screening, N=5 and 5% tolerance; negative values indicate improvement.](figures/fig5_screening_sensitivity.png)

The absolute-risk comparison across the three primary dataset/direction cells is summarized in Figure 6.

![Figure 6. Normalized daily portfolio-average SD and independence reference, N=20, balanced geographical groups. Separate medians do not necessarily satisfy the within-portfolio square-root identity.](figures/fig6_absolute_risk.png)

## 4. Discussion
The portfolio variance identity clarifies why cancellation and dependence are compatible. Even when average absolute error decreases with portfolio size, positive net covariance can make the reduction slower than predicted by independence. A smaller VIF does not necessarily mean smaller absolute portfolio variance because the marginal variances also differ. Hourly model rankings likewise need not determine cumulative-error rankings.

The observed and simulated results have different evidential scopes. BDG2 is a real-world observational benchmark with unknown operational changes, limited groups and selection through successful model fitting and matched reporting support. ComStock provides a much larger conditional simulated cohort, but unresolved calendar and input equivalence prevent weather-only causal attribution. Shared weather and schedules are plausible contributors, not experimentally identified mechanisms. Prior calendar/weather residualization did not consistently remove covariance; a causal weather explanation is therefore unsupported.

The calibration findings indicate that synchronized sampling alone cannot address seasonal bias or nonstationarity. The exploratory screen illustrates a risk-retention tradeoff, but retrospective access to pseudo-untreated reporting residuals is a substantive barrier to operational use. Future work needs verified interventions, prospectively available uncertainty inputs, independent geographical and temporal replication, and validated simulation clocks.

## 5. Conclusions
Across the evaluated cohorts, portfolio residual variance often exceeded the independence reference and its median ratio grew with portfolio size. Evidence was more consistent in ComStock than in the small harmonized BDG2 groups. Explicit covariance accounting, separate cumulative-error metrics and transparent calibration diagnostics are warranted. The analysis neither estimates an intervention effect nor validates actual retrofit savings confidence intervals. These findings do not establish IPMVP compliance, causal climate effects, universal screening rules or a new theoretical variance identity.

## Protocol departures
The original protocol also proposed verified intervention injections and a controlled weather-only shift-response analysis. These are not completed evidence in this manuscript. The public ComStock outputs did not establish identical simulator inputs or physical calendar equivalence. Future-climate attribution was excluded. The retrospective interval and screening experiments do not establish prospective M&V validity. Frozen data tables are sourced from GitHub Actions runs 47856990600 (harmonized portfolios), 47606661671 (calibration), 47867228426 (screening), and 47767739504 (ComStock benchmark). Code: https://github.com/ys30/Climate-Robust-Building-Energy-Assessment . Permanent archival deposit remains pending; the source manifest hashes frozen result inputs, while the package manifest hashes assembled deliverables. Neither verifies independent scientific replication.

## Declarations
**Funding:** This research received no external funding.

**Author contributions (CRediT, author verification required):** Yu Song: Conceptualization, Methodology, Software, Formal analysis, Investigation, Data curation, Validation, Visualization, Writing – original draft, Writing – review & editing.

**Competing interests:** Author declaration pending confirmation.

**Data availability:** The source datasets are publicly accessible via https://github.com/buds-lab/building-data-genome-project-2 and https://comstock.nlr.gov/page/datasets. Frozen aggregate results and provenance are available in the research reproducibility candidate at https://github.com/ys30/Climate-Robust-Building-Energy-Assessment/actions/runs/48235282472/artifacts/16252126758 (temporary retention; permanent deposit pending).

**Code availability:** Analysis code and workflows are available at https://github.com/ys30/Climate-Robust-Building-Energy-Assessment/tree/97cc28c81b10e64ed4e9c15c91cc59ecbc01133b. No permanent DOI has been assigned.

**Declaration of generative AI and AI-assisted technologies (draft for author verification):** ChatGPT was used to assist with software development, analytical workflows, literature organization, drafting and revision. The author must verify the resulting code, analyses, citations and text and accepts responsibility for the final submitted work.

## References
- Granderson, J., & Price, P. N. (2014). Development and application of a statistical methodology to evaluate the predictive accuracy of building energy baseline models. Energy, 66, 981–990. https://doi.org/10.1016/j.energy.2014.01.074
- Granderson, J., Price, P. N., Jump, D. A., Addy, N. J., & Sohn, M. D. (2015). Automated measurement and verification: Performance of public domain whole-building electric baseline models. Applied Energy, 144, 106–113. https://doi.org/10.1016/j.apenergy.2015.01.026
- Granderson, J., Touzani, S., Custodio, C. Y., Sohn, M. D., Jump, D. A., & Fernandes, S. (2016). Accuracy of automated measurement and verification (M&V) techniques for energy savings in commercial buildings. Applied Energy, 173, 296–308. https://doi.org/10.1016/j.apenergy.2016.04.049
- Granderson, J., Touzani, S., Fernandes, S., & Taylor, C. (2017). Application of automated measurement and verification to utility energy efficiency program data. Energy and Buildings, 142, 191–199. https://doi.org/10.1016/j.enbuild.2017.02.040
- Touzani, S., Granderson, J., Jump, D. A., & Rebello, D. (2019). Evaluation of methods to assess the uncertainty in estimated energy savings. Energy and Buildings, 193, 216–225. https://doi.org/10.1016/j.enbuild.2019.03.041
- Miller, C., Kathirgamanathan, A., Picchetti, B., Arjunan, P., Park, J. Y., Nagy, Z., Raftery, P., Hobson, B. W., Shi, Z., & Meggers, F. (2020). The Building Data Genome Project 2, energy meter data from the ASHRAE Great Energy Predictor III competition. Scientific Data, 7, 368. https://doi.org/10.1038/s41597-020-00712-x
- Chen, Z., Xiao, F., Xiao, Z., & Chen, Y. (2025). Bridging the gap between data-driven baselines and energy saving uncertainty for building retrofit. Energy, 340, 139292. https://doi.org/10.1016/j.energy.2025.139292
- Zou, A., Raftery, P., Schiavon, S., Duarte, C., & Brager, G. (2026). Demonstrating the reliability of randomized measurement and verification for switchable control retrofits using a large open-source dataset. Applied Energy, 413, 127784. https://doi.org/10.1016/j.apenergy.2026.127784
- ComStock dataset documentation. https://comstock.nlr.gov/page/datasets
