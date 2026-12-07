# Internal simulated review (four perspectives; not independent external peer review)

## R1 — Building energy and M&V
Major revision. The residual is a pseudo-untreated baseline error, not verified retrofit savings error. Reframe operational implications accordingly. Clarify that rolling calibration requires observed prior reporting residuals, which are not available as counterfactual errors after real intervention. Define energy units, training normalization, and distinction between VIF and a savings confidence interval. Discuss actual program aggregation practice after obtaining Granderson 2017 equations. Avoid compliance language. 

## R2 — Statistics
Major revision. The descriptive group bootstrap uses only five BDG2 groups at n=20, and four model intervals include one. Report this prominently; do not treat overlapping subsets or ComStock directions as independent. Include a table of group counts and leave-one-out ranges. Present paired absolute SD alongside VIF, since a smaller denominator can inflate the ratio without larger absolute error. Show raw and weekly sensitivities. Explain 30 seeded permutations versus unique portfolios. Clarify that fixed dates are within a cell, not across policies. Sign-test Holm results are exploratory; no definitive inference.

## R3 — Machine learning and data engineering
Major revision. The strongest ComStock result is conditional on unresolved leap-year semantics; neither mapping is established and model accuracy cannot resolve it. Explicitly distinguish 29-field matching from identical simulator inputs. Audit quarter-hour nonfinite/negative values before summing in any future robustness run; current code filters at hourly aggregate. Describe exact training scales, features, and strict model selection; no claim that XGBoost is significantly superior from marginal medians. Report cohort selection and missingness. Consider a compact model configuration table.

## R4 — Novelty and reproducibility
Major revision. Current references are a DOI ledger, not a finished bibliography. Obtain and compare Granderson 2017, Touzani 2019, Chen 2025 and Zou 2026 full texts; no first-ever claim. Add explicit equations and figure captions in main text. Put source run IDs and permanent archive plan in data availability statement. Confirm author, affiliation, funding, competing interests and contributions; do not infer. Inspect actual rendered figures and manuscript pages. Document deferred protocol E3 and G1 weather shift-response, not completed evidence. A package hash audit is not independent replication.

## Editorial decision
Revise before submission. G2 is a useful descriptive empirical contribution if scoped to evaluated cohorts; G3 complements it; G1/G4 sensitivity and exploratory findings. No mandatory new large model fits at this stage. Priority: reporting accuracy, exact literature comparison, complete source tables, rendered document QC, and reproducibility. These are simulated reviewer perspectives from one assistant, not four external reviewers.
