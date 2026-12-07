# Second-round internal simulated review — v5.3 candidate
Source: current manuscript, supplement, submission checklist, revision response and seasonal_calibration.py; assembly run 47935183667 succeeded. Four perspectives from one assistant, not external peer review. No visual inspection of rendered artifact claimed.

## R1 M&V — revision still required
The distinction between FSU and daily VIF and the Granderson 2017 independence reference is substantially improved. The central claim is appropriately empirical. Explicitly define the signed residual as prediction minus observation, and limit the practical implication to diagnostic assessment. Add a sentence that the study does not estimate intervention effect or empirically validate a savings confidence interval. Report screening retention jointly with risk; avoid implying prospective certification.

## R2 Statistics — revision still required
The absolute SD results address the prior major concern. The five BDG2 weather groups and descriptive intervals should stay in abstract and main results. The manuscript currently reports group count in methods/results but not abstract. Report U1/U2 empirical coverage numerically in abstract or conclusion. Distinguish site-equal averaging for calibration from weather-group medians for VIF. Seasonal calibration source uses mean-biased Gaussian U0 and empirical uncentered block sums; explicitly state that it is not centered residual-only resampling. U3 is recent-history, not weather-conditioned. The 30-day windows do not overlap within a portfolio, but portfolios share buildings and dates. No confirmatory p-value claim. Separate metric support and separately summarized medians preserved.

## R3 ML/data — scoped acceptance of limitations
The model configuration and actual BDG2 disqualification log audit are satisfactory for descriptive comparison. ComStock leap semantics and preaggregation quality remain unresolved. Treat both conventions symmetrically; the literal-clock results are a named presentation choice, not verified physical time. Do not describe ComStock as controlled weather substitution. Report the 863/14,811 conditional matching fraction and 833/863 fit fraction. No new training mandatory for narrowed claim, but independent source clock validation would materially strengthen the study.

## R4 novelty/reproducibility — submission gates remain
The direct Granderson 2017 equation comparison addresses the main prior concern, but systematic coverage and other full texts remain incomplete. Bibliographic metadata must be checked, including full BDG2 citation and Touzani pagination. Figure 6 is referenced in section 3.1 but displayed after Figure 5: acceptable sequential numbering, but reference order needs adjustment for journal submission. Actual PDF pages and figure appearance not inspected. Explicitly distinguish source manifest from package manifest; archive code and data results with persistent identifiers. Confirm all author declarations and AI-use statement before submission.

## Editorial assessment
Further focused revision before submission. No new large-scale training is recommended on this internal review alone. Major scientific scope concerns are substantially addressed, not eliminated. Remaining gates include visual quality, journal requirements, literature completeness, author approval and archive. 
