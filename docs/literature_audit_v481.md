# v4.8.1 literature and results audit
Frozen tables run 47870642028 succeeded: 27 tests, 19 input files, 8188 G2 rows, 320 G3 rows, 1200 G4 rows, 16660 ComStock model rows. Artifact 16084645076.
## Evidence ledger (2026-12-07)
- Granderson & Price (2014), https://doi.org/10.1016/j.energy.2014.01.074 : publisher/LBNL abstract checked; baseline prediction evaluation and aggregation.
- Granderson et al. (2015), https://doi.org/10.1016/j.apenergy.2015.01.026 : public author/report version https://eta-publications.lbl.gov/sites/default/files/lbnl-187596.pdf inspected, section 3.4 and discussion. Groups buildings by NAICS and compares annual aggregate signed bias with individual absolute bias; discusses random portfolios and prescreening. This is direct prior portfolio research. The inspected sections do not establish the same synchronized residual covariance / independent-variance contrast. Relative error reduction and VIF greater than one can coexist. No first-ever claim.
- Granderson et al. (2016), https://doi.org/10.1016/j.apenergy.2016.04.049 : publisher abstract checked; 537 buildings, ten models.
- Granderson et al. (2017), https://escholarship.org/uc/item/61r4t6jt : indexed excerpts indicate utility program portfolio uncertainty aggregation; full page access failed; equations still require review.
- Touzani et al. (2019), https://doi.org/10.1016/j.enbuild.2019.03.041 : LBNL abstract checked, 69 buildings, four models, undercoverage and temporal autocorrelation; do not claim first uncertainty underestimation finding.
- Granderson et al. (2020), https://doi.org/10.1016/j.energy.2020.118669 : LBNL abstract checked; DSM portfolio spatiotemporal impacts.
- Chen et al. (2025), https://doi.org/10.1016/j.energy.2025.139292 : publisher highlights and abstract checked; uncertainty penalty and trusted savings, G4 not novel by itself.
- Zou et al. (2026), https://doi.org/10.1016/j.apenergy.2026.127784 : publisher abstract and introduction checked; virtual intervention and randomized switchback, 639 buildings. Distinct from residual covariance question; no virtual intervention novelty.
- 2026 preprint https://arxiv.org/abs/2607.25382 : search record only, not peer-reviewed status verified; controlled numerical setting and autocorrelated errors; full text pending.
## Positioning
Empirical characterization of synchronized cross-building baseline residual covariance relative to independence, across model families, matched portfolio sizes and observed/simulated cohorts. Not a new variance identity, first portfolio aggregation study, first screening method or first undercoverage finding. G2 central, G3 complementary, G1/G4 sensitivity/exploratory. Fixed-date BDG2 M1-M4 intervals include one; preserve. ComStock calendar provenance unresolved. Prior reporting residuals unavailable for actual treated counterfactual; no certification.
## Open gates
Full-text review of 2017 program aggregation equations, Chen, Touzani, Zou and newer preprint; Scopus/WoS and population NMEC/comparison-group literature not exhaustive. Verify remaining protocol DOI leads. Do not assert definitive novelty or IPMVP compliance.
