# Climate-Robust Building Energy Assessment

Research candidate v5.5.4; internal review and archive preparation, not a submitted or peer-reviewed paper.

**Beyond Error Cancellation: Cross-Building Residual Dependence and Portfolio-Level Uncertainty in Building Energy Measurement and Verification**

## Research question
How does synchronized cross-building baseline prediction error change portfolio variance relative to an independence reference? CalTRACK, OpenDSM and IPMVP provide methodological context; this is not a compliance assessment or causal climate attribution.

## Frozen findings
- Five-model matched cohorts: 182 observed BDG2 buildings (2016 training, 2017 reporting) and 833 simulated ComStock 2025 Release 2 buildings (AMY2012/2018 reciprocal transfers).
- Balanced N=20 normalized daily variance inflation factor: 2.25–3.94 for BDG2 (five weather groups; four of five descriptive intervals include one), 5.24–8.92 for literal-clock ComStock (ten weather groups).
- Relative VIF and absolute portfolio SD can rank models differently.
- Synchronized blocks improve interval scores in the reported BDG2 configuration, but empirical coverage remains about 48–51% at nominal 90%.
- Screening performance does not consistently transfer. Simulated calendar provenance is unresolved; both alignment hypotheses are reported. No actual retrofit counterfactual is verified.

## Reproduction
Use Python 3.12 and the pinned requirements for the relevant workflow. Run `python -m pip install -r requirements.txt` and `python -m pytest -q` for core tests. The final candidate run passed 27 tests. Full experiments use the run-specific workflows and additional requirements; core installation alone is not a full reproduction.

- [Protocol](docs/protocol_v3.md)
- [Manuscript](paper/manuscript.md) and [supplement](paper/supplement.md)
- [Visual QC](docs/final_visual_qc_v555.md)
- [Verified candidate run](https://github.com/ys30/Climate-Robust-Building-Energy-Assessment/actions/runs/48111781808)
- [Candidate ZIP](https://github.com/ys30/Climate-Robust-Building-Energy-Assessment/actions/runs/48111781808/artifacts/16191607690) (temporary Actions retention)
- [Archive preparation](docs/archive_plan_v56.md)

Raw inputs are available from [BDG2](https://github.com/buds-lab/building-data-genome-project-2) and [ComStock](https://comstock.nlr.gov/page/datasets). No blanket license is asserted for this repository or third-party inputs. Author approval, remaining literature checks, permanent DOI and final journal requirements are outstanding.
