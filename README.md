# Climate-Robust Building Energy Assessment

Project A+ v3.0 | Research in progress; no empirical conclusions yet.

Core: cross-building baseline-error covariance and portfolio cumulative energy savings uncertainty under weather variation, using CalTRACK, OpenDSM and IPMVP Option C as methodological context. BDG2 provides operational observations; controlled multi-year ComStock weather swaps are proposed for model-based weather effects, subject to feasibility audit.

## Phase 0
Install `pip install -r requirements.txt`; run `python -m pytest -q`. The GitHub workflow downloads BDG2 weather and reports per-site 2016–2017 shift and completeness. Alternatively run `python -m src.weather_shift --input data/weather.csv`. Outputs include source SHA256. Freeze an upstream revision before formal experiments.

Portfolio utilities are tested primitives, not yet a calibrated interval estimator. Expanded temperature support is an exploratory proxy, not ASHRAE compliance. No empirical results are claimed. See `docs/protocol_v3.md`.
