# Research reproducibility deposit candidate — v5.7
Title: Beyond Error Cancellation: Cross-Building Residual Dependence and Portfolio-Level Uncertainty in Building Energy Measurement and Verification.
Status: private handoff candidate for owner review; not a published deposit, not peer reviewed, no DOI assigned.
Scientific source: 97cc28c81b10e64ed4e9c15c91cc59ecbc01133b. Verified candidate: run 48111781808, artifact 16191607690.
Software folder: allowlisted source, tests, requirements and workflows from the exact scientific commit.
Results folder: frozen aggregate tables and eight figures; no building-level raw loads, weather records, individual metrics or residuals. Extended aggregate summaries included only by explicit filename.
Provenance folder: source commit, original frozen input manifest, run inventory, protocol and rights review. Original package hashes are checked before copying; SHA256SUMS in this deposit describes only the new archive files. A hash is not independent replication.
Reproduction: Python 3.12; install requirements.txt and run python -m pytest -q from software. Full pipeline requires additional pinned requirements and upstream data as documented in workflows. Figure reproduction uses the frozen aggregate tables and scripts in src. See archive_plan_v56.md for rights and publication gates.
Scientific scope: conditional observed and simulated cohorts, no verified retrofit counterfactual, no physical calendar resolution, no causal climate attribution or standards compliance. Small independent-group count and severe interval undercoverage remain limitations.
Do not publish until owner confirms rights, creators, affiliations, license, access and journal policy. No license is granted by this document. Excludes manuscript, cover letter, highlights, internal peer-review drafts and author placeholders.
