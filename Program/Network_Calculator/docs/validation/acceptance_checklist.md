# Acceptance Checklist

## Technical Gates

- `python -m unittest discover -s tests` passes.
- `stage01_setup_and_params.enforce_parameters()` round-trips the live `parameters.txt` without dropping keys.
- Stage 10 writes the canonical keys from `gridplanner_core/spec_profile.py`.
- Stage 12 can build a final summary from both canonical and legacy Stage 10 runs.
- `network_truth.json` is present after a run and contains rooted reachability counts.
- `deliverables_manifest.json` is present after Stage 12.
- `network_package.kml` opens in Google Earth.

## Data Integrity Gates

- `cust_out.shp` served count matches rooted service count in `network_truth.json`.
- `exceptions.shp` contains explicit `NO_PATH` entries for demoted disconnected customers.
- No unresolved Stage 10/12 key mismatch remains in the run summary.
- Stage 6 connectivity report is emitted.

## Engineering Review Gates

- Pole spacing and pole types look credible on a reference project.
- Remote rule outcomes match the active Variables-tab policy.
- PME placement matches the chosen spacing rule.
- Support outputs distinguish stay versus strut and flag manual-review cases.
