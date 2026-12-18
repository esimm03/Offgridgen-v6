# OffGridGen (Version 6)

OffGridGen is a staged GIS workflow for planning low-voltage village networks from customer points, a power source, and optional routing constraints.

## What Changed In This Pass

- Added a versioned engineering profile and requirements matrix in [docs/spec/KUDURA_2026_V1.md](/G:/My%20Drive/Ethan/Work/Ignite/Grid%20Gen%20Project/Program%20Container/Network_Calculator/docs/spec/KUDURA_2026_V1.md).
- Expanded the Stage 1 schema so engineering rules are first-class Variables-tab settings.
- Added canonical Stage 10 contract handling across Stages 10, 11, and 12.
- Added rooted network truth artifacts in `network_truth.json`.
- Added rooted validation hooks for Stage 9 and connectivity reporting for Stage 6.
- Added direct KML export and a deliverables manifest in Stage 12.

## Running The GUI

```powershell
python stage13_main_controller.py
```

## Building The Windows Installer

```powershell
powershell -ExecutionPolicy Bypass -File .\installer\build_installer.ps1
```

The packaged app installs binaries under `C:\Program Files\OffGridGen\app` and writes user-editable runtime files under `%LOCALAPPDATA%\OffGridGen`.

The Variables tab now exposes grouped engineering settings including:

- service reach rules
- service-pole policy
- remote rule thresholds and join logic
- pole classification thresholds
- support policy flags
- electrical/material sizes
- batch mode and profile metadata

## Running Stages Directly

Each stage accepts a `--run_settings` path. Example:

```powershell
python stage10_voltage_drop.py --run_settings "G:\My Drive\Ethan\Work\Ignite\Grid Gen Project\Program Container\Network_Calculator\projects\Chikengi_R1_Project\run_settings.json"
```

## Validation Outputs

Each run should now produce or maintain:

- `run_settings.json`
- `network_truth.json`
- `02_final_layers/deliverables_manifest.json`
- `03_maps/network_package.kml`
- `final_summary.txt`

## Tests

```powershell
python -m unittest discover -s tests
```

## Final Engineering Validation Still Needed

Technical validation is now partly automated, but final engineering signoff should still check:

- one representative normal village
- one remote or edge-case village
- Google Earth handoff usability
- BOQ reasonableness against a known reference design
- support and service-pole decisions where engineering judgment matters
