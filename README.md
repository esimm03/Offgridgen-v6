# Ignite OffGridGen V6.1

Python desktop application for planning low-voltage networks. Imported from the V6.1 desktop handover. Internal package metadata currently reports version 6.0.0.

## Setup on Windows

Install Python 3.11 or newer, then run from this repository:

```powershell
python -m pip install ./Program/Network_Calculator
```

Double-click `Launch OffGridGen V6.bat` to open the application. The launcher keeps the console open so startup errors can be read.

The BOQ/BOM template is `BOQ_BOM Template.xlsx` at the repository root. Select local input files, the template, and output locations in the application as needed.

## Contents

- `Program/Network_Calculator`: application source, assets, engineering documentation, tests, and installer scripts.
- `Misc`: application icon.
- Root launchers and BOQ/BOM template.

Existing user projects, input datasets, generated results, historical code backups, and machine-specific Windows shortcuts are excluded. This repository contains source code; Python and its dependencies are required to run it.

See `Program/Network_Calculator/README.md` for the staged workflow and installer details.
