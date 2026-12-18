# KUDURA_2026_V1

This document is the implementable default profile for OffGridGen. It preserves the original engineering intent from the project memos and exchanges while making the rules user-configurable through the Variables tab.

## Design Principles

- The program must produce a connected, source-rooted LV network or fail clearly.
- Engineering rules are configurable, but every run must record the exact rules used.
- Spec-aligned defaults are shipped with the program; projects may override them through validated variables.
- Final outputs, summaries, and deliverables must all reconcile to one network truth model.

## Default Policy Decisions

- `spec_profile`: `KUDURA_2026_V1`
- `schema_version`: `2`
- `run_mode`: `interactive`
- `plan_mode`: `CROW_FLIES`
- `service_pole_policy`: `exception_only`
- `dwelling_service_mode`: `by_dwelling`
- `house_svc_m`: `40`
- `business_svc_m`: `35`
- `public_svc_m`: `45`
- `remote_rule_enabled`: `true`
- `remote_rule_join`: `OR`
- `remote_rule_dist_enabled`: `true`
- `remote_rule_dist_m`: `1000`
- `remote_rule_poles_enabled`: `true`
- `remote_rule_poles_n`: `3`
- `remote_exception_dw_types`: `government, school, clinic, public`
- `sys_v`: `230`
- `trunk_mm2`: `50`
- `feeder_mm2`: `25`
- `pme_n`: `4`
- `support_type_policy`: `anchors_and_struts`
- `allow_flying_stays`: `false`
- `allow_double_anchors`: `false`

## Configurability Principle

The following rule families must remain variable-driven:

- service reach
- service-pole use
- remote exclusion logic
- pole spacing
- pole classification thresholds
- support thresholds
- PME spacing
- conductor and voltage assumptions
- customer-per-pole limits
- routing and exclusion behaviour

## Non-Negotiable Production Behaviours

- A customer may only be marked served if connected to a rooted pole through a valid service line.
- Stage 10, Stage 11, Stage 12, and the GUI results must use one canonical Stage 10 contract.
- Every run must emit a deliverables manifest and a parameter snapshot.
- Batch-strict mode must fail instead of pausing on unresolved ambiguity.
- The output package must include GIS layers plus a Google Earth handoff package.
