from __future__ import annotations

from copy import deepcopy
import math
from typing import Any, Dict, List

SPEC_PROFILE_NAME = "KUDURA_2026_V1"
SCHEMA_VERSION = 5

EXCLUSION_STRICTNESS_A = "Poles cannot be placed and lines cannot cross overhead"
EXCLUSION_STRICTNESS_B = "Poles cannot be placed within, but lines may cross overhead"


def _entry(
    *,
    typ: str,
    default: Any,
    help_text: str,
    section: str,
    minimum: Any = None,
    maximum: Any = None,
    choices: List[Any] | None = None,
    example: str | None = None,
    ui_kind: str | None = None,
) -> Dict[str, Any]:
    out: Dict[str, Any] = {
        "type": typ,
        "default": default,
        "help": help_text,
        "section": section,
        "min": minimum,
        "max": maximum,
    }
    if choices is not None:
        out["choices"] = list(choices)
    if example:
        out["example"] = example
    if ui_kind:
        out["ui_kind"] = ui_kind
    return out


_PARAMETER_SCHEMA: Dict[str, Dict[str, Any]] = {
    "schema_version": _entry(typ="int", default=SCHEMA_VERSION, minimum=1, help_text="Parameter schema version written into each run for migration and audit.", section="Profile"),
    "spec_profile": _entry(typ="str", default=SPEC_PROFILE_NAME, choices=[SPEC_PROFILE_NAME], help_text="Named engineering profile used as the default baseline for this run.", section="Profile"),
    "run_mode": _entry(typ="str", default="interactive", choices=["interactive", "batch_assisted", "batch_strict"], help_text="interactive prompts as needed, batch_assisted minimizes prompts, batch_strict fails instead of pausing.", section="Profile"),
    "plan_mode": _entry(typ="str", default="CROW_FLIES", choices=["CROW_FLIES", "RESPECT_ROADS"], help_text="Routing mode for trunk design.", section="Profile"),
    "crs_epsg": _entry(typ="int", default=32736, minimum=1, help_text="Target projected CRS EPSG used for all distance-based calculations.", section="Profile"),
    "out_fmt": _entry(typ="str", default="shp", choices=["shp"], help_text="Primary GIS export format.", section="Profile"),
    "cov_rad_m": _entry(typ="float", default=30.0, minimum=0.0001, help_text="Coverage radius used for Stage 2 customer buffers when dwelling-specific mode is disabled.", section="Coverage And Service"),
    "max_svc_m": _entry(typ="float", default=30.0, minimum=0.0001, help_text="Maximum allowed service cable length before a connection becomes non-compliant.", section="Coverage And Service"),
    "svc_allow_m": _entry(typ="float", default=5.0, minimum=0.0, help_text="Allowance added to measured service length to absorb practical field variability.", section="Coverage And Service"),
    "dwelling_service_mode": _entry(typ="str", default="by_dwelling", choices=["global", "by_dwelling"], help_text="Whether service reach uses one global rule or dwelling-type specific rules.", section="Coverage And Service"),
    "house_svc_m": _entry(typ="float", default=40.0, minimum=0.0, help_text="Preferred service reach for houses when dwelling-specific mode is enabled.", section="Coverage And Service"),
    "business_svc_m": _entry(typ="float", default=35.0, minimum=0.0, help_text="Preferred service reach for businesses when dwelling-specific mode is enabled.", section="Coverage And Service"),
    "public_svc_m": _entry(typ="float", default=45.0, minimum=0.0, help_text="Preferred service reach for public buildings when dwelling-specific mode is enabled.", section="Coverage And Service"),
    "dwelling_service_rules": _entry(typ="json", default={"house": 40.0, "business": 35.0, "public": 45.0}, help_text="Structured service-distance rules keyed by dwelling type for advanced tuning.", section="Coverage And Service", example='{"house": 40, "business": 35, "public": 45}', ui_kind="multiline"),
    "service_pole_policy": _entry(typ="str", default="exception_only", choices=["forbidden", "exception_only", "allowed"], help_text="Controls whether short service poles can be created as part of service connection design.", section="Coverage And Service"),
    "service_pole_merge_dist_m": _entry(typ="float", default=2.0, minimum=0.0, help_text="Distance within which nearby service poles may be merged.", section="Coverage And Service"),
    "feeder_pole_merge_dist_m": _entry(typ="float", default=10.0, minimum=0.0, help_text="Buffer radius used to merge overlapping feeder-pole corridors before branch-out.", section="Coverage And Service"),
    "cluster_service_min_n": _entry(typ="int", default=3, minimum=1, help_text="Minimum customers needed before a cluster service pole solution is considered.", section="Coverage And Service"),
    "svc_k_candidates": _entry(typ="int", default=12, minimum=1, help_text="Number of candidate directions tested when searching for service pole cluster layouts.", section="Coverage And Service"),
    "same_house_tol_m": _entry(typ="float", default=0.25, minimum=0.0, help_text="Tolerance used to decide whether two customer points represent the same house.", section="Coverage And Service"),
    "average_pole_spacing_m": _entry(typ="float", default=40.0, minimum=5.0, help_text="Target average spacing between generated network poles. This is the main pole-spacing control; final hard-span enforcement follows it when final_max_span_m is 0.", section="Poles And Classification"),
    "max_cust_per_pole": _entry(typ="int", default=6, minimum=1, help_text="Maximum customers allowed to connect to a single pole before it is treated as overloaded.", section="Poles And Classification"),
    "dense_min_c": _entry(typ="int", default=5, minimum=1, help_text="Minimum customer count inside a local area before it is treated as dense for planning heuristics.", section="Poles And Classification"),
    "dir_mrg_d": _entry(typ="float", default=10.0, minimum=0.0, maximum=180.0, help_text="Direction clustering merge tolerance used during pole classification.", section="Poles And Classification"),
    "toff_tol_d": _entry(typ="float", default=15.0, minimum=0.0, maximum=90.0, help_text="Tolerance for tee-off classification near the straight-through direction.", section="Poles And Classification"),
    "four_tol_d": _entry(typ="float", default=15.0, minimum=0.0, maximum=45.0, help_text="Tolerance for four-way classification near a perfect cross.", section="Poles And Classification"),
    "tri_bal_d": _entry(typ="float", default=10.0, minimum=0.0, maximum=60.0, help_text="Tolerance for balanced three-way classification around 120 degrees.", section="Poles And Classification"),
    "terminal_merge_deg": _entry(typ="float", default=35.0, minimum=0.0, maximum=180.0, help_text="Angular tolerance for merging terminal-like local patterns into a single terminal classification.", section="Poles And Classification"),
    "toff_drill_d": _entry(typ="float", default=75.0, minimum=0.0, maximum=180.0, help_text="Angle threshold used when deciding whether a tee-off requires drilling logic downstream.", section="Poles And Classification"),
    "pole_bend_d": _entry(typ="float", default=175.0, minimum=0.0, maximum=180.0, help_text="Pole required at a route vertex when the internal angle is below this threshold.", section="Poles And Classification"),
    "bend_cnt_d": _entry(typ="float", default=120.0, minimum=0.0, maximum=180.0, help_text="Count bends where angle is below this threshold.", section="Poles And Classification"),
    "anch_cnt_d": _entry(typ="float", default=150.0, minimum=0.0, maximum=180.0, help_text="Anchor-relevant bend threshold for support calculations.", section="Poles And Classification"),
    "snap_tol_m": _entry(typ="float", default=0.25, minimum=0.0, help_text="Geometric snapping tolerance used during pole and line cleanup.", section="Poles And Classification"),
    "key_tol_m": _entry(typ="float", default=0.05, minimum=0.0, help_text="Tolerance used when comparing key geometries during topology reconciliation.", section="Poles And Classification"),
    "kink_min_seg_m": _entry(typ="float", default=0.25, minimum=0.0, help_text="Minimum segment length kept when simplifying kinked linework.", section="Poles And Classification"),
    "remote_rule_enabled": _entry(typ="bool", default=True, help_text="Whether remote-customer exclusion is active.", section="Remote Rules"),
    "remote_rule_join": _entry(typ="str", default="OR", choices=["OR", "AND"], help_text="How the remote distance and remote poles conditions are combined.", section="Remote Rules"),
    "remote_rule_dist_enabled": _entry(typ="bool", default=True, help_text="Enable the distance-from-source part of the remote rule.", section="Remote Rules"),
    "remote_rule_dist_m": _entry(typ="float", default=1000.0, minimum=0.0, help_text="Distance-from-source threshold for the remote rule.", section="Remote Rules"),
    "remote_rule_poles_enabled": _entry(typ="bool", default=True, help_text="Enable the additional-poles part of the remote rule.", section="Remote Rules"),
    "remote_rule_poles_n": _entry(typ="int", default=3, minimum=0, help_text="Additional-poles threshold for the remote rule.", section="Remote Rules"),
    "remote_exception_dw_types": _entry(typ="csv_str", default=["government", "school", "clinic", "public"], help_text="Dwelling types that are exempt from normal remote exclusion.", section="Remote Rules", example="government,school,clinic,public"),
    "remote_m": _entry(typ="float", default=250.0, minimum=0.0, help_text="Legacy remote distance threshold retained for backward compatibility.", section="Remote Rules"),
    "remote_n": _entry(typ="int", default=6, minimum=0, help_text="Legacy additional-pole remote threshold retained for backward compatibility.", section="Remote Rules"),
    "min_cust_per_service_node": _entry(typ="int", default=2, minimum=1, help_text="Minimum customer buffers a Stage 6 service node must cover.", section="Feeder Generation"),
    "max_feeders_per_trunk_pole": _entry(typ="int", default=4, minimum=1, maximum=8, help_text="Maximum feeder lines that may originate from a single trunk pole.", section="Feeder Generation"),
    "feeder_generation_mode": _entry(typ="str", default="RPCST_C", choices=["RPCST_C", "DENSITY_SPINE"], help_text="Stage 6 feeder generation method. RPCST_C preserves the existing cost-scored graph planner; DENSITY_SPINE draws shared feeder spines through dense customer corridors.", section="Feeder Generation"),
    "min_customers_per_tap": _entry(typ="int", default=2, minimum=1, help_text="Preferred minimum customer demand for a new trunk tap. Lower values let feeder growth start in sparse areas; route scoring still prefers denser customer clusters.", section="Feeder Generation"),
    "max_taps_per_root": _entry(typ="int", default=10, minimum=1, help_text="Hard cap on number of trunk tap-off poles feeder generation may open per source root.", section="Feeder Generation"),
    "density_spine_search_radius_m": _entry(typ="float", default=0.0, minimum=0.0, help_text="Customer capture radius used by DENSITY_SPINE. Use 0 to reuse max_svc_m.", section="Feeder Generation"),
    "density_spine_step_m": _entry(typ="float", default=0.0, minimum=0.0, help_text="Internal customer-corridor sampling step used by DENSITY_SPINE. Use 0 to derive it from average_pole_spacing_m.", section="Feeder Generation"),
    "density_spine_min_branch_customers": _entry(typ="int", default=0, minimum=0, help_text="Minimum customers a new DENSITY_SPINE feeder branch should cover. Use 0 to reuse min_customers_per_tap.", section="Feeder Generation"),
    "density_spine_max_branches": _entry(typ="int", default=0, minimum=0, help_text="Maximum DENSITY_SPINE branches to build. Use 0 to follow max_number_of_feeders or leave unlimited when that is also 0.", section="Feeder Generation"),
    "density_spine_max_branch_length_m": _entry(typ="float", default=0.0, minimum=0.0, help_text="Maximum length of one DENSITY_SPINE feeder branch. Use 0 for no separate branch-length cap.", section="Feeder Generation"),
    "density_spine_road_detour_factor": _entry(typ="float", default=1.6, minimum=1.0, help_text="Cost multiplier DENSITY_SPINE applies when a candidate uses the road tolerance buffer instead of the preferred road corridor.", section="Feeder Generation"),
    "density_spine_candidate_targets_per_root": _entry(typ="int", default=80, minimum=1, help_text="Maximum unserved customer directions tested from each trunk pole in each DENSITY_SPINE iteration.", section="Feeder Generation"),
    "feeder_outward_tolerance_m": _entry(typ="float", default=2.5, minimum=0.0, help_text="Allowed inward movement when building outward feeder paths.", section="Feeder Generation"),
    "feeder_angle_penalty_weight": _entry(typ="float", default=15.0, minimum=0.0, help_text="Penalty weight applied to sharp feeder turns during candidate selection.", section="Feeder Generation"),
    "feeder_max_edge_m": _entry(typ="float", default=60.0, minimum=0.0, help_text="Maximum allowed feeder edge length.", section="Feeder Generation"),
    "rpcst_prize_per_customer": _entry(typ="float", default=105.0, minimum=0.0, help_text="Reward weight per covered customer in RPCST-C feeder branch selection.", section="Feeder Generation"),
    "rpcst_service_cost_per_m": _entry(typ="float", default=1.0, minimum=0.0, help_text="Service-drop penalty per metre used by RPCST-C branch scoring.", section="Feeder Generation"),
    "rpcst_tap_connection_cost": _entry(typ="float", default=8.75, minimum=0.0, help_text="Fixed tap connection penalty used by RPCST-C branch scoring.", section="Feeder Generation"),
    "rpcst_routing_mode": _entry(typ="str", default="hybrid", choices=["road_only", "hybrid", "free"], help_text="RPCST-C routing mode. In this version, free maps to hybrid routing behavior.", section="Feeder Generation"),
    "coverage_mode": _entry(typ="str", default="prize", choices=["prize", "target"], help_text="RPCST-C objective mode: maximize prize net value or hit a target coverage level.", section="Feeder Generation"),
    "minimum_coverage_target": _entry(typ="float", default=0.85, minimum=0.0, maximum=1.0, help_text="Coverage ratio target used when coverage_mode=target. A realistic value such as 0.85 tells the feeder solver to keep adding dense useful branches; 0 means use the default target.", section="Feeder Generation"),
    "geometry_tolerance_m": _entry(typ="float", default=0.05, minimum=0.01, help_text="RPCST-C geometric tolerance in meters.", section="Feeder Generation"),
    "candidate_spacing_m": _entry(typ="float", default=20.0, minimum=1.0, help_text="RPCST-C candidate graph spacing along road segments.", section="Feeder Generation"),
    "offroad_k": _entry(typ="int", default=3, minimum=1, help_text="RPCST-C number of nearest graph nodes each hybrid off-road connector links to.", section="Feeder Generation"),
    "offroad_cost_multiplier": _entry(typ="float", default=2.5, minimum=1.0, help_text="RPCST-C cost multiplier applied to off-road connector edges.", section="Feeder Generation"),
    "radial_only": _entry(typ="bool", default=True, help_text="When enabled, RPCST-C enforces a radial feeder tree (no loops).", section="Feeder Generation"),
    "electrical_precheck_enabled": _entry(typ="bool", default=True, help_text="Enable electrical proxy penalty during RPCST-C branch scoring.", section="Feeder Generation"),
    "seed_min_trunk_spans": _entry(typ="int", default=4, minimum=1, help_text="Minimum spacing (in trunk pole spans) between active feeder seed poles selected from customer hotspots.", section="Feeder Generation"),
    "min_angle_deg": _entry(typ="float", default=150.0, minimum=0.0, maximum=180.0, help_text="Minimum allowed bend angle while extending feeder chains. Higher values enforce straighter routes.", section="Feeder Generation"),
    "crossing_split_eps_m": _entry(typ="float", default=0.25, minimum=0.001, help_text="Snapping tolerance used when splitting unsnapped geometric crossings into explicit junction poles.", section="Feeder Generation"),
    "served_leaf_collapse_len_m": _entry(typ="float", default=20.0, minimum=0.0, help_text="Maximum feeder leaf length eligible for served-leaf collapse onto the parent pole when all service rules still pass.", section="Feeder Generation"),
    "min_line_snap_dist": _entry(typ="float", default=0.0, minimum=0.0, help_text="Minimum feeder-to-feeder proximity for post-generation snapping or merging.", section="Feeder Generation"),
    "min_corridor_len_m": _entry(typ="float", default=40.0, minimum=0.0, help_text="Minimum corridor length used when evaluating extension corridors.", section="Feeder Generation"),
    "feeder_road_mode": _entry(typ="str", default="CROW_FLIES", choices=["CROW_FLIES", "ROAD_CONSTRAINED"], help_text="Feeder routing mode: direct crow-flies routing or road-constrained corridor routing.", section="Feeder Generation"),
    "avoid_trunk_m": _entry(typ="float", default=1.0, minimum=0.0, help_text="Clearance target used when feeder generation should avoid sitting directly on the trunk.", section="Feeder Generation"),
    "avoid_trunk_gate_m": _entry(typ="float", default=5.0, minimum=0.0, help_text="Gate distance before trunk-avoidance logic is allowed to relax.", section="Feeder Generation"),
    "floating_min_cust": _entry(typ="int", default=3, minimum=0, help_text="Minimum floating-component customer count before it is considered for reconnection.", section="Feeder Generation"),
    "floating_auto_delete_small": _entry(typ="bool", default=False, help_text="If enabled, very small floating components are auto-dropped without prompting.", section="Feeder Generation"),
    "floating_connect_limit_m": _entry(typ="float", default=999999.0, minimum=0.0, help_text="Maximum distance allowed when reconnecting floating components automatically.", section="Feeder Generation"),
    "floating_score_margin": _entry(typ="float", default=0.0, help_text="Minimum net score required before a floating component is auto-connected by score policy.", section="Feeder Generation"),
    "floating_score_cust_prize": _entry(typ="float", default=105.0, minimum=0.0, help_text="Score-policy benefit assigned per served customer when evaluating floating component reconnection.", section="Feeder Generation"),
    "floating_score_line_cost_per_m": _entry(typ="float", default=1.0, minimum=0.0, help_text="Score-policy line-build cost per metre for floating-component bridge options.", section="Feeder Generation"),
    "floating_score_new_pole_cost": _entry(typ="float", default=14.0, minimum=0.0, help_text="Score-policy cost per newly inserted pole for floating-component bridge options.", section="Feeder Generation"),
    "floating_score_fixed_cost": _entry(typ="float", default=8.75, minimum=0.0, help_text="Score-policy fixed connection cost added to each floating-component bridge option.", section="Feeder Generation"),
    "floating_k_main_candidates": _entry(typ="int", default=3, minimum=1, help_text="Number of nearest main-network poles considered when scoring each floating component.", section="Feeder Generation"),
    "floating_force_resolve": _entry(typ="bool", default=True, help_text="If enabled, any served floating component left unresolved after decisions is force-resolved by delete fallback.", section="Feeder Generation"),
    "enable_floating_snap_opt": _entry(typ="bool", default=True, help_text="Enable Stage6 optimization that snaps floating feeder components to the nearest connected mainline.", section="Feeder Generation"),
    "enforce_final_max_span": _entry(typ="bool", default=True, help_text="Enable final Stage9 max-span compliance pass that splits overlong edges by inserting poles.", section="Feeder Generation"),
    "final_max_span_m": _entry(typ="float", default=0.0, minimum=0.0, help_text="Optional hard maximum edge length used by the final Stage9 max-span enforcement pass. Use 0 to follow average_pole_spacing_m.", section="Feeder Generation"),
    "span_tol_frac": _entry(typ="float", default=0.10, minimum=0.0, help_text="Tolerance fraction applied to final_max_span_m during final span-compliance checks.", section="Feeder Generation"),
    "shortcut_min_gain_m": _entry(typ="float", default=5.0, minimum=0.0, help_text="Minimum cable-length gain required before collapsing a feeder detour into a direct shortcut.", section="Feeder Generation"),
    "min_edge_len_m": _entry(typ="float", default=0.5, minimum=0.0, help_text="Minimum allowed feeder edge length after topology edits; shorter edges are removed.", section="Feeder Generation"),
    "junction_snap_eps_m": _entry(typ="float", default=0.75, minimum=0.0, help_text="If a proposed junction is within this distance of an existing pole, reuse the existing pole.", section="Feeder Generation"),
    "road_corr_m": _entry(typ="float", default=0.0, minimum=0.0, help_text="Road corridor distance used when road-respecting mode is enabled.", section="Routing And Exclusions"),
    "road_snap_m": _entry(typ="float", default=3.0, minimum=0.0, help_text="Snap road endpoints within this distance.", section="Routing And Exclusions"),
    "road_dev_m": _entry(typ="float", default=10.0, minimum=0.0, help_text="Allowed deviation from the road corridor before flagging the route.", section="Routing And Exclusions"),
    "road_off_m": _entry(typ="float", default=0.5, minimum=0.0, help_text="Offset from road centreline to avoid placing lines exactly on the road geometry.", section="Routing And Exclusions"),
    "trunk_cluster_k": _entry(typ="int", default=3, minimum=1, help_text="Cluster count used for auto trunk direction planning when applicable.", section="Routing And Exclusions"),
    "cluster_hull_buffer_m": _entry(typ="float", default=2.0, minimum=0.0, help_text="Buffer applied to cluster hulls during route preparation.", section="Routing And Exclusions"),
    "cluster_pole_nudge_m": _entry(typ="float", default=0.25, minimum=0.0, help_text="Small nudge applied to cluster poles during geometry cleanup.", section="Routing And Exclusions"),
    "user_trunk_enabled": _entry(typ="bool", default=False, help_text="Whether a user-provided trunk line should override auto trunk generation.", section="Routing And Exclusions"),
    "exclusion_strictness": _entry(typ="str", default=EXCLUSION_STRICTNESS_A, choices=[EXCLUSION_STRICTNESS_A, EXCLUSION_STRICTNESS_B], help_text="Exact no-go-zone strictness rule used by routing stages.", section="Routing And Exclusions"),
    "no_go_interaction": _entry(typ="str", default="AUTO", choices=["AUTO", "ALLOW", "STRICT"], help_text="High-level no-go-zone interaction mode used by later stages.", section="Routing And Exclusions"),
    "no_go_pole_eps_m": _entry(typ="float", default=0.25, minimum=0.0, help_text="Small tolerance for testing whether poles sit inside no-go zones.", section="Routing And Exclusions"),
    "exclusion_avoid_buffer_m": _entry(typ="float", default=1.0, minimum=0.0, help_text="Buffer around exclusions used for soft avoidance routing.", section="Routing And Exclusions"),
    "exclusion_detour_buffer_m": _entry(typ="float", default=2.0, minimum=0.0, help_text="Buffer used when constructing exclusion detours.", section="Routing And Exclusions"),
    "exclusion_detour_pad_m": _entry(typ="float", default=150.0, minimum=0.0, help_text="Padding used when building the search window for exclusion detours.", section="Routing And Exclusions"),
    "exclusion_grid_m": _entry(typ="float", default=25.0, minimum=0.0, help_text="Grid size used by exclusion detour search logic.", section="Routing And Exclusions"),
    "exclusion_grid_pad_m": _entry(typ="float", default=100.0, minimum=0.0, help_text="Padding added around the exclusion grid search envelope.", section="Routing And Exclusions"),
    "exclusion_grid_step_m": _entry(typ="float", default=20.0, minimum=0.0, help_text="Step size used when sampling exclusion detour candidate points.", section="Routing And Exclusions"),
    "sup_dist_m": _entry(typ="float", default=8.0, minimum=0.0001, help_text="Default support distance from the parent pole.", section="Supports And Earthing"),
    "support_type_policy": _entry(typ="str", default="anchors_and_struts", choices=["anchors_only", "anchors_and_struts"], help_text="Whether support selection may choose between stays and struts or only create anchors.", section="Supports And Earthing"),
    "allow_flying_stays": _entry(typ="bool", default=False, help_text="Allow flying stays if a later profile or project chooses to enable them.", section="Supports And Earthing"),
    "allow_double_anchors": _entry(typ="bool", default=False, help_text="Allow double anchors on the same pole when support logic deems it necessary.", section="Supports And Earthing"),
    "sup_tol_m": _entry(typ="float", default=0.5, minimum=0.0, help_text="Support geometry tolerance used by support placement routines.", section="Supports And Earthing"),
    "pme_n": _entry(typ="int", default=4, minimum=1, help_text="PME frequency expressed as every N poles.", section="Supports And Earthing"),
    "sys_v": _entry(typ="float", default=230.0, minimum=0.0001, help_text="Nominal system voltage used for voltage drop calculations.", section="Electrical And Materials"),
    "r_ohm_m": _entry(typ="float", default=0.00082, minimum=0.0000001, help_text="Conductor resistance in ohms per metre.", section="Electrical And Materials"),
    "pf": _entry(typ="float", default=0.9, minimum=0.0001, maximum=1.0, help_text="Power factor used for voltage drop calculations.", section="Electrical And Materials"),
    "def_load": _entry(typ="float", default=1500.0, minimum=0.0001, help_text="Default customer load in watts if the input layer does not provide one.", section="Electrical And Materials"),
    "cust_load_field": _entry(typ="str", default="", help_text="Optional customer field name containing per-customer load values.", section="Electrical And Materials"),
    "trunk_mm2": _entry(typ="int", default=50, minimum=1, help_text="Nominal trunk conductor size in square millimetres.", section="Electrical And Materials"),
    "feeder_mm2": _entry(typ="int", default=25, minimum=1, help_text="Nominal feeder conductor size in square millimetres.", section="Electrical And Materials"),
    "material_mode": _entry(typ="str", default="warn_only", choices=["warn_only", "strict_cap", "maximize_coverage"], help_text="Material restriction policy: warn_only reports overages, strict_cap blocks additions that exceed limits, maximize_coverage keeps the shortest feasible service set under limits.", section="Material Constraints"),
    "cable_waste_pct": _entry(typ="float", default=0.0, minimum=0.0, help_text="Percentage of cable stock reserved for sag, slack, joints, field routing, and waste.", section="Material Constraints"),
    "reserve_poles": _entry(typ="int", default=0, minimum=0, help_text="Pole count reserved from each pole limit for spares or construction contingency.", section="Material Constraints"),
    "reserve_cable_m": _entry(typ="float", default=0.0, minimum=0.0, help_text="Cable metres reserved from each cable limit for spares or construction contingency.", section="Material Constraints"),
    "max_trunk_cable_m": _entry(typ="float", default=0.0, minimum=0.0, help_text="Maximum available trunk/mainline cable metres. Use 0 for unlimited.", section="Material Constraints"),
    "max_feeder_cable_m": _entry(typ="float", default=0.0, minimum=0.0, help_text="Maximum available feeder branch cable metres. Use 0 for unlimited.", section="Material Constraints"),
    "max_service_cable_m": _entry(typ="float", default=0.0, minimum=0.0, help_text="Maximum available service-drop cable metres across all customer drops. Use 0 for unlimited.", section="Material Constraints"),
    "max_poles": _entry(typ="int", default=0, minimum=0, help_text="Maximum total physical poles available across the complete design. Use 0 for unlimited.", section="Material Constraints"),
    "max_trunk_poles": _entry(typ="int", default=0, minimum=0, help_text="Maximum trunk/backbone pole stock available. Use 0 for unlimited.", section="Material Constraints"),
    "max_feeder_poles": _entry(typ="int", default=0, minimum=0, help_text="Maximum feeder/distribution pole stock available. Use 0 for unlimited.", section="Material Constraints"),
    "max_service_poles": _entry(typ="int", default=0, minimum=0, help_text="Maximum service pole stock available. Use 0 for unlimited.", section="Material Constraints"),
    "max_stay_assemblies": _entry(typ="int", default=0, minimum=0, help_text="Maximum complete stay/anchor support assemblies available. Use 0 for unlimited.", section="Material Constraints"),
    "max_customer_meters": _entry(typ="int", default=0, minimum=0, help_text="Maximum customer meter/connection count available. Use 0 for unlimited.", section="Material Constraints"),
    "max_pme_kits": _entry(typ="int", default=0, minimum=0, help_text="Maximum Protective Multiple Earthing kits available. Use 0 for unlimited.", section="Material Constraints"),
    "max_surge_arrestor_kits": _entry(typ="int", default=0, minimum=0, help_text="Maximum surge arrestor kits available. Use 0 for unlimited.", section="Material Constraints"),
    "max_1ph_meters": _entry(typ="int", default=0, minimum=0, help_text="Advanced BOQ limit for one-phase meters. Use 0 for unlimited.", section="Material Constraints"),
    "max_3ph_meters": _entry(typ="int", default=0, minimum=0, help_text="Advanced BOQ limit for three-phase meters. Use 0 for unlimited.", section="Material Constraints"),
    "max_ready_boards_1ph_16a": _entry(typ="int", default=0, minimum=0, help_text="Advanced BOQ limit for 1-phase 16A ready boards. Use 0 for unlimited.", section="Material Constraints"),
    "max_ready_boards_1ph_32a": _entry(typ="int", default=0, minimum=0, help_text="Advanced BOQ limit for 1-phase 32A ready boards. Use 0 for unlimited.", section="Material Constraints"),
    "max_ready_boards_3ph_32a": _entry(typ="int", default=0, minimum=0, help_text="Advanced BOQ limit for 3-phase 32A ready boards. Use 0 for unlimited.", section="Material Constraints"),
    "max_struts": _entry(typ="int", default=0, minimum=0, help_text="Advanced BOQ limit for strut support assemblies. Use 0 for unlimited.", section="Material Constraints"),
    "max_security_lights": _entry(typ="int", default=0, minimum=0, help_text="Advanced BOQ limit for security lights. Use 0 for unlimited.", section="Material Constraints"),
    "cov_tgt_p": _entry(typ="float", default=90.0, minimum=0.0, maximum=100.0, help_text="Coverage target percentage used by QA loops.", section="Advanced"),
    "max_iter": _entry(typ="int", default=6, minimum=1, help_text="Maximum QA iterations before the planner stops refining the network.", section="Advanced"),
    "min_gain": _entry(typ="float", default=1.0, minimum=0.0001, maximum=100.0, help_text="Minimum percentage gain needed to continue iterative improvement.", section="Advanced"),
    "debug_allow_root_fallback": _entry(typ="bool", default=False, help_text="Allow later stages to fabricate a fallback root when no valid start-root mapping exists. Disabled for production use.", section="Advanced"),
}


PARAMETER_ALIASES: Dict[str, str] = {
    "road_corr": "road_corr_m",
    "road_corridor_m": "road_corr_m",
    "svc_rad_m": "cov_rad_m",
    "service_rad_m": "cov_rad_m",
    "coverage_rad_m": "cov_rad_m",
    "max_service_m": "max_svc_m",
    "material_policy": "material_mode",
    "material_waste_pct": "cable_waste_pct",
    "max_trunk_m": "max_trunk_cable_m",
    "max_feeder_m": "max_feeder_cable_m",
    "max_service_m_total": "max_service_cable_m",
    "max_total_service_m": "max_service_cable_m",
    "max_service_wire_m": "max_service_cable_m",
    "max_total_poles": "max_poles",
    "max_backbone_poles": "max_trunk_poles",
    "max_distribution_poles": "max_feeder_poles",
    "max_stays": "max_stay_assemblies",
    "max_meters": "max_customer_meters",
    "min_cust_per_node": "min_cust_per_service_node",
    "min_line_snap_dist_m": "min_line_snap_dist",
    "minlinesnapdist": "min_line_snap_dist",
    "mincorridorlenm": "min_corridor_len_m",
    "feeder_mode": "feeder_generation_mode",
    "feeder_planner_mode": "feeder_generation_mode",
    "feeder_generation_method": "feeder_generation_mode",
    "density_search_radius_m": "density_spine_search_radius_m",
    "density_spine_radius_m": "density_spine_search_radius_m",
    "density_spine_min_customers": "density_spine_min_branch_customers",
    "density_spine_branch_limit": "density_spine_max_branches",
    "support_distance_m": "sup_dist_m",
    "exclusion_rule": "exclusion_strictness",
    "exclusion_rules": "exclusion_strictness",
    "exclusion_strict": "exclusion_strictness",
    "Min_line_snap_dist": "min_line_snap_dist",
    "dwelling_service_rule": "dwelling_service_rules",
    "pole_spac_m": "average_pole_spacing_m",
    "pole_spacing_m": "average_pole_spacing_m",
    "avg_pole_spacing_m": "average_pole_spacing_m",
    "average_pole_spac_m": "average_pole_spacing_m",
}


CANONICAL_STAGE10_KEYS: List[str] = [
    "stage10_root_pole_ids",
    "stage10_furthest_cust_id",
    "stage10_furthest_pole_id",
    "stage10_furthest_net_m",
    "stage10_furthest_total_m",
    "stage10_vdrop_v",
    "stage10_vdrop_avg_pct",
    "stage10_vdrop_max_pct",
    "stage10_evaluated",
    "stage10_no_path",
    "stage10_components",
    "stage10_furthest_path_poles",
]

MATERIAL_LIMITATION_PARAMETERS: List[str] = [
    "material_mode",
    "max_trunk_cable_m",
    "max_feeder_cable_m",
    "max_service_cable_m",
    "max_poles",
    "max_trunk_poles",
    "max_feeder_poles",
    "max_service_poles",
    "max_stay_assemblies",
    "max_customer_meters",
    "max_pme_kits",
    "max_surge_arrestor_kits",
    "cable_waste_pct",
    "reserve_cable_m",
    "reserve_poles",
    "max_1ph_meters",
    "max_3ph_meters",
    "max_ready_boards_1ph_16a",
    "max_ready_boards_1ph_32a",
    "max_ready_boards_3ph_32a",
    "max_struts",
    "max_security_lights",
]

USER_EDITABLE_PARAMETERS: List[str] = [
    "run_mode",
    "crs_epsg",
    "cov_rad_m",
    "max_svc_m",
    "svc_allow_m",
    "dwelling_service_mode",
    "house_svc_m",
    "business_svc_m",
    "public_svc_m",
    "service_pole_policy",
    "service_pole_merge_dist_m",
    "feeder_pole_merge_dist_m",
    "crossing_split_eps_m",
    "served_leaf_collapse_len_m",
    "average_pole_spacing_m",
    "pole_bend_d",
    "min_angle_deg",
    "seed_min_trunk_spans",
    "feeder_generation_mode",
    "min_customers_per_tap",
    "max_taps_per_root",
    "density_spine_search_radius_m",
    "density_spine_step_m",
    "density_spine_min_branch_customers",
    "density_spine_max_branches",
    "density_spine_max_branch_length_m",
    "density_spine_road_detour_factor",
    "density_spine_candidate_targets_per_root",
    "rpcst_prize_per_customer",
    "rpcst_service_cost_per_m",
    "rpcst_tap_connection_cost",
    "rpcst_routing_mode",
    "floating_score_margin",
    "floating_score_cust_prize",
    "floating_score_line_cost_per_m",
    "floating_score_new_pole_cost",
    "floating_score_fixed_cost",
    "floating_k_main_candidates",
    "floating_force_resolve",
    "enforce_final_max_span",
    "final_max_span_m",
    "span_tol_frac",
    "coverage_mode",
    "minimum_coverage_target",
    "geometry_tolerance_m",
    "candidate_spacing_m",
    "offroad_k",
    "offroad_cost_multiplier",
    "radial_only",
    "electrical_precheck_enabled",
    "feeder_road_mode",
    "max_cust_per_pole",
    "remote_rule_enabled",
    "remote_rule_join",
    "remote_rule_dist_enabled",
    "remote_rule_dist_m",
    "remote_rule_poles_enabled",
    "remote_rule_poles_n",
    "remote_exception_dw_types",
    "exclusion_strictness",
    "sup_dist_m",
    "support_type_policy",
    "allow_flying_stays",
    "allow_double_anchors",
    "pme_n",
    "sys_v",
    "r_ohm_m",
    "pf",
    "def_load",
    "cust_load_field",
    "trunk_mm2",
    "feeder_mm2",
    "material_mode",
    "max_trunk_cable_m",
    "max_feeder_cable_m",
    "max_service_cable_m",
    "max_poles",
    "max_stay_assemblies",
    "max_customer_meters",
    "max_pme_kits",
    "max_surge_arrestor_kits",
    "cable_waste_pct",
    "reserve_cable_m",
    "reserve_poles",
    "max_1ph_meters",
    "max_3ph_meters",
    "max_ready_boards_1ph_16a",
    "max_ready_boards_1ph_32a",
    "max_ready_boards_3ph_32a",
    "max_struts",
    "max_security_lights",
]

USER_HIDDEN_IN_VARIABLES_TAB: set[str] = {
    "run_mode",
    "crs_epsg",
    *MATERIAL_LIMITATION_PARAMETERS,
}

USER_DISPLAY_NAMES: Dict[str, str] = {
    "run_mode": "Run Mode",
    "crs_epsg": "Coordinate System (EPSG)",
    "cov_rad_m": "Customer Coverage Radius (m)",
    "max_svc_m": "Maximum Service Cable Length (m)",
    "svc_allow_m": "Service Cable Allowance (m)",
    "dwelling_service_mode": "Service Distance Rule Mode",
    "house_svc_m": "House Service Radius (m)",
    "business_svc_m": "Business Service Radius (m)",
    "public_svc_m": "Public Building Service Radius (m)",
    "service_pole_policy": "Service Pole Policy",
    "service_pole_merge_dist_m": "Merge Nearby Service Poles Within (m)",
    "feeder_pole_merge_dist_m": "Feeder Pole Buffer Merge Radius (m)",
    "crossing_split_eps_m": "Crossing Split Tolerance (m)",
    "served_leaf_collapse_len_m": "Collapse Served Leaf Length <= (m)",
    "average_pole_spacing_m": "Average Pole Spacing (m)",
    "pole_bend_d": "Bend Angle Threshold (deg)",
    "min_angle_deg": "Minimum Feeder Bend Angle (deg)",
    "seed_min_trunk_spans": "Minimum Trunk Seed Spacing (pole spans)",
    "feeder_generation_mode": "Feeder Generation Method",
    "min_customers_per_tap": "Minimum Customers Per New Trunk Tap",
    "max_taps_per_root": "Maximum Trunk Taps Per Source",
    "density_spine_search_radius_m": "Density Spine Search Radius (m)",
    "density_spine_step_m": "Density Spine Sampling Step (m)",
    "density_spine_min_branch_customers": "Density Spine Minimum Branch Customers",
    "density_spine_max_branches": "Density Spine Maximum Branches",
    "density_spine_max_branch_length_m": "Density Spine Maximum Branch Length (m)",
    "density_spine_road_detour_factor": "Density Spine Road Buffer Cost Factor",
    "density_spine_candidate_targets_per_root": "Density Spine Targets Tested Per Trunk Pole",
    "rpcst_prize_per_customer": "RPCST Prize Per Customer",
    "rpcst_service_cost_per_m": "RPCST Service Cost Per Meter",
    "rpcst_tap_connection_cost": "RPCST Tap Connection Cost",
    "rpcst_routing_mode": "RPCST Routing Mode",
    "floating_score_margin": "Floating Connect Score Margin",
    "floating_score_cust_prize": "Floating Score Benefit Per Customer",
    "floating_score_line_cost_per_m": "Floating Score Bridge Cost Per Meter",
    "floating_score_new_pole_cost": "Floating Score Cost Per New Pole",
    "floating_score_fixed_cost": "Floating Score Fixed Connect Cost",
    "floating_k_main_candidates": "Floating Main Pole Candidate Count",
    "floating_force_resolve": "Force Resolve Remaining Floating Groups",
    "enforce_final_max_span": "Enforce Final Maximum Span",
    "final_max_span_m": "Final Maximum Span (m)",
    "span_tol_frac": "Final Span Tolerance Fraction",
    "coverage_mode": "RPCST Coverage Mode",
    "minimum_coverage_target": "Minimum Coverage Target",
    "geometry_tolerance_m": "Geometry Tolerance (m)",
    "candidate_spacing_m": "Candidate Spacing (m)",
    "offroad_k": "Hybrid Off-road Nearest-K",
    "offroad_cost_multiplier": "Hybrid Off-road Cost Multiplier",
    "radial_only": "Radial Only",
    "electrical_precheck_enabled": "Electrical Precheck Enabled",
    "feeder_road_mode": "Feeder Routing Mode",
    "max_cust_per_pole": "Maximum Customers Per Pole",
    "remote_rule_enabled": "Enable Remote Customer Rule",
    "remote_rule_join": "Remote Rule Logic",
    "remote_rule_dist_enabled": "Use Distance in Remote Rule",
    "remote_rule_dist_m": "Remote Distance Threshold (m)",
    "remote_rule_poles_enabled": "Use Pole Count in Remote Rule",
    "remote_rule_poles_n": "Remote Additional Pole Threshold",
    "remote_exception_dw_types": "Remote Rule Exempt Building Types",
    "exclusion_strictness": "No-go Zone Crossing Rule",
    "sup_dist_m": "Support Offset Distance (m)",
    "support_type_policy": "Support Type Policy",
    "allow_flying_stays": "Allow Flying Stays",
    "allow_double_anchors": "Allow Double Anchors",
    "pme_n": "PME Interval (Every N Poles)",
    "sys_v": "System Voltage (V)",
    "r_ohm_m": "Cable Resistance (ohm/m)",
    "pf": "Power Factor",
    "def_load": "Default Customer Load (W)",
    "cust_load_field": "Customer Load Field Name",
    "trunk_mm2": "Trunk Cable Size (mm2)",
    "feeder_mm2": "Feeder Cable Size (mm2)",
    "material_mode": "Material Restriction Mode",
    "max_trunk_cable_m": "Trunk Cable Stock (m)",
    "max_feeder_cable_m": "Feeder Cable Stock (m)",
    "max_service_cable_m": "Service Cable Stock (m)",
    "max_poles": "Pole Stock",
    "max_trunk_poles": "Trunk Pole Stock",
    "max_feeder_poles": "Feeder Pole Stock",
    "max_service_poles": "Service Pole Stock",
    "max_stay_assemblies": "Stay/Anchor Assembly Stock",
    "max_customer_meters": "Customer Meter Stock",
    "max_pme_kits": "PME Kit Stock",
    "max_surge_arrestor_kits": "Surge Arrestor Kit Stock",
    "cable_waste_pct": "Cable Waste Reserve (%)",
    "reserve_cable_m": "Reserved Spare Cable (m)",
    "reserve_poles": "Reserved Spare Poles",
    "max_1ph_meters": "1-Phase Meter Stock",
    "max_3ph_meters": "3-Phase Meter Stock",
    "max_ready_boards_1ph_16a": "1-Phase 16A Ready Board Stock",
    "max_ready_boards_1ph_32a": "1-Phase 32A Ready Board Stock",
    "max_ready_boards_3ph_32a": "3-Phase 32A Ready Board Stock",
    "max_struts": "Strut Stock",
    "max_security_lights": "Security Light Stock",
}

USER_PLAIN_HELP: Dict[str, str] = {
    "run_mode": "Controls how the pipeline behaves when data is ambiguous. interactive will pause and ask for input, batch_assisted tries sensible defaults, and batch_strict stops with a clear blocking error instead of making uncertain choices.",
    "crs_epsg": "Sets the projected coordinate system (EPSG) used for all metre-based calculations. If this is wrong, distances, pole spacing, service lengths, and voltage-drop path lengths will all be wrong.",
    "cov_rad_m": "Global customer coverage radius used during Stage 2 buffering when service mode is set to global. Increase it to make wider candidate coverage areas, reduce it to force tighter local design.",
    "max_svc_m": "Hard design limit for service cable length from assigned pole to customer (before allowance). Customers beyond this limit are treated as non-compliant unless another valid assignment is found.",
    "svc_allow_m": "Additional tolerance added on top of max service length to absorb practical field variation. This does not replace max_svc_m; it extends the allowable threshold by this margin.",
    "dwelling_service_mode": "Chooses whether one shared service distance is used for all customers (global) or whether service distance depends on dwelling type (by_dwelling).",
    "house_svc_m": "Service reach used specifically for house-type customers when by_dwelling mode is active. Larger values improve house coverage but can increase cable lengths.",
    "business_svc_m": "Service reach used specifically for business-type customers when by_dwelling mode is active. Tune this to apply a separate design rule for commercial connections.",
    "public_svc_m": "Service reach used specifically for public-building customers when by_dwelling mode is active. Useful when public facilities follow different connection policy.",
    "service_pole_policy": "Controls whether Stage 9 is allowed to create service poles. forbidden blocks all service-pole creation, exception_only allows constrained creation, and allowed permits normal creation logic.",
    "service_pole_merge_dist_m": "Distance threshold for collapsing very close service poles into one. Higher values reduce duplicate nearby poles; lower values preserve separate poles.",
    "feeder_pole_merge_dist_m": "Each feeder pole is buffered by this radius. If feeder-pole buffers overlap, their feeders are consolidated into one shared corridor and only branch where overlap ends.",
    "crossing_split_eps_m": "When two lines cross without a shared pole, the program inserts a junction pole at the crossing. This value controls snapping tolerance used by that split so near-identical crossing points are treated as the same junction.",
    "served_leaf_collapse_len_m": "If a very short leaf feeder still serves customers, the program can collapse that leaf by moving those customers to the parent pole when length and capacity rules still pass. This value is the maximum short-leaf length considered for that cleanup.",
    "average_pole_spacing_m": "Target average distance between generated network poles. Lower values produce denser pole placement and usually higher material count; higher values spread poles farther apart. Bend points, junctions, service constraints, and a non-zero final_max_span_m can still force local spans to be shorter.",
    "pole_bend_d": "Angle threshold used to decide if a bend must have a pole. If a route vertex angle is below this value, a pole is required there. A realistic starting point is 150 degrees. Quick guide: 175 is very strict and adds poles at many mild bends; 160 is balanced/typical planning; 150 allows smoother/longer spans with fewer bend poles; 140 or lower is aggressive and can permit bends often too sharp for good construction practice.",
    "min_angle_deg": "Controls how sharp a feeder-chain turn is allowed to be before that candidate is rejected. Higher values force straighter, cleaner feeder paths; lower values allow tighter zig-zags. Use about 160 for balanced planning, around 170 to be strict, and around 150 only if the site needs more flexibility.",
    "seed_min_trunk_spans": "When feeder seed poles are selected from customer hotspots along the trunk, this enforces a minimum spacing between active seed poles measured in trunk pole spans. Increase it to reduce the number of trunk tap-offs and shared hardware points.",
    "feeder_generation_mode": "Selects the Stage 6 feeder builder. RPCST_C is the existing method and is best when you want unchanged historical behavior. DENSITY_SPINE is best for messy dense settlements where you want shared feeder corridors through the highest-customer bands.",
    "min_customers_per_tap": "Preferred minimum demand for a new feeder tap-off from the trunk. Lower values make the solver more willing to begin feeder growth; higher values reduce tap count and bias toward larger shared feeder trees.",
    "max_taps_per_root": "Absolute cap on how many trunk tap-off points feeder planning may open for each source root. Lower values force stronger trunk-tap reuse and fewer, larger feeder trees.",
    "density_spine_search_radius_m": "DENSITY_SPINE capture distance around a proposed feeder spine. Set 0 to use max_svc_m. Larger values make each spine look for a wider customer band; smaller values force tighter corridors.",
    "density_spine_step_m": "DENSITY_SPINE internal sampling distance used while testing customer corridors. Set 0 to derive a stable value from average_pole_spacing_m and max_svc_m.",
    "density_spine_min_branch_customers": "Minimum newly served customers required before DENSITY_SPINE accepts a feeder branch. Set 0 to reuse min_customers_per_tap.",
    "density_spine_max_branches": "Maximum number of DENSITY_SPINE feeder spines built in Stage 6. Set 0 to use max_number_of_feeders when present, otherwise leave uncapped.",
    "density_spine_max_branch_length_m": "Maximum permitted length for one DENSITY_SPINE branch. Set 0 for no extra cap beyond normal feeder and material constraints.",
    "density_spine_road_detour_factor": "When feeder routing is road-constrained, this multiplies the cost of a density spine that is inside the outer road buffer but outside the preferred road corridor.",
    "density_spine_candidate_targets_per_root": "Limits how many unserved customer directions are tested from each trunk pole during each DENSITY_SPINE iteration. Higher values explore more options but run slower.",
    "rpcst_prize_per_customer": "RPCST-C reward value per newly covered customer. Increase this when you want Stage 6 to prioritize serving more customers even if feeder branches are longer.",
    "rpcst_service_cost_per_m": "RPCST-C per-metre service-drop penalty included in branch scoring. Increase this to discourage branches that only serve customers with long drop lengths.",
    "rpcst_tap_connection_cost": "RPCST-C fixed cost applied when opening or using a tap node for new customer coverage. Increase this to reduce excessive branch/tap proliferation.",
    "rpcst_routing_mode": "RPCST-C routing mode. road_only forces feeder routing to the road graph; hybrid allows penalized off-road connector branches; free currently maps to hybrid behavior in this implementation.",
    "floating_score_margin": "Floating-component score threshold. A component is only auto-connected when net score is at least this margin; otherwise it is dropped.",
    "floating_score_cust_prize": "Benefit value per customer used by the floating connect-or-drop score policy. Higher values favor connecting floating clusters.",
    "floating_score_line_cost_per_m": "Per-metre bridge cost used by the floating score policy. Higher values discourage long bridge connections.",
    "floating_score_new_pole_cost": "Cost assigned to each intermediate pole inserted while bridging a floating cluster back to the main network.",
    "floating_score_fixed_cost": "Fixed one-time cost added to each floating-cluster bridge option during score evaluation.",
    "floating_k_main_candidates": "How many nearest main-network poles are tested as bridge targets for each floating cluster when computing the best score.",
    "floating_force_resolve": "If enabled, any served floating cluster still unresolved after decisions is force-removed so the final state is always connected-or-disconnected.",
    "enforce_final_max_span": "If enabled, Stage 9 performs a final compliance pass that splits any overlong edge by inserting intermediate poles.",
    "final_max_span_m": "Optional hard maximum edge length used by final span enforcement. Leave this as 0 to follow average_pole_spacing_m; set a positive value only when you want a separate hard cap.",
    "span_tol_frac": "Tolerance fraction for final span enforcement. Example: 0.10 allows up to 10% above final_max_span_m before an edge is split.",
    "coverage_mode": "RPCST-C objective mode. prize selects branches with positive net value (prize minus costs), target minimizes cost while trying to reach minimum_coverage_target.",
    "minimum_coverage_target": "Coverage target ratio used when coverage_mode=target. Example: 0.85 means the planner tries to serve at least 85% of eligible customers. A value of 0 now means use the default target instead of treating zero coverage as acceptable.",
    "geometry_tolerance_m": "Geometric tolerance in metres used for node snapping and boundary inclusion checks in RPCST-C.",
    "candidate_spacing_m": "Spacing used to densify road candidate graph segments. Smaller values increase graph detail but also runtime.",
    "offroad_k": "In hybrid mode, each generated off-road connector node is linked to its K nearest graph nodes.",
    "offroad_cost_multiplier": "Cost multiplier applied to off-road connector edges in hybrid mode. Higher values discourage off-road routing.",
    "radial_only": "If enabled, the selected feeder network is constrained to radial trees rooted on trunk roots.",
    "electrical_precheck_enabled": "If enabled, RPCST-C adds a lightweight electrical proxy penalty during branch scoring to discourage electrically weak long extensions.",
    "feeder_road_mode": "Sets how feeder routes are generated. CROW_FLIES allows direct geometric routing from trunk poles toward service targets. ROAD_CONSTRAINED keeps feeder generation inside a road-based corridor, preferring the primary corridor and only using the extra tolerance buffer when needed.",
    "max_cust_per_pole": "Maximum number of customers that may be assigned to a single pole. Once this cap is reached, additional customers must be reassigned, served by another pole, or left as exceptions.",
    "remote_rule_enabled": "Master switch for remote-customer exclusion logic. When disabled, remote exclusion checks are bypassed and customers are evaluated without remote filtering.",
    "remote_rule_join": "Defines how remote checks combine. OR means meeting either enabled remote condition marks customer remote; AND means all enabled conditions must be true.",
    "remote_rule_dist_enabled": "Enables the distance-from-source condition in remote-rule evaluation. Disable this if you want remote logic to depend only on pole-count condition.",
    "remote_rule_dist_m": "Distance threshold used by the remote distance condition. Customers beyond this source distance can be marked remote depending on the join rule.",
    "remote_rule_poles_enabled": "Enables the additional-poles condition in remote-rule evaluation. Disable this if remote logic should ignore pole-count burden.",
    "remote_rule_poles_n": "Maximum additional poles threshold used by the remote pole-count condition. Higher values allow deeper extension before remote exclusion triggers.",
    "remote_exception_dw_types": "Comma-separated dwelling/building types that bypass remote exclusion. Matching is case-insensitive and lets selected critical types remain eligible.",
    "exclusion_strictness": "Defines no-go zone behavior. Strict mode forbids both poles and overhead crossing inside exclusions; permissive mode still forbids poles but allows overhead crossing lines.",
    "sup_dist_m": "Target offset distance from pole to support point (anchor/strut). This controls support geometry footprint around each supported pole.",
    "support_type_policy": "Controls support selection strategy. anchors_only forces anchor-style supports, while anchors_and_struts allows the solver to choose either type by local geometry constraints.",
    "allow_flying_stays": "If enabled, Stage 8 can use flying-stay style supports when normal anchor placement is blocked by density or proximity constraints.",
    "allow_double_anchors": "If enabled, poles that need stronger support can receive two anchor supports under the policy rules instead of a single anchor.",
    "pme_n": "PME placement interval along rooted paths. Example: value 4 means every 4th pole is eligible according to Stage 7 PME rule.",
    "sys_v": "Nominal system voltage used by voltage-drop calculations. This is the electrical baseline used to convert voltage-drop values into percentage performance.",
    "r_ohm_m": "Conductor resistance per metre used in voltage-drop model. Higher resistance increases calculated voltage drop for the same load and route length.",
    "pf": "Power factor used in voltage-drop current estimation. Lower power factor increases effective current and therefore increases computed voltage drop.",
    "def_load": "Fallback customer load in watts when input data does not provide a valid per-customer load value. Used directly by electrical sizing and voltage-drop checks.",
    "cust_load_field": "Optional customer attribute name containing load values. If provided and valid, that field is used instead of def_load for each customer.",
    "trunk_mm2": "Nominal cable cross-section assigned to trunk segments for reporting and BOQ calculations.",
    "feeder_mm2": "Nominal cable cross-section assigned to feeder segments for reporting and BOQ calculations.",
    "material_mode": "How the stock limits are applied. warn_only means the design is generated normally and the final report shows any shortage. strict_cap means the network is generated first and then trimmed back until the stock limits are met. maximize_coverage uses the same post-generation trimming stage, prioritising the lowest-value peripheral branches first so coverage stays as high as possible.",
    "max_trunk_cable_m": "Available trunk/mainline conductor length in metres. This is the backbone line from the power source through the settlement. When limits are respected, the post-generation material trimming stage can remove peripheral network sections until the final design fits within stock.",
    "max_feeder_cable_m": "Available feeder/distribution conductor length in metres. Feeders are branch lines that grow out from existing trunk poles toward customer clusters. When limits are respected, the post-generation material trimming stage can remove low-value peripheral branches until this stock fits.",
    "max_service_cable_m": "Available service-drop cable length in metres across all customer connections. Service cable is the small final drop from the assigned pole to a house, business, or public building. When limits are respected, the post-generation material trimming stage may remove peripheral branches and the associated services to bring total use within stock.",
    "max_poles": "Total physical pole stock for the complete design, including trunk poles, feeder poles, and any service poles. Trunk consumes stock first; remaining poles constrain feeder growth. Set 0 or tick Unlimited to ignore this stock item.",
    "max_trunk_poles": "Available trunk/backbone pole stock. These poles form the main route from the source through the settlement. Set 0 or tick Unlimited to ignore this stock item.",
    "max_feeder_poles": "Available feeder/distribution pole stock. These poles extend branches from the trunk toward customers. If stock is tight, material trimming removes lower-value peripheral feeder branches first.",
    "max_service_poles": "Available service pole stock. These are poles used mainly to reach or consolidate customer service drops. The program tries reassignment and cleanup before customers are dropped.",
    "max_stay_assemblies": "Available complete stay/anchor support assemblies. This covers the stay block, stay rod, stay insulator, guy grips, and stay wire as a practical kit. It limits or reports support needs for terminals, sharp bends, tee-offs, and other supported poles.",
    "max_customer_meters": "Available customer meter or connection count. This limits how many customers can be served, not electrical energy. If stock is scarce, customers beyond the available meter count should be treated as material-limited/report-overage.",
    "max_pme_kits": "Available Protective Multiple Earthing kits. Each PME kit represents the earthing hardware needed at one PME pole. The program counts PME poles from Stage 7 and reports or gates shortages.",
    "max_surge_arrestor_kits": "Available surge arrestor kits. Each kit represents surge protection hardware for one required location. Current use is report/check oriented unless a run has explicit surge placement data.",
    "cable_waste_pct": "Cable allowance for slack, sag, joints, terminations, routing around obstacles, measurement error, and field waste. This reduces usable cable stock before planning. Example: 10 percent means 1000 m of cable is treated as about 909 m usable design length.",
    "reserve_cable_m": "Spare cable metres to hold back from each cable stock limit after waste allowance. Use this for mandatory spare drums, jointing mistakes, site measurement error, or future repair stock.",
    "reserve_poles": "Spare poles to hold back from the total pole stock limit. Use this when poles must remain for breakage, transport losses, future repairs, or emergency reserve. Example: max_poles 100 and reserve_poles 5 means 95 usable.",
    "max_1ph_meters": "Advanced BOQ limit for one-phase meters. This only works as a precise limit when customer data identifies phase or meter type; otherwise total customer meter stock is safer.",
    "max_3ph_meters": "Advanced BOQ limit for three-phase meters. Use when commercial/industrial/customer data identifies which customers require 3-phase service.",
    "max_ready_boards_1ph_16a": "Advanced BOQ limit for 1-phase 16A ready boards. This is normally a customer-installation stock item and does not change feeder geometry unless customer type rules are mapped.",
    "max_ready_boards_1ph_32a": "Advanced BOQ limit for 1-phase 32A ready boards. This is normally a customer-installation stock item and is best used for reporting unless mapped to customer classes.",
    "max_ready_boards_3ph_32a": "Advanced BOQ limit for 3-phase 32A ready boards. This is normally a customer-installation stock item and is best used for reporting unless mapped to industrial/commercial classes.",
    "max_struts": "Advanced BOQ limit for strut support assemblies. If support policy allows struts, this reports/checks whether enough strut stock exists for the supports selected by Stage 8.",
    "max_security_lights": "Advanced BOQ limit for security lights. This normally does not alter routing; it reports/checks accessory stock if security lights are included in the design.",
}


def resolve_average_pole_spacing_m(
    ctx: Dict[str, Any] | None = None,
    params: Dict[str, Any] | None = None,
    default: float = 40.0,
) -> float:
    """
    Return the canonical pole-spacing design target.

    Version 6 renamed legacy pole_spac_m to average_pole_spacing_m. Runtime
    code should call this helper so old run_settings.json files and older
    tests continue to behave the same while new edits use the clearer name.
    """
    sources: List[Dict[str, Any]] = []
    if isinstance(params, dict):
        sources.append(params)
    if isinstance(ctx, dict):
        ctx_params = ctx.get("parameters")
        if isinstance(ctx_params, dict):
            sources.append(ctx_params)
        sources.append(ctx)

    for source in sources:
        for key in ("average_pole_spacing_m", "pole_spac_m"):
            if key not in source:
                continue
            try:
                value = float(source.get(key))
            except Exception:
                continue
            if math.isfinite(value) and value > 0:
                return value

    try:
        value = float(default)
    except Exception:
        value = 40.0
    return value if math.isfinite(value) else 40.0


def get_parameter_schema() -> Dict[str, Dict[str, Any]]:
    return deepcopy(_PARAMETER_SCHEMA)


def get_parameter_sections(schema: Dict[str, Dict[str, Any]] | None = None) -> List[str]:
    schema = schema or _PARAMETER_SCHEMA
    seen: List[str] = []
    for spec in schema.values():
        sec = str(spec.get("section") or "Other")
        if sec not in seen:
            seen.append(sec)
    return seen


def get_stage10_contract_keys() -> List[str]:
    return list(CANONICAL_STAGE10_KEYS)


def get_user_editable_parameter_names(schema: Dict[str, Dict[str, Any]] | None = None) -> List[str]:
    schema = schema or _PARAMETER_SCHEMA
    return [k for k in USER_EDITABLE_PARAMETERS if k in schema]


def get_user_visible_parameter_names(schema: Dict[str, Dict[str, Any]] | None = None) -> List[str]:
    schema = schema or _PARAMETER_SCHEMA
    return [k for k in USER_EDITABLE_PARAMETERS if k in schema and k not in USER_HIDDEN_IN_VARIABLES_TAB]


def get_material_limitation_parameter_names(schema: Dict[str, Dict[str, Any]] | None = None) -> List[str]:
    schema = schema or _PARAMETER_SCHEMA
    return [k for k in MATERIAL_LIMITATION_PARAMETERS if k in schema]


def is_user_editable_parameter(name: str) -> bool:
    return name in USER_EDITABLE_PARAMETERS


def get_user_parameter_display_name(name: str) -> str:
    return USER_DISPLAY_NAMES.get(name, name.replace("_", " ").strip().title())


def get_user_parameter_plain_help(name: str, fallback: str = "") -> str:
    return USER_PLAIN_HELP.get(name, fallback)
