# ============================
# stage10_voltage_drop.py
# ============================

from __future__ import annotations

import argparse
import math
import os
from typing import Any, Dict, List, Optional, Tuple

import geopandas as gpd
import pandas as pd
import networkx as nx
from shapely.geometry import Point
from shapely.geometry.base import BaseGeometry

# -----------------------------
# CRITICAL: ensure U exists (fix for "name 'U' is not defined")
# -----------------------------
try:
    import stage01_setup_and_params as U
except Exception as _e:  # noqa: N816
    raise ImportError(
        "Stage10: failed to import stage01_setup_and_params as U. "
        "Ensure stage01_setup_and_params.py is in the same folder and named correctly. "
        f"Original error: {type(_e).__name__}: {_e}"
    ) from _e

from gridplanner_core import spec_profile as SPEC
from gridplanner_core import network_truth as NTRUTH


# -----------------------------
# Geometry helpers
# -----------------------------

def _as_point(g: BaseGeometry | None) -> Point:
    if g is None:
        return Point(float("nan"), float("nan"))
    try:
        if getattr(g, "is_empty", False):
            return Point(float("nan"), float("nan"))
    except Exception:
        pass

    try:
        if isinstance(g, Point) or str(getattr(g, "geom_type", "")).lower() == "point":
            return Point(float(g.x), float(g.y))
        rp = g.representative_point()
        return Point(float(rp.x), float(rp.y))
    except Exception:
        return Point(float("nan"), float("nan"))


def _is_finite_point(p: Point) -> bool:
    try:
        return (
            p is not None
            and (not p.is_empty)
            and math.isfinite(float(p.x))
            and math.isfinite(float(p.y))
        )
    except Exception:
        return False


def _safe_len(g: BaseGeometry | None) -> float:
    try:
        if g is None:
            return 0.0
        if getattr(g, "is_empty", False):
            return 0.0
        return float(getattr(g, "length", 0.0) or 0.0)
    except Exception:
        return 0.0


# -----------------------------
# IO helpers
# -----------------------------

def _load_network_lines(ctx: Dict[str, Any], epsg: int) -> Tuple[gpd.GeoDataFrame, str]:
    cand1 = os.path.join(ctx.get("final_dir", ""), "net_lns.shp")
    cand2 = os.path.join(ctx.get("inter_dir", ""), "net_work.shp")
    use = None
    if cand1 and os.path.exists(cand1):
        use = cand1
    elif cand2 and os.path.exists(cand2):
        use = cand2

    if not use:
        raise FileNotFoundError("Stage10: missing net_lns.shp (final_dir) and net_work.shp (inter_dir).")

    net = gpd.read_file(use)
    if net.crs is None or net.crs.to_epsg() != epsg:
        net = U._reproject_to_epsg(net, epsg, ctx, "net_lines_stage10")

    # Ensure expected columns exist
    if "from_id" not in net.columns:
        net["from_id"] = ""
    if "to_id" not in net.columns:
        net["to_id"] = ""
    if "ln_kind" not in net.columns:
        net["ln_kind"] = ""
    if "ln_type" not in net.columns:
        net["ln_type"] = ""

    return net, use


def _load_poles(ctx: Dict[str, Any], epsg: int) -> gpd.GeoDataFrame:
    poles_path = os.path.join(ctx.get("final_dir", ""), "poles_all.shp")
    if not poles_path or not os.path.exists(poles_path):
        raise FileNotFoundError(f"Stage10: missing poles_all.shp at {poles_path}")

    poles = gpd.read_file(poles_path)
    if poles.crs is None or poles.crs.to_epsg() != epsg:
        poles = U._reproject_to_epsg(poles, epsg, ctx, "poles_all_stage10")

    if "pole_id" not in poles.columns:
        poles["pole_id"] = [f"P{i+1:06d}" for i in range(len(poles))]
    poles["pole_id"] = poles["pole_id"].astype(str).str.strip()

    return poles


def _load_cust_out(ctx: Dict[str, Any], epsg: int) -> gpd.GeoDataFrame:
    p = os.path.join(ctx.get("final_dir", ""), "cust_out.shp")
    if not p or not os.path.exists(p):
        raise FileNotFoundError(f"Stage10: missing cust_out.shp at {p}")
    gdf = gpd.read_file(p)
    if gdf.crs is None or gdf.crs.to_epsg() != epsg:
        gdf = U._reproject_to_epsg(gdf, epsg, ctx, "cust_out_stage10")

    # Ensure columns exist
    for c, dv in [("cust_id", ""), ("pole_id", ""), ("served", 0), ("svc_len_m", None), ("status", "")]:
        if c not in gdf.columns:
            gdf[c] = dv

    gdf["cust_id"] = gdf["cust_id"].astype(str).str.strip()
    gdf["pole_id"] = gdf["pole_id"].astype(str).str.strip()

    return gdf


def _load_or_create_exceptions(ctx: Dict[str, Any], epsg: int) -> gpd.GeoDataFrame:
    ex_path = os.path.join(ctx.get("final_dir", ""), "exceptions.shp")
    if ex_path and os.path.exists(ex_path):
        ex = gpd.read_file(ex_path)
        if ex.crs is None or ex.crs.to_epsg() != epsg:
            ex = U._reproject_to_epsg(ex, epsg, ctx, "exceptions_stage10")

        for c, dv in [
            ("cust_id", ""),
            ("status", ""),
            ("reason", ""),
            ("ext_m", 0.0),
            ("add_p", 0),
            ("dist_m", 0.0),
        ]:
            if c not in ex.columns:
                ex[c] = dv

        ex = ex[["cust_id", "status", "reason", "ext_m", "add_p", "dist_m", "geometry"]].copy()
        return ex.set_geometry("geometry")

    return gpd.GeoDataFrame(
        {"cust_id": [], "status": [], "reason": [], "ext_m": [], "add_p": [], "dist_m": [], "geometry": []},
        geometry="geometry",
        crs=f"EPSG:{epsg}",
    )


def _upsert_exception(ex: gpd.GeoDataFrame, rec: Dict[str, Any]) -> gpd.GeoDataFrame:
    cid = str(rec.get("cust_id", "")).strip()
    if not cid:
        return ex

    row = {
        "cust_id": cid,
        "status": str(rec.get("status", ""))[:10],
        "reason": str(rec.get("reason", ""))[:50],
        "ext_m": float(rec.get("ext_m", 0.0) or 0.0),
        "add_p": int(rec.get("add_p", 0) or 0),
        "dist_m": float(rec.get("dist_m", 0.0) or 0.0),
        "geometry": rec.get("geometry"),
    }

    ex2 = ex.copy()
    m = (ex2["cust_id"].astype(str) == cid)
    if m.any():
        ex2.loc[m, list(row.keys())] = list(row.values())
        return ex2

    add = gpd.GeoDataFrame([row], geometry="geometry", crs=ex2.crs)
    return pd.concat([ex2, add], ignore_index=True)


# -----------------------------
# Root selection
# -----------------------------

def _pick_root_pole_id(ctx: Dict[str, Any], poles: gpd.GeoDataFrame) -> str:
    """
    Choose a reasonable network root pole deterministically:
      1) if ctx has start_pole_id and it exists -> use it
      2) else if Stage3 start point exists, use nearest pole
      3) else fallback to first pole_id
    """
    # 1) explicit
    spid = str(ctx.get("start_pole_id") or "").strip()
    if spid:
        if (poles["pole_id"].astype(str) == spid).any():
            return spid

    # 2) stage3 start point (common filenames)
    for cand in [
        os.path.join(ctx.get("inter_dir", ""), "start_pt.shp"),
        os.path.join(ctx.get("inter_dir", ""), "power_start_pt.shp"),
        os.path.join(ctx.get("final_dir", ""), "start_pt.shp"),
    ]:
        if cand and os.path.exists(cand):
            try:
                s = gpd.read_file(cand)
                if not s.empty:
                    spt = _as_point(s.geometry.iloc[0])
                    if _is_finite_point(spt):
                        p_pts = poles.geometry.apply(_as_point).tolist()
                        best = None
                        best_d = float("inf")
                        for pid, ppt in zip(poles["pole_id"].astype(str).tolist(), p_pts):
                            if not _is_finite_point(ppt):
                                continue
                            try:
                                d = float(spt.distance(ppt))
                            except Exception:
                                continue
                            if d < best_d:
                                best_d = d
                                best = pid
                        if best:
                            return str(best)
            except Exception:
                pass

    # 3) fallback
    return str(poles["pole_id"].astype(str).iloc[0])


def _pick_root_pole_ids(ctx: Dict[str, Any], poles: gpd.GeoDataFrame) -> List[str]:
    for key in ("stage3_root_pole_ids", "start_pole_ids", "stage10_root_pole_ids", "stage10_roots"):
        roots = ctx.get(key)
        if isinstance(roots, list):
            out = [str(x).strip() for x in roots if str(x).strip()]
            out = [x for x in out if (poles["pole_id"].astype(str) == x).any()]
            if out:
                return sorted(list(dict.fromkeys(out)))
    return [_pick_root_pole_id(ctx, poles)]


# -----------------------------
# Graph build (prefers from_id/to_id)
# -----------------------------

def _build_graph_from_net(ctx: Dict[str, Any], net: gpd.GeoDataFrame) -> Tuple[nx.Graph, Dict[str, int]]:
    """
    Build an undirected weighted graph from network lines.
    Prefers topology fields (from_id/to_id). If blank, line is skipped.
    Returns (graph, stats).
    """
    G = nx.Graph()

    segments_total = int(len(net))
    segments_used = 0
    endpoints_unmatched = 0
    edges_added = 0
    edges_deduped = 0

    for _, r in net.iterrows():
        a = str(r.get("from_id") or "").strip()
        b = str(r.get("to_id") or "").strip()
        if not a or not b:
            endpoints_unmatched += 1
            continue

        w = _safe_len(r.get("geometry"))
        if not math.isfinite(w) or w <= 0:
            continue

        segments_used += 1

        if G.has_edge(a, b):
            # keep the shorter edge if duplicated
            try:
                prev = float(G[a][b].get("weight", w))
            except Exception:
                prev = w
            if w < prev:
                G[a][b]["weight"] = float(w)
            edges_deduped += 1
        else:
            G.add_edge(a, b, weight=float(w))
            edges_added += 1

    components = nx.number_connected_components(G) if G.number_of_nodes() else 0

    stats = {
        "segments_total": int(segments_total),
        "segments_used": int(segments_used),
        "endpoints_unmatched": int(endpoints_unmatched),
        "edges_added": int(edges_added),
        "edges_deduped": int(edges_deduped),
        "nodes": int(G.number_of_nodes()),
        "edges": int(G.number_of_edges()),
        "components": int(components),
    }
    return G, stats


# -----------------------------
# Voltage drop model
# -----------------------------

def _get_float(params: Dict[str, Any], *keys: str, default: float) -> float:
    for k in keys:
        if k in params and params.get(k) is not None:
            try:
                v = float(params.get(k))
                if math.isfinite(v):
                    return v
            except Exception:
                continue
    return float(default)


def _compute_vdrop(
    system_v: float,
    r_ohm_per_m: float,
    power_factor: float,
    load_w: float,
    total_len_m: float,
) -> Tuple[float, float]:
    system_v = max(1e-6, float(system_v))
    power_factor = float(power_factor)
    if not math.isfinite(power_factor) or power_factor <= 0:
        power_factor = 1.0
    power_factor = min(1.0, max(0.05, power_factor))

    load_w = max(0.0, float(load_w))
    r_ohm_per_m = max(0.0, float(r_ohm_per_m))
    total_len_m = max(0.0, float(total_len_m))

    # Simple consistent check: I ≈ P / (V * pf), Vdrop ≈ I * (R_per_m * length)
    I = 0.0
    try:
        I = float(load_w) / (float(system_v) * float(power_factor))
    except Exception:
        I = 0.0

    vdrop_v = float(I) * (float(r_ohm_per_m) * float(total_len_m))
    vdrop_pct = 100.0 * (vdrop_v / float(system_v)) if system_v > 0 else 0.0
    return float(vdrop_v), float(vdrop_pct)


# -----------------------------
# Stage 10 core
# -----------------------------

def run_stage(context: Dict[str, Any]) -> Dict[str, Any]:
    ctx = dict(context)
    try:
        if not ctx.get("run_dir") or not ctx.get("final_dir") or not ctx.get("inter_dir"):
            return U._fail(ctx, "Missing run folders in context; run Stage 1 first via Stage 13.")

        if not ctx.get("run_settings_path"):
            ctx["run_settings_path"] = os.path.abspath(os.path.join(ctx["run_dir"], "run_settings.json"))

        params = ctx.get("parameters") or {}
        epsg = int(params.get("crs_epsg", ctx.get("crs_epsg", 0) or 0))
        if epsg <= 0:
            return U._need_user_input(ctx, "NEED_EPSG", "crs_epsg missing; provide EPSG to reproject into metres.")

        # Inputs
        poles = _load_poles(ctx, epsg)
        net, net_path = _load_network_lines(ctx, epsg)
        cust_out = _load_cust_out(ctx, epsg)
        ex = _load_or_create_exceptions(ctx, epsg)

        root_poles = _pick_root_pole_ids(ctx, poles)
        root_pole = str(root_poles[0])
        ctx["stage10_root_pole_ids"] = list(root_poles)
        ctx["stage10_root_pole_id"] = str(root_pole)

        # Build graph
        G, st = _build_graph_from_net(ctx, net)

        U._log(
            ctx,
            "Stage10: graph nodes={nodes} edges={edges} components={components} roots={roots} "
            "segments_total={segments_total} segments_used={segments_used} endpoints_unmatched={endpoints_unmatched} "
            "edges_added={edges_added} edges_deduped={edges_deduped}".format(roots=len(root_poles), **st),
        )

        if root_pole not in G.nodes:
            # If topology fields didn't include the root pole, we still proceed but all paths will be NO_PATH.
            U._log(ctx, f"Stage10 WARNING: root pole '{root_pole}' not present in graph nodes; many customers may be NO_PATH.")

        # Voltage params
        system_v = _get_float(params, "sys_v", "system_v", "system_voltage_v", "voltage_v", default=230.0)
        r_ohm_per_m = _get_float(params, "r_ohm_m", "r_ohm_per_m", "res_ohm_per_m", "conductor_r_ohm_per_m", default=0.0012)
        power_factor = _get_float(params, "pf", "power_factor", default=0.9)
        default_load_w = _get_float(params, "def_load", "load_w", "default_load_w", "house_load_w", default=2000.0)

        load_field = str(params.get("cust_load_field") or ctx.get("cust_load_field") or "").strip()

        # Evaluate customers
        served_mask = cust_out["served"].fillna(0).astype(int) == 1
        served_customers = cust_out.loc[served_mask].copy()

        served_originally = int(served_customers.shape[0])

        missing_pole = 0
        no_path = 0
        evaluated = 0

        worst = {
            "cust_id": "",
            "pole_id": "",
            "root": str(root_pole),
            "net_m": 0.0,
            "svc_m": 0.0,
            "total_m": 0.0,
            "vdrop_v": 0.0,
            "vdrop_pct": 0.0,
            "path_poles": [],
        }

        vdrop_pcts: List[float] = []

        for _, r in served_customers.iterrows():
            cid = str(r.get("cust_id") or "").strip()
            pid = str(r.get("pole_id") or "").strip()
            svc_m = r.get("svc_len_m")
            try:
                svc_m = float(svc_m) if svc_m is not None else 0.0
            except Exception:
                svc_m = 0.0
            if not math.isfinite(float(svc_m)):
                svc_m = 0.0

            if not cid or not pid:
                missing_pole += 1
                continue

            if pid not in G.nodes or not any(rp in G.nodes for rp in root_poles):
                no_path += 1
                ex = _upsert_exception(
                    ex,
                    {"cust_id": cid, "status": "NO_PATH", "reason": "pole_not_in_graph", "dist_m": 0.0, "geometry": _as_point(r.geometry)},
                )
                continue

            try:
                best_root = None
                best_path: List[str] = []
                best_dist = float("inf")
                for candidate_root in root_poles:
                    if candidate_root not in G.nodes:
                        continue
                    try:
                        path = nx.shortest_path(G, source=candidate_root, target=pid, weight="weight")
                        dist = float(nx.path_weight(G, path, weight="weight"))
                    except Exception:
                        continue
                    if dist < best_dist:
                        best_dist = dist
                        best_root = str(candidate_root)
                        best_path = [str(x) for x in path]
                if best_root is None or not best_path:
                    raise nx.NetworkXNoPath("no rooted path")
                root_pole = str(best_root)
                net_m = float(best_dist)
            except Exception:
                no_path += 1
                ex = _upsert_exception(
                    ex,
                    {"cust_id": cid, "status": "NO_PATH", "reason": "no_shortest_path", "dist_m": 0.0, "geometry": _as_point(r.geometry)},
                )
                continue

            if not math.isfinite(net_m):
                no_path += 1
                ex = _upsert_exception(
                    ex,
                    {"cust_id": cid, "status": "NO_PATH", "reason": "net_m_nan", "dist_m": 0.0, "geometry": _as_point(r.geometry)},
                )
                continue

            total_m = float(net_m) + float(svc_m)

            # load per customer if present
            load_w = float(default_load_w)
            if load_field and load_field in served_customers.columns:
                try:
                    lv = r.get(load_field)
                    if lv is not None and str(lv).strip() != "":
                        load_w = float(lv)
                except Exception:
                    load_w = float(default_load_w)

            vdrop_v, vdrop_pct = _compute_vdrop(system_v, r_ohm_per_m, power_factor, load_w, total_m)

            evaluated += 1
            vdrop_pcts.append(float(vdrop_pct))

            if float(total_m) > float(worst["total_m"]):
                worst = {
                    "cust_id": cid,
                    "pole_id": pid,
                    "root": str(root_pole),
                    "net_m": float(net_m),
                    "svc_m": float(svc_m),
                    "total_m": float(total_m),
                    "vdrop_v": float(vdrop_v),
                    "vdrop_pct": float(vdrop_pct),
                    "path_poles": list(best_path),
                }

        U._log(ctx, f"Stage10: served originally={served_originally}, missing_pole={missing_pole}, no_path={no_path}, evaluated={evaluated}")

        if evaluated <= 0:
            U._log(ctx, "Stage10: no customers evaluated for voltage drop (no served customers with valid paths).")
            # still write exceptions + run_settings
            out_ex = os.path.join(ctx["final_dir"], "exceptions.shp")
            U._write_shp(ex, out_ex)
            truth = NTRUTH.build_network_truth(poles, net, cust_out, root_poles)
            ctx["network_truth_path"] = NTRUTH.update_network_truth(
                ctx,
                {
                    "stage10": {
                        "root_pole_ids": truth["root_pole_ids"],
                        "components": truth["components"],
                        "reachable_pole_count": truth["reachable_pole_count"],
                        "unreachable_pole_count": truth["unreachable_pole_count"],
                    },
                    "network_truth": truth,
                },
            )
            ctx["stage10_roots"] = list(root_poles)
            ctx["stage10_root_pole_ids"] = list(root_poles)
            ctx["stage3_root_pole_ids"] = list(truth["root_pole_ids"])
            ctx["stage10_no_path"] = int(no_path)
            ctx["stage10_evaluated"] = int(evaluated)
            ctx["stage10_components"] = int(truth["components"])
            ctx["stage10_rooted_served_count"] = int(truth["served_customers_rooted_count"])
            ctx["stage10_unrooted_served_count"] = int(truth["served_customers_unrooted_count"])
            U._write_json(ctx["run_settings_path"], ctx)
            return {**ctx, "status": "OK"}

        avg_pct = float(sum(vdrop_pcts) / float(len(vdrop_pcts))) if vdrop_pcts else 0.0
        max_pct = float(max(vdrop_pcts)) if vdrop_pcts else 0.0

        U._log(
            ctx,
            "Stage10: furthest customer = {cust_id} pole={pole_id} root={root} "
            "net_m={net_m:.1f} total_m={total_m:.1f} vdrop={vdrop_v:.2f}V ({vdrop_pct:.2f}%)".format(**worst),
        )
        U._log(ctx, f"Stage10: voltage drop stats: avg={avg_pct:.2f}% max={max_pct:.2f}%")

        # Persist exceptions (with NO_PATH markings)
        out_ex = os.path.join(ctx["final_dir"], "exceptions.shp")
        U._write_shp(ex, out_ex)
        truth = NTRUTH.build_network_truth(poles, net, cust_out, root_poles)
        ctx["network_truth_path"] = NTRUTH.update_network_truth(
            ctx,
            {
                "stage10": {
                    "root_pole_ids": truth["root_pole_ids"],
                    "components": truth["components"],
                    "reachable_pole_count": truth["reachable_pole_count"],
                    "unreachable_pole_count": truth["unreachable_pole_count"],
                },
                "network_truth": truth,
            },
        )

        # Save into ctx for downstream use
        ctx["stage10_roots"] = list(root_poles)
        ctx["stage10_root_pole_ids"] = list(root_poles)
        ctx["stage3_root_pole_ids"] = list(truth["root_pole_ids"])
        ctx["stage10_root_pole_id"] = str(root_pole)
        ctx["stage10_furthest_cust_id"] = str(worst["cust_id"])
        ctx["stage10_furthest_customer_id"] = str(worst["cust_id"])
        ctx["stage10_furthest_pole_id"] = str(worst["pole_id"])
        ctx["stage10_furthest_net_m"] = float(worst["net_m"])
        ctx["stage10_net_len_m"] = float(worst["net_m"])
        ctx["stage10_furthest_total_m"] = float(worst["total_m"])
        ctx["stage10_total_len_m"] = float(worst["total_m"])
        ctx["stage10_vdrop_v"] = float(worst["vdrop_v"])
        ctx["stage10_vdrop_pct"] = float(worst["vdrop_pct"])
        ctx["stage10_vdrop_avg_pct"] = float(avg_pct)
        ctx["stage10_vdrop_pct_avg"] = float(avg_pct)
        ctx["stage10_vdrop_max_pct"] = float(max_pct)
        ctx["stage10_vdrop_pct_max"] = float(max_pct)
        ctx["stage10_graph_nodes"] = int(st["nodes"])
        ctx["stage10_graph_edges"] = int(st["edges"])
        ctx["stage10_graph_components"] = int(st["components"])
        ctx["stage10_components"] = int(truth["components"])
        ctx["stage10_no_path"] = int(no_path)
        ctx["stage10_evaluated"] = int(evaluated)
        ctx["stage10_served_eval"] = int(evaluated)
        ctx["stage10_rooted_served_count"] = int(truth["served_customers_rooted_count"])
        ctx["stage10_unrooted_served_count"] = int(truth["served_customers_unrooted_count"])
        ctx["stage10_assigned_root_id"] = str(worst["root"])
        ctx["stage10_root_poles"] = list(root_poles)
        ctx["stage10_furthest_path_poles"] = list(worst.get("path_poles", []))
        ctx["stage10_net_source"] = os.path.basename(net_path)

        # Update run settings
        U._write_json(ctx["run_settings_path"], ctx)
        missing = [k for k in SPEC.get_stage10_contract_keys() if k not in ctx]
        if missing:
            return U._fail(ctx, f"Stage10 missing required canonical keys: {missing}")
        return {**ctx, "status": "OK"}

    except Exception as e:
        try:
            U._log(ctx, f"Stage10 EXCEPTION: {type(e).__name__}: {e}")
        except Exception:
            pass
        return U._fail(ctx, f"{type(e).__name__}: {e}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_settings", required=True)
    args = ap.parse_args()

    ctx = U._read_json(os.path.abspath(args.run_settings))
    out = run_stage(ctx)
    U._write_json(os.path.abspath(out.get("run_settings_path", args.run_settings)), out)

    if out.get("status") != "OK":
        print("Stage 10 failed:", out.get("error"))
        return 1

    print("Stage 10 complete.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
