# ============================
# stage06_qa_feeders_remote.py
# ============================

from __future__ import annotations

import argparse
import math
import os
import numbers
import random
import json
import hashlib
from typing import Any, Dict, List, Tuple, Optional, Set

import geopandas as gpd
import pandas as pd
import networkx as nx
from shapely.ops import snap
from shapely.geometry import LineString, Point
from shapely.geometry.base import BaseGeometry
from shapely.ops import unary_union

import stage01_setup_and_params as U
from gridplanner_core import material_budget as MBUD
from gridplanner_core import network_truth as NTRUTH
from gridplanner_core import trunk_preview as TPVIEW
from gridplanner_core import customer_value as CV


# -----------------------------
# Small helpers
# -----------------------------

def _as_point(g: BaseGeometry) -> Point:
    if g is None or getattr(g, "is_empty", True):
        return Point(float("nan"), float("nan"))
    if isinstance(g, Point):
        return g
    rp = g.representative_point()
    return Point(float(rp.x), float(rp.y))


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


def _safe_float(x: Any, default: float = 0.0) -> float:
    try:
        if x is None:
            return default
        return float(x)
    except Exception:
        return default


def _safe_int(x: Any, default: int = 0) -> int:
    try:
        if x is None:
            return default
        return int(float(x))
    except Exception:
        return default


def _as_bool_flag(v: Any, default: bool = False) -> bool:
    if v is None:
        return bool(default)
    if isinstance(v, bool):
        return bool(v)
    s = str(v).strip().lower()
    if s in {"1", "true", "yes", "y", "on"}:
        return True
    if s in {"0", "false", "no", "n", "off"}:
        return False
    try:
        return bool(int(float(v)))
    except Exception:
        return bool(default)


def _preserve_supplied_network_geometry(ctx: Dict[str, Any]) -> bool:
    return _as_bool_flag((ctx or {}).get("edited_grid_preserve_network_geometry"), default=False)


def _bump_counter(counter: Optional[Dict[str, int]], key: str, n: int = 1) -> None:
    if counter is None:
        return
    k = str(key or "").strip() or "unknown"
    counter[k] = int(counter.get(k, 0)) + int(max(0, n))


def _bearing_deg(a: Point, b: Point) -> float:
    dx = float(b.x - a.x)
    dy = float(b.y - a.y)
    ang = math.degrees(math.atan2(dy, dx))
    if ang < 0:
        ang += 360.0
    return float(ang)


def _angle_between_bearings(b1: float, b2: float) -> float:
    d = abs(float(b1) - float(b2)) % 360.0
    return float(min(d, 360.0 - d))




##############################
def _alignment_angle(b1: float, b2: float) -> float:
    """
    Returns alignment angle in degrees:
      - 180 means straight-through (opposite directions)
      - 0 means same direction
    """
    d = _angle_between_bearings(b1, b2)
    return float(180.0 - abs(180.0 - d))


def _circular_mean_deg(angles: List[float]) -> float:
    if not angles:
        return 0.0
    sx = 0.0
    sy = 0.0
    for a in angles:
        r = math.radians(float(a) % 360.0)
        sx += math.cos(r)
        sy += math.sin(r)
    if abs(sx) < 1e-12 and abs(sy) < 1e-12:
        return float(sorted([float(a) % 360.0 for a in angles])[0])
    ang = math.degrees(math.atan2(sy, sx))
    if ang < 0:
        ang += 360.0
    return float(ang)


def _cluster_bearings_circular(bearings: List[float], tol_deg: float) -> List[List[float]]:
    """
    Simple circular clustering (same behavior concept as Stage 5):
    - iterate bearings sorted
    - add to existing cluster if within tol of that cluster's circular mean
    """
    tol_deg = float(tol_deg)
    b = sorted([float(x) % 360.0 for x in bearings])
    clusters: List[List[float]] = []
    for ang in b:
        placed = False
        for c in clusters:
            m = _circular_mean_deg(c)
            if _angle_between_bearings(m, ang) <= tol_deg:
                c.append(ang)
                placed = True
                break
        if not placed:
            clusters.append([ang])
    return clusters


def _ensure_valid_pole_ids(poles: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """
    Ensure pole_id exists and is unique + non-empty.
    Fixes cases where pole_id is None/blank, which can break dict-based indexing and adjacency.
    """
    poles = poles.copy()
    if "pole_id" not in poles.columns:
        poles["pole_id"] = [f"P{i+1:06d}" for i in range(len(poles))]

    poles["pole_id"] = poles["pole_id"].astype(object)
    used: Set[str] = set()
    out_ids: List[str] = []
    n_fix = 0

    for i, v in enumerate(poles["pole_id"].tolist()):
        s = "" if v is None else str(v).strip()
        if s == "" or s.lower() == "none" or s in used:
            # deterministic replacement
            n_fix += 1
            base = "X"
            k = 1
            while True:
                cand = f"{base}{k:06d}"
                if cand not in used:
                    s = cand
                    break
                k += 1
        used.add(s)
        out_ids.append(s)

    poles["pole_id"] = out_ids
    return poles



def _reclassify_poles_from_net(
    ctx: Dict[str, Any],
    poles: gpd.GeoDataFrame,
    net_rows_out: List[Dict[str, Any]],
    pole_xy: Dict[str, Point],
    params: Dict[str, Any],
) -> gpd.GeoDataFrame:
    """
    Reclassify ALL poles (including newly created FEEDER poles) using the FINAL network graph:
      - graph degree on mainline edges (TRUNK/FEEDER)
      - direction clustering with fixed 10° tolerance
      - sets ptype/ptype_eng/deg/ang_deg
      - sets truth fields: sup_req2, anch_req, man_calc, drill_req, cable_mix

    This is required so Stage 8 can place supports for FEEDER terminals and true T-offs.
    """
    if poles is None or poles.empty:
        return poles
    if not net_rows_out:
        return poles

    # ---- parameters / tolerances
    strict_dir_tol = 10.0
    toff_tol = float(params.get("toff_tol_d", 15.0))
    # for "perpendicular-ish" check
    perp_tol = float(params.get("toff_perp_tol_d", 30.0))  # NEW optional param; default 30°

    # drilling threshold for toff branch angle (your spec mentions 75°)
    drill_thr = float(params.get("toff_drill_d", 75.0))  # NEW optional param; default 75°

    # ---- build adjacency on mainline only (TRUNK/FEEDER)
    MAIN = {"TRUNK", "FEEDER"}

    adj: Dict[str, List[str]] = {}
    edge_kind: Dict[Tuple[str, str], str] = {}

    for r in net_rows_out:
        lk = str(r.get("ln_kind", "")).strip().upper()
        if lk not in MAIN:
            continue
        a = str(r.get("from_id", "")).strip()
        b = str(r.get("to_id", "")).strip()
        if not a or not b or a == b:
            continue
        if a not in pole_xy or b not in pole_xy:
            continue
        if not (_is_finite_point(pole_xy.get(a)) and _is_finite_point(pole_xy.get(b))):
            continue

        adj.setdefault(a, []).append(b)
        adj.setdefault(b, []).append(a)
        edge_kind[(a, b)] = lk
        edge_kind[(b, a)] = lk

    # ---- ensure required columns exist
    poles = poles.copy()
    for col, default in (
        ("ptype", "int"),
        ("ptype_eng", "int"),
        ("deg", 0),
        ("ang_deg", float("nan")),
        ("sup_req2", 0),
        ("anch_req", 0),
        ("man_calc", 0),
        ("drill_req", 0),
        ("cable_mix", 0),
    ):
        if col not in poles.columns:
            poles[col] = default

    # ---- build fast index: pole_id -> row index
    poles["pole_id"] = poles["pole_id"].astype(str)
    pid_to_i = {str(pid): i for i, pid in enumerate(poles["pole_id"].tolist())}

    n_term = n_toff = n_tri = n_four = n_sect = n_inter = n_multi = 0

    for pid, i in pid_to_i.items():
        nbrs = adj.get(pid, [])
        # If only one actual neighbor on MAIN edges, force terminal classification
        if len(nbrs) == 1:
            poles.at[i, "ptype"] = "term"
            poles.at[i, "ptype_eng"] = "term"
            poles.at[i, "deg"] = 1
            poles.at[i, "ang_deg"] = float("nan")
            poles.at[i, "sup_req2"] = 1
            poles.at[i, "anch_req"] = 1
            poles.at[i, "man_calc"] = 0
            poles.at[i, "drill_req"] = 0
            poles.at[i, "cable_mix"] = 0
            n_term += 1
            continue

        p0 = pole_xy.get(pid)

        if p0 is None or not _is_finite_point(p0):
            continue

        # incident bearings & kinds
        bearings: List[float] = []
        kinds: List[str] = []
        for nb in nbrs:
            p1 = pole_xy.get(nb)
            if p1 is None or not _is_finite_point(p1):
                continue
            bearings.append(_bearing_deg(p0, p1))
            kinds.append(str(edge_kind.get((pid, nb), "")).upper())

        if not bearings:
            # If truly isolated on mainline, treat as terminal (end of a line)
            poles.at[i, "ptype"] = "term"
            poles.at[i, "ptype_eng"] = "term"
            poles.at[i, "deg"] = 1
            poles.at[i, "ang_deg"] = float("nan")
            poles.at[i, "sup_req2"] = 1
            poles.at[i, "anch_req"] = 1
            poles.at[i, "man_calc"] = 0
            poles.at[i, "drill_req"] = 0
            poles.at[i, "cable_mix"] = 0
            n_term += 1
            continue

        clusters = _cluster_bearings_circular(bearings, strict_dir_tol)
        deg = int(len(clusters))
        poles.at[i, "deg"] = deg

        kind_set = set([k for k in kinds if k in MAIN])
        cable_mix = 1 if len(kind_set) >= 2 else 0
        poles.at[i, "cable_mix"] = int(cable_mix)

        ang_deg = float("nan")

        # -------------------------
        # TYPE RULES (deterministic)
        # -------------------------

        if deg <= 1:
            # terminal
            poles.at[i, "ptype"] = "term"
            poles.at[i, "ptype_eng"] = "term"
            poles.at[i, "ang_deg"] = float("nan")
            poles.at[i, "sup_req2"] = 1
            poles.at[i, "anch_req"] = 1
            poles.at[i, "man_calc"] = 0
            poles.at[i, "drill_req"] = 0
            n_term += 1
            continue

        if deg == 2:
            b1 = _circular_mean_deg(clusters[0])
            b2 = _circular_mean_deg(clusters[1])
            ang = _alignment_angle(b1, b2)
            ang_deg = float(ang)
            poles.at[i, "ang_deg"] = float(ang_deg)

            # inter vs sect (matches your spec intent and keeps pipeline stable)
            if ang_deg >= 150.0:
                poles.at[i, "ptype"] = "inter"
                poles.at[i, "ptype_eng"] = "int"
                poles.at[i, "sup_req2"] = 0  # straight-ish: no support by default
                poles.at[i, "anch_req"] = 0
                poles.at[i, "man_calc"] = 0
                poles.at[i, "drill_req"] = 0
                n_inter += 1
            else:
                poles.at[i, "ptype"] = "sect"
                poles.at[i, "ptype_eng"] = "sect"
                poles.at[i, "sup_req2"] = 1
                poles.at[i, "anch_req"] = 1
                poles.at[i, "man_calc"] = 0
                poles.at[i, "drill_req"] = 1  # you specified drilling for section poles
                n_sect += 1
            continue

        if deg == 3:
            means = [_circular_mean_deg(c) for c in clusters]

            # find "straight pair" (alignment near 180)
            best_pair = None  # (a,b,align)
            for a in range(3):
                for b in range(a + 1, 3):
                    al = _alignment_angle(means[a], means[b])
                    if best_pair is None or al > best_pair[2]:
                        best_pair = (a, b, float(al))

            assert best_pair is not None
            a, b, al_best = best_pair
            c = [x for x in [0, 1, 2] if x not in (a, b)][0]

            # perpendicular-ish: separation between c and either straight arm near 90
            sep_ca = _angle_between_bearings(means[c], means[a])
            sep_cb = _angle_between_bearings(means[c], means[b])
            perp_ok = (abs(sep_ca - 90.0) <= perp_tol) or (abs(sep_cb - 90.0) <= perp_tol)

            is_clean_toff = (al_best >= (180.0 - toff_tol)) and perp_ok

            if is_clean_toff:
                # TOFF (same cable type only) — ALWAYS needs visible support+anchor (not manual)
                poles.at[i, "ptype"] = "toff"
                poles.at[i, "ptype_eng"] = "toff"
                poles.at[i, "sup_req2"] = 1
                poles.at[i, "anch_req"] = 1
                poles.at[i, "man_calc"] = 0

                # drilling rule: if branch angle is "large" relative to the straight line (threshold ~75)
                # Use the smaller separation to either straight arm as the branch departure angle
                branch_ang = float(min(sep_ca, sep_cb))
                poles.at[i, "drill_req"] = 1 if branch_ang > drill_thr else 0

                n_toff += 1
            else:
                # 3-way (incl mixed-type tees) => manual validation, but needs support+anchor
                poles.at[i, "ptype"] = "tri"
                poles.at[i, "ptype_eng"] = "3way"
                poles.at[i, "sup_req2"] = 1
                poles.at[i, "anch_req"] = 1
                poles.at[i, "man_calc"] = 1
                poles.at[i, "drill_req"] = 1  # conservative: manual junctions require drilling
                n_tri += 1
            continue

        # deg >= 4
        # Detect cross-like four-way: two opposing pairs approx 180 and the pair angle ~90
        means = [_circular_mean_deg(c) for c in clusters]

        # find all opposing-ish pairs
        opp_pairs = []
        for a in range(len(means)):
            for b in range(a + 1, len(means)):
                al = _alignment_angle(means[a], means[b])
                if al >= (180.0 - float(params.get("four_tol_d", 15.0))):
                    opp_pairs.append((a, b, al))

        four_like = False
        if len(opp_pairs) >= 2:
            opp_pairs.sort(key=lambda t: (-t[2], t[0], t[1]))
            p1 = opp_pairs[0]
            p2 = None
            for pr in opp_pairs[1:]:
                if len({p1[0], p1[1], pr[0], pr[1]}) == 4:
                    p2 = pr
                    break
            if p2 is not None:
                # angle between the two axes
                axis1 = means[p1[0]]
                axis2 = means[p2[0]]
                cross_ang = _angle_between_bearings(axis1, axis2)
                if abs(float(cross_ang) - 90.0) <= float(params.get("four_tol_d", 15.0)):
                    four_like = True

        if four_like:
            poles.at[i, "ptype"] = "four"
            poles.at[i, "ptype_eng"] = "4way"
            poles.at[i, "sup_req2"] = 0
            poles.at[i, "anch_req"] = 0
            poles.at[i, "man_calc"] = 0
            poles.at[i, "drill_req"] = 0
            n_four += 1
        else:
            poles.at[i, "ptype"] = "multi"
            poles.at[i, "ptype_eng"] = "multi"
            poles.at[i, "sup_req2"] = 1
            poles.at[i, "anch_req"] = 1
            poles.at[i, "man_calc"] = 1
            poles.at[i, "drill_req"] = 1
            n_multi += 1

    U._log(
        ctx,
        "Stage6: pole reclassification from FINAL net complete: "
        f"term={n_term} inter={n_inter} sect={n_sect} toff={n_toff} tri={n_tri} four={n_four} multi={n_multi}"
    )
    return poles

###############




def _json_safe(x):
    """Convert non-JSON-serializable types (notably set) into JSON-safe ones."""
    if isinstance(x, set):
        return sorted(x)
    if isinstance(x, dict):
        return {str(k): _json_safe(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_json_safe(v) for v in x]
    return x

# -----------------------------
# NEW: regular interval points with 10% leniency + min-separation
# -----------------------------

def _even_step_points(
    a: Point,
    b: Point,
    step: float,
    tol_frac: float = 0.10,
) -> List[Point]:
    """
    Return points from a->b excluding start, INCLUDING end.
    Goal:
      - Use exact `step` spacing whenever possible.
      - If the final remainder would be "too short" (< (1-tol)*step),
        then re-even the spacing across (n+1) segments so each spacing
        lands within [ (1-tol)*step, (1+tol)*step ].
    This prevents visibly irregular spacing and avoids tiny tail segments.
    """
    if not (_is_finite_point(a) and _is_finite_point(b)):
        return []
    step = float(step)
    if step <= 0:
        return []
    tol_frac = max(0.0, float(tol_frac))
    lo = step * (1.0 - tol_frac)
    hi = step * (1.0 + tol_frac)

    dx = float(b.x - a.x)
    dy = float(b.y - a.y)
    dist = math.hypot(dx, dy)
    if dist <= 1e-12:
        return [Point(float(b.x), float(b.y))]

    # Start with fixed-step points
    n_full = int(math.floor(dist / step + 1e-12))
    rem = dist - n_full * step

    # If remainder is "good enough", keep fixed steps + end
    # - rem == 0 => exactly hits end (we still include end)
    # - rem in [lo, hi] => last segment is acceptable
    if n_full <= 0:
        return [Point(float(b.x), float(b.y))]

    if rem <= 1e-9:
        # exact multiple: place fixed-step points and force exact end
        pts = []
        for j in range(1, n_full + 1):
            t = (step * j) / dist
            pts.append(Point(float(a.x + dx * t), float(a.y + dy * t)))
        pts[-1] = Point(float(b.x), float(b.y))
        return pts

    if lo - 1e-9 <= rem <= hi + 1e-9:
        pts = []
        for j in range(1, n_full + 1):
            t = (step * j) / dist
            pts.append(Point(float(a.x + dx * t), float(a.y + dy * t)))
        pts.append(Point(float(b.x), float(b.y)))
        return pts

    # If remainder is too short, re-even into (n_full+1) segments
    # so the last segment isn't a tiny stub.
    k = n_full + 1
    spacing = dist / float(k)

    # If even spacing violates tolerance (rare), fall back to previous behavior:
    if not (lo - 1e-9 <= spacing <= hi + 1e-9):
        # fallback: choose k so spacing is within [lo, hi] if possible
        k2 = max(1, int(round(dist / step)))
        while dist / k2 > hi + 1e-9:
            k2 += 1
        while k2 > 1 and dist / k2 < lo - 1e-9:
            k2 -= 1
            if dist / k2 > hi + 1e-9:
                k2 += 1
                break
        k = k2
        spacing = dist / float(k)

    pts: List[Point] = []
    for j in range(1, k + 1):
        t = (spacing * j) / dist
        t = max(0.0, min(1.0, t))
        pts.append(Point(float(a.x + dx * t), float(a.y + dy * t)))

    # force exact end
    pts[-1] = Point(float(b.x), float(b.y))
    return pts


def _estimate_new_feeder_poles_for_path(
    G: nx.Graph,
    path: List[str],
    selected_edges: Set[str],
    pole_spac: float,
) -> int:
    """
    Conservative pre-materialization count of new feeder poles a path would add.

    The materializer can later reuse nearby existing poles, so this may slightly
    overestimate usage. That is intentional for strict stock constraints.
    """
    total = 0
    for a, b in zip(path[:-1], path[1:]):
        if not G.has_edge(a, b):
            continue
        edge = G[a][b]
        eid = str(edge.get("edge_id", f"E_{a}_{b}"))
        if eid in selected_edges:
            continue
        pa = _as_point(G.nodes[a].get("pt", None))
        pb = _as_point(G.nodes[b].get("pt", None))
        total += int(len(_even_step_points(pa, pb, float(pole_spac), tol_frac=0.10)))
    return int(total)



# -----------------------------
# Nearest-point indexing (Shapely STRtree)
# -----------------------------

def _build_point_index(points: List[Point]):
    valid_idx: List[int] = [i for i, p in enumerate(points) if _is_finite_point(p)]
    if not valid_idx:
        return None, {}, [], []

    valid_geoms = [points[i] for i in valid_idx]

    try:
        from shapely.strtree import STRtree  # Shapely 2
        tree = STRtree(valid_geoms)
        id_to_orig = {id(g): orig_i for g, orig_i in zip(valid_geoms, valid_idx)}
        return tree, id_to_orig, valid_geoms, valid_idx
    except Exception:
        return None, {}, [], []


def _nearest_point_idx(p: Point, idx_pack, all_points: List[Point]) -> Tuple[int, float]:
    if not _is_finite_point(p) or not all_points:
        return -1, float("inf")

    tree, id_to_orig, _valid_geoms, valid_idx = idx_pack

    if tree is not None:
        try:
            ng = tree.nearest(p)

            if isinstance(ng, numbers.Integral):
                vi = int(ng)
                if 0 <= vi < len(valid_idx):
                    oi = int(valid_idx[vi])
                    try:
                        d = float(p.distance(all_points[oi]))
                    except Exception:
                        d = float("inf")
                    return oi, float(d)
                return -1, float("inf")

            oi = id_to_orig.get(id(ng))
            if oi is None:
                try:
                    tx, ty = float(ng.x), float(ng.y)
                    for j, q in enumerate(all_points):
                        if _is_finite_point(q) and abs(float(q.x) - tx) < 1e-9 and abs(float(q.y) - ty) < 1e-9:
                            oi = j
                            break
                except Exception:
                    oi = None

            if oi is None:
                return -1, float("inf")

            try:
                d = float(p.distance(all_points[int(oi)]))
            except Exception:
                d = float("inf")
            return int(oi), float(d)
        except Exception:
            pass

    best_i = -1
    best_d = float("inf")
    for i, q in enumerate(all_points):
        if not _is_finite_point(q):
            continue
        try:
            d = float(p.distance(q))
        except Exception:
            d = float("inf")
        if d < best_d:
            best_d = d
            best_i = i
            if best_d <= 0:
                break
    return int(best_i), float(best_d)


def _nearest_existing_pole_id_within(
    p: Point,
    idx_pack,
    pole_pts: List[Point],
    pole_ids: List[str],
    tol_m: float,
) -> Optional[str]:
    """
    Return pole_id of nearest existing pole within tol_m of point p.
    """
    if not _is_finite_point(p):
        return None
    i, d = _nearest_point_idx(p, idx_pack, pole_pts)
    if i >= 0 and math.isfinite(float(d)) and float(d) <= float(tol_m) + 1e-9:
        if int(i) < len(pole_ids):
            pid = str(pole_ids[int(i)]).strip()
            return pid if pid else None
    return None



# -----------------------------
# ID field / deterministic fallback IDs
# -----------------------------

def _auto_detect_id_field(cols: List[str]) -> Optional[str]:
    prefs = ["cust_id", "customer_id", "id", "ID", "Id", "custid", "custID"]
    for p in prefs:
        if p in cols:
            return p
    return None


def _needs_default_ids(cust: gpd.GeoDataFrame, id_field: str) -> Tuple[bool, Dict[str, int]]:
    s = cust[id_field].astype(object)
    blank = s.isna() | (s.astype(str).str.strip() == "")
    n_blank = int(blank.sum())
    vals = cust.loc[~blank, id_field].astype(str)
    n_dup = int(vals.duplicated().sum())
    return (n_blank > 0 or n_dup > 0), {"blank": n_blank, "dup": n_dup}


def _stable_sort_points_local(gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    g = gdf.copy()
    xs = []
    ys = []
    for gg in g.geometry.tolist():
        p = _as_point(gg)
        xs.append(float(p.x) if _is_finite_point(p) else float("inf"))
        ys.append(float(p.y) if _is_finite_point(p) else float("inf"))
    g["_sx"] = xs
    g["_sy"] = ys
    if "cust_id" in g.columns:
        g["_sid"] = g["cust_id"].astype(str)
        g = g.sort_values(["_sx", "_sy", "_sid"], kind="mergesort").reset_index(drop=True)
    else:
        g = g.sort_values(["_sx", "_sy"], kind="mergesort").reset_index(drop=True)
    g = g.drop(columns=["_sx", "_sy"] + (["_sid"] if "_sid" in g.columns else []), errors="ignore")
    return g


def _assign_default_ids(cust: gpd.GeoDataFrame, prefix: str, start: int) -> gpd.GeoDataFrame:
    cust2 = _stable_sort_points_local(cust)
    cust2 = cust2.copy()
    ids = []
    k = int(start)
    for _ in range(len(cust2)):
        ids.append(f"{prefix}{k:05d}")
        k += 1
    cust2["cust_id"] = ids
    return cust2


# -----------------------------
# Exceptions
# -----------------------------

def _load_or_create_exceptions(ctx: Dict[str, Any], epsg: int) -> gpd.GeoDataFrame:
    ex_path = os.path.join(ctx["final_dir"], "exceptions.shp")
    if os.path.exists(ex_path):
        ex = gpd.read_file(ex_path)
        if ex.crs is None or (ex.crs.to_epsg() != epsg):
            ex = U._reproject_to_epsg(ex, epsg, ctx, "exceptions")
        for c, dv in [("cust_id", ""), ("status", ""), ("reason", ""), ("ext_m", 0.0), ("add_p", 0), ("dist_m", 0.0)]:
            if c not in ex.columns:
                ex[c] = dv
        ex = ex[["cust_id", "status", "reason", "ext_m", "add_p", "dist_m", "geometry"]].copy()
        return ex

    return gpd.GeoDataFrame(
        {"cust_id": [], "status": [], "reason": [], "ext_m": [], "add_p": [], "dist_m": [], "geometry": []},
        geometry="geometry",
        crs=f"EPSG:{epsg}",
    )


def _upsert_exception(ex: gpd.GeoDataFrame, rec: Dict[str, Any]) -> gpd.GeoDataFrame:
    cid = str(rec.get("cust_id", "")).strip()
    if not cid:
        return ex
    ex = ex.copy()
    m = (ex["cust_id"].astype(str) == cid)
    row = {
        "cust_id": cid,
        "status": str(rec.get("status", ""))[:10],
        "reason": str(rec.get("reason", ""))[:50],
        "ext_m": float(_safe_float(rec.get("ext_m", 0.0), 0.0)),
        "add_p": int(_safe_int(rec.get("add_p", 0), 0)),
        "dist_m": float(_safe_float(rec.get("dist_m", 0.0), 0.0)),
        "geometry": rec.get("geometry"),
    }
    if m.any():
        ex.loc[m, list(row.keys())] = list(row.values())
        return ex

    add = gpd.GeoDataFrame([row], geometry="geometry", crs=ex.crs)
    return pd.concat([ex, add], ignore_index=True)


def _delete_exception(ex: gpd.GeoDataFrame, cust_id: str) -> gpd.GeoDataFrame:
    cid = str(cust_id or "").strip()
    if not cid or ex.empty:
        return ex
    m = (ex["cust_id"].astype(str) == cid)
    if m.any():
        ex = ex.loc[~m].copy()
    return ex


# -----------------------------
# Remote decisions (kept, but not used for hard enforcement now)
# -----------------------------

def _remote_policy_lookup(ctx: Dict[str, Any], cust_id: str) -> Tuple[bool | None, str]:
    cid = str(cust_id or "").strip()
    rd = ctx.get("remote_decisions")
    if isinstance(rd, dict):
        if cid in rd:
            return bool(rd[cid]), "per_cust"
        if "__ALL__" in rd:
            return bool(rd["__ALL__"]), "global_rd"

    pol = str(ctx.get("remote_policy") or "")
    if pol == "INCLUDE_ALL":
        return True, "policy_include_all"
    if pol == "EXCLUDE_ALL":
        return False, "policy_exclude_all"

    if "remote_default" in ctx:
        try:
            return bool(ctx["remote_default"]), "remote_default"
        except Exception:
            pass

    return None, "none"




# -----------------------------
# Network loader
# -----------------------------

def _load_stage5_net(ctx: Dict[str, Any], epsg: int) -> gpd.GeoDataFrame:
    inter = ctx["inter_dir"]
    p0 = str(ctx.get("stage5_net_work_shp") or "")
    p = p0 if (p0 and os.path.exists(p0)) else os.path.join(inter, "net_lns_work.shp")
    if not os.path.exists(p):
        return gpd.GeoDataFrame({"geometry": []}, geometry="geometry", crs=f"EPSG:{epsg}")
    g = gpd.read_file(p)
    if g.crs is None or g.crs.to_epsg() != epsg:
        g = U._reproject_to_epsg(g, epsg, ctx, "net_lns_work")
    return g


def _net_rows_from_gdf(gdf: gpd.GeoDataFrame) -> List[Dict[str, Any]]:
    """
    Extract a stable net_rows list from Stage5 net_lns_work, preserving hierarchy fields where present.
    """
    rows: List[Dict[str, Any]] = []
    if gdf is None or gdf.empty:
        return rows

    a_col = "a_pid" if "a_pid" in gdf.columns else ("from_id" if "from_id" in gdf.columns else "")
    b_col = "b_pid" if "b_pid" in gdf.columns else ("to_id" if "to_id" in gdf.columns else "")

    for r in gdf.itertuples(index=False):
        geom = getattr(r, "geometry", None)
        if geom is None or geom.is_empty or (not str(getattr(geom, "geom_type", "")).lower().startswith("line")):
            continue

        ln_kind = str(getattr(r, "ln_kind", "TRUNK")).upper()
        is_trunk = int(getattr(r, "is_trunk", 1 if ln_kind == "TRUNK" else 0))
        root_i = int(getattr(r, "root_i", 1))
        backbone_id = str(getattr(r, "backbone_id", f"T{root_i:03d}"))

        from_id = str(getattr(r, a_col, ""))[:10] if a_col else ""
        to_id = str(getattr(r, b_col, ""))[:10] if b_col else ""

        rows.append(
            {
                "ln_type": "trunk" if is_trunk == 1 else "feeder",
                "ln_kind": ln_kind,
                "is_trunk": int(is_trunk),
                "backbone_id": backbone_id[:16],
                "root_i": int(root_i),
                "from_id": from_id,
                "to_id": to_id,
                "cust_id": "",
                "geometry": geom,
            }
        )
    return rows




def _stable_new_pole_id(existing_ids: set[str], base: str = "F") -> str:
    k = 1
    while True:
        cand = f"{base}{k:04d}"
        if cand not in existing_ids:
            existing_ids.add(cand)
            return cand
        k += 1


def _stable_new_numbered_id(existing_ids: set[str], prefix: str = "P", width: int = 6) -> str:
    k = 1
    prefix = str(prefix or "P")
    width = max(1, int(width or 6))
    while True:
        cand = f"{prefix}{k:0{width}d}"
        if cand not in existing_ids:
            existing_ids.add(cand)
            return cand
        k += 1


def _split_linestring_at_distance(line: LineString, split_m: float, tol: float = 1e-9) -> Optional[Tuple[LineString, LineString]]:
    if not isinstance(line, LineString) or line.is_empty:
        return None
    coords_raw = list(line.coords)
    if len(coords_raw) < 2:
        return None
    try:
        total_len = float(line.length)
        split_m = float(split_m)
    except Exception:
        return None
    if (not math.isfinite(total_len)) or total_len <= 0.0:
        return None
    tol = max(1e-9, float(tol))
    if split_m <= tol or split_m >= total_len - tol:
        return None

    coords = [(float(x), float(y)) for x, y, *_ in coords_raw]

    def _dedupe(points: List[Tuple[float, float]]) -> List[Tuple[float, float]]:
        out: List[Tuple[float, float]] = []
        for x, y in points:
            if not out or math.hypot(float(x) - out[-1][0], float(y) - out[-1][1]) > tol:
                out.append((float(x), float(y)))
        return out

    elapsed = 0.0
    left: List[Tuple[float, float]] = [coords[0]]
    for idx in range(1, len(coords)):
        ax, ay = coords[idx - 1]
        bx, by = coords[idx]
        seg_len = float(math.hypot(bx - ax, by - ay))
        if seg_len <= tol:
            continue
        next_elapsed = elapsed + seg_len
        if next_elapsed < split_m - tol:
            left.append((bx, by))
            elapsed = next_elapsed
            continue

        ratio = max(0.0, min(1.0, (split_m - elapsed) / seg_len))
        sx = ax + ratio * (bx - ax)
        sy = ay + ratio * (by - ay)
        split_xy = (float(sx), float(sy))
        left.append(split_xy)
        right: List[Tuple[float, float]] = [split_xy]
        if ratio < 1.0 - tol:
            right.append((bx, by))
        right.extend(coords[idx + 1 :])

        left_clean = _dedupe(left)
        right_clean = _dedupe(right)
        if len(left_clean) < 2 or len(right_clean) < 2:
            return None
        return LineString(left_clean), LineString(right_clean)

    return None


def _rebuild_net_geometries_from_poles(net_rows: List[Dict[str, Any]], poles: gpd.GeoDataFrame) -> List[Dict[str, Any]]:
    if not net_rows or poles is None or poles.empty:
        return net_rows
    if "pole_id" not in poles.columns:
        return net_rows

    pole_map: Dict[str, Point] = {}
    for pid, geom in zip(poles["pole_id"].astype(str).tolist(), poles.geometry.tolist()):
        p = _as_point(geom)
        if _is_finite_point(p):
            pole_map[str(pid)] = Point(float(p.x), float(p.y))

    if not pole_map:
        return net_rows

    out: List[Dict[str, Any]] = []
    for r in net_rows:
        rr = dict(r)
        a = str(rr.get("from_id", "") or "").strip()
        b = str(rr.get("to_id", "") or "").strip()
        pa = pole_map.get(a)
        pb = pole_map.get(b)
        if pa is not None and pb is not None:
            try:
                rr["geometry"] = LineString([(float(pa.x), float(pa.y)), (float(pb.x), float(pb.y))])
            except Exception:
                pass
        out.append(rr)
    return out


def _would_create_cycle_in_net(net_rows_out: List[Dict[str, Any]], a: str, b: str) -> bool:
    """
    True if adding edge (a,b) would connect two nodes that already have a MAIN path.
    MAIN here is TRUNK+FEEDER topology.
    """
    try:
        aa = str(a or "").strip()
        bb = str(b or "").strip()
        if (not aa) or (not bb) or aa == bb:
            return True
        Gm = nx.Graph()
        for rr in net_rows_out:
            lk = str(rr.get("ln_kind", "")).strip().upper()
            if lk not in {"TRUNK", "FEEDER"}:
                continue
            x = str(rr.get("from_id", "")).strip()
            y = str(rr.get("to_id", "")).strip()
            if x and y and x != y:
                Gm.add_edge(x, y)
        return (aa in Gm and bb in Gm and nx.has_path(Gm, aa, bb))
    except Exception:
        return False


def _sanitize_net_topology(
    net_rows: List[Dict[str, Any]],
    poles: gpd.GeoDataFrame,
    *,
    min_edge_len_m: float = 0.5,
) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    """
    Remove degenerate linework and duplicate edges after topology edits.
    Rules:
      - drop missing endpoint rows
      - drop self-loops
      - drop invalid/empty geometry rows
      - drop edges shorter than min_edge_len_m
      - dedupe undirected endpoint pairs (prefer TRUNK, then longer geometry)
    """
    stats = {
        "dropped_missing_endpoint": 0,
        "dropped_self_loop": 0,
        "dropped_invalid_geom": 0,
        "dropped_short": 0,
        "dropped_duplicate": 0,
    }
    if not net_rows:
        return net_rows, stats
    try:
        min_edge_len_m = max(0.0, float(min_edge_len_m or 0.0))
    except Exception:
        min_edge_len_m = 0.5

    pole_ids: Set[str] = set()
    try:
        if poles is not None and (not poles.empty) and "pole_id" in poles.columns:
            pole_ids = set([str(x).strip() for x in poles["pole_id"].astype(str).tolist() if str(x).strip()])
    except Exception:
        pole_ids = set()

    def _edge_len(g: Any) -> float:
        try:
            if g is None or g.is_empty:
                return 0.0
            return float(g.length or 0.0)
        except Exception:
            return 0.0

    cleaned: List[Dict[str, Any]] = []
    best_by_key: Dict[Tuple[str, str], Tuple[int, float, Dict[str, Any]]] = {}
    for r in net_rows:
        rr = dict(r)
        a = str(rr.get("from_id", "") or "").strip()
        b = str(rr.get("to_id", "") or "").strip()
        if (not a) or (not b):
            stats["dropped_missing_endpoint"] += 1
            continue
        if a == b:
            stats["dropped_self_loop"] += 1
            continue
        if pole_ids and (a not in pole_ids or b not in pole_ids):
            stats["dropped_missing_endpoint"] += 1
            continue
        g = rr.get("geometry", None)
        if (not isinstance(g, LineString)) or g.is_empty:
            stats["dropped_invalid_geom"] += 1
            continue
        L = _edge_len(g)
        if L <= min_edge_len_m + 1e-9:
            stats["dropped_short"] += 1
            continue

        key = (a, b) if a <= b else (b, a)
        kind = str(rr.get("ln_kind", "")).upper().strip()
        priority = 2 if kind == "TRUNK" else 1
        prior = best_by_key.get(key)
        if prior is None:
            best_by_key[key] = (priority, L, rr)
        else:
            p0, l0, _r0 = prior
            if (priority > p0) or (priority == p0 and L > l0 + 1e-9):
                stats["dropped_duplicate"] += 1
                best_by_key[key] = (priority, L, rr)
            else:
                stats["dropped_duplicate"] += 1

    for _k in sorted(best_by_key.keys()):
        cleaned.append(best_by_key[_k][2])
    return cleaned, stats


# -----------------------------
# Stage4 clustered customers (unchanged)
# -----------------------------







def _segment_crosses_existing(seg: LineString, existing: List[LineString]) -> bool:
    """
    True if seg crosses any existing feeder segment.
    We allow touching at endpoints (common at poles).
    """
    if seg is None or seg.is_empty:
        return False
    for e in existing:
        if e is None or e.is_empty:
            continue
        try:
            # crosses is strict interior intersection
            if seg.crosses(e):
                return True
            # also block "proper" intersections that are not just touching
            inter = seg.intersection(e)
            if inter is None or inter.is_empty:
                continue
            if inter.geom_type == "Point":
                # allow if it's at endpoints (touch)
                continue
            # any line/area overlap is not allowed
            return True
        except Exception:
            continue
    return False


def _segment_corridor_state(seg: LineString, primary_corridor, outer_corridor) -> str:
    """
    Returns one of:
      - "PRIMARY": segment fully inside primary corridor
      - "BUFFER":  segment inside outer buffer but not fully inside primary
      - "OUTSIDE": segment leaves outer corridor
    """
    if seg is None or seg.is_empty:
        return "OUTSIDE"
    if primary_corridor is None or outer_corridor is None:
        return "PRIMARY"
    try:
        if bool(seg.within(primary_corridor)):
            return "PRIMARY"
        if bool(seg.within(outer_corridor)):
            return "BUFFER"
    except Exception:
        return "OUTSIDE"
    return "OUTSIDE"


def _parallel_bearing_delta_deg(seg_a: LineString, seg_b: LineString) -> float:
    try:
        if seg_a is None or seg_a.is_empty or seg_b is None or seg_b.is_empty:
            return 180.0
        a0 = list(seg_a.coords)
        b0 = list(seg_b.coords)
        if len(a0) < 2 or len(b0) < 2:
            return 180.0
        pa0 = Point(float(a0[0][0]), float(a0[0][1]))
        pa1 = Point(float(a0[-1][0]), float(a0[-1][1]))
        pb0 = Point(float(b0[0][0]), float(b0[0][1]))
        pb1 = Point(float(b0[-1][0]), float(b0[-1][1]))
        diff = float(_angle_between_bearings(_bearing_deg(pa0, pa1), _bearing_deg(pb0, pb1)))
        return float(min(diff, abs(180.0 - diff)))
    except Exception:
        return 180.0


def _main_path_exists(net_rows_out: List[Dict[str, Any]], a: str, b: str) -> bool:
    try:
        aa = str(a or "").strip()
        bb = str(b or "").strip()
        if (not aa) or (not bb):
            return False
        if aa == bb:
            return True
        Gm = nx.Graph()
        for rr in net_rows_out:
            lk = str(rr.get("ln_kind", "")).strip().upper()
            if lk not in {"TRUNK", "FEEDER"}:
                continue
            x = str(rr.get("from_id", "")).strip()
            y = str(rr.get("to_id", "")).strip()
            if x and y and x != y:
                Gm.add_edge(x, y)
        return bool(aa in Gm and bb in Gm and nx.has_path(Gm, aa, bb))
    except Exception:
        return False


def _normalize_point_family_gdf(
    gdf: gpd.GeoDataFrame,
    *,
    label: str,
    collapse_multipoint: bool = True,
) -> gpd.GeoDataFrame:
    if gdf is None or gdf.empty:
        return gdf

    out = gdf.copy()
    normalized: List[Point] = []
    for geom in out.geometry.tolist():
        if geom is None or getattr(geom, "is_empty", True):
            raise ValueError(f"{label} geometry cannot be null.")

        gtype = str(getattr(geom, "geom_type", "")).strip().lower()
        if gtype == "point":
            pt = _as_point(geom)
        elif gtype == "multipoint" and collapse_multipoint:
            pt = _as_point(geom)
        else:
            raise ValueError(f"{label} must be Point/MultiPoint. Got {out.geom_type.unique().tolist()}")

        if not _is_finite_point(pt):
            raise ValueError(f"{label} contains non-finite point geometry.")
        normalized.append(Point(float(pt.x), float(pt.y)))

    out["geometry"] = normalized
    return gpd.GeoDataFrame(out, geometry="geometry", crs=out.crs)


def _refresh_feeder_segment_cache(net_rows_out: List[Dict[str, Any]], feeder_segments_no_cross: List[LineString]) -> None:
    feeder_segments_no_cross[:] = []
    for rr in net_rows_out:
        if str(rr.get("ln_kind", "")).strip().upper() != "FEEDER":
            continue
        gg = rr.get("geometry")
        if isinstance(gg, LineString) and (not gg.is_empty):
            feeder_segments_no_cross.append(gg)


def _find_existing_feeder_segment_snap_candidate(
    *,
    seg_line: LineString,
    end_pt: Point,
    net_rows_out: List[Dict[str, Any]],
    tol_m: float,
    angle_tol_deg: float = 15.0,
) -> Optional[Dict[str, Any]]:
    if (
        seg_line is None
        or seg_line.is_empty
        or not _is_finite_point(end_pt)
        or (not math.isfinite(float(tol_m)))
        or float(tol_m) <= 0.0
    ):
        return None
    try:
        seg_len = float(seg_line.length or 0.0)
    except Exception:
        seg_len = 0.0
    if seg_len <= 0.0:
        return None

    try:
        seg_mid = seg_line.interpolate(0.5, normalized=True)
    except Exception:
        seg_mid = None

    best = None  # (distance, angle, end_snap_distance, idx, anchor_pt)
    for idx_row, rr in enumerate(net_rows_out):
        if str(rr.get("ln_kind", "")).strip().upper() != "FEEDER":
            continue
        geom = rr.get("geometry")
        if not isinstance(geom, LineString) or geom.is_empty:
            continue
        try:
            overall_dist = float(seg_line.distance(geom))
        except Exception:
            continue
        if overall_dist > float(tol_m) + 1e-9:
            continue
        try:
            end_snap_distance = float(geom.distance(end_pt))
        except Exception:
            continue
        if end_snap_distance > float(tol_m) + 1e-9:
            continue
        if seg_mid is not None:
            try:
                mid_dist = float(geom.distance(seg_mid))
            except Exception:
                mid_dist = float("inf")
            if mid_dist > float(tol_m) + 1e-9:
                continue
        ang = float(_parallel_bearing_delta_deg(seg_line, geom))
        if ang > float(angle_tol_deg) + 1e-9:
            continue
        try:
            proj = float(geom.project(end_pt))
            anchor_pt = geom.interpolate(proj)
        except Exception:
            continue
        if not _is_finite_point(_as_point(anchor_pt)):
            continue
        key = (overall_dist, ang, end_snap_distance, int(idx_row))
        if best is None or key < best[0]:
            best = (key, {"row_index": int(idx_row), "anchor_pt": Point(float(anchor_pt.x), float(anchor_pt.y))})
    return None if best is None else best[1]


def _insert_or_reuse_feeder_pole_on_segment(
    *,
    target_row_idx: int,
    anchor_pt: Point,
    geometry_tolerance_m: float,
    existing_ids: Set[str],
    poles: gpd.GeoDataFrame,
    pole_xy: Dict[str, Point],
    pole_ids_all_current: List[str],
    pole_pts_all_current: List[Point],
    pole_index_pack_all,
    net_rows_out: List[Dict[str, Any]],
    feeder_segments_no_cross: List[LineString],
) -> Tuple[gpd.GeoDataFrame, str, Point, Any]:
    if (
        target_row_idx < 0
        or target_row_idx >= len(net_rows_out)
        or not _is_finite_point(anchor_pt)
    ):
        return poles, "", anchor_pt, pole_index_pack_all

    row = dict(net_rows_out[int(target_row_idx)])
    geom = row.get("geometry")
    if not isinstance(geom, LineString) or geom.is_empty:
        return poles, "", anchor_pt, pole_index_pack_all

    tol = max(0.05, float(geometry_tolerance_m or 0.0))
    a = str(row.get("from_id", "")).strip()
    b = str(row.get("to_id", "")).strip()
    pa = pole_xy.get(a)
    pb = pole_xy.get(b)
    if _is_finite_point(pa) and float(pa.distance(anchor_pt)) <= tol + 1e-9:
        return poles, a, Point(float(pa.x), float(pa.y)), pole_index_pack_all
    if _is_finite_point(pb) and float(pb.distance(anchor_pt)) <= tol + 1e-9:
        return poles, b, Point(float(pb.x), float(pb.y)), pole_index_pack_all

    reuse_id = _nearest_existing_pole_id_within(
        p=anchor_pt,
        idx_pack=pole_index_pack_all,
        pole_pts=pole_pts_all_current,
        pole_ids=pole_ids_all_current,
        tol_m=tol,
    )
    if reuse_id is not None:
        reuse_row = poles.loc[poles["pole_id"].astype(str) == str(reuse_id)]
        if not reuse_row.empty:
            try:
                if int(reuse_row["is_feeder"].fillna(0).astype(int).iloc[0]) == 1:
                    rpt = _as_point(reuse_row.geometry.iloc[0])
                    if _is_finite_point(rpt):
                        return poles, str(reuse_id), Point(float(rpt.x), float(rpt.y)), pole_index_pack_all
            except Exception:
                pass

    try:
        split_distance = float(geom.project(anchor_pt))
        split_pair = _split_linestring_at_distance(geom, split_distance, tol=max(1e-6, min(tol, 0.05)))
    except Exception:
        split_pair = None
    if split_pair is None:
        return poles, "", anchor_pt, pole_index_pack_all

    pid = _stable_new_pole_id(existing_ids, base="F")
    existing_ids.add(pid)
    pole_pt = Point(float(anchor_pt.x), float(anchor_pt.y))
    row_new = {
        "pole_id": pid,
        "ptype": "int",
        "ptype_eng": "int",
        "is_feeder": 1,
        "pole_role": "FEEDER",
        "src_cust": "",
        "geometry": pole_pt,
    }
    poles = pd.concat(
        [poles, gpd.GeoDataFrame([row_new], geometry="geometry", crs=poles.crs)],
        ignore_index=True,
    )
    pole_xy[pid] = pole_pt
    pole_ids_all_current.append(pid)
    pole_pts_all_current.append(pole_pt)
    pole_index_pack_all = _build_point_index(pole_pts_all_current)

    first = dict(row)
    second = dict(row)
    first["to_id"] = str(pid)[:10]
    second["from_id"] = str(pid)[:10]
    first["geometry"] = split_pair[0]
    second["geometry"] = split_pair[1]
    net_rows_out[int(target_row_idx):int(target_row_idx) + 1] = [first, second]
    _refresh_feeder_segment_cache(net_rows_out, feeder_segments_no_cross)
    return poles, str(pid), pole_pt, pole_index_pack_all


def _materialize_feeder_edge(
    *,
    start_pid: str,
    start_pt: Point,
    end_pt: Point,
    attach_backbone: str,
    attach_root: int,
    pole_spac: float,
    min_sep_m: float,
    min_line_snap_dist: float,
    no_go_strict,
    road_primary_corridor=None,
    road_outer_corridor=None,
    road_outside_forbidden: bool = False,
    existing_ids: Set[str],
    poles: gpd.GeoDataFrame,
    pole_xy: Dict[str, Point],
    pole_ids_all_current: List[str],
    pole_pts_all_current: List[Point],
    pole_index_pack_all,
    net_rows_out: List[Dict[str, Any]],
    feeder_segments_no_cross: List[LineString],
    rejection_stats: Optional[Dict[str, int]] = None,
) -> Tuple[bool, gpd.GeoDataFrame, str, Point, int, int, Any]:
    """
    Materialize one feeder geometric edge into pole-to-pole network rows.
    Returns:
      (success, poles, end_pid, end_pt, added_poles, added_lines, updated_index_pack)
    """
    if not (_is_finite_point(start_pt) and _is_finite_point(end_pt)):
        _bump_counter(rejection_stats, "invalid_endpoint_geometry")
        return False, poles, str(start_pid), start_pt, 0, 0, pole_index_pack_all

    new_pts = _even_step_points(start_pt, end_pt, pole_spac, tol_frac=0.10)
    if not new_pts:
        _bump_counter(rejection_stats, "empty_or_short_edge")
        return False, poles, str(start_pid), start_pt, 0, 0, pole_index_pack_all

    prev_pt = start_pt
    prev_id = str(start_pid)
    temp_pole_rows: List[Dict[str, Any]] = []
    temp_pole_xy_updates: List[Tuple[str, Point]] = []
    temp_net_rows: List[Dict[str, Any]] = []
    temp_segments: List[LineString] = []

    for idx_p, pnt in enumerate(new_pts):
        is_last = (idx_p == (len(new_pts) - 1))

        try:
            if _is_finite_point(prev_pt) and _is_finite_point(pnt):
                dpp = float(prev_pt.distance(pnt))
                if dpp < float(min_sep_m) - 1e-9:
                    if not is_last:
                        continue
                    if temp_pole_rows:
                        temp_pole_rows.pop()
                        temp_pole_xy_updates.pop()
                        temp_segments.pop()
                        temp_net_rows.pop()

                        if temp_pole_xy_updates:
                            prev_id = temp_pole_xy_updates[-1][0]
                            prev_pt = temp_pole_xy_updates[-1][1]
                        else:
                            prev_id = str(start_pid)
                            prev_pt = start_pt
        except Exception:
            pass

        seg_line = LineString([(float(prev_pt.x), float(prev_pt.y)), (float(pnt.x), float(pnt.y))])

        reuse_id = None
        try:
            if float(min_line_snap_dist) > 0.0:
                reuse_id = _nearest_existing_pole_id_within(
                    p=pnt,
                    idx_pack=pole_index_pack_all,
                    pole_pts=pole_pts_all_current,
                    pole_ids=pole_ids_all_current,
                    tol_m=float(min_line_snap_dist),
                )
                if reuse_id is not None:
                    try:
                        rrow = poles.loc[poles["pole_id"].astype(str) == str(reuse_id)]
                        if rrow.empty:
                            reuse_id = None
                        else:
                            isf = int(rrow["is_feeder"].fillna(0).astype(int).iloc[0])
                            if isf != 1:
                                reuse_id = None
                    except Exception:
                        reuse_id = None
        except Exception:
            reuse_id = None

        if reuse_id is not None:
            pid = str(reuse_id)
            reuse_pt = pole_xy.get(pid)
            if not _is_finite_point(reuse_pt):
                try:
                    reuse_row = poles.loc[poles["pole_id"].astype(str) == str(pid)]
                    if not reuse_row.empty:
                        reuse_pt = _as_point(reuse_row.geometry.iloc[0])
                except Exception:
                    reuse_pt = None
            if not _is_finite_point(reuse_pt):
                reuse_pt = Point(float(pnt.x), float(pnt.y))
            reuse_seg = LineString([(float(prev_pt.x), float(prev_pt.y)), (float(reuse_pt.x), float(reuse_pt.y))])
            if str(prev_id).strip() != pid and (not _main_path_exists(net_rows_out + temp_net_rows, prev_id, pid)):
                temp_segments.append(reuse_seg)
                temp_net_rows.append(
                    {
                        "ln_type": "feeder",
                        "ln_kind": "FEEDER",
                        "is_trunk": 0,
                        "backbone_id": attach_backbone[:16],
                        "root_i": int(attach_root),
                        "from_id": str(prev_id)[:10],
                        "to_id": str(pid)[:10],
                        "cust_id": "",
                        "geometry": reuse_seg,
                    }
                )
            prev_pt = Point(float(reuse_pt.x), float(reuse_pt.y))
            prev_id = pid
            continue

        seg_snap = None
        try:
            if float(min_line_snap_dist) > 0.0:
                seg_snap = _find_existing_feeder_segment_snap_candidate(
                    seg_line=seg_line,
                    end_pt=pnt,
                    net_rows_out=net_rows_out,
                    tol_m=float(min_line_snap_dist),
                )
        except Exception:
            seg_snap = None

        if seg_snap is not None:
            poles, anchor_pid, anchor_pt, pole_index_pack_all = _insert_or_reuse_feeder_pole_on_segment(
                target_row_idx=int(seg_snap["row_index"]),
                anchor_pt=_as_point(seg_snap["anchor_pt"]),
                geometry_tolerance_m=max(0.05, min(float(min_line_snap_dist), 0.5)),
                existing_ids=existing_ids,
                poles=poles,
                pole_xy=pole_xy,
                pole_ids_all_current=pole_ids_all_current,
                pole_pts_all_current=pole_pts_all_current,
                pole_index_pack_all=pole_index_pack_all,
                net_rows_out=net_rows_out,
                feeder_segments_no_cross=feeder_segments_no_cross,
            )
            if anchor_pid:
                join_needed = (str(prev_id).strip() != str(anchor_pid).strip()) and (not _main_path_exists(net_rows_out, prev_id, anchor_pid))
                if join_needed:
                    join_seg = LineString([(float(prev_pt.x), float(prev_pt.y)), (float(anchor_pt.x), float(anchor_pt.y))])
                    if _segment_crosses_existing(join_seg, feeder_segments_no_cross + temp_segments):
                        _bump_counter(rejection_stats, "crosses_existing_feeder")
                        return False, poles, str(start_pid), start_pt, 0, 0, pole_index_pack_all
                    road_state = _segment_corridor_state(join_seg, road_primary_corridor, road_outer_corridor)
                    if road_outside_forbidden and road_state == "OUTSIDE":
                        _bump_counter(rejection_stats, "outside_road_corridor")
                        return False, poles, str(start_pid), start_pt, 0, 0, pole_index_pack_all
                    if no_go_strict is not None and (not no_go_strict.is_empty):
                        try:
                            if join_seg.intersects(no_go_strict):
                                _bump_counter(rejection_stats, "crosses_forbidden_zone")
                                return False, poles, str(start_pid), start_pt, 0, 0, pole_index_pack_all
                        except Exception:
                            pass
                    if float(join_seg.length or 0.0) > max(0.05, float(min_sep_m) * 0.5):
                        temp_segments.append(join_seg)
                        temp_net_rows.append(
                            {
                                "ln_type": "feeder",
                                "ln_kind": "FEEDER",
                                "is_trunk": 0,
                                "backbone_id": attach_backbone[:16],
                                "root_i": int(attach_root),
                                "from_id": str(prev_id)[:10],
                                "to_id": str(anchor_pid)[:10],
                                "cust_id": "",
                                "geometry": join_seg,
                            }
                        )
                        _bump_counter(rejection_stats, "snapped_to_existing_feeder_segment_with_tie")
                    else:
                        _bump_counter(rejection_stats, "snapped_to_existing_feeder_segment")
                else:
                    _bump_counter(rejection_stats, "snapped_to_existing_feeder_segment")
                prev_pt = Point(float(anchor_pt.x), float(anchor_pt.y))
                prev_id = str(anchor_pid)
                continue

        if _segment_crosses_existing(seg_line, feeder_segments_no_cross + temp_segments):
            _bump_counter(rejection_stats, "crosses_existing_feeder")
            return False, poles, str(start_pid), start_pt, 0, 0, pole_index_pack_all
        road_state = _segment_corridor_state(seg_line, road_primary_corridor, road_outer_corridor)
        if road_outside_forbidden and road_state == "OUTSIDE":
            _bump_counter(rejection_stats, "outside_road_corridor")
            return False, poles, str(start_pid), start_pt, 0, 0, pole_index_pack_all

        if no_go_strict is not None and (not no_go_strict.is_empty):
            try:
                if seg_line.intersects(no_go_strict):
                    _bump_counter(rejection_stats, "crosses_forbidden_zone")
                    return False, poles, str(start_pid), start_pt, 0, 0, pole_index_pack_all
            except Exception:
                pass

        pid = _stable_new_pole_id(existing_ids, base="F")
        existing_ids.add(pid)

        row = {
            "pole_id": pid,
            "ptype": "int",
            "ptype_eng": "int",
            "is_feeder": 1,
            "pole_role": "FEEDER",
            "src_cust": "",
            "geometry": pnt,
        }
        temp_pole_rows.append(row)
        temp_pole_xy_updates.append((pid, pnt))
        pole_ids_all_current.append(pid)
        pole_pts_all_current.append(Point(float(pnt.x), float(pnt.y)))

        temp_segments.append(seg_line)
        temp_net_rows.append(
            {
                "ln_type": "feeder",
                "ln_kind": "FEEDER",
                "is_trunk": 0,
                "backbone_id": attach_backbone[:16],
                "root_i": int(attach_root),
                "from_id": str(prev_id)[:10],
                "to_id": str(pid)[:10],
                "cust_id": "",
                "geometry": seg_line,
            }
        )
        prev_pt = pnt
        prev_id = pid

    if temp_pole_rows:
        poles = pd.concat(
            [poles, gpd.GeoDataFrame(temp_pole_rows, geometry="geometry", crs=poles.crs)],
            ignore_index=True,
        )
        for pid, pnt in temp_pole_xy_updates:
            pole_xy[pid] = pnt

    pole_index_pack_all = _build_point_index(pole_pts_all_current)
    feeder_segments_no_cross.extend(temp_segments)
    net_rows_out.extend(temp_net_rows)

    return True, poles, str(prev_id), prev_pt, int(len(temp_pole_rows)), int(len(temp_net_rows)), pole_index_pack_all



# -----------------------------
# NEW: merge two same-side feeders into shared spine + tee
# -----------------------------

def _unit_vec(a: Point, b: Point) -> Tuple[float, float]:
    dx = float(b.x - a.x)
    dy = float(b.y - a.y)
    d = math.hypot(dx, dy)
    if d <= 1e-12:
        return 0.0, 0.0
    return dx / d, dy / d


def _dot(u: Tuple[float, float], v: Tuple[float, float]) -> float:
    return float(u[0] * v[0] + u[1] * v[1])


def _cross(u: Tuple[float, float], v: Tuple[float, float]) -> float:
    return float(u[0] * v[1] - u[1] * v[0])


def _angle_deg_between(u: Tuple[float, float], v: Tuple[float, float]) -> float:
    du = math.hypot(u[0], u[1])
    dv = math.hypot(v[0], v[1])
    if du <= 1e-12 or dv <= 1e-12:
        return 180.0
    c = max(-1.0, min(1.0, _dot(u, v) / (du * dv)))
    return float(math.degrees(math.acos(c)))


def _trunk_incident_vecs(trunk_rows: List[Dict[str, Any]], pid: str, pole_xy: Dict[str, Point]) -> List[Tuple[float, float]]:
    out: List[Tuple[float, float]] = []
    p0 = pole_xy.get(pid)
    if p0 is None or not _is_finite_point(p0):
        return out
    for r in trunk_rows:
        a = str(r.get("from_id", "")).strip()
        b = str(r.get("to_id", "")).strip()
        if a == pid and b in pole_xy and _is_finite_point(pole_xy[b]):
            out.append(_unit_vec(p0, pole_xy[b]))
        elif b == pid and a in pole_xy and _is_finite_point(pole_xy[a]):
            out.append(_unit_vec(p0, pole_xy[a]))
    return out


def _trunk_dir_at_pole(trunk_rows: List[Dict[str, Any]], pid: str, pole_xy: Dict[str, Point]) -> Tuple[float, float]:
    """
    Returns a stable trunk direction vector at pole pid.
    If multiple trunk incident vectors exist, use their sum; if it cancels, use the first.
    """
    vecs = _trunk_incident_vecs(trunk_rows, pid, pole_xy)
    if not vecs:
        return (0.0, 0.0)
    sx = sum(v[0] for v in vecs)
    sy = sum(v[1] for v in vecs)
    mag = math.hypot(sx, sy)
    if mag <= 1e-6:
        return vecs[0]
    return (sx / mag, sy / mag)


def _is_terminal_trunk_pole(trunk_rows: List[Dict[str, Any]], pid: str) -> bool:
    deg = 0
    for r in trunk_rows:
        a = str(r.get("from_id", "")).strip()
        b = str(r.get("to_id", "")).strip()
        if a == pid or b == pid:
            deg += 1
            if deg >= 2:
                return False
    return deg == 1



# -----------------------------
# Stage 6 runner
# -----------------------------








def _md5_comp_key(pole_ids: Set[str]) -> str:
    s = "|".join(sorted([str(x) for x in pole_ids if str(x).strip()]))
    return hashlib.md5(s.encode("utf-8")).hexdigest()  # stable


def _main_adj_and_feeder_inc(net_rows_out: List[Dict[str, Any]]) -> Tuple[Dict[str, Set[str]], Dict[str, int]]:
    MAIN = {"TRUNK", "FEEDER"}
    adj: Dict[str, Set[str]] = {}
    feeder_inc: Dict[str, int] = {}
    for r in net_rows_out:
        lk = str(r.get("ln_kind", "")).strip().upper()
        if lk not in MAIN:
            continue
        a = str(r.get("from_id", "")).strip()
        b = str(r.get("to_id", "")).strip()
        if not a or not b or a == b:
            continue
        adj.setdefault(a, set()).add(b)
        adj.setdefault(b, set()).add(a)
        if lk == "FEEDER":
            feeder_inc[a] = int(feeder_inc.get(a, 0)) + 1
            feeder_inc[b] = int(feeder_inc.get(b, 0)) + 1
    return adj, feeder_inc


def _bfs_from_seeds(adj: Dict[str, Set[str]], seeds: Set[str]) -> Set[str]:
    seen: Set[str] = set()
    stack = [s for s in seeds if str(s).strip()]
    while stack:
        x = stack.pop()
        if x in seen:
            continue
        seen.add(x)
        for nb in adj.get(x, set()):
            if nb not in seen:
                stack.append(nb)
    return seen


def _resolve_rpcst_source_root_ids(ctx: Dict[str, Any], poles: gpd.GeoDataFrame) -> List[str]:
    """
    Resolve source/root pole ids for rooted feeder planning.
    Preference order is aligned with downstream rooted validation logic.
    """
    if poles is None or poles.empty or "pole_id" not in poles.columns:
        return []
    pole_ids = set(poles["pole_id"].astype(str).str.strip().tolist())
    if not pole_ids:
        return []

    for key in ("stage7_root_pole_ids", "stage3_root_pole_ids", "stage10_root_pole_ids", "stage10_roots", "stage6_root_pole_ids"):
        roots = ctx.get(key)
        if not isinstance(roots, list):
            continue
        out = sorted(list(dict.fromkeys([str(x).strip() for x in roots if str(x).strip() and str(x).strip() in pole_ids])))
        if out:
            return out

    # Fallback: geometric resolution from stage3 root points/start point files.
    out2 = _resolve_stage6_root_pole_ids(ctx, poles)
    out2 = sorted(list(dict.fromkeys([str(x).strip() for x in out2 if str(x).strip() and str(x).strip() in pole_ids])))
    return out2


def _trunk_graph_components(trunk_rows: List[Dict[str, Any]]) -> Tuple[nx.Graph, List[Set[str]]]:
    G = nx.Graph()
    for rr in trunk_rows:
        if int(rr.get("is_trunk", 0) or 0) != 1 and str(rr.get("ln_kind", "")).strip().upper() != "TRUNK":
            continue
        a = str(rr.get("from_id", "")).strip()
        b = str(rr.get("to_id", "")).strip()
        if not a or not b or a == b:
            continue
        G.add_edge(a, b)
    comps = [set(c) for c in nx.connected_components(G)] if G.number_of_nodes() > 0 else []
    comps = sorted(comps, key=lambda c: (-len(c), sorted(list(c))[0] if c else ""))
    return G, comps


def _trunk_attrs_for_node(trunk_rows: List[Dict[str, Any]], node_id: str) -> Tuple[int, str]:
    nid = str(node_id).strip()
    for rr in trunk_rows:
        if int(rr.get("is_trunk", 0) or 0) != 1 and str(rr.get("ln_kind", "")).strip().upper() != "TRUNK":
            continue
        a = str(rr.get("from_id", "")).strip()
        b = str(rr.get("to_id", "")).strip()
        if a == nid or b == nid:
            ri = int(rr.get("root_i", 1) or 1)
            bb = str(rr.get("backbone_id", f"T{ri:03d}") or f"T{ri:03d}")[:16]
            return int(ri), str(bb)
    return 1, "T001"


def _ensure_source_rooted_trunk_connectivity(
    *,
    ctx: Dict[str, Any],
    trunk_rows: List[Dict[str, Any]],
    poles: gpd.GeoDataFrame,
    source_root_ids: List[str],
    allow_bridge: bool = True,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """
    Ensure trunk is one source-rooted connected component before feeder generation.
    If disconnected, bridge nearest nodes from non-main components into the rooted main set.
    """
    rows = [dict(r) for r in trunk_rows]
    diag: Dict[str, Any] = {
        "input_trunk_rows": int(len(rows)),
        "input_components_n": 0,
        "output_components_n": 0,
        "source_root_ids_requested": sorted(list(dict.fromkeys([str(x).strip() for x in source_root_ids if str(x).strip()]))),
        "source_root_ids_in_trunk_graph": [],
        "component_mode": "empty",
        "bridges_added": 0,
        "bridge_total_len_m": 0.0,
        "unbridgeable_components": 0,
    }
    if not rows:
        return rows, diag

    pole_xy: Dict[str, Point] = {}
    if poles is not None and (not poles.empty) and "pole_id" in poles.columns:
        for pid, gg in zip(poles["pole_id"].astype(str).tolist(), poles.geometry.tolist()):
            pp = _as_point(gg)
            if _is_finite_point(pp):
                pole_xy[str(pid).strip()] = Point(float(pp.x), float(pp.y))

    G, comps = _trunk_graph_components(rows)
    diag["input_components_n"] = int(len(comps))
    root_set = set([str(x).strip() for x in source_root_ids if str(x).strip()])
    roots_in_graph = sorted(list(root_set & set(G.nodes())))
    diag["source_root_ids_in_trunk_graph"] = roots_in_graph
    if len(comps) <= 1:
        diag["output_components_n"] = int(len(comps))
        diag["component_mode"] = "already_connected"
        return rows, diag

    main_set: Set[str] = set()
    if roots_in_graph:
        diag["component_mode"] = "source_rooted"
        for comp in comps:
            if comp & set(roots_in_graph):
                main_set |= comp
    else:
        # Fallback to largest component if source roots are missing from trunk graph.
        diag["component_mode"] = "largest_component_fallback"
        main_set = set(comps[0]) if comps else set()

    if not main_set:
        diag["output_components_n"] = int(len(comps))
        return rows, diag

    if not bool(allow_bridge):
        diag["component_mode"] = str(diag.get("component_mode") or "") + "_report_only"
        diag["output_components_n"] = int(len(comps))
        diag["unbridgeable_components"] = int(max(0, len(comps) - 1))
        return rows, diag

    bridge_rows: List[Dict[str, Any]] = []
    bridge_len_total = 0.0

    # Bridge every disconnected component to the current main set.
    unresolved = [set(c) for c in comps if not c.issubset(main_set)]
    while unresolved:
        best = None  # (dist, a, b, comp_index)
        for ci, comp in enumerate(unresolved):
            comp_nodes = sorted([nid for nid in comp if nid in pole_xy])
            main_nodes = sorted([nid for nid in main_set if nid in pole_xy])
            if not comp_nodes or not main_nodes:
                continue
            for a in main_nodes:
                pa = pole_xy[a]
                for b in comp_nodes:
                    pb = pole_xy[b]
                    try:
                        d = float(pa.distance(pb))
                    except Exception:
                        d = float("inf")
                    if not math.isfinite(d):
                        continue
                    cand = (float(d), str(a), str(b), int(ci))
                    if best is None or cand < best:
                        best = cand

        if best is None:
            # Could not bridge at least one component due to missing geometry.
            break

        d, a, b, ci = best
        pa = pole_xy[a]
        pb = pole_xy[b]
        seg = LineString([(float(pa.x), float(pa.y)), (float(pb.x), float(pb.y))])
        root_i, backbone_id = _trunk_attrs_for_node(rows, a)
        bridge_rows.append(
            {
                "ln_type": "trunk",
                "ln_kind": "TRUNK",
                "is_trunk": 1,
                "backbone_id": str(backbone_id)[:16],
                "root_i": int(root_i),
                "from_id": str(a)[:10],
                "to_id": str(b)[:10],
                "cust_id": "",
                "geometry": seg,
                "bridged_trunk_gap": 1,
            }
        )
        bridge_len_total += float(d)
        main_set |= set(unresolved[ci])
        unresolved.pop(ci)

    if bridge_rows:
        rows.extend(bridge_rows)

    _, comps_after = _trunk_graph_components(rows)
    diag["bridges_added"] = int(len(bridge_rows))
    diag["bridge_total_len_m"] = float(bridge_len_total)
    diag["output_components_n"] = int(len(comps_after))
    diag["unbridgeable_components"] = int(max(0, len(comps_after) - 1))
    return rows, diag


def _find_floating_feeder_components(
    poles: gpd.GeoDataFrame,
    net_rows_out: List[Dict[str, Any]],
    trunk_ids: Set[str],
) -> Tuple[List[Set[str]], Set[str], Dict[str, int]]:
    """
    Returns:
      floating_components: list of sets of feeder pole_ids NOT connected to trunk
      connected_main: set of pole_ids reachable from trunk via TRUNK+FEEDER
      feeder_incident: pole_id -> count of incident FEEDER edges
    """
    if poles is None or poles.empty:
        return [], set(), {}

    adj_main, feeder_incident = _main_adj_and_feeder_inc(net_rows_out)

    trunk_seeds = set([str(x).strip() for x in trunk_ids if str(x).strip()])
    connected_main = _bfs_from_seeds(adj_main, trunk_seeds) if trunk_seeds else set()

    # feeder pole set
    if "is_feeder" not in poles.columns:
        return [], connected_main, feeder_incident

    feeder_ids = set(
        poles.loc[poles["is_feeder"].fillna(0).astype(int) == 1, "pole_id"].astype(str).tolist()
    )
    if not feeder_ids:
        return [], connected_main, feeder_incident

    # FEEDER-only adjacency among feeder poles (include isolated poles too)
    fadj: Dict[str, Set[str]] = {pid: set() for pid in feeder_ids}
    for r in net_rows_out:
        if str(r.get("ln_kind", "")).strip().upper() != "FEEDER":
            continue
        a = str(r.get("from_id", "")).strip()
        b = str(r.get("to_id", "")).strip()
        if a in fadj and b in fadj and a != b:
            fadj[a].add(b)
            fadj[b].add(a)

    floating: List[Set[str]] = []
    seen: Set[str] = set()

    for pid in sorted(feeder_ids):
        if pid in connected_main:
            continue
        if pid in seen:
            continue
        stack = [pid]
        comp: Set[str] = set()
        while stack:
            x = stack.pop()
            if x in seen:
                continue
            if x in connected_main:
                continue
            seen.add(x)
            comp.add(x)
            for nb in fadj.get(x, set()):
                if nb not in seen and nb not in connected_main:
                    stack.append(nb)
        if comp:
            floating.append(comp)

    return floating, connected_main, feeder_incident


def _customer_counts_by_pole_for_preview(
    cust_ids: List[str],
    cust_pts: List[Point],
    poles: gpd.GeoDataFrame,
    cov_thresh_m: float,
) -> Tuple[Dict[str, int], List[str]]:
    """
    We count customers as 'belonging' to the nearest pole if within cov_thresh_m.
    Customers beyond cov_thresh_m are treated as OUTLIERS and ignored for floating decisions.
    """
    if poles is None or poles.empty:
        return {}, sorted(set([str(c) for c in cust_ids if str(c).strip()]))

    pole_ids = poles["pole_id"].astype(str).tolist()
    pole_pts = [_as_point(g) for g in poles.geometry.tolist()]
    idx_pack = _build_point_index(pole_pts)

    counts: Dict[str, int] = {}
    outliers: List[str] = []

    thr = float(cov_thresh_m or 0.0)
    for cid, cp in zip(cust_ids, cust_pts):
        if not _is_finite_point(cp):
            continue
        ni, d = _nearest_point_idx(cp, idx_pack, pole_pts)
        if ni >= 0 and math.isfinite(float(d)) and float(d) <= thr + 1e-9:
            pid = str(pole_ids[int(ni)])
            counts[pid] = int(counts.get(pid, 0)) + 1
        else:
            outliers.append(str(cid))
    return counts, sorted(set(outliers))


def _pick_backbone_for_main_pole(net_rows_out: List[Dict[str, Any]], main_pid: str) -> Tuple[int, str]:
    """
    Try to inherit root_i/backbone_id from the existing network near main_pid.
    Fallback is (1, "T001").
    """
    mp = str(main_pid).strip()
    for r in net_rows_out:
        lk = str(r.get("ln_kind", "")).strip().upper()
        if lk not in ("TRUNK", "FEEDER"):
            continue
        a = str(r.get("from_id", "")).strip()
        b = str(r.get("to_id", "")).strip()
        if a == mp or b == mp:
            ri = int(r.get("root_i", 1) or 1)
            bb = str(r.get("backbone_id", f"T{ri:03d}") or f"T{ri:03d}")[:16]
            return ri, bb
    return 1, "T001"


def _plan_component_connection(
    comp: Set[str],
    connected_main: Set[str],
    feeder_incident: Dict[str, int],
    pole_xy: Dict[str, Point],
    pole_spac: float,
) -> Tuple[str, str, float, List[Point]]:
    """
    Returns:
      (main_pid, comp_pid, bridge_m, intermediate_points)
    """
    # Prefer main poles that already have a FEEDER attached (matches your “closest pole connected to a feeder line” idea)
    main_candidates = [p for p in connected_main if feeder_incident.get(str(p), 0) > 0]
    if not main_candidates:
        main_candidates = list(connected_main)

    best_main = ""
    best_comp = ""
    best_d = float("inf")

    for cp in sorted(comp):
        pC = pole_xy.get(cp)
        if pC is None or not _is_finite_point(pC):
            continue
        for mp in sorted(main_candidates):
            pM = pole_xy.get(mp)
            if pM is None or not _is_finite_point(pM):
                continue
            try:
                d = float(pC.distance(pM))
            except Exception:
                continue
            if d < best_d:
                best_d = d
                best_main = str(mp)
                best_comp = str(cp)

    if not best_main or not best_comp or not math.isfinite(best_d):
        return "", "", float("inf"), []

    pM = pole_xy[best_main]
    pC = pole_xy[best_comp]

    pts = _even_step_points(pM, pC, float(pole_spac), tol_frac=0.10)
    # pts excludes start and includes end; intermediate poles are everything except the last (which is end pole)
    intermediate = pts[:-1] if len(pts) >= 2 else []

    return best_main, best_comp, float(best_d), [Point(float(p.x), float(p.y)) for p in intermediate]


def _leaflet_coords_from_linestring(g: BaseGeometry) -> List[List[float]]:
    """
    Return [[lat,lon], ...] for a LineString in WGS84.
    """
    if g is None or getattr(g, "is_empty", True):
        return []
    gt = str(getattr(g, "geom_type", "")).lower()
    if gt == "linestring":
        out = []
        for (x, y) in list(g.coords):
            out.append([float(y), float(x)])
        return out
    return []


def _write_floating_components_preview_html(
    ctx: Dict[str, Any],
    epsg: int,
    poles: gpd.GeoDataFrame,
    net_rows_out: List[Dict[str, Any]],
    connected_main: Set[str],
    candidates: List[Dict[str, Any]],
) -> str:
    """
    Writes 03_maps/floating_components_preview.html and returns the absolute path.
    """
    run_dir = str(ctx.get("run_dir") or "").strip()
    maps_dir = str(ctx.get("maps_dir") or "").strip()
    if not maps_dir:
        maps_dir = os.path.join(run_dir, "03_maps")
    os.makedirs(maps_dir, exist_ok=True)
    html_path = os.path.join(maps_dir, "floating_components_preview.html")

    MAIN = {"TRUNK", "FEEDER"}

    # Build line rows: MAIN network + each floating comp + each proposed bridge
    line_rows: List[Dict[str, Any]] = []

    for r in net_rows_out:
        lk = str(r.get("ln_kind", "")).strip().upper()
        if lk not in MAIN:
            continue
        a = str(r.get("from_id", "")).strip()
        b = str(r.get("to_id", "")).strip()
        g = r.get("geometry", None)
        if not isinstance(g, LineString) or g.is_empty:
            continue
        if a in connected_main and b in connected_main:
            line_rows.append({"layer": "MAIN", "comp_key": "", "role": lk, "geometry": g})

    # Floating component edges + bridges
    for cand in candidates:
        comp_key = str(cand.get("comp_key", "")).strip()
        pole_ids = set([str(x) for x in cand.get("pole_ids", [])])
        comp_id = str(cand.get("comp_id", "FC"))
        for r in net_rows_out:
            if str(r.get("ln_kind", "")).strip().upper() != "FEEDER":
                continue
            a = str(r.get("from_id", "")).strip()
            b = str(r.get("to_id", "")).strip()
            g = r.get("geometry", None)
            if not isinstance(g, LineString) or g.is_empty:
                continue
            if a in pole_ids and b in pole_ids:
                line_rows.append({"layer": comp_id, "comp_key": comp_key, "role": "FLOAT", "geometry": g})

        # proposed bridge line
        mp = str(cand.get("main_pid", "")).strip()
        cp = str(cand.get("comp_pid", "")).strip()
        pM = None
        pC = None
        try:
            pM = _as_point(poles.loc[poles["pole_id"].astype(str) == mp, "geometry"].iloc[0])
            pC = _as_point(poles.loc[poles["pole_id"].astype(str) == cp, "geometry"].iloc[0])
        except Exception:
            pM = None
            pC = None
        if pM is not None and pC is not None and _is_finite_point(pM) and _is_finite_point(pC):
            line_rows.append(
                {
                    "layer": comp_id,
                    "comp_key": comp_key,
                    "role": "BRIDGE",
                    "geometry": LineString([(float(pM.x), float(pM.y)), (float(pC.x), float(pC.y))]),
                }
            )

    if not line_rows:
        with open(html_path, "w", encoding="utf-8") as f:
            f.write("<html><body><h3>No floating components to preview.</h3></body></html>")
        return os.path.abspath(html_path)

    lines_gdf = gpd.GeoDataFrame(line_rows, geometry="geometry", crs=f"EPSG:{int(epsg)}").to_crs(epsg=4326)

    # Points: floating poles + intermediate poles
    pt_rows: List[Dict[str, Any]] = []
    for cand in candidates:
        comp_key = str(cand.get("comp_key", "")).strip()
        comp_id = str(cand.get("comp_id", "FC"))
        for pid in cand.get("pole_ids", []):
            pid = str(pid)
            try:
                pg = poles.loc[poles["pole_id"].astype(str) == pid, "geometry"].iloc[0]
                pt_rows.append({"layer": comp_id, "comp_key": comp_key, "role": "FLOAT_POLE", "geometry": _as_point(pg)})
            except Exception:
                pass

        for p in cand.get("intermediate_pts", []):
            if isinstance(p, Point) and _is_finite_point(p):
                pt_rows.append({"layer": comp_id, "comp_key": comp_key, "role": "NEW_POLE", "geometry": p})

    pts_gdf = gpd.GeoDataFrame(pt_rows, geometry="geometry", crs=f"EPSG:{int(epsg)}").to_crs(epsg=4326) if pt_rows else None

    # Build JS structures
    palette = [
        "#e41a1c", "#377eb8", "#4daf4a", "#984ea3", "#ff7f00",
        "#ffff33", "#a65628", "#f781bf", "#999999",
        "#66c2a5", "#fc8d62", "#8da0cb", "#e78ac3", "#a6d854",
    ]

    comp_order = [str(c.get("comp_id", f"FC{i+1:02d}")) for i, c in enumerate(candidates)]
    comp_key_to_color = {str(c.get("comp_key", "")): palette[i % len(palette)] for i, c in enumerate(candidates)}

    # MAIN lines
    main_lines = []
    for r in lines_gdf.itertuples(index=False):
        if getattr(r, "layer", "") != "MAIN":
            continue
        coords = _leaflet_coords_from_linestring(getattr(r, "geometry", None))
        if coords:
            main_lines.append(coords)

    comps_js = []
    for cand in candidates:
        comps_js.append(
            {
                "comp_id": str(cand.get("comp_id", "")),
                "comp_key": str(cand.get("comp_key", "")),
                "n_cust": int(cand.get("n_cust", 0) or 0),
                "add_poles": int(cand.get("add_poles", 0) or 0),
                "bridge_m": float(cand.get("bridge_m", 0.0) or 0.0),
                "main_pid": str(cand.get("main_pid", "")),
                "comp_pid": str(cand.get("comp_pid", "")),
            }
        )

    # Per-component lines
    comp_lines: Dict[str, Dict[str, List[List[List[float]]]]] = {}
    for r in lines_gdf.itertuples(index=False):
        layer = str(getattr(r, "layer", ""))
        if layer in ("", "MAIN"):
            continue
        comp_key = str(getattr(r, "comp_key", ""))
        role = str(getattr(r, "role", "FLOAT"))
        coords = _leaflet_coords_from_linestring(getattr(r, "geometry", None))
        if not coords:
            continue
        comp_lines.setdefault(comp_key, {}).setdefault(role, []).append(coords)

    # Points per comp
    comp_points: Dict[str, Dict[str, List[List[float]]]] = {}
    if pts_gdf is not None and not pts_gdf.empty:
        for r in pts_gdf.itertuples(index=False):
            comp_key = str(getattr(r, "comp_key", ""))
            role = str(getattr(r, "role", ""))
            g = getattr(r, "geometry", None)
            if g is None or g.is_empty:
                continue
            comp_points.setdefault(comp_key, {}).setdefault(role, []).append([float(g.y), float(g.x)])

    # Bounds: gather all points from MAIN+components
    all_latlng = []
    for seg in main_lines:
        all_latlng.extend(seg)
    for ck, roles in comp_lines.items():
        for role, segs in roles.items():
            for seg in segs:
                all_latlng.extend(seg)
    for ck, roles in comp_points.items():
        for role, pts in roles.items():
            all_latlng.extend(pts)

    if not all_latlng:
        all_latlng = [[0.0, 0.0]]

    lats = [p[0] for p in all_latlng]
    lons = [p[1] for p in all_latlng]
    minlat, maxlat = min(lats), max(lats)
    minlon, maxlon = min(lons), max(lons)

    # Dump to JSON
    main_lines_js = json.dumps(main_lines)
    comp_lines_js = json.dumps(comp_lines)
    comp_points_js = json.dumps(comp_points)
    comps_meta_js = json.dumps(comps_js)
    colors_js = json.dumps(comp_key_to_color)

    html = f"""<!doctype html>
<html>
<head>
  <meta charset="utf-8"/>
  <title>Floating Components Preview</title>
  <meta name="viewport" content="width=device-width, initial-scale=1.0"/>
  <link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css"/>
  <style>
    html, body {{ height: 100%; margin: 0; }}
    #map {{ height: 100%; width: 100%; }}
    .legendbox {{
      background: white; padding: 8px 10px; border-radius: 6px;
      box-shadow: 0 1px 4px rgba(0,0,0,0.3);
      font-family: sans-serif; font-size: 12px; line-height: 1.2;
    }}
  </style>
</head>
<body>
<div id="map"></div>
<script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
<script>
  const mainLines = {main_lines_js};
  const compLines = {comp_lines_js};
  const compPoints = {comp_points_js};
  const comps = {comps_meta_js};
  const colors = {colors_js};

  const map = L.map('map', {{ preferCanvas: true }});
  const bounds = L.latLngBounds(
    L.latLng({minlat}, {minlon}),
    L.latLng({maxlat}, {maxlon})
  );
  map.fitBounds(bounds.pad(0.1));

  L.tileLayer('https://{{s}}.tile.openstreetmap.org/{{z}}/{{x}}/{{y}}.png', {{
    maxZoom: 19,
    attribution: '&copy; OpenStreetMap contributors'
  }}).addTo(map);

  // MAIN network layer
  const mainLayer = L.layerGroup();
  for (const seg of mainLines) {{
    L.polyline(seg, {{ weight: 3, opacity: 0.7 }}).addTo(mainLayer);
  }}
  mainLayer.addTo(map);

  const overlays = {{"MAIN network": mainLayer}};

  // Each floating component gets its own layer
  for (const c of comps) {{
    const ck = c.comp_key;
    const col = colors[ck] || "#ff0000";
    const lyr = L.layerGroup();

    const floatSegs = (compLines[ck] && compLines[ck]["FLOAT"]) ? compLines[ck]["FLOAT"] : [];
    for (const seg of floatSegs) {{
      L.polyline(seg, {{ weight: 4, opacity: 0.9, color: col }}).addTo(lyr);
    }}

    const bridgeSegs = (compLines[ck] && compLines[ck]["BRIDGE"]) ? compLines[ck]["BRIDGE"] : [];
    for (const seg of bridgeSegs) {{
      L.polyline(seg, {{ weight: 3, opacity: 0.9, color: col, dashArray: "6 6" }}).addTo(lyr);
    }}

    const poles = (compPoints[ck] && compPoints[ck]["FLOAT_POLE"]) ? compPoints[ck]["FLOAT_POLE"] : [];
    for (const p of poles) {{
      L.circleMarker(p, {{ radius: 5, weight: 1, color: col, fillColor: col, fillOpacity: 0.85 }})
        .bindPopup(
          "<b>" + c.comp_id + "</b><br/>" +
          "Customers: " + c.n_cust + "<br/>" +
          "Extra poles: " + c.add_poles + "<br/>" +
          "Bridge: " + (c.bridge_m.toFixed ? c.bridge_m.toFixed(1) : c.bridge_m) + " m<br/>" +
          "From: " + c.main_pid + "<br/>To: " + c.comp_pid
        )
        .addTo(lyr);
    }}

    const newp = (compPoints[ck] && compPoints[ck]["NEW_POLE"]) ? compPoints[ck]["NEW_POLE"] : [];
    for (const p of newp) {{
      L.circleMarker(p, {{ radius: 4, weight: 2, color: "#000000", fillColor: "#ffffff", fillOpacity: 0.9 }})
        .bindPopup("Proposed new pole")
        .addTo(lyr);
    }}

    overlays[c.comp_id + " (cust=" + c.n_cust + ", +poles=" + c.add_poles + ")"] = lyr;
    lyr.addTo(map);
  }}

  L.control.layers(null, overlays, {{ collapsed: false }}).addTo(map);

  const legend = L.control({{position: 'bottomleft'}});
  legend.onAdd = function() {{
    const div = L.DomUtil.create('div', 'legendbox');
    div.innerHTML =
      "<b>Floating components</b><br/>" +
      "Colored lines = floating feeder lines<br/>" +
      "Dashed line = proposed connection<br/>" +
      "White markers = proposed new poles<br/><br/>" +
      "Use the layer list to toggle each component.";
    return div;
  }};
  legend.addTo(map);
</script>
</body>
</html>
"""
    with open(html_path, "w", encoding="utf-8") as f:
        f.write(html)

    ctx["floating_components_preview_html"] = os.path.abspath(html_path)
    return os.path.abspath(html_path)


def _apply_delete_component(
    poles: gpd.GeoDataFrame,
    net_rows_out: List[Dict[str, Any]],
    pole_xy: Dict[str, Point],
    comp: Set[str],
) -> Tuple[gpd.GeoDataFrame, List[Dict[str, Any]], Dict[str, Point]]:
    comp_ids = set([str(x).strip() for x in comp if str(x).strip()])
    if not comp_ids:
        return poles, net_rows_out, pole_xy

    poles2 = poles.loc[~poles["pole_id"].astype(str).isin(comp_ids)].copy()

    kept = []
    for r in net_rows_out:
        a = str(r.get("from_id", "")).strip()
        b = str(r.get("to_id", "")).strip()
        if a in comp_ids or b in comp_ids:
            continue
        kept.append(r)

    pole_xy2 = dict(pole_xy)
    for pid in comp_ids:
        pole_xy2.pop(pid, None)

    return poles2, kept, pole_xy2


def _apply_connect_component(
    poles: gpd.GeoDataFrame,
    net_rows_out: List[Dict[str, Any]],
    pole_xy: Dict[str, Point],
    existing_ids: Set[str],
    main_pid: str,
    comp_pid: str,
    intermediate_pts: List[Point],
    root_i: int,
    backbone_id: str,
) -> Tuple[gpd.GeoDataFrame, List[Dict[str, Any]], Dict[str, Point]]:
    mp = str(main_pid).strip()
    cp = str(comp_pid).strip()
    if not mp or not cp:
        return poles, net_rows_out, pole_xy
    if mp not in pole_xy or cp not in pole_xy:
        return poles, net_rows_out, pole_xy

    # Create new poles for intermediates
    new_pole_rows = []
    chain_ids: List[str] = [mp]

    for p in intermediate_pts:
        if not isinstance(p, Point) or not _is_finite_point(p):
            continue
        nid = _stable_new_pole_id(existing_ids, base="F")
        new_pole_rows.append(
            {
                "pole_id": nid,
                "ptype": "int",
                "ptype_eng": "int",
                "is_feeder": 1,
                "pole_role": "FEEDER",
                "src_cust": "",
                "geometry": Point(float(p.x), float(p.y)),
            }
        )
        pole_xy[nid] = Point(float(p.x), float(p.y))
        chain_ids.append(nid)

    chain_ids.append(cp)

    if new_pole_rows:
        poles = pd.concat([poles, gpd.GeoDataFrame(new_pole_rows, geometry="geometry", crs=poles.crs)], ignore_index=True)

    # Add feeder edges along the chain
    for a, b in zip(chain_ids[:-1], chain_ids[1:]):
        pa = pole_xy.get(a)
        pb = pole_xy.get(b)
        if pa is None or pb is None or (not _is_finite_point(pa)) or (not _is_finite_point(pb)):
            continue
        seg = LineString([(float(pa.x), float(pa.y)), (float(pb.x), float(pb.y))])
        net_rows_out.append(
            {
                "ln_type": "feeder",
                "ln_kind": "FEEDER",
                "is_trunk": 0,
                "backbone_id": str(backbone_id)[:16],
                "root_i": int(root_i),
                "from_id": str(a)[:10],
                "to_id": str(b)[:10],
                "cust_id": "",
                "geometry": seg,
            }
        )

    return poles, net_rows_out, pole_xy









def _resolve_stage6_root_pole_ids(ctx: Dict[str, Any], poles: gpd.GeoDataFrame) -> List[str]:
    """
    Resolve root pole ids for Stage6 connectivity reporting.

    Stage3 stores root geometries first; pole ids are resolved later.
    If we only read stage3_root_pole_ids at this point, roots may be empty and
    diagnostics incorrectly report roots=0 even on healthy runs.
    """
    if poles is None or poles.empty or "pole_id" not in poles.columns:
        return []

    poles2 = poles.copy()
    poles2["pole_id"] = poles2["pole_id"].astype(str).str.strip()
    pole_ids = poles2["pole_id"].tolist()
    pole_pts = [_as_point(g) for g in poles2.geometry.tolist()]
    idx_pack = _build_point_index(pole_pts)
    pole_id_set = set([p for p in pole_ids if p])

    # 1) Prefer already-resolved ids from later stages (or Stage3 if valid).
    for key in ("stage7_root_pole_ids", "stage6_root_pole_ids", "stage3_root_pole_ids"):
        roots = ctx.get(key)
        if isinstance(roots, list):
            out = sorted(
                list(
                    dict.fromkeys(
                        [str(x).strip() for x in roots if str(x).strip() and str(x).strip() in pole_id_set]
                    )
                )
            )
            if out:
                return out

    # 2) Resolve from Stage3 root point metadata.
    start_pts: List[Point] = []
    raw_pts = ctx.get("stage3_root_points")
    if isinstance(raw_pts, list):
        for rec in raw_pts:
            if not isinstance(rec, dict):
                continue
            try:
                x = float(rec.get("x"))
                y = float(rec.get("y"))
            except Exception:
                continue
            p = Point(x, y)
            if _is_finite_point(p):
                start_pts.append(p)

    # 3) Fallback to Stage3 start-point files.
    if not start_pts:
        for fn in ("start_pts.shp", "start_pt.shp"):
            pth = os.path.join(str(ctx.get("inter_dir", "") or ""), fn)
            if not pth or (not os.path.exists(pth)):
                continue
            try:
                g = gpd.read_file(pth)
                if g.empty:
                    continue
                epsg_target = int((ctx.get("parameters") or {}).get("crs_epsg", ctx.get("crs_epsg", 0) or 0) or 0)
                if epsg_target > 0:
                    g = U._reproject_to_epsg(g, epsg_target, ctx, f"stage6_root_resolve_{fn}")
                for gg in g.geometry.tolist():
                    p0 = _as_point(gg)
                    if _is_finite_point(p0):
                        start_pts.append(p0)
            except Exception:
                continue
            if start_pts:
                break

    if not start_pts:
        return []

    # 4) Snap each root point to nearest pole.
    out_ids: List[str] = []
    for sp in start_pts:
        i, d = _nearest_point_idx(sp, idx_pack, pole_pts)
        if int(i) < 0 or not math.isfinite(float(d)):
            continue
        pid = str(pole_ids[int(i)]).strip()
        if pid:
            out_ids.append(pid)

    return sorted(list(dict.fromkeys(out_ids)))


def _rpcst_iter_lines(geom: Any) -> List[LineString]:
    out: List[LineString] = []
    if geom is None:
        return out
    try:
        gt = str(getattr(geom, "geom_type", "")).lower()
    except Exception:
        return out
    if gt == "linestring":
        if not geom.is_empty:
            out.append(geom)
        return out
    if gt == "multilinestring":
        for g in getattr(geom, "geoms", []):
            if isinstance(g, LineString) and (not g.is_empty):
                out.append(g)
        return out
    if hasattr(geom, "geoms"):
        for g in getattr(geom, "geoms", []):
            out.extend(_rpcst_iter_lines(g))
    return out


def _rpcst_point_key(p: Point, tol_m: float = 0.05) -> Tuple[int, int]:
    t = max(1e-6, float(tol_m))
    return (int(round(float(p.x) / t)), int(round(float(p.y) / t)))


def _rpcst_collect_forbidden_zones(ctx: Dict[str, Any], epsg: int) -> Any:
    p = str(
        ctx.get("no_go_zones_shp")
        or ctx.get("no_go_shp")
        or ctx.get("exclusion_shp")
        or ""
    ).strip()
    if not p or (not os.path.exists(p)):
        return None
    try:
        g = gpd.read_file(p)
        if g.empty:
            return None
        if g.crs is None or g.crs.to_epsg() != epsg:
            g = U._reproject_to_epsg(g, epsg, ctx, "rpcst_no_go")
        allow_review_required = bool(int(ctx.get("allow_review_required_routes", 0) or 0))
        if "routing_permission" in g.columns:
            gp = g.copy()
            gp["_perm"] = gp["routing_permission"].fillna("forbidden").astype(str).str.strip().str.lower()
            gp = gp[
                gp["_perm"].isin({"forbidden"})
                | ((gp["_perm"] == "review_required") & (not allow_review_required))
            ].copy()
            geoms = [x for x in gp.geometry.tolist() if x is not None and (not x.is_empty)]
        else:
            geoms = [x for x in g.geometry.tolist() if x is not None and (not x.is_empty)]
        if not geoms:
            return None
        return unary_union(geoms)
    except Exception:
        return None


def _rpcst_line_crosses_forbidden(line: LineString, forbidden_union: Any) -> bool:
    if line is None or line.is_empty or forbidden_union is None:
        return False
    try:
        return bool(line.crosses(forbidden_union) or line.within(forbidden_union) or line.intersects(forbidden_union))
    except Exception:
        return False


def _rpcst_build_trunk_roots(
    ctx: Dict[str, Any],
    poles: gpd.GeoDataFrame,
    trunk_rows: List[Dict[str, Any]],
    pole_spac: float,
    service_range_m: float,
    geometry_tolerance_m: float,
    allowed_trunk_pole_ids: Optional[Set[str]] = None,
) -> Dict[str, Dict[str, Any]]:
    """
    Build feeder construction roots from existing Stage 5 trunk poles only.

    Stage 5 is the only stage that places poles along the trunk at regular
    intervals. Stage 6 may add feeder poles away from the trunk, but it must
    not introduce virtual or physical tap points along the trunk between those
    existing poles.
    """
    roots: Dict[str, Dict[str, Any]] = {}
    _ = (ctx, trunk_rows, pole_spac, service_range_m, geometry_tolerance_m)

    trunk_pole_ids = {str(x).strip() for x in (allowed_trunk_pole_ids or set()) if str(x).strip()}

    # Existing trunk poles only. If allowed_trunk_pole_ids is provided, it is
    # derived from actual Stage 5 TRUNK edge endpoints and is the source of
    # truth for which existing poles are valid feeder starts.
    try:
        for pid, role, g in zip(
            poles["pole_id"].astype(str).tolist(),
            poles["pole_role"].astype(str).tolist(),
            poles.geometry.tolist(),
        ):
            pid = str(pid).strip()
            if not pid:
                continue
            role_is_trunk = str(role).strip().upper() == "TRUNK"
            graph_is_trunk = bool(trunk_pole_ids and pid in trunk_pole_ids)
            if not (role_is_trunk or graph_is_trunk):
                continue
            if allowed_trunk_pole_ids is not None and pid not in trunk_pole_ids:
                continue
            p = _as_point(g)
            if not _is_finite_point(p):
                continue
            rid = f"R_{pid}"
            roots[rid] = {
                "node_id": rid,
                "pt": Point(float(p.x), float(p.y)),
                "node_type": "trunk_root",
                "is_root": True,
                "is_tap_allowed": True,
                "is_construction_root": True,
            }
    except Exception:
        pass

    return roots


def _rpcst_add_midspan_trunk_tap_roots(
    *,
    ctx: Dict[str, Any],
    root_nodes: Dict[str, Dict[str, Any]],
    trunk_rows: List[Dict[str, Any]],
    pole_spac: float,
    geometry_tolerance_m: float,
) -> Dict[str, Any]:
    params = ctx.get("parameters", {}) if isinstance(ctx.get("parameters", {}), dict) else {}

    def _cfg(name: str, default: Any) -> Any:
        if name in params:
            return params.get(name)
        return ctx.get(name, default)

    enabled = bool(_as_bool_flag(_cfg("rpcst_allow_midspan_trunk_taps", True), True))
    report = {
        "enabled": bool(enabled),
        "created": 0,
        "spacing_m": 0.0,
        "min_separation_m": 0.0,
    }
    if (not enabled) or (not trunk_rows):
        return report

    spacing_m = float(_cfg("rpcst_midspan_trunk_tap_spacing_m", max(5.0, float(pole_spac) / 2.0)) or max(5.0, float(pole_spac) / 2.0))
    spacing_m = max(2.0, float(spacing_m))
    min_sep_m = float(_cfg("rpcst_midspan_trunk_tap_min_separation_m", max(2.0, min(10.0, 0.25 * float(pole_spac)))) or max(2.0, min(10.0, 0.25 * float(pole_spac))))
    min_sep_m = max(float(geometry_tolerance_m), float(min_sep_m))
    report["spacing_m"] = float(spacing_m)
    report["min_separation_m"] = float(min_sep_m)

    existing_pts: List[Point] = []
    for rec in root_nodes.values():
        p = _as_point(rec.get("pt"))
        if _is_finite_point(p):
            existing_pts.append(p)

    created = 0
    for row_i, rr in enumerate(trunk_rows):
        geom = rr.get("geometry")
        if not isinstance(geom, LineString) or geom.is_empty:
            continue
        try:
            length_m = float(geom.length)
        except Exception:
            length_m = 0.0
        if length_m <= max(2.0 * min_sep_m, spacing_m):
            continue

        d = spacing_m
        while d < length_m - min_sep_m:
            try:
                p = geom.interpolate(float(d))
            except Exception:
                d += spacing_m
                continue
            if not _is_finite_point(p):
                d += spacing_m
                continue
            too_close = False
            for ep in existing_pts:
                try:
                    if float(p.distance(ep)) < min_sep_m - 1e-9:
                        too_close = True
                        break
                except Exception:
                    continue
            if too_close:
                d += spacing_m
                continue

            created += 1
            rid = f"R_TAP_{created:06d}"
            root_nodes[rid] = {
                "node_id": rid,
                "pt": Point(float(p.x), float(p.y)),
                "node_type": "trunk_tap_candidate",
                "is_root": True,
                "is_tap_allowed": True,
                "is_construction_root": True,
                "is_virtual_trunk_tap": True,
                "trunk_from_id": str(rr.get("from_id", "")),
                "trunk_to_id": str(rr.get("to_id", "")),
                "trunk_row_index": int(row_i),
                "trunk_offset_m": float(d),
            }
            existing_pts.append(Point(float(p.x), float(p.y)))
            d += spacing_m

    report["created"] = int(created)
    return report


def _rpcst_build_road_graph(
    ctx: Dict[str, Any],
    epsg: int,
    routing_mode: str,
    candidate_spacing_m: float,
    max_graph_edge_length_m: float,
    geometry_tolerance_m: float,
    forbidden_union: Any,
) -> Tuple[Dict[str, Dict[str, Any]], List[Dict[str, Any]], Any]:
    node_map: Dict[str, Dict[str, Any]] = {}
    edge_rows: List[Dict[str, Any]] = []
    roads_union = None

    if routing_mode not in {"road_only", "hybrid"}:
        return node_map, edge_rows, roads_union

    roads_shp = str(ctx.get("roads_shp") or "").strip()
    if not roads_shp or (not os.path.exists(roads_shp)):
        if routing_mode == "road_only":
            raise FileNotFoundError("RPCST-C road_only mode requires roads_shp.")
        return node_map, edge_rows, roads_union

    roads = gpd.read_file(roads_shp)
    if roads.empty:
        if routing_mode == "road_only":
            raise ValueError("RPCST-C road_only mode: roads layer is empty.")
        return node_map, edge_rows, roads_union
    if roads.crs is None or roads.crs.to_epsg() != epsg:
        roads = U._reproject_to_epsg(roads, epsg, ctx, "rpcst_roads")

    def _as_bool(v: Any, default: bool = True) -> bool:
        if v is None:
            return bool(default)
        if isinstance(v, bool):
            return bool(v)
        s = str(v).strip().lower()
        if s in {"1", "true", "yes", "y", "on"}:
            return True
        if s in {"0", "false", "no", "n", "off"}:
            return False
        try:
            return bool(int(float(v)))
        except Exception:
            return bool(default)

    src_records: List[Dict[str, Any]] = []
    for rr in roads.itertuples(index=False):
        g = getattr(rr, "geometry", None)
        road_id = str(getattr(rr, "road_id", "") or getattr(rr, "id", "") or "").strip()
        road_class = str(getattr(rr, "road_class", "") or "road").strip().lower() or "road"
        surface_type = str(getattr(rr, "surface_type", "") or "").strip().lower()
        is_buildable = _as_bool(getattr(rr, "is_buildable", True), default=True)
        try:
            cm = float(getattr(rr, "cost_multiplier", 1.0) or 1.0)
        except Exception:
            cm = 1.0
        cm = max(0.01, cm)
        for ln in _rpcst_iter_lines(g):
            src_records.append(
                {
                    "geometry": ln,
                    "road_id": road_id,
                    "road_class": road_class,
                    "surface_type": surface_type,
                    "is_buildable": bool(is_buildable),
                    "cost_multiplier": float(cm),
                }
            )

    buildable_lines = [r["geometry"] for r in src_records if bool(r.get("is_buildable", True))]
    if not buildable_lines:
        if routing_mode == "road_only":
            raise ValueError("RPCST-C road_only mode: no buildable road segments found.")
        return node_map, edge_rows, roads_union

    # Split at true intersections via unary union noding.
    try:
        noded = unary_union(buildable_lines)
        noded_lines = _rpcst_iter_lines(noded)
        work_lines = noded_lines if noded_lines else buildable_lines
    except Exception:
        work_lines = buildable_lines

    roads_union = unary_union(buildable_lines) if buildable_lines else None
    k_to_id: Dict[Tuple[int, int], str] = {}

    def _add_node(p: Point, ntype: str) -> str:
        k = _rpcst_point_key(p, geometry_tolerance_m)
        ex = k_to_id.get(k)
        if ex is not None:
            return ex
        nid = f"N_ROAD_{len(k_to_id)+1:07d}"
        k_to_id[k] = nid
        node_map[nid] = {
            "node_id": nid,
            "pt": Point(float(p.x), float(p.y)),
            "node_type": str(ntype),
            "is_root": False,
            "is_tap_allowed": True,
        }
        return nid

    def _attrs_for_segment(seg: LineString) -> Dict[str, Any]:
        best = None
        best_key = None
        for r in src_records:
            rg = r.get("geometry")
            if rg is None:
                continue
            try:
                d = float(seg.distance(rg))
            except Exception:
                continue
            if not math.isfinite(d):
                continue
            # Prefer direct intersection/overlap; fall back to nearest with tolerance.
            try:
                inter = bool(seg.intersects(rg))
            except Exception:
                inter = False
            key = (0 if inter else 1, d, str(r.get("road_id", "")))
            if best_key is None or key < best_key:
                best_key = key
                best = r
        if best is None:
            return {
                "road_id": "",
                "road_class": "road",
                "surface_type": "",
                "is_buildable": True,
                "cost_multiplier": 1.0,
            }
        return dict(best)

    max_seg = max(float(candidate_spacing_m), float(max_graph_edge_length_m))
    max_seg = max(max_seg, 1.0)

    for ln in work_lines:
        if ln is None or ln.is_empty:
            continue
        try:
            coords = list(ln.coords)
        except Exception:
            continue
        if len(coords) < 2:
            continue

        pts: List[Point] = []
        for xy in coords:
            p = Point(float(xy[0]), float(xy[1]))
            if _is_finite_point(p):
                pts.append(p)
        if len(pts) < 2:
            continue

        densified: List[Point] = [pts[0]]
        for a, b in zip(pts[:-1], pts[1:]):
            seg = LineString([(float(a.x), float(a.y)), (float(b.x), float(b.y))])
            try:
                L = float(seg.length)
            except Exception:
                L = 0.0
            if L <= 0.0:
                continue
            n_split = int(max(1, math.ceil(L / max_seg)))
            for i in range(1, n_split + 1):
                t = float(i) / float(n_split)
                p = Point(float(a.x + (b.x - a.x) * t), float(a.y + (b.y - a.y) * t))
                densified.append(p)

        for pa, pb in zip(densified[:-1], densified[1:]):
            if not (_is_finite_point(pa) and _is_finite_point(pb)):
                continue
            seg = LineString([(float(pa.x), float(pa.y)), (float(pb.x), float(pb.y))])
            try:
                L = float(seg.length)
            except Exception:
                L = 0.0
            if L <= 0.0:
                continue
            if forbidden_union is not None and _rpcst_line_crosses_forbidden(seg, forbidden_union):
                continue

            attrs = _attrs_for_segment(seg)
            if not bool(attrs.get("is_buildable", True)):
                continue
            cm = max(0.01, float(attrs.get("cost_multiplier", 1.0) or 1.0))

            a_id = _add_node(pa, "road_vertex")
            b_id = _add_node(pb, "road_vertex")
            edge_rows.append(
                {
                    "edge_id": f"E_ROAD_{len(edge_rows)+1:08d}",
                    "u": str(a_id),
                    "v": str(b_id),
                    "geometry": seg,
                    "length_m": float(L),
                    "route_class": str(attrs.get("road_class", "road") or "road"),
                    "route_multiplier": float(cm),
                    "cost_multiplier": float(cm),
                    "surface_type": str(attrs.get("surface_type", "") or ""),
                    "road_id": str(attrs.get("road_id", "") or ""),
                    "is_offroad": False,
                }
            )

    return node_map, edge_rows, roads_union


def _rpcst_attach_roots_to_graph(
    root_nodes: Dict[str, Dict[str, Any]],
    node_map: Dict[str, Dict[str, Any]],
    edge_rows: List[Dict[str, Any]],
    roads_union: Any,
    routing_mode: str,
    forbidden_union: Any,
    geometry_tolerance_m: float,
) -> None:
    if not root_nodes:
        return

    # Ensure roots exist in node map.
    for rid, rr in root_nodes.items():
        node_map[rid] = {
            "node_id": rid,
            "pt": Point(float(rr["pt"].x), float(rr["pt"].y)),
            "node_type": str(rr.get("node_type", "trunk_root")),
            "is_root": bool(rr.get("is_root", False)),
            "is_tap_allowed": bool(rr.get("is_tap_allowed", False)),
            "is_construction_root": bool(rr.get("is_construction_root", False)),
        }

    if not edge_rows:
        return

    road_nodes = [(nid, rec["pt"]) for nid, rec in node_map.items() if not bool(rec.get("is_root", False))]
    if not road_nodes:
        return

    road_pts = [p for _id, p in road_nodes]
    idx = _build_point_index(road_pts)

    for rid, rr in root_nodes.items():
        rp = rr["pt"]
        ni, d = _nearest_point_idx(rp, idx, road_pts)
        if int(ni) < 0 or (not math.isfinite(float(d))):
            continue
        nid = str(road_nodes[int(ni)][0])
        np = road_nodes[int(ni)][1]
        seg = LineString([(float(rp.x), float(rp.y)), (float(np.x), float(np.y))])
        if forbidden_union is not None and _rpcst_line_crosses_forbidden(seg, forbidden_union):
            continue
        if routing_mode == "road_only":
            # allow small projection connectors in road_only so roots can join road graph.
            if roads_union is None:
                continue
            try:
                if float(seg.distance(roads_union)) > max(1.0, 2.0 * geometry_tolerance_m):
                    continue
            except Exception:
                continue
        edge_rows.append(
            {
                "edge_id": f"E_ROOT_{len(edge_rows)+1:08d}",
                "u": str(rid),
                "v": str(nid),
                "geometry": seg,
                "length_m": float(seg.length),
                "route_class": "root_connector",
                "route_multiplier": 1.0,
                "cost_multiplier": 1.0,
                "is_offroad": bool(routing_mode != "road_only"),
            }
        )


def _rpcst_add_hybrid_offroad_connectors(
    customers: gpd.GeoDataFrame,
    node_map: Dict[str, Dict[str, Any]],
    edge_rows: List[Dict[str, Any]],
    service_range_m: float,
    k_nearest: int,
    offroad_multiplier: float,
    forbidden_union: Any,
) -> None:
    if customers is None or customers.empty:
        return
    if not node_map:
        return
    k_nearest = max(1, int(k_nearest))
    offroad_multiplier = max(1.0, float(offroad_multiplier))

    cand_pts: List[Point] = []
    for g in customers.geometry.tolist():
        p = _as_point(g)
        if _is_finite_point(p):
            cand_pts.append(p)
    if not cand_pts:
        return

    # Deterministic spatial thinning.
    spacing = max(5.0, float(service_range_m) / 2.0)
    bins: Dict[Tuple[int, int], List[Point]] = {}
    for p in cand_pts:
        k = (int(round(float(p.x) / spacing)), int(round(float(p.y) / spacing)))
        bins.setdefault(k, []).append(p)
    connector_pts: List[Point] = []
    for k in sorted(bins.keys()):
        pts = bins[k]
        if not pts:
            continue
        cx = sum(float(pp.x) for pp in pts) / float(len(pts))
        cy = sum(float(pp.y) for pp in pts) / float(len(pts))
        connector_pts.append(Point(float(cx), float(cy)))

    graph_nodes = sorted([(nid, rec["pt"]) for nid, rec in node_map.items()], key=lambda t: str(t[0]))
    gpts = [p for _id, p in graph_nodes]
    idx = _build_point_index(gpts)

    for cp in connector_pts:
        cnid = f"N_OFF_{len(node_map)+1:07d}"
        node_map[cnid] = {
            "node_id": cnid,
            "pt": Point(float(cp.x), float(cp.y)),
            "node_type": "steiner_node",
            "is_root": False,
            "is_tap_allowed": True,
        }
        dlist: List[Tuple[float, str, Point]] = []
        for i, (nid, np) in enumerate(graph_nodes):
            try:
                d = float(cp.distance(np))
            except Exception:
                d = float("inf")
            if math.isfinite(d):
                dlist.append((float(d), str(nid), np))
        dlist.sort(key=lambda t: (float(t[0]), str(t[1])))
        for d, nid, np in dlist[:k_nearest]:
            seg = LineString([(float(cp.x), float(cp.y)), (float(np.x), float(np.y))])
            if forbidden_union is not None and _rpcst_line_crosses_forbidden(seg, forbidden_union):
                continue
            edge_rows.append(
                {
                    "edge_id": f"E_OFF_{len(edge_rows)+1:08d}",
                    "u": str(cnid),
                    "v": str(nid),
                    "geometry": seg,
                    "length_m": float(seg.length),
                    "route_class": "offroad",
                    "route_multiplier": float(offroad_multiplier),
                    "cost_multiplier": float(offroad_multiplier),
                    "is_offroad": True,
                }
            )


def _rpcst_build_graph_nx(
    node_map: Dict[str, Dict[str, Any]],
    edge_rows: List[Dict[str, Any]],
    base_feeder_cost_per_m: float,
    cost_road_crossing: float,
    forbidden_union: Any,
    road_primary_corridor: Any = None,
    road_outer_corridor: Any = None,
    road_outside_forbidden: bool = False,
    rejection_stats: Optional[Dict[str, int]] = None,
) -> nx.Graph:
    G = nx.Graph()
    for nid, rec in sorted(node_map.items(), key=lambda t: str(t[0])):
        p = rec.get("pt")
        if _is_finite_point(p):
            G.add_node(str(nid), **rec)
    for er in edge_rows:
        u = str(er.get("u", "")).strip()
        v = str(er.get("v", "")).strip()
        g = er.get("geometry")
        if (not u) or (not v) or u == v:
            continue
        if u not in G or v not in G:
            continue
        if not isinstance(g, LineString) or g.is_empty:
            continue
        if forbidden_union is not None and _rpcst_line_crosses_forbidden(g, forbidden_union):
            _bump_counter(rejection_stats, "crosses_forbidden_zone")
            continue
        if bool(road_outside_forbidden):
            rstate = _segment_corridor_state(g, road_primary_corridor, road_outer_corridor)
            if rstate == "OUTSIDE":
                _bump_counter(rejection_stats, "outside_road_corridor")
                continue
        L = float(er.get("length_m", float(g.length)) or 0.0)
        if L <= 0.0:
            continue
        mult = float(er.get("cost_multiplier", er.get("route_multiplier", 1.0)) or 1.0)
        edge_cost = float(base_feeder_cost_per_m) * float(L) * max(0.0, mult)
        G.add_edge(
            u,
            v,
            edge_id=str(er.get("edge_id", f"E_{u}_{v}")),
            geometry=g,
            length_m=float(L),
            route_class=str(er.get("route_class", "road")),
            route_multiplier=float(mult),
            edge_cost=float(edge_cost),
            crossing_cost=float(cost_road_crossing if str(er.get("route_class", "")).lower() == "road_crossing" else 0.0),
        )
    return G


def _rpcst_customer_table(cust: gpd.GeoDataFrame) -> pd.DataFrame:
    c = _normalize_point_family_gdf(cust, label="RPCST-C: customer geometry")
    if "cust_id" not in c.columns:
        raise ValueError("RPCST-C: customer layer must include cust_id.")

    c["customer_id"] = c["cust_id"].astype(str).str.strip()
    if c["customer_id"].eq("").any():
        raise ValueError("RPCST-C: customer_id cannot be blank.")
    dup_mask = c["customer_id"].duplicated(keep=False)
    if bool(dup_mask.any()):
        dup_ids = sorted(set(c.loc[dup_mask, "customer_id"].astype(str).tolist()))
        raise ValueError(f"RPCST-C: duplicate customer_id values are not allowed (examples: {dup_ids[:10]}).")

    if "geometry" not in c.columns:
        raise ValueError("RPCST-C: customer geometry is missing.")
    if c.geometry.isna().any():
        raise ValueError("RPCST-C: customer geometry cannot be null.")

    if "connection_allowed" not in c.columns:
        c["connection_allowed"] = True
    if "must_serve" not in c.columns:
        c["must_serve"] = False
    if "priority_class" not in c.columns:
        c["priority_class"] = "normal"
    if "customer_type" not in c.columns:
        c["customer_type"] = "household"
    if "monthly_kwh_estimate" not in c.columns:
        c["monthly_kwh_estimate"] = 0.0
    if "average_kw" not in c.columns:
        c["average_kw"] = 0.0
    if "peak_kw" not in c.columns:
        c["peak_kw"] = 0.5
    if "customer_value_weight" not in c.columns:
        c["customer_value_weight"] = CV.DEFAULT_WEIGHT

    c["connection_allowed"] = c["connection_allowed"].fillna(True).astype(bool)
    c["must_serve"] = c["must_serve"].fillna(False).astype(bool)
    c["priority_class"] = c["priority_class"].fillna("normal").astype(str).str.strip().str.lower()
    c["customer_type"] = c["customer_type"].fillna("household").astype(str).str.strip().str.lower()
    c["monthly_kwh_estimate"] = pd.to_numeric(c["monthly_kwh_estimate"], errors="coerce").fillna(0.0).astype(float)
    c["average_kw"] = pd.to_numeric(c["average_kw"], errors="coerce").fillna(0.0).astype(float)
    c["peak_kw"] = pd.to_numeric(c["peak_kw"], errors="coerce").fillna(0.5).astype(float)
    if CV.FIELD_WEIGHT_ALIAS in c.columns:
        c["customer_value_weight"] = pd.to_numeric(c[CV.FIELD_WEIGHT_ALIAS], errors="coerce")
    elif CV.FIELD_WEIGHT in c.columns:
        c["customer_value_weight"] = pd.to_numeric(c[CV.FIELD_WEIGHT], errors="coerce")
    else:
        c["customer_value_weight"] = pd.to_numeric(c["customer_value_weight"], errors="coerce")

    if CV.FIELD_BAND_ALIAS in c.columns:
        cv_band_series = c[CV.FIELD_BAND_ALIAS]
    elif CV.FIELD_BAND in c.columns:
        cv_band_series = c[CV.FIELD_BAND]
    else:
        cv_band_series = None

    fallback_weights: List[float] = []
    if cv_band_series is not None:
        for raw_band in cv_band_series.tolist():
            fallback_weights.append(float(CV.band_weight(raw_band)))
    else:
        fallback_weights = [float(CV.DEFAULT_WEIGHT)] * int(len(c))

    weights = c["customer_value_weight"].tolist()
    resolved_weights: List[float] = []
    for idx, raw_weight in enumerate(weights):
        try:
            val = float(raw_weight)
        except Exception:
            val = float("nan")
        if not math.isfinite(val) or val <= 0.0:
            val = float(fallback_weights[idx])
        if not math.isfinite(val) or val <= 0.0:
            val = float(CV.DEFAULT_WEIGHT)
        resolved_weights.append(float(val))
    c["customer_value_weight"] = resolved_weights
    if bool((c["peak_kw"] < 0).any()):
        raise ValueError("RPCST-C: peak_kw cannot be negative.")

    return c.reset_index(drop=True)


def _rpcst_customer_priority_sort_key(row: Any) -> Tuple[int, float, str]:
    must_serve = 0 if bool(getattr(row, "must_serve", False)) else 1
    weight = _safe_float(getattr(row, "customer_value_weight", CV.DEFAULT_WEIGHT), CV.DEFAULT_WEIGHT)
    if weight <= 0.0:
        weight = float(CV.DEFAULT_WEIGHT)
    customer_id = str(getattr(row, "customer_id", "")).strip()
    return (must_serve, -float(weight), customer_id)


def _rpcst_customer_prize(
    row: pd.Series,
    base_customer_prize: float,
    prize_per_peak_kw: float,
    prize_per_monthly_kwh: float,
    priority_bonus_map: Dict[str, float],
    must_serve_prize: float,
) -> float:
    pr = float(base_customer_prize) + float(row.get("peak_kw", 0.0) or 0.0) * float(prize_per_peak_kw)
    pr += float(row.get("monthly_kwh_estimate", 0.0) or 0.0) * float(prize_per_monthly_kwh)
    pr += float(priority_bonus_map.get(str(row.get("priority_class", "normal")).strip().lower(), 0.0))
    value_weight = _safe_float(row.get("customer_value_weight", CV.DEFAULT_WEIGHT), CV.DEFAULT_WEIGHT)
    if value_weight <= 0.0:
        value_weight = float(CV.DEFAULT_WEIGHT)
    pr *= float(value_weight)
    if bool(row.get("must_serve", False)):
        pr = max(pr, float(must_serve_prize))
    return float(max(0.0, pr))


def _rpcst_build_service_candidates(
    cust_tbl: pd.DataFrame,
    node_map: Dict[str, Dict[str, Any]],
    service_range_m: float,
    geometry_tolerance_m: float,
    cost_service_per_m: float,
    cost_tap_connection: float,
    forbidden_union: Any,
) -> Tuple[Dict[str, List[Dict[str, Any]]], Dict[str, List[str]]]:
    """
    Returns:
      cust_to_taps[cid] = list of tap candidates {tap_node_id, service_len_m, service_cost}
      tap_to_customers[tap] = list of cids candidate-served by this tap
    """
    node_items = sorted(
        [
            (str(nid), rec)
            for nid, rec in node_map.items()
            if bool(rec.get("is_tap_allowed", True)) and _is_finite_point(rec.get("pt"))
        ],
        key=lambda t: str(t[0]),
    )
    node_pts = [rec["pt"] for _nid, rec in node_items]
    idx = _build_point_index(node_pts)

    cust_to_taps: Dict[str, List[Dict[str, Any]]] = {}
    tap_to_customers: Dict[str, List[str]] = {}
    thr = float(service_range_m) + max(0.0, float(geometry_tolerance_m))
    for rr in cust_tbl.itertuples(index=False):
        cid = str(getattr(rr, "customer_id", "")).strip()
        cp = _as_point(getattr(rr, "geometry", None))
        allowed = bool(getattr(rr, "connection_allowed", True))
        cust_to_taps[cid] = []
        if (not cid) or (not allowed) or (not _is_finite_point(cp)):
            continue

        # coarse shortlist by nearest-k then exact filter.
        dlist: List[Tuple[float, str, Point]] = []
        for nid, rec in node_items:
            np = rec["pt"]
            try:
                d = float(cp.distance(np))
            except Exception:
                d = float("inf")
            if math.isfinite(d) and d <= thr + 5.0:
                dlist.append((d, str(nid), np))
        dlist.sort(key=lambda t: (float(t[0]), str(t[1])))
        for d, nid, np in dlist:
            if d > thr + 1e-9:
                continue
            seg = LineString([(float(np.x), float(np.y)), (float(cp.x), float(cp.y))])
            if forbidden_union is not None and _rpcst_line_crosses_forbidden(seg, forbidden_union):
                continue
            scost = float(d) * float(cost_service_per_m) + float(cost_tap_connection)
            cand = {
                "tap_node_id": str(nid),
                "service_len_m": float(d),
                "service_cost": float(scost),
                "service_geometry": seg,
            }
            cust_to_taps[cid].append(cand)
            tap_to_customers.setdefault(str(nid), []).append(str(cid))
    return cust_to_taps, tap_to_customers


def _intersection_points_allowed(
    inter: Any,
    allowed_touch_points: List[Point],
    tolerance_m: float,
) -> bool:
    if inter is None or getattr(inter, "is_empty", True):
        return True
    tol = max(0.01, float(tolerance_m))
    stack: List[Any] = [inter]
    points: List[Point] = []
    while stack:
        gg = stack.pop()
        if gg is None or getattr(gg, "is_empty", True):
            continue
        gtype = str(getattr(gg, "geom_type", "")).strip()
        if gtype == "Point":
            pt = _as_point(gg)
            if _is_finite_point(pt):
                points.append(pt)
            continue
        if gtype in {"MultiPoint", "GeometryCollection"}:
            try:
                stack.extend(list(gg.geoms))
            except Exception:
                return False
            continue
        return False
    if not points:
        return False
    for pt in points:
        ok = any(_is_finite_point(ap) and float(pt.distance(ap)) <= tol + 1e-9 for ap in allowed_touch_points)
        if not ok:
            return False
    return True


def _intersection_overlap_touches_allowed_point(
    inter: Any,
    allowed_touch_points: List[Point],
    tolerance_m: float,
) -> bool:
    if inter is None or getattr(inter, "is_empty", True):
        return False
    tol = max(0.01, float(tolerance_m))
    stack: List[Any] = [inter]
    found_linear = False
    while stack:
        gg = stack.pop()
        if gg is None or getattr(gg, "is_empty", True):
            continue
        gtype = str(getattr(gg, "geom_type", "")).strip()
        if gtype in {"LineString", "LinearRing"}:
            found_linear = True
            try:
                coords = list(gg.coords)
            except Exception:
                return False
            if len(coords) < 2:
                return False
            endpoints = [
                Point(float(coords[0][0]), float(coords[0][1])),
                Point(float(coords[-1][0]), float(coords[-1][1])),
            ]
            ok = any(
                _is_finite_point(ap) and _is_finite_point(ep) and float(ep.distance(ap)) <= tol + 1e-9
                for ap in allowed_touch_points
                for ep in endpoints
            )
            if not ok:
                return False
            continue
        if gtype in {"MultiLineString", "GeometryCollection"}:
            try:
                stack.extend(list(gg.geoms))
            except Exception:
                return False
            continue
        if gtype in {"Point", "MultiPoint"}:
            if not _intersection_points_allowed(gg, allowed_touch_points, tol):
                return False
            continue
        return False
    return bool(found_linear)


def _line_conflicts_except_at_points(
    line: LineString,
    other: LineString,
    allowed_touch_points: List[Point],
    tolerance_m: float,
    allow_tap_aligned_overlap: bool = False,
) -> bool:
    if line is None or line.is_empty or other is None or other.is_empty:
        return False
    try:
        inter = line.intersection(other)
    except Exception:
        return False
    if inter is None or inter.is_empty:
        return False
    if _intersection_points_allowed(inter, allowed_touch_points, tolerance_m):
        return False
    if allow_tap_aligned_overlap and _intersection_overlap_touches_allowed_point(inter, allowed_touch_points, tolerance_m):
        return False
    return True


def _density_spine_service_drop_conflicts(
    service_geom: LineString,
    tap_pt: Point,
    network_segments: List[LineString],
    accepted_service_geometries: List[LineString],
    geometry_tolerance_m: float,
) -> bool:
    allowed_touch_points = [tap_pt] if _is_finite_point(tap_pt) else []
    for geom in network_segments:
        if _line_conflicts_except_at_points(
            service_geom,
            geom,
            allowed_touch_points,
            geometry_tolerance_m,
            allow_tap_aligned_overlap=True,
        ):
            return True
    for geom in accepted_service_geometries:
        if _line_conflicts_except_at_points(service_geom, geom, allowed_touch_points, geometry_tolerance_m):
            return True
    return False


def _rpcst_assign_trunk_served(
    cust_tbl: pd.DataFrame,
    cust_to_taps: Dict[str, List[Dict[str, Any]]],
    root_node_ids: Set[str],
    max_customers_per_tap: int = 0,
) -> Tuple[Dict[str, Dict[str, Any]], Set[str]]:
    assignments: Dict[str, Dict[str, Any]] = {}
    served_by_trunk: Set[str] = set()
    cap = int(max_customers_per_tap or 0)
    if cap < 0:
        cap = 0
    tap_load: Dict[str, int] = {}
    rows = list(cust_tbl.itertuples(index=False))
    rows.sort(key=_rpcst_customer_priority_sort_key)
    for rr in rows:
        cid = str(getattr(rr, "customer_id", "")).strip()
        if not cid:
            continue
        cands = [c for c in cust_to_taps.get(cid, []) if str(c.get("tap_node_id", "")) in root_node_ids]
        if not cands:
            continue
        cands.sort(key=lambda x: (float(x.get("service_cost", 1e18)), float(x.get("service_len_m", 1e18)), str(x.get("tap_node_id", ""))))
        best = None
        for cand in cands:
            tap = str(cand.get("tap_node_id", "")).strip()
            if not tap:
                continue
            if cap > 0 and int(tap_load.get(tap, 0)) >= cap:
                continue
            best = cand
            break
        if best is None:
            continue
        tap = str(best.get("tap_node_id", "")).strip()
        if tap:
            tap_load[tap] = int(tap_load.get(tap, 0)) + 1
        assignments[cid] = {
            "customer_id": cid,
            "served": True,
            "state": "SERVED_BY_TRUNK",
            "tap_node_id": tap,
            "service_len_m": float(best["service_len_m"]),
            "service_cost": float(best["service_cost"]),
            "service_geometry": best["service_geometry"],
        }
        served_by_trunk.add(cid)
    return assignments, served_by_trunk


def _rpcst_path_touches_selected_more_than_once(path: List[str], selected_nodes: Set[str]) -> bool:
    n = 0
    for i, nid in enumerate(path):
        if nid in selected_nodes:
            n += 1
            if i > 0:
                return True
            if n > 1:
                return True
    return False


def _rpcst_turn_deflection(prev_pt: Point, cur_pt: Point, nxt_pt: Point) -> float:
    try:
        b1 = _bearing_deg(prev_pt, cur_pt)
        b2 = _bearing_deg(cur_pt, nxt_pt)
        d = _angle_between_bearings(b1, b2)
        return float(d)  # 0=straight, 90=right, 180=u-turn
    except Exception:
        return 0.0


def _rpcst_candidate_bend_cost(
    G: nx.Graph,
    path: List[str],
    selected_parent: Dict[str, Optional[str]],
    selected_degree: Dict[str, int],
    root_nodes: Set[str],
    min_angle_deg: float,
    cost_bend_base: float,
    cost_bend_per_degree: float,
    cost_non_orthogonal_bend: float,
    orthogonal_tolerance: float,
    cost_guy_anchor: float,
    tee_allow_90_from_root: bool = True,
) -> Tuple[float, float, int, bool]:
    """
    Returns:
      bend_cost, max_deflection_deg, guy_anchor_count, hard_violation
    """
    bend_cost = 0.0
    max_defl = 0.0
    guy_n = 0
    hard_violation = False
    max_bend_allowed = max(0.0, 180.0 - float(min_angle_deg))

    ext_path = list(path)
    if path:
        head = str(path[0])
        par = selected_parent.get(head)
        if par is not None and str(par) in G:
            ext_path = [str(par)] + ext_path

    for i in range(1, len(ext_path) - 1):
        a = str(ext_path[i - 1])
        b = str(ext_path[i])
        c = str(ext_path[i + 1])
        pa = _as_point(G.nodes[a].get("pt"))
        pb = _as_point(G.nodes[b].get("pt"))
        pc = _as_point(G.nodes[c].get("pt"))
        if not (_is_finite_point(pa) and _is_finite_point(pb) and _is_finite_point(pc)):
            continue
        defl = _rpcst_turn_deflection(pa, pb, pc)
        max_defl = max(max_defl, float(defl))

        # Hard angle constraint.
        if float(defl) > float(max_bend_allowed) + 1e-9:
            if tee_allow_90_from_root and b in root_nodes and i == 1 and abs(float(defl) - 90.0) <= float(orthogonal_tolerance):
                pass
            else:
                hard_violation = True
                break

        if float(defl) < 5.0:
            continue

        non_orth = 0.0
        if abs(float(defl) - 90.0) <= float(orthogonal_tolerance):
            non_orth = 0.0
        else:
            nearest = 0.0 if abs(float(defl) - 0.0) <= abs(float(defl) - 90.0) else 90.0
            non_orth = float(cost_non_orthogonal_bend) * abs(float(defl) - nearest) / 90.0
        bend_cost += float(cost_bend_base) + float(cost_bend_per_degree) * float(defl) + non_orth

        if float(defl) >= 30.0:
            bend_cost += float(cost_guy_anchor)
            guy_n += 1

    return float(bend_cost), float(max_defl), int(guy_n), bool(hard_violation)


def _rpcst_build_selected_taps_from_path(
    selected_nodes: Set[str],
    path: List[str],
) -> Set[str]:
    s = set(str(n) for n in selected_nodes)
    for n in path:
        s.add(str(n))
    return s


def _rpcst_greedy_solver(
    ctx: Dict[str, Any],
    G: nx.Graph,
    cust_tbl: pd.DataFrame,
    cust_to_taps: Dict[str, List[Dict[str, Any]]],
    tap_to_customers: Dict[str, List[str]],
    root_node_ids: Set[str],
    preassignments: Dict[str, Dict[str, Any]],
    served_by_trunk: Set[str],
    coverage_mode: str,
    minimum_coverage_target: Optional[float],
    radial_only: bool,
    max_total_feeder_length_m: float,
    max_feeders: int,
    max_runtime_s: float,
    budget_limit: float,
    min_angle_deg: float,
    cost_new_pole: float,
    cost_branch_connection: float,
    cost_bend_base: float,
    cost_bend_per_degree: float,
    cost_non_orthogonal_bend: float,
    orthogonal_tolerance: float,
    cost_guy_anchor: float,
    electrical_precheck_enabled: bool,
    pole_spac: float,
    existing_pole_count: int,
) -> Dict[str, Any]:
    import time
    t0 = time.time()

    solver_params = ctx.get("parameters", {}) if isinstance(ctx.get("parameters", {}), dict) else {}
    def _cfg(name: str, default: Any) -> Any:
        if name in solver_params:
            return solver_params.get(name)
        return ctx.get(name, default)

    coverage_mode = str(coverage_mode or "prize").strip().lower()
    if coverage_mode not in {"prize", "target"}:
        coverage_mode = "prize"

    customer_ids = [str(x).strip() for x in cust_tbl["customer_id"].astype(str).tolist() if str(x).strip()]
    eligible_ids: Set[str] = set(
        str(getattr(rr, "customer_id")).strip()
        for rr in cust_tbl.itertuples(index=False)
        if bool(getattr(rr, "connection_allowed", True))
    )
    unserved_ids: Set[str] = set([cid for cid in eligible_ids if cid not in served_by_trunk])

    # prize table
    base_customer_prize = float(
        ctx.get(
            "rpcst_base_customer_prize",
            ctx.get("rpcst_prize_per_customer", 100.0),
        )
        or 100.0
    )
    prize_per_peak_kw = float(ctx.get("rpcst_prize_per_peak_kw", 25.0) or 25.0)
    prize_per_monthly_kwh = float(ctx.get("rpcst_prize_per_monthly_kwh", 0.0) or 0.0)
    must_serve_prize = float(ctx.get("rpcst_must_serve_prize", 1e9) or 1e9)
    pbonus = {
        "normal": 0.0,
        "low": -0.25 * base_customer_prize,
        "high": 1.0 * base_customer_prize,
        "anchor": 3.0 * base_customer_prize,
        "critical": 5.0 * base_customer_prize,
    }
    prize_by_customer: Dict[str, float] = {}
    must_serve_set: Set[str] = set()
    peak_kw_by_customer: Dict[str, float] = {}
    for rr in cust_tbl.itertuples(index=False):
        cid = str(getattr(rr, "customer_id", "")).strip()
        if not cid:
            continue
        prize_by_customer[cid] = _rpcst_customer_prize(
            row=pd.Series(rr._asdict()),
            base_customer_prize=base_customer_prize,
            prize_per_peak_kw=prize_per_peak_kw,
            prize_per_monthly_kwh=prize_per_monthly_kwh,
            priority_bonus_map=pbonus,
            must_serve_prize=must_serve_prize,
        )
        peak_kw_by_customer[cid] = float(getattr(rr, "peak_kw", 0.0) or 0.0)
        if bool(getattr(rr, "must_serve", False)):
            must_serve_set.add(cid)

    max_taps_per_root = int(_cfg("max_taps_per_root", _cfg("rpcst_max_taps_per_root", 0)) or 0)
    if max_taps_per_root < 0:
        max_taps_per_root = 0
    root_contact_penalty_mult = float(_cfg("rpcst_root_contact_penalty_mult", 4.0) or 4.0)
    root_contact_penalty_mult = max(1.0, root_contact_penalty_mult)
    coverage_gain_bonus = float(_cfg("rpcst_coverage_gain_bonus", 0.30 * base_customer_prize) or (0.30 * base_customer_prize))
    coverage_gain_bonus = max(0.0, coverage_gain_bonus)
    coverage_gain_cap = int(_cfg("rpcst_coverage_gain_cap", 8) or 8)
    coverage_gain_cap = max(1, coverage_gain_cap)

    selected_nodes: Set[str] = set(str(x) for x in root_node_ids if str(x) in G.nodes)
    selected_edges: Set[str] = set()
    selected_parent: Dict[str, Optional[str]] = {str(x): None for x in selected_nodes}
    selected_degree: Dict[str, int] = {str(x): 0 for x in selected_nodes}
    customer_assignment = dict(preassignments)
    iteration_logs: List[Dict[str, Any]] = []
    stop_reason = "completed"

    total_incremental_cost = 0.0
    total_feeder_length_m = 0.0
    material_usage: Dict[str, float] = {
        "feeder_cable_m": 0.0,
        "feeder_poles": 0.0,
        "total_poles": float(max(0, int(existing_pole_count))),
    }
    material_reject_stats: Dict[str, int] = {}
    root_retargeted_count = 0
    root_alternative_candidates_evaluated = 0
    trunk_preference_retargeted_count = 0

    root_alt_k = int(_cfg("rpcst_root_alternative_k", _cfg("rpcst_root_alt_k", 8)) or 8)
    root_alt_k = max(1, int(root_alt_k))
    trunk_preference_enabled = bool(_as_bool_flag(_cfg("rpcst_trunk_preference_enabled", True), True))
    trunk_preference_detour_ratio = float(_cfg("rpcst_trunk_preference_detour_ratio", 1.20) or 1.20)
    trunk_preference_detour_ratio = max(1.0, float(trunk_preference_detour_ratio))
    trunk_preference_cost_slack = float(_cfg("rpcst_trunk_preference_cost_slack_mult", 1.50) or 1.50)
    trunk_preference_cost_slack = max(1.0, float(trunk_preference_cost_slack))
    root_specific_paths: Dict[str, List[List[str]]] = {}
    try:
        root_path_records: Dict[str, List[Tuple[float, List[str]]]] = {}
        for root_id in sorted(root_node_ids):
            if root_id not in G:
                continue
            root_dist, root_paths_raw = nx.single_source_dijkstra(G, source=root_id, weight="edge_cost")
            for target_id, root_path in root_paths_raw.items():
                target_key = str(target_id)
                if target_key == str(root_id):
                    continue
                clean_path = [str(x) for x in root_path]
                if len(clean_path) < 2:
                    continue
                root_path_records.setdefault(target_key, []).append(
                    (float(root_dist.get(target_id, float("inf"))), clean_path)
                )
        for target_key, records in root_path_records.items():
            records.sort(key=lambda item: (float(item[0]), str(item[1][0]), str(item[1][-1])))
            root_specific_paths[target_key] = [path for _dist, path in records[:root_alt_k]]
    except Exception:
        root_specific_paths = {}

    def _root_branch_count() -> int:
        cnt = 0
        for nid, par in selected_parent.items():
            if not par:
                continue
            if str(par) in root_node_ids and str(nid) in selected_nodes and str(par) in selected_nodes:
                cnt += 1
        return int(cnt)

    def _root_taps_for(root_id: str) -> int:
        rid = str(root_id)
        cnt = 0
        for nid, par in selected_parent.items():
            if str(par) == rid and str(nid) in selected_nodes and rid in selected_nodes:
                cnt += 1
        return int(cnt)

    def _assign_best_for_customers(candidate_customers: Set[str], tap_nodes: Set[str]) -> Dict[str, Dict[str, Any]]:
        out: Dict[str, Dict[str, Any]] = {}
        for cid in sorted(candidate_customers):
            cands = [x for x in cust_to_taps.get(cid, []) if str(x.get("tap_node_id", "")) in tap_nodes]
            if not cands:
                continue
            cands.sort(key=lambda x: (float(x.get("service_cost", 1e18)), float(x.get("service_len_m", 1e18)), str(x.get("tap_node_id", ""))))
            out[cid] = cands[0]
        return out

    iter_no = 0
    while True:
        iter_no += 1
        if not unserved_ids:
            stop_reason = "all_customers_served"
            break
        if max_runtime_s > 0 and (time.time() - t0) > max_runtime_s:
            stop_reason = "max_runtime_reached"
            break
        if max_total_feeder_length_m > 0 and total_feeder_length_m >= max_total_feeder_length_m:
            stop_reason = "max_total_feeder_length_reached"
            break
        if budget_limit > 0 and total_incremental_cost >= budget_limit:
            stop_reason = "budget_limit_reached"
            break
        if max_feeders > 0 and _root_branch_count() >= int(max_feeders):
            stop_reason = "max_number_of_feeders_reached"
            break

        if not selected_nodes:
            stop_reason = "no_selected_nodes"
            break

        # Multi-source shortest path from current selected network.
        H = G.copy()
        super_src = "__RPCST_SUPER__"
        H.add_node(super_src)
        for sn in sorted(selected_nodes):
            H.add_edge(super_src, sn, edge_cost=0.0, length_m=0.0, edge_id=f"SUP_{sn}")

        try:
            dist, paths = nx.single_source_dijkstra(H, source=super_src, weight="edge_cost")
        except Exception:
            stop_reason = "shortest_path_failure"
            break

        def _candidate_from_path(
            *,
            target_node: str,
            candidate_path: List[str],
            retargeted_from_attach: str = "",
            count_material_reject: bool = True,
        ) -> Optional[Dict[str, Any]]:
            if len(candidate_path) < 2:
                return None
            if _rpcst_path_touches_selected_more_than_once(candidate_path, selected_nodes):
                return None
            attach_node = str(candidate_path[0])
            if attach_node not in selected_nodes:
                return None
            if attach_node in root_node_ids and max_taps_per_root > 0:
                if _root_taps_for(attach_node) >= int(max_taps_per_root):
                    return None

            new_edge_ids_local: List[str] = []
            route_len_local = 0.0
            route_cost_local = 0.0
            has_new_local = False
            for pa, pb in zip(candidate_path[:-1], candidate_path[1:]):
                if not G.has_edge(pa, pb):
                    continue
                edge_data = G[pa][pb]
                edge_id = str(edge_data.get("edge_id", f"E_{pa}_{pb}"))
                if edge_id in selected_edges:
                    continue
                has_new_local = True
                new_edge_ids_local.append(edge_id)
                route_len_local += float(edge_data.get("length_m", 0.0) or 0.0)
                route_cost_local += float(edge_data.get("edge_cost", 0.0) or 0.0) + float(edge_data.get("crossing_cost", 0.0) or 0.0)
            if not has_new_local:
                return None

            new_nodes_local = [n for n in candidate_path if n not in selected_nodes]
            branch_tap_nodes = {str(n) for n in new_nodes_local}
            if not branch_tap_nodes:
                return None

            inc_feeder_poles_local = _estimate_new_feeder_poles_for_path(
                G=G,
                path=candidate_path,
                selected_edges=selected_edges,
                pole_spac=float(pole_spac),
            )

            newly_coverable_local: Set[str] = set()
            for customer_id in sorted(unserved_ids):
                cands = cust_to_taps.get(customer_id, [])
                if not cands:
                    continue
                for candidate_tap in cands:
                    if str(candidate_tap.get("tap_node_id", "")) in branch_tap_nodes:
                        newly_coverable_local.add(customer_id)
                        break
            if not newly_coverable_local:
                return None

            provisional_local = _assign_best_for_customers(newly_coverable_local, branch_tap_nodes)
            if not provisional_local:
                return None

            inc_service_cost_local = sum(float(v.get("service_cost", 0.0) or 0.0) for v in provisional_local.values())
            inc_prize_local = sum(float(prize_by_customer.get(customer_id, 0.0) or 0.0) for customer_id in provisional_local.keys())
            must_served_n_local = sum(1 for customer_id in provisional_local.keys() if customer_id in must_serve_set)
            served_n_local = int(len(provisional_local))

            bend_cost_local, max_defl_local, guy_n_local, hard_violation_local = _rpcst_candidate_bend_cost(
                G=G,
                path=candidate_path,
                selected_parent=selected_parent,
                selected_degree=selected_degree,
                root_nodes=root_node_ids,
                min_angle_deg=min_angle_deg,
                cost_bend_base=cost_bend_base,
                cost_bend_per_degree=cost_bend_per_degree,
                cost_non_orthogonal_bend=cost_non_orthogonal_bend,
                orthogonal_tolerance=orthogonal_tolerance,
                cost_guy_anchor=cost_guy_anchor,
                tee_allow_90_from_root=True,
            )
            if hard_violation_local:
                return None

            inc_node_cost_local = float(len(new_nodes_local)) * float(cost_new_pole)
            inc_branch_cost_local = 0.0
            if attach_node in root_node_ids:
                existing_root_taps = _root_taps_for(attach_node)
                root_scale = 1.0 + 0.25 * float(existing_root_taps)
                inc_branch_cost_local = float(cost_branch_connection) * float(root_contact_penalty_mult) * float(root_scale)

            inc_electrical_proxy_local = 0.0
            if electrical_precheck_enabled:
                for customer_id, assignment in provisional_local.items():
                    kw = float(peak_kw_by_customer.get(customer_id, 0.0) or 0.0)
                    svc_km = float(assignment.get("service_len_m", 0.0) or 0.0) / 1000.0
                    feeder_km = float(route_len_local) / 1000.0
                    inc_electrical_proxy_local += kw * (feeder_km + svc_km) * 0.01

            inc_total_cost_local = float(
                route_cost_local
                + inc_node_cost_local
                + bend_cost_local
                + inc_service_cost_local
                + inc_branch_cost_local
                + inc_electrical_proxy_local
            )
            if inc_total_cost_local <= 0:
                return None

            would_exceed, overages = MBUD.would_exceed(
                current=material_usage,
                increments={
                    "feeder_cable_m": float(route_len_local),
                    "feeder_poles": float(inc_feeder_poles_local),
                    "total_poles": float(inc_feeder_poles_local),
                },
                params=solver_params,
                metrics=("feeder_cable_m", "feeder_poles", "total_poles"),
            )
            if would_exceed:
                if count_material_reject:
                    for metric in overages:
                        material_reject_stats[metric] = int(material_reject_stats.get(metric, 0)) + 1
                return None

            if coverage_mode == "target":
                inc_value_local = float(len(provisional_local))
                net_value_local = inc_value_local
                efficiency_local = inc_value_local / inc_total_cost_local
                acceptable_local = inc_value_local > 0.0
                coverage_bonus_local = 0.0
                effective_prize_local = float(inc_prize_local)
            else:
                coverage_bonus_local = float(coverage_gain_bonus) * float(max(0, min(int(coverage_gain_cap), served_n_local - 1)))
                effective_prize_local = float(inc_prize_local + coverage_bonus_local)
                net_value_local = float(effective_prize_local - inc_total_cost_local)
                efficiency_local = float(effective_prize_local / inc_total_cost_local) if inc_total_cost_local > 0 else 0.0
                acceptable_local = net_value_local > 0.0
            if not acceptable_local:
                return None

            return {
                "endpoint": str(target_node),
                "attach": str(attach_node),
                "path": list(candidate_path),
                "new_edge_ids": list(new_edge_ids_local),
                "new_nodes": list(new_nodes_local),
                "provisional": provisional_local,
                "inc_route_len_m": float(route_len_local),
                "inc_feeder_poles": int(inc_feeder_poles_local),
                "inc_route_cost": float(route_cost_local),
                "inc_node_cost": float(inc_node_cost_local),
                "inc_bend_cost": float(bend_cost_local),
                "inc_service_cost": float(inc_service_cost_local),
                "inc_electrical_proxy": float(inc_electrical_proxy_local),
                "inc_total_cost": float(inc_total_cost_local),
                "inc_prize": float(inc_prize_local),
                "coverage_bonus": float(coverage_bonus_local),
                "effective_prize": float(effective_prize_local),
                "net_value": float(net_value_local),
                "efficiency": float(efficiency_local),
                "must_served_n": int(must_served_n_local),
                "served_n": int(served_n_local),
                "max_deflection": float(max_defl_local),
                "guy_n": int(guy_n_local),
                "retargeted_from_attach": str(retargeted_from_attach or ""),
                "retarget_reason": "",
            }

        def _retarget_is_better(original: Dict[str, Any], alternate: Dict[str, Any]) -> bool:
            original_customers = set(str(x) for x in original.get("provisional", {}).keys())
            alternate_customers = set(str(x) for x in alternate.get("provisional", {}).keys())
            if not original_customers:
                return False
            if not original_customers.issubset(alternate_customers):
                return False
            if int(alternate.get("served_n", 0) or 0) < int(original.get("served_n", 0) or 0):
                return False
            if float(alternate.get("inc_prize", 0.0) or 0.0) + 1e-9 < float(original.get("inc_prize", 0.0) or 0.0):
                return False
            alt_cost = float(alternate.get("inc_total_cost", float("inf")))
            orig_cost = float(original.get("inc_total_cost", float("inf")))
            orig_attach = str(original.get("attach", "") or "")
            alt_attach = str(alternate.get("attach", "") or "")
            if (
                trunk_preference_enabled
                and orig_attach not in root_node_ids
                and alt_attach in root_node_ids
            ):
                orig_len = float(original.get("inc_route_len_m", float("inf")))
                alt_len = float(alternate.get("inc_route_len_m", float("inf")))
                if (
                    math.isfinite(orig_len)
                    and math.isfinite(alt_len)
                    and alt_len > 0.0
                    and orig_len + 1e-9 >= float(trunk_preference_detour_ratio) * alt_len
                    and alt_cost <= float(trunk_preference_cost_slack) * max(1e-9, orig_cost) + 1e-9
                ):
                    alternate["retarget_reason"] = "trunk_preference_detour"
                    return True
            if alt_cost + 1e-9 < orig_cost:
                alternate["retarget_reason"] = "lower_cost"
                return True
            if abs(alt_cost - orig_cost) <= 1e-9:
                if float(alternate.get("inc_route_len_m", float("inf"))) + 1e-9 < float(original.get("inc_route_len_m", float("inf"))):
                    alternate["retarget_reason"] = "equal_cost_shorter_route"
                    return True
            return False

        candidate_paths: List[Dict[str, Any]] = []
        for target in sorted(list(G.nodes)):
            if target in selected_nodes:
                continue
            if target not in paths:
                continue
            path_full = paths[target]
            if not path_full or len(path_full) < 3:
                continue
            path = [str(x) for x in path_full[1:]]  # drop super source
            if len(path) < 2:
                continue
            if _rpcst_path_touches_selected_more_than_once(path, selected_nodes):
                continue
            attach = str(path[0])
            if attach not in selected_nodes:
                continue
            if attach in root_node_ids and max_taps_per_root > 0:
                if _root_taps_for(attach) >= int(max_taps_per_root):
                    continue

            candidate = _candidate_from_path(target_node=str(target), candidate_path=path)
            if candidate is None:
                continue

            for root_path in root_specific_paths.get(str(target), []):
                root_path = [str(x) for x in root_path]
                if len(root_path) >= 2 and root_path[0] in root_node_ids and root_path[0] != str(candidate.get("attach", "")):
                    alt = _candidate_from_path(
                        target_node=str(target),
                        candidate_path=root_path,
                        retargeted_from_attach=str(attach),
                        count_material_reject=False,
                    )
                    if alt is not None:
                        root_alternative_candidates_evaluated += 1
                        if _retarget_is_better(candidate, alt):
                            candidate = alt

            candidate_paths.append(candidate)

        if not candidate_paths:
            stop_reason = "no_acceptable_candidate"
            break

        # deterministic tie-breakers from spec
        if coverage_mode == "target":
            candidate_paths.sort(
                key=lambda c: (
                    -float(c["efficiency"]),
                    -int(c["served_n"]),
                    -int(c["must_served_n"]),
                    float(c["inc_route_len_m"]),
                    float(c["max_deflection"]),
                    str(c["endpoint"]),
                )
            )
        else:
            candidate_paths.sort(
                key=lambda c: (
                    -float(c["efficiency"]),
                    -float(c["net_value"]),
                    -int(c["must_served_n"]),
                    -int(c["served_n"]),
                    float(c["inc_route_len_m"]),
                    float(c["max_deflection"]),
                    str(c["endpoint"]),
                )
            )
        best = candidate_paths[0]
        if str(best.get("retargeted_from_attach", "") or "").strip():
            root_retargeted_count += 1
            if str(best.get("retarget_reason", "") or "") == "trunk_preference_detour":
                trunk_preference_retargeted_count += 1

        # Stop in target mode if threshold already met.
        if coverage_mode == "target" and minimum_coverage_target is not None:
            covered_now = len([cid for cid in eligible_ids if cid in customer_assignment or cid in best["provisional"]])
            cov_now = float(covered_now) / float(max(1, len(eligible_ids)))
            if cov_now >= float(minimum_coverage_target) - 1e-12:
                # still add this branch (it contributes), then allow loop to exit naturally
                pass

        # add branch
        for a, b in zip(best["path"][:-1], best["path"][1:]):
            if not G.has_edge(a, b):
                continue
            eid = str(G[a][b].get("edge_id", f"E_{a}_{b}"))
            if eid in selected_edges:
                continue
            selected_edges.add(eid)
            total_feeder_length_m += float(G[a][b].get("length_m", 0.0) or 0.0)
            if a not in selected_nodes:
                selected_nodes.add(a)
                selected_parent[a] = None
                selected_degree[a] = int(selected_degree.get(a, 0))
            if b not in selected_nodes:
                selected_nodes.add(b)
                selected_parent[b] = str(a)
                selected_degree[b] = int(selected_degree.get(b, 0))
            selected_degree[a] = int(selected_degree.get(a, 0)) + 1
            selected_degree[b] = int(selected_degree.get(b, 0)) + 1

        for cid, ass in best["provisional"].items():
            customer_assignment[cid] = {
                "customer_id": str(cid),
                "served": True,
                "state": "SERVED_BY_NEW_FEEDER",
                "tap_node_id": str(ass["tap_node_id"]),
                "service_len_m": float(ass["service_len_m"]),
                "service_cost": float(ass["service_cost"]),
                "service_geometry": ass["service_geometry"],
            }
            if cid in unserved_ids:
                unserved_ids.remove(cid)

        total_incremental_cost += float(best["inc_total_cost"])
        material_usage["feeder_cable_m"] = float(total_feeder_length_m)
        material_usage["feeder_poles"] = float(material_usage.get("feeder_poles", 0.0) or 0.0) + float(best.get("inc_feeder_poles", 0) or 0)
        material_usage["total_poles"] = float(max(0, int(existing_pole_count))) + float(material_usage.get("feeder_poles", 0.0) or 0.0)

        iteration_logs.append(
            {
                "iteration_number": int(iter_no),
                "selected_endpoint_node_id": str(best["endpoint"]),
                "new_edges_added": int(len(best["new_edge_ids"])),
                "new_length_m": float(best["inc_route_len_m"]),
                "new_customers_served": int(best["served_n"]),
                "new_prize": float(best["inc_prize"]),
                "coverage_bonus": float(best.get("coverage_bonus", 0.0) or 0.0),
                "effective_prize": float(best.get("effective_prize", best.get("inc_prize", 0.0)) or 0.0),
                "incremental_total_cost": float(best["inc_total_cost"]),
                "incremental_feeder_poles": int(best.get("inc_feeder_poles", 0) or 0),
                "incremental_route_cost": float(best["inc_route_cost"]),
                "incremental_node_cost": float(best["inc_node_cost"]),
                "incremental_bend_cost": float(best["inc_bend_cost"]),
                "incremental_service_cost": float(best["inc_service_cost"]),
                "net_value": float(best["net_value"]),
                "efficiency": float(best["efficiency"]),
                "attach_node_id": str(best.get("attach", "")),
                "retargeted_from_attach": str(best.get("retargeted_from_attach", "")),
                "retarget_reason": str(best.get("retarget_reason", "")),
                "attach_is_trunk_root": bool(str(best.get("attach", "")) in root_node_ids),
                "reason_selected": "best_efficiency_tiebreak",
            }
        )

        if coverage_mode == "target" and minimum_coverage_target is not None:
            covered_now = len([cid for cid in eligible_ids if cid in customer_assignment])
            cov_now = float(covered_now) / float(max(1, len(eligible_ids)))
            if cov_now >= float(minimum_coverage_target) - 1e-12:
                stop_reason = "coverage_target_met"
                break

    # Final unserved states
    reachable_from_roots: Set[str] = set()
    try:
        for r in sorted(root_node_ids):
            if r not in G:
                continue
            comp = nx.node_connected_component(G, r)
            for n in comp:
                reachable_from_roots.add(str(n))
    except Exception:
        reachable_from_roots = set()

    status_rows: Dict[str, Dict[str, Any]] = {}
    for rr in cust_tbl.itertuples(index=False):
        cid = str(getattr(rr, "customer_id", "")).strip()
        if not cid:
            continue
        if cid in customer_assignment:
            status_rows[cid] = customer_assignment[cid]
            continue
        allowed = bool(getattr(rr, "connection_allowed", True))
        if not allowed:
            state = "UNSERVED_USER_EXCLUDED"
        elif not cust_to_taps.get(cid):
            state = "UNSERVED_NO_VALID_TAP"
        else:
            has_reachable = False
            for cc in cust_to_taps.get(cid, []):
                tp = str(cc.get("tap_node_id", "")).strip()
                if tp and (tp in reachable_from_roots):
                    has_reachable = True
                    break
            state = "UNSERVED_TOO_EXPENSIVE" if has_reachable else "UNSERVED_NO_ROUTE"
        status_rows[cid] = {
            "customer_id": cid,
            "served": False,
            "state": state,
            "tap_node_id": "",
            "service_len_m": None,
            "service_cost": None,
            "service_geometry": None,
        }

    selected_edge_rows: List[Dict[str, Any]] = []
    for a, b, data in sorted(G.edges(data=True), key=lambda x: str(x[2].get("edge_id", ""))):
        eid = str(data.get("edge_id", ""))
        if eid not in selected_edges:
            continue
        selected_edge_rows.append(
            {
                "edge_id": eid,
                "u": str(a),
                "v": str(b),
                "geometry": data.get("geometry"),
                "length_m": float(data.get("length_m", 0.0) or 0.0),
                "route_class": str(data.get("route_class", "road")),
                "construction_cost": float(data.get("edge_cost", 0.0) or 0.0),
            }
        )

    return {
        "selected_nodes": set(selected_nodes),
        "selected_edges": set(selected_edges),
        "selected_edge_rows": selected_edge_rows,
        "customer_status": status_rows,
        "prize_by_customer": prize_by_customer,
        "must_serve_ids": set(must_serve_set),
        "iteration_logs": iteration_logs,
        "total_feeder_length_m": float(total_feeder_length_m),
        "total_incremental_cost": float(total_incremental_cost),
        "material_mode": MBUD.normalize_material_mode(solver_params),
        "material_usage": dict(material_usage),
        "material_reject_stats": dict(material_reject_stats),
        "root_retargeted_count": int(root_retargeted_count),
        "root_alternative_candidates_evaluated": int(root_alternative_candidates_evaluated),
        "trunk_preference_retargeted_count": int(trunk_preference_retargeted_count),
        "trunk_preference_enabled": bool(trunk_preference_enabled),
        "unserved_ids": set(cid for cid, rec in status_rows.items() if not bool(rec.get("served"))),
        "served_by_trunk": set(served_by_trunk),
        "stop_reason": str(stop_reason),
    }

def _rpcst_repair_empty_stretches(
    *,
    ctx: Dict[str, Any],
    G: nx.Graph,
    cust_tbl: pd.DataFrame,
    cust_to_taps: Dict[str, List[Dict[str, Any]]],
    selected_edge_rows: List[Dict[str, Any]],
    customer_status: Dict[str, Dict[str, Any]],
    prize_by_customer: Dict[str, float],
    root_node_ids: Set[str],
    node_map: Dict[str, Dict[str, Any]],
    pole_spac: float,
    max_customers_per_tap: int,
) -> Tuple[List[Dict[str, Any]], Dict[str, Dict[str, Any]], Dict[str, Any]]:
    params = ctx.get("parameters", {}) if isinstance(ctx.get("parameters", {}), dict) else {}

    def _cfg(name: str, default: Any) -> Any:
        if name in params:
            return params.get(name)
        return ctx.get(name, default)

    enabled = bool(_as_bool_flag(_cfg("rpcst_empty_stretch_repair_enabled", True), True))
    report: Dict[str, Any] = {
        "enabled": bool(enabled),
        "empty_stretches_found": 0,
        "abstract_long_edges_found": 0,
        "reroute_candidates_evaluated": 0,
        "reroutes_accepted": 0,
        "dangling_empty_subtrees_deleted": 0,
        "length_saved_m": 0.0,
        "customer_loss_rejects": 0,
        "material_increase_rejects": 0,
        "cycle_rejects": 0,
        "connectivity_rejects": 0,
        "no_better_route_count": 0,
    }
    if (not enabled) or (not selected_edge_rows) or (not root_node_ids):
        return list(selected_edge_rows), dict(customer_status), report

    min_empty_poles = max(0, int(_cfg("rpcst_empty_stretch_min_empty_poles", 4) or 4))
    min_saving_m = float(_cfg("rpcst_empty_stretch_min_saving_m", max(20.0, 0.5 * float(pole_spac))) or max(20.0, 0.5 * float(pole_spac)))
    max_repairs = max(0, int(_cfg("rpcst_empty_stretch_max_repairs", 12) or 12))
    long_edge_trigger_m = float(
        _cfg(
            "rpcst_empty_stretch_long_edge_m",
            max(120.0, float(min_empty_poles + 1) * float(pole_spac)),
        )
        or max(120.0, float(min_empty_poles + 1) * float(pole_spac))
    )
    long_edge_trigger_m = max(0.0, float(long_edge_trigger_m))

    def _ekey(a: str, b: str) -> Tuple[str, str]:
        aa = str(a)
        bb = str(b)
        return (aa, bb) if aa <= bb else (bb, aa)

    def _edge_len(edge_row: Dict[str, Any]) -> float:
        return float(edge_row.get("length_m", 0.0) or 0.0)

    def _rows_to_graph(edge_rows: List[Dict[str, Any]]) -> nx.Graph:
        SG = nx.Graph()
        for er in edge_rows:
            a = str(er.get("u", "")).strip()
            b = str(er.get("v", "")).strip()
            if not a or not b or a == b:
                continue
            SG.add_edge(a, b, length_m=_edge_len(er))
        return SG

    def _graph_path_edge_rows(path_nodes: List[str]) -> Optional[List[Dict[str, Any]]]:
        out: List[Dict[str, Any]] = []
        for a, b in zip(path_nodes[:-1], path_nodes[1:]):
            if not G.has_edge(a, b):
                return None
            data = G[a][b]
            geom = data.get("geometry")
            if not isinstance(geom, LineString) or geom.is_empty:
                return None
            out.append(
                {
                    "edge_id": str(data.get("edge_id", f"E_{a}_{b}")),
                    "u": str(a),
                    "v": str(b),
                    "geometry": geom,
                    "length_m": float(data.get("length_m", 0.0) or 0.0),
                    "route_class": str(data.get("route_class", "road")),
                    "construction_cost": float(data.get("edge_cost", 0.0) or 0.0) + float(data.get("crossing_cost", 0.0) or 0.0),
                }
            )
        return out

    def _root_connected_nodes(edge_rows: List[Dict[str, Any]]) -> Set[str]:
        SG_local = _rows_to_graph(edge_rows)
        connected: Set[str] = set()
        try:
            for rid in sorted(root_node_ids):
                if rid in SG_local:
                    connected.update(str(x) for x in nx.node_connected_component(SG_local, rid))
        except Exception:
            return set()
        return connected

    reachable_from_graph_roots: Set[str] = set()
    try:
        for rid in sorted(root_node_ids):
            if rid in G:
                reachable_from_graph_roots.update(str(x) for x in nx.node_connected_component(G, rid))
    except Exception:
        reachable_from_graph_roots = set(str(x) for x in G.nodes)

    current_rows = list(selected_edge_rows)
    current_status = dict(customer_status)

    for _repair_no in range(max_repairs):
        SG = _rows_to_graph(current_rows)
        if SG.number_of_edges() == 0:
            break

        edge_lookup: Dict[Tuple[str, str], Dict[str, Any]] = {}
        for er in current_rows:
            a = str(er.get("u", "")).strip()
            b = str(er.get("v", "")).strip()
            if a and b and a != b:
                edge_lookup[_ekey(a, b)] = er

        served_before = {
            str(cid)
            for cid, rec in current_status.items()
            if bool(rec.get("served", False))
        }
        served_prize_before = float(sum(float(prize_by_customer.get(cid, 0.0) or 0.0) for cid in served_before))
        served_taps = {
            str(rec.get("tap_node_id", "")).strip()
            for rec in current_status.values()
            if bool(rec.get("served", False)) and str(rec.get("tap_node_id", "")).strip()
        }
        current_nodes = set(str(x) for x in SG.nodes)
        current_length = float(sum(_edge_len(er) for er in current_rows))
        current_nonroot_nodes = set(x for x in current_nodes if x not in root_node_ids)

        root_sources = sorted([str(rid) for rid in root_node_ids if str(rid) in SG])
        if not root_sources:
            break
        try:
            dist_to_root = nx.multi_source_dijkstra_path_length(SG, root_sources, weight="length_m")
        except Exception:
            break

        def _is_empty_passthrough(node_id: str) -> bool:
            nid = str(node_id)
            return nid not in root_node_ids and nid not in served_taps and int(SG.degree(nid)) == 2

        stretches: List[Dict[str, Any]] = []
        seen_paths: Set[Tuple[str, ...]] = set()
        structural_nodes = sorted([str(n) for n in SG.nodes if not _is_empty_passthrough(str(n))])
        for start in structural_nodes:
            for nb in sorted(str(x) for x in SG.neighbors(start)):
                if not _is_empty_passthrough(nb):
                    continue
                path_nodes = [start, nb]
                prev = start
                cur = nb
                while _is_empty_passthrough(cur):
                    nxts = sorted(str(x) for x in SG.neighbors(cur) if str(x) != prev)
                    if len(nxts) != 1:
                        break
                    nxt = nxts[0]
                    if nxt in path_nodes:
                        break
                    path_nodes.append(nxt)
                    prev, cur = cur, nxt
                if len(path_nodes) < 3:
                    continue
                end = path_nodes[-1]
                if _is_empty_passthrough(end):
                    continue
                canonical = tuple(path_nodes) if path_nodes[0] <= path_nodes[-1] else tuple(reversed(path_nodes))
                if canonical in seen_paths:
                    continue
                seen_paths.add(canonical)
                empty_nodes = path_nodes[1:-1]
                if len(empty_nodes) <= min_empty_poles:
                    continue
                if path_nodes[0] not in dist_to_root or path_nodes[-1] not in dist_to_root:
                    continue
                report["empty_stretches_found"] = int(report["empty_stretches_found"]) + 1
                if float(dist_to_root[path_nodes[0]]) <= float(dist_to_root[path_nodes[-1]]):
                    near_end = path_nodes[0]
                    far_end = path_nodes[-1]
                    oriented_path = list(path_nodes)
                else:
                    near_end = path_nodes[-1]
                    far_end = path_nodes[0]
                    oriented_path = list(reversed(path_nodes))
                path_keys = set(_ekey(a, b) for a, b in zip(oriented_path[:-1], oriented_path[1:]))
                path_len = float(sum(_edge_len(edge_lookup.get(k, {})) for k in path_keys))
                stretches.append(
                    {
                        "near_end": near_end,
                        "far_end": far_end,
                        "path_nodes": oriented_path,
                        "path_keys": path_keys,
                        "empty_nodes": list(oriented_path[1:-1]),
                        "path_len": path_len,
                        "trigger_kind": "empty_passthrough",
                    }
                )

        if long_edge_trigger_m > 0.0:
            for a, b in sorted((_ekey(str(a), str(b)) for a, b in SG.edges()), key=lambda t: (t[0], t[1])):
                if a not in structural_nodes or b not in structural_nodes:
                    continue
                if a not in dist_to_root or b not in dist_to_root:
                    continue
                k = _ekey(a, b)
                edge_len = float(_edge_len(edge_lookup.get(k, {})))
                if edge_len < long_edge_trigger_m - 1e-9:
                    continue
                canonical = (a, b) if a <= b else (b, a)
                if canonical in seen_paths:
                    continue
                seen_paths.add(canonical)
                report["abstract_long_edges_found"] = int(report["abstract_long_edges_found"]) + 1
                if float(dist_to_root[a]) <= float(dist_to_root[b]):
                    near_end = a
                    far_end = b
                    oriented_path = [a, b]
                else:
                    near_end = b
                    far_end = a
                    oriented_path = [b, a]
                stretches.append(
                    {
                        "near_end": near_end,
                        "far_end": far_end,
                        "path_nodes": oriented_path,
                        "path_keys": {k},
                        "empty_nodes": [],
                        "path_len": edge_len,
                        "trigger_kind": "abstract_long_edge",
                    }
                )

        if not stretches:
            break
        stretches.sort(
            key=lambda s: (
                -int(len(s.get("empty_nodes", []))),
                -float(s.get("path_len", 0.0) or 0.0),
                str(s.get("near_end", "")),
                str(s.get("far_end", "")),
            )
        )

        best: Optional[Dict[str, Any]] = None
        accepted_delete: Optional[Dict[str, Any]] = None

        for stretch in stretches:
            near_end = str(stretch["near_end"])
            far_end = str(stretch["far_end"])
            oriented_path = [str(x) for x in stretch["path_nodes"]]
            path_keys = set(stretch["path_keys"])
            empty_nodes = set(str(x) for x in stretch["empty_nodes"])

            SG_cut = SG.copy()
            first_key = _ekey(oriented_path[0], oriented_path[1])
            if SG_cut.has_edge(first_key[0], first_key[1]):
                SG_cut.remove_edge(first_key[0], first_key[1])
            if far_end not in SG_cut:
                continue
            far_component = set(str(x) for x in nx.node_connected_component(SG_cut, far_end))
            if near_end in far_component or (far_component & set(root_node_ids)):
                continue

            served_taps_in_far_component = served_taps & far_component
            if not served_taps_in_far_component:
                delete_rows = [
                    er
                    for er in current_rows
                    if not (
                        str(er.get("u", "")).strip() in far_component
                        and str(er.get("v", "")).strip() in far_component
                    )
                    and _ekey(str(er.get("u", "")), str(er.get("v", ""))) != first_key
                ]
                delete_status = _rpcst_finalize_assignments(
                    cust_tbl=cust_tbl,
                    cust_to_taps=cust_to_taps,
                    root_node_ids=root_node_ids,
                    selected_edge_rows=delete_rows,
                    reachable_from_roots=reachable_from_graph_roots,
                    max_customers_per_tap=int(max_customers_per_tap),
                )
                delete_served = {str(cid) for cid, rec in delete_status.items() if bool(rec.get("served", False))}
                if served_before.issubset(delete_served):
                    accepted_delete = {
                        "rows": delete_rows,
                        "status": delete_status,
                        "saving": float(current_length - sum(_edge_len(er) for er in delete_rows)),
                    }
                    break
                report["customer_loss_rejects"] = int(report["customer_loss_rejects"]) + 1
                continue

            path_search_graph = G.copy()
            for a, b in zip(oriented_path[:-1], oriented_path[1:]):
                if path_search_graph.has_edge(a, b):
                    path_search_graph.remove_edge(a, b)

            attach_nodes = sorted(
                set(str(rid) for rid in root_node_ids if str(rid) in path_search_graph)
                | set(n for n in current_nodes if n not in far_component and n in path_search_graph)
            )
            if not attach_nodes or far_end not in path_search_graph:
                continue

            H = path_search_graph.copy()
            super_src = "__EMPTY_STRETCH_REPAIR_SRC__"
            H.add_node(super_src)
            for attach_node in attach_nodes:
                H.add_edge(super_src, attach_node, edge_cost=0.0, length_m=0.0, edge_id=f"ESR_{attach_node}")
            try:
                path_raw = nx.shortest_path(H, source=super_src, target=far_end, weight="edge_cost")
            except Exception:
                report["no_better_route_count"] = int(report["no_better_route_count"]) + 1
                continue
            alt_path = [str(x) for x in path_raw[1:]]
            if len(alt_path) < 2:
                continue
            attach = str(alt_path[0])
            report["reroute_candidates_evaluated"] = int(report["reroute_candidates_evaluated"]) + 1

            internal_nodes = set(alt_path[1:-1])
            if internal_nodes & (current_nodes - far_component):
                continue
            if internal_nodes & far_component:
                continue
            alt_rows = _graph_path_edge_rows(alt_path)
            if not alt_rows:
                continue
            alt_len = float(sum(_edge_len(er) for er in alt_rows))
            old_len = float(stretch.get("path_len", 0.0) or 0.0)
            if old_len - alt_len < min_saving_m:
                report["no_better_route_count"] = int(report["no_better_route_count"]) + 1
                continue

            candidate_rows: List[Dict[str, Any]] = []
            seen_keys: Set[Tuple[str, str]] = set()
            for er in current_rows:
                k = _ekey(str(er.get("u", "")), str(er.get("v", "")))
                if k in path_keys:
                    continue
                if k not in seen_keys:
                    candidate_rows.append(er)
                    seen_keys.add(k)
            for er in alt_rows:
                k = _ekey(str(er.get("u", "")), str(er.get("v", "")))
                if k not in seen_keys:
                    candidate_rows.append(er)
                    seen_keys.add(k)

            candidate_length = float(sum(_edge_len(er) for er in candidate_rows))
            candidate_graph = _rows_to_graph(candidate_rows)
            if candidate_length > current_length - min_saving_m + 1e-9:
                report["material_increase_rejects"] = int(report["material_increase_rejects"]) + 1
                continue

            try:
                if nx.cycle_basis(candidate_graph):
                    report["cycle_rejects"] = int(report["cycle_rejects"]) + 1
                    continue
            except Exception:
                report["cycle_rejects"] = int(report["cycle_rejects"]) + 1
                continue

            connected_nodes = _root_connected_nodes(candidate_rows)
            if any(str(tap) not in connected_nodes for tap in served_taps):
                report["connectivity_rejects"] = int(report["connectivity_rejects"]) + 1
                continue

            candidate_status = _rpcst_finalize_assignments(
                cust_tbl=cust_tbl,
                cust_to_taps=cust_to_taps,
                root_node_ids=root_node_ids,
                selected_edge_rows=candidate_rows,
                reachable_from_roots=reachable_from_graph_roots,
                max_customers_per_tap=int(max_customers_per_tap),
            )
            served_after = {str(cid) for cid, rec in candidate_status.items() if bool(rec.get("served", False))}
            served_prize_after = float(sum(float(prize_by_customer.get(cid, 0.0) or 0.0) for cid in served_after))
            if not served_before.issubset(served_after) or served_prize_after + 1e-9 < served_prize_before:
                report["customer_loss_rejects"] = int(report["customer_loss_rejects"]) + 1
                continue

            saving = float(current_length - candidate_length)
            candidate = {
                "rows": candidate_rows,
                "status": candidate_status,
                "saving": saving,
                "old_length": old_len,
                "new_length": alt_len,
                "empty_poles": len(empty_nodes),
                "attach": attach,
                "far_end": far_end,
            }
            if best is None or (
                float(candidate["saving"]),
                int(candidate["empty_poles"]),
                str(candidate["attach"]),
                str(candidate["far_end"]),
            ) > (
                float(best["saving"]),
                int(best["empty_poles"]),
                str(best["attach"]),
                str(best["far_end"]),
            ):
                best = candidate

        if accepted_delete is not None:
            current_rows = list(accepted_delete["rows"])
            current_status = dict(accepted_delete["status"])
            report["dangling_empty_subtrees_deleted"] = int(report["dangling_empty_subtrees_deleted"]) + 1
            report["length_saved_m"] = float(report["length_saved_m"]) + float(accepted_delete.get("saving", 0.0) or 0.0)
            continue
        if best is None:
            break
        current_rows = list(best["rows"])
        current_status = dict(best["status"])
        report["reroutes_accepted"] = int(report["reroutes_accepted"]) + 1
        report["length_saved_m"] = float(report["length_saved_m"]) + float(best["saving"])

    return current_rows, current_status, report


def _rpcst_prune_selected_tree(
    selected_edge_rows: List[Dict[str, Any]],
    customer_status: Dict[str, Dict[str, Any]],
    prize_by_customer: Dict[str, float],
    root_node_ids: Set[str],
    mode: str,
    minimum_coverage_target: Optional[float],
) -> Tuple[List[Dict[str, Any]], Dict[str, Dict[str, Any]]]:
    edges = list(selected_edge_rows)
    status = dict(customer_status)
    mode = str(mode or "prize").strip().lower()
    if mode not in {"prize", "target"}:
        mode = "prize"
    if mode == "target":
        try:
            target_value = None if minimum_coverage_target in ("", None) else float(minimum_coverage_target)
        except Exception:
            target_value = None
        if target_value is None or target_value <= 0.0:
            return edges, status
        minimum_coverage_target = max(0.01, min(1.0, float(target_value)))
    if not edges:
        return edges, status

    eligible_ids = sorted(
        [
            cid
            for cid, rec in status.items()
            if str(rec.get("state", "")).upper() != "UNSERVED_USER_EXCLUDED"
        ]
    )
    total_eligible = max(1, len(eligible_ids))

    while True:
        FG = nx.Graph()
        edge_lookup: Dict[Tuple[str, str], Dict[str, Any]] = {}
        for er in edges:
            a = str(er.get("u", "")).strip()
            b = str(er.get("v", "")).strip()
            if not a or not b or a == b:
                continue
            FG.add_edge(a, b)
            k = (a, b) if a <= b else (b, a)
            edge_lookup[k] = er
        if FG.number_of_edges() == 0:
            break

        served_by_tap: Dict[str, List[str]] = {}
        for cid, rec in status.items():
            if not bool(rec.get("served", False)):
                continue
            tp = str(rec.get("tap_node_id", "")).strip()
            if tp:
                served_by_tap.setdefault(tp, []).append(str(cid))

        candidates: List[Dict[str, Any]] = []
        seen_branches: Set[frozenset] = set()

        leaves = sorted([n for n in FG.nodes if FG.degree(n) == 1 and n not in root_node_ids])
        for leaf in leaves:
            path_nodes: List[str] = [str(leaf)]
            path_edges: List[Tuple[str, str]] = []
            prev = None
            cur = str(leaf)

            while True:
                nbrs = sorted([x for x in FG.neighbors(cur) if x != prev])
                if not nbrs:
                    break
                nxt = str(nbrs[0])
                ek = (cur, nxt) if cur <= nxt else (nxt, cur)
                path_edges.append(ek)
                path_nodes.append(nxt)
                prev = cur
                cur = nxt
                if cur in root_node_ids or FG.degree(cur) != 2:
                    break

            if not path_edges:
                continue
            ekey = frozenset(path_edges)
            if ekey in seen_branches:
                continue
            seen_branches.add(ekey)

            attach_node = str(path_nodes[-1])
            removable_nodes = set(path_nodes[:-1])  # keep attach node
            served_cids: Set[str] = set()
            for n in removable_nodes:
                for cid in served_by_tap.get(str(n), []):
                    served_cids.add(str(cid))

            route_savings = 0.0
            for ek in path_edges:
                er = edge_lookup.get(ek, {})
                route_savings += float(er.get("construction_cost", 0.0) or 0.0)
            service_savings = sum(float(status[cid].get("service_cost", 0.0) or 0.0) for cid in served_cids if cid in status)
            savings = float(route_savings + service_savings)
            lost_prize = float(sum(float(prize_by_customer.get(cid, 0.0) or 0.0) for cid in served_cids))

            # Never prune branches carrying must-serve customers.
            has_must_serve = any(float(prize_by_customer.get(cid, 0.0) or 0.0) >= 1e8 for cid in served_cids)
            if has_must_serve:
                continue

            coverage_after_remove = None
            if mode == "target":
                served_after = 0
                for cid in eligible_ids:
                    rec = status.get(cid, {})
                    if not bool(rec.get("served", False)):
                        continue
                    if cid in served_cids:
                        continue
                    served_after += 1
                coverage_after_remove = float(served_after) / float(total_eligible)

            accept = False
            benefit = 0.0
            if mode == "target":
                if coverage_after_remove is not None:
                    target_ok = (minimum_coverage_target is None) or (coverage_after_remove + 1e-12 >= float(minimum_coverage_target))
                    if target_ok and savings > 0.0:
                        accept = True
                        benefit = float(savings)
            else:
                if savings > lost_prize + 1e-9:
                    accept = True
                    benefit = float(savings - lost_prize)

            if not accept:
                continue

            candidates.append(
                {
                    "edge_keys": list(path_edges),
                    "served_cids": sorted(served_cids),
                    "savings": float(savings),
                    "lost_prize": float(lost_prize),
                    "benefit": float(benefit),
                    "coverage_after_remove": coverage_after_remove,
                    "attach_node": attach_node,
                }
            )

        if not candidates:
            break

        candidates.sort(
            key=lambda r: (
                -float(r.get("benefit", 0.0)),
                -float(r.get("savings", 0.0)),
                float(r.get("lost_prize", 0.0)),
                str(r.get("attach_node", "")),
            )
        )
        best = candidates[0]
        drop_keys = set(tuple(x) for x in best.get("edge_keys", []))

        edges2: List[Dict[str, Any]] = []
        for er in edges:
            a = str(er.get("u", "")).strip()
            b = str(er.get("v", "")).strip()
            k = (a, b) if a <= b else (b, a)
            if k in drop_keys:
                continue
            edges2.append(er)
        if len(edges2) == len(edges):
            break
        edges = edges2

        for cid in best.get("served_cids", []):
            if cid not in status:
                continue
            status[cid] = {
                "customer_id": str(cid),
                "served": False,
                "state": "UNSERVED_TOO_EXPENSIVE",
                "tap_node_id": "",
                "service_len_m": None,
                "service_cost": None,
                "service_geometry": None,
            }

    return edges, status


def _rpcst_finalize_assignments(
    cust_tbl: pd.DataFrame,
    cust_to_taps: Dict[str, List[Dict[str, Any]]],
    root_node_ids: Set[str],
    selected_edge_rows: List[Dict[str, Any]],
    reachable_from_roots: Set[str],
    max_customers_per_tap: int = 0,
) -> Dict[str, Dict[str, Any]]:
    selected_tap_nodes: Set[str] = set(str(x) for x in root_node_ids)
    for er in selected_edge_rows:
        a = str(er.get("u", "")).strip()
        b = str(er.get("v", "")).strip()
        if a:
            selected_tap_nodes.add(a)
        if b:
            selected_tap_nodes.add(b)

    out: Dict[str, Dict[str, Any]] = {}
    cap = int(max_customers_per_tap or 0)
    if cap < 0:
        cap = 0
    tap_load: Dict[str, int] = {}
    rows = list(cust_tbl.itertuples(index=False))
    rows.sort(key=_rpcst_customer_priority_sort_key)
    for rr in rows:
        cid = str(getattr(rr, "customer_id", "")).strip()
        if not cid:
            continue

        allowed = bool(getattr(rr, "connection_allowed", True))
        if not allowed:
            out[cid] = {
                "customer_id": cid,
                "served": False,
                "state": "UNSERVED_USER_EXCLUDED",
                "tap_node_id": "",
                "service_len_m": None,
                "service_cost": None,
                "service_geometry": None,
            }
            continue

        all_cands = list(cust_to_taps.get(cid, []))
        valid_sel = [c for c in all_cands if str(c.get("tap_node_id", "")) in selected_tap_nodes]
        valid_sel.sort(
            key=lambda c: (
                float(c.get("service_cost", 1e18)),
                float(c.get("service_len_m", 1e18)),
                str(c.get("tap_node_id", "")),
            )
        )
        if valid_sel:
            best = None
            for cand in valid_sel:
                tap_c = str(cand.get("tap_node_id", "")).strip()
                if not tap_c:
                    continue
                if cap > 0 and int(tap_load.get(tap_c, 0)) >= cap:
                    continue
                best = cand
                break
            if best is None:
                out[cid] = {
                    "customer_id": cid,
                    "served": False,
                    "state": "UNSERVED_POLE_CAPACITY",
                    "tap_node_id": "",
                    "service_len_m": None,
                    "service_cost": None,
                    "service_geometry": None,
                }
                continue
            tap = str(best.get("tap_node_id", "")).strip()
            if tap:
                tap_load[tap] = int(tap_load.get(tap, 0)) + 1
            out[cid] = {
                "customer_id": cid,
                "served": True,
                "state": "SERVED_BY_TRUNK" if tap in root_node_ids else "SERVED_BY_NEW_FEEDER",
                "tap_node_id": tap,
                "service_len_m": float(best.get("service_len_m", 0.0) or 0.0),
                "service_cost": float(best.get("service_cost", 0.0) or 0.0),
                "service_geometry": best.get("service_geometry"),
            }
            continue

        if not all_cands:
            state = "UNSERVED_NO_VALID_TAP"
        else:
            has_reachable = any(str(c.get("tap_node_id", "")) in reachable_from_roots for c in all_cands)
            state = "UNSERVED_TOO_EXPENSIVE" if has_reachable else "UNSERVED_NO_ROUTE"
        out[cid] = {
            "customer_id": cid,
            "served": False,
            "state": state,
            "tap_node_id": "",
            "service_len_m": None,
            "service_cost": None,
            "service_geometry": None,
        }
    return out


def _rpcst_reason_code(state: str) -> str:
    s = str(state or "").strip().upper()
    mapping = {
        "UNSERVED_USER_EXCLUDED": "USER_EXCLUDED",
        "UNSERVED_NO_VALID_TAP": "NO_TAP_WITHIN_SERVICE_RANGE",
        "UNSERVED_NO_ROUTE": "NO_ROUTE_FROM_TRUNK",
        "UNSERVED_TOO_EXPENSIVE": "NEGATIVE_NET_VALUE",
        "UNSERVED_POLE_CAPACITY": "POLE_CAPACITY_LIMIT",
        "UNSERVED_BLOCKED_BY_CONSTRAINT": "BLOCKED_BY_NO_GO_AREA",
    }
    return mapping.get(s, "NO_ROUTE_FROM_TRUNK")


def _rpcst_materialize_virtual_trunk_tap_root(
    *,
    root_pt: Point,
    poles: gpd.GeoDataFrame,
    pole_xy: Dict[str, Point],
    existing_ids: Set[str],
    pole_ids_all_current: List[str],
    pole_pts_all_current: List[Point],
    pole_index_pack_all: Any,
    net_rows_out: List[Dict[str, Any]],
    geometry_tolerance_m: float,
    materialization_reject_stats: Dict[str, int],
) -> Tuple[gpd.GeoDataFrame, str, Point, Any]:
    if not _is_finite_point(root_pt):
        _bump_counter(materialization_reject_stats, "virtual_trunk_tap_invalid_point")
        return poles, "", root_pt, pole_index_pack_all

    ni, dist = _nearest_point_idx(root_pt, pole_index_pack_all, pole_pts_all_current)
    if int(ni) >= 0 and math.isfinite(float(dist)) and float(dist) <= max(float(geometry_tolerance_m), 0.05) + 1e-9:
        pid_existing = str(pole_ids_all_current[int(ni)])
        return poles, pid_existing, pole_pts_all_current[int(ni)], pole_index_pack_all

    pid = _stable_new_numbered_id(existing_ids, prefix="P", width=6)
    tap_pt = Point(float(root_pt.x), float(root_pt.y))
    tap_row = {
        "pole_id": pid,
        "ptype": "tap",
        "ptype_eng": "tap",
        "is_feeder": 0,
        "pole_role": "TRUNK",
        "src_cust": "",
        "geometry": tap_pt,
    }
    poles = pd.concat(
        [poles, gpd.GeoDataFrame([tap_row], geometry="geometry", crs=poles.crs)],
        ignore_index=True,
    )
    pole_xy[pid] = tap_pt
    pole_ids_all_current.append(pid)
    pole_pts_all_current.append(tap_pt)
    pole_index_pack_all = _build_point_index(pole_pts_all_current)

    best_idx = None
    best_key = None
    for idx_row, rr in enumerate(net_rows_out):
        if str(rr.get("ln_kind", "")).strip().upper() != "TRUNK" and int(rr.get("is_trunk", 0) or 0) != 1:
            continue
        geom = rr.get("geometry")
        if not isinstance(geom, LineString) or geom.is_empty:
            continue
        try:
            proj = float(geom.project(tap_pt))
            distance = float(geom.distance(tap_pt))
            length = float(geom.length)
        except Exception:
            continue
        tol = max(float(geometry_tolerance_m), 0.25)
        if distance > tol + 1e-9:
            continue
        if proj <= tol or proj >= length - tol:
            continue
        key = (distance, abs(0.5 * length - proj), idx_row)
        if best_key is None or key < best_key:
            best_key = key
            best_idx = idx_row

    if best_idx is not None:
        old = dict(net_rows_out[int(best_idx)])
        old_geom = old.get("geometry")
        try:
            split_distance = float(old_geom.project(tap_pt))
            split_pair = _split_linestring_at_distance(old_geom, split_distance, tol=max(float(geometry_tolerance_m), 1e-6))
            if split_pair is None:
                raise ValueError("virtual trunk tap split produced empty segment")
            first = dict(old)
            second = dict(old)
            first["to_id"] = str(pid)[:10]
            second["from_id"] = str(pid)[:10]
            first["geometry"] = split_pair[0]
            second["geometry"] = split_pair[1]
            net_rows_out[int(best_idx):int(best_idx) + 1] = [first, second]
            _bump_counter(materialization_reject_stats, "virtual_trunk_taps_materialized")
        except Exception:
            _bump_counter(materialization_reject_stats, "virtual_trunk_tap_split_failed")
    else:
        _bump_counter(materialization_reject_stats, "virtual_trunk_tap_span_not_found")

    return poles, str(pid), tap_pt, pole_index_pack_all


def _rpcst_materialize_selected_edges(
    ctx: Dict[str, Any],
    epsg: int,
    poles: gpd.GeoDataFrame,
    pole_xy: Dict[str, Point],
    existing_ids: Set[str],
    pole_ids_all_current: List[str],
    pole_pts_all_current: List[Point],
    pole_index_pack_all: Any,
    net_rows_out: List[Dict[str, Any]],
    feeder_segments_no_cross: List[LineString],
    selected_edge_rows: List[Dict[str, Any]],
    node_map: Dict[str, Dict[str, Any]],
    root_node_ids: Set[str],
    pole_spac: float,
    min_sep_m: float,
    min_line_snap_dist: float,
    no_go_union: Any,
    road_primary_corridor: Any,
    road_outer_corridor: Any,
    road_outside_forbidden: bool,
    geometry_tolerance_m: float = 0.05,
    attach_root_default: int = 1,
    attach_backbone_default: str = "T001",
) -> Tuple[gpd.GeoDataFrame, List[Dict[str, Any]], Dict[str, Point], Any, int, int, List[Dict[str, Any]], Dict[str, int]]:
    added_poles = 0
    added_lines = 0
    materialization_reject_stats: Dict[str, int] = {}
    materialized_edge_rows: List[Dict[str, Any]] = []
    materialized_eids: Set[str] = set()

    selected_edge_lookup: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for er in selected_edge_rows:
        a0 = str(er.get("u", "")).strip()
        b0 = str(er.get("v", "")).strip()
        if not a0 or not b0 or a0 == b0:
            continue
        k0 = (a0, b0) if a0 <= b0 else (b0, a0)
        if k0 not in selected_edge_lookup:
            selected_edge_lookup[k0] = er

    # Build adjacency and orient tree away from roots.
    adj: Dict[str, Set[str]] = {}
    for er in selected_edge_rows:
        a = str(er.get("u", "")).strip()
        b = str(er.get("v", "")).strip()
        if not a or not b or a == b:
            continue
        adj.setdefault(a, set()).add(b)
        adj.setdefault(b, set()).add(a)

    parent: Dict[str, Optional[str]] = {}
    order_edges: List[Tuple[str, str]] = []
    root_queue = sorted([r for r in root_node_ids if r in adj])
    q: List[str] = list(root_queue)
    seen: Set[str] = set(q)
    for r in q:
        parent[r] = None
    while q:
        x = q.pop(0)
        for nb in sorted(list(adj.get(x, set()))):
            if nb in seen:
                continue
            seen.add(nb)
            parent[nb] = x
            order_edges.append((x, nb))
            q.append(nb)

    node_end_pid: Dict[str, str] = {}
    node_end_pt: Dict[str, Point] = {}

    # Root endpoints map to existing trunk poles, or selected virtual trunk taps.
    all_ids = poles["pole_id"].astype(str).tolist()
    all_pts = [_as_point(g) for g in poles.geometry.tolist()]
    idx_all = _build_point_index(all_pts)
    for rid in root_queue:
        rp = _as_point(node_map.get(rid, {}).get("pt"))
        if not _is_finite_point(rp):
            continue
        root_rec = node_map.get(rid, {})
        if bool(root_rec.get("is_virtual_trunk_tap", False)):
            poles, pid, tap_pt, pole_index_pack_all = _rpcst_materialize_virtual_trunk_tap_root(
                root_pt=rp,
                poles=poles,
                pole_xy=pole_xy,
                existing_ids=existing_ids,
                pole_ids_all_current=pole_ids_all_current,
                pole_pts_all_current=pole_pts_all_current,
                pole_index_pack_all=pole_index_pack_all,
                net_rows_out=net_rows_out,
                geometry_tolerance_m=float(geometry_tolerance_m),
                materialization_reject_stats=materialization_reject_stats,
            )
            if pid:
                node_end_pid[rid] = str(pid)
                node_end_pt[rid] = tap_pt
            all_ids = poles["pole_id"].astype(str).tolist()
            all_pts = [_as_point(g) for g in poles.geometry.tolist()]
            idx_all = _build_point_index(all_pts)
            continue
        ni, d = _nearest_point_idx(rp, idx_all, all_pts)
        if int(ni) >= 0 and math.isfinite(float(d)):
            pid = str(all_ids[int(ni)])
            node_end_pid[rid] = pid
            node_end_pt[rid] = all_pts[int(ni)]

    for a, b in order_edges:
        if a not in node_end_pid:
            continue
        start_pid = str(node_end_pid[a])
        start_pt = node_end_pt[a]
        end_pt = _as_point(node_map.get(b, {}).get("pt"))
        if not (_is_finite_point(start_pt) and _is_finite_point(end_pt)):
            _bump_counter(materialization_reject_stats, "invalid_path_endpoint")
            continue

        ok, poles, end_pid, end_pt2, add_p, add_l, pole_index_pack_all = _materialize_feeder_edge(
            start_pid=str(start_pid),
            start_pt=start_pt,
            end_pt=end_pt,
            attach_backbone=str(attach_backbone_default),
            attach_root=int(attach_root_default),
            pole_spac=float(pole_spac),
            min_sep_m=float(min_sep_m),
            min_line_snap_dist=float(min_line_snap_dist),
            no_go_strict=no_go_union,
            road_primary_corridor=road_primary_corridor,
            road_outer_corridor=road_outer_corridor,
            road_outside_forbidden=bool(road_outside_forbidden),
            existing_ids=existing_ids,
            poles=poles,
            pole_xy=pole_xy,
            pole_ids_all_current=pole_ids_all_current,
            pole_pts_all_current=pole_pts_all_current,
            pole_index_pack_all=pole_index_pack_all,
            net_rows_out=net_rows_out,
            feeder_segments_no_cross=feeder_segments_no_cross,
            rejection_stats=materialization_reject_stats,
        )
        if not ok:
            _bump_counter(materialization_reject_stats, "edge_materialization_failed")
            continue
        node_end_pid[b] = str(end_pid)
        node_end_pt[b] = end_pt2
        added_poles += int(add_p)
        added_lines += int(add_l)

        ek = (a, b) if a <= b else (b, a)
        er = selected_edge_lookup.get(ek)
        if er is not None:
            eid = str(er.get("edge_id", "")).strip()
            if eid and eid not in materialized_eids:
                materialized_eids.add(eid)
                materialized_edge_rows.append(er)

    return (
        poles,
        net_rows_out,
        pole_xy,
        pole_index_pack_all,
        int(added_poles),
        int(added_lines),
        materialized_edge_rows,
        materialization_reject_stats,
    )


def _normalize_feeder_generation_mode(value: Any) -> str:
    s = str(value or "").strip().upper().replace("-", "_").replace(" ", "_")
    if s in {"DENSITY", "DENSITY_SPINE", "DENSITY_CORRIDOR", "SERVICE_RADIUS", "SERVICE_RADIUS_SPINE"}:
        return "DENSITY_SPINE"
    return "RPCST_C"


def _density_spine_root_pole_id(root_id: str) -> str:
    rid = str(root_id or "").strip()
    return rid[2:] if rid.startswith("R_") else rid


def _density_spine_reachable_poles(
    net_rows_out: List[Dict[str, Any]],
    root_pole_ids: Set[str],
) -> Set[str]:
    adj: Dict[str, Set[str]] = {}
    for rr in net_rows_out:
        lk = str(rr.get("ln_kind", "") or rr.get("ln_type", "")).strip().upper()
        if lk not in {"TRUNK", "FEEDER"}:
            continue
        a = str(rr.get("from_id", "")).strip()
        b = str(rr.get("to_id", "")).strip()
        if not a or not b or a == b:
            continue
        adj.setdefault(a, set()).add(b)
        adj.setdefault(b, set()).add(a)
    return _bfs_from_seeds(adj, set(root_pole_ids))


def _density_spine_polyline(points: List[Point]) -> Optional[LineString]:
    coords: List[Tuple[float, float]] = []
    last_xy: Optional[Tuple[float, float]] = None
    for p in points:
        if not _is_finite_point(p):
            continue
        xy = (float(p.x), float(p.y))
        if last_xy is not None and math.hypot(xy[0] - last_xy[0], xy[1] - last_xy[1]) <= 1e-9:
            continue
        coords.append(xy)
        last_xy = xy
    if len(coords) < 2:
        return None
    return LineString(coords)


def _density_spine_path_segments(points: List[Point]) -> List[LineString]:
    clean: List[Point] = []
    for p in points:
        if not _is_finite_point(p):
            continue
        if clean and float(clean[-1].distance(p)) <= 1e-9:
            continue
        clean.append(Point(float(p.x), float(p.y)))
    out: List[LineString] = []
    for a, b in zip(clean[:-1], clean[1:]):
        if float(a.distance(b)) <= 1e-9:
            continue
        out.append(LineString([(float(a.x), float(a.y)), (float(b.x), float(b.y))]))
    return out


def _density_spine_polyline_step_points(
    points: List[Point],
    step: float,
    tol_frac: float = 0.10,
) -> List[Point]:
    out: List[Point] = []
    clean: List[Point] = []
    for p in points:
        if not _is_finite_point(p):
            continue
        if clean and float(clean[-1].distance(p)) <= 1e-9:
            continue
        clean.append(Point(float(p.x), float(p.y)))
    for a, b in zip(clean[:-1], clean[1:]):
        out.extend(_even_step_points(a, b, step, tol_frac=tol_frac))
    return out


def _density_spine_segment_after_distance(seg: LineString, start_dist_m: float) -> Optional[LineString]:
    try:
        if seg is None or seg.is_empty:
            return None
        coords = list(seg.coords)
        if len(coords) < 2:
            return None
        a = Point(float(coords[0][0]), float(coords[0][1]))
        b = Point(float(coords[-1][0]), float(coords[-1][1]))
        seg_len = float(seg.length or 0.0)
        if seg_len <= 1e-9:
            return None
        d0 = max(0.0, float(start_dist_m))
        if d0 <= 1e-9:
            return seg
        if d0 >= seg_len - 1e-9:
            return None
        t = d0 / seg_len
        mid = Point(
            float(a.x + (b.x - a.x) * t),
            float(a.y + (b.y - a.y) * t),
        )
        return LineString([(float(mid.x), float(mid.y)), (float(b.x), float(b.y))])
    except Exception:
        return None


def _density_spine_project_fraction(a: Point, b: Point, p: Point) -> float:
    try:
        dx = float(b.x - a.x)
        dy = float(b.y - a.y)
        den = dx * dx + dy * dy
        if den <= 1e-12:
            return 0.0
        return float(((float(p.x - a.x) * dx) + (float(p.y - a.y) * dy)) / den)
    except Exception:
        return 0.0


def _density_spine_parallel_shadow_stats(
    *,
    path_points: List[Point],
    trunk_segments: List[LineString],
    buffer_m: float,
    gate_m: float,
    parallel_limit_deg: float,
) -> Dict[str, float]:
    shadow_len_m = 0.0
    gated_len_m = 0.0
    walked_m = 0.0
    if float(buffer_m) <= 0.0 or not trunk_segments:
        return {"shadow_length_m": 0.0, "shadow_ratio": 0.0, "gated_length_m": 0.0}
    for seg in _density_spine_path_segments(path_points):
        seg_len = float(seg.length or 0.0)
        if seg_len <= 1e-9:
            continue
        trim_start = max(0.0, float(gate_m) - float(walked_m))
        walked_m += seg_len
        active_seg = _density_spine_segment_after_distance(seg, trim_start)
        if active_seg is None or active_seg.is_empty:
            continue
        active_len = float(active_seg.length or 0.0)
        if active_len <= 1e-9:
            continue
        gated_len_m += active_len
        for trunk_seg in trunk_segments:
            try:
                if float(active_seg.distance(trunk_seg)) > float(buffer_m) + 1e-9:
                    continue
                if float(_parallel_bearing_delta_deg(active_seg, trunk_seg)) > float(parallel_limit_deg) + 1e-9:
                    continue
                shadow_len_m += active_len
                break
            except Exception:
                continue
    ratio = (shadow_len_m / gated_len_m) if gated_len_m > 1e-9 else 0.0
    return {
        "shadow_length_m": float(shadow_len_m),
        "shadow_ratio": float(ratio),
        "gated_length_m": float(gated_len_m),
    }


def _density_spine_prune_unrooted_state(
    *,
    poles: gpd.GeoDataFrame,
    net_rows_out: List[Dict[str, Any]],
    root_pole_ids: Set[str],
) -> Tuple[gpd.GeoDataFrame, List[Dict[str, Any]], Dict[str, Any]]:
    report = {
        "removed_feeder_edges": 0,
        "removed_poles": 0,
        "reachable_pole_ids": [],
    }
    if not root_pole_ids or not net_rows_out:
        return poles, list(net_rows_out), report

    reachable = _density_spine_reachable_poles(net_rows_out, root_pole_ids)
    if reachable:
        report["reachable_pole_ids"] = sorted(str(x) for x in reachable if str(x).strip())

    keep_rows: List[Dict[str, Any]] = []
    referenced_ids: Set[str] = set()
    for rr in net_rows_out:
        lk = str(rr.get("ln_kind", "") or rr.get("ln_type", "")).strip().upper()
        a = str(rr.get("from_id", "")).strip()
        b = str(rr.get("to_id", "")).strip()
        keep = True
        if lk == "FEEDER" and a and b:
            keep = (a in reachable) and (b in reachable)
            if not keep:
                report["removed_feeder_edges"] = int(report["removed_feeder_edges"]) + 1
        if keep:
            keep_rows.append(rr)
            if a:
                referenced_ids.add(a)
            if b:
                referenced_ids.add(b)

    if poles is None or poles.empty or "pole_id" not in poles.columns:
        return poles, keep_rows, report

    keep_mask: List[bool] = []
    for pid, role in zip(
        poles["pole_id"].astype(str).tolist(),
        poles.get("pole_role", pd.Series([""] * len(poles))).astype(str).tolist(),
    ):
        pid_s = str(pid).strip()
        role_s = str(role).strip().upper()
        keep = (pid_s in referenced_ids) or (pid_s in root_pole_ids) or (role_s == "TRUNK")
        if not keep and pid_s:
            report["removed_poles"] = int(report["removed_poles"]) + 1
        keep_mask.append(bool(keep))
    return poles.loc[keep_mask].copy(), keep_rows, report


def _density_spine_node_map_from_poles(
    poles: gpd.GeoDataFrame,
    root_pole_ids: Set[str],
) -> Dict[str, Dict[str, Any]]:
    node_map: Dict[str, Dict[str, Any]] = {}
    if poles is None or poles.empty or "pole_id" not in poles.columns:
        return node_map
    for pid, geom in zip(poles["pole_id"].astype(str).tolist(), poles.geometry.tolist()):
        pid_s = str(pid).strip()
        pt = _as_point(geom)
        if not pid_s or not _is_finite_point(pt):
            continue
        node_map[pid_s] = {
            "node_id": pid_s,
            "pt": Point(float(pt.x), float(pt.y)),
            "is_root": pid_s in root_pole_ids,
            "is_tap_allowed": True,
        }
    return node_map


def _density_spine_selected_tap_ids(
    net_rows_out: List[Dict[str, Any]],
    root_pole_ids: Set[str],
) -> Set[str]:
    selected_tap_nodes = set(str(x).strip() for x in root_pole_ids if str(x).strip())
    reachable = _density_spine_reachable_poles(net_rows_out, root_pole_ids)
    selected_tap_nodes.update(str(x).strip() for x in reachable if str(x).strip())
    for rr in net_rows_out:
        lk = str(rr.get("ln_kind", "") or rr.get("ln_type", "")).strip().upper()
        if lk not in {"TRUNK", "FEEDER"}:
            continue
        for key in ("from_id", "to_id"):
            pid = str(rr.get(key, "")).strip()
            if pid:
                selected_tap_nodes.add(pid)
    return selected_tap_nodes


def _density_spine_network_segments(net_rows_out: List[Dict[str, Any]]) -> List[LineString]:
    out: List[LineString] = []
    for rr in net_rows_out:
        lk = str(rr.get("ln_kind", "") or rr.get("ln_type", "")).strip().upper()
        if lk not in {"TRUNK", "FEEDER"}:
            continue
        geom = rr.get("geometry")
        if isinstance(geom, LineString) and (not geom.is_empty):
            out.append(geom)
    return out


def _density_spine_finalize_assignments(
    *,
    cust_tbl: pd.DataFrame,
    node_map: Dict[str, Dict[str, Any]],
    root_node_ids: Set[str],
    selected_tap_nodes: Set[str],
    service_range_m: float,
    geometry_tolerance_m: float,
    cost_service_per_m: float,
    cost_tap_connection: float,
    forbidden_union: Any,
    max_customers_per_tap: int,
    network_segments: List[LineString],
    seed_assignments: Optional[Dict[str, Dict[str, Any]]] = None,
) -> Dict[str, Dict[str, Any]]:
    selected_tap_ids = {
        str(nid).strip()
        for nid in selected_tap_nodes
        if str(nid).strip() and str(nid).strip() in node_map
    }
    filtered_node_map = {str(nid): node_map[str(nid)] for nid in sorted(selected_tap_ids)}
    cust_to_taps, _tap_to_customers = _rpcst_build_service_candidates(
        cust_tbl=cust_tbl,
        node_map=filtered_node_map,
        service_range_m=float(service_range_m),
        geometry_tolerance_m=float(geometry_tolerance_m),
        cost_service_per_m=float(cost_service_per_m),
        cost_tap_connection=float(cost_tap_connection),
        forbidden_union=forbidden_union,
    )

    out: Dict[str, Dict[str, Any]] = {}
    cap = int(max_customers_per_tap or 0)
    if cap < 0:
        cap = 0
    tap_load: Dict[str, int] = {}
    accepted_service_geometries: List[LineString] = []

    for cid_seed, rec in (seed_assignments or {}).items():
        if not bool(rec.get("served", False)):
            continue
        tap_seed = str(rec.get("tap_node_id", "")).strip()
        if tap_seed:
            tap_load[tap_seed] = int(tap_load.get(tap_seed, 0)) + 1
        sg_seed = rec.get("service_geometry")
        if isinstance(sg_seed, LineString) and (not sg_seed.is_empty):
            accepted_service_geometries.append(sg_seed)

    rows = list(cust_tbl.itertuples(index=False))
    rows.sort(key=_rpcst_customer_priority_sort_key)
    for rr in rows:
        cid = str(getattr(rr, "customer_id", "")).strip()
        if not cid:
            continue
        if cid in (seed_assignments or {}) and bool((seed_assignments or {}).get(cid, {}).get("served", False)):
            out[cid] = dict((seed_assignments or {}).get(cid, {}))
            continue

        allowed = bool(getattr(rr, "connection_allowed", True))
        if not allowed:
            out[cid] = {
                "customer_id": cid,
                "served": False,
                "state": "UNSERVED_USER_EXCLUDED",
                "tap_node_id": "",
                "service_len_m": None,
                "service_cost": None,
                "service_geometry": None,
            }
            continue

        valid_sel = list(cust_to_taps.get(cid, []))
        valid_sel.sort(
            key=lambda c: (
                float(c.get("service_cost", 1e18)),
                float(c.get("service_len_m", 1e18)),
                str(c.get("tap_node_id", "")),
            )
        )
        if not valid_sel:
            out[cid] = {
                "customer_id": cid,
                "served": False,
                "state": "UNSERVED_NO_VALID_TAP",
                "tap_node_id": "",
                "service_len_m": None,
                "service_cost": None,
                "service_geometry": None,
            }
            continue

        best = None
        capacity_blocked = False
        geometry_blocked = False
        for cand in valid_sel:
            tap = str(cand.get("tap_node_id", "")).strip()
            if not tap:
                continue
            if cap > 0 and int(tap_load.get(tap, 0)) >= cap:
                capacity_blocked = True
                continue
            tap_pt = _as_point(filtered_node_map.get(tap, {}).get("pt"))
            svc_geom = cand.get("service_geometry")
            if not isinstance(svc_geom, LineString) or svc_geom.is_empty or not _is_finite_point(tap_pt):
                geometry_blocked = True
                continue
            if _density_spine_service_drop_conflicts(
                service_geom=svc_geom,
                tap_pt=tap_pt,
                network_segments=network_segments,
                accepted_service_geometries=accepted_service_geometries,
                geometry_tolerance_m=float(geometry_tolerance_m),
            ):
                geometry_blocked = True
                continue
            best = cand
            break

        if best is None:
            state = "UNSERVED_NO_VALID_TAP"
            if geometry_blocked:
                state = "UNSERVED_BLOCKED_BY_CONSTRAINT"
            elif capacity_blocked:
                state = "UNSERVED_POLE_CAPACITY"
            out[cid] = {
                "customer_id": cid,
                "served": False,
                "state": state,
                "tap_node_id": "",
                "service_len_m": None,
                "service_cost": None,
                "service_geometry": None,
            }
            continue

        tap = str(best.get("tap_node_id", "")).strip()
        if tap:
            tap_load[tap] = int(tap_load.get(tap, 0)) + 1
        sg = best.get("service_geometry")
        if isinstance(sg, LineString) and (not sg.is_empty):
            accepted_service_geometries.append(sg)
        out[cid] = {
            "customer_id": cid,
            "served": True,
            "state": "SERVED_BY_TRUNK" if tap in root_node_ids else "SERVED_BY_NEW_FEEDER",
            "tap_node_id": tap,
            "service_len_m": float(best.get("service_len_m", 0.0) or 0.0),
            "service_cost": float(best.get("service_cost", 0.0) or 0.0),
            "service_geometry": sg,
        }
    return out


def _density_spine_status_from_actual_poles(
    *,
    cust_tbl: pd.DataFrame,
    poles: gpd.GeoDataFrame,
    net_rows_out: List[Dict[str, Any]],
    root_pole_ids: Set[str],
    service_range_m: float,
    geometry_tolerance_m: float,
    cost_service_per_m: float,
    cost_tap_connection: float,
    forbidden_union: Any,
    max_customers_per_tap: int,
    seed_assignments: Optional[Dict[str, Dict[str, Any]]] = None,
) -> Dict[str, Dict[str, Any]]:
    node_map = _density_spine_node_map_from_poles(poles, root_pole_ids)
    selected_tap_nodes = _density_spine_selected_tap_ids(net_rows_out, root_pole_ids)
    if not selected_tap_nodes:
        selected_tap_nodes = set(node_map.keys())
    return _density_spine_finalize_assignments(
        cust_tbl=cust_tbl,
        node_map=node_map,
        root_node_ids=set(root_pole_ids),
        selected_tap_nodes=selected_tap_nodes,
        service_range_m=float(service_range_m),
        geometry_tolerance_m=float(geometry_tolerance_m),
        cost_service_per_m=float(cost_service_per_m),
        cost_tap_connection=float(cost_tap_connection),
        forbidden_union=forbidden_union,
        max_customers_per_tap=int(max_customers_per_tap),
        network_segments=_density_spine_network_segments(net_rows_out),
        seed_assignments=seed_assignments,
    )


def _density_spine_run_planner(
    ctx: Dict[str, Any],
    epsg: int,
    params: Dict[str, Any],
    cust: gpd.GeoDataFrame,
    poles: gpd.GeoDataFrame,
    trunk_rows: List[Dict[str, Any]],
    feeder_rows_existing: List[Dict[str, Any]],
    pole_spac: float,
    max_cust_per_pole: int,
    max_svc_m: float,
    svc_allow_m: float,
    min_sep_m: float,
    min_line_snap_dist: float,
    min_angle_deg: float,
    road_primary_corridor: Any,
    road_outer_corridor: Any,
    road_outside_forbidden: bool,
) -> Dict[str, Any]:
    if int(epsg) <= 0:
        raise ValueError("DENSITY_SPINE: missing/invalid projected EPSG.")
    if cust is None or cust.empty:
        raise ValueError("DENSITY_SPINE: customer layer is empty.")
    if poles is None or poles.empty:
        raise ValueError("DENSITY_SPINE: poles layer is empty.")
    if not trunk_rows:
        raise ValueError("DENSITY_SPINE: trunk network is empty.")
    if int(max_cust_per_pole) <= 0:
        raise ValueError("DENSITY_SPINE: max_cust_per_pole must be > 0.")

    mode_notes: List[str] = []

    def _cfg(name: str, default: Any) -> Any:
        if isinstance(params, dict) and name in params:
            return params.get(name)
        return ctx.get(name, default)

    geometry_tolerance_m = float(_cfg("geometry_tolerance_m", 0.05) or 0.05)
    geometry_tolerance_m = max(0.01, float(geometry_tolerance_m))
    service_range_m = float(max_svc_m)
    if service_range_m <= 0.0:
        raise ValueError("DENSITY_SPINE: max_svc_m must be > 0.")
    service_limit_m = float(service_range_m + max(0.0, float(svc_allow_m)))

    search_radius_m = float(_cfg("density_spine_search_radius_m", 0.0) or 0.0)
    if search_radius_m <= 0.0:
        search_radius_m = float(service_range_m)
        mode_notes.append(f"density_spine_search_radius_m<=0; using max_svc_m={service_range_m:.2f}m")
    search_radius_m = max(1.0, float(search_radius_m))

    sample_step_m = float(_cfg("density_spine_step_m", 0.0) or 0.0)
    if sample_step_m <= 0.0:
        sample_step_m = max(5.0, min(float(pole_spac), float(service_range_m)) / 2.0)
    sample_step_m = max(1.0, float(sample_step_m))

    min_customers_per_tap = int(_cfg("min_customers_per_tap", 2) or 2)
    min_customers_per_tap = max(1, int(min_customers_per_tap))
    min_branch_customers = int(_cfg("density_spine_min_branch_customers", 0) or 0)
    if min_branch_customers <= 0:
        min_branch_customers = min_customers_per_tap
    min_branch_customers = max(1, int(min_branch_customers))

    max_branch_len_m = float(_cfg("density_spine_max_branch_length_m", 0.0) or 0.0)
    max_branch_len_m = max(0.0, float(max_branch_len_m))
    target_limit = int(_cfg("density_spine_candidate_targets_per_root", 80) or 80)
    target_limit = max(1, int(target_limit))
    target_scan_cap = int(_cfg("density_spine_candidate_target_scan_cap", 16) or 16)
    target_scan_cap = max(1, int(target_scan_cap))
    effective_target_limit = min(int(target_limit), int(target_scan_cap))
    candidate_root_limit = int(_cfg("density_spine_candidate_roots_per_iteration", 24) or 24)
    candidate_root_limit = max(1, int(candidate_root_limit))
    viable_candidates_per_root_cap = int(_cfg("density_spine_viable_candidates_per_root_cap", 6) or 6)
    viable_candidates_per_root_cap = max(1, int(viable_candidates_per_root_cap))
    road_detour_factor = float(_cfg("density_spine_road_detour_factor", 1.6) or 1.6)
    road_detour_factor = max(1.0, float(road_detour_factor))

    coverage_mode = str(_cfg("coverage_mode", "prize") or "prize").strip().lower()
    if coverage_mode in {"coverage_target", "target_coverage"}:
        coverage_mode = "target"
    if coverage_mode not in {"prize", "target"}:
        coverage_mode = "prize"
    default_target_coverage = float(_cfg("rpcst_default_target_coverage", 0.85) or 0.85)
    default_target_coverage = max(0.01, min(1.0, float(default_target_coverage)))
    minimum_coverage_target = _cfg("minimum_coverage_target", None)
    try:
        minimum_coverage_target = None if minimum_coverage_target in ("", None) else float(minimum_coverage_target)
    except Exception:
        minimum_coverage_target = None
    if coverage_mode == "target":
        if minimum_coverage_target is None or float(minimum_coverage_target) <= 0.0:
            minimum_coverage_target = float(default_target_coverage)
            mode_notes.append(
                f"minimum_coverage_target<=0; using default target {float(default_target_coverage):.2f}"
            )
        else:
            minimum_coverage_target = max(0.01, min(1.0, float(minimum_coverage_target)))

    cost_feeder_per_m = float(_cfg("cost_feeder_per_m", 1.0) or 1.0)
    cost_service_per_m = float(_cfg("cost_service_per_m", _cfg("rpcst_service_cost_per_m", 1.0)) or 1.0)
    cost_new_pole = float(_cfg("cost_new_pole", 0.35 * float(pole_spac)) or (0.35 * float(pole_spac)))
    cost_tap_connection = float(_cfg("cost_tap_connection", _cfg("rpcst_tap_connection_cost", 0.25 * float(pole_spac))) or (0.25 * float(pole_spac)))
    cost_branch_connection = float(_cfg("cost_branch_connection", 0.20 * float(pole_spac)) or (0.20 * float(pole_spac)))
    budget_limit = float(_cfg("max_budget_cost", 0.0) or 0.0)
    max_total_feeder_length_m = float(_cfg("max_total_feeder_length_m", 0.0) or 0.0)
    max_feeders = int(_cfg("max_number_of_feeders", 0) or 0)
    max_feeders = max(0, int(max_feeders))
    max_branches = int(_cfg("density_spine_max_branches", 0) or 0)
    max_branches = max(0, int(max_branches))
    if max_branches <= 0 and max_feeders > 0:
        max_branches = int(max_feeders)
    max_taps_per_root = int(_cfg("max_taps_per_root", 10) or 10)
    max_taps_per_root = max(1, int(max_taps_per_root))
    max_feeders_per_trunk_pole = int(_cfg("max_feeders_per_trunk_pole", 4) or 4)
    max_feeders_per_trunk_pole = max(1, int(max_feeders_per_trunk_pole))
    per_root_branch_cap = max(1, min(int(max_taps_per_root), int(max_feeders_per_trunk_pole)))
    feeder_road_mode = str(_cfg("feeder_road_mode", "CROW_FLIES") or "CROW_FLIES").strip().upper()
    if feeder_road_mode != "ROAD_CONSTRAINED":
        road_outside_forbidden = False
        road_primary_corridor = None
        road_outer_corridor = None

    forbidden_union = _rpcst_collect_forbidden_zones(ctx, epsg)
    trunk_graph, _trunk_comps = _trunk_graph_components(trunk_rows)
    allowed_trunk_pole_ids = set(str(x) for x in trunk_graph.nodes())
    root_nodes = _rpcst_build_trunk_roots(
        ctx=ctx,
        poles=poles,
        trunk_rows=trunk_rows,
        pole_spac=float(pole_spac),
        service_range_m=float(service_range_m),
        geometry_tolerance_m=float(geometry_tolerance_m),
        allowed_trunk_pole_ids=allowed_trunk_pole_ids,
    )
    if not root_nodes:
        raise RuntimeError("DENSITY_SPINE: no existing trunk poles are available as feeder roots.")
    root_pole_ids = set(_density_spine_root_pole_id(rid) for rid in root_nodes.keys())
    for rid, rec in root_nodes.items():
        rec["pole_id"] = _density_spine_root_pole_id(rid)

    ctx["enforce_rooted_service_validation"] = 1
    if isinstance(params, dict):
        params["enforce_rooted_service_validation"] = 1

    clear_connection_branch_m = float(_cfg("feeder_max_edge_m", 0.0) or 0.0)
    if clear_connection_branch_m <= 0.0:
        clear_connection_branch_m = max(float(service_range_m), float(pole_spac))
        mode_notes.append(
            f"feeder_max_edge_m<=0; using clear-connection branch limit {float(clear_connection_branch_m):.2f}m"
        )
    clear_connection_branch_m = max(float(min_sep_m) * 2.0, float(clear_connection_branch_m))
    candidate_root_demand_radius_m = float(_cfg("density_spine_root_demand_radius_m", 0.0) or 0.0)
    if candidate_root_demand_radius_m <= 0.0:
        candidate_root_demand_radius_m = max(
            float(search_radius_m),
            float(clear_connection_branch_m),
            1.5 * float(service_range_m),
            2.0 * float(pole_spac),
        )
        mode_notes.append(
            "density_spine_root_demand_radius_m<=0; using "
            f"{float(candidate_root_demand_radius_m):.2f}m to shortlist active feeder roots"
        )
    candidate_root_demand_radius_m = max(1.0, float(candidate_root_demand_radius_m))
    user_trunk_enabled = bool(_as_bool_flag(_cfg("user_trunk_enabled", False), False))
    root_spacing_m = float(_cfg("density_spine_root_spacing_m", 0.0) or 0.0)
    if root_spacing_m <= 0.0:
        if user_trunk_enabled:
            root_spacing_m = max(float(pole_spac), min(1.5 * float(pole_spac), 0.75 * float(candidate_root_demand_radius_m)))
            mode_notes.append(
                "density_spine_root_spacing_m<=0 with user trunk enabled; using "
                f"{float(root_spacing_m):.2f}m shortlist spacing between adjacent trunk roots"
            )
        else:
            root_spacing_m = 0.0

    avoid_trunk_m = float(_cfg("avoid_trunk_m", 0.0) or 0.0)
    if avoid_trunk_m <= 1.0:
        derived_avoid = max(float(avoid_trunk_m), min(20.0, max(6.0, 0.35 * float(pole_spac))))
        if derived_avoid > avoid_trunk_m + 1e-9:
            mode_notes.append(
                f"avoid_trunk_m<=1; using effective trunk-shadow buffer {float(derived_avoid):.2f}m for DENSITY_SPINE"
            )
        avoid_trunk_m = derived_avoid
    avoid_trunk_m = max(0.0, float(avoid_trunk_m))
    avoid_trunk_gate_m = float(
        _cfg("avoid_trunk_gate_m", max(5.0, 0.25 * float(pole_spac))) or max(5.0, 0.25 * float(pole_spac))
    )
    avoid_trunk_gate_m = max(0.0, float(avoid_trunk_gate_m))
    trunk_shadow_parallel_limit_deg = max(10.0, min(35.0, 180.0 - float(min_angle_deg) + 10.0))
    trunk_shadow_penalty_weight = 1.5
    trunk_segments = [
        gg
        for gg in [rr.get("geometry") for rr in trunk_rows]
        if isinstance(gg, LineString) and (not gg.is_empty)
    ]

    cust_tbl = _rpcst_customer_table(cust)
    root_service_candidates, _root_tap_to_customers = _rpcst_build_service_candidates(
        cust_tbl=cust_tbl,
        node_map=root_nodes,
        service_range_m=float(service_limit_m),
        geometry_tolerance_m=float(geometry_tolerance_m),
        cost_service_per_m=float(cost_service_per_m),
        cost_tap_connection=float(cost_tap_connection),
        forbidden_union=forbidden_union,
    )
    preassignments, served_by_trunk = _rpcst_assign_trunk_served(
        cust_tbl=cust_tbl,
        cust_to_taps=root_service_candidates,
        root_node_ids=set(root_nodes.keys()),
        max_customers_per_tap=int(max_cust_per_pole),
    )

    eligible_ids: Set[str] = set(
        str(getattr(rr, "customer_id", "")).strip()
        for rr in cust_tbl.itertuples(index=False)
        if bool(getattr(rr, "connection_allowed", True)) and str(getattr(rr, "customer_id", "")).strip()
    )
    served_ids: Set[str] = set(str(cid) for cid in served_by_trunk)
    current_served_status: Dict[str, Dict[str, Any]] = {
        str(cid): dict(rec)
        for cid, rec in preassignments.items()
        if bool(rec.get("served", False))
    }
    customer_rows = list(cust_tbl.itertuples(index=False))
    customer_rows.sort(key=_rpcst_customer_priority_sort_key)

    point_by_customer: Dict[str, Point] = {}
    row_by_customer: Dict[str, Any] = {}
    for rr in customer_rows:
        cid = str(getattr(rr, "customer_id", "")).strip()
        cp = _as_point(getattr(rr, "geometry", None))
        if cid and _is_finite_point(cp):
            point_by_customer[cid] = Point(float(cp.x), float(cp.y))
            row_by_customer[cid] = rr

    density_by_customer: Dict[str, int] = {}
    eligible_points = [(cid, pt) for cid, pt in point_by_customer.items() if cid in eligible_ids]
    for cid, pt in eligible_points:
        count = 0
        for _other_cid, other_pt in eligible_points:
            try:
                if float(pt.distance(other_pt)) <= float(search_radius_m) + 1e-9:
                    count += 1
            except Exception:
                continue
        density_by_customer[cid] = int(count)

    base_customer_prize = float(_cfg("rpcst_base_customer_prize", _cfg("rpcst_prize_per_customer", 100.0)) or 100.0)
    prize_per_peak_kw = float(_cfg("rpcst_prize_per_peak_kw", 25.0) or 25.0)
    prize_per_monthly_kwh = float(_cfg("rpcst_prize_per_monthly_kwh", 0.0) or 0.0)
    must_serve_prize = float(_cfg("rpcst_must_serve_prize", 1e9) or 1e9)
    priority_bonus = {
        "normal": 0.0,
        "low": -0.25 * base_customer_prize,
        "high": 1.0 * base_customer_prize,
        "anchor": 3.0 * base_customer_prize,
        "critical": 5.0 * base_customer_prize,
    }
    prize_by_customer: Dict[str, float] = {}
    must_serve_set: Set[str] = set()
    for rr in customer_rows:
        cid = str(getattr(rr, "customer_id", "")).strip()
        if not cid:
            continue
        prize_by_customer[cid] = _rpcst_customer_prize(
            row=pd.Series(rr._asdict()),
            base_customer_prize=float(base_customer_prize),
            prize_per_peak_kw=float(prize_per_peak_kw),
            prize_per_monthly_kwh=float(prize_per_monthly_kwh),
            priority_bonus_map=priority_bonus,
            must_serve_prize=float(must_serve_prize),
        )
        if bool(getattr(rr, "must_serve", False)):
            must_serve_set.add(cid)

    pole_ids_all = poles["pole_id"].astype(str).tolist()
    pole_pts_all = [_as_point(g) for g in poles.geometry.tolist()]
    pole_xy = {pid: pt for pid, pt in zip(pole_ids_all, pole_pts_all)}
    existing_ids = set(pole_ids_all)
    pole_ids_all_current = list(pole_ids_all)
    pole_pts_all_current = [Point(float(p.x), float(p.y)) if _is_finite_point(p) else p for p in pole_pts_all]
    pole_index_pack_all = _build_point_index(pole_pts_all_current)
    net_rows_out: List[Dict[str, Any]] = list(trunk_rows) + list(feeder_rows_existing)
    poles, net_rows_out, initial_cleanup = _density_spine_prune_unrooted_state(
        poles=poles,
        net_rows_out=net_rows_out,
        root_pole_ids=set(root_pole_ids),
    )
    if int(initial_cleanup.get("removed_feeder_edges", 0) or 0) > 0 or int(initial_cleanup.get("removed_poles", 0) or 0) > 0:
        mode_notes.append(
            "Removed stale unrooted feeder remnants before density-spine planning "
            f"(edges={int(initial_cleanup.get('removed_feeder_edges', 0) or 0)}, "
            f"poles={int(initial_cleanup.get('removed_poles', 0) or 0)})."
        )
    pole_ids_all = poles["pole_id"].astype(str).tolist()
    pole_pts_all = [_as_point(g) for g in poles.geometry.tolist()]
    pole_xy = {pid: pt for pid, pt in zip(pole_ids_all, pole_pts_all)}
    existing_ids = set(pole_ids_all)
    pole_ids_all_current = list(pole_ids_all)
    pole_pts_all_current = [Point(float(p.x), float(p.y)) if _is_finite_point(p) else p for p in pole_pts_all]
    pole_index_pack_all = _build_point_index(pole_pts_all_current)
    feeder_segments_no_cross: List[LineString] = []
    for rr in net_rows_out:
        if str(rr.get("ln_kind", "")).strip().upper() == "FEEDER":
            gg = rr.get("geometry")
            if isinstance(gg, LineString) and (not gg.is_empty):
                feeder_segments_no_cross.append(gg)

    initial_pole_count = int(len(poles))
    material_usage: Dict[str, float] = {
        "feeder_cable_m": 0.0,
        "feeder_poles": 0.0,
        "total_poles": float(max(0, int(initial_pole_count))),
    }
    material_reject_stats: Dict[str, int] = {}
    materialization_reject_stats: Dict[str, int] = {}
    root_branch_counts: Dict[str, int] = {}
    iteration_logs: List[Dict[str, Any]] = []
    candidate_diag_rows: List[Dict[str, Any]] = []
    rejected_diag_rows: List[Dict[str, Any]] = []
    branch_edges_for_report: List[Dict[str, Any]] = []
    stop_reason = "completed"
    total_feeder_length_m = 0.0
    total_incremental_cost = 0.0
    added_poles = 0
    added_lines = 0
    branch_count = 0

    def _coverage_ratio_now(extra_served: Optional[Set[str]] = None) -> float:
        s = set(served_ids)
        if extra_served:
            s.update(extra_served)
        return float(len([cid for cid in eligible_ids if cid in s])) / float(max(1, len(eligible_ids)))

    def _line_block_reason(line: LineString) -> str:
        if forbidden_union is not None and _rpcst_line_crosses_forbidden(line, forbidden_union):
            return "crosses_forbidden_zone"
        road_state = _segment_corridor_state(line, road_primary_corridor, road_outer_corridor)
        if bool(road_outside_forbidden) and road_state == "OUTSIDE":
            return "outside_road_corridor"
        return ""

    def _candidate_budget_exhausted(candidate_started_at: Optional[float]) -> bool:
        if candidate_started_at is None:
            return False
        try:
            now = time.time()
        except Exception:
            return False
        if max_runtime_s > 0.0 and (now - t0) > max_runtime_s:
            return True
        if candidate_time_cap_s > 0.0 and (now - float(candidate_started_at)) > float(candidate_time_cap_s):
            return True
        return False

    def _assign_candidate_customers(
        *,
        line: LineString,
        tap_points: List[Point],
        tap_ids: List[str],
        candidate_started_at: Optional[float] = None,
    ) -> Optional[Dict[str, Dict[str, Any]]]:
        assignments: Dict[str, Dict[str, Any]] = {}
        tap_load: Dict[str, int] = {}
        scan_points = [line.interpolate(0.0)]
        try:
            scan_points.extend(_even_step_points(_as_point(line.interpolate(0.0)), _as_point(line.interpolate(float(line.length))), float(sample_step_m)))
        except Exception:
            scan_points = [line.interpolate(0.0), line.interpolate(float(line.length))]
        thr = float(service_limit_m) + max(0.0, float(geometry_tolerance_m))
        network_segments = _density_spine_network_segments(net_rows_out) + [line]
        seeded_service_geometries = [
            rec.get("service_geometry")
            for rec in current_served_status.values()
            if isinstance(rec.get("service_geometry"), LineString) and (not rec.get("service_geometry").is_empty)
        ]
        for rr_idx, rr in enumerate(customer_rows, start=1):
            if rr_idx % 16 == 0 and _candidate_budget_exhausted(candidate_started_at):
                return None
            cid = str(getattr(rr, "customer_id", "")).strip()
            if not cid or cid in served_ids or cid not in eligible_ids:
                continue
            cp = point_by_customer.get(cid)
            if not _is_finite_point(cp):
                continue
            try:
                near_scan = any(float(cp.distance(sp)) <= float(search_radius_m) + 1e-9 for sp in scan_points if _is_finite_point(sp))
            except Exception:
                near_scan = False
            if not near_scan:
                continue
            cands: List[Tuple[float, str, Point, LineString]] = []
            for tap_idx, (tap_id, tap_pt) in enumerate(zip(tap_ids, tap_points), start=1):
                if tap_idx % 12 == 0 and _candidate_budget_exhausted(candidate_started_at):
                    return None
                if not _is_finite_point(tap_pt):
                    continue
                try:
                    d = float(cp.distance(tap_pt))
                except Exception:
                    d = float("inf")
                if not math.isfinite(d) or d > thr + 1e-9:
                    continue
                svc_geom = LineString([(float(tap_pt.x), float(tap_pt.y)), (float(cp.x), float(cp.y))])
                if forbidden_union is not None and _rpcst_line_crosses_forbidden(svc_geom, forbidden_union):
                    continue
                cands.append((float(d), str(tap_id), tap_pt, svc_geom))
            cands.sort(key=lambda item: (float(item[0]), str(item[1])))
            for d, tap_id, _tap_pt, svc_geom in cands:
                if int(tap_load.get(tap_id, 0)) >= int(max_cust_per_pole):
                    continue
                accepted_service_geometries = list(seeded_service_geometries)
                accepted_service_geometries.extend(
                    rec.get("service_geometry")
                    for rec in assignments.values()
                    if isinstance(rec.get("service_geometry"), LineString) and (not rec.get("service_geometry").is_empty)
                )
                if _density_spine_service_drop_conflicts(
                    service_geom=svc_geom,
                    tap_pt=_tap_pt,
                    network_segments=network_segments,
                    accepted_service_geometries=accepted_service_geometries,
                    geometry_tolerance_m=float(geometry_tolerance_m),
                ):
                    continue
                tap_load[tap_id] = int(tap_load.get(tap_id, 0)) + 1
                scost = float(d) * float(cost_service_per_m) + float(cost_tap_connection)
                assignments[cid] = {
                    "tap_node_id": str(tap_id),
                    "service_len_m": float(d),
                    "service_cost": float(scost),
                    "service_geometry": svc_geom,
                }
                break
        return assignments

    def _root_pole_id(root_id: str) -> str:
        rec = root_nodes.get(str(root_id), {})
        pid = str(rec.get("pole_id", "")).strip()
        if pid:
            return pid
        return _density_spine_root_pole_id(str(root_id))

    def _root_branch_cap(root_id: str) -> int:
        rec = root_nodes.get(str(root_id), {})
        node_type = str(rec.get("node_type", "trunk_root")).strip().lower()
        return int(per_root_branch_cap) if node_type == "trunk_root" else 1

    def _prioritized_root_ids() -> List[str]:
        ranked: List[Tuple[int, float, float, float, str]] = []
        unserved_customers = [str(cid) for cid in sorted(eligible_ids - served_ids)]
        for root_id in sorted(root_nodes.keys()):
            if int(root_branch_counts.get(root_id, 0)) >= int(_root_branch_cap(root_id)):
                continue
            root_pt = _as_point(root_nodes[root_id].get("pt"))
            if not _is_finite_point(root_pt):
                continue
            nearby_n = 0
            density_sum = 0.0
            prize_sum = 0.0
            nearest_dist = float("inf")
            for cid in unserved_customers:
                cp = point_by_customer.get(cid)
                if not _is_finite_point(cp):
                    continue
                try:
                    dist = float(root_pt.distance(cp))
                except Exception:
                    dist = float("inf")
                if not math.isfinite(dist):
                    continue
                if dist < nearest_dist:
                    nearest_dist = dist
                if max_branch_len_m > 0.0 and dist > max_branch_len_m + 1e-9:
                    continue
                if dist <= float(candidate_root_demand_radius_m) + 1e-9:
                    nearby_n += 1
                    density_sum += float(density_by_customer.get(cid, 1) or 1)
                    prize_sum += float(prize_by_customer.get(cid, 0.0) or 0.0)
            if nearby_n <= 0 and not math.isfinite(nearest_dist):
                continue
            ranked.append(
                (
                    -int(nearby_n),
                    -float(density_sum),
                    -float(prize_sum),
                    float(nearest_dist),
                    str(root_id),
                )
            )
        ranked.sort(key=lambda item: (int(item[0]), float(item[1]), float(item[2]), float(item[3]), str(item[4])))
        chosen: List[str] = []
        chosen_trunk_points: List[Point] = []
        for _nearby_n, _density_sum, _prize_sum, _nearest_dist, root_id in ranked:
            rec = root_nodes.get(str(root_id), {})
            root_pt = _as_point(rec.get("pt"))
            node_type = str(rec.get("node_type", "trunk_root")).strip().lower()
            if node_type == "trunk_root" and float(root_spacing_m) > 0.0 and _is_finite_point(root_pt):
                too_close = any(
                    _is_finite_point(prev_pt) and float(root_pt.distance(prev_pt)) < float(root_spacing_m) - 1e-9
                    for prev_pt in chosen_trunk_points
                )
                if too_close:
                    continue
            chosen.append(str(root_id))
            if node_type == "trunk_root" and _is_finite_point(root_pt):
                chosen_trunk_points.append(Point(float(root_pt.x), float(root_pt.y)))
            if len(chosen) >= int(candidate_root_limit):
                break
        if chosen:
            return chosen
        return [str(item[4]) for item in ranked[:candidate_root_limit]]

    def _candidate_rank_key(cand: Dict[str, Any]) -> Tuple[Any, ...]:
        clear_bonus = 1 if bool(cand.get("clear_connection", False)) else 0
        shadow_ratio = float(cand.get("shadow_ratio", 0.0) or 0.0)
        if coverage_mode == "target":
            return (
                -float(cand.get("density_score", 0.0) or 0.0),
                -int(cand.get("served_n", 0) or 0),
                -int(cand.get("must_served_n", 0) or 0),
                -clear_bonus,
                float(shadow_ratio),
                -float(cand.get("efficiency", 0.0) or 0.0),
                float(cand.get("length_m", 0.0) or 0.0),
                str(cand.get("variant_kind", "")),
            )
        return (
            -float(cand.get("net_value", 0.0) or 0.0),
            -float(cand.get("efficiency", 0.0) or 0.0),
            -float(cand.get("density_score", 0.0) or 0.0),
            -int(cand.get("must_served_n", 0) or 0),
            -int(cand.get("served_n", 0) or 0),
            -clear_bonus,
            float(shadow_ratio),
            float(cand.get("length_m", 0.0) or 0.0),
            str(cand.get("variant_kind", "")),
        )

    def _weighted_band_centroid(customer_ids: List[str]) -> Optional[Point]:
        sx = 0.0
        sy = 0.0
        sw = 0.0
        for cid in customer_ids:
            cp = point_by_customer.get(str(cid))
            if not _is_finite_point(cp):
                continue
            weight = max(1.0, float(density_by_customer.get(str(cid), 1) or 1))
            weight += max(0.0, float(prize_by_customer.get(str(cid), 0.0) or 0.0) / max(1.0, base_customer_prize)) * 0.10
            sx += float(cp.x) * weight
            sy += float(cp.y) * weight
            sw += weight
        if sw <= 1e-9:
            return None
        return Point(float(sx / sw), float(sy / sw))

    def _route_variants(
        root_pt: Point,
        target_pt: Point,
        target_cid: str,
        candidate_started_at: Optional[float] = None,
    ) -> List[Tuple[str, List[Point]]]:
        out: List[Tuple[str, List[Point]]]= [("direct", [root_pt, target_pt])]
        direct_line = LineString([(float(root_pt.x), float(root_pt.y)), (float(target_pt.x), float(target_pt.y))])
        band_ids: List[str] = []
        bend_offset_min = max(float(geometry_tolerance_m), 0.35 * float(avoid_trunk_m))
        for cid_idx, cid in enumerate(sorted(eligible_ids - served_ids), start=1):
            if cid_idx % 24 == 0 and _candidate_budget_exhausted(candidate_started_at):
                return out
            if str(cid) == str(target_cid):
                continue
            cp = point_by_customer.get(str(cid))
            if not _is_finite_point(cp):
                continue
            try:
                if float(cp.distance(direct_line)) > float(search_radius_m) + 1e-9:
                    continue
            except Exception:
                continue
            t = _density_spine_project_fraction(root_pt, target_pt, cp)
            if t <= 0.15 or t >= 0.95:
                continue
            if float(cp.distance(root_pt)) <= max(float(min_sep_m), 0.30 * float(pole_spac)):
                continue
            if float(cp.distance(target_pt)) <= max(float(min_sep_m), 0.30 * float(pole_spac)):
                continue
            band_ids.append(str(cid))
        band_ids.sort(
            key=lambda cid: (
                -int(density_by_customer.get(str(cid), 1) or 1),
                -float(prize_by_customer.get(str(cid), 0.0) or 0.0),
                float(point_by_customer[str(cid)].distance(direct_line)),
                str(cid),
            )
        )
        top_band_ids = band_ids[:8]
        if top_band_ids:
            medoid_pt = point_by_customer.get(str(top_band_ids[0]))
            if _is_finite_point(medoid_pt) and float(medoid_pt.distance(direct_line)) >= bend_offset_min:
                out.append(("band_medoid", [root_pt, Point(float(medoid_pt.x), float(medoid_pt.y)), target_pt]))
            centroid_pt = _weighted_band_centroid(top_band_ids)
            if _is_finite_point(centroid_pt) and float(centroid_pt.distance(direct_line)) >= bend_offset_min:
                out.append(("band_centroid", [root_pt, Point(float(centroid_pt.x), float(centroid_pt.y)), target_pt]))
        return out

    def _build_candidate(root_id: str, target_cid: str) -> Optional[Dict[str, Any]]:
        candidate_started_at = time.time()
        root_pt = _as_point(root_nodes[root_id].get("pt"))
        target_pt = point_by_customer.get(str(target_cid))
        if not (_is_finite_point(root_pt) and _is_finite_point(target_pt)):
            return None

        root_pid = _root_pole_id(root_id)
        trunk_vecs = _trunk_incident_vecs(trunk_rows, root_pid, pole_xy) if str(root_nodes[root_id].get("node_type", "")).strip().lower() == "trunk_root" else []
        best_candidate: Optional[Dict[str, Any]] = None

        for variant_kind, route_points in _route_variants(
            root_pt,
            Point(float(target_pt.x), float(target_pt.y)),
            str(target_cid),
            candidate_started_at=candidate_started_at,
        ):
            if _candidate_budget_exhausted(candidate_started_at):
                timeout_geom = _density_spine_polyline(route_points)
                rejected_diag_rows.append(
                    {
                        "reason": "candidate_runtime_limit",
                        "root_id": root_id,
                        "target": target_cid,
                        "geometry": timeout_geom if timeout_geom is not None else LineString(),
                    }
                )
                break
            line = _density_spine_polyline(route_points)
            if line is None or line.is_empty:
                continue
            length_m = float(line.length or 0.0)
            if length_m <= max(0.05, float(min_sep_m) * 0.5):
                continue
            if max_branch_len_m > 0.0 and length_m > max_branch_len_m + 1e-9:
                continue

            path_segments = _density_spine_path_segments(route_points)
            if not path_segments:
                continue
            first_seg = path_segments[0]
            coords0 = list(first_seg.coords)
            branch_vec = _unit_vec(
                Point(float(coords0[0][0]), float(coords0[0][1])),
                Point(float(coords0[-1][0]), float(coords0[-1][1])),
            )
            if trunk_vecs:
                shallow_departure_limit = max(5.0, min(89.0, (float(min_angle_deg) - 90.0) / 2.0))
                blocked = False
                for trunk_vec in trunk_vecs:
                    depart = _angle_deg_between(branch_vec, trunk_vec)
                    depart = min(float(depart), abs(180.0 - float(depart)))
                    if depart + 1e-9 < float(shallow_departure_limit):
                        rejected_diag_rows.append(
                            {
                                "reason": "shallow_departure_from_trunk",
                                "root_id": root_id,
                                "target": target_cid,
                                "geometry": line,
                            }
                        )
                        blocked = True
                        break
                if blocked:
                    continue

            block_reason = _line_block_reason(line)
            if block_reason:
                rejected_diag_rows.append({"reason": block_reason, "root_id": root_id, "target": target_cid, "geometry": line})
                continue
            if _segment_crosses_existing(line, feeder_segments_no_cross):
                rejected_diag_rows.append({"reason": "crosses_existing_feeder", "root_id": root_id, "target": target_cid, "geometry": line})
                continue

            tap_points = _density_spine_polyline_step_points(route_points, float(pole_spac), tol_frac=0.10)
            if not tap_points:
                continue
            tap_ids = [f"DSP_{root_id}_{i+1}"[:48] for i in range(len(tap_points))]
            provisional = _assign_candidate_customers(
                line=line,
                tap_points=tap_points,
                tap_ids=tap_ids,
                candidate_started_at=candidate_started_at,
            )
            if provisional is None:
                rejected_diag_rows.append(
                    {
                        "reason": "candidate_runtime_limit",
                        "root_id": root_id,
                        "target": target_cid,
                        "geometry": line,
                    }
                )
                break
            served_n = int(len(provisional))
            must_served_n = int(sum(1 for cid in provisional.keys() if cid in must_serve_set))
            if served_n <= 0:
                rejected_diag_rows.append({"reason": "serves_no_unserved_customers", "root_id": root_id, "target": target_cid, "geometry": line})
                continue

            shadow_stats = _density_spine_parallel_shadow_stats(
                path_points=route_points,
                trunk_segments=trunk_segments,
                buffer_m=float(avoid_trunk_m),
                gate_m=float(avoid_trunk_gate_m),
                parallel_limit_deg=float(trunk_shadow_parallel_limit_deg),
            )
            clear_connection = (
                served_n > 0
                and float(length_m) <= float(clear_connection_branch_m) + 1e-9
                and float(shadow_stats.get("shadow_ratio", 0.0) or 0.0) <= 0.35
            )
            if served_n < int(min_branch_customers) and must_served_n <= 0 and not clear_connection:
                rejected_diag_rows.append(
                    {
                        "reason": "below_min_branch_customers",
                        "root_id": root_id,
                        "target": target_cid,
                        "served_n": served_n,
                        "geometry": line,
                    }
                )
                continue
            if (
                float(shadow_stats.get("shadow_ratio", 0.0) or 0.0) > 0.55
                and float(shadow_stats.get("shadow_length_m", 0.0) or 0.0) > max(10.0, float(avoid_trunk_m))
            ):
                rejected_diag_rows.append(
                    {
                        "reason": "trunk_shadowing",
                        "root_id": root_id,
                        "target": target_cid,
                        "geometry": line,
                    }
                )
                continue

            road_state = _segment_corridor_state(line, road_primary_corridor, road_outer_corridor)
            road_mult = float(road_detour_factor) if road_state == "BUFFER" else 1.0
            shadow_penalty = float(shadow_stats.get("shadow_length_m", 0.0) or 0.0) * float(cost_feeder_per_m) * float(trunk_shadow_penalty_weight)
            route_cost = float(length_m) * float(cost_feeder_per_m) * float(road_mult) + float(shadow_penalty)
            inc_poles = int(len(tap_points))
            node_cost = float(inc_poles) * float(cost_new_pole)
            service_cost = float(sum(float(v.get("service_cost", 0.0) or 0.0) for v in provisional.values()))
            branch_cost = float(cost_branch_connection)
            total_cost = float(route_cost + node_cost + service_cost + branch_cost)
            if total_cost <= 0.0:
                continue

            would_exceed, overages = MBUD.would_exceed(
                current=material_usage,
                increments={
                    "feeder_cable_m": float(length_m),
                    "feeder_poles": float(inc_poles),
                    "total_poles": float(inc_poles),
                },
                params=params,
                metrics=("feeder_cable_m", "feeder_poles", "total_poles"),
            )
            if would_exceed:
                for metric in overages:
                    material_reject_stats[metric] = int(material_reject_stats.get(metric, 0)) + 1
                rejected_diag_rows.append({"reason": "material_limit", "root_id": root_id, "target": target_cid, "geometry": line})
                continue
            if max_total_feeder_length_m > 0.0 and total_feeder_length_m + float(length_m) > max_total_feeder_length_m + 1e-9:
                rejected_diag_rows.append({"reason": "max_total_feeder_length", "root_id": root_id, "target": target_cid, "geometry": line})
                continue
            if budget_limit > 0.0 and total_incremental_cost + float(total_cost) > budget_limit + 1e-9:
                rejected_diag_rows.append({"reason": "budget_limit", "root_id": root_id, "target": target_cid, "geometry": line})
                continue

            inc_prize = float(sum(float(prize_by_customer.get(cid, 0.0) or 0.0) for cid in provisional.keys()))
            coverage_gain_bonus = float(_cfg("rpcst_coverage_gain_bonus", 0.30 * base_customer_prize) or (0.30 * base_customer_prize))
            coverage_gain_bonus = max(0.0, float(coverage_gain_bonus))
            effective_prize = float(inc_prize + coverage_gain_bonus * float(max(0, served_n - 1)))
            if coverage_mode == "target":
                net_value = float(served_n)
                efficiency = float(served_n) / float(total_cost)
                acceptable = True
            else:
                net_value = float(effective_prize - total_cost)
                efficiency = float(effective_prize) / float(total_cost)
                acceptable = (net_value > 0.0) or bool(clear_connection)
            if not acceptable:
                rejected_diag_rows.append({"reason": "negative_net_value", "root_id": root_id, "target": target_cid, "geometry": line})
                continue

            density_score = float(served_n) / max(1.0, float(length_m))
            cand = {
                "root_id": str(root_id),
                "root_pole_id": str(root_pid),
                "target_cid": str(target_cid),
                "end_pt": Point(float(target_pt.x), float(target_pt.y)),
                "route_points": [Point(float(p.x), float(p.y)) for p in route_points if _is_finite_point(p)],
                "line": line,
                "provisional": provisional,
                "served_n": int(served_n),
                "must_served_n": int(must_served_n),
                "length_m": float(length_m),
                "inc_poles": int(inc_poles),
                "route_cost": float(route_cost),
                "node_cost": float(node_cost),
                "service_cost": float(service_cost),
                "branch_cost": float(branch_cost),
                "total_cost": float(total_cost),
                "inc_prize": float(inc_prize),
                "effective_prize": float(effective_prize),
                "net_value": float(net_value),
                "efficiency": float(efficiency),
                "density_score": float(density_score),
                "road_state": str(road_state),
                "road_multiplier": float(road_mult),
                "variant_kind": str(variant_kind),
                "shadow_length_m": float(shadow_stats.get("shadow_length_m", 0.0) or 0.0),
                "shadow_ratio": float(shadow_stats.get("shadow_ratio", 0.0) or 0.0),
                "clear_connection": bool(clear_connection),
            }
            if best_candidate is None or _candidate_rank_key(cand) < _candidate_rank_key(best_candidate):
                best_candidate = cand

        return best_candidate

    import time
    t0 = time.time()
    requested_max_runtime_s = float(_cfg("max_runtime_s", 0.0) or 0.0)
    if requested_max_runtime_s > 0.0:
        max_runtime_s = float(requested_max_runtime_s)
    else:
        max_runtime_s = max(
            90.0,
            min(
                240.0,
                45.0
                + 0.08 * float(len(cust_tbl))
                + 2.0 * float(min(candidate_root_limit, max(1, len(root_nodes)))),
            ),
        )
        mode_notes.append(
            f"max_runtime_s<=0; using dynamic DENSITY_SPINE runtime budget {float(max_runtime_s):.1f}s"
        )
    candidate_time_cap_s = float(_cfg("density_spine_candidate_time_cap_s", 0.0) or 0.0)
    if candidate_time_cap_s <= 0.0:
        candidate_time_cap_s = max(
            0.50,
            min(
                1.50,
                0.75 + 0.0005 * float(len(cust_tbl)),
            ),
        )
        mode_notes.append(
            "density_spine_candidate_time_cap_s<=0; "
            f"using per-candidate runtime cap {float(candidate_time_cap_s):.2f}s"
        )

    if len(root_nodes) > int(candidate_root_limit):
        U._log(
            ctx,
            "Stage6: DENSITY_SPINE root shortlist active "
            f"(evaluating up to {int(candidate_root_limit)} of {int(len(root_nodes))} available roots per pass).",
        )
    if int(effective_target_limit) < int(target_limit):
        U._log(
            ctx,
            "Stage6: DENSITY_SPINE target scan cap active "
            f"(evaluating up to {int(effective_target_limit)} of {int(target_limit)} candidate targets per root).",
        )

    while True:
        if not (eligible_ids - served_ids):
            stop_reason = "all_customers_served"
            break
        if coverage_mode == "target" and minimum_coverage_target is not None and _coverage_ratio_now() >= float(minimum_coverage_target) - 1e-12:
            stop_reason = "coverage_target_met"
            break
        if max_runtime_s > 0.0 and (time.time() - t0) > max_runtime_s:
            stop_reason = "max_runtime_reached"
            break
        if max_branches > 0 and branch_count >= int(max_branches):
            stop_reason = "max_density_spine_branches_reached"
            break
        if max_total_feeder_length_m > 0.0 and total_feeder_length_m >= max_total_feeder_length_m:
            stop_reason = "max_total_feeder_length_reached"
            break
        if budget_limit > 0.0 and total_incremental_cost >= budget_limit:
            stop_reason = "budget_limit_reached"
            break

        candidates: List[Dict[str, Any]] = []
        candidate_root_ids = _prioritized_root_ids()
        if not candidate_root_ids:
            stop_reason = "no_density_spine_roots_with_demand"
            break
        target_attempts = 0
        viable_candidates = 0
        deadline_hit = False
        last_progress_log_ts = time.time()
        progress_interval_s = 15.0
        for root_idx, root_id in enumerate(candidate_root_ids, start=1):
            if max_runtime_s > 0.0 and (time.time() - t0) > max_runtime_s:
                deadline_hit = True
                break
            root_pt = _as_point(root_nodes[root_id].get("pt"))
            if not _is_finite_point(root_pt):
                continue
            root_best_candidate: Optional[Dict[str, Any]] = None
            root_viable_candidates = 0
            targets: List[Tuple[int, float, str]] = []
            for cid in sorted(eligible_ids - served_ids):
                cp = point_by_customer.get(cid)
                if not _is_finite_point(cp):
                    continue
                try:
                    dist = float(root_pt.distance(cp))
                except Exception:
                    dist = float("inf")
                if not math.isfinite(dist):
                    continue
                if max_branch_len_m > 0.0 and dist > max_branch_len_m + 1e-9:
                    continue
                targets.append((-int(density_by_customer.get(cid, 1)), float(dist), str(cid)))
            targets.sort(key=lambda item: (int(item[0]), float(item[1]), str(item[2])))
            for _neg_density, _dist, target_cid in targets[:effective_target_limit]:
                target_attempts += 1
                if max_runtime_s > 0.0 and (time.time() - t0) > max_runtime_s:
                    deadline_hit = True
                    break
                cand = _build_candidate(root_id, target_cid)
                if cand is not None:
                    viable_candidates += 1
                    root_viable_candidates += 1
                    if root_best_candidate is None or _candidate_rank_key(cand) < _candidate_rank_key(root_best_candidate):
                        root_best_candidate = cand
                    if len(candidate_diag_rows) < 5000:
                        candidate_diag_rows.append(
                            {
                                "reason": "candidate",
                                "root_id": str(root_id),
                                "target": str(target_cid),
                                "served_n": int(cand.get("served_n", 0) or 0),
                                "score": float(cand.get("efficiency", 0.0) or 0.0),
                                "geometry": cand["line"],
                            }
                        )
                    if int(root_viable_candidates) >= int(viable_candidates_per_root_cap):
                        break
                if (time.time() - last_progress_log_ts) >= progress_interval_s:
                    U._log(
                        ctx,
                        "Stage6: DENSITY_SPINE candidate scan "
                        f"iteration={int(branch_count)+1} roots={int(root_idx)}/{int(len(candidate_root_ids))} "
                        f"target_attempts={int(target_attempts)} viable_candidates={int(viable_candidates)} "
                        f"served={int(len(served_ids))}/{int(len(eligible_ids))}.",
                    )
                    last_progress_log_ts = time.time()
            if root_best_candidate is not None:
                candidates.append(root_best_candidate)
            if deadline_hit:
                break

        if not candidates:
            stop_reason = "max_runtime_reached" if deadline_hit else "no_acceptable_density_spine_candidate"
            break
        if deadline_hit:
            mode_notes.append(
                "Density-spine candidate enumeration reached the runtime budget mid-pass; "
                "selecting the best candidate found so far."
            )
        candidates.sort(key=_candidate_rank_key)

        accepted = None
        for cand in candidates:
            attach_root_i, attach_backbone_id = _trunk_attrs_for_node(
                trunk_rows,
                str(cand["root_pole_id"]),
            )
            poles_try = poles.copy()
            net_rows_try = [dict(rr) for rr in net_rows_out]
            existing_ids_try = set(existing_ids)
            pole_xy_try = {
                str(pid): (Point(float(pt.x), float(pt.y)) if _is_finite_point(pt) else pt)
                for pid, pt in pole_xy.items()
            }
            pole_ids_all_current_try = list(pole_ids_all_current)
            pole_pts_all_current_try = [
                Point(float(p.x), float(p.y)) if _is_finite_point(p) else p
                for p in pole_pts_all_current
            ]
            pole_index_pack_try = _build_point_index(pole_pts_all_current_try)
            feeder_segments_try = list(feeder_segments_no_cross)

            before_lines = int(len(net_rows_try))
            add_p = 0
            add_l = 0
            end_pid = str(cand["root_pole_id"])
            end_pt = _as_point(root_nodes[str(cand["root_id"])]["pt"])
            materialized_ok = True
            route_points = list(cand.get("route_points", []) or [])
            if len(route_points) < 2:
                route_points = [
                    _as_point(root_nodes[str(cand["root_id"])]["pt"]),
                    _as_point(cand["end_pt"]),
                ]
            curr_pid = str(cand["root_pole_id"])
            curr_pt = _as_point(root_nodes[str(cand["root_id"])]["pt"])
            for seg_end in route_points[1:]:
                ok, poles_try, curr_pid, curr_pt, seg_add_p, seg_add_l, pole_index_pack_try = _materialize_feeder_edge(
                    start_pid=str(curr_pid),
                    start_pt=_as_point(curr_pt),
                    end_pt=_as_point(seg_end),
                    attach_backbone=str(attach_backbone_id),
                    attach_root=int(attach_root_i),
                    pole_spac=float(pole_spac),
                    min_sep_m=float(min_sep_m),
                    min_line_snap_dist=float(min_line_snap_dist),
                    no_go_strict=forbidden_union,
                    road_primary_corridor=road_primary_corridor,
                    road_outer_corridor=road_outer_corridor,
                    road_outside_forbidden=bool(road_outside_forbidden),
                    existing_ids=existing_ids_try,
                    poles=poles_try,
                    pole_xy=pole_xy_try,
                    pole_ids_all_current=pole_ids_all_current_try,
                    pole_pts_all_current=pole_pts_all_current_try,
                    pole_index_pack_all=pole_index_pack_try,
                    net_rows_out=net_rows_try,
                    feeder_segments_no_cross=feeder_segments_try,
                    rejection_stats=materialization_reject_stats,
                )
                if not ok:
                    materialized_ok = False
                    break
                add_p += int(seg_add_p)
                add_l += int(seg_add_l)
                end_pid = str(curr_pid)
                end_pt = _as_point(curr_pt)
            if (not materialized_ok) or int(add_l) <= 0:
                rejected_diag_rows.append(
                    {
                        "reason": "materialization_failed",
                        "root_id": str(cand.get("root_id", "")),
                        "target": str(cand.get("target_cid", "")),
                        "geometry": cand.get("line"),
                    }
                )
                continue
            poles = poles_try
            net_rows_out = net_rows_try
            existing_ids = existing_ids_try
            pole_xy = pole_xy_try
            pole_ids_all_current = pole_ids_all_current_try
            pole_pts_all_current = pole_pts_all_current_try
            pole_index_pack_all = pole_index_pack_try
            feeder_segments_no_cross = feeder_segments_try
            for rr in net_rows_out[before_lines:]:
                rr["shared_spine"] = 1
                rr["feeder_generation_mode"] = "DENSITY_SPINE"
            accepted = cand
            added_poles += int(add_p)
            added_lines += int(add_l)
            total_feeder_length_m += float(cand.get("length_m", 0.0) or 0.0)
            total_incremental_cost += float(cand.get("total_cost", 0.0) or 0.0)
            material_usage["feeder_cable_m"] = float(total_feeder_length_m)
            material_usage["feeder_poles"] = float(material_usage.get("feeder_poles", 0.0) or 0.0) + float(add_p)
            material_usage["total_poles"] = float(max(0, int(initial_pole_count))) + float(material_usage.get("feeder_poles", 0.0) or 0.0)
            root_branch_counts[str(cand["root_id"])] = int(root_branch_counts.get(str(cand["root_id"]), 0)) + 1
            if str(end_pid).strip() and str(end_pid) not in root_nodes and _is_finite_point(end_pt):
                root_nodes[str(end_pid)] = {
                    "node_id": str(end_pid),
                    "pole_id": str(end_pid),
                    "pt": Point(float(end_pt.x), float(end_pt.y)),
                    "node_type": "feeder_root",
                    "is_root": False,
                    "is_tap_allowed": True,
                    "is_construction_root": True,
                }
            branch_count += 1
            nearby_branch_customer_ids: List[str] = []
            for cid_check in sorted(eligible_ids - served_ids):
                cp = point_by_customer.get(str(cid_check))
                if not _is_finite_point(cp):
                    continue
                try:
                    if float(cp.distance(cand["line"])) <= float(service_limit_m) + float(geometry_tolerance_m) + 1e-9:
                        nearby_branch_customer_ids.append(str(cid_check))
                except Exception:
                    continue
            if nearby_branch_customer_ids:
                subset_tbl = cust_tbl.loc[cust_tbl["customer_id"].astype(str).isin(nearby_branch_customer_ids)].copy()
                branch_status = _density_spine_status_from_actual_poles(
                    cust_tbl=subset_tbl,
                    poles=poles,
                    net_rows_out=net_rows_out,
                    root_pole_ids=set(root_pole_ids),
                    service_range_m=float(service_limit_m),
                    geometry_tolerance_m=float(geometry_tolerance_m),
                    cost_service_per_m=float(cost_service_per_m),
                    cost_tap_connection=float(cost_tap_connection),
                    forbidden_union=forbidden_union,
                    max_customers_per_tap=int(max_cust_per_pole),
                    seed_assignments=current_served_status,
                )
                for cid_branch, rec_branch in branch_status.items():
                    if bool(rec_branch.get("served", False)):
                        current_served_status[str(cid_branch)] = dict(rec_branch)
                served_ids = {
                    str(cid_srv)
                    for cid_srv, rec_srv in current_served_status.items()
                    if bool(rec_srv.get("served", False))
                }
            branch_edges_for_report.append(
                {
                    "edge_id": f"DENSITY_SPINE_{branch_count:04d}",
                    "u": str(cand["root_pole_id"]),
                    "v": str(end_pid),
                    "geometry": cand["line"],
                    "length_m": float(cand.get("length_m", 0.0) or 0.0),
                    "construction_cost": float(cand.get("total_cost", 0.0) or 0.0),
                }
            )
            iteration_logs.append(
                {
                    "iteration_number": int(branch_count),
                    "selected_root_id": str(cand.get("root_id", "")),
                    "selected_root_pole_id": str(cand.get("root_pole_id", "")),
                    "selected_target_customer_id": str(cand.get("target_cid", "")),
                    "new_length_m": float(cand.get("length_m", 0.0) or 0.0),
                    "new_customers_served": int(cand.get("served_n", 0) or 0),
                    "new_prize": float(cand.get("inc_prize", 0.0) or 0.0),
                    "effective_prize": float(cand.get("effective_prize", 0.0) or 0.0),
                    "incremental_total_cost": float(cand.get("total_cost", 0.0) or 0.0),
                    "incremental_feeder_poles": int(add_p),
                    "incremental_feeder_lines": int(add_l),
                    "incremental_route_cost": float(cand.get("route_cost", 0.0) or 0.0),
                    "incremental_node_cost": float(cand.get("node_cost", 0.0) or 0.0),
                    "incremental_service_cost": float(cand.get("service_cost", 0.0) or 0.0),
                    "net_value": float(cand.get("net_value", 0.0) or 0.0),
                    "efficiency": float(cand.get("efficiency", 0.0) or 0.0),
                    "density_customers_per_m": float(cand.get("density_score", 0.0) or 0.0),
                    "route_variant": str(cand.get("variant_kind", "")),
                    "clear_connection": int(bool(cand.get("clear_connection", False))),
                    "shadow_ratio": float(cand.get("shadow_ratio", 0.0) or 0.0),
                    "road_state": str(cand.get("road_state", "")),
                    "reason_selected": "best_density_spine_candidate",
                }
            )
            break

        if accepted is None:
            stop_reason = "no_materializable_density_spine_candidate"
            break

    poles, net_rows_out, final_cleanup = _density_spine_prune_unrooted_state(
        poles=poles,
        net_rows_out=net_rows_out,
        root_pole_ids=set(root_pole_ids),
    )
    if int(final_cleanup.get("removed_feeder_edges", 0) or 0) > 0 or int(final_cleanup.get("removed_poles", 0) or 0) > 0:
        mode_notes.append(
            "Removed unrooted feeder remnants after density-spine planning "
            f"(edges={int(final_cleanup.get('removed_feeder_edges', 0) or 0)}, "
            f"poles={int(final_cleanup.get('removed_poles', 0) or 0)})."
        )

    final_status = _density_spine_status_from_actual_poles(
        cust_tbl=cust_tbl,
        poles=poles,
        net_rows_out=net_rows_out,
        root_pole_ids=set(root_pole_ids),
        service_range_m=float(service_limit_m),
        geometry_tolerance_m=float(geometry_tolerance_m),
        cost_service_per_m=float(cost_service_per_m),
        cost_tap_connection=float(cost_tap_connection),
        forbidden_union=forbidden_union,
        max_customers_per_tap=int(max_cust_per_pole),
        seed_assignments=preassignments,
    )
    total_customers = int(len(cust_tbl))
    served_total = int(sum(1 for _cid, rec in final_status.items() if bool(rec.get("served", False))))
    served_by_trunk_n = int(sum(1 for _cid, rec in final_status.items() if str(rec.get("state", "")).upper() == "SERVED_BY_TRUNK"))
    served_by_feeder_n = int(sum(1 for _cid, rec in final_status.items() if str(rec.get("state", "")).upper() == "SERVED_BY_NEW_FEEDER"))
    coverage_pct = float(100.0 * served_total / max(1, total_customers))
    eligible_prize_total = float(
        sum(float(prize_by_customer.get(cid, 0.0) or 0.0) for cid in eligible_ids)
    )
    served_prize_total = float(
        sum(float(prize_by_customer.get(cid, 0.0) or 0.0) for cid, rec in final_status.items() if bool(rec.get("served", False)))
    )
    priority_weighted_coverage_percent = float(100.0 * served_prize_total / max(1e-9, eligible_prize_total))

    density_report = {
        "method": "DENSITY_SPINE",
        "description": "Existing-trunk feeder spines selected by customer density and service-radius coverage.",
        "mode_notes": list(mode_notes),
        "variables": {
            "average_pole_spacing_m": float(pole_spac),
            "max_svc_m": float(max_svc_m),
            "svc_allow_m": float(svc_allow_m),
            "effective_service_limit_m": float(service_limit_m),
            "density_spine_search_radius_m": float(search_radius_m),
            "density_spine_step_m": float(sample_step_m),
            "density_spine_candidate_roots_per_iteration": int(candidate_root_limit),
            "density_spine_root_demand_radius_m": float(candidate_root_demand_radius_m),
            "density_spine_root_spacing_m": float(root_spacing_m),
            "density_spine_min_branch_customers": int(min_branch_customers),
            "density_spine_max_branches": int(max_branches),
            "density_spine_max_branch_length_m": float(max_branch_len_m),
            "density_spine_road_detour_factor": float(road_detour_factor),
            "density_spine_candidate_targets_per_root": int(target_limit),
            "density_spine_candidate_target_scan_cap": int(target_scan_cap),
            "density_spine_viable_candidates_per_root_cap": int(viable_candidates_per_root_cap),
            "density_spine_candidate_time_cap_s": float(candidate_time_cap_s),
            "min_customers_per_tap": int(min_customers_per_tap),
            "max_taps_per_root": int(max_taps_per_root),
            "max_feeders_per_trunk_pole": int(max_feeders_per_trunk_pole),
            "feeder_max_edge_m": float(clear_connection_branch_m),
            "min_angle_deg": float(min_angle_deg),
            "coverage_mode": str(coverage_mode),
            "minimum_coverage_target": None if minimum_coverage_target is None else float(minimum_coverage_target),
            "avoid_trunk_m_effective": float(avoid_trunk_m),
            "avoid_trunk_gate_m": float(avoid_trunk_gate_m),
        },
        "total_customers": int(total_customers),
        "served_customers": int(served_total),
        "coverage_percent": float(coverage_pct),
        "priority_weighted_coverage_percent": float(priority_weighted_coverage_percent),
        "customers_served_by_trunk": int(served_by_trunk_n),
        "customers_served_by_new_feeders": int(served_by_feeder_n),
        "branches_built": int(branch_count),
        "added_feeder_poles": int(added_poles),
        "added_feeder_lines": int(added_lines),
        "total_feeder_length_m": float(total_feeder_length_m),
        "total_estimated_cost": float(total_incremental_cost),
        "material_mode": str(MBUD.normalize_material_mode(params)),
        "material_usage_planned": dict(material_usage),
        "material_reject_stats": dict(material_reject_stats),
        "materialization_reject_stats": dict(materialization_reject_stats),
        "root_branch_counts": dict(root_branch_counts),
        "initial_unrooted_cleanup": dict(initial_cleanup),
        "final_unrooted_cleanup": dict(final_cleanup),
        "selected_branch_count": int(len(branch_edges_for_report)),
        "iteration_logs": list(iteration_logs),
        "stop_reason": str(stop_reason),
        "unserved_states": {
            cid: str(rec.get("state", ""))
            for cid, rec in sorted(final_status.items(), key=lambda t: str(t[0]))
            if not bool(rec.get("served", False))
        },
        "unserved_reason_codes": {
            cid: _rpcst_reason_code(str(rec.get("state", "")))
            for cid, rec in sorted(final_status.items(), key=lambda t: str(t[0]))
            if not bool(rec.get("served", False))
        },
    }
    inter_dir = str(ctx.get("inter_dir") or ctx.get("run_dir") or "").strip()
    if inter_dir:
        os.makedirs(inter_dir, exist_ok=True)
    report_path = os.path.join(inter_dir, "stage6_density_spine_report.json")
    try:
        with open(report_path, "w", encoding="utf-8") as f:
            json.dump(_json_safe(density_report), f, indent=2, sort_keys=True)
    except Exception:
        pass
    final_report_paths: List[str] = []
    for final_dir_candidate in [
        ctx.get("final_dir"),
        ctx.get("deliverables_shp_dir"),
        ctx.get("shp_dir"),
    ]:
        final_dir_str = str(final_dir_candidate or "").strip()
        if not final_dir_str:
            continue
        try:
            os.makedirs(final_dir_str, exist_ok=True)
            final_report_path = os.path.join(final_dir_str, "stage6_density_spine_report.json")
            if final_report_path in final_report_paths:
                continue
            with open(final_report_path, "w", encoding="utf-8") as f:
                json.dump(_json_safe(density_report), f, indent=2, sort_keys=True)
            final_report_paths.append(final_report_path)
        except Exception:
            pass
    if final_report_paths:
        ctx["stage6_density_spine_report_final_json"] = final_report_paths[0]
        ctx["stage6_density_spine_report_final_jsons"] = list(final_report_paths)

    return {
        "poles": poles,
        "net_rows_out": net_rows_out,
        "added_feeder_poles": int(added_poles),
        "added_feeder_lines": int(added_lines),
        "stage6_seed_serving_poles": [],
        "coverage_percent": float(coverage_pct),
        "outlier_cust_ids": sorted([cid for cid, rec in final_status.items() if not bool(rec.get("served", False))]),
        "customer_status": final_status,
        "candidate_diag_rows": candidate_diag_rows,
        "rejected_diag_rows": rejected_diag_rows[:5000],
        "density_spine_report_path": report_path,
        "density_spine_report": density_report,
        "planner_report_path": report_path,
        "planner_report": density_report,
    }


def _rpcst_run_planner(
    ctx: Dict[str, Any],
    epsg: int,
    params: Dict[str, Any],
    cust: gpd.GeoDataFrame,
    poles: gpd.GeoDataFrame,
    trunk_rows: List[Dict[str, Any]],
    feeder_rows_existing: List[Dict[str, Any]],
    pole_spac: float,
    max_cust_per_pole: int,
    max_svc_m: float,
    svc_allow_m: float,
    min_sep_m: float,
    min_line_snap_dist: float,
    min_angle_deg: float,
    road_primary_corridor: Any,
    road_outer_corridor: Any,
    road_outside_forbidden: bool,
) -> Dict[str, Any]:
    if int(epsg) <= 0:
        raise ValueError("RPCST-C: missing/invalid projected EPSG.")
    if cust is None or cust.empty:
        raise ValueError("RPCST-C: customer layer is empty.")
    if poles is None or poles.empty:
        raise ValueError("RPCST-C: poles layer is empty.")
    if not trunk_rows:
        raise ValueError("RPCST-C: trunk network is empty.")
    if int(max_cust_per_pole) <= 0:
        raise ValueError("RPCST-C: max_cust_per_pole must be > 0.")

    for gdf_name, gdf in [("customers", cust), ("poles", poles)]:
        if getattr(gdf, "crs", None) is None:
            raise ValueError(f"RPCST-C: {gdf_name} CRS is missing.")
        is_geo = None
        try:
            is_geo = bool(gdf.crs.is_geographic)
        except Exception:
            is_geo = None
        if is_geo is True:
            raise ValueError(f"RPCST-C: {gdf_name} CRS must be projected in meters (not lat/lon degrees).")

    geometry_tolerance_m = float(params.get("geometry_tolerance_m", ctx.get("geometry_tolerance_m", 0.05) or 0.05) or 0.05)
    geometry_tolerance_m = max(0.01, geometry_tolerance_m)
    service_range_m = float(max_svc_m)
    if service_range_m <= 0.0:
        raise ValueError("RPCST-C: service_range_m must be > 0.")
    candidate_spacing_m = float(
        params.get("candidate_spacing_m", ctx.get("candidate_spacing_m", min(20.0, float(service_range_m) / 2.0))) or min(20.0, float(service_range_m) / 2.0)
    )
    candidate_spacing_m = max(2.0, candidate_spacing_m)
    max_graph_edge_length_m = float(
        params.get("max_graph_edge_length_m", ctx.get("max_graph_edge_length_m", max(candidate_spacing_m, float(pole_spac)))) or max(candidate_spacing_m, float(pole_spac))
    )
    max_graph_edge_length_m = max(2.0, max_graph_edge_length_m)

    # Mode mapping (force consistency between GUI feeder_road_mode and RPCST routing mode).
    mode_notes: List[str] = []
    feeder_road_mode = str(params.get("feeder_road_mode", ctx.get("feeder_road_mode", "CROW_FLIES"))).strip().upper()
    requested_routing_mode = str(params.get("rpcst_routing_mode", ctx.get("rpcst_routing_mode", "")) or "").strip().lower()
    routing_mode = requested_routing_mode if requested_routing_mode in {"road_only", "hybrid", "free"} else ""

    if feeder_road_mode == "ROAD_CONSTRAINED":
        if routing_mode and routing_mode != "road_only":
            mode_notes.append(
                f"rpcst_routing_mode='{routing_mode}' overridden to 'road_only' because feeder_road_mode=ROAD_CONSTRAINED"
            )
        routing_mode = "road_only"
    else:
        if routing_mode == "road_only":
            mode_notes.append(
                "rpcst_routing_mode='road_only' overridden to 'hybrid' because feeder_road_mode=CROW_FLIES"
            )
        routing_mode = routing_mode if routing_mode in {"hybrid", "free"} else "hybrid"
        if bool(road_outside_forbidden):
            mode_notes.append("road_outside_forbidden disabled in CROW_FLIES mode")
        road_outside_forbidden = False

    if routing_mode == "free":
        # First production subset: treat free as hybrid with off-road connectors.
        routing_mode = "hybrid"

    coverage_mode = str(params.get("coverage_mode", ctx.get("coverage_mode", "prize")) or "prize").strip().lower()
    if coverage_mode in {"coverage_target", "target_coverage"}:
        coverage_mode = "target"
    if coverage_mode not in {"prize", "target"}:
        coverage_mode = "prize"
    default_target_coverage = float(params.get("rpcst_default_target_coverage", ctx.get("rpcst_default_target_coverage", 0.85) or 0.85) or 0.85)
    default_target_coverage = max(0.01, min(1.0, float(default_target_coverage)))
    minimum_coverage_target = params.get("minimum_coverage_target", ctx.get("minimum_coverage_target", None))
    try:
        minimum_coverage_target = None if minimum_coverage_target in ("", None) else float(minimum_coverage_target)
    except Exception:
        minimum_coverage_target = None
    if coverage_mode == "target":
        if minimum_coverage_target is None or float(minimum_coverage_target) <= 0.0:
            minimum_coverage_target = float(default_target_coverage)
            mode_notes.append(
                f"minimum_coverage_target<=0; using default target {float(default_target_coverage):.2f}"
            )
        else:
            minimum_coverage_target = max(0.01, min(1.0, float(minimum_coverage_target)))

    radial_only = bool(int(params.get("radial_only", ctx.get("radial_only", 1) or 1) or 1))
    electrical_precheck_enabled = bool(int(params.get("electrical_precheck_enabled", ctx.get("electrical_precheck_enabled", 1) or 1) or 1))

    cost_feeder_per_m = float(params.get("cost_feeder_per_m", ctx.get("cost_feeder_per_m", 1.0) or 1.0) or 1.0)
    cost_service_per_m = float(
        params.get(
            "cost_service_per_m",
            params.get("rpcst_service_cost_per_m", ctx.get("cost_service_per_m", ctx.get("rpcst_service_cost_per_m", 1.0) or 1.0)),
        )
        or 1.0
    )
    cost_new_pole = float(params.get("cost_new_pole", ctx.get("cost_new_pole", 0.35 * pole_spac) or (0.35 * pole_spac)) or (0.35 * pole_spac))
    cost_tap_connection = float(
        params.get(
            "cost_tap_connection",
            params.get("rpcst_tap_connection_cost", ctx.get("cost_tap_connection", ctx.get("rpcst_tap_connection_cost", 0.25 * pole_spac) or (0.25 * pole_spac))),
        )
        or (0.25 * pole_spac)
    )
    cost_branch_connection = float(params.get("cost_branch_connection", ctx.get("cost_branch_connection", 0.20 * pole_spac) or (0.20 * pole_spac)) or (0.20 * pole_spac))
    cost_guy_anchor = float(params.get("cost_guy_anchor", ctx.get("cost_guy_anchor", 0.1 * pole_spac) or (0.1 * pole_spac)) or (0.1 * pole_spac))
    cost_road_crossing = float(params.get("cost_road_crossing", ctx.get("cost_road_crossing", 0.0) or 0.0) or 0.0)

    cost_bend_base = float(params.get("cost_bend_base", ctx.get("cost_bend_base", 0.2 * pole_spac) or (0.2 * pole_spac)) or (0.2 * pole_spac))
    cost_bend_per_degree = float(params.get("cost_bend_per_degree", ctx.get("cost_bend_per_degree", 0.01 * pole_spac) or (0.01 * pole_spac)) or (0.01 * pole_spac))
    cost_non_orthogonal_bend = float(params.get("cost_non_orthogonal_bend", ctx.get("cost_non_orthogonal_bend", 0.15 * pole_spac) or (0.15 * pole_spac)) or (0.15 * pole_spac))
    orthogonal_tolerance = float(params.get("orthogonal_tolerance_deg", ctx.get("orthogonal_tolerance_deg", 10.0) or 10.0) or 10.0)

    offroad_k = int(params.get("offroad_k", ctx.get("offroad_k", 3) or 3) or 3)
    offroad_multiplier = float(params.get("offroad_cost_multiplier", ctx.get("offroad_cost_multiplier", 2.5) or 2.5) or 2.5)
    root_alternative_k = int(params.get("rpcst_root_alternative_k", ctx.get("rpcst_root_alternative_k", params.get("rpcst_root_alt_k", ctx.get("rpcst_root_alt_k", 8) or 8))) or 8)
    root_alternative_k = max(1, int(root_alternative_k))

    max_total_feeder_length_m = float(params.get("max_total_feeder_length_m", ctx.get("max_total_feeder_length_m", 0.0) or 0.0) or 0.0)
    max_feeders = int(params.get("max_number_of_feeders", ctx.get("max_number_of_feeders", 0) or 0) or 0)
    max_runtime_s = float(params.get("max_runtime_s", ctx.get("max_runtime_s", 30.0) or 30.0) or 30.0)
    budget_limit = float(params.get("max_budget_cost", ctx.get("max_budget_cost", 0.0) or 0.0) or 0.0)

    forbidden_union = _rpcst_collect_forbidden_zones(ctx, epsg)

    source_root_ids = _resolve_rpcst_source_root_ids(ctx, poles)
    preserve_supplied_network_geometry = _preserve_supplied_network_geometry(ctx)
    if preserve_supplied_network_geometry:
        U._log(
            ctx,
            "Stage6: edited-grid recalc is preserving supplied trunk/feeder geometry; "
            "trunk bridging and trunk cycle-pruning are report-only.",
        )
    trunk_rows, trunk_connectivity_diag = _ensure_source_rooted_trunk_connectivity(
        ctx=ctx,
        trunk_rows=trunk_rows,
        poles=poles,
        source_root_ids=source_root_ids,
        allow_bridge=not preserve_supplied_network_geometry,
    )
    if int(trunk_connectivity_diag.get("bridges_added", 0)) > 0:
        mode_notes.append(
            f"auto-bridged disconnected trunk components with {int(trunk_connectivity_diag.get('bridges_added', 0))} segment(s)"
        )
    if source_root_ids and (not trunk_connectivity_diag.get("source_root_ids_in_trunk_graph")):
        if preserve_supplied_network_geometry:
            U._log(
                ctx,
                "Stage6 WARNING: source roots are not present on the fixed edited-grid trunk graph; "
                "continuing without changing supplied trunk geometry.",
            )
        else:
            raise RuntimeError(
                "RPCST-C: source roots are not present on trunk graph after Stage5 normalization. "
                "Check source/root pole resolution and trunk endpoint IDs."
            )
    if int(trunk_connectivity_diag.get("output_components_n", 0)) > 1:
        if preserve_supplied_network_geometry:
            U._log(
                ctx,
                "Stage6 WARNING: fixed edited-grid trunk remains disconnected; "
                f"components={int(trunk_connectivity_diag.get('output_components_n', 0))}. "
                "No trunk bridge was added because supplied geometry is authoritative.",
            )
        else:
            raise RuntimeError(
                "RPCST-C: trunk remains disconnected after auto-bridge attempt "
                f"(components={int(trunk_connectivity_diag.get('output_components_n', 0))})."
            )
    trunk_graph_after, _trunk_comps_after = _trunk_graph_components(trunk_rows)
    allowed_trunk_pole_ids = set(str(x) for x in trunk_graph_after.nodes())

    root_nodes = _rpcst_build_trunk_roots(
        ctx=ctx,
        poles=poles,
        trunk_rows=trunk_rows,
        pole_spac=float(pole_spac),
        service_range_m=float(service_range_m),
        geometry_tolerance_m=float(geometry_tolerance_m),
        allowed_trunk_pole_ids=allowed_trunk_pole_ids,
    )
    if not root_nodes:
        raise RuntimeError("RPCST-C: no trunk root nodes were generated.")
    midspan_tap_report = _rpcst_add_midspan_trunk_tap_roots(
        ctx=ctx,
        root_nodes=root_nodes,
        trunk_rows=trunk_rows,
        pole_spac=float(pole_spac),
        geometry_tolerance_m=float(geometry_tolerance_m),
    )
    if int(midspan_tap_report.get("created", 0) or 0) > 0:
        mode_notes.append(
            f"midspan trunk tap candidates created={int(midspan_tap_report.get('created', 0) or 0)}"
        )

    road_nodes, road_edges, roads_union_geom = _rpcst_build_road_graph(
        ctx=ctx,
        epsg=epsg,
        routing_mode=str(routing_mode),
        candidate_spacing_m=float(candidate_spacing_m),
        max_graph_edge_length_m=float(max_graph_edge_length_m),
        geometry_tolerance_m=float(geometry_tolerance_m),
        forbidden_union=forbidden_union,
    )
    node_map: Dict[str, Dict[str, Any]] = {}
    node_map.update(road_nodes)
    edge_rows = list(road_edges)

    # If no roads / crow-flies hybrid, start with roots only.
    for rid, rr in root_nodes.items():
        node_map[rid] = {
            "node_id": rid,
            "pt": Point(float(rr["pt"].x), float(rr["pt"].y)),
            "node_type": str(rr.get("node_type", "trunk_root")),
            "is_root": bool(rr.get("is_root", False)),
            "is_tap_allowed": bool(rr.get("is_tap_allowed", False)),
            "is_construction_root": bool(rr.get("is_construction_root", False)),
        }

    _rpcst_attach_roots_to_graph(
        root_nodes=root_nodes,
        node_map=node_map,
        edge_rows=edge_rows,
        roads_union=roads_union_geom,
        routing_mode=str(routing_mode),
        forbidden_union=forbidden_union,
        geometry_tolerance_m=float(geometry_tolerance_m),
    )

    if routing_mode == "hybrid":
        offroad_connector_k = int(offroad_k)
        if roads_union_geom is None and root_nodes:
            offroad_connector_k = max(int(offroad_connector_k), int(root_alternative_k))
            if offroad_connector_k != int(offroad_k):
                mode_notes.append(
                    f"offroad_k increased from {int(offroad_k)} to {int(offroad_connector_k)} for no-road trunk-root alternatives"
                )
        _rpcst_add_hybrid_offroad_connectors(
            customers=cust,
            node_map=node_map,
            edge_rows=edge_rows,
            service_range_m=float(service_range_m),
            k_nearest=int(offroad_connector_k),
            offroad_multiplier=float(offroad_multiplier),
            forbidden_union=forbidden_union,
        )

    graph_edge_reject_stats: Dict[str, int] = {}
    G = _rpcst_build_graph_nx(
        node_map=node_map,
        edge_rows=edge_rows,
        base_feeder_cost_per_m=float(cost_feeder_per_m),
        cost_road_crossing=float(cost_road_crossing),
        forbidden_union=forbidden_union,
        road_primary_corridor=road_primary_corridor,
        road_outer_corridor=road_outer_corridor,
        road_outside_forbidden=bool(road_outside_forbidden),
        rejection_stats=graph_edge_reject_stats,
    )
    if G.number_of_nodes() == 0 or G.number_of_edges() == 0:
        raise RuntimeError("RPCST-C: candidate graph is empty after constraints.")

    cust_tbl = _rpcst_customer_table(cust)
    cust_to_taps, tap_to_customers = _rpcst_build_service_candidates(
        cust_tbl=cust_tbl,
        node_map=node_map,
        service_range_m=float(service_range_m),
        geometry_tolerance_m=float(geometry_tolerance_m),
        cost_service_per_m=float(cost_service_per_m),
        cost_tap_connection=float(cost_tap_connection),
        forbidden_union=forbidden_union,
    )
    root_ids = {str(nid) for nid, rec in root_nodes.items() if bool(rec.get("is_root", False))}
    preassignments, served_by_trunk = _rpcst_assign_trunk_served(
        cust_tbl=cust_tbl,
        cust_to_taps=cust_to_taps,
        root_node_ids=root_ids,
        max_customers_per_tap=int(max_cust_per_pole),
    )

    # Runtime floor scaled by problem size to avoid premature tiny-branch termination.
    requested_max_runtime_s = float(max_runtime_s)
    customer_count = int(len(cust_tbl))
    runtime_floor_s = max(60.0, min(300.0, 30.0 + 0.20 * float(customer_count)))
    effective_max_runtime_s = float(requested_max_runtime_s)
    if effective_max_runtime_s <= 0.0:
        effective_max_runtime_s = runtime_floor_s
        mode_notes.append(f"max_runtime_s<=0; using runtime floor {runtime_floor_s:.1f}s")
    elif effective_max_runtime_s < runtime_floor_s:
        mode_notes.append(
            f"max_runtime_s increased from {effective_max_runtime_s:.1f}s to floor {runtime_floor_s:.1f}s for customer_count={customer_count}"
        )
        effective_max_runtime_s = runtime_floor_s

    solve = _rpcst_greedy_solver(
        ctx=ctx,
        G=G,
        cust_tbl=cust_tbl,
        cust_to_taps=cust_to_taps,
        tap_to_customers=tap_to_customers,
        root_node_ids=root_ids,
        preassignments=preassignments,
        served_by_trunk=served_by_trunk,
        coverage_mode=str(coverage_mode),
        minimum_coverage_target=minimum_coverage_target,
        radial_only=bool(radial_only),
        max_total_feeder_length_m=float(max_total_feeder_length_m),
        max_feeders=int(max_feeders),
        max_runtime_s=float(effective_max_runtime_s),
        budget_limit=float(budget_limit),
        min_angle_deg=float(min_angle_deg),
        cost_new_pole=float(cost_new_pole),
        cost_branch_connection=float(cost_branch_connection),
        cost_bend_base=float(cost_bend_base),
        cost_bend_per_degree=float(cost_bend_per_degree),
        cost_non_orthogonal_bend=float(cost_non_orthogonal_bend),
        orthogonal_tolerance=float(orthogonal_tolerance),
        cost_guy_anchor=float(cost_guy_anchor),
        electrical_precheck_enabled=bool(electrical_precheck_enabled),
        pole_spac=float(pole_spac),
        existing_pole_count=int(len(poles)),
    )

    repaired_edges, repaired_status, empty_stretch_repair_report = _rpcst_repair_empty_stretches(
        ctx=ctx,
        G=G,
        cust_tbl=cust_tbl,
        cust_to_taps=cust_to_taps,
        selected_edge_rows=solve["selected_edge_rows"],
        customer_status=solve["customer_status"],
        prize_by_customer=solve.get("prize_by_customer", {}),
        root_node_ids=root_ids,
        node_map=node_map,
        pole_spac=float(pole_spac),
        max_customers_per_tap=int(max_cust_per_pole),
    )

    # Conservative pruning placeholder for now (tree remains valid and deterministic).
    pruned_edges, _pruned_status = _rpcst_prune_selected_tree(
        selected_edge_rows=repaired_edges,
        customer_status=repaired_status,
        prize_by_customer=solve.get("prize_by_customer", {}),
        root_node_ids=root_ids,
        mode=str(coverage_mode),
        minimum_coverage_target=minimum_coverage_target,
    )

    reachable_from_roots: Set[str] = set()
    try:
        for r in sorted(root_ids):
            if r not in G:
                continue
            for n in nx.node_connected_component(G, r):
                reachable_from_roots.add(str(n))
    except Exception:
        reachable_from_roots = set()

    planned_status = _rpcst_finalize_assignments(
        cust_tbl=cust_tbl,
        cust_to_taps=cust_to_taps,
        root_node_ids=root_ids,
        selected_edge_rows=pruned_edges,
        reachable_from_roots=reachable_from_roots,
        max_customers_per_tap=int(max_cust_per_pole),
    )

    # Materialize selected graph into feeder poles/lines.
    pole_ids_all = poles["pole_id"].astype(str).tolist()
    pole_pts_all = [_as_point(g) for g in poles.geometry.tolist()]
    pole_xy = {pid: pt for pid, pt in zip(pole_ids_all, pole_pts_all)}
    existing_ids = set(pole_ids_all)
    pole_ids_all_current = list(pole_ids_all)
    pole_pts_all_current = [Point(float(p.x), float(p.y)) if _is_finite_point(p) else p for p in pole_pts_all]
    pole_index_pack_all = _build_point_index(pole_pts_all_current)

    net_rows_out: List[Dict[str, Any]] = list(trunk_rows) + list(feeder_rows_existing)
    feeder_segments_no_cross: List[LineString] = []
    for rr in net_rows_out:
        if str(rr.get("ln_kind", "")).strip().upper() == "FEEDER":
            gg = rr.get("geometry")
            if isinstance(gg, LineString) and (not gg.is_empty):
                feeder_segments_no_cross.append(gg)

    (
        poles,
        net_rows_out,
        pole_xy,
        pole_index_pack_all,
        added_poles,
        added_lines,
        materialized_edge_rows,
        materialization_reject_stats,
    ) = _rpcst_materialize_selected_edges(
        ctx=ctx,
        epsg=epsg,
        poles=poles,
        pole_xy=pole_xy,
        existing_ids=existing_ids,
        pole_ids_all_current=pole_ids_all_current,
        pole_pts_all_current=pole_pts_all_current,
        pole_index_pack_all=pole_index_pack_all,
        net_rows_out=net_rows_out,
        feeder_segments_no_cross=feeder_segments_no_cross,
        selected_edge_rows=pruned_edges,
        node_map=node_map,
        root_node_ids=root_ids,
        pole_spac=float(pole_spac),
        min_sep_m=float(min_sep_m),
        min_line_snap_dist=float(min_line_snap_dist),
        no_go_union=forbidden_union,
        road_primary_corridor=road_primary_corridor,
        road_outer_corridor=road_outer_corridor,
        road_outside_forbidden=bool(road_outside_forbidden),
        geometry_tolerance_m=float(geometry_tolerance_m),
        attach_root_default=1,
        attach_backbone_default="T001",
    )

    # Final customer status must reflect what was actually materialized.
    final_status = _rpcst_finalize_assignments(
        cust_tbl=cust_tbl,
        cust_to_taps=cust_to_taps,
        root_node_ids=root_ids,
        selected_edge_rows=materialized_edge_rows,
        reachable_from_roots=reachable_from_roots,
        max_customers_per_tap=int(max_cust_per_pole),
    )

    # Build service-covered pole seeds for downstream prune logic.
    stage6_seed_serving_poles: List[str] = []
    try:
        final_pole_ids = poles["pole_id"].astype(str).tolist()
        final_pole_pts = [_as_point(g) for g in poles.geometry.tolist()]
        idx_final = _build_point_index(final_pole_pts)
        for cid, st in final_status.items():
            if not bool(st.get("served", False)):
                continue
            tap = str(st.get("tap_node_id", "")).strip()
            if tap and tap in node_map:
                tp = _as_point(node_map[tap]["pt"])
                ni, d = _nearest_point_idx(tp, idx_final, final_pole_pts)
                if int(ni) >= 0 and math.isfinite(float(d)):
                    pid = str(final_pole_ids[int(ni)])
                    if pid and pid not in stage6_seed_serving_poles:
                        stage6_seed_serving_poles.append(pid)
    except Exception:
        pass

    total_customers = int(len(cust_tbl))
    planned_served_total = int(sum(1 for _cid, rec in planned_status.items() if bool(rec.get("served", False))))
    served_total = int(sum(1 for _cid, rec in final_status.items() if bool(rec.get("served", False))))
    served_by_trunk_n = int(sum(1 for _cid, rec in final_status.items() if str(rec.get("state", "")).upper() == "SERVED_BY_TRUNK"))
    served_by_feeder_n = int(sum(1 for _cid, rec in final_status.items() if str(rec.get("state", "")).upper() == "SERVED_BY_NEW_FEEDER"))
    coverage_pct = float(100.0 * served_total / max(1, total_customers))

    service_lens = [float(rec.get("service_len_m", 0.0) or 0.0) for rec in final_status.values() if bool(rec.get("served", False))]
    svc_total_len = float(sum(service_lens)) if service_lens else 0.0
    svc_avg_len = float(svc_total_len / len(service_lens)) if service_lens else 0.0
    svc_max_len = float(max(service_lens)) if service_lens else 0.0

    FG_stats = nx.Graph()
    for er in materialized_edge_rows:
        a = str(er.get("u", "")).strip()
        b = str(er.get("v", "")).strip()
        if a and b and a != b:
            FG_stats.add_edge(a, b)
    number_of_feeders = int(sum(1 for a, b in FG_stats.edges() if (a in root_ids) or (b in root_ids)))
    number_of_branch_points = int(sum(1 for n, d in FG_stats.degree() if d >= 3))
    number_of_deadends = int(sum(1 for n, d in FG_stats.degree() if d == 1 and n not in root_ids))

    total_route_cost = float(sum(float(er.get("construction_cost", 0.0) or 0.0) for er in materialized_edge_rows))
    total_service_cost = float(
        sum(
            float(rec.get("service_cost", 0.0) or 0.0)
            for rec in final_status.values()
            if bool(rec.get("served", False))
        )
    )
    total_bend_penalty = float(
        sum(float(r.get("incremental_bend_cost", 0.0) or 0.0) for r in solve.get("iteration_logs", []))
    )

    prize_by_customer = dict(solve.get("prize_by_customer", {}) or {})
    eligible_prize_total = float(
        sum(float(prize_by_customer.get(cid, 0.0) or 0.0) for cid, rec in final_status.items() if str(rec.get("state", "")).upper() != "UNSERVED_USER_EXCLUDED")
    )
    served_prize_total = float(
        sum(float(prize_by_customer.get(cid, 0.0) or 0.0) for cid, rec in final_status.items() if bool(rec.get("served", False)))
    )
    priority_weighted_coverage_percent = float(100.0 * served_prize_total / max(1e-9, eligible_prize_total))

    # Output validation (machine-readable)
    validation_errors: List[str] = []
    try:
        # 1/2) trunk-rooted connectivity + radial no-cycle
        FG = nx.Graph()
        for er in materialized_edge_rows:
            a = str(er.get("u", "")).strip()
            b = str(er.get("v", "")).strip()
            if a and b and a != b:
                FG.add_edge(a, b)
        if FG.number_of_edges() > 0:
            # no cycles
            try:
                cyc = nx.cycle_basis(FG)
                if cyc:
                    validation_errors.append("cycle_detected_in_selected_feeder_graph")
            except Exception:
                pass
            # every component touches at least one root
            for comp in nx.connected_components(FG):
                if not (set(str(x) for x in comp) & set(root_ids)):
                    validation_errors.append("feeder_component_not_connected_to_trunk_root")

        # 3/4/5) service assignment integrity
        for cid, rec in final_status.items():
            sv = bool(rec.get("served", False))
            sl = rec.get("service_len_m", None)
            if sv:
                if rec.get("tap_node_id", "") in ("", None):
                    validation_errors.append(f"served_customer_missing_tap:{cid}")
                if sl is None:
                    validation_errors.append(f"served_customer_missing_service_length:{cid}")
                else:
                    try:
                        if float(sl) > float(service_range_m + geometry_tolerance_m) + 1e-9:
                            validation_errors.append(f"served_customer_exceeds_service_range:{cid}")
                    except Exception:
                        validation_errors.append(f"served_customer_invalid_service_length:{cid}")
                sg = rec.get("service_geometry")
                if forbidden_union is not None and isinstance(sg, LineString) and (not sg.is_empty):
                    if _rpcst_line_crosses_forbidden(sg, forbidden_union):
                        validation_errors.append(f"served_customer_service_drop_crosses_forbidden:{cid}")
            else:
                rc = _rpcst_reason_code(str(rec.get("state", "")))
                if not str(rc).strip():
                    validation_errors.append(f"unserved_customer_missing_reason_code:{cid}")
        # 6) selected feeder edges must not cross forbidden zones
        if forbidden_union is not None:
            for er in materialized_edge_rows:
                gg = er.get("geometry")
                if isinstance(gg, LineString) and (not gg.is_empty) and _rpcst_line_crosses_forbidden(gg, forbidden_union):
                    validation_errors.append(f"selected_feeder_edge_crosses_forbidden:{er.get('edge_id','')}")
    except Exception as _rpcst_val_e:
        validation_errors.append(f"validation_runtime_error:{_rpcst_val_e}")

    materialized_feeder_length_m = float(
        sum(float(er.get("length_m", 0.0) or 0.0) for er in materialized_edge_rows)
    )
    materialized_edge_ids = set(str(er.get("edge_id", "")) for er in materialized_edge_rows if str(er.get("edge_id", "")).strip())

    rpcst_report = {
        "method_name": "RPCST-C",
        "routing_mode": str(routing_mode),
        "feeder_road_mode": str(feeder_road_mode),
        "mode_notes": list(mode_notes),
        "source_root_ids_for_planning": list(source_root_ids),
        "trunk_connectivity": dict(trunk_connectivity_diag),
        "road_outside_forbidden": bool(road_outside_forbidden),
        "coverage_mode": str(coverage_mode),
        "minimum_coverage_target": minimum_coverage_target,
        "geometry_tolerance_m": float(geometry_tolerance_m),
        "service_range_m": float(service_range_m),
        "requested_max_runtime_s": float(requested_max_runtime_s),
        "effective_max_runtime_s": float(effective_max_runtime_s),
        "runtime_floor_s": float(runtime_floor_s),
        "design_status": "valid" if not validation_errors else "invalid",
        "total_customers": int(total_customers),
        "planned_served_customers_before_materialization": int(planned_served_total),
        "served_customers": int(served_total),
        "unserved_customers": int(max(0, total_customers - served_total)),
        "coverage_percent": float(coverage_pct),
        "priority_weighted_coverage_percent": float(priority_weighted_coverage_percent),
        "total_feeder_length_m": float(materialized_feeder_length_m),
        "total_service_length_m": float(svc_total_len),
        "average_service_length_m": float(svc_avg_len),
        "max_service_length_m": float(svc_max_len),
        "number_of_feeders": int(number_of_feeders),
        "number_of_branch_points": int(number_of_branch_points),
        "number_of_deadends": int(number_of_deadends),
        "number_of_guy_anchor_flags": int(sum(int(r.get("guy_n", 0) or 0) for r in solve.get("iteration_logs", []))),
        "total_route_cost": float(total_route_cost),
        "total_service_cost": float(total_service_cost),
        "total_bend_penalty": float(total_bend_penalty),
        "total_estimated_cost": float(solve.get("total_incremental_cost", 0.0) or 0.0),
        "customers_served_by_trunk": int(served_by_trunk_n),
        "customers_served_by_new_feeders": int(served_by_feeder_n),
        "number_of_selected_edges": int(len(materialized_edge_rows)),
        "number_of_selected_nodes": int(len(solve.get("selected_nodes", set()))),
        "number_of_repaired_edges": int(len(repaired_edges)),
        "number_of_planned_edges": int(len(pruned_edges)),
        "number_of_materialized_edges": int(len(materialized_edge_rows)),
        "root_retargeted_count": int(solve.get("root_retargeted_count", 0) or 0),
        "root_alternative_candidates_evaluated": int(solve.get("root_alternative_candidates_evaluated", 0) or 0),
        "trunk_preference_enabled": bool(solve.get("trunk_preference_enabled", True)),
        "trunk_preference_retargeted_count": int(solve.get("trunk_preference_retargeted_count", 0) or 0),
        "trunk_midspan_taps": dict(midspan_tap_report),
        "empty_stretch_repair": dict(empty_stretch_repair_report),
        "material_mode": str(solve.get("material_mode", MBUD.normalize_material_mode(params))),
        "material_usage_planned": dict(solve.get("material_usage", {}) or {}),
        "material_reject_stats": dict(solve.get("material_reject_stats", {}) or {}),
        "materialization_reject_stats": dict(materialization_reject_stats),
        "planned_vs_materialized_edge_delta": int(max(0, len(pruned_edges) - len(materialized_edge_rows))),
        "iteration_logs": list(solve.get("iteration_logs", [])),
        "stop_reason": str(solve.get("stop_reason", "")),
        "unserved_states": {
            cid: str(rec.get("state", ""))
            for cid, rec in sorted(final_status.items(), key=lambda t: str(t[0]))
            if not bool(rec.get("served", False))
        },
        "unserved_reason_codes": {
            cid: _rpcst_reason_code(str(rec.get("state", "")))
            for cid, rec in sorted(final_status.items(), key=lambda t: str(t[0]))
            if not bool(rec.get("served", False))
        },
        "cost_unit": str(ctx.get("rpcst_cost_unit", ctx.get("cost_unit", "cost_points")) or "cost_points"),
        "candidate_graph_edge_reject_stats": dict(graph_edge_reject_stats),
        "validation_errors": validation_errors,
    }
    inter_dir = str(ctx.get("inter_dir") or ctx.get("run_dir") or "").strip()
    if inter_dir:
        os.makedirs(inter_dir, exist_ok=True)
    rpcst_report_path = os.path.join(inter_dir, "stage6_rpcst_report.json")
    try:
        with open(rpcst_report_path, "w", encoding="utf-8") as f:
            json.dump(rpcst_report, f, indent=2, sort_keys=True)
    except Exception:
        pass
    final_report_paths: List[str] = []
    for final_dir_candidate in [
        ctx.get("final_dir"),
        ctx.get("deliverables_shp_dir"),
        ctx.get("shp_dir"),
    ]:
        final_dir_str = str(final_dir_candidate or "").strip()
        if not final_dir_str:
            continue
        try:
            os.makedirs(final_dir_str, exist_ok=True)
            final_report_path = os.path.join(final_dir_str, "stage6_rpcst_report.json")
            if final_report_path in final_report_paths:
                continue
            with open(final_report_path, "w", encoding="utf-8") as f:
                json.dump(rpcst_report, f, indent=2, sort_keys=True)
            final_report_paths.append(final_report_path)
        except Exception:
            pass
    if final_report_paths:
        ctx["stage6_rpcst_report_final_json"] = final_report_paths[0]
        ctx["stage6_rpcst_report_final_jsons"] = list(final_report_paths)

    # Diagnostics layers
    cand_diag_rows: List[Dict[str, Any]] = []
    rej_diag_rows: List[Dict[str, Any]] = []
    try:
        selected_eids = set(str(er.get("edge_id", "")) for er in pruned_edges)
        for er in edge_rows:
            egeom = er.get("geometry")
            if not isinstance(egeom, LineString) or egeom.is_empty:
                continue
            eid = str(er.get("edge_id", ""))
            if eid in materialized_edge_ids:
                cand_diag_rows.append({"reason": "selected", "geometry": egeom})
            elif eid in selected_eids:
                rej_diag_rows.append({"reason": "selected_but_not_materialized", "geometry": egeom})
            else:
                rej_diag_rows.append({"reason": "not_selected", "geometry": egeom})
    except Exception:
        pass

    out = {
        "poles": poles,
        "net_rows_out": net_rows_out,
        "added_feeder_poles": int(added_poles),
        "added_feeder_lines": int(added_lines),
        "stage6_seed_serving_poles": list(stage6_seed_serving_poles),
        "coverage_percent": float(coverage_pct),
        "outlier_cust_ids": sorted([cid for cid, rec in final_status.items() if not bool(rec.get("served", False))]),
        "customer_status": final_status,
        "candidate_diag_rows": cand_diag_rows,
        "rejected_diag_rows": rej_diag_rows,
        "rpcst_report_path": rpcst_report_path,
        "rpcst_report": rpcst_report,
    }
    return out


def run_stage(context: Dict[str, Any]) -> Dict[str, Any]:
    ctx = dict(context)
    try:
        if not ctx.get("run_dir") or not ctx.get("inter_dir") or not ctx.get("final_dir"):
            return U._fail(ctx, "Missing run directories; run Stage 1 first.")

        if not ctx.get("run_settings_path"):
            ctx["run_settings_path"] = os.path.abspath(os.path.join(ctx["run_dir"], "run_settings.json"))

        params = ctx.get("parameters") or {}
        epsg = int(params.get("crs_epsg", ctx.get("crs_epsg", 0) or 0))

        # ---- feeder de-splinter tolerance (metres). Accept multiple key spellings for compatibility.
        min_line_snap_dist = params.get("min_line_snap_dist", None)
        if min_line_snap_dist is None:
            min_line_snap_dist = params.get("minlinesnapdist", None)
        if min_line_snap_dist is None:
            min_line_snap_dist = params.get("min_line_snap_dist_m", None)
        if min_line_snap_dist is None:
            min_line_snap_dist = ctx.get("min_line_snap_dist", ctx.get("minlinesnapdist", 0.0))

        try:
            min_line_snap_dist = float(min_line_snap_dist or 0.0)
        except Exception:
            min_line_snap_dist = 0.0
        if min_line_snap_dist < 0.0:
            min_line_snap_dist = 0.0
        U._log(ctx, f"Stage6: using min_line_snap_dist={min_line_snap_dist} (raw={min_line_snap_dist!r})")

        if epsg <= 0:
            return U._need_user_input(ctx, "NEED_EPSG", "crs_epsg missing; provide EPSG to reproject into (metres).")

        # ---- customers
        cust_shp = ctx.get("customers_std_shp") if os.path.exists(str(ctx.get("customers_std_shp") or "")) else ctx.get("cust_shp")
        if not cust_shp or not os.path.exists(str(cust_shp)):
            return U._fail(ctx, "Missing customer points layer (cust_shp/customers_std_shp). Run Stage 2 first.")

        cust = gpd.read_file(str(cust_shp))
        if cust.empty:
            return U._fail(ctx, "Customer layer is empty.")
        if cust.crs is None or cust.crs.to_epsg() != epsg:
            cust = U._reproject_to_epsg(cust, epsg, ctx, "customers")

        try:
            cust = _normalize_point_family_gdf(cust, label="Customer layer")
        except ValueError as exc:
            return U._fail(ctx, str(exc))

        cols = list(cust.columns)
        id_field = ctx.get("cust_id_field") or _auto_detect_id_field(cols)

        if (not id_field) or (id_field not in cust.columns):
            if bool(ctx.get("allow_default_cust_ids")):
                prefix = str(ctx.get("default_cust_id_prefix") or "CUST_")
                start = int(ctx.get("default_cust_id_start") or 1)
                cust = _assign_default_ids(cust, prefix=prefix, start=start)
                ctx["cust_id_field"] = "cust_id"
                U._log(ctx, f"Stage6: cust_id field missing; assigned default IDs prefix={prefix} start={start}.")
            else:
                return U._need_user_input(
                    ctx,
                    "NEED_ASSIGN_DEFAULT_CUST_IDS",
                    "Customer ID field is missing. Assign deterministic default customer IDs?",
                    payload={"suggested_prefix": "CUST_", "suggested_start": 1, "reason": {"missing_field": 1}},
                )
        else:
            cust = cust.copy()
            cust["cust_id"] = cust[id_field].astype(str).str.strip()
            needs, stats = _needs_default_ids(cust, "cust_id")
            if needs:
                if bool(ctx.get("allow_default_cust_ids")):
                    prefix = str(ctx.get("default_cust_id_prefix") or "CUST_")
                    start = int(ctx.get("default_cust_id_start") or 1)
                    cust = _assign_default_ids(cust, prefix=prefix, start=start)
                    ctx["cust_id_field"] = "cust_id"
                    U._log(ctx, f"Stage6: cust_id had blanks/dups; assigned default IDs prefix={prefix} start={start}. stats={stats}")
                else:
                    return U._need_user_input(
                        ctx,
                        "NEED_ASSIGN_DEFAULT_CUST_IDS",
                        f"cust_id contains blank and/or duplicate values (blank={stats['blank']}, dup={stats['dup']}). Assign deterministic default customer IDs?",
                        payload={"suggested_prefix": "CUST_", "suggested_start": 1, "reason": stats},
                    )

        cust, value_stats = CV.apply_customer_value_config(cust, ctx)
        ctx["customer_value_requested"] = int(value_stats.get("requested", 0) or 0)
        ctx["customer_value_enabled"] = int(value_stats.get("enabled", 0) or 0)
        ctx["customer_value_active_for_run"] = int(value_stats.get("active", 0) or 0)
        ctx["customer_value_type_field_used"] = str(value_stats.get("field_name", "") or "")
        ctx["customer_value_source"] = str(value_stats.get("source", "equal_priority") or "equal_priority")
        ctx["customer_value_missing_count"] = int(value_stats.get("missing_count", 0) or 0)
        ctx["customer_value_unknown_count"] = int(value_stats.get("unknown_count", 0) or 0)
        ctx["customer_value_unknown_values"] = list(value_stats.get("unknown_values", []) or [])
        if int(value_stats.get("active", 0) or 0) == 1:
            U._log(
                ctx,
                "Stage6: customer prioritisation active "
                f"(field={ctx['customer_value_type_field_used'] or '(none)'}, "
                f"missing={ctx['customer_value_missing_count']}, "
                f"unknown={ctx['customer_value_unknown_count']}).",
            )
        elif int(ctx.get("customer_value_trim_enabled", 0) or 0) == 1:
            U._log(
                ctx,
                "Stage6: customer prioritisation requested but equal-priority fallback is being used "
                f"(field={ctx['customer_value_type_field_used'] or '(none)'}, "
                f"missing={ctx['customer_value_missing_count']}, "
                f"unknown={ctx['customer_value_unknown_count']}).",
            )

        cust["cust_id"] = cust["cust_id"].astype(str)
        cust_ids = cust["cust_id"].astype(str).tolist()
        cust_pts = [_as_point(g) for g in cust.geometry.tolist()]

        # ---- poles
        poles_path = os.path.join(ctx["final_dir"], "poles_all.shp")
        if not os.path.exists(poles_path):
            return U._fail(ctx, "Missing poles_all.shp; run Stage 5 first.")
        poles = gpd.read_file(poles_path)
        if poles.empty:
            return U._fail(ctx, "poles_all.shp is empty.")
        if poles.crs is None or poles.crs.to_epsg() != epsg:
            poles = U._reproject_to_epsg(poles, epsg, ctx, "poles_all")
        if not any(str(t).lower().startswith("point") for t in poles.geom_type.unique()):
            return U._fail(ctx, f"poles_all must be Point. Got {poles.geom_type.unique().tolist()}")

        poles = poles.copy()
        poles = _ensure_valid_pole_ids(poles)
        poles["pole_id"] = poles["pole_id"].astype(str)

        if "is_feeder" not in poles.columns:
            poles["is_feeder"] = 0
        poles["is_feeder"] = poles["is_feeder"].fillna(0).astype(int)

        if "pole_role" not in poles.columns:
            poles["pole_role"] = "UNKNOWN"

        # ---- params
        pole_spac = U.resolve_average_pole_spacing_m(ctx=ctx, params=params, default=0.0)
        max_svc_m = float(params.get("max_svc_m", ctx.get("max_svc_m", 0.0) or 0.0) or 0.0)
        if max_svc_m <= 0:
            max_svc_m = float(params.get("max_service_m", 0.0) or 0.0)
        svc_allow_m = float(params.get("svc_allow_m", ctx.get("svc_allow_m", 0.0) or 0.0) or 0.0)
        svc_allow_m = max(0.0, float(svc_allow_m))

        max_cust_per_pole = int(params.get("max_cust_per_pole", ctx.get("max_cust_per_pole", 6) or 6) or 6)
        max_cust_per_pole = max(1, int(max_cust_per_pole))

        min_cust_per_node = int(
            params.get(
                "min_cust_per_service_node",
                params.get(
                    "min_cust_per_node",
                    ctx.get("min_cust_per_service_node", ctx.get("min_cust_per_node", 2) or 2),
                ),
            )
            or 2
        )
        min_cust_per_node = max(1, int(min_cust_per_node))
        if pole_spac <= 0:
            return U._fail(ctx, f"Invalid average_pole_spacing_m={pole_spac}. Must be > 0.")
        if max_svc_m <= 0:
            return U._fail(ctx, f"Invalid max_svc_m={max_svc_m}. Must be > 0.")

        min_sep_m = max(3.0, 0.25 * pole_spac)

        chain_min_alignment_deg = float(params.get("min_angle_deg", ctx.get("min_angle_deg", 0.0) or 0.0) or 0.0)
        chain_min_alignment_deg = max(0.0, min(180.0, chain_min_alignment_deg))
        U._log(ctx, f"Stage6: chain min alignment angle={chain_min_alignment_deg:.1f} deg (from min_angle_deg)")
        min_customers_per_tap = int(
            params.get("min_customers_per_tap", ctx.get("min_customers_per_tap", 8) or 8) or 8
        )
        min_customers_per_tap = max(1, int(min_customers_per_tap))
        max_taps_per_root = int(
            params.get("max_taps_per_root", ctx.get("max_taps_per_root", 10) or 10) or 10
        )
        max_taps_per_root = max(1, int(max_taps_per_root))
        feeder_generation_mode = _normalize_feeder_generation_mode(
            params.get("feeder_generation_mode", ctx.get("feeder_generation_mode", "RPCST_C") or "RPCST_C")
        )
        U._log(ctx, f"Stage6: feeder generation mode={feeder_generation_mode}.")
        feeder_road_mode = str(
            params.get("feeder_road_mode", ctx.get("feeder_road_mode", "CROW_FLIES") or "CROW_FLIES")
        ).strip().upper()
        road_primary_m = float(params.get("road_corr_m", ctx.get("road_corr_m", 0.0) or 0.0) or 0.0)
        road_buffer_m = float(params.get("road_dev_m", ctx.get("road_dev_m", 0.0) or 0.0) or 0.0)
        road_primary_m = max(0.0, float(road_primary_m))
        road_buffer_m = max(0.0, float(road_buffer_m))
        road_outside_forbidden = bool(
            int(params.get("feeder_road_outside_forbidden", ctx.get("feeder_road_outside_forbidden", 1) or 1) or 1)
        )

        road_primary_corridor = None
        road_outer_corridor = None
        if feeder_road_mode == "ROAD_CONSTRAINED":
            roads_shp = str(ctx.get("roads_shp") or "").strip()
            if not roads_shp or (not os.path.exists(roads_shp)):
                return U._fail(ctx, "Stage6 ROAD_CONSTRAINED mode requires a roads shapefile.")
            roads = gpd.read_file(roads_shp)
            if roads.empty:
                return U._fail(ctx, "Stage6 ROAD_CONSTRAINED mode: roads shapefile is empty.")
            if roads.crs is None or roads.crs.to_epsg() != epsg:
                roads = U._reproject_to_epsg(roads, epsg, ctx, "roads_for_stage6")
            rgeoms = [g for g in roads.geometry.tolist() if g is not None and (not g.is_empty)]
            if not rgeoms:
                return U._fail(ctx, "Stage6 ROAD_CONSTRAINED mode: no valid road geometries found.")
            roads_u = unary_union(rgeoms)
            primary_w = max(0.1, float(road_primary_m))
            outer_w = max(primary_w, float(road_primary_m + road_buffer_m))
            road_primary_corridor = roads_u.buffer(primary_w)
            road_outer_corridor = roads_u.buffer(outer_w)
            U._log(
                ctx,
                f"Stage6: feeder road corridor enabled (primary={primary_w:.2f}m, buffer={max(0.0, outer_w-primary_w):.2f}m, outside_forbidden={int(road_outside_forbidden)}).",
            )
        else:
            U._log(ctx, "Stage6: feeder road corridor disabled (CROW_FLIES).")

        # ---- load trunk network from Stage5 net_lns_work
        net5 = _load_stage5_net(ctx, epsg)
        net_rows = _net_rows_from_gdf(net5)

        trunk_rows = [r for r in net_rows if int(r.get("is_trunk", 0)) == 1 or str(r.get("ln_kind", "")).upper() == "TRUNK"]
        feeder_rows_existing = [r for r in net_rows if r not in trunk_rows]

        if not trunk_rows:
            return U._fail(
                ctx,
                "Stage6 requires trunk lines from Stage5 net_lns_work.shp before feeder generation can begin.",
            )

        # ---------------------------------------------------------------------
        # Feeder generation. RPCST-C remains the default historical method.
        # ---------------------------------------------------------------------
        outlier_cust_ids: List[str] = []
        added_feeder_poles = 0
        added_feeder_lines = 0
        net_rows_out: List[Dict[str, Any]] = list(trunk_rows) + list(feeder_rows_existing)
        planner_report_path = ""
        planner_label = "DENSITY_SPINE" if feeder_generation_mode == "DENSITY_SPINE" else "RPCST-C"

        try:
            if feeder_generation_mode == "DENSITY_SPINE":
                planner_out = _density_spine_run_planner(
                    ctx=ctx,
                    epsg=epsg,
                    params=params,
                    cust=cust,
                    poles=poles,
                    trunk_rows=trunk_rows,
                    feeder_rows_existing=feeder_rows_existing,
                    pole_spac=float(pole_spac),
                    max_cust_per_pole=int(max_cust_per_pole),
                    max_svc_m=float(max_svc_m),
                    svc_allow_m=float(svc_allow_m),
                    min_sep_m=float(min_sep_m),
                    min_line_snap_dist=float(min_line_snap_dist),
                    min_angle_deg=float(chain_min_alignment_deg),
                    road_primary_corridor=road_primary_corridor,
                    road_outer_corridor=road_outer_corridor,
                    road_outside_forbidden=bool(road_outside_forbidden),
                )
            else:
                planner_out = _rpcst_run_planner(
                    ctx=ctx,
                    epsg=epsg,
                    params=params,
                    cust=cust,
                    poles=poles,
                    trunk_rows=trunk_rows,
                    feeder_rows_existing=feeder_rows_existing,
                    pole_spac=float(pole_spac),
                    max_cust_per_pole=int(max_cust_per_pole),
                    max_svc_m=float(max_svc_m),
                    svc_allow_m=float(svc_allow_m),
                    min_sep_m=float(min_sep_m),
                    min_line_snap_dist=float(min_line_snap_dist),
                    min_angle_deg=float(chain_min_alignment_deg),
                    road_primary_corridor=road_primary_corridor,
                    road_outer_corridor=road_outer_corridor,
                    road_outside_forbidden=bool(road_outside_forbidden),
                )
            poles = planner_out["poles"]
            net_rows_out = planner_out["net_rows_out"]
            added_feeder_poles = int(planner_out.get("added_feeder_poles", 0))
            added_feeder_lines = int(planner_out.get("added_feeder_lines", 0))
            outlier_cust_ids = list(planner_out.get("outlier_cust_ids", []))
            planner_report_path = str(
                planner_out.get("planner_report_path")
                or planner_out.get("density_spine_report_path")
                or planner_out.get("rpcst_report_path")
                or ""
            )
            _rep = dict(
                planner_out.get("planner_report")
                or planner_out.get("density_spine_report")
                or planner_out.get("rpcst_report")
                or {}
            )
            _tc = dict(_rep.get("trunk_connectivity", {}) or {})
            if _tc:
                U._log(
                    ctx,
                    "Stage6: trunk connectivity "
                    f"components {int(_tc.get('input_components_n', 0))} -> {int(_tc.get('output_components_n', 0))}, "
                    f"bridges_added={int(_tc.get('bridges_added', 0))}",
                )

            # Write candidate/rejected diagnostics directly from planner output.
            try:
                cand_rows = list(planner_out.get("candidate_diag_rows", []) or [])
                rej_rows = list(planner_out.get("rejected_diag_rows", []) or [])
                cand_gdf = gpd.GeoDataFrame(cand_rows, geometry="geometry", crs=f"EPSG:{epsg}") if cand_rows else gpd.GeoDataFrame({"reason": [], "geometry": []}, geometry="geometry", crs=f"EPSG:{epsg}")
                rej_gdf = gpd.GeoDataFrame(rej_rows, geometry="geometry", crs=f"EPSG:{epsg}") if rej_rows else gpd.GeoDataFrame({"reason": [], "geometry": []}, geometry="geometry", crs=f"EPSG:{epsg}")
                cand_path = os.path.join(ctx["inter_dir"], "stage6_candidate_feeders.shp")
                rej_path = os.path.join(ctx["inter_dir"], "stage6_rejected_feeders.shp")
                U._write_shp(cand_gdf, cand_path)
                U._write_shp(rej_gdf, rej_path)
                ctx["stage6_candidate_feeders_shp"] = cand_path
                ctx["stage6_rejected_feeders_shp"] = rej_path
            except Exception as _planner_diag_e:
                U._log(ctx, f"Stage6: feeder diagnostic layer write skipped due to error: {_planner_diag_e}")

            U._log(
                ctx,
                f"Stage6: {planner_label} planner complete (added_feeder_poles={added_feeder_poles}, "
                f"added_feeder_lines={added_feeder_lines}, outliers={len(set(outlier_cust_ids))}).",
            )
        except Exception as _planner_e:
            return U._fail(ctx, f"Stage6 {planner_label} planner failed: {_planner_e}")

        # ---------------------------------------------------------------------
        # Finalization only (legacy post-planner feeder surgery removed)
        # ---------------------------------------------------------------------
        final_status = dict(planner_out.get("customer_status", {}) or {})
        outlier_cust_ids = sorted(
            [str(cid).strip() for cid, rec in final_status.items() if str(cid).strip() and (not bool(rec.get("served", False)))]
        )
        cov_pct_final = float(planner_out.get("coverage_percent", 0.0) or 0.0)
        U._log(ctx, f"Stage6: {planner_label} final coverage={cov_pct_final:.2f}% (outliers={len(outlier_cust_ids)}).")

        # Write exceptions from final RPCST customer states.
        cust_pt_by_id: Dict[str, Point] = {}
        for cid, cp in zip(cust_ids, cust_pts):
            cid_s = str(cid).strip()
            if cid_s and _is_finite_point(cp):
                cust_pt_by_id[cid_s] = Point(float(cp.x), float(cp.y))

        ex = _load_or_create_exceptions(ctx, epsg)
        for cid, rec in sorted(final_status.items(), key=lambda t: str(t[0])):
            cid_s = str(cid).strip()
            if not cid_s:
                continue
            if bool(rec.get("served", False)):
                ex = _delete_exception(ex, cid_s)
                continue
            ex = _upsert_exception(
                ex,
                {
                    "cust_id": cid_s,
                    "status": "OUTLIER",
                    "reason": _rpcst_reason_code(str(rec.get("state", ""))).lower()[:50],
                    "ext_m": 0.0,
                    "add_p": 0,
                    "dist_m": float(rec.get("service_len_m", 0.0) or 0.0),
                    "geometry": cust_pt_by_id.get(cid_s),
                },
            )

        # Keep explicit no-go customer records in exceptions.
        ng_cust_path = str(ctx.get("stage2_customers_no_go_shp") or "").strip()
        if ng_cust_path and os.path.exists(ng_cust_path):
            try:
                ngc = gpd.read_file(ng_cust_path)
                if ngc.crs is None or ngc.crs.to_epsg() != epsg:
                    ngc = U._reproject_to_epsg(ngc, epsg, ctx, "customers_no_go")
                if "cust_id" in ngc.columns:
                    for cid, geom in zip(ngc["cust_id"].astype(str).tolist(), ngc.geometry.tolist()):
                        cid = str(cid or "").strip()
                        if not cid:
                            continue
                        ex = _upsert_exception(
                            ex,
                            {
                                "cust_id": cid,
                                "status": "OUTLIER",
                                "reason": "no_go_zone",
                                "ext_m": 0.0,
                                "add_p": 0,
                                "dist_m": 0.0,
                                "geometry": _as_point(geom),
                            },
                        )
            except Exception as _e:
                U._log(ctx, f"Stage6: WARNING: could not append no-go customers to exceptions: {_e}")

        ex_path = os.path.join(ctx["final_dir"], "exceptions.shp")
        U._write_shp(ex, ex_path)
        U._log(ctx, f"Stage6: wrote/updated exceptions.shp (n={len(ex)})")

        # Rebuild/sanitize generated geometry, but never redraw a supplied edited-grid network.
        if preserve_supplied_network_geometry:
            ctx["stage6_fixed_geometry_rebuild_skipped"] = 1
            ctx["stage6_fixed_geometry_sanitize_skipped"] = 1
            net = gpd.GeoDataFrame(net_rows_out, geometry="geometry", crs=f"EPSG:{epsg}")
            U._log(ctx, "Stage6: skipped line-geometry rebuild/sanitize because supplied edited-grid geometry is fixed.")
        else:
            net_rows_out = _rebuild_net_geometries_from_poles(net_rows_out, poles)
            net_rows_out, _topo_stats = _sanitize_net_topology(
                net_rows_out,
                poles,
                min_edge_len_m=float(params.get("min_edge_len_m", 0.5) or 0.5),
            )
            if any(int(v) > 0 for v in _topo_stats.values()):
                U._log(ctx, f"Stage6: topology sanitize (RPCST finalization): {_topo_stats}")

            net = gpd.GeoDataFrame(net_rows_out, geometry="geometry", crs=f"EPSG:{epsg}")
        try:
            net_preview_source = net.copy()
            net_cycle_probe, cycle_report = NTRUTH.enforce_radial_no_cycles(net.copy(), strict_trunk_priority=True)
            if preserve_supplied_network_geometry:
                net_rows_out = _net_rows_from_gdf(net)
                ctx["stage6_cycle_edges_would_remove_fixed_geometry"] = int(cycle_report.get("cycle_edges_removed", 0))
                ctx["stage6_cycle_trunk_edges_would_remove_fixed_geometry"] = int(cycle_report.get("cycle_trunk_edges_removed", 0))
                if int(cycle_report.get("cycle_edges_removed", 0)) > 0:
                    U._log(
                        ctx,
                        "Stage6 WARNING: fixed edited-grid network contains cycle edge(s) that would normally be pruned "
                        f"(cycles_before={cycle_report.get('cycle_count_before', 0)}, "
                        f"edges_would_remove={cycle_report.get('cycle_edges_removed', 0)}). "
                        "Continuing without mutating supplied trunk/feeder geometry.",
                    )
            else:
                net = net_cycle_probe
                net_rows_out = _net_rows_from_gdf(net)
            ctx["stage6_cycle_count_before"] = int(cycle_report.get("cycle_count_before", 0))
            ctx["stage6_cycle_edges_removed"] = 0 if preserve_supplied_network_geometry else int(cycle_report.get("cycle_edges_removed", 0))
            cycle_trunk_removed = [
                r
                for r in (cycle_report.get("removed_edge_records") or [])
                if (not preserve_supplied_network_geometry) and int((r or {}).get("is_trunk", 0) or 0) == 1
            ]
            ctx["stage6_cycle_trunk_edges_removed"] = int(len(cycle_trunk_removed))
            if cycle_trunk_removed:
                remove_edges = []
                for rec in cycle_trunk_removed:
                    a = str((rec or {}).get("a", "") or "").strip()
                    b = str((rec or {}).get("b", "") or "").strip()
                    if a and b and a != b:
                        remove_edges.append(tuple(sorted([a, b])))
                labels = sorted(
                    [
                        f"cycle_break:{min(str((r or {}).get('a', '')).strip(), str((r or {}).get('b', '')).strip())}"
                        f"<->{max(str((r or {}).get('a', '')).strip(), str((r or {}).get('b', '')).strip())}"
                        for r in cycle_trunk_removed
                    ]
                )
                req_raw = "STAGE6_TRUNK_REMOVAL|" + "|".join(labels)
                req_id = "TRUNKMUT-" + hashlib.sha1(req_raw.encode("utf-8")).hexdigest()[:12]
                approvals = ctx.get("trunk_mutation_approvals", {})
                approved = bool(
                    isinstance(approvals, dict)
                    and (
                        (isinstance(approvals.get(req_id), dict) and int((approvals.get(req_id) or {}).get("approved", 0) or 0) == 1)
                        or (not isinstance(approvals.get(req_id), dict) and int(approvals.get(req_id) or 0) == 1)
                    )
                )
                payload = {
                    "request_id": req_id,
                    "stage": "Stage 6",
                    "add_count": 0,
                    "remove_count": int(len(cycle_trunk_removed)),
                    "add_edges_sample": [],
                    "remove_edges_sample": labels[:12],
                }
                try:
                    preview_payload = TPVIEW.write_trunk_mutation_preview(
                        ctx,
                        net_preview_source,
                        request_id=req_id,
                        stage_label="Stage 6",
                        remove_edges=remove_edges,
                    )
                    if isinstance(preview_payload, dict) and preview_payload:
                        payload.update(preview_payload)
                except Exception as _pv_e:
                    U._log(ctx, f"Stage6: trunk mutation preview generation skipped: {_pv_e}")
                ctx["stage6_trunk_mutation_pending"] = payload
                if not approved:
                    return U._need_user_input(
                        ctx,
                        "TRUNK_MUTATION_APPROVAL",
                        "Stage6 needs to remove trunk edge(s) while enforcing radial topology. Approval is required.",
                        payload,
                    )
                U._log(
                    ctx,
                    f"Stage6: trunk mutation approval accepted (request_id={req_id}, remove={len(cycle_trunk_removed)}).",
                )
            if (not preserve_supplied_network_geometry) and int(cycle_report.get("cycle_edges_removed", 0)) > 0:
                U._log(
                    ctx,
                    f"Stage6: removed cycle edges to enforce radial network "
                    f"(cycles_before={cycle_report.get('cycle_count_before', 0)}, edges_removed={cycle_report.get('cycle_edges_removed', 0)}).",
                )
        except Exception as _cy_e:
            U._log(ctx, f"Stage6: cycle-prune pass skipped due to error: {_cy_e}")

        if "shared_spine" not in net.columns:
            net["shared_spine"] = 0
        else:
            net["shared_spine"] = net["shared_spine"].fillna(0).astype(int)

        if "len_m" not in net.columns:
            try:
                net["len_m"] = net.geometry.length.astype(float)
            except Exception:
                net["len_m"] = 0.0

        # ============================================================
        # Optional reclassification (deferred by default in amendment mode)
        # ============================================================
        defer_pole_type_classification = bool(
            int(params.get("defer_pole_type_classification", ctx.get("defer_pole_type_classification", 1) or 1) or 1)
        )
        if defer_pole_type_classification:
            U._log(ctx, "Stage6: deferred pole type classification (kept generic feeder/trunk pole types).")
        else:
            try:
                pole_xy = {}
                for pid, geom in zip(poles["pole_id"].astype(str).tolist(), poles.geometry.tolist()):
                    p = _as_point(geom)
                    if _is_finite_point(p):
                        pole_xy[str(pid)] = Point(float(p.x), float(p.y))

                net_rows_final = _net_rows_from_gdf(net)

                poles = _ensure_valid_pole_ids(poles)
                poles = _reclassify_poles_from_net(
                    ctx=ctx,
                    poles=poles,
                    net_rows_out=net_rows_final,
                    pole_xy=pole_xy,
                    params=params,
                )
            except Exception as _recl_e:
                U._log(ctx, f"Stage6: WARNING: pole reclassification skipped due to error: {_recl_e}")

        # Write poles AFTER correct reclassification

        # -------------------------
        # NO-GO ZONES: if mode is "NO_POLES_ALLOW_CROSS", push any pole that landed inside onto the boundary (+ tiny step outside)
        # -------------------------
        no_go_mode = str(
            params.get("no_go_interaction", ctx.get("no_go_interaction", "")) or ""
        ).strip().upper()

        ng_path = str(
            ctx.get("no_go_zones_shp")
            or ctx.get("no_go_shp")
            or ctx.get("exclusion_shp")
            or ""
        ).strip()

        if no_go_mode in {"NO_POLES_ALLOW_CROSS", "ALLOW_LINES_NO_POLES", "NO_POLES"}:
            if ng_path and os.path.exists(ng_path):
                try:
                    ng = gpd.read_file(ng_path)
                    # Match poles CRS if possible
                    try:
                        if poles.crs is not None and (ng.crs is None or ng.crs != poles.crs):
                            ng = ng.to_crs(poles.crs)
                    except Exception:
                        pass

                    if not ng.empty:
                        from shapely.ops import nearest_points

                        no_go_u = ng.unary_union
                        eps = float(params.get("no_go_pole_eps_m", 0.25) or 0.25)

                        new_geoms = []
                        nudged = 0

                        for g in poles.geometry.tolist():
                            p = _as_point(g)
                            if not _is_finite_point(p):
                                new_geoms.append(g)
                                continue

                            if p.within(no_go_u):
                                # nearest boundary point
                                bpt = nearest_points(p, no_go_u.boundary)[1]

                                # step a tiny amount OUTSIDE (same direction from original->boundary)
                                try:
                                    vx = bpt.x - p.x
                                    vy = bpt.y - p.y
                                    d = (vx * vx + vy * vy) ** 0.5
                                    if d > 0:
                                        bpt = Point(bpt.x + eps * (vx / d), bpt.y + eps * (vy / d))
                                except Exception:
                                    pass

                                new_geoms.append(bpt)
                                nudged += 1
                            else:
                                new_geoms.append(g)

                        if nudged:
                            poles = poles.copy()
                            poles["geometry"] = new_geoms
                            poles = poles.set_geometry("geometry")
                            U._log(ctx, f"Stage6: NO_GO_ZONES nudged {nudged} poles off no-go areas (mode={no_go_mode}).")

                except Exception as _ng_e:
                    U._log(ctx, f"Stage6: WARNING: no-go pole nudge skipped due to error: {_ng_e}")       
        
        
        try:
            poles, cust_poly_report = U.enforce_poles_outside_customer_polygons(poles, ctx, epsg)
            if int(cust_poly_report.get("moved_count", 0) or 0) > 0:
                U._log(
                    ctx,
                    "Stage6: moved "
                    f"{int(cust_poly_report['moved_count'])} pole(s) outside customer polygon footprint(s) "
                    f"(source={cust_poly_report.get('source_path', '')}).",
                )
        except Exception as _cust_poly_e:
            U._log(ctx, f"Stage6: WARNING: customer polygon pole guard skipped due to error: {_cust_poly_e}")

        U._write_shp(poles, poles_path)
        U._log(ctx, f"Stage6: updated poles_all.shp (added_feeder_poles={added_feeder_poles})")

        # Keep generated runs coherent, but preserve supplied edited-grid geometry verbatim.
        if preserve_supplied_network_geometry:
            net = gpd.GeoDataFrame(net_rows_out, geometry="geometry", crs=f"EPSG:{epsg}")
            U._log(ctx, "Stage6: skipped final line-geometry rebuild because supplied edited-grid geometry is fixed.")
        else:
            net_rows_out = _rebuild_net_geometries_from_poles(net_rows_out, poles)
            net = gpd.GeoDataFrame(net_rows_out, geometry="geometry", crs=f"EPSG:{epsg}")
        try:
            net_preview_source_final = net.copy()
            net_cycle_probe_final, cycle_report_final = NTRUTH.enforce_radial_no_cycles(net.copy(), strict_trunk_priority=True)
            if preserve_supplied_network_geometry:
                net_rows_out = _net_rows_from_gdf(net)
                ctx["stage6_cycle_edges_would_remove_final_fixed_geometry"] = int(cycle_report_final.get("cycle_edges_removed", 0))
                ctx["stage6_cycle_trunk_edges_would_remove_final_fixed_geometry"] = int(cycle_report_final.get("cycle_trunk_edges_removed", 0))
                if int(cycle_report_final.get("cycle_edges_removed", 0)) > 0:
                    U._log(
                        ctx,
                        "Stage6 WARNING: final fixed edited-grid topology pass found cycle edge(s) that would normally be pruned "
                        f"(cycles_before={cycle_report_final.get('cycle_count_before', 0)}, "
                        f"edges_would_remove={cycle_report_final.get('cycle_edges_removed', 0)}). "
                        "Continuing without mutating supplied trunk/feeder geometry.",
                    )
            else:
                net = net_cycle_probe_final
                net_rows_out = _net_rows_from_gdf(net)
            ctx["stage6_cycle_count_before_final"] = int(cycle_report_final.get("cycle_count_before", 0))
            ctx["stage6_cycle_edges_removed_final"] = 0 if preserve_supplied_network_geometry else int(cycle_report_final.get("cycle_edges_removed", 0))
            cycle_trunk_removed_final = [
                r
                for r in (cycle_report_final.get("removed_edge_records") or [])
                if (not preserve_supplied_network_geometry) and int((r or {}).get("is_trunk", 0) or 0) == 1
            ]
            ctx["stage6_cycle_trunk_edges_removed_final"] = int(len(cycle_trunk_removed_final))
            if cycle_trunk_removed_final:
                remove_edges = []
                for rec in cycle_trunk_removed_final:
                    a = str((rec or {}).get("a", "") or "").strip()
                    b = str((rec or {}).get("b", "") or "").strip()
                    if a and b and a != b:
                        remove_edges.append(tuple(sorted([a, b])))
                labels = sorted(
                    [
                        f"cycle_break:{min(str((r or {}).get('a', '')).strip(), str((r or {}).get('b', '')).strip())}"
                        f"<->{max(str((r or {}).get('a', '')).strip(), str((r or {}).get('b', '')).strip())}"
                        for r in cycle_trunk_removed_final
                    ]
                )
                req_raw = "STAGE6_FINAL_TRUNK_REMOVAL|" + "|".join(labels)
                req_id = "TRUNKMUT-" + hashlib.sha1(req_raw.encode("utf-8")).hexdigest()[:12]
                approvals = ctx.get("trunk_mutation_approvals", {})
                approved = bool(
                    isinstance(approvals, dict)
                    and (
                        (isinstance(approvals.get(req_id), dict) and int((approvals.get(req_id) or {}).get("approved", 0) or 0) == 1)
                        or (not isinstance(approvals.get(req_id), dict) and int(approvals.get(req_id) or 0) == 1)
                    )
                )
                payload = {
                    "request_id": req_id,
                    "stage": "Stage 6",
                    "add_count": 0,
                    "remove_count": int(len(cycle_trunk_removed_final)),
                    "add_edges_sample": [],
                    "remove_edges_sample": labels[:12],
                }
                try:
                    preview_payload = TPVIEW.write_trunk_mutation_preview(
                        ctx,
                        net_preview_source_final,
                        request_id=req_id,
                        stage_label="Stage 6",
                        remove_edges=remove_edges,
                    )
                    if isinstance(preview_payload, dict) and preview_payload:
                        payload.update(preview_payload)
                except Exception as _pv_e:
                    U._log(ctx, f"Stage6 final: trunk mutation preview generation skipped: {_pv_e}")
                ctx["stage6_trunk_mutation_pending_final"] = payload
                if not approved:
                    return U._need_user_input(
                        ctx,
                        "TRUNK_MUTATION_APPROVAL",
                        "Stage6 final topology pass needs to remove trunk edge(s). Approval is required.",
                        payload,
                    )
                U._log(
                    ctx,
                    f"Stage6 final: trunk mutation approval accepted (request_id={req_id}, remove={len(cycle_trunk_removed_final)}).",
                )
            if (not preserve_supplied_network_geometry) and int(cycle_report_final.get("cycle_edges_removed", 0)) > 0:
                U._log(
                    ctx,
                    f"Stage6: final no-loop enforcement removed edges={cycle_report_final.get('cycle_edges_removed', 0)}.",
                )
        except Exception as _cy2_e:
            U._log(ctx, f"Stage6: final cycle-prune skipped due to error: {_cy2_e}")

        out_net = os.path.join(ctx["inter_dir"], "net_work.shp")
        U._write_shp(net, out_net)
        U._log(ctx, f"Stage6: wrote net_work.shp (total_lines={len(net)})")

        try:
            U._write_shp(net, os.path.join(ctx["final_dir"], "net_lns.shp"))
        except Exception:
            pass

        try:
            feeders_only = net[net["ln_kind"].astype(str).str.upper() == "FEEDER"].copy()
            if not feeders_only.empty:
                feeder_path_inter = os.path.join(ctx["inter_dir"], "feeder_lns.shp")
                feeder_path_final = os.path.join(ctx["final_dir"], "feeder_lns.shp")
                U._write_shp(feeders_only, feeder_path_inter)
                try:
                    U._write_shp(feeders_only, feeder_path_final)
                except Exception:
                    pass
                ctx["stage6_feeder_lns_shp"] = feeder_path_inter
        except Exception:
            pass

        ctx["cust_id_field"] = "cust_id"
        ctx["stage6_added_fp"] = int(added_feeder_poles)
        ctx["stage6_added_fl"] = int(added_feeder_lines)
        ctx["stage6_cov_pct"] = float(cov_pct_final)
        ctx["net_work_shp"] = out_net
        ctx["exceptions_shp"] = ex_path
        ctx["stage6_method"] = str(planner_label)
        ctx["stage6_feeder_generation_mode"] = str(feeder_generation_mode)
        if planner_report_path:
            ctx["stage6_planner_report_json"] = str(planner_report_path)
            if feeder_generation_mode == "DENSITY_SPINE":
                ctx["stage6_density_spine_report_json"] = str(planner_report_path)
            else:
                ctx["stage6_rpcst_report_json"] = str(planner_report_path)
        ctx["stage6_used_cluster_mode"] = False
        ctx["stage6_outlier_cust_ids"] = sorted(set(outlier_cust_ids))

        ctx["stage6_max_cust_per_pole"] = int(max_cust_per_pole)
        ctx["stage6_min_cust_per_node"] = int(min_cust_per_node)
        ctx["stage6_seed_min_trunk_spans"] = 0
        ctx["stage6_seed_pole_count"] = 0
        ctx["stage6_seed_pole_ids"] = []
        ctx["stage6_min_customers_per_tap"] = int(min_customers_per_tap)
        ctx["stage6_max_taps_per_root"] = int(max_taps_per_root)

        root_pole_ids = _resolve_rpcst_source_root_ids(ctx, poles)
        ctx["stage6_root_pole_ids"] = list(root_pole_ids)

        report_path = os.path.join(ctx["inter_dir"], "stage6_connectivity_report.json")
        try:
            truth = NTRUTH.build_network_truth(poles, net, None, root_pole_ids)
            report = {
                "root_pole_ids": truth["root_pole_ids"],
                "components": truth["components"],
                "reachable_pole_count": truth["reachable_pole_count"],
                "unreachable_pole_count": truth["unreachable_pole_count"],
                "endpoint_mismatch_count": truth["endpoint_mismatch_count"],
                "orphan_line_count": truth["orphan_line_count"],
                "floating_component_count": int(max(0, truth["components"] - 1)),
            }
            with open(report_path, "w", encoding="utf-8") as f:
                json.dump(report, f, indent=2, sort_keys=True)
            ctx["stage6_connectivity_report_json"] = report_path
            ctx["network_truth_path"] = NTRUTH.update_network_truth(ctx, {"stage6": report, "network_truth": truth})
            U._log(
                ctx,
                f"Stage6: connectivity report roots={len(report['root_pole_ids'])} components={report['components']} reachable_poles={report['reachable_pole_count']} unreachable_poles={report['unreachable_pole_count']}"
            )
        except Exception as _conn_e:
            U._log(ctx, f"Stage6: connectivity report generation skipped due to error: {_conn_e}")

        # Create placeholder diagnostic layers so downstream review has stable artifact names.
        try:
            diag_cols = {"reason": [], "geometry": []}
            empty_lines = gpd.GeoDataFrame(diag_cols, geometry="geometry", crs=f"EPSG:{epsg}")
            cand_path = os.path.join(ctx["inter_dir"], "stage6_candidate_feeders.shp")
            rej_path = os.path.join(ctx["inter_dir"], "stage6_rejected_feeders.shp")
            if not os.path.exists(cand_path):
                U._write_shp(empty_lines, cand_path)
            if not os.path.exists(rej_path):
                U._write_shp(empty_lines, rej_path)
            ctx["stage6_candidate_feeders_shp"] = cand_path
            ctx["stage6_rejected_feeders_shp"] = rej_path
        except Exception as _diag_e:
            U._log(ctx, f"Stage6: diagnostic feeder layer creation skipped due to error: {_diag_e}")

        U._write_json(ctx["run_settings_path"], _json_safe(ctx))

        return {**ctx, "status": "OK"}

    except Exception as e:
        return U._fail(ctx, str(e))

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_settings", required=True)
    args = ap.parse_args()
    ctx = U._read_json(os.path.abspath(args.run_settings))
    out = run_stage(ctx)
    U._write_json(os.path.abspath(out.get("run_settings_path", args.run_settings)), _json_safe(out))
    if out.get("status") != "OK":
        print("Stage 6 failed:", out.get("error"))
        return 1
    print("Stage 6 complete.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())






