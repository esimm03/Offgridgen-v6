from __future__ import annotations

import math
import os
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import geopandas as gpd


def _safe_maps_dir(ctx: Dict[str, Any]) -> str:
    maps_dir = str(ctx.get("maps_dir") or "").strip()
    if not maps_dir:
        run_dir = str(ctx.get("run_dir") or "").strip()
        if run_dir:
            maps_dir = os.path.join(run_dir, "03_maps")
        else:
            rs = str(ctx.get("run_settings_path") or "").strip()
            base = os.path.dirname(rs) if rs else os.getcwd()
            maps_dir = os.path.join(base, "03_maps")
    os.makedirs(maps_dir, exist_ok=True)
    return os.path.abspath(maps_dir)


def _edge_key(a: Any, b: Any) -> Tuple[str, str]:
    aa = str(a or "").strip()
    bb = str(b or "").strip()
    return tuple(sorted([aa, bb]))


def _edge_label(e: Tuple[str, str]) -> str:
    return f"{str(e[0])}<->{str(e[1])}"


def _endpoint_cols(df: gpd.GeoDataFrame) -> Tuple[str, str]:
    for a, b in (("from_id", "to_id"), ("a_pid", "b_pid"), ("a_id", "b_id")):
        if a in df.columns and b in df.columns:
            return a, b
    return "", ""


def _as_edge_set(edges: Optional[Sequence[Tuple[str, str]]]) -> Set[Tuple[str, str]]:
    out: Set[Tuple[str, str]] = set()
    if not edges:
        return out
    for e in edges:
        if not isinstance(e, (tuple, list)) or len(e) < 2:
            continue
        ek = _edge_key(e[0], e[1])
        if ek[0] and ek[1]:
            out.add(ek)
    return out


def _rows_with_edge_key(net: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    if net is None or net.empty:
        return net
    out = net.copy()
    a_col, b_col = _endpoint_cols(out)
    if not a_col or not b_col:
        out["__edge_key__"] = ""
        return out
    out["__edge_key__"] = [
        _edge_label(_edge_key(a, b))
        for a, b in zip(out[a_col].tolist(), out[b_col].tolist())
    ]
    return out


def _fmt_mm2(v: Any) -> str:
    try:
        f = float(v)
        if not math.isfinite(f) or f <= 0:
            return ""
        iv = int(round(f))
        if abs(f - float(iv)) <= 0.05:
            return f"{iv} mm2"
        return f"{f:.1f} mm2"
    except Exception:
        return ""


def _rows_with_cable_type(net: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    out = net.copy()
    out["__cable_type__"] = "UNKNOWN"

    if "cbl_mm2" in out.columns:
        try:
            mm_lbl = [_fmt_mm2(v) for v in out["cbl_mm2"].tolist()]
            out["__cable_type__"] = [m if m else "UNKNOWN" for m in mm_lbl]
        except Exception:
            pass

    # Fill unknowns from ln_kind/is_trunk when size is absent.
    try:
        kind = []
        if "ln_kind" in out.columns:
            kind = out["ln_kind"].astype(str).str.strip().str.upper().tolist()
        else:
            kind = [""] * len(out)
        if "is_trunk" in out.columns:
            raw = out["is_trunk"].tolist()
        else:
            raw = [0] * len(out)

        merged: List[str] = []
        for i in range(len(out)):
            cur = str(out["__cable_type__"].iloc[i] or "UNKNOWN").strip() or "UNKNOWN"
            if cur != "UNKNOWN":
                merged.append(cur)
                continue
            k = str(kind[i] if i < len(kind) else "").strip().upper()
            if k == "TRUNK":
                merged.append("TRUNK (unsized)")
                continue
            if k == "FEEDER":
                merged.append("FEEDER (unsized)")
                continue
            try:
                iv = int(float(raw[i] if i < len(raw) else 0))
            except Exception:
                iv = 0
            merged.append("TRUNK (unsized)" if iv == 1 else "FEEDER (unsized)")
        out["__cable_type__"] = merged
    except Exception:
        pass

    return out


def _write_preview_html(
    html_path: str,
    png_name: str,
    *,
    stage_label: str,
    request_id: str,
    add_edges: Sequence[Tuple[str, str]],
    remove_edges: Sequence[Tuple[str, str]],
    cable_legend: Optional[Sequence[Tuple[str, str]]] = None,
) -> None:
    add_labels = [_edge_label(e) for e in add_edges]
    rem_labels = [_edge_label(e) for e in remove_edges]
    add_li = "\n".join([f"<li>{x}</li>" for x in add_labels[:20]])
    rem_li = "\n".join([f"<li>{x}</li>" for x in rem_labels[:20]])
    if not add_li:
        add_li = "<li>(none)</li>"
    if not rem_li:
        rem_li = "<li>(none)</li>"
    cable_chips = ""
    if cable_legend:
        chips = []
        for lbl, col in cable_legend:
            chips.append(
                f'<span class="chip" style="background:{str(col)}">{str(lbl)}</span>'
            )
        cable_chips = "".join(chips)

    html = f"""<!doctype html>
<html>
<head>
  <meta charset="utf-8" />
  <title>Trunk Mutation Preview</title>
  <style>
    body {{ font-family: Arial, sans-serif; margin: 16px; color: #111; }}
    .meta {{ margin-bottom: 8px; }}
    .imgbox {{ border: 1px solid #bbb; padding: 8px; border-radius: 6px; }}
    img {{ max-width: 100%; height: auto; display: block; margin: 0 auto; }}
    .legend {{ margin-top: 8px; }}
    .chip {{ display: inline-block; margin-right: 10px; padding: 4px 8px; border-radius: 10px; color: #fff; font-size: 12px; }}
    .base {{ background: #7a8a99; }}
    .add {{ background: #1c8c3a; }}
    .rem {{ background: #c43030; }}
    .cols {{ display: grid; grid-template-columns: 1fr 1fr; gap: 16px; margin-top: 10px; }}
    h3 {{ margin: 6px 0; }}
  </style>
</head>
<body>
  <div class="meta"><b>{stage_label}</b> trunk mutation preview</div>
  <div class="meta">Request ID: {request_id}</div>
  <div class="meta">Add edges: {len(add_edges)} | Remove edges: {len(remove_edges)}</div>
  <div class="imgbox">
    <img src="{png_name}" alt="Trunk mutation preview">
    <div class="legend">
      <span class="chip base">Base lines (by cable type)</span>
      <span class="chip add">Add to trunk</span>
      <span class="chip rem">Remove from trunk</span>
    </div>
    <div class="legend">{cable_chips}</div>
  </div>
  <div class="cols">
    <div>
      <h3>Add (sample)</h3>
      <ul>{add_li}</ul>
    </div>
    <div>
      <h3>Remove (sample)</h3>
      <ul>{rem_li}</ul>
    </div>
  </div>
</body>
</html>"""
    with open(html_path, "w", encoding="utf-8") as f:
        f.write(html)


def _write_deadend_review_html(
    html_path: str,
    png_name: str,
    *,
    stage_label: str,
    request_id: str,
    candidate_rows: Sequence[Dict[str, Any]],
) -> None:
    rows_html = []
    for row in list(candidate_rows)[:20]:
        cid = str(row.get("candidate_id", "") or "").strip()
        terminal = str(row.get("terminal_pole_id", "") or "").strip()
        cut_node = str(row.get("cut_node_id", "") or "").strip()
        trunk_saved = float(row.get("trunk_cable_saved_m", 0.0) or 0.0)
        pole_count = int(row.get("pole_count", 0) or 0)
        rows_html.append(
            "<tr>"
            f"<td>{cid}</td>"
            f"<td>{terminal}</td>"
            f"<td>{cut_node}</td>"
            f"<td>{pole_count}</td>"
            f"<td>{trunk_saved:.1f}</td>"
            "</tr>"
        )
    if not rows_html:
        rows_html.append('<tr><td colspan="5">(no candidates)</td></tr>')

    html = f"""<!doctype html>
<html>
<head>
  <meta charset="utf-8" />
  <title>Unused Trunk Dead-End Review</title>
  <style>
    body {{ font-family: Arial, sans-serif; margin: 16px; color: #111; }}
    .meta {{ margin-bottom: 8px; }}
    .imgbox {{ border: 1px solid #bbb; padding: 8px; border-radius: 6px; }}
    img {{ max-width: 100%; height: auto; display: block; margin: 0 auto; }}
    .legend {{ margin-top: 8px; }}
    .chip {{ display: inline-block; margin-right: 10px; padding: 4px 8px; border-radius: 10px; color: #fff; font-size: 12px; }}
    .base {{ background: #7a8a99; }}
    .dead {{ background: #c43030; }}
    .pole {{ background: #bdbdbd; color: #111; }}
    .cand {{ background: #ff7b7b; color: #111; }}
    .node {{ background: #111; }}
    .tablebox {{ margin-top: 14px; }}
    table {{ width: 100%; border-collapse: collapse; }}
    th, td {{ border: 1px solid #ddd; padding: 6px 8px; text-align: left; font-size: 13px; }}
    th {{ background: #f4f4f4; }}
  </style>
</head>
<body>
  <div class="meta"><b>{stage_label}</b> unused trunk dead-end review</div>
  <div class="meta">Request ID: {request_id}</div>
  <div class="meta">Detected candidate segments: {len(candidate_rows)}</div>
  <div class="imgbox">
    <img src="{png_name}" alt="Unused trunk dead-end preview">
    <div class="legend">
      <span class="chip base">Current network</span>
      <span class="chip dead">Unused trunk dead-end candidates</span>
      <span class="chip pole">All poles</span>
      <span class="chip cand">Candidate poles</span>
      <span class="chip node">Cut / terminal nodes</span>
    </div>
  </div>
  <div class="tablebox">
    <table>
      <thead>
        <tr>
          <th>Candidate</th>
          <th>Terminal pole</th>
          <th>Cut node</th>
          <th>Poles</th>
          <th>Trunk saved (m)</th>
        </tr>
      </thead>
      <tbody>
        {"".join(rows_html)}
      </tbody>
    </table>
  </div>
</body>
</html>"""
    with open(html_path, "w", encoding="utf-8") as f:
        f.write(html)


def write_trunk_mutation_preview(
    ctx: Dict[str, Any],
    net: gpd.GeoDataFrame,
    *,
    request_id: str,
    stage_label: str,
    remove_edges: Optional[Sequence[Tuple[str, str]]] = None,
    add_edges: Optional[Sequence[Tuple[str, str]]] = None,
) -> Dict[str, Any]:
    """
    Create a static preview image + html for trunk mutation review.
    Returns payload fields that can be merged directly into NEED_USER_INPUT payload.
    """
    result: Dict[str, Any] = {}
    if net is None or getattr(net, "empty", True):
        return result

    add_set = _as_edge_set(add_edges)
    rem_set = _as_edge_set(remove_edges)
    if not add_set and not rem_set:
        return result

    try:
        net2 = _rows_with_edge_key(net)
        net2 = _rows_with_cable_type(net2)
        net2 = net2.copy()
        try:
            gtypes = net2.geom_type.astype(str).str.lower()
            net2 = net2[gtypes.str.startswith("line") | gtypes.str.startswith("multiline")].copy()
        except Exception:
            pass
        if net2.empty:
            return result

        edge_labels_add = set([_edge_label(e) for e in add_set])
        edge_labels_rem = set([_edge_label(e) for e in rem_set])
        add_gdf = net2[net2["__edge_key__"].isin(edge_labels_add)].copy() if "__edge_key__" in net2.columns else net2.iloc[0:0].copy()
        rem_gdf = net2[net2["__edge_key__"].isin(edge_labels_rem)].copy() if "__edge_key__" in net2.columns else net2.iloc[0:0].copy()

        maps_dir = _safe_maps_dir(ctx)
        req = str(request_id or "").strip() or "TRUNKMUT"
        png_name = f"trunk_mutation_preview_{req}.png"
        html_name = f"trunk_mutation_preview_{req}.html"
        png_path = os.path.join(maps_dir, png_name)
        html_path = os.path.join(maps_dir, html_name)

        try:
            import matplotlib.pyplot as plt

            fig, ax = plt.subplots(figsize=(9, 9), dpi=160)
            cable_palette = [
                "#355070",
                "#6d597a",
                "#b56576",
                "#e56b6f",
                "#2a9d8f",
                "#457b9d",
                "#8d99ae",
                "#6c757d",
            ]
            cable_types = sorted(
                list(
                    dict.fromkeys(
                        [
                            str(x or "").strip() or "UNKNOWN"
                            for x in net2.get("__cable_type__", []).tolist()
                        ]
                    )
                )
            )
            cable_legend: List[Tuple[str, str]] = []
            if not cable_types:
                cable_types = ["UNKNOWN"]

            for i, ctype in enumerate(cable_types):
                col = cable_palette[i % len(cable_palette)]
                part = net2[net2["__cable_type__"].astype(str) == str(ctype)].copy()
                if part.empty:
                    continue
                part.plot(
                    ax=ax,
                    color=col,
                    linewidth=1.15,
                    alpha=0.9,
                    label=f"Cable: {ctype}",
                )
                cable_legend.append((str(ctype), col))

            if not add_gdf.empty:
                add_gdf.plot(ax=ax, color="#1f9d45", linewidth=3.0, alpha=0.95, label="Add to trunk")
            if not rem_gdf.empty:
                rem_gdf.plot(ax=ax, color="#d22f2f", linewidth=3.4, alpha=1.0, label="Remove from trunk")

            ax.set_title(f"{stage_label} trunk mutation preview", fontsize=12)
            ax.set_axis_off()
            try:
                handles, labels = ax.get_legend_handles_labels()
                seen = set()
                h2 = []
                l2 = []
                for h, lab in zip(handles, labels):
                    k = str(lab or "").strip()
                    if not k or k in seen:
                        continue
                    seen.add(k)
                    h2.append(h)
                    l2.append(k)
                if h2:
                    ax.legend(h2, l2, loc="lower left", fontsize=7, frameon=True, ncol=1)
            except Exception:
                pass
            try:
                ax.set_aspect("equal", adjustable="box")
            except Exception:
                pass
            fig.tight_layout()
            fig.savefig(png_path, bbox_inches="tight")
            plt.close(fig)
        except Exception:
            return result

        _write_preview_html(
            html_path,
            png_name,
            stage_label=str(stage_label),
            request_id=req,
            add_edges=sorted(list(add_set)),
            remove_edges=sorted(list(rem_set)),
            cable_legend=cable_legend,
        )
        result["preview_png_path"] = os.path.abspath(png_path)
        result["html_path"] = os.path.abspath(html_path)
        result["preview_html_path"] = os.path.abspath(html_path)
    except Exception:
        return {}

    return result


def write_trunk_deadend_review_preview(
    ctx: Dict[str, Any],
    net: gpd.GeoDataFrame,
    *,
    request_id: str,
    stage_label: str,
    candidates: Sequence[Dict[str, Any]],
    poles: Optional[gpd.GeoDataFrame] = None,
) -> Dict[str, Any]:
    result: Dict[str, Any] = {}
    if net is None or getattr(net, "empty", True):
        return result
    candidate_list = [dict(row) for row in (candidates or []) if isinstance(row, dict)]
    if not candidate_list:
        return result
    try:
        net2 = _rows_with_edge_key(net)
        net2 = _rows_with_cable_type(net2)
        net2 = net2.copy()
        try:
            gtypes = net2.geom_type.astype(str).str.lower()
            net2 = net2[gtypes.str.startswith("line") | gtypes.str.startswith("multiline")].copy()
        except Exception:
            pass
        if net2.empty:
            return result

        highlight_edges: Set[Tuple[str, str]] = set()
        candidate_nodes: Set[str] = set()
        candidate_cut_nodes: Set[str] = set()
        candidate_terminal_nodes: Set[str] = set()
        for candidate in candidate_list:
            node_ids = [str(x).strip() for x in (candidate.get("node_ids") or []) if str(x).strip()]
            edge_ids = [str(x).strip() for x in (candidate.get("edge_ids") or []) if str(x).strip()]
            candidate_nodes.update(node_ids)
            cut_node = str(candidate.get("cut_node_id", "") or "").strip()
            terminal_node = str(candidate.get("terminal_pole_id", "") or "").strip()
            if cut_node:
                candidate_cut_nodes.add(cut_node)
            if terminal_node:
                candidate_terminal_nodes.add(terminal_node)
            if edge_ids and "ln_id" in net2.columns:
                pass
            for a_col, b_col in (_endpoint_cols(net2),):
                if not a_col or not b_col:
                    continue
                for idx, row in net2.iterrows():
                    if "ln_id" in net2.columns and str(row.get("ln_id", "") or "").strip() in edge_ids:
                        ek = _edge_key(row.get(a_col), row.get(b_col))
                        if ek[0] and ek[1]:
                            highlight_edges.add(ek)
                            continue
                    a = str(row.get(a_col, "") or "").strip()
                    b = str(row.get(b_col, "") or "").strip()
                    if a and b and a in node_ids and b in node_ids:
                        highlight_edges.add(_edge_key(a, b))

        if not highlight_edges:
            return result

        edge_labels_dead = set([_edge_label(e) for e in highlight_edges])
        dead_gdf = net2[net2["__edge_key__"].isin(edge_labels_dead)].copy() if "__edge_key__" in net2.columns else net2.iloc[0:0].copy()
        pole_gdf = None
        cand_poles = None
        if poles is not None and not getattr(poles, "empty", True) and "pole_id" in poles.columns:
            try:
                pole_gdf = poles.copy()
                gtypes = pole_gdf.geom_type.astype(str).str.lower()
                pole_gdf = pole_gdf[gtypes.str.startswith("point")].copy()
            except Exception:
                pole_gdf = None
        if pole_gdf is not None and not pole_gdf.empty and candidate_nodes:
            try:
                cand_poles = pole_gdf[pole_gdf["pole_id"].astype(str).isin(candidate_nodes)].copy()
            except Exception:
                cand_poles = None

        maps_dir = _safe_maps_dir(ctx)
        req = str(request_id or "").strip() or "TRUNKDEADEND"
        png_name = f"trunk_deadend_review_{req}.png"
        html_name = f"trunk_deadend_review_{req}.html"
        png_path = os.path.join(maps_dir, png_name)
        html_path = os.path.join(maps_dir, html_name)

        try:
            import matplotlib.pyplot as plt

            fig, ax = plt.subplots(figsize=(11, 11), dpi=180)
            net2.plot(ax=ax, color="#8a949e", linewidth=1.1, alpha=0.9, label="Current network")
            if pole_gdf is not None and not pole_gdf.empty:
                pole_gdf.plot(ax=ax, color="#c7c7c7", markersize=8, alpha=0.8, label="All poles", zorder=3)
            if cand_poles is not None and not cand_poles.empty:
                cand_poles.plot(ax=ax, color="#ff7b7b", edgecolor="#111111", linewidth=0.35, markersize=28, alpha=0.95, label="Candidate poles", zorder=5)
            if not dead_gdf.empty:
                dead_gdf.plot(ax=ax, color="#d22f2f", linewidth=3.1, alpha=1.0, label="Unused trunk dead-end")
            label_nodes = set(candidate_cut_nodes) | set(candidate_terminal_nodes)
            if pole_gdf is not None and not pole_gdf.empty and label_nodes:
                try:
                    label_df = pole_gdf[pole_gdf["pole_id"].astype(str).isin(label_nodes)].copy()
                    for _, prow in label_df.iterrows():
                        pid = str(prow.get("pole_id", "") or "").strip()
                        geom = prow.geometry
                        if not pid or geom is None or getattr(geom, "is_empty", True):
                            continue
                        label_color = "#111111" if pid in candidate_cut_nodes else "#b30000"
                        ax.annotate(
                            pid,
                            (float(geom.x), float(geom.y)),
                            xytext=(3, 3),
                            textcoords="offset points",
                            fontsize=6.5,
                            color=label_color,
                            zorder=6,
                        )
                except Exception:
                    pass
            ax.set_title(f"{stage_label} unused trunk dead-end review", fontsize=12)
            ax.set_axis_off()
            try:
                handles, labels = ax.get_legend_handles_labels()
                seen = set()
                h2 = []
                l2 = []
                for h, lab in zip(handles, labels):
                    key = str(lab or "").strip()
                    if not key or key in seen:
                        continue
                    seen.add(key)
                    h2.append(h)
                    l2.append(key)
                if h2:
                    ax.legend(h2, l2, loc="lower left", fontsize=7, frameon=True, ncol=1)
            except Exception:
                pass
            try:
                ax.set_aspect("equal", adjustable="box")
            except Exception:
                pass
            fig.tight_layout()
            fig.savefig(png_path, bbox_inches="tight")
            plt.close(fig)
        except Exception:
            return result

        _write_deadend_review_html(
            html_path,
            png_name,
            stage_label=str(stage_label),
            request_id=req,
            candidate_rows=candidate_list,
        )
        result["preview_png_path"] = os.path.abspath(png_path)
        result["html_path"] = os.path.abspath(html_path)
        result["preview_html_path"] = os.path.abspath(html_path)
    except Exception:
        return {}
    return result


def _write_deadend_redraw_review_html(
    html_path: str,
    png_name: str,
    *,
    stage_label: str,
    request_id: str,
    proposals: Sequence[Dict[str, Any]],
    candidate_results: Sequence[Dict[str, Any]],
) -> None:
    rows_html = []
    for row in list(proposals)[:20]:
        rows_html.append(
            "<tr>"
            f"<td>{str(row.get('candidate_id', '') or '')}</td>"
            f"<td>{str(row.get('anchor_pole_id', '') or '')}</td>"
            f"<td>{str(row.get('feeder_root_id', '') or '')}</td>"
            f"<td>{int(row.get('served_customer_count', 0) or 0)}</td>"
            f"<td>{float(row.get('trunk_used_m', 0.0) or 0.0):.1f}</td>"
            f"<td>{float(row.get('feeder_delta_m', 0.0) or 0.0):.1f}</td>"
            f"<td>{int(row.get('new_poles_added', 0) or 0)}</td>"
            "</tr>"
        )
    for row in list(candidate_results or []):
        if str(row.get("status", "") or "").upper() == "VALID":
            continue
        rows_html.append(
            "<tr>"
            f"<td>{str(row.get('candidate_id', '') or '')}</td>"
            "<td colspan='2'>(no feasible redraw)</td>"
            "<td>0</td><td>0.0</td><td>0.0</td><td>0</td>"
            "</tr>"
        )
    if not rows_html:
        rows_html.append('<tr><td colspan="7">(no redraw proposals)</td></tr>')

    html = f"""<!doctype html>
<html>
<head>
  <meta charset="utf-8" />
  <title>Trunk Reuse Redraw Review</title>
  <style>
    body {{ font-family: Arial, sans-serif; margin: 16px; color: #111; }}
    .meta {{ margin-bottom: 8px; }}
    .imgbox {{ border: 1px solid #bbb; padding: 8px; border-radius: 6px; }}
    img {{ max-width: 100%; height: auto; display: block; margin: 0 auto; }}
    .legend {{ margin-top: 8px; }}
    .chip {{ display: inline-block; margin-right: 10px; padding: 4px 8px; border-radius: 10px; color: #fff; font-size: 12px; }}
    .base {{ background: #7a8a99; }}
    .dead {{ background: #c43030; }}
    .old {{ background: #d18a00; }}
    .new {{ background: #1c8c3a; }}
    .tablebox {{ margin-top: 14px; }}
    table {{ width: 100%; border-collapse: collapse; }}
    th, td {{ border: 1px solid #ddd; padding: 6px 8px; text-align: left; font-size: 13px; }}
    th {{ background: #f4f4f4; }}
  </style>
</head>
<body>
  <div class="meta"><b>{stage_label}</b> trunk reuse redraw review</div>
  <div class="meta">Request ID: {request_id}</div>
  <div class="meta">Feasible redraw proposals: {len(proposals)}</div>
  <div class="imgbox">
    <img src="{png_name}" alt="Trunk reuse redraw preview">
    <div class="legend">
      <span class="chip base">Current network</span>
      <span class="chip dead">Preserved dead-end trunk</span>
      <span class="chip old">Current feeder takeoff removed</span>
      <span class="chip new">Proposed new feeder route</span>
    </div>
  </div>
  <div class="tablebox">
    <table>
      <thead>
        <tr>
          <th>Candidate</th>
          <th>Anchor Pole</th>
          <th>Feeder Root</th>
          <th>Served Customers</th>
          <th>Trunk Used (m)</th>
          <th>Feeder Δ (m)</th>
          <th>New Poles</th>
        </tr>
      </thead>
      <tbody>
        {"".join(rows_html)}
      </tbody>
    </table>
  </div>
</body>
</html>"""
    with open(html_path, "w", encoding="utf-8") as f:
        f.write(html)


def write_trunk_deadend_redraw_preview(
    ctx: Dict[str, Any],
    net: gpd.GeoDataFrame,
    *,
    request_id: str,
    stage_label: str,
    candidates: Sequence[Dict[str, Any]],
    proposals: Sequence[Dict[str, Any]],
    candidate_results: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    result: Dict[str, Any] = {}
    if net is None or getattr(net, "empty", True):
        return result
    proposals = [dict(row) for row in (proposals or []) if isinstance(row, dict)]
    if not proposals:
        return result
    candidate_map = {
        str(row.get("candidate_id", "") or "").strip(): dict(row)
        for row in (candidates or [])
        if isinstance(row, dict) and str(row.get("candidate_id", "") or "").strip()
    }
    try:
        net2 = _rows_with_edge_key(net)
        net2 = _rows_with_cable_type(net2)
        net2 = net2.copy()
        try:
            gtypes = net2.geom_type.astype(str).str.lower()
            net2 = net2[gtypes.str.startswith("line") | gtypes.str.startswith("multiline")].copy()
        except Exception:
            pass
        if net2.empty:
            return result

        dead_edges: Set[Tuple[str, str]] = set()
        remove_edges: Set[Tuple[str, str]] = set()
        add_rows: List[Dict[str, Any]] = []
        for proposal in proposals:
            candidate = candidate_map.get(str(proposal.get("candidate_id", "") or "").strip(), {})
            for pair in proposal.get("remove_edge_pairs") or []:
                if isinstance(pair, (list, tuple)) and len(pair) >= 2:
                    remove_edges.add(_edge_key(pair[0], pair[1]))
            for row in proposal.get("new_edges") or []:
                if isinstance(row, dict):
                    add_rows.append(dict(row))
            node_ids = [str(x).strip() for x in (candidate.get("node_ids") or []) if str(x).strip()]
            a_col, b_col = _endpoint_cols(net2)
            if a_col and b_col:
                for _idx, row in net2.iterrows():
                    a = str(row.get(a_col, "") or "").strip()
                    b = str(row.get(b_col, "") or "").strip()
                    if a and b and a in node_ids and b in node_ids:
                        dead_edges.add(_edge_key(a, b))

        dead_labels = set(_edge_label(e) for e in dead_edges)
        rem_labels = set(_edge_label(e) for e in remove_edges)
        dead_gdf = net2[net2["__edge_key__"].isin(dead_labels)].copy() if "__edge_key__" in net2.columns else net2.iloc[0:0].copy()
        rem_gdf = net2[net2["__edge_key__"].isin(rem_labels)].copy() if "__edge_key__" in net2.columns else net2.iloc[0:0].copy()
        add_gdf = None
        if add_rows:
            g_rows = []
            for row in add_rows:
                coords = row.get("coords") or []
                if isinstance(coords, (list, tuple)) and len(coords) >= 2:
                    try:
                        g_rows.append({"geometry": LineString([(float(x), float(y)) for x, y in coords])})
                    except Exception:
                        pass
            if g_rows:
                add_gdf = gpd.GeoDataFrame(g_rows, geometry="geometry", crs=net2.crs)

        maps_dir = _safe_maps_dir(ctx)
        req = str(request_id or "").strip() or "TRUNKREDRAW"
        png_name = f"trunk_deadend_redraw_{req}.png"
        html_name = f"trunk_deadend_redraw_{req}.html"
        png_path = os.path.join(maps_dir, png_name)
        html_path = os.path.join(maps_dir, html_name)

        try:
            import matplotlib.pyplot as plt

            fig, ax = plt.subplots(figsize=(9, 9), dpi=160)
            net2.plot(ax=ax, color="#8a949e", linewidth=1.0, alpha=0.85, label="Current network")
            if not dead_gdf.empty:
                dead_gdf.plot(ax=ax, color="#d22f2f", linewidth=3.0, alpha=1.0, label="Preserved dead-end trunk")
            if not rem_gdf.empty:
                rem_gdf.plot(ax=ax, color="#d18a00", linewidth=2.8, alpha=1.0, label="Current feeder takeoff")
            if add_gdf is not None and not add_gdf.empty:
                add_gdf.plot(ax=ax, color="#1f9d45", linewidth=3.0, alpha=1.0, label="Proposed feeder route")
            ax.set_title(f"{stage_label} trunk reuse redraw review", fontsize=12)
            ax.set_axis_off()
            try:
                handles, labels = ax.get_legend_handles_labels()
                seen = set()
                h2 = []
                l2 = []
                for h, lab in zip(handles, labels):
                    key = str(lab or "").strip()
                    if not key or key in seen:
                        continue
                    seen.add(key)
                    h2.append(h)
                    l2.append(key)
                if h2:
                    ax.legend(h2, l2, loc="lower left", fontsize=7, frameon=True, ncol=1)
            except Exception:
                pass
            try:
                ax.set_aspect("equal", adjustable="box")
            except Exception:
                pass
            fig.tight_layout()
            fig.savefig(png_path, bbox_inches="tight")
            plt.close(fig)
        except Exception:
            return result

        _write_deadend_redraw_review_html(
            html_path,
            png_name,
            stage_label=str(stage_label),
            request_id=req,
            proposals=proposals,
            candidate_results=candidate_results,
        )
        result["preview_png_path"] = os.path.abspath(png_path)
        result["html_path"] = os.path.abspath(html_path)
        result["preview_html_path"] = os.path.abspath(html_path)
    except Exception:
        return {}
    return result
