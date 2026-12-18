import unittest

import geopandas as gpd
from shapely.geometry import LineString, Point

import stage06_qa_feeders_remote as s6


class Stage6TopologySanitizeTests(unittest.TestCase):
    def test_drops_short_self_and_duplicate_edges(self):
        poles = gpd.GeoDataFrame(
            [
                {"pole_id": "A", "geometry": Point(0, 0)},
                {"pole_id": "B", "geometry": Point(10, 0)},
                {"pole_id": "C", "geometry": Point(20, 0)},
            ],
            geometry="geometry",
            crs="EPSG:32735",
        )
        rows = [
            {"from_id": "A", "to_id": "A", "ln_kind": "FEEDER", "geometry": LineString([(0, 0), (0, 0)])},
            {"from_id": "A", "to_id": "B", "ln_kind": "FEEDER", "geometry": LineString([(0, 0), (10, 0)])},
            {"from_id": "B", "to_id": "A", "ln_kind": "FEEDER", "geometry": LineString([(10, 0), (0, 0)])},
            {"from_id": "B", "to_id": "C", "ln_kind": "FEEDER", "geometry": LineString([(10, 0), (10.2, 0)])},
            {"from_id": "B", "to_id": "C", "ln_kind": "TRUNK", "geometry": LineString([(10, 0), (20, 0)])},
        ]

        cleaned, stats = s6._sanitize_net_topology(rows, poles, min_edge_len_m=0.5)
        edges = {(str(r["from_id"]), str(r["to_id"]), str(r.get("ln_kind", ""))) for r in cleaned}

        self.assertEqual(len(cleaned), 2)
        self.assertIn(("A", "B", "FEEDER"), edges)
        self.assertIn(("B", "C", "TRUNK"), edges)
        self.assertGreaterEqual(int(stats["dropped_self_loop"]), 1)
        self.assertGreaterEqual(int(stats["dropped_duplicate"]), 1)
        self.assertGreaterEqual(int(stats["dropped_short"]), 1)

    def test_connected_trunk_records_root_present(self):
        poles = gpd.GeoDataFrame(
            [
                {"pole_id": "P1", "geometry": Point(0, 0)},
                {"pole_id": "P2", "geometry": Point(10, 0)},
            ],
            geometry="geometry",
            crs="EPSG:32735",
        )
        rows = [
            {
                "from_id": "P1",
                "to_id": "P2",
                "ln_kind": "TRUNK",
                "is_trunk": 1,
                "root_i": 1,
                "backbone_id": "T001",
                "geometry": LineString([(0, 0), (10, 0)]),
            }
        ]

        kept, diag = s6._ensure_source_rooted_trunk_connectivity(
            ctx={},
            trunk_rows=rows,
            poles=poles,
            source_root_ids=["P1"],
        )

        self.assertEqual(len(kept), 1)
        self.assertEqual(diag["component_mode"], "already_connected")
        self.assertEqual(diag["source_root_ids_in_trunk_graph"], ["P1"])

    def test_materialize_feeder_edge_reuses_close_parallel_feeder_segment(self):
        poles = gpd.GeoDataFrame(
            [
                {"pole_id": "A", "is_feeder": 1, "pole_role": "FEEDER", "geometry": Point(0, 0)},
                {"pole_id": "B", "is_feeder": 1, "pole_role": "FEEDER", "geometry": Point(40, 0)},
            ],
            geometry="geometry",
            crs="EPSG:32735",
        )
        pole_xy = {"A": Point(0, 0), "B": Point(40, 0)}
        pole_ids_all = ["A", "B"]
        pole_pts_all = [Point(0, 0), Point(40, 0)]
        pole_index = s6._build_point_index(pole_pts_all)  # noqa: SLF001
        net_rows_out = [
            {
                "ln_type": "feeder",
                "ln_kind": "FEEDER",
                "is_trunk": 0,
                "backbone_id": "T001",
                "root_i": 1,
                "from_id": "A",
                "to_id": "B",
                "cust_id": "",
                "geometry": LineString([(0, 0), (40, 0)]),
            }
        ]
        feeder_segments = [LineString([(0, 0), (40, 0)])]

        ok, poles2, end_pid, end_pt, added_poles, added_lines, _idx = s6._materialize_feeder_edge(  # noqa: SLF001
            start_pid="A",
            start_pt=Point(0, 0),
            end_pt=Point(40, 1),
            attach_backbone="T001",
            attach_root=1,
            pole_spac=20.0,
            min_sep_m=0.1,
            min_line_snap_dist=2.0,
            no_go_strict=None,
            road_primary_corridor=None,
            road_outer_corridor=None,
            road_outside_forbidden=False,
            existing_ids={"A", "B"},
            poles=poles,
            pole_xy=pole_xy,
            pole_ids_all_current=pole_ids_all,
            pole_pts_all_current=pole_pts_all,
            pole_index_pack_all=pole_index,
            net_rows_out=net_rows_out,
            feeder_segments_no_cross=feeder_segments,
            rejection_stats={},
        )

        self.assertTrue(ok)
        self.assertEqual(end_pid, "B")
        self.assertAlmostEqual(float(end_pt.y), 0.0, places=6)
        self.assertEqual(added_lines, 0)
        self.assertFalse(any(max(abs(float(y)) for _x, y in row["geometry"].coords) > 1e-6 for row in net_rows_out))
        self.assertGreaterEqual(len(net_rows_out), 2)
        self.assertIn("F0001", set(poles2["pole_id"].astype(str)))


if __name__ == "__main__":
    unittest.main()
