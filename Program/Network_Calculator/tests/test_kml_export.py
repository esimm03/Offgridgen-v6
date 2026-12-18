import tempfile
import unittest
from pathlib import Path

import geopandas as gpd
from shapely.geometry import Point

from gridplanner_core import kml_export


class KmlExportTests(unittest.TestCase):
    def test_kml_export_writes_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            shp_path = tmp_path / "pts.shp"
            gdf = gpd.GeoDataFrame(
                {"pole_id": ["P1"]},
                geometry=[Point(1, 2)],
                crs="EPSG:4326",
            )
            gdf.to_file(shp_path)
            out_path = tmp_path / "package.kml"
            kml_export.export_layers_to_kml(
                output_path=str(out_path),
                layers=[{"name": "Poles", "path": str(shp_path), "fields": ["pole_id"]}],
                doc_name="Test",
            )
            text = out_path.read_text(encoding="utf-8")
            self.assertIn("<Placemark>", text)
            self.assertIn("P1", text)


if __name__ == "__main__":
    unittest.main()
