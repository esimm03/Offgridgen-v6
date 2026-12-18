import unittest

from shapely.geometry import MultiPoint

import stage03_start_point as s03


class Stage03StartPointTests(unittest.TestCase):
    def test_iter_points_flattens_multipoint_geometry(self):
        pts = s03._iter_points(MultiPoint([(1, 2), (3, 4)]))  # noqa: SLF001

        self.assertEqual(len(pts), 2)
        self.assertEqual([(float(p.x), float(p.y)) for p in pts], [(1.0, 2.0), (3.0, 4.0)])


if __name__ == "__main__":
    unittest.main()
