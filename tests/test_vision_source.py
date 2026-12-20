import unittest
from types import SimpleNamespace

from smart_click.vision_source import _ear_ends, _nose_tip, _points, mouth_opening


def region(*points):
    raw = [SimpleNamespace(x=x, y=y) for x, y in points]
    return SimpleNamespace(normalizedPoints=lambda: raw, pointCount=lambda: len(raw))


def bbox(x, y, width, height):
    return SimpleNamespace(
        origin=SimpleNamespace(x=x, y=y),
        size=SimpleNamespace(width=width, height=height),
    )


class PointTests(unittest.TestCase):
    def test_missing_region_gives_no_points(self):
        self.assertEqual(_points(None), [])

    def test_empty_region_gives_no_points(self):
        self.assertEqual(_points(region()), [])

    def test_points_are_floats(self):
        points = _points(region((0, 1), (0.5, 0.25)))
        self.assertEqual(points, [(0.0, 1.0), (0.5, 0.25)])

    def test_nose_without_region_is_none(self):
        landmarks = SimpleNamespace(nose=lambda: None)
        self.assertIsNone(_nose_tip(landmarks))

    def test_nose_tip_is_the_last_point(self):
        landmarks = SimpleNamespace(nose=lambda: region((0.1, 0.2), (0.3, 0.4)))
        self.assertEqual(_nose_tip(landmarks), (0.3, 0.4))

    def test_contour_without_region_is_none(self):
        landmarks = SimpleNamespace(faceContour=lambda: None)
        self.assertIsNone(_ear_ends(landmarks, bbox(0.1, 0.1, 0.2, 0.3)))


class EarEndTests(unittest.TestCase):
    def test_points_are_lifted_into_image_coords(self):
        landmarks = SimpleNamespace(
            faceContour=lambda: region((0.9, 0.5), (0.1, 0.5))
        )
        ends = _ear_ends(landmarks, bbox(0.2, 0.1, 0.4, 0.3))
        self.assertIsNotNone(ends)
        right, left = ends
        # Smaller image x is the user's right side with a front camera.
        self.assertAlmostEqual(right[0], 0.2 + 0.1 * 0.4)
        self.assertAlmostEqual(left[0], 0.2 + 0.9 * 0.4)
        self.assertAlmostEqual(right[1], 0.1 + 0.5 * 0.3)

    def test_one_point_is_not_an_outline(self):
        landmarks = SimpleNamespace(faceContour=lambda: region((0.5, 0.5)))
        self.assertIsNone(_ear_ends(landmarks, bbox(0.2, 0.1, 0.4, 0.3)))


class MouthTests(unittest.TestCase):
    def test_ratio_is_height_over_width(self):
        self.assertAlmostEqual(mouth_opening(0.5, 0.2), 0.4)
        self.assertAlmostEqual(mouth_opening(0.5, 0.0), 0.0)

    def test_no_lip_region_is_a_closed_mouth(self):
        self.assertEqual(mouth_opening(0.0, 0.0), 0.0)
        self.assertEqual(mouth_opening(0.0, 0.3), 0.0)

    def test_open_mouth_reads_higher_than_closed(self):
        closed = mouth_opening(0.45, 0.12)
        open_mouth = mouth_opening(0.45, 0.30)
        self.assertGreater(open_mouth, closed)


if __name__ == "__main__":
    unittest.main()
