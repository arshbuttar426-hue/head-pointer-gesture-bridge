import math
import unittest

from smart_click import guide
from smart_click.config import Settings


def sample(nose_x, nose_y, target_x, target_y, error=5.0):
    return guide.FitSample(nose_x, nose_y, target_x, target_y, error)


class GuidePlanTests(unittest.TestCase):
    def test_starts_at_the_first_point(self):
        plan = guide.GuidePlan()
        self.assertEqual(plan.target_at(0.0), plan.path[0])

    def test_waits_during_the_countdown(self):
        plan = guide.GuidePlan()
        self.assertEqual(plan.target_at(plan.countdown_s - 0.1), plan.path[0])

    def test_moves_along_the_path_after_countdown(self):
        plan = guide.GuidePlan(speed=1.0)
        target = plan.target_at(plan.countdown_s + 0.425)
        self.assertAlmostEqual(target[0], -0.425, places=6)
        self.assertAlmostEqual(target[1], 0.0, places=6)

    def test_ends_after_the_path(self):
        plan = guide.GuidePlan()
        self.assertIsNone(plan.target_at(plan.countdown_s + plan.total_s() + 0.5))

    def test_progress_runs_from_zero_to_one(self):
        plan = guide.GuidePlan()
        self.assertEqual(plan.progress(0.0), 0.0)
        self.assertAlmostEqual(plan.progress(plan.countdown_s + plan.total_s() / 2), 0.5)
        self.assertEqual(plan.progress(plan.countdown_s + plan.total_s() * 2), 1.0)

    def test_target_stays_on_the_path(self):
        plan = guide.GuidePlan()
        for step in range(40):
            elapsed = plan.countdown_s + step * plan.total_s() / 40.0
            target = plan.target_at(elapsed)
            self.assertIsNotNone(target)
            self.assertLessEqual(abs(target[0]), 0.85 + 1e-9)
            self.assertLessEqual(abs(target[1]), 0.85 + 1e-9)


class ProgressTests(unittest.TestCase):
    def test_ball_moves_only_when_on_the_line(self):
        plan = guide.GuidePlan(speed=1.0)
        progress = guide.Progress()
        progress.advance(plan, error_px=10.0, tolerance_px=60.0, dt_s=1.0)
        self.assertTrue(progress.on_path)
        self.assertAlmostEqual(progress.distance, 1.0)

    def test_ball_stops_when_off_the_line(self):
        plan = guide.GuidePlan(speed=1.0)
        progress = guide.Progress(distance=0.5)
        progress.advance(plan, error_px=400.0, tolerance_px=60.0, dt_s=1.0)
        self.assertFalse(progress.on_path)
        self.assertAlmostEqual(progress.distance, 0.5)
        self.assertGreater(progress.stopped_s, 0.9)

    def test_resuming_continues_from_the_same_point(self):
        plan = guide.GuidePlan(speed=1.0)
        progress = guide.Progress(distance=0.5)
        progress.advance(plan, error_px=500.0, tolerance_px=60.0, dt_s=1.0)
        progress.advance(plan, error_px=5.0, tolerance_px=60.0, dt_s=0.5)
        self.assertAlmostEqual(progress.distance, 1.0)
        self.assertEqual(progress.stopped_s, 0.0)

    def test_run_finishes_at_the_end_of_the_path(self):
        plan = guide.GuidePlan(speed=1.0)
        progress = guide.Progress()
        for _ in range(20):
            progress.advance(plan, error_px=0.0, tolerance_px=60.0, dt_s=1.0)
        self.assertTrue(progress.done(plan))
        self.assertAlmostEqual(progress.progress(plan), 1.0)

    def test_target_follows_the_distance(self):
        plan = guide.GuidePlan()
        progress = guide.Progress(distance=0.425)
        self.assertEqual(progress.target(plan), plan.point_at_distance(0.425))


class FitTests(unittest.TestCase):
    def test_fit_recovers_a_line(self):
        values = [0.4 + 0.002 * index for index in range(50)]
        targets = [10.0 * value - 5.0 for value in values]
        fit = guide.fit_axis(values, targets)
        self.assertAlmostEqual(fit.slope, 10.0, places=6)
        self.assertAlmostEqual(fit.offset, -5.0, places=6)
        self.assertLess(fit.rms_ndc, 1e-9)

    def test_flat_input_gives_no_fit(self):
        self.assertIsNone(guide.fit_axis([0.5] * 10, [0.0] * 10))

    def test_suggestion_converts_to_edges(self):
        # True map: ndc = (nose - 0.5) / 0.1, so nose 0.4 -> -1 and 0.6 -> +1.
        samples = []
        for index in range(60):
            nose_x = 0.4 + 0.2 * index / 59.0
            nose_y = 0.3 + 0.2 * (index % 7) / 6.0
            samples.append(
                sample(
                    nose_x,
                    nose_y,
                    (nose_x - 0.5) / 0.1,
                    (nose_y - 0.4) / 0.1,
                )
            )
        suggestion = guide.suggest_map(samples, Settings(), (1000, 800), 200.0)
        self.assertIsNotNone(suggestion)
        self.assertAlmostEqual(suggestion.head_left_x, 0.4, places=5)
        self.assertAlmostEqual(suggestion.head_right_x, 0.6, places=5)
        self.assertAlmostEqual(suggestion.head_up_y, 0.5, places=5)
        self.assertAlmostEqual(suggestion.head_down_y, 0.3, places=5)
        self.assertAlmostEqual(suggestion.center_x, 0.5, places=5)
        self.assertAlmostEqual(suggestion.rms_after_px, 0.0, places=4)
        self.assertTrue(guide.span_ok(suggestion))

    def test_bad_samples_are_rejected(self):
        samples = [sample(0.5, 0.5, 0.0, 0.0, error=900.0) for _ in range(60)]
        self.assertIsNone(guide.suggest_map(samples, Settings(), (1000, 800), 150.0))

    def test_too_few_samples_are_rejected(self):
        samples = [sample(0.5, 0.5, 0.0, 0.0) for _ in range(5)]
        self.assertIsNone(guide.suggest_map(samples, Settings(), (1000, 800), 150.0))

    def test_non_finite_samples_are_skipped(self):
        samples = []
        for index in range(60):
            nose_x = 0.4 + 0.2 * index / 59.0
            nose_y = 0.5 - 0.05 * math.sin(index)
            samples.append(
                sample(nose_x, nose_y, 2.0 * nose_x - 1.0, 2.0 * nose_y - 1.0)
            )
        self.assertIsNotNone(guide.suggest_map(samples, Settings(), (1000, 800), 150.0))
        samples[10] = sample(float("nan"), 0.5, 0.0, 0.0)
        samples[20] = sample(0.5, float("inf"), 0.0, 0.0)
        suggestion = guide.suggest_map(samples, Settings(), (1000, 800), 150.0)
        self.assertIsNotNone(suggestion)
        self.assertTrue(math.isfinite(suggestion.center_x))

    def test_fit_rejects_a_bad_number(self):
        values = [0.4 + 0.002 * index for index in range(20)]
        targets = list(values)
        targets[3] = float("nan")
        self.assertIsNone(guide.fit_axis(values, targets))

    def test_fit_rejects_a_length_mismatch(self):
        self.assertIsNone(guide.fit_axis([0.1, 0.2, 0.3, 0.4], [0.1, 0.2, 0.3]))


class SpanTests(unittest.TestCase):
    def _suggestion(self, **overrides):
        values = dict(
            head_left_x=0.41,
            head_right_x=0.59,
            head_up_y=0.52,
            head_down_y=0.31,
            center_x=0.5,
            center_y=0.41,
            rms_before_px=90.0,
            rms_after_px=20.0,
            used_samples=100,
            total_samples=120,
        )
        values.update(overrides)
        return guide.MapSuggestion(**values)

    def test_a_usable_map_passes(self):
        self.assertTrue(guide.span_ok(self._suggestion()))

    def test_a_narrow_map_fails(self):
        self.assertFalse(guide.span_ok(self._suggestion(head_left_x=0.495, head_right_x=0.505)))

    def test_centre_outside_the_edges_fails(self):
        # Both edges on one side of the centre would make the pointer run backwards.
        self.assertFalse(guide.span_ok(self._suggestion(center_x=0.3)))
        self.assertFalse(guide.span_ok(self._suggestion(head_up_y=0.30, head_down_y=0.20)))

    def test_a_bad_number_fails(self):
        self.assertFalse(guide.span_ok(self._suggestion(center_x=float("nan"))))

    def test_apply_suggestion_writes_settings(self):
        settings = Settings()
        suggestion = guide.MapSuggestion(
            head_left_x=0.41,
            head_right_x=0.59,
            head_up_y=0.52,
            head_down_y=0.31,
            center_x=0.5,
            center_y=0.41,
            rms_before_px=90.0,
            rms_after_px=20.0,
            used_samples=100,
            total_samples=120,
        )
        guide.apply_suggestion(settings, suggestion)
        self.assertAlmostEqual(settings.head_left_x, 0.41)
        self.assertAlmostEqual(settings.nose_center_y, 0.41)


class ErrorTests(unittest.TestCase):
    def test_error_at_target_is_zero(self):
        size = (1000, 800)
        point = guide.ndc_to_px((0.5, -0.5), size)
        self.assertAlmostEqual(guide.error_px(point, (0.5, -0.5), size), 0.0)

    def test_error_grows_with_distance(self):
        size = (1000, 800)
        point = guide.ndc_to_px((0.0, 0.0), size)
        self.assertAlmostEqual(guide.error_px(point, (1.0, 0.0), size), 500.0)
        self.assertTrue(math.isclose(guide.error_px(point, (0.0, 1.0), size), 400.0))


if __name__ == "__main__":
    unittest.main()
