import unittest
import numpy as np
from .geometry import angle, inclination_from_vertical

class GeometryTests(unittest.TestCase):
    def test_right_angle(self):
        self.assertAlmostEqual(angle(np.array([1,0]),np.array([0,0]),np.array([0,1])),90,places=5)
    def test_straight_angle(self):
        self.assertAlmostEqual(angle(np.array([-1,0]),np.array([0,0]),np.array([1,0])),180,places=5)
    def test_zero_length_is_nan(self):
        self.assertTrue(np.isnan(angle(np.array([0,0]),np.array([0,0]),np.array([1,0]))))
    def test_upright_trunk(self):
        self.assertAlmostEqual(inclination_from_vertical(np.array([0,0]),np.array([0,-1])),0,places=5)
    def test_forward_trunk(self):
        self.assertAlmostEqual(inclination_from_vertical(np.array([0,0]),np.array([1,-1])),45,places=5)



class RepDetectionTests(unittest.TestCase):
    @staticmethod
    def _df(knee):
        import numpy as np, pandas as pd
        n = len(knee)
        return pd.DataFrame({
            "frame": range(n), "time_s": np.arange(n) / 30,
            "knee_angle_deg": knee, "hip_angle_deg": 90.0, "back_inclination_deg": 20.0,
            "selected_side": "left", "selected_side_min_visibility": 0.9,
        })

    @staticmethod
    def _squats(depths, hold=15, noise=0.0, end_at_bottom=False):
        import numpy as np
        rng = np.random.default_rng(0)
        x = [170.0] * hold
        for k, d in enumerate(depths):
            down = np.linspace(170, d, 30); up = np.linspace(d, 170, 30)
            x += list(down)
            if end_at_bottom and k == len(depths) - 1:
                x += [d] * 5
                break
            x += list(up) + [170.0] * hold
        return np.array(x) + rng.normal(0, noise, len(x))

    def test_five_deep_reps(self):
        from .analyze import detect_reps
        r = detect_reps(self._df(self._squats([80] * 5, noise=1.5)))
        self.assertEqual(len(r), 5)

    def test_shallow_reps_found(self):
        from .analyze import detect_reps
        r = detect_reps(self._df(self._squats([125] * 4)))   # jamais sous 115 : l'ancien seuil les ratait
        self.assertEqual(len(r), 4)

    def test_last_rep_kept_when_video_ends_at_bottom(self):
        from .analyze import detect_reps
        r = detect_reps(self._df(self._squats([80] * 3, end_at_bottom=True)))
        self.assertEqual(len(r), 3)
        self.assertTrue(bool(r.iloc[-1]["incomplete"]))


    def test_partial_rep_at_video_start_is_ignored(self):
        from .analyze import detect_reps
        # La vidÃ©o dÃ©marre au point bas d'un mouvement dÃ©jÃ  commencÃ©,
        # revient debout, puis contient cinq rÃ©pÃ©titions complÃ¨tes.
        initial_partial = [80.0] * 8 + list(np.linspace(80, 170, 30))
        full_reps = list(self._squats([80] * 5, hold=15))
        knee = np.array(initial_partial + full_reps)
        r = detect_reps(self._df(knee))
        self.assertEqual(len(r), 5)
        self.assertTrue((~r["incomplete"]).all())

    def test_quality_flags_visibility_and_side_changes(self):
        from .analyze import detect_reps
        knee = self._squats([80], noise=0.0)
        df = self._df(knee)
        # Signaler une visibilitÃ© faible et un changement de cÃ´tÃ© au cours du mouvement.
        df.loc[25:40, "selected_side_min_visibility"] = 0.3
        df.loc[30:35, "selected_side"] = "right"
        r = detect_reps(df)
        self.assertEqual(len(r), 1)
        self.assertIn("low_visibility", r.iloc[0]["quality_flags"])
        self.assertIn("side_changed", r.iloc[0]["quality_flags"])

    def test_standing_still_gives_no_rep(self):
        from .analyze import detect_reps
        r = detect_reps(self._df(self._squats([], hold=200, noise=1.5)))
        self.assertEqual(len(r), 0)


class InsightsTests(unittest.TestCase):
    """Analyse temporelle, retours explicables, rÃ©fÃ©rence personnelle."""

    @staticmethod
    def _run(depths, **kw):
        import numpy as np
        from .analyze import detect_reps
        from . import insights
        helper = RepDetectionTests
        knee = helper._squats(depths, **kw)
        df = helper._df(knee)
        reps = insights.add_timing(detect_reps(df), df)
        summary = insights.session_summary(reps)
        return df, reps, summary, insights

    def test_timing_columns(self):
        df, reps, summary, ins = self._run([80] * 4)
        self.assertEqual(len(reps), 4)
        self.assertTrue((reps["descent_s"] > 0).all())
        self.assertTrue((reps["ascent_s"] > 0).all())
        self.assertTrue(((reps["rep_duration_s"] - reps["descent_s"] - reps["ascent_s"]).abs() < 1e-9).all())
        self.assertTrue((reps["bottom_hold_s"] > 0).all())

    def test_incomplete_rep_has_no_ascent(self):
        import numpy as np
        df, reps, summary, ins = self._run([80] * 3, end_at_bottom=True)
        self.assertTrue(bool(reps.iloc[-1]["incomplete"]))
        self.assertTrue(np.isnan(reps.iloc[-1]["ascent_s"]))
        self.assertTrue(np.isnan(reps.iloc[-1]["rep_duration_s"]))

    def test_regular_depth_gives_info_not_notice(self):
        df, reps, summary, ins = self._run([80, 81, 80, 79, 80])
        fb = ins.make_feedback(reps, summary)
        depth = [f for f in fb if f["topic"] == "depth_consistency"]
        self.assertEqual(len(depth), 1)
        self.assertEqual(depth[0]["level"], "info")
        self.assertFalse([f for f in fb if f["topic"] == "depth_trend"])

    def test_differences_below_noise_floor_are_not_flagged(self):
        df, reps, summary, ins = self._run([80, 82, 80, 82, 80, 82])
        fb = ins.make_feedback(reps, summary)
        self.assertFalse([f for f in fb if f["topic"].endswith("_outlier")])
        self.assertFalse([f for f in fb if f["level"] == "notice"])

    def test_drifting_depth_is_reported_without_claiming_fatigue(self):
        df, reps, summary, ins = self._run([80, 88, 96, 104, 112])
        fb = ins.make_feedback(reps, summary)
        trend = [f for f in fb if f["topic"] == "depth_trend"]
        self.assertEqual(len(trend), 1)
        self.assertIn("pas une mesure de fatigue", trend[0]["message"])
        self.assertEqual([f["level"] for f in fb if f["topic"] == "depth_consistency"], ["notice"])

    def test_outlier_rep_is_named(self):
        df, reps, summary, ins = self._run([80, 80, 100, 80, 80])
        fb = ins.make_feedback(reps, summary)
        out = [f for f in fb if f["topic"] == "depth_outlier"]
        self.assertEqual(len(out), 1)
        self.assertIn("Répétition 3", out[0]["message"])
        self.assertIn("moins profonde", out[0]["message"])

    def test_flagged_rep_is_excluded_and_reported(self):
        from .analyze import detect_reps
        from . import insights
        knee = RepDetectionTests._squats([80] * 4)
        df = RepDetectionTests._df(knee)
        df.loc[100:130, "selected_side_min_visibility"] = 0.2
        reps = insights.add_timing(detect_reps(df), df)
        summary = insights.session_summary(reps)
        self.assertLess(summary["repetitions_used"], summary["repetitions_total"])
        fb = insights.make_feedback(reps, summary)
        self.assertTrue([f for f in fb if f["topic"] == "reliability"])

    def test_no_repetition_does_not_crash(self):
        from .analyze import detect_reps
        from . import insights
        df = RepDetectionTests._df(RepDetectionTests._squats([], hold=200))
        reps = insights.add_timing(detect_reps(df), df)
        summary = insights.session_summary(reps)
        fb = insights.make_feedback(reps, summary)
        self.assertEqual(summary["repetitions_total"], 0)
        self.assertEqual(fb[0]["topic"], "reliability")
        self.assertIn("avis médical", insights.feedback_text(fb))

    def test_baseline_profile_and_history(self):
        import tempfile, pandas as pd
        from pathlib import Path
        df, reps, summary, ins = self._run([80] * 4)
        with tempfile.TemporaryDirectory() as d:
            self.assertIsNone(ins.load_baseline(d, "Participant Test"))
            ins.save_baseline(d, "Participant Test", summary, "v1.mp4", "2026-12-25 10:00")
            base = ins.load_baseline(d, "Participant Test")
            self.assertAlmostEqual(base["baseline"]["knee_deg"], summary["knee_bottom"]["median"])
            # sÃ©ance suivante, nettement moins profonde : doit Ãªtre signalÃ©e par rapport Ã  la rÃ©fÃ©rence
            df2, reps2, summary2, _ = self._run([100] * 4)
            fb = ins.make_feedback(reps2, summary2, base)
            b = [f for f in fb if f["topic"] == "baseline_knee_deg"]
            self.assertEqual(len(b), 1)
            self.assertEqual(b[0]["level"], "notice")
            ins.append_session(d, "Participant Test", summary, "v1.mp4", "2026-12-25 10:00")
            ins.append_session(d, "Participant Test", summary2, "v2.mp4", "2026-12-26 10:00")
            hist = pd.read_csv(Path(d) / "Participant_Test_sessions.csv")
            self.assertEqual(len(hist), 2)

if __name__ == "__main__":
    unittest.main()
