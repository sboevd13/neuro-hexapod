"""Regression checks for direct neural control and the adjustable MuJoCo passage."""

import os
import sys
import unittest
from unittest.mock import patch
import numpy as np

if sys.platform.startswith("linux") and not os.environ.get("DISPLAY"):
    os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

from hexapod.benchmark import run
from hexapod.geometry import JOINT_HIGH, JOINT_LOW, SERVO_SPEED
from hexapod.neural import NeuralController
from hexapod.ports import Command, DT, Scan, Sensors
from hexapod.simulation import Simulation
from hexapod.world import Passage


def observation(scan):
    return Sensors(scan.time, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), scan)


class DirectControl(unittest.TestCase):
    def test_policy_has_full_authority_in_combined_opening(self):
        # A constant policy must give the same pose regardless of command or phase.
        pose = (JOINT_LOW + JOINT_HIGH) / 2

        def fixed(batch):
            self.assertEqual(batch.shape, (2, 18))
            return np.stack((pose, np.roll(pose, 9)))

        ctrl = NeuralController(fixed)
        with patch(
            "hexapod.gait.directional_reference", side_effect=AssertionError
        ), patch("hexapod.controller.tripod", side_effect=AssertionError):
            for i in range(80):
                old = ctrl.angles.copy()
                out = ctrl.step(
                    Command(1.0, 0.2, 0.3),
                    observation(Scan(i * DT, roof_m=0.15, left_m=0.22, right_m=0.22)),
                    DT,
                )
                self.assertLessEqual(
                    np.max(abs(out.angles - old)), SERVO_SPEED * DT + 1e-9
                )
                if i > 30:
                    np.testing.assert_allclose(out.angles, pose, atol=1e-7)
                    self.assertEqual(out.mode, "combined")

    def test_dimensions_and_offset_independently_change_targets(self):
        ctrl = NeuralController()
        ctrl.command[0] = 1.0
        ctrl.phase = 0.73
        free = ctrl.predict(0.0, 0.0)
        ctrl.width = 0.44
        narrow = ctrl.predict(0.0, 0.0)
        ctrl.roof = 0.15
        both = ctrl.predict(0.0, 0.0)
        ctrl.offset = 0.025
        self.assertGreater(np.linalg.norm(free - narrow), 0.5)
        self.assertGreater(np.linalg.norm(narrow - both), 0.5)
        self.assertGreater(np.linalg.norm(both - ctrl.predict(0.0, 0.0)), 0.02)

    def test_no_motion_on_dropout_and_reverse_is_available(self):
        c = NeuralController()
        for scan in (Scan(0.0, valid=False), Scan(0.0, wall_m=0.2)):
            before = c.angles.copy()
            out = c.step(Command(1.0), observation(scan), DT)
            self.assertEqual(out.mode, "blocked" if scan.valid else "sensor_stop")
            np.testing.assert_array_equal(before, out.angles)
            self.assertEqual(
                c.step(Command(-1.0), observation(scan), DT).mode, "normal"
            )

    def test_centimetres_are_clear_dimensions_between_solid_faces(self):
        for bad in (0, -1, float("inf"), float("nan"), 501):
            with self.assertRaises(ValueError):
                Passage(bad, 15)
            with self.assertRaises(ValueError):
                Passage(45, bad)
        s = Simulation("passage", 41, passage=Passage(44.5, 15.3))
        a, b, roof = [s.model.geom(k) for k in ("wall_1", "wall_-1", "roof_passage")]
        self.assertAlmostEqual(a.pos[1] - a.size[1] - b.pos[1] - b.size[1], 0.445)
        self.assertAlmostEqual(roof.pos[2] - roof.size[2], 0.153)
        for g in (a, b, roof):
            self.assertTrue(g.contype[0] and g.conaffinity[0])
        np.testing.assert_array_equal(s.stand, NeuralController().angles)
        s.close()

    def test_real_passage_adaptation_and_ablation(self):
        wide = run("passage", 41, passage=Passage(60, 25))
        low = run("passage", 41, passage=Passage(60, 15))
        narrow = run("passage", 41, passage=Passage(44, 15))
        for row in (wide, low, narrow):
            self.assertTrue(row["accepted"], row)
            self.assertEqual(row["obstacle_contacts"], [])
        self.assertGreater(wide["body_height_cm"] - low["body_height_cm"], 3)
        self.assertGreater(low["foot_span_cm"] - narrow["foot_span_cm"], 6)
        self.assertGreater(narrow["modes"]["combined"], 100)
        self.assertFalse(
            run("passage", 41, controller="blind", passage=Passage(44, 15))["accepted"]
        )

    def test_high_roof_edges_are_not_walls_and_small_openings_stop(self):
        for height in (23, 24):
            row = run("passage", 41, passage=Passage(46, height))
            self.assertTrue(row["accepted"], row)
        for pair in ((35, 16), (46, 12), (46, 13.5)):
            row = run("passage", 41, passage=Passage(*pair))
            self.assertEqual(row["outcome"], "blocked", row)
            self.assertEqual(row["obstacle_contacts"], [])
            self.assertLess(row["x_m"], 0.63)

    def test_editor_pauses_validates_and_restarts(self):
        from hexapod.viewer import Console, pg

        app = Console("flat", 41)

        def send(key, char=""):
            app.event(pg.event.Event(pg.KEYDOWN, key=key, unicode=char))

        try:
            send(pg.K_w)
            app.step()
            send(pg.K_F2)
            app.step()
            self.assertEqual(app.sim.steps, 1)
            send(pg.K_0, "0")
            send(pg.K_RETURN)
            self.assertTrue(app.invalid)
            send(pg.K_ESCAPE)
            self.assertEqual(app.track, "flat")
            self.assertTrue(app.running)
            send(pg.K_F2)
            for c in "44,5":
                send(ord(c), c)
            send(pg.K_TAB)
            for c in "15":
                send(ord(c), c)
            app.draw()
            send(pg.K_RETURN)
            self.assertEqual(app.sim.course.passage, Passage(44.5, 15))
            self.assertEqual(app.sim.steps, 0)
            app.draw()
            send(pg.K_3)
            send(pg.K_7)
            self.assertEqual(app.sim.course.passage, Passage(44.5, 15))
            self.assertEqual(app.keyboard.read(0), Command())
        finally:
            app.close()
