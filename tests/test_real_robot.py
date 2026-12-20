"""CPU-only checks. The optional robot extra supplies the numerical dependencies."""

import json
import unittest
from importlib.util import find_spec
from unittest.mock import Mock

if all(find_spec(package) for package in ("numpy", "scipy", "PIL")):
    import numpy as np

    from datum.real_robot import Calibration, Camera, Limits, Reading, fit_shifts, run
else:
    raise unittest.SkipTest("install .[robot] to check the real-robot adapter")


def action(x=0, yaw=0, width=0):
    return {
        "arm": {"x": x, "y": 0, "z": 0, "roll": 0, "pitch": 0, "yaw": yaw},
        "gripper": {"width": width},
    }


def answer(command):
    return f"</think>\n```json\n{json.dumps(command)}\n```"


class RobotTests(unittest.TestCase):
    def setUp(self):
        # Robot +y points forward. Its measured flange sits 10 cm above the tool.
        self.cal = Calibration(
            center_m=(0, 0.45, 0),
            forward_m=(0, 0.55, 0),
            left_m=(-0.1, 0.45, 0),
            down_xyzw=(1, 0, 0, 0),
            center_cm=(45, 0, 0),
            tool_offset_m=(0, 0, 0.1),
        )
        self.pose = (0, 0.45, 0.25, 1, 0, 0, 0)
        self.limits = Limits(((20, 70), (-20, 20), (1, 40)), 0.05, 0.6, 0.4)
        pixels = np.zeros((512, 512, 3), dtype=np.uint8)
        self.arm = Mock()
        self.arm.read.return_value = Reading(self.pose, 3.2, pixels, pixels)
        camera = Camera((0, 0, 512))
        self.setup = {
            "calibration": self.cal,
            "limits": self.limits,
            "agentview": camera,
            "wrist": camera,
        }

    def test_frame_and_motion(self):
        xyzrpy = self.cal.to_model(self.pose)
        np.testing.assert_allclose(xyzrpy[:3], [45, 0, 15], atol=1e-8)
        rotated = self.cal.to_robot([46, 1, 15, 3.1, 0.1, -0.1])
        np.testing.assert_allclose(self.cal.to_model(rotated), [46, 1, 15, 3.1, 0.1, -0.1])
        target = self.limits.command(self.cal, self.pose, action(x=30, width=-1))
        np.testing.assert_allclose(target.pose[:3], (0, 0.5, 0.25), atol=1e-8)
        self.assertTrue(target.limited)
        self.assertEqual(target.gripper, "close")
        for invalid in [action(yaw=0.9), action(x=float("nan")), action(width=True)]:
            with self.assertRaises(ValueError):
                self.limits.command(self.cal, self.pose, invalid)

    def test_wrist_alignment(self):
        shifts = fit_shifts([[2, 10, 4, 10, 4], [8, 10, 4, 14, 10]])
        camera = Camera((0, 0, 512), shifts)
        rgb = np.zeros((512, 512, 3), dtype=np.uint8)
        rgb[50, 100] = 255
        for height, x, y in [(0, 411, 50), (5, 413, 53), (12, 415, 56)]:
            self.assertEqual(camera.frame(rgb, height).getpixel((x, y)), (255, 255, 255))
        with self.assertRaises(ValueError):
            Camera((1, 0, 512)).frame(rgb, 10)

    def test_default_never_executes(self):
        policy = Mock(return_value=answer(action(x=1, width=1)))
        target = run(self.arm, policy, "pick up the block", steps=3, **self.setup)
        self.assertIsNone(policy.call_args.args[0].answer)
        self.assertEqual(target.gripper, "open")
        self.arm.read.assert_called_once()
        self.arm.move.assert_not_called()
        self.arm.stop.assert_not_called()

    def test_each_step_gets_a_new_measurement_and_approval(self):
        policy = Mock(return_value=answer(action(x=1)))
        self.arm.move.return_value = True
        approve = Mock(side_effect=[True, False])
        run(self.arm, policy, "pick up the block", steps=3, approve=approve, **self.setup)
        self.assertEqual(self.arm.read.call_count, 2)
        self.arm.move.assert_called_once()
        self.arm.stop.assert_called_once()

    def test_invalid_reply_cannot_move(self):
        ok = answer(action())
        for bad in ["", ok + ok, ok.replace('"width": 0', '"width": 1, "width": -1'), answer({})]:
            self.arm.reset_mock()
            with self.assertRaises(ValueError):
                run(
                    self.arm,
                    Mock(return_value=bad),
                    "lift",
                    approve=Mock(return_value=True),
                    **self.setup,
                )
            self.arm.move.assert_not_called()
            self.arm.stop.assert_called_once()
