import math
import random
import subprocess
import sys
import unittest
from pathlib import Path
from xml.etree import ElementTree

from arm_sketch import forward, inverse, render


class Kinematics(unittest.TestCase):
    def test_right_angle(self):
        arm = forward(120, 90, 0, 90)
        self.assertAlmostEqual(arm.tool.x, 120)
        self.assertAlmostEqual(arm.tool.y, 90)

    def test_relative_second_angle(self):
        arm = forward(5, 3, 450, -90)
        self.assertEqual(arm.shoulder_deg, 90)
        self.assertAlmostEqual(arm.tool.x, 3)
        self.assertAlmostEqual(arm.tool.y, 5)

    def test_random_roundtrips(self):
        rng = random.Random(817)
        for _ in range(300):
            a, b = rng.uniform(1, 500), rng.uniform(1, 500)
            x, y = rng.uniform(-180, 180), rng.uniform(-180, 180)
            target = forward(a, b, x, y).tool
            result = inverse(a, b, target.x, target.y)
            self.assertEqual(len(result.poses), 2)
            for pose in result.poses:
                self.assertAlmostEqual(pose.tool.x, target.x)
                self.assertAlmostEqual(pose.tool.y, target.y)

    def test_outer_radius(self):
        result = inverse(3, 4, 0, -7)
        self.assertEqual(result.status, "singular")
        self.assertEqual(result.poses[0].elbow_deg, 0)
        self.assertAlmostEqual(result.poses[0].shoulder_deg, -90)

    def test_inner_radius_with_longer_second_link(self):
        result = inverse(3, 8, 5, 0)
        self.assertEqual(len(result.poses), 1)
        self.assertAlmostEqual(result.poses[0].tool.x, 5)
        self.assertAlmostEqual(result.poses[0].elbow.x, -3)

    def test_origin(self):
        result = inverse(40, 40, 0, 0)
        self.assertEqual(result.status, "infinite")
        self.assertAlmostEqual(result.poses[0].tool.y, 0)

    def test_near_folded(self):
        for pose in inverse(30, 30, 1e-6, 0).poses:
            self.assertAlmostEqual(pose.tool.x, 1e-6, places=12)
            self.assertAlmostEqual(pose.tool.y, 0, places=12)

    def test_invalid_inputs(self):
        for params in [(1, 3, 0, 0), (1, 3, 5, 0), (0, 3, 3, 0),
                       (1, 3, math.inf, 0), (-2, 4, 3, 0)]:
            with self.assertRaises(ValueError):
                inverse(*params)
        with self.assertRaises(ValueError):
            forward(1, 2, 0, math.nan)

    def test_svg_example(self):
        result = inverse(120, 90, 100, 80)
        svg = render(result)
        ElementTree.fromstring(svg)
        self.assertEqual(svg, Path("examples/poses.svg").read_text(encoding="utf-8"))

    def test_cli_out_of_range(self):
        run = subprocess.run([sys.executable, "arm_sketch.py", "--links", "120", "90",
                              "--target", "15", "0"], capture_output=True)
        self.assertEqual(run.returncode, 2)
        self.assertNotIn(b"Traceback", run.stderr)
