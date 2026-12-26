
"""
Tests of the model generator.

Run from the repository root, with the Go2 MJCF file (MuJoCo Menagerie unitree_go2/go2.xml) as the last argument:

  python tools/tests/test_generator.py path/to/go2.xml

Without the file, the tests that need the Go2 model are skipped:

  python -m unittest discover -s tools/tests -t tools
"""

from __future__ import annotations

import argparse
import contextlib
import io
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from modules import common, export, selftest  # noqa: E402
from modules.legs import UNITREE_SDK, leg_order  # noqa: E402
from modules.robot import StructureError, load  # noqa: E402

GO2 = None
if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[-1].endswith((".xml", ".urdf")):
    GO2 = common.model_file(sys.argv.pop())

needs_go2 = unittest.skipIf(GO2 is None, "no Go2 model file given")


class Literals(unittest.TestCase):
    def test_a_literal_gives_back_the_float32_value(self) -> None:
        rng = np.random.default_rng(1)
        for x in np.concatenate([rng.normal(size=500), rng.normal(size=500) * 1e-6, rng.normal(size=500) * 1e4]):
            text = export.lit(x)
            self.assertTrue(text.endswith("f"), text)
            self.assertEqual(np.float32(text[:-1]), np.float32(x), text)

    def test_zero_keeps_its_sign_and_integers_stay_floats(self) -> None:
        self.assertEqual(export.lit(0.0), "0.0f")
        self.assertEqual(export.lit(6.0), "6.0f")
        self.assertEqual(export.lit(-0.5), "-0.5f")

    def test_infinity_uses_the_macro(self) -> None:
        self.assertEqual(export.lit(np.inf), "INFINITY")
        self.assertEqual(export.lit(-np.inf), "-INFINITY")

    def test_tiny_values_use_the_scientific_form(self) -> None:
        self.assertIn("e", export.lit(1.5e-7))


class Names(unittest.TestCase):
    def test_module_names_are_lower_case_words(self) -> None:
        self.assertEqual(common.module_name("Unitree Go2"), "unitree_go2")
        self.assertEqual(common.module_name("Go2"), "go2")

    def test_a_name_must_start_with_a_letter(self) -> None:
        with self.assertRaises(SystemExit):
            common.module_name("2go")


@needs_go2
class Go2(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.robot = load(GO2)

    def test_the_file_order_is_fl_fr_rl_rr(self) -> None:
        self.assertEqual([leg.name for leg in self.robot.legs], ["FL", "FR", "RL", "RR"])

    def test_the_unitree_order_permutes_the_legs(self) -> None:
        self.assertEqual(leg_order(self.robot, UNITREE_SDK), [1, 0, 3, 2])

    def test_the_default_order_is_the_file_order(self) -> None:
        self.assertEqual(leg_order(self.robot, None), [0, 1, 2, 3])

    def test_an_order_must_name_every_leg_once(self) -> None:
        with self.assertRaises(StructureError):
            leg_order(self.robot, "FR,FL,RR")
        with self.assertRaises(StructureError):
            leg_order(self.robot, "FR,FR,RR,RL")

    def test_the_generated_text_is_the_same_every_time(self) -> None:
        order = leg_order(self.robot, UNITREE_SDK)
        a = export.generate(self.robot, "Go2", "home", 1e-4, order)
        b = export.generate(self.robot, "Go2", "home", 1e-4, order)
        self.assertEqual(a, b)

    def test_the_header_names_the_legs_in_the_requested_order(self) -> None:
        text = export.generate(self.robot, "Go2", "home", 1e-4, leg_order(self.robot, UNITREE_SDK))
        self.assertIn('LEG_NAMES[LEGS] = {"FR", "FL", "RR", "RL"}', text)
        self.assertIn("MUJOCO_LEG[LEGS] = {1, 0, 3, 2}", text)

    def test_the_checked_in_header_is_what_the_generator_writes(self) -> None:
        header = common.GENERATED_DIR / "go2.cuh"
        if not header.exists():
            self.skipTest("no checked-in Go2 header")
        args = argparse.Namespace(model=GO2, name="Go2", out_dir=common.GENERATED_DIR, armature=None, damping=None, foot=None, home_key="home", leg_order=UNITREE_SDK, axis_tolerance=1e-4, check=True)
        with contextlib.redirect_stdout(io.StringIO()):
            export.run(args)

    def test_the_frame_handling_survives_scrambled_body_frames(self) -> None:
        with contextlib.redirect_stdout(io.StringIO()):
            selftest.run(argparse.Namespace(model=GO2))

    def test_a_missing_foot_name_is_an_error(self) -> None:
        with self.assertRaises(StructureError):
            load(GO2, foot="no_such_foot_{leg}")


if __name__ == "__main__":
    unittest.main()
