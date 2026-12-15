"""CCPR / CCFR / E-score (Lu, Xu, Jia, IJCV 2014) on hand cases."""
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import c2g_ref as ref  # noqa: E402
import metrics  # noqa: E402


class TestMetrics(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(3)
        self.color = rng.random((48, 64, 3)) ** 2.2  # linear sRGB
        self.neutral = np.repeat(rng.random((48, 64, 1)), 3, axis=2)

    def test_neutral_image_with_its_luminance_is_perfect(self):
        Y = self.neutral[..., 1]
        m = metrics.scores(self.neutral, Y)
        self.assertAlmostEqual(m["ccpr"], 1.0, places=6)
        self.assertAlmostEqual(m["ccfr"], 1.0, places=6)
        self.assertAlmostEqual(m["escore"], 1.0, places=6)

    def test_constant_gray_preserves_nothing(self):
        m = metrics.scores(self.color, np.full(self.color.shape[:2], 0.18))
        self.assertEqual(m["ccpr"], 0.0)
        self.assertEqual(m["ccfr"], 1.0)  # no gray contrast, so nothing fabricated
        self.assertEqual(m["escore"], 0.0)

    def test_noise_on_uniform_color_is_fabricated(self):
        uniform = np.full((48, 64, 3), 0.3)
        noise = np.random.default_rng(5).random((48, 64))
        m = metrics.scores(uniform, noise)
        self.assertLess(m["ccfr"], 0.05)

    def test_lab_lightness_beats_constant_on_color(self):
        L = ref.y_from_lstar(ref.rgb_to_lab(self.color)[..., 0])
        a = metrics.scores(self.color, L)
        self.assertGreater(a["escore"], 0.5)
        self.assertGreater(a["ccfr"], 0.99)  # |dL*| <= dE: never fabricated

    def test_deterministic(self):
        g = self.color[..., 1]
        self.assertEqual(metrics.scores(self.color, g), metrics.scores(self.color, g))


if __name__ == "__main__":
    unittest.main()
