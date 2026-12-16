"""STRESS-AD vs STRESS on synthetic images: no sampling noise (spec 2d).

Speckle = std of L*/100 minus its sigma-1.5 blur over flat regions (metrics.
flat_noise); the luminance baseline gives the noise of the input itself.
"""
import unittest

from test_cli import CliTestCase
import metrics  # noqa: E402  (tools/c2g on sys.path via test_cli)


class TestStreadNoise(CliTestCase):
    def test_less_speckle_than_stress(self):
        for name in ("smooth", "hue_sweep", "ishihara"):
            with self.subTest(image=name):
                from test_cli import read
                color = read(self.files[name]["lin"])
                n = {m: metrics.flat_noise(self.run_method(name, m)[0][..., 0], color)[0]
                     for m in ("luminance", "stress", "stread")}
                print(f"  {name}: flat noise luminance {n['luminance']:.5f} stress {n['stress']:.5f} "
                      f"stread {n['stread']:.5f}")
                self.assertLess(n["stread"], 0.5 * n["stress"])
                self.assertLess(n["stread"], n["luminance"] + 2e-3)


if __name__ == "__main__":
    unittest.main()
