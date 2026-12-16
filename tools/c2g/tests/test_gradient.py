"""Gradient method (Farup 2018): CLI explicit mode vs the numpy reference."""
import unittest

import numpy as np
import tifffile

from test_cli import CliTestCase, read, ref, run_cli


def crop64(path):
    return tifffile.imread(path).astype(np.float64)[:64, :64, :3]


class TestGradientExplicit(CliTestCase):
    """50 explicit steps on 64x64 crops, unsmoothed tensor; L*/100 within 1e-4.

    Images with constant L* (hue_sweep, the isoluminant halves) are not used:
    there the paper's sign rule e+ . grad L* >= 0 is decided by rounding
    (grad L* ~ 1e-7), so float and double flip v at different pixels (measured
    0.008 after 50 steps on hue_sweep, Eq. 3). That is a property of the
    method, not of the port.
    """

    CASES = [
        ("ishihara", ("--metric", "lab"), dict(metric="lab")),
        ("ishihara", ("--metric", "din99"), dict(metric="din99")),
        ("ishihara", ("--metric", "din99", "--magnitude", "eq3"), dict(metric="din99", magnitude=1)),
        ("smooth", ("--metric", "din99", "--magnitude", "eq3"), dict(metric="din99", magnitude=1)),
        ("smooth", ("--metric", "lab", "--dform", "paper"), dict(metric="lab", dform=1)),
        ("smooth", ("--metric", "din99", "--grad-strength", "0.5"), dict(metric="din99", strength=0.5)),
        ("smooth", ("--diffusion", "iso"), dict(diffusion=1)),
    ]

    def test_explicit_matches_reference(self):
        for name, cli_args, kw in self.CASES:
            with self.subTest(image=name, args=cli_args):
                src = self.out(f"{name}_crop64.tif")
                tifffile.imwrite(src, crop64(self.files[name]["lin"]).astype(np.float32))
                outp = self.out(f"{name}_grad_{abs(hash(cli_args))}.tif")
                run_cli("--method", "gradient", "--solver", "explicit", "--steps", 50, "--sigma", 0,
                        *cli_args, src, outp)
                out = read(outp)
                expect = ref.gradient_explicit(crop64(self.files[name]["lin"]), 50, **kw)
                err = np.abs(ref.lstar_from_y(out[..., 0]) - ref.lstar_from_y(expect)).max() / 100
                self.assertLess(err, 1e-4)
                self.assertTrue(np.array_equal(out[..., 0], out[..., 1]))


class TestGradientCli(CliTestCase):
    def test_default_isoluminant_has_contrast(self):
        out, p = self.run_method("isoluminant", "gradient", "--time")
        L = ref.lstar_from_y(out[..., 0])
        h = L.shape[0]
        # rows are hue pairs: left/right halves differ in hue only
        steps = [abs(L[r, : L.shape[1] // 2].mean() - L[r, L.shape[1] // 2:].mean())
                 for r in (h // 8, 3 * h // 8, 5 * h // 8, 7 * h // 8)]
        self.assertGreater(np.mean(steps), 2.0)
        self.assertIn("pcg_iterations=", p.stdout)

    def test_gray_ramp_lab_identity(self):
        out, _ = self.run_method("gray_ramp", "gradient", "--metric", "lab")
        lin = read(self.files["gray_ramp"]["lin"])
        self.assertLess(np.abs(ref.lstar_from_y(out[..., 0]) - ref.lstar_from_y(lin[..., 1])).max(), 0.1)


if __name__ == "__main__":
    unittest.main()
