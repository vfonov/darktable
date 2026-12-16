"""STRESS-AD (STREAD): CLI envelopes vs the numpy/scipy reference."""
import unittest

import numpy as np
import tifffile

from test_cli import CliTestCase, read, ref, run_cli


def crop(path, n=48):
    return tifffile.imread(path).astype(np.float64)[:n, :n, :3]


def envelopes(path, shape):
    return np.fromfile(path, dtype=np.float32).reshape((6,) + shape).astype(np.float64)


class StreadCase(CliTestCase):
    def run_case(self, name, cli_args, **kw):
        img = crop(self.files[name]["lin"])
        src = self.out(f"{name}_crop48.tif")
        tifffile.imwrite(src, img.astype(np.float32))
        tag = abs(hash((name,) + tuple(map(str, cli_args))))
        outp, envp = self.out(f"stread_{tag}.tif"), self.out(f"stread_{tag}.f32")
        p = run_cli("--method", "stread", *cli_args, "--dump-envelopes", envp, src, outp)
        out = read(outp)
        g_ref, e_ref = ref.stread(img, **kw)
        return out, envelopes(envp, img.shape[:2]), g_ref, e_ref, p


class TestStreadImplicit(StreadCase):
    """Implicit steps (PCG + multigrid, tol 1e-7) vs a sparse direct solve; 1e-4."""

    CASES = [
        ("ishihara", (), {}),
        ("ishihara", ("--enhance-shadows",), dict(enhance=True)),
        ("hue_sweep", ("--radius", 20, "--attachment", 1.0), dict(radius=20, attachment=1.0)),
        ("smooth", ("--init", "image", "--steps", 2), dict(init="image", steps=2)),
        ("isoluminant", ("--encoding", "linear", "--kappa", 1e3), dict(encoding="linear", kappa=1e3)),
        ("ishihara", ("--diffusion", "iso", "--radius", 10), dict(diffusion=1, radius=10)),
        ("ishihara", ("--scale", 0.25, "--radius", 100), dict(scale=0.25, radius=100)),
    ]

    def test_matches_reference(self):
        for name, args, kw in self.CASES:
            with self.subTest(image=name, args=args):
                out, env, g_ref, e_ref, p = self.run_case(name, ("--tol", 1e-7) + args, **kw)
                self.assertIn("pcg_iterations=", p.stdout)
                self.assertLess(np.abs(env - e_ref).max(), 1e-4)
                self.assertLess(np.abs(out[..., 0] - g_ref).max(), 1e-4)
                self.assertTrue(np.array_equal(out[..., 0], out[..., 1]))


class TestStreadExplicit(StreadCase):
    """The paper's scheme (centered differences, Neumann, 50 Euler steps); 1e-5."""

    CASES = [
        ("ishihara", (), {}),
        ("hue_sweep", ("--enhance-shadows", "--lambda", 0.01), dict(enhance=True, lam=0.01)),
        ("smooth", ("--init", "image", "--dt", 0.2), dict(init="image", dt=0.2)),
    ]

    def test_matches_reference(self):
        for name, args, kw in self.CASES:
            with self.subTest(image=name, args=args):
                out, env, g_ref, e_ref, _ = self.run_case(name, ("--solver", "explicit", "--nit", 50) + args,
                                                          solver="explicit", nit=50, **kw)
                self.assertLess(np.abs(env - e_ref).max(), 1e-5)
                self.assertLess(np.abs(out[..., 0] - g_ref).max(), 1e-5)


class TestStreadCli(CliTestCase):
    def test_isoluminant_has_contrast(self):
        out, _ = self.run_method("isoluminant", "stread")
        L = ref.lstar_from_y(out[..., 0])
        w = L.shape[1]
        self.assertGreater(abs(L[:, : w // 2].mean() - L[:, w // 2:].mean()) + L.std(), 2.0)

    def test_steady_rejected(self):
        p = run_cli("--method", "stread", "--solver", "steady", self.files["smooth"]["lin"], self.out("x.tif"),
                    check=False)
        self.assertNotEqual(p.returncode, 0)


if __name__ == "__main__":
    unittest.main()
