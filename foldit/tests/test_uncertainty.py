import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from foldit.uncertainty import decompose_uncertainty
from foldit.ensemble import analyze


class TestUncertainty(unittest.TestCase):
    def test_components(self):
        x = np.zeros((2, 2, 3, 3))
        x[:, :, 1, 0] = [[1, 3], [3, 5]]
        x[:, :, 2, 0] = 100
        scores = decompose_uncertainty(x)
        self.assertEqual(scores["within"][0, 1], 1)
        self.assertEqual(scores["between"][0, 1], 1)
        self.assertEqual(scores["local_total"][0], 2)
        self.assertTrue(np.isnan(scores["local_total"][2]))

    def test_total_variance_and_rigid_motion(self):
        x = np.random.default_rng(42).normal(size=(3, 5, 6, 3))
        d = np.linalg.norm(x[:, :, :, None] - x[:, :, None, :], axis=-1)
        scores = decompose_uncertainty(x)
        np.testing.assert_allclose(scores["total"], d.var(axis=(0, 1)))
        x[0] = x[0][..., [1, 2, 0]] + 12
        for key in ("within", "between"):
            np.testing.assert_allclose(decompose_uncertainty(x)[key], scores[key])

    def test_archives(self):
        with TemporaryDirectory() as tmp:
            paths = [Path(tmp)/"a.npz", Path(tmp)/"b.npz"]
            x = np.zeros((2, 2, 3, 3))
            x[:, :, 1, 0] = [[2, 4], [6, 8]]
            x[:, :, 2] = np.nan
            mask = np.array([[1, 1, 0]] * 2)
            np.savez(paths[0], ids=["p", "p"], chains=["A", "B"], coords=x, valid=mask, true=x[:, 0])
            np.savez(paths[1], ids=["p", "p"], chains=["B", "A"], coords=x[::-1], valid=mask, true=x[::-1, 0])
            analyze(paths, Path(tmp), plots=1)
            with np.load(Path(tmp)/"protein_0000.npz") as result:
                np.testing.assert_allclose(result["between"], 0)
                self.assertEqual(result["within"].shape, (2, 2))
            self.assertTrue((Path(tmp)/"protein_0000.png").exists())
            np.savez(paths[1], ids=["p", "p"], chains=["A", "C"], coords=x, valid=mask, true=x[:, 0])
            with self.assertRaisesRegex(ValueError, "Chain IDs"):
                analyze(paths, Path(tmp), plots=1)
