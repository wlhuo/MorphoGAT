import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from morphogat.config import Config
from morphogat.datasets import describe_patch
from morphogat.experiment import SECTIONS, VARIANTS, predict, train_model
from morphogat.graphs import prepare
from morphogat.model import combine


class PipelineTests(unittest.TestCase):
    def test_image_features(self):
        f = describe_patch(np.zeros((64, 64, 3), dtype=np.uint8))
        self.assertEqual(f.shape, (65,))
        np.testing.assert_allclose(f[-48:].reshape(3, 16).sum(1), 1)

    def test_no_target_leakage(self):
        rng = np.random.default_rng(4)
        v = dict(
            x=rng.normal(size=(12, 4)),
            y=np.ones((12, 2)),
            mask=np.ones(12, bool),
            f=rng.normal(size=(12, 65)),
            spatial=rng.normal(size=(12, 2)),
            rna_pca=rng.normal(size=(12, 3)),
        )
        g = prepare(v, Config(), "cpu", False)
        self.assertIsNone(g["y"])
        self.assertNotIn("protein", g["graphs"])
        self.assertNotIn("target_rank", g)
        src, dst = g["graphs"]["morphology"]
        self.assertFalse(torch.any(src == dst))
        z = torch.ones(12, 2)
        pred, w = combine(z, z, g)
        torch.testing.assert_close(pred, z)
        torch.testing.assert_close(w, torch.full_like(w, 0.5))

    def test_train_and_reload(self):
        torch.set_num_threads(1)
        rng = np.random.default_rng(42)
        cfg = Config()
        cfg.model.widths = [16, 8]
        cfg.model.decoder_width = 16
        cfg.model.protein_branch_width = 8
        cfg.training.epochs = 1
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out = root / "run"
            for name in SECTIONS:
                x = dict(
                    counts=rng.poisson(3, (36, 20)),
                    genes=np.array([f"G{i}" for i in range(20)]),
                    spot_ids=np.arange(36).astype(str),
                    spatial=rng.random((36, 2)),
                    image_valid=np.ones(36, bool),
                    image_features=rng.normal(size=(36, 65)),
                )
                np.savez(
                    root / (name + ".npz"),
                    **x,
                    protein=rng.poisson(3, (36, 3)),
                    proteins=np.array(["A", "B", "C"]),
                )
                if name == "Tonsil":
                    np.savez(root / "unlabeled.npz", **x)
            train_model(root, out, ["Tonsil"], [17], "cpu", True, cfg)
            self.assertSetEqual(
                set(pd.read_csv(out / "summary.csv").method), set(VARIANTS)
            )
            prediction = predict(out, "Tonsil", 17, root / "unlabeled.npz", "cpu")
            with np.load(out / "Tonsil/17/Tonsil.npz") as saved:
                np.testing.assert_allclose(prediction["pred"], saved["pred"], atol=1e-6)
                np.testing.assert_array_equal(prediction["barcodes"], saved["barcodes"])
