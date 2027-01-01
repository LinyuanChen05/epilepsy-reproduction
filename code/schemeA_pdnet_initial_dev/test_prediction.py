"""CPU tests with tiny synthetic data. No CHB-MIT files required."""
import json
import os
from pathlib import Path
import sys
import tempfile
from contextlib import contextmanager
from uuid import uuid4
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch
import pdnet_prediction as pd


@contextmanager
def scratch():
    if os.getenv("PDNET_TEST_DIR"):
        root = Path(os.environ["PDNET_TEST_DIR"]) / uuid4().hex
        root.mkdir(parents=True)
        yield root
    else:
        with tempfile.TemporaryDirectory() as tmp:
            yield Path(tmp)


def run(*args):
    with patch.object(sys, "argv", ["pdnet_prediction.py", "--gpu", os.getenv("TEST_GPU", "-1"),
                                    *map(str, args)]):
        pd.main()


def generate(folder):
    folder.mkdir()
    files = []
    rng = np.random.default_rng(10)
    for j in range(6):
        name = "r" + str(j)
        data = rng.integers(-120, 120, (16, 256 * 64), dtype=np.int16)
        sz = [[54, 62]] if j % 2 else []
        if sz:
            data[:, 34 * 256:54 * 256] *= 4
        np.save(folder / (name + ".npy"), data)
        files.append(dict(file=name+".edf", offset=j*10000, duration=64, seizures=sz))
    pd.write_json(folder / "meta.json", dict(fs=256, scale=10, channels=pd.CHANNELS,
                                            paper="pdnet", patient=folder.name, files=files))


class TestPDNet(unittest.TestCase):
    def test_targets(self):
        p = torch.tensor([[.2, .8]])
        self.assertTrue(torch.allclose(pd.history_target(.4 * p, 1), p))
        self.assertTrue(torch.allclose(pd.history_target(.64 * p, 2), p))
        w = pd.class_weights(np.array([0]*9 + [1, -1]), "balanced", "cpu")
        self.assertAlmostEqual(float(w[1]/w[0]), 9., places=5)
        logits = torch.randn(2, 2, requires_grad=True)
        loss = pd.focal(logits, torch.tensor([-1, -1]), w)
        loss.backward()
        self.assertEqual(float(loss.detach()), 0.)
        self.assertTrue(torch.equal(logits.grad, torch.zeros_like(logits)))

    def test_causal_and_edges(self):
        p = np.array([.8, .1, .9, .9, .9, .1, .1, .9, .9])
        full = pd.votes(p, 2, 3)
        for i in range(1, len(p)+1):
            np.testing.assert_array_equal(full[:i], pd.votes(p[:i], 2, 3))
        self.assertEqual(pd.alarm_indices(full, .5)[0].tolist(), [2, 8])
        self.assertEqual(pd.alarm_indices(pd.votes(p[:2], 2, 3), .5)[0].tolist(), [])

    def test_metrics(self):
        cfg = SimpleNamespace(sop_sec=8, sph_sec=0, k=1, n=1, target_far=0., max_active=.05)
        r = pd.Record(Path("one"), 0., [[16, 18]], np.array([0]*3 + [1]*4 + [-2]*2))
        p = np.array([.7, .7, .1, .2, .2, .9, .9, .9, .1])
        result = pd.evaluate(pd.prepare([r], p, cfg), .5, cfg)
        self.assertEqual((result["hits"], result["false_alarms"]), (1, 1))
        self.assertEqual(result["details"][0]["lead_sec"], 4)
        self.assertAlmostEqual(result["far_h"], 600)
        threshold, m = pd.calibrate([r], p, cfg)
        self.assertGreater(threshold, .7)
        self.assertEqual((m["hits"], m["false_alarms"]), (1, 0))
        p[:7] = 0.
        self.assertEqual(pd.evaluate(pd.prepare([r], p, cfg), .5, cfg)["hits"], 0)
        self.assertEqual(pd.auc(r.y, np.ones(9)), .5)
        self.assertIsNone(pd.auc(np.array([1]), np.ones(1)))
        self.assertEqual(pd.merge([[1, 2], [16, 17], [2000, 2010]], 2400),
                         [[1., 17.], [2000., 2010.]])

    def test_split(self):
        with scratch() as tmp:
            patient = Path(tmp) / "chb01"
            generate(patient)
            rows, _ = pd.load_records(patient, SimpleNamespace(sop_sec=20, sph_sec=0))
            groups = pd.make_groups(rows)
            tested = []
            for i in range(3):
                tr, val, te = pd.split(groups, i)
                tested.extend(r.path for r in te)
                self.assertEqual(len({r.path for r in tr+val+te}), 6)
                self.assertGreater(pd.counts(tr)["-1"], 0)
            self.assertEqual(len(set(tested)), 6)
            self.assertEqual(len(tested), 6)
            with self.assertRaises(ValueError):
                pd.split(groups[:2], 0)

    def test_training_reload(self):
        with scratch() as tmp:
            root = Path(tmp)
            generate(root / "chb01")
            out = root / "run"
            opts = ["--root", root, "--sop-sec", 20, "--k", 2, "--n", 3,
                    "--batch-size", 16, "--epochs", 2]
            run(*opts, "--out", root / "audit", "--audit")
            run(*opts, "--out", out)
            summary = json.loads((out / "summary.json").read_text())
            self.assertEqual(summary["events"], 3)
            self.assertTrue(summary["complete"])
            run(*opts, "--out", out, "--resume")
            fold = out / "chb01/fold_00"
            run("--checkpoint", fold / "model.pt", "--predict", root / "chb01/r1.npy",
                "--out", root / "infer", "--batch-size", 16)
            pred = json.loads((root / "infer/r1_prediction.json").read_text())
            with np.load(fold / "scores.npz") as z:
                self.assertEqual(z["files"][0], "r1.npy")
                np.testing.assert_allclose(z["pred"][z["file_index"] == 0], pred["pred"],
                                           atol=1e-5, rtol=1e-5)
            metrics = json.loads((fold / "metrics.json").read_text())
            self.assertEqual(metrics["test"]["alarms"][0]["seconds"], pred["alarms_sec"])
            run(*opts, "--out", root / "supervised", "--mse", 0, "--max-folds", 1)
            self.assertFalse(json.loads((root / "supervised/summary.json").read_text())["complete"])

    def test_guard_and_short_history(self):
        with scratch() as tmp:
            folder = tmp / "chb01"
            generate(folder)
            meta = json.loads((folder / "meta.json").read_text())
            meta["files"][1].update(offset=64, seizures=[[4, 10]])
            pd.write_json(folder / "meta.json", meta)
            cfg = SimpleNamespace(sop_sec=20, sph_sec=0, k=9, n=15)
            rows, _ = pd.load_records(folder, cfg)
            self.assertTrue(np.all(rows[0].y == -2))
            m = pd.evaluate(pd.prepare(rows[:2], np.ones(64), cfg), .5, cfg)
            self.assertEqual(m["events"], 1)
            self.assertFalse(m["details"][0]["full_history"])
            self.assertEqual(m["hits"], 0)
            self.assertIsNone(m["far_h"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
