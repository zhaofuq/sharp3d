import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from inference.load import load_weights


class CheckpointTest(unittest.TestCase):
    def test_split_and_bundle(self):
        model = torch.nn.Linear(2, 1)
        state = {"weight": torch.ones(1, 2), "bias": torch.ones(1)}
        with TemporaryDirectory() as directory:
            path = Path(directory) / "sharp3d.pt"
            for payload in (state, {"model": state, "notices": "", "licenses": {}}):
                torch.save(payload, path)
                load_weights(model, path)
                torch.testing.assert_close(model(torch.ones(2)), torch.tensor([3.0]))

    def test_bundle_rejects_missing_inference_weights(self):
        model = torch.nn.Linear(2, 1)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "sharp3d.pt"
            torch.save({"model": {}, "notices": "", "licenses": {}}, path)
            with self.assertRaisesRegex(RuntimeError, "weight"):
                load_weights(model, path)
