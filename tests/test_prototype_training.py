import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from torch.utils.data import TensorDataset

from exp import prototype_learning as training


class PrototypeTrainingTest(unittest.TestCase):
    @patch.dict(os.environ, device="cpu")
    def test_children_train_in_each_split_stage(self):
        torch.manual_seed(42)
        model = training.Embedding_Learning(
            input_dim=23, mid_dim=32, ext_dim=22, output_dim=1, bottle_dim_p=0.25,
            input_length=16, output_length=8, num_blocks=1, dropout=0, norm_type="B",
        )
        prototypes = training.Prototype(
            prototype_num=4, prototype_dim=32, input_length=8, output_dim=1,
            prototype_split_num=2, top_k_activate=2, split_ratio=0.5,
        )
        layer = prototypes.prototype
        x = torch.zeros(16, 24, 23)
        x[:, :16, -1] = torch.randn(16, 16)
        data = TensorDataset(x, torch.randn(16, 8, 1))
        optimizer = torch.optim.Adam([
            {"params": prototypes.parameters()}, {"params": model.parameters()},
        ])

        # Snapshot each new layer before its first batch, then check it at validation.
        initial = {}
        checked = []

        def snapshot(module, inputs):
            depth = module.layer_num
            if depth == 1 or depth in initial:
                return
            params = [
                module.prototype_embedding[-1], module.prototype_value[-1],
                *module.layer_bias[-1].parameters(),
            ]
            initial[depth] = [(p, p.detach().clone()) for p in params]

        def evaluate(*args):
            depth = layer.layer_num
            if depth > 1 and depth not in checked:
                for param, before in initial[depth]:
                    self.assertIsNotNone(param.grad)
                    self.assertTrue(torch.isfinite(param.grad).all())
                    self.assertTrue(torch.isfinite(param).all())
                    self.assertFalse(torch.equal(param, before), f"No update at depth {depth}: {param.shape}")
                parents = layer.parent_indices[-1]
                for i in range(1, len(parents)):
                    if parents[i] == parents[i - 1]:
                        values = layer.prototype_value[-1]
                        self.assertFalse(torch.equal(values[i], values[i - 1]))
                checked.append(depth)
            return 1.0, 1.0  # Flat validation MAE triggers splits after epochs 6 and 12.

        # Epoch 18 also hits patience, but there is no time to train a fourth layer.
        self.addCleanup(layer.register_forward_pre_hook(snapshot).remove)
        with tempfile.TemporaryDirectory() as tmp, patch.object(
            training, "evaluate_with_prototype", side_effect=evaluate
        ):
            training.train_loop(
                model, prototypes, data, data, data, batch_size=4, num_epochs=18,
                prototype_layer_num=4, optimizer=optimizer, lr=1e-3,
                lr_decay_factor=0.5, lr_decay_step=5, device="cpu",
                checkpoint_path_model=Path(tmp) / "model.pt",
                checkpoint_path_prototype=Path(tmp) / "prototypes.pt",
                init_weight_path="",
            )
        self.assertEqual(checked, [2, 3])
        self.assertEqual(layer.layer_num, 3)
