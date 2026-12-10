"""数据质量测试：配对、复现、轨迹分组、保存/加载、DataLoader。"""
from dataclasses import replace
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch
from torch.utils.data import DataLoader

from data import (DataConfig, collect_transitions, dataset_fingerprint,
                  denormalize_positions, generate_and_save, load_split,
                  normalize_positions, validate_arrays)
from dataset import TransitionDataset


class DataTests(unittest.TestCase):
    def setUp(self):
        self.config = DataConfig(width=5, height=3, train_samples=137, test_samples=43,
                                 episode_length=11)

    def test_rectangular_normalization_and_round_trip(self):
        raw = np.array([[0, 0], [4, 2], [2, 1]])
        norm = normalize_positions(raw, 5, 3)
        np.testing.assert_array_equal(norm, [[0, 0], [1, 1], [0.5, 0.5]])
        np.testing.assert_array_equal(denormalize_positions(norm, 5, 3), raw)
        self.assertEqual(norm.dtype, np.float32)

    def test_reproducible_without_global_rng_side_effect(self):
        np.random.seed(9)
        expected = np.random.random(4)
        np.random.seed(9)
        first = collect_transitions(self.config, 137, 42)
        actual = np.random.random(4)
        second = collect_transitions(self.config, 137, 42)
        np.testing.assert_array_equal(actual, expected)
        self.assertEqual(dataset_fingerprint(first), dataset_fingerprint(second))
        changed = collect_transitions(self.config, 137, 43)
        self.assertNotEqual(dataset_fingerprint(first), dataset_fingerprint(changed))

    def test_trajectory_continuity_partial_episode_and_labels(self):
        arrays = collect_transitions(self.config, 137, 42)
        validate_arrays(arrays, self.config)
        self.assertEqual(arrays["episode_ids"][-1], 12)
        self.assertEqual(arrays["step_ids"][-1], 4)
        np.testing.assert_array_equal(arrays["inputs"][:, 2:3], arrays["actions"])
        self.assertEqual(set(arrays["actions"].ravel().tolist()), set(range(5)))
        self.assertTrue(np.all((arrays["inputs"][:, :2] >= 0) & (arrays["inputs"][:, :2] <= 1)))

    def test_pairing_corruption_is_detected(self):
        arrays = collect_transitions(self.config, 137, 42)
        arrays["next_states"][0, 0] = (arrays["next_states"][0, 0] + 1) % 5
        with self.assertRaisesRegex(ValueError, "label"):
            validate_arrays(arrays, self.config)

    def test_normalization_corruption_is_detected(self):
        arrays = collect_transitions(self.config, 137, 42)
        arrays["inputs"][0, 0] += 0.1
        with self.assertRaisesRegex(ValueError, "normalized"):
            validate_arrays(arrays, self.config)

    def test_independent_sampling_uses_single_step_episodes(self):
        config = replace(self.config, sampling="independent")
        arrays = collect_transitions(config, 137, 42)
        validate_arrays(arrays, config)
        np.testing.assert_array_equal(arrays["episode_ids"], np.arange(137))
        self.assertEqual(int(arrays["step_ids"].sum()), 0)

    def test_round_trip_save_csv_counts_config_and_overwrite_guard(self):
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp) / "data"
            summary = generate_and_save(self.config, output)
            train = load_split(output / "train.npz")
            validate_arrays(train, self.config)
            manifest = json.loads((output / "config.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["split_seeds"], {"train": 42, "test": 43})
            self.assertEqual(manifest["action_encoding"]["RIGHT"], 4)
            self.assertEqual(manifest["array_fingerprints"]["train"], dataset_fingerprint(train))
            self.assertEqual(summary["train"]["samples"], 137)
            self.assertEqual(sum(summary["test"]["action_counts"].values()), 43)
            self.assertEqual(len((output / "train.csv").read_text(encoding="utf-8-sig").splitlines()), 138)
            with self.assertRaises(FileExistsError):
                generate_and_save(self.config, output)

    def test_changing_train_count_does_not_change_test_set(self):
        with tempfile.TemporaryDirectory() as temp:
            first, second = Path(temp) / "a", Path(temp) / "b"
            generate_and_save(self.config, first)
            generate_and_save(replace(self.config, train_samples=138), second)
            self.assertEqual(dataset_fingerprint(load_split(first / "test.npz")),
                             dataset_fingerprint(load_split(second / "test.npz")))

    def test_loader_preserves_pairs_and_includes_last_partial_batch(self):
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp) / "data"
            generate_and_save(self.config, output)
            dataset = TransitionDataset(output / "train.npz")
            arrays = load_split(output / "train.npz")
            self.assertEqual(len(dataset), 137)
            loader = DataLoader(dataset, batch_size=64, shuffle=True, num_workers=0,
                                generator=torch.Generator().manual_seed(2))
            sizes = []
            for inputs, targets in loader:
                sizes.append(len(inputs))
                self.assertEqual(inputs.dtype, torch.float32)
                self.assertEqual(targets.dtype, torch.float32)
                for input_row, target_row in zip(inputs.numpy(), targets.numpy()):
                    matches = np.all(arrays["inputs"] == input_row, axis=1)
                    self.assertTrue(matches.any())
                    np.testing.assert_array_equal(arrays["targets"][matches][0], target_row)
            self.assertEqual(sizes, [64, 64, 9])

    def test_invalid_config(self):
        for change in ({"seed": -1}, {"train_samples": 0}, {"test_samples": -1},
                       {"episode_length": 0}, {"sampling": "unknown"}, {"height": 1}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                replace(self.config, **change).validate()


if __name__ == "__main__":
    unittest.main()
