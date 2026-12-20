"""RNG isolation tests for seeds, crops, sampler, and DataLoader workers."""

from __future__ import annotations

import random
from types import SimpleNamespace

import numpy as np
import torch
from torch.utils.data import Dataset, get_worker_info

from foldit.data import (
    ClusterBalancedSampler,
    ProteinFlowMonomerDataset,
    build_train_loader,
)
from foldit.model import MiniSimpleFoldDiT
from foldit.train import seed_everything

from conftest import make_cfg, write_sidecar


def test_seed_everything_separates_init_and_rng_streams():
    cfg = make_cfg()

    def _build(seed: int):
        seed_everything(seed)
        model = MiniSimpleFoldDiT(cfg)
        param = max(model.parameters(), key=lambda p: p.numel())
        draws = (
            random.random(),
            float(np.random.rand()),
            float(torch.rand(1)),
        )
        return param.detach().clone(), draws

    param_a, draws_a = _build(42)
    param_b, draws_b = _build(43)
    param_c, _ = _build(42)
    assert param_a.ndim >= 2
    assert not torch.equal(param_a, param_b)
    assert torch.equal(param_a, param_c)
    assert draws_a != draws_b


def test_cluster_sampler_mixes_seed_and_epoch():
    dataset = SimpleNamespace(
        records=[{"cluster": f"c{i % 5}"} for i in range(40)]
    )
    s42 = ClusterBalancedSampler(dataset, seed=42)
    order_42_e0 = list(s42)
    order_42_e1 = list(s42)
    order_43_e0 = list(ClusterBalancedSampler(dataset, seed=43))
    assert order_42_e0 != order_43_e0
    # Regression: seed+epoch previously made these two identical.
    assert order_42_e1 != order_43_e0
    assert order_42_e0 != order_42_e1


class _IndexDataset(Dataset):
    def __len__(self) -> int:
        return 8

    def __getitem__(self, idx: int):
        coords = np.full((2, 3), float(idx), dtype=np.float32)
        coords[1] = float(idx) + 0.5
        return {
            "coords": coords,
            "mask_1d": np.ones(2, dtype=np.float32),
            "segment_ids": np.zeros(2, dtype=np.int64),
            "length": 2,
        }


def _loader_order(seed: int):
    cfg = make_cfg()
    cfg.training.seed = seed
    cfg.training.batch_size = 2
    cfg.data.num_workers = 0
    cfg.data.pin_memory = False
    cfg.data.pad_multiple = 16
    cfg.data.cluster_balanced = False
    loader = build_train_loader(_IndexDataset(), cfg)
    order = []
    for batch in loader:
        for value in batch["coords"][:, 0, 0]:
            order.append(int(value))
    return order


def test_train_loader_seed_controls_batch_order():
    order_42 = _loader_order(42)
    order_43 = _loader_order(43)
    assert order_42 != order_43
    assert order_42 == _loader_order(42)
    assert sorted(order_42) == list(range(8))


def test_random_crops_follow_seeded_numpy_rng(tmp_path):
    write_sidecar(tmp_path, "train", [64])
    cfg = make_cfg()
    cfg.data.parsed_dir = str(tmp_path / "parsed")
    cfg.data.min_len = 10
    cfg.data.max_len = 128
    cfg.data.crop_len = 16
    ds = ProteinFlowMonomerDataset(cfg, "train")
    mask = np.ones(64, dtype=np.float32)
    seed_everything(42)
    crops_a = [ds._crop_start(0, mask, 16) for _ in range(5)]
    seed_everything(43)
    crops_b = [ds._crop_start(0, mask, 16) for _ in range(5)]
    seed_everything(42)
    crops_c = [ds._crop_start(0, mask, 16) for _ in range(5)]
    assert crops_a == crops_c
    assert crops_a != crops_b


class _WorkerRngDataset(Dataset):
    def __len__(self) -> int:
        return 16

    def __getitem__(self, idx: int):
        info = get_worker_info()
        worker_id = -1 if info is None else int(info.id)
        coords = np.array(
            [
                [
                    float(worker_id),
                    float(np.random.rand()),
                    float(torch.rand(1)),
                ],
                [float(random.random()), float(idx), 0.0],
            ],
            dtype=np.float32,
        )
        return {
            "coords": coords,
            "mask_1d": np.ones(2, dtype=np.float32),
            "segment_ids": np.zeros(2, dtype=np.int64),
            "length": 2,
        }


def test_dataloader_workers_get_distinct_rng_streams():
    cfg = make_cfg()
    cfg.training.seed = 123
    cfg.training.batch_size = 4
    cfg.data.num_workers = 2
    cfg.data.pin_memory = False
    cfg.data.pad_multiple = 16
    cfg.data.cluster_balanced = False
    torch.manual_seed(0)
    loader = build_train_loader(_WorkerRngDataset(), cfg)
    by_worker = {}
    for batch in loader:
        coords = batch["coords"]
        for row in coords:
            worker_id = int(row[0, 0].item())
            by_worker.setdefault(worker_id, []).append(
                (
                    float(row[0, 1].item()),
                    float(row[0, 2].item()),
                    float(row[1, 0].item()),
                )
            )
    del loader
    assert set(by_worker) == {0, 1}
    for column in range(3):
        first_0 = by_worker[0][0][column]
        first_1 = by_worker[1][0][column]
        assert not np.isclose(first_0, first_1)
