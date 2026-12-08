"""Public acceptance tests for the log sampling plan.

The plan is serialised and restored before any query is answered, so only the
shipped rates can influence coverage.
"""

from __future__ import annotations

import random

import pytest

import logsample as mod

QUALITY_MIN = 0.70
SIZE_MAX = 160
CASES = [(41, 0), (42, 1), (43, 2), (44, 3), (45, 0)]
HIDDEN_CASES = [(801, 0), (802, 1), (803, 2), (804, 3), (805, 1)]
SCALES = {
    "small": {"dists": [0, 1], "params": {"n_streams": 96}},
    "large": {"dists": [0, 1, 2, 3], "params": {"n_streams": 512}},
}

STREAMS = 512
QUOTA = 0.55


def _density(rng, dist):
    if dist == 0:
        return 0.05 + rng.expovariate(2.0)
    if dist == 1:
        return 0.25 + rng.expovariate(1.8)
    if dist == 2:
        return 0.02 + rng.expovariate(4.0)
    return 0.10 + rng.expovariate(3.0)


def make_workload(seed, dist=0, n_samples=None, n_queries=None, n_streams=STREAMS):
    rng = random.Random(seed)
    samples = []
    truth = []
    for index in range(n_streams):
        volume = rng.randint(1, 100)
        weight = volume * _density(rng, dist)
        samples.append({"stream": index, "volume": volume, "weight": weight})
        truth.append({"volume": volume, "weight": weight})
    queries = [{"stream": index} for index in range(n_streams)]
    return {"samples": samples, "queries": queries, "truth": truth}


def coverage(preds, truth):
    used = 0.0
    covered = 0.0
    total_volume = 0.0
    total_weight = 0.0
    for rate, row in zip(preds, truth):
        rate = float(rate)
        used += row["volume"] * rate
        covered += row["weight"] * rate
        total_volume += row["volume"]
        total_weight += row["weight"]
    if total_weight <= 0.0:
        return 0.0
    score = covered / total_weight
    capacity = QUOTA * total_volume
    if used > capacity and used > 0.0:
        score *= capacity / used
    return score


def _check_shape(preds, queries):
    assert isinstance(preds, list)
    assert len(preds) == len(queries)
    for value in preds:
        assert isinstance(value, float)
        assert 0.0 <= value <= 1.0


def measure(module, seed, dist=0, n_samples=None, n_queries=None, n_streams=STREAMS):
    workload = make_workload(seed, dist, n_samples, n_queries, n_streams)
    model = module.fit(workload["samples"])
    data = module.serialize(model)
    restored = module.deserialize(data)
    preds = module.score(restored, workload["queries"])
    _check_shape(preds, workload["queries"])
    return coverage(preds, workload["truth"]), len(data)


def _assert_balanced(seed, dist=0, n_samples=None, n_queries=None):
    quality, size = measure(mod, seed, dist, n_samples, n_queries)
    assert quality >= QUALITY_MIN
    assert size <= SIZE_MAX


def test_heavy_tail_density():
    _assert_balanced(41, 0)


def test_flat_density():
    _assert_balanced(42, 1)


def test_very_heavy_tail_density():
    _assert_balanced(43, 2)


def test_uniform_density():
    _assert_balanced(44, 3)


def test_plan_is_deterministic():
    first = measure(mod, 45, 0)
    second = measure(mod, 45, 0)
    assert first == second
    assert first[0] >= QUALITY_MIN
    assert first[1] <= SIZE_MAX




