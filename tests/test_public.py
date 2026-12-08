"""Public acceptance tests for sec19-hash-collision-cost.

Every test ingests a deterministic entry set, serializes the filter, restores it
and answers membership questions through the restored copy. Functional checks
run first; the two objectives are then asserted together: the detection quality
and the serialized filter size.
"""

import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import sec19_hash_collision_cost as mod

QUALITY_MIN = 0.88
SIZE_MAX = 640


def make_workload(seed, members=230, strangers=90, repeat=1, window=0):
    rnd = random.Random(seed)
    if window:
        base = rnd.randrange(1, 1 << 31)
        member_hashes = []
        seen = set()
        while len(member_hashes) < members:
            value = base + rnd.randrange(window)
            if value not in seen:
                seen.add(value)
                member_hashes.append(value)
    else:
        member_hashes = rnd.sample(range(1, 1 << 31), members)
    member_set = set(member_hashes)
    samples = [(value, rnd.randrange(16)) for value in member_hashes]
    rnd.shuffle(samples)
    qs = []
    truth = []
    for _ in range(members // 3):
        qs.append(rnd.choice(member_hashes))
        truth.append(1)
    for _ in range(strangers):
        if window:
            value = base + rnd.randrange(window)
        else:
            value = rnd.randrange(1, 1 << 31)
        while value in member_set:
            value = rnd.randrange(1, 1 << 31) if not window else base + rnd.randrange(window)
        qs.append(value)
        truth.append(0)
    order = list(range(len(qs)))
    rnd.shuffle(order)
    qs = [qs[i] for i in order]
    truth = [truth[i] for i in order]
    if repeat > 1:
        qs = qs + qs[:20]
        truth = truth + truth[:20]
    return {"samples": samples, "queries": qs, "truth": truth}


def quality_of(preds, truth):
    tp = sum(1 for pred, want in zip(preds, truth) if pred and want)
    fn = sum(1 for pred, want in zip(preds, truth) if not pred and want)
    fp = sum(1 for pred, want in zip(preds, truth) if pred and not want)
    tn = sum(1 for pred, want in zip(preds, truth) if not pred and not want)
    hit = tp / (tp + fn) if tp + fn else 1.0
    false_rate = fp / (fp + tn) if fp + tn else 0.0
    return 0.5 * hit + 0.5 * (1.0 - false_rate)


def check_preds(preds, workload):
    assert len(preds) == len(workload["queries"]), "answer count must match query count"
    for value in preds:
        assert value in (0, 1), "membership answer must be 0 or 1"


def check_functional():
    probe = {
        "samples": [(0x1000, 3), (0x2000, 4)],
        "queries": [0x1000, 0x2000, 0x9999],
        "truth": [1, 1, 0],
    }
    model = mod.fit(probe["samples"])
    preds = mod.score(mod.deserialize(mod.serialize(model)), probe["queries"])
    check_preds(preds, probe)
    assert preds == probe["truth"], f"canonical membership answers wrong: {preds}"


def evaluate(seed, **kwargs):
    workload = make_workload(seed, **kwargs)
    model = mod.fit(workload["samples"])
    data = mod.serialize(model)
    restored = mod.deserialize(data)
    preds = mod.score(restored, workload["queries"])
    check_preds(preds, workload)
    return quality_of(preds, workload["truth"]), len(data)


def assert_balanced(seed, **kwargs):
    quality, size = evaluate(seed, **kwargs)
    assert quality >= QUALITY_MIN, f"quality {quality:.4f} below {QUALITY_MIN} for seed {seed}"
    assert size <= SIZE_MAX, f"size {size} above {SIZE_MAX} for seed {seed}"


def test_membership_baseline():
    check_functional()
    assert_balanced(5901)


def test_full_entry_set_many_strangers():
    check_functional()
    assert_balanced(5902, members=240, strangers=150)


def test_medium_entry_set():
    check_functional()
    assert_balanced(5903, members=200, strangers=100)


def test_roundtrip_is_stable_and_deterministic():
    check_functional()
    workload = make_workload(5904, members=220)
    first = mod.fit(workload["samples"])
    second = mod.fit(workload["samples"])
    data_first = mod.serialize(first)
    data_second = mod.serialize(second)
    assert data_first == data_second, "serialization must be deterministic"
    preds = mod.score(mod.deserialize(data_first), workload["queries"])
    again = mod.score(mod.deserialize(data_second), workload["queries"])
    assert preds == again, "restored filter must score identically"
    check_preds(preds, workload)
    quality = quality_of(preds, workload["truth"])
    assert quality >= QUALITY_MIN, f"quality {quality:.4f} below {QUALITY_MIN}"
    assert len(data_first) <= SIZE_MAX, f"size {len(data_first)} above {SIZE_MAX}"


def test_local_hash_window_with_repeats():
    check_functional()
    assert_balanced(5905, members=220, strangers=110, repeat=2, window=4096)