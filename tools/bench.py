"""Deterministic benchmark for sec19-hash-collision-cost.

Runs one membership workload at the chosen data scale, prints the detection
quality and the filter size, and compares both with the acceptance thresholds.
"""

import argparse
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import sec19_hash_collision_cost as mod

QUALITY_MIN = 0.88
SIZE_MAX = 640

SCENES = {
    "small": {"members": 64, "strangers": 60},
    "large": {"members": 230, "strangers": 90},
}


def make_workload(seed, members=230, strangers=90, queries=None, window=0):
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


def run(scale, seed):
    workload = make_workload(seed, **SCENES[scale])
    model = mod.fit(workload["samples"])
    data = mod.serialize(model)
    restored = mod.deserialize(data)
    preds = mod.score(restored, workload["queries"])
    check_preds(preds, workload)
    quality = quality_of(preds, workload["truth"])
    size = len(data)
    passed = quality >= QUALITY_MIN and size <= SIZE_MAX
    print("scale=%-5s quality=%.4f (min %.2f) size=%d bytes (max %d) pass=%s"
          % (scale, quality, QUALITY_MIN, size, SIZE_MAX, passed))
    return passed


def main():
    parser = argparse.ArgumentParser(description="run the deterministic benchmark")
    parser.add_argument("--scale", choices=("small", "large", "both"), default="small")
    parser.add_argument("--seed", type=int, default=19)
    args = parser.parse_args()
    scales = ("small", "large") if args.scale == "both" else (args.scale,)
    results = [run(scale, args.seed) for scale in scales]
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())