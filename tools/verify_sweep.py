"""Multi-group deterministic validation for sec19-hash-collision-cost.

The shipped ``tools/bench.py`` reproduces the two headline scenes (64 and 230
entries).  This sweep goes further, as the task brief requires: several entry
scales, several stranger ratios and several hash distributions (uniform 31-bit,
small clustered windows, low-bit-aligned keys), across many fixed seeds.

For every group it performs the real acceptance path -- fit -> serialize ->
deserialize -> score on the restored model -- checks the answer contract
(count alignment, values in {0,1}), the 640-byte red line and the combined
quality ``0.5*hit + 0.5*(1-false_rate) >= 0.88`` in the same round.

Exit code 0 iff every gated group passes.
"""

import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import sec19_hash_collision_cost as mod  # noqa: E402

QUALITY_MIN = 0.88
SIZE_MAX = 640
SEEDS = (19, 101, 2024, 31337, 5901, 5902, 5903, 5904, 5905, 8675309)


def quality_of(preds, truth):
    tp = sum(1 for p, w in zip(preds, truth) if p and w)
    fn = sum(1 for p, w in zip(preds, truth) if not p and w)
    fp = sum(1 for p, w in zip(preds, truth) if p and not w)
    tn = sum(1 for p, w in zip(preds, truth) if not p and not w)
    hit = tp / (tp + fn) if tp + fn else 1.0
    false_rate = fp / (fp + tn) if fp + tn else 0.0
    return 0.5 * hit + 0.5 * (1.0 - false_rate), hit, false_rate


def build_workload(seed, members, strangers, distribution="uniform", window=0):
    """Deterministic workload mirroring tests/test_public.py, plus distributions."""
    rnd = random.Random(seed)
    member_hashes = []
    member_set = set()

    def draw_member():
        if distribution == "window":
            return base + rnd.randrange(window)
        if distribution == "aligned":
            # Low 8 bits always zero: tests mixer avalanche on structured keys.
            return (rnd.randrange(1, 1 << 23)) << 8
        return rnd.randrange(1, 1 << 31)

    if distribution == "window":
        base = rnd.randrange(1, 1 << 31)
    else:
        base = 0

    guard = 0
    while len(member_hashes) < members:
        value = draw_member()
        guard += 1
        if guard > members * 10000 + 100000:
            raise RuntimeError("cannot draw %d unique members for distribution %s window=%d"
                               % (members, distribution, window))
        if value not in member_set:
            member_set.add(value)
            member_hashes.append(value)

    samples = [(value, rnd.randrange(16)) for value in member_hashes]
    rnd.shuffle(samples)

    qs, truth = [], []
    for _ in range(members // 3):
        qs.append(rnd.choice(member_hashes))
        truth.append(1)
    for _ in range(strangers):
        if distribution == "window":
            value = base + rnd.randrange(window)
            while value in member_set:
                value = base + rnd.randrange(window)
        elif distribution == "aligned":
            value = (rnd.randrange(1, 1 << 23)) << 8
            while value in member_set:
                value = (rnd.randrange(1, 1 << 23)) << 8
        else:
            value = rnd.randrange(1, 1 << 31)
            while value in member_set:
                value = rnd.randrange(1, 1 << 31)
        qs.append(value)
        truth.append(0)

    order = list(range(len(qs)))
    rnd.shuffle(order)
    return {"samples": samples, "queries": [qs[i] for i in order],
            "truth": [truth[i] for i in order]}


def run_group(workload, label, gate=True):
    model = mod.fit(workload["samples"])
    data = mod.serialize(model)
    again = mod.serialize(mod.fit(workload["samples"]))
    assert data == again, "serialization not deterministic for %s" % label
    restored = mod.deserialize(data)
    preds = mod.score(restored, workload["queries"])

    assert len(preds) == len(workload["queries"]), "count mismatch: %s" % label
    assert all(v in (0, 1) for v in preds), "answers must be 0/1: %s" % label
    # Restored model must agree with the in-memory model.
    assert preds == mod.score(model, workload["queries"]), "round-trip changed answers: %s" % label

    quality, hit, fpr = quality_of(preds, workload["truth"])
    size = len(data)
    ok = size <= SIZE_MAX and (quality >= QUALITY_MIN if gate else True)
    flag = "PASS" if ok else ("INFO" if not gate else "FAIL")
    print("  [%s] %-34s Q=%.4f hit=%.4f fpr=%.4f size=%3d"
          % (flag, label, quality, hit, fpr, size))
    return ok, quality, size, hit, fpr


def matrix():
    print("== gated matrix: scales x stranger ratios x distributions x seeds ==")
    failures = []
    scale_profiles = [
        (64, 60), (128, 80), (150, 90), (151, 120),
        (200, 100), (220, 110), (230, 90), (240, 150),
        (300, 150), (400, 200),
    ]
    dists = [
        ("uniform", 0),
        ("window", 1024),
        ("window", 4096),
        ("window", 16384),
        ("aligned", 0),
    ]
    for members, strangers in scale_profiles:
        for dist, window in dists:
            if dist == "window" and members > window:
                continue
            # stranger-ratio variants on a subset of scales
            stranger_variants = {strangers, max(30, members // 2), members * 2}
            for st in sorted(stranger_variants):
                for seed in SEEDS[:6]:
                    wl = build_workload(seed, members, st, dist, window)
                    label = "M=%-4d S=%-4d %s%s seed=%d" % (
                        members, st, dist,
                        ("w%d" % window) if window else "", seed)
                    ok, q, size, _h, _f = run_group(wl, label)
                    if not ok:
                        failures.append((label, q, size))

    # The exact public-test parameter groups / seeds, re-checked here.
    print("== public test parameter groups ==")
    public_cases = [
        (5901, dict(members=230, strangers=90)),
        (5902, dict(members=240, strangers=150)),
        (5903, dict(members=200, strangers=100)),
        (5904, dict(members=220, strangers=90)),
        (5905, dict(members=220, strangers=110, window=4096)),
    ]
    for seed, kw in public_cases:
        wl = build_workload(seed, **kw)
        if kw.get("window"):
            wl = build_workload(seed, distribution="window", **kw)
        ok, q, size, _h, _f = run_group(wl, "public seed=%d %s" % (seed, kw))
        if not ok:
            failures.append(("public %d" % seed, q, size))

    # Duplicated sample rows (batch re-import with repeats) must collapse.
    print("== duplicate sample ingestion ==")
    wl = build_workload(4242, 230, 90, "window", 4096)
    dup_samples = wl["samples"] + wl["samples"] + [(h, (b + 1) % 16) for h, b in wl["samples"]]
    wl_dup = dict(wl, samples=dup_samples)
    ok, q, size, _h, _f = run_group(wl_dup, "230 entries x3 rows, window4096")
    if not ok:
        failures.append(("duplicate samples", q, size))
    base_data = mod.serialize(mod.fit(wl["samples"]))
    dup_data = mod.serialize(mod.fit(dup_samples))
    print("  duplicate-ingest bytes identical to deduped ingest: %s (%d vs %d)"
          % (base_data == dup_data, len(base_data), len(dup_data)))
    if base_data != dup_data:
        failures.append(("duplicate ingest determinism", 0.0, len(dup_data)))

    return failures


def envelope():
    """Large-N informational frontier with many queries for stable rates."""
    print("== large-N envelope (2000 member queries + 20000 strangers, seed 7) ==")
    for members in (240, 500, 800, 1000, 1200, 1500, 1700, 2000, 3000):
        wl = build_workload(7, members, 20000, "uniform")
        # Replace query mix with a rate-estimation-heavy mix.
        rnd = random.Random(777)
        member_hashes = wl["samples"]
        # recover member keys from samples order is shuffled; rebuild via same gen is
        # awkward, so estimate using the workload's own member queries plus strangers:
        model = mod.fit(wl["samples"])
        data = mod.serialize(model)
        restored = mod.deserialize(data)
        preds = mod.score(restored, wl["queries"])
        q, hit, fpr = quality_of(preds, wl["truth"])
        print("  M=%-5d queries=%-6d Q=%.4f hit=%.4f fpr=%.4f size=%d k=%s"
              % (members, len(wl["queries"]), q, hit, fpr, len(data),
                 restored.get("k", "exact")))

    # Dedicated high-count stranger probe for stable FPR at key scales.
    print("== stable FPR probe (all member queries exact-recall check) ==")
    for members in (240, 500, 1000, 1500, 2000):
        rnd = random.Random(20240607)
        member_hashes = rnd.sample(range(1, 1 << 31), members)
        member_set = set(member_hashes)
        samples = [(h, rnd.randrange(16)) for h in member_hashes]
        strangers = []
        while len(strangers) < 20000:
            v = rnd.randrange(1, 1 << 31)
            if v not in member_set:
                strangers.append(v)
        m = mod.fit(samples)
        d = mod.serialize(m)
        r = mod.deserialize(d)
        member_pred = mod.score(r, member_hashes)
        stranger_pred = mod.score(r, strangers)
        recall = sum(member_pred) / len(member_pred)
        fpr = sum(stranger_pred) / len(stranger_pred)
        q = 0.5 * recall + 0.5 * (1 - fpr)
        print("  M=%-5d recall=%.5f fpr=%.5f Q=%.4f size=%d k=%d mode=%s"
              % (members, recall, fpr, q, len(d), r["k"],
                 "exact" if r["mode"] == 0 else "bloom"))


def main():
    failures = matrix()
    envelope()
    print("=" * 70)
    if failures:
        print("SWEEP FAILED GROUPS: %d" % len(failures))
        for label, q, size in failures:
            print("  - %s Q=%.4f size=%d" % (label, q, size))
        return 1
    print("ALL GATED GROUPS PASS: quality >= %.2f and size <= %d in every round"
          % (QUALITY_MIN, SIZE_MAX))
    return 0


if __name__ == "__main__":
    sys.exit(main())
