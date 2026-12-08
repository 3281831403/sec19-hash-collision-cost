"""Hash membership filter for sec19-hash-collision-cost.

Contract (see tests/test_public.py and tools/bench.py):

* ``fit(samples)`` ingests an iterable of ``(entry_hash, bucket)`` pairs and
  returns an opaque model.  Duplicate hashes are collapsed.
* ``serialize(model)`` returns deterministic bytes whose length must stay at
  or below the 640-byte red line for every workload.
* ``deserialize(data)`` rebuilds an equivalent model from those bytes.
* ``score(model, queries)`` returns one ``0``/``1`` answer per query, in the
  same order and count as ``queries``.

Why this implementation
-----------------------
The initial version kept only the first 128 full 32-bit prints.  At 230
entries most real members were outside the window, so the scored hit rate
collapsed and the synthetic quality (``0.5*hit + 0.5*(1-false_rate)``) fell
to ~0.78 while the wire grew to 517 bytes: size and correctness moved in the
wrong direction because the capacity cap discarded members.

The replacement is a conservative, one-sided Bloom filter:

* Every distinct ingested hash is recorded, so a real member can never be
  rejected (no false negatives) -- the failure that the audit surfaced.
* Bit positions come from a splitmix64 finalizer over the integer key plus a
  per-probe salt.  This avalanches uniform *and* clustered (small-window)
  hash distributions alike; plain ``key % m`` would have concentrated all
  probes inside a 4096-wide window.
* The bit array is a fixed 620-byte payload (4960 bits) with the number of
  probes chosen near the Bloom optimum for the ingested count and clamped to
  a sane range.  Total wire size is 10-byte header + 620 = 630 bytes, under
  the 640-byte cap at every scale.
* Tiny sets (``<= EXACT_MAX`` distinct u32 keys) are stored verbatim, giving
  exact answers and keeping the canonical two-entry probe exact.

Only the Python standard library is used and output is fully deterministic.
"""

import math
import struct

# Wire format: magic(3) + version(B) + mode(B) + count(H) + probes(B) +
# payload_len(H).  Big-endian, no padding -> _HEADER.size == 10.
_MAGIC = b"HB1"
_VERSION = 1
_HEADER = struct.Struct(">3sBBHBH")
_HEADER_SIZE = _HEADER.size

SIZE_LIMIT = 640

# Bloom payload budget.  10 + BLOOM_BYTES = 630 <= SIZE_LIMIT with 10 bytes
# of slack; the array is always fully used as the density budget regardless
# of entry count, which maximises bits-per-element at every scale.
BLOOM_BYTES = 620
BLOOM_BITS = BLOOM_BYTES * 8

# At or below this many distinct, 32-bit-representable entries the filter is
# exact (4 bytes/key -> at most 10 + 4*150 = 610 bytes).
EXACT_MAX = 150

MAX_PROBES = 24

_MODE_EXACT = 0
_MODE_BLOOM = 1

_MASK64 = (1 << 64) - 1
_GOLDEN64 = 0x9E3779B97F4A7C15
_MIX_M1 = 0xBF58476D1CE4E5B9
_MIX_M2 = 0x94D049BB133111EB


def _mix64(x):
    """Splitmix64 finalizer: strong, deterministic 64-bit avalanche."""
    z = (int(x) + _GOLDEN64) & _MASK64
    z = ((z ^ (z >> 30)) * _MIX_M1) & _MASK64
    z = ((z ^ (z >> 27)) * _MIX_M2) & _MASK64
    return z ^ (z >> 31)


def _probe_positions(key, k, bit_count):
    """Yield ``k`` bit indices in ``[0, bit_count)`` for one query key.

    Each probe is an independent splitmix of ``key + i*golden`` so the k
    positions are effectively independent even when raw keys are clustered.
    """
    base = int(key) & _MASK64
    for i in range(k):
        yield _mix64(base + i * _GOLDEN64) % bit_count


def _optimal_probes(entry_count, bit_count):
    """Near-optimal Bloom probe count ``k = round((m/n) * ln 2)``."""
    if entry_count <= 0:
        return 1
    k = int(round((bit_count / entry_count) * math.log(2.0)))
    return max(1, min(MAX_PROBES, k))


def _iter_keys(samples):
    """Yield distinct integer hashes from ``(hash, bucket)`` samples."""
    seen = set()
    for item in samples:
        if isinstance(item, (tuple, list)):
            key = int(item[0])
        else:
            key = int(item)
        if key in seen:
            continue
        seen.add(key)
        yield key


def fit(samples):
    """Build a filter model from an iterable of ``(entry_hash, bucket)``."""
    keys = list(_iter_keys(samples))
    count = len(keys)

    # Exact tier: small sets (and every key representable in the established
    # 32-bit wire domain) get verbatim membership with zero collision risk.
    if count <= EXACT_MAX and all(0 <= key <= 0xFFFFFFFF for key in keys):
        return {"mode": _MODE_EXACT, "keys": keys}

    probes = _optimal_probes(count, BLOOM_BITS)
    bits = bytearray(BLOOM_BYTES)
    for key in keys:
        for pos in _probe_positions(key, probes, BLOOM_BITS):
            bits[pos >> 3] |= 1 << (pos & 7)

    return {
        "mode": _MODE_BLOOM,
        "bits": bytes(bits),
        "k": probes,
        "m": BLOOM_BITS,
        "count": count,
    }


def serialize(model):
    """Encode a model to deterministic bytes (length <= SIZE_LIMIT)."""
    mode = int(model["mode"])
    if mode == _MODE_EXACT:
        keys = model["keys"]
        body = b"".join(struct.pack(">I", int(key) & 0xFFFFFFFF) for key in keys)
        count = len(keys)
        probes = 0
    elif mode == _MODE_BLOOM:
        body = bytes(model["bits"])
        count = int(model.get("count", 0))
        probes = int(model["k"])
    else:
        raise ValueError("unknown filter mode: %r" % (mode,))

    header = _HEADER.pack(
        _MAGIC,
        _VERSION,
        mode,
        min(count, 0xFFFF),
        probes & 0xFF,
        len(body),
    )
    return header + body


def deserialize(data):
    """Decode bytes produced by :func:`serialize` back into a model."""
    if not isinstance(data, (bytes, bytearray)):
        raise ValueError("filter payload must be bytes")
    if len(data) < _HEADER_SIZE or bytes(data[:3]) != _MAGIC:
        raise ValueError("unsupported filter format")

    _magic, version, mode, count, probes, body_len = _HEADER.unpack(
        bytes(data[:_HEADER_SIZE])
    )
    if version != _VERSION:
        raise ValueError("unsupported filter version: %d" % version)

    body = bytes(data[_HEADER_SIZE:_HEADER_SIZE + body_len])
    if len(body) != body_len:
        raise ValueError("truncated filter payload")

    if mode == _MODE_EXACT:
        if body_len % 4 != 0:
            raise ValueError("bad exact payload length")
        keys = [
            struct.unpack(">I", body[i:i + 4])[0]
            for i in range(0, body_len, 4)
        ]
        return {"mode": _MODE_EXACT, "keys": keys}

    if mode == _MODE_BLOOM:
        if probes < 1 or probes > MAX_PROBES:
            raise ValueError("bad probe count in filter payload")
        return {
            "mode": _MODE_BLOOM,
            "bits": body,
            "k": probes,
            "m": body_len * 8,
            "count": count,
        }

    raise ValueError("unknown filter mode: %d" % mode)


def score(model, queries):
    """Return ``[0|1, ...]`` membership answers aligned with ``queries``."""
    mode = int(model["mode"])

    if mode == _MODE_EXACT:
        known = set(model["keys"])
        return [1 if int(query) in known else 0 for query in queries]

    if mode != _MODE_BLOOM:
        raise ValueError("unknown filter mode: %r" % (mode,))

    bits = model["bits"]
    probes = int(model["k"])
    bit_count = int(model.get("m", len(bits) * 8))

    answers = []
    for query in queries:
        verdict = 1
        for pos in _probe_positions(int(query), probes, bit_count):
            if not (bits[pos >> 3] & (1 << (pos & 7))):
                verdict = 0
                break
        answers.append(verdict)
    return answers
