"""Hash membership filter (initial implementation).

The filter keeps a bounded window of the first entries it ingests, storing each
full hash in a fixed slot. Small entry sets fit inside the window and are
answered exactly; larger sets leave most members outside it.
"""

import struct

_CAPACITY = 128
_MAGIC = b"HC1"


def fit(samples):
    seen = set()
    order = []
    for entry_hash, _bucket in samples:
        value = int(entry_hash)
        if value in seen:
            continue
        if len(order) >= _CAPACITY:
            continue
        seen.add(value)
        order.append(value)
    return {"prints": order}


def score(model, queries):
    known = set(model["prints"])
    return [1 if int(query) in known else 0 for query in queries]


def serialize(model):
    prints = model["prints"]
    body = b"".join(struct.pack(">I", value) for value in prints)
    return _MAGIC + struct.pack(">H", len(prints)) + body


def deserialize(data):
    if data[:3] != _MAGIC:
        raise ValueError("unsupported filter format")
    count = struct.unpack(">H", data[3:5])[0]
    prints = [struct.unpack(">I", data[5 + 4 * i:9 + 4 * i])[0] for i in range(count)]
    return {"prints": prints}