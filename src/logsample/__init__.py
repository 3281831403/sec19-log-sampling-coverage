"""Log sampling plan.

Each stream either keeps everything (rate 1.0) or nothing (rate 0.0).
Selection is a greedy knapsack: streams are taken in order of anomaly weight
per unit volume (highest "value for the ingest quota" first) as long as the
ingest quota allows.  Chosen streams are stored as a bitmap, so the plan costs
one bit per stream instead of one byte per stream: 512 streams -> 67 bytes.
"""

from __future__ import annotations

_MAGIC = b"LS0"
_QUOTA = 0.55


def fit(samples):
    count = 0
    volumes = {}
    weights = {}
    for s in samples:
        index = int(s["stream"])
        volumes[index] = int(s["volume"])
        weights[index] = float(s["weight"])
        if index + 1 > count:
            count = index + 1
    volumes_list = [volumes.get(i, 0) for i in range(count)]
    weights_list = [weights.get(i, 0.0) for i in range(count)]
    capacity = _QUOTA * float(sum(volumes_list))
    order = sorted(
        range(count),
        key=lambda i: (-(weights_list[i] / volumes_list[i]) if volumes_list[i] else 0.0, i),
    )
    bitmap = bytearray((count + 7) // 8)
    remaining = capacity
    for index in order:
        volume = volumes_list[index]
        if volume <= 0 or remaining <= 0.0:
            continue
        if volume <= remaining + 1e-9:
            bitmap[index >> 3] |= 1 << (index & 7)
            remaining -= volume
    return {"bitmap": bytes(bitmap)}


def score(model, queries):
    bitmap = model["bitmap"]
    out = []
    for q in queries:
        index = int(q["stream"])
        if index < 0 or (index >> 3) >= len(bitmap):
            out.append(0.0)
        elif bitmap[index >> 3] & (1 << (index & 7)):
            out.append(1.0)
        else:
            out.append(0.0)
    return out


def serialize(model):
    return _MAGIC + model["bitmap"]


def deserialize(data):
    if not data.startswith(_MAGIC):
        raise ValueError("bad sampling plan")
    return {"bitmap": data[len(_MAGIC):]}
