"""Log sampling plan (current build).

Every stream stores its own sampling level in one byte.  This is exact and easy
to reason about, but the plan is replicated to every collector, and at fleet
scale the byte count is roughly the stream count.
"""

from __future__ import annotations

_MAGIC = b"LS0"
_QUOTA = 0.55
_LADDER = (0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0)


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
    levels = [0] * count
    remaining = capacity
    for index in order:
        volume = volumes_list[index]
        if volume <= 0 or remaining <= 0.0:
            continue
        chosen = 0
        for level in (1, 2, 3):
            if _LADDER[level] * volume <= remaining + 1e-9:
                chosen = level
        levels[index] = chosen
        remaining -= _LADDER[chosen] * volume
    return {"levels": levels}


def score(model, queries):
    levels = model["levels"]
    out = []
    for q in queries:
        index = int(q["stream"])
        level = levels[index] if 0 <= index < len(levels) else 0
        out.append(_LADDER[level])
    return out


def serialize(model):
    levels = model["levels"]
    return _MAGIC + bytes(bytearray(levels))


def deserialize(data):
    if not data.startswith(_MAGIC):
        raise ValueError("bad sampling plan")
    return {"levels": list(data[len(_MAGIC):])}