from collections import defaultdict
import json
from pathlib import Path
import re
import struct

root = Path("/srv/models/glm53-checkpoint")
pattern = re.compile(
    r"model\.language_model\.layers\.(\d+)\.mlp\.experts\.(\d+)"
    r"\.(?:gate_proj|up_proj|down_proj)\.(?:trellis|suh|svh)$"
)
layers = defaultdict(list)
nonmonotonic = 0
for shard, path in enumerate(sorted(root.glob("model-*-of-00083.safetensors")), start=1):
    with path.open("rb") as source:
        size, = struct.unpack("<Q", source.read(8))
        header = json.loads(source.read(size))
    offsets = [desc["data_offsets"][0] for name, desc in header.items() if name != "__metadata__"]
    nonmonotonic += offsets != sorted(offsets)
    for name, desc in header.items():
        match = pattern.match(name)
        if match:
            layer, expert = map(int, match.groups())
            start, end = desc["data_offsets"]
            if 3 <= layer <= 44:
                layers[layer, expert % 2].append((shard, start, end - start, expert))


def metrics(items, same_expert):
    spans = 0
    backwards = 0
    shard = -1
    expert = -1
    end = 0
    size = 0
    for new_shard, start, count, new_expert in items:
        if new_shard < shard or (new_shard == shard and start < end):
            backwards += 1
        if (
            new_shard != shard or start != end or size + count > 12619776
            or (same_expert and expert != new_expert)
        ):
            spans += 1
            size = 0
        shard, expert, end = new_shard, new_expert, start + count
        size += count
    return spans, backwards


print(f"nonmonotonic_headers={nonmonotonic}")
for rank in 0, 1:
    parts = [items for (layer, owner), items in layers.items() if owner == rank]
    assert len(parts) == 42 and all(len(items) == 1296 for items in parts)
    old = [metrics(sorted(items, key=lambda item: (item[-1], *item[:-1])), True) for items in parts]
    new = [metrics(sorted(items), False) for items in parts]
    print(
        f"rank={rank} records={sum(map(len, parts))} "
        f"expert_order_spans={sum(n for n, _ in old)} expert_order_backwards={sum(n for _, n in old)} "
        f"physical_spans={sum(n for n, _ in new)} physical_backwards={sum(n for _, n in new)}"
    )
