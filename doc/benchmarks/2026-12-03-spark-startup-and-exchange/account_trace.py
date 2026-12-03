import collections
from pathlib import Path
import sqlite3
import sys


def category(name):
    for prefixes, label in (
        (("mvnod", "exl3"), "routed EXL3"),
        (("bfgemm", "glm_bf16", "gemm32_r", "cast32", "glm_shared_swiglu"), "BF16 and FFN"),
        (("nccl",), "NCCL"),
        (("glm_route",), "router"),
        (("glm_hc", "glm_shared_hc"), "hyperconnections"),
        (("kda",), "KDA"),
        (("dsa",), "DSA"),
        (("glm_head", "glm_embed"), "vocabulary and embedding"),
        (("glm_mtp",), "MTP handoff"),
    ):
        if name.startswith(prefixes):
            return label
    return "other CUDA"


def report(path):
    with sqlite3.connect(path) as connection:
        records = connection.execute("""
            SELECT start, end, s.value, staticSharedMemory, dynamicSharedMemory, registersPerThread
            FROM CUPTI_ACTIVITY_KIND_KERNEL k
            JOIN StringIds s ON s.id = k.shortName
        """).fetchall()
        cutoff = min(end for start, end, name, *_ in records
                     if name.startswith("nccl") and "AllReduce" in name)
        print(f"Profiler rendezvous excluded through {cutoff / 1e6:.3f} ms")
        records = [record for record in records if record[0] >= cutoff]
        tables = {name for (name,) in connection.execute("SELECT name FROM sqlite_master")}
        events = collections.defaultdict(collections.Counter)
        kernels = collections.Counter()
        detail = collections.Counter()
        counts = collections.Counter()
        resources = set()
        for start, end, name, shared, dynamic, registers in records:
            label = category(name)
            events[start][label] += 1
            events[end][label] -= 1
            kernels[label] += end - start
            detail[name] += end - start
            counts[name] += 1
            if name.startswith(("mvnodB_det", "glm_route_project", "kda_beta")):
                resources.add((name, shared, dynamic, registers))
        if "CUPTI_ACTIVITY_KIND_MEMCPY" in tables:
            for start, end in connection.execute("SELECT start, end FROM CUPTI_ACTIVITY_KIND_MEMCPY"):
                if start < cutoff:
                    continue
                events[start]["CUDA copies"] += 1
                events[end]["CUDA copies"] -= 1
        active = collections.Counter()
        exposure = collections.Counter()
        keys = sorted(events)
        previous = keys[0]
        for point in keys:
            names = tuple(sorted(label for label, count in active.items() if count))
            exposure[names] += point - previous
            active.update(events[point])
            previous = point
        print(path.name)
        print(f"CUDA span {(keys[-1]-keys[0])/1e6:.3f} ms")
        for labels, elapsed in exposure.most_common():
            if elapsed:
                print(f"{elapsed/1e6:.3f} ms union exposure  {' + '.join(labels) or 'no GPU activity'}")
        for label, elapsed in kernels.most_common():
            print(f"{elapsed/1e6:.3f} ms kernel sum  {label}")
        for name, elapsed in detail.most_common(20):
            print(f"{elapsed/1e6:.3f} ms  {counts[name]} launches  {name}")
        for name, shared, dynamic, registers in sorted(resources):
            print(f"resources {name} shared_static={shared} shared_dynamic={dynamic} registers={registers}")


for arg in sys.argv[1:]:
    report(Path(arg))
