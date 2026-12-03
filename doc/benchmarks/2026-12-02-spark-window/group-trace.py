import collections
import sqlite3
from pathlib import Path
import sys

def classify(name):
    if name.startswith(("mvnod", "exl3")):
        return "routed EXL3"
    if name.startswith(("bfgemm", "glm_bf16", "gemm32_r", "cast32", "glm_shared_swiglu")):
        return "BF16 projections and FFN activation"
    if name.startswith("nccl"):
        return "NCCL execution and rank waits"
    if name.startswith("glm_route"):
        return "routing"
    if name.startswith(("glm_hc_", "glm_shared_hc")):
        return "hyperconnections"
    if name.startswith("kda"):
        return "KDA recurrence and preprocessing"
    if name.startswith("dsa"):
        return "DSA attention and cache"
    if name.startswith("glm_head"):
        return "vocabulary and output selection"
    return "other GPU"

for rank in (0, 1):
    path = Path(sys.argv[1]) / f"rank{rank}.sqlite"
    con = sqlite3.connect(path)
    records = list(con.execute("""select k.start, k.end, s.value, k.staticSharedMemory,
                                         k.dynamicSharedMemory, k.registersPerThread, k.streamId
                                  from CUPTI_ACTIVITY_KIND_KERNEL k
                                  join StringIds s on s.id=k.shortName
                                  order by k.start"""))
    totals = collections.defaultdict(int)
    intervals = []
    for start, end, name, smem, dynamic, regs, stream in records:
        totals[classify(name)] += end - start
        intervals.append((start, end))
    intervals.extend(con.execute("select start, end from CUPTI_ACTIVITY_KIND_MEMCPY"))
    intervals.sort()
    start, latest = intervals[0]
    busy = latest - start
    for begin, end in intervals[1:]:
        busy += max(0, end - max(latest, begin))
        latest = max(end, latest)
    print(f"rank {rank}, GPU span ms={(latest-start)/1e6:.3f}, busy union ms={busy/1e6:.3f}, gap ms={(latest-start-busy)/1e6:.3f}")
    for category, duration in sorted(totals.items(), key=lambda item: -item[1]):
        print(f"{category}: {duration/1e6:.3f} ms kernel sum")
    print("EXL3 resources", sorted({(name, smem, dynamic, regs) for _,_,name,smem,dynamic,regs,_ in records if name == "mvnodB_det_dyn_stage"}))
    names = {k[0] for k in con.execute("select name from sqlite_master")}
    if "CUPTI_ACTIVITY_KIND_RUNTIME" in names:
        print("Host runtime API", list(con.execute("""select str.value, count(*), (sum(k.end-k.start) / 1.0e6) ms
            from CUPTI_ACTIVITY_KIND_RUNTIME k join StringIds str on str.id=k.nameId
            group by str.value order by ms desc limit 6""")))

