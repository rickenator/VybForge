# KDA and DSA overlap on paired Sparks

The clean runs used the same pinned checkpoint, mixed four-row prefill
and two-row verification. Both ranks matched the 138-tensor gate for
each variant. All 24 HTTP requests matched all 160 greedy tokens.

| Source | Configuration | Code median tok/s | Math median tok/s |
| --- | --- | ---: | ---: |
| 07e90eb | Compact KDA weights | 9.75478 | 9.64889 |
| 80cd5d7 | Compact plus overlapped KDA projections | 9.90167 | 9.79126 |
| efc63ef | Compact plus overlapped DSA projections | 9.96333 | 9.87519 |

KDA overlaps independent low-rank decay, gate and beta inputs with
query, key and value projection. DSA overlaps cache-key and gate
preparation with query projection. Each fork has separate scratch and
rejoins before later kernels consume the results.

| Configuration | Request | Prompt tokens | Accepted tok/s | TTFT (ms) | Decode p50 (ms) | Decode p95 (ms) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| compact-mixed | code-1 | 60 | 9.76735 | 3498 | 174 | 191 |
| compact-mixed | code-2 | 60 | 9.75081 | 3502 | 174 | 191 |
| compact-mixed | code-3 | 60 | 9.75478 | 3503 | 175 | 191 |
| compact-mixed | code-context-1 | 185 | 9.85626 | 11308 | 179 | 201 |
| compact-mixed | math-1 | 82 | 9.64372 | 4953 | 176 | 195 |
| compact-mixed | math-2 | 82 | 9.64889 | 4981 | 176 | 194 |
| compact-mixed | math-3 | 82 | 9.67482 | 4959 | 176 | 194 |
| compact-mixed | math-context-1 | 202 | 9.10125 | 12378 | 184 | 201 |
| kda-overlap | code-1 | 60 | 9.91394 | 3487 | 173 | 188 |
| kda-overlap | code-2 | 60 | 9.90167 | 3500 | 172 | 188 |
| kda-overlap | code-3 | 60 | 9.88807 | 3497 | 172 | 189 |
| kda-overlap | code-context-1 | 185 | 9.97783 | 11310 | 180 | 195 |
| kda-overlap | math-1 | 82 | 9.79792 | 4944 | 174 | 189 |
| kda-overlap | math-2 | 82 | 9.78992 | 4956 | 175 | 189 |
| kda-overlap | math-3 | 82 | 9.79126 | 4958 | 174 | 191 |
| kda-overlap | math-context-1 | 202 | 9.20952 | 12353 | 182 | 196 |
| dsa-overlap | code-1 | 60 | 9.99098 | 3454 | 170 | 187 |
| dsa-overlap | code-2 | 60 | 9.96333 | 3453 | 171 | 187 |
| dsa-overlap | code-3 | 60 | 9.95919 | 3453 | 171 | 187 |
| dsa-overlap | code-context-1 | 185 | 10.0418 | 11171 | 177 | 194 |
| dsa-overlap | math-1 | 82 | 9.88943 | 4886 | 172 | 189 |
| dsa-overlap | math-2 | 82 | 9.86707 | 4882 | 172 | 188 |
| dsa-overlap | math-3 | 82 | 9.87519 | 4885 | 172 | 189 |
| dsa-overlap | math-context-1 | 202 | 9.29752 | 12153 | 180 | 194 |

Use the [mixed-width build and serving commands](../2026-12-03-spark-mixed-width/)
from the source above. Set `VYBFORGE_DEVICE_KDA_PACKED=1` in all three
cases. For one overlap experiment, set either
`VYBFORGE_DEVICE_KDA_OVERLAP=1` or `VYBFORGE_DEVICE_DSA_OVERLAP=1`.
The 100 accepted tok/s release gate remains unmet.

The two CUDA probes used one copy node per child graph and validated
the ordering with different inputs on successive replays. Capturing
a launch of an existing executable returned error 900 on both Sparks.
Inserting the original graph as a child node succeeded on both and
matched all three readbacks.
[NVIDIA CUDA stream capture API](https://docs.nvidia.com/cuda/cuda-driver-api/cuda_driver_api/group__CUDA__STREAM.html).
