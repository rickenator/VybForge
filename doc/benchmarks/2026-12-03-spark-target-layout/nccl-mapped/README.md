# CUDA-mapped host buffers and NCCL protocol comparison

On both Sparks, the CUDA GPUDirect RDMA and DMA-BUF attribute queries
returned success and reported zero. This matches NVIDIA's description
of device memory coherency on GB10. [NVIDIA support note](https://nvidia.custhelp.com/app/answers/detail/a_id/5780/)

All five arms matched every exchanged word across both ranks and all
four payloads. The table reports the median of eight per-call means
at each payload, four CUDA-event trials per rank. Each trial times
48 calls and excludes initialization and host readback.

| Protocol and allocation | 32 bytes | 32 KiB | 128 KiB | 512 KiB |
| --- | ---: | ---: | ---: | ---: |
| Default, device, first run | 10.02 µs | 29.09 µs | 37.22 µs | 107.49 µs |
| LL, device | 18.22 µs | 28.19 µs | 216.90 µs | 820.79 µs |
| Simple, device | 24.08 µs | 34.76 µs | 45.65 µs | 113.04 µs |
| Default, mapped host | 12.41 µs | 26.08 µs | 38.50 µs | 79.34 µs |
| Default, device, bracket repeat | 16.78 µs | 32.74 µs | 39.99 µs | 71.14 µs |

Mapped host allocation did not produce a consistent gain across
the sampled sizes and both device controls. Forcing LL substantially
increased the cost of the two largest payloads. Keep default protocol
selection for serving.

Reproduce from a clean checkout of `8e674f1` on Godzilla:

```bash
bash doc/benchmarks/2026-12-03-spark-target-layout/reproduce-nccl-mapped.sh RUN_TAG
```
