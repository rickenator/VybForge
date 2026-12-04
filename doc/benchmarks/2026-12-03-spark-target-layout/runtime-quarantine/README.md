# Vyb buffer quarantine

The original pool scanned the entire retired-buffer ring on free.
The pool and the string registry could also modify the ring under
different locks. Vyb `ee508469` gives both paths one lock and uses
the same indexed membership check for duplicate retirement.
Deletion closes probe gaps, and entries and retained bytes are
evicted before insertion when the ring is full.

The isolated allocator probe checks a bounded ring under sequential
and concurrent calls, including duplicate retirement. The indexed
eight-thread stress also passed with AddressSanitizer. Separately,
the same 550,000-verdict Vyb AOT probe took 32.38 seconds with the
ownership fix and original runtime, then 0.19 seconds with the
indexed runtime. Both executables produced the same checksums.

The isolated measurements do not include GPU serving. The patched
runtime is staged for a matched native executable comparison on
Lefty and Righty. Vyb `ad381b81` also exports the positioned-read
helper under the same public name the JIT accepts.

Run the isolated stress test from either Vyb source checkout:

```bash
cc -D_GNU_SOURCE -O2 -ffunction-sections -fdata-sections -Wl,--gc-sections \
  "$PROBE" runtime/vyb_runtime.c -pthread -lm -ldl -o /tmp/vyb-quarantine-probe
/tmp/vyb-quarantine-probe 1
/tmp/vyb-quarantine-probe 8
```
