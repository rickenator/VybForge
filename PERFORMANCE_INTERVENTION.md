# Performance intervention ledger — GLM-5.3 Flash TP=2

Base commit: 0bd7d5d; intervention commits: 6b6f5e1 and 7212f92. Worktree has concurrent engine/kernel diagnostics; preserve unrelated changes.

## Measurement basis and prior figures

- Target system: lefty + righty, GLM-5.3 Flash EXL3 4bpw, 45 layers. Rates below are single-stream teacher-forced decode; speculation and aggregate throughput are separate.
- Historical ledger best: 8,067 ms/step, chain `9b68b010`, BF16 attention/cache on, resident weights, `rsmiss=0`. Raw logs are absent from the current artifact set, so this remains historical pending reproduction.
- The “~1,000 ms/token” notes in `HANDOFF_GLM_5.3_PORT.md` refer to MTP staging/build per layer, not a full-model token.
- `doc/PORT-PLAN-GLM53-TF-DECODE.md` TensorFold 11.4–14.4 ms includes speculative decode; its aggregate multi-stream rate is not directly comparable.

## Findings and retained changes

1. **Gate dump overhead explained the 400-second reports.** `tp_pair.sh` defaults `SERVE_DUMP=1`. It writes per-layer verification arrays through `dump_to()`; `SEC ioF2` averaged ~7.0 s for each of 90 layer-steps in `fix_rssprobe` (about 631 s total). Those reports also inflated DSA MLA timers from ~1 ms to ~4 s. Do not use dump-on gate wall time as serving throughput.
2. **Serving mode baseline after removing per-layer allocator scans:** `P6_FPROJ_NOSYNC=1`, `P6_MOE_BATCH=0`, `P6_BF16_ATTN=1`, `P6_BFCACHE_GB=12`, eager `VRAM_GB=82`, `VRAM_OD=0`, `rsmiss=0`, `SERVE_DUMP=0`, `DIGEST=0`, `IDX_REFRESH=0`. `artifacts/tp2/serve_rss0` steady step: 10,110 ms rank 0 / 10,126 ms rank 1. Repeat `artifacts/tp2/serve_rss0_repeat`: 14,825 / 14,961 ms. Both were 45 layers x 2 decode steps. The spread shows material run-to-run variance; both are faster than the same-config stats-on `serve_idx0` (18,625 / 18,652 ms). Treat 10.1–15.0 s/token as the current measured serving range, not a single stable headline.
3. **Per-layer RSS allocator dump removed from `rss_mb()`.** `vyb_str_stats()` scanned and printed allocator state on every layer RSS sample. Removing it passed the full eager 45x2 chain gate in `artifacts/tp2/fix_rssprobe`: both ranks hash `bfa1dce468c33f6cf5e6eba405ef48a7`. The explicit end-of-step allocator report remains. This source change is retained; the serving A/B suggests a 20–46% gain, with the exact gain still noisy.
4. **Existing event probe forwarding fixed:** `tp_pair.sh` now forwards `P6_EVT` (already supported by `tp_rank.sh`). Verified `TP_RANK_ENV evt=1` on both ranks. `artifacts/tp2/serve_evt_forwarded` measured t1 at 12,684 / 12,734 ms with events enabled; per-rank expert xhat/matvec/yhat device event totals were ~9/219/7 ms and ~8/174/6 ms. Thus the expert kernel group is under 2% of the step; block-size tuning is not the current priority. Event mode is for attribution, not a throughput number.
5. **No benefit from `IDX_REFRESH=0` was isolated.** It is an existing flag and was not changed as a default. The older 8-second ledger figure is not reproduced under the current same-context, eager serving command.
6. **Optional batch MoE is not production:** `P6_MOE_BATCH=1` produced NaNs. Default `P6_MOE_BATCH=0` remains active. The staged `_e_stage` kernel is isolated. Restored production kernel source validates with `PTX validated by ptxas (sm_86)`.

## Current bottleneck and next action

The best serving sample is 10.11 s/token (about 0.099 tok/s), versus 22.22 ms for 45 tok/s and 11.11 ms for 90 tok/s. DSA `ph=mix` is ~0.5–1.7 s total across the 11 DSA layers; MLA is ~1 ms/layer with dumps disabled. Layer timing sums account for only about 5–11 s of the 10–19 s step depending on run; the remainder is not assigned by current timers. Event probe totals show expert matvec is too small to explain the gap. Next, account for the remaining time in the active single-expert path and compare both ranks’ late-arrival waits against actual collective time before selecting another code change. Do not launch another pair job while `/tmp/vybforge_tppair.lock` is held.
