# DeepSeek V4 Flash Exp dual-GPU L2 Expert Cache revision

Date: 2026-09-23

This revision snapshots the production implementation used for `deepseek-v4-flash-exp:256k` on a heterogeneous AMD dual-GPU workstation.

## Hardware used

- CPU: AMD Ryzen 9 9950X
- RAM: ~192 GB
- GPU0: Radeon RX 7900 XTX, 24 GB (`gfx1100`)
- GPU1: Radeon AI PRO R9700, 32 GB (`gfx1201`)
- Runtime: ROCm 10 dual-arch runtime bundle
- llama.cpp backend: HIP

## Model

Production text weights:

- DeepSeek V4 Flash Exp abliterated BF16 GGUF
- 40 MoE blocks used by the HotExpert path: layers 3..42
- 256 experts per layer
- Top-6 routing
- Expert Gate + Up + Down bundle is roughly 12.75 MiB per expert
- Context: 262,144
- Production alias: `deepseek-v4-flash-exp:256k`
- Vision projector is intentionally not part of this revision / production deployment

## Final architecture

The final production path is not ordinary layer split.

```text
                     router Top-6
                          |
            +-------------+-------------+
            |             |             |
            v             v             v
       RX 7900 XTX     R9700 L2      CPU fallback
         L1 cache     expert cache       L3
            |             |             |
            +-------------+-------------+
                          |
                         merge
```

### GPU0 / XTX L1

- HotExpert resident cache: 16 slots/layer
- Dynamic borrow / adaptive borrow remains enabled
- XTX owns the normal primary HotExpert path

### GPU1 / R9700 L2

Total pool per layer: 60 slots.

- 44 static profile-backed slots
- 16 dynamic slots
- 12 SLRU Protected slots
- 4 SLRU Probation slots

Dynamic admission policy:

- `Q122_EP2_DYNAMIC_ADMIT_HITS=3`
- `Q122_EP2_DYNAMIC_INTERVAL=64`
- `Q122_EP2_DYNAMIC_MAX_SWAPS=32`
- `Q122_EP2_ASYNC_ADMIT=1`
- `Q122_EP2_SLRU=1`
- `Q122_EP2_SLRU_PROTECTED=12`
- `Q122_EP2_SLRU_PROMOTE_HITS=2`

The dynamic H2D copy is asynchronous. A newly admitted expert is not published as R9700-owned until its upload has completed, so the current token can continue on CPU instead of blocking on a 12.75 MiB expert transfer.

### CPU L3

CPU only computes Top-6 experts not currently owned by XTX L1 or R9700 L2.

## Why 44 static + 16 dynamic

The earlier production candidate used 48 static + 12 dynamic slots per layer. After Async Admit and SLRU were added, a same-binary / same-prompt / temperature=0 / fixed-seed comparison favored 44 + 16.

Test order for each configuration: `512 -> 256 -> 256` generated tokens from a cold server.

| R9700 pool | 512 TG | 256 TG #1 | 256 TG #2 | 1024-token aggregate |
|---|---:|---:|---:|---:|
| 48 static + 12 dynamic | 11.49 tok/s | 12.92 tok/s | 13.87 tok/s | 12.36 tok/s |
| 44 static + 16 dynamic | 13.48 tok/s | 13.05 tok/s | 13.59 tok/s | 13.40 tok/s |

The 44+16 configuration was about 8.4% faster over the combined 1024 generated tokens in this controlled comparison.

Because heterogeneous CPU/GPU execution can introduce tiny floating-point differences, greedy decoding eventually diverged between the two runs even with the same seed. Treat this as a controlled same-prompt system benchmark, not a bitwise-identical route trace.

## Other measured results

Historical valid production-path measurements before the final 44+16 retune:

- Peak TG observed: 15.93 tok/s
- Typical hot TG: roughly 15 to 15.6 tok/s
- Large prompt PP: 85.38 tok/s in a 1711-token prompt test

Do not mix those historical peak numbers with the cold fixed-prompt A/B table above; the workloads and cache state differ.

## Large PP handling

Large prompt processing temporarily suspends / frees enough L2 cache capacity to preserve PP workspace headroom, then restores the expert cache after PP.

Important production settings include:

- `Q122_LARGE_PP_MIN_TOKENS=65`
- `Q122_LARGE_PP_CACHE_BYPASS=1`
- `Q122_LARGE_PP_STATIC_SUSPEND=1`
- `Q122_LARGE_PP_TARGET_FREE_MB=4096`
- tail resume and post-schedule rebalance enabled

## Experiments rejected for the production default

The following were implemented and tested but are intentionally OFF in the final launcher:

- aggressive cross-layer predictive prefetch: useful routing signal but too much PCIe traffic
- GPU Expert Parallel load stealing: moved work from XTX to R9700 but did not reduce CPU cold work
- R9700 fused Gate+Up+SwiGLU: only ~0-2% and inconsistent
- R9700 batched expert execution: no stable standalone gain
- aggressive XTX adaptive swapping: excessive H2D churn
- 20 dynamic slots/layer: worse than 16
- admission threshold 2 or 4: both worse than 3
- SLRU protected split 10/6 or 14/2: both worse than 12/4
- 48 or 64 swaps per 64 tokens: worse steady-state cache quality than 32

## Files in this snapshot

- `source/ggml/src/ggml-cuda/ggml-cuda.cu`
  - R9700 L2 executor
  - multi-expert ownership mask
  - dynamic tail
  - asynchronous admit
  - SLRU
  - diagnostics
- `source/ggml/src/ggml-hotexpert.cpp`
- `source/ggml/include/ggml-hotexpert.h`
- `source/src/llama-graph.cpp`
- `source/src/llama-model-loader.cpp`
- `runtime/launch-production.sh`
- `runtime/profile-v4-live.json`
- `runtime/dsv4-test-raw-rows.txt`

The source files are a production snapshot, not a clean upstream patch. They were developed on top of the existing HotSeat llama.cpp tree. Porting to a newer llama.cpp should be done by feature-level merge rather than blind file replacement.

## llama-swap example

```yaml
models:
  deepseek-v4-flash-exp:256k:
    ttl: 10800
    cmd: >
      /path/to/runtime/launch-production.sh ${PORT}
    cmdStop: |
      bash -lc 'pkill -f "llama-server.*--port ${PORT}" || true'
    checkEndpoint: /health
```

The launcher accepts the llama-swap port as its first argument.
