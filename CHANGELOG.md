# Changelog

## v0.1.0

- 初始版本：MoE HotSeat-Tensor v0。
- 支持通过 `HOTSEAT_TENSOR_LAYERS=N` 控制 packed MoE expert tensors 的 VRAM/Host placement。
- 提供 llama.cpp patcher、HIP 编译脚本、验证脚本、llama-swap 示例配置。

## 2026-09-07 — Stop/retry checkpoint-storm fix

- Fixed Q122 short incremental PP creating one near-end checkpoint per serial token.
- Preserved historical/user-boundary checkpoints needed by hybrid/recurrent rollback after Stop + a new user turn.
- Validated a 12,000-token cached prefix + 45-token suffix with `cache_n=12000`, `prompt_n=45`, and zero checkpoint evictions during the serial suffix task.
- Full investigation: [docs/revisions/2026-09-07-stop-checkpoint-storm.md](docs/revisions/2026-09-07-stop-checkpoint-storm.md)

## 2026-09-23 — DeepSeek V4 Flash Exp dual-GPU L2 Expert Cache

- Added a production snapshot for heterogeneous RX 7900 XTX + R9700 MoE execution.
- Added R9700 L2 expert cache with 44 static + 16 dynamic slots per layer.
- Added asynchronous expert admission and SLRU Protected/Probation policy.
- Added production launcher, profile snapshot, llama-swap example, rejected-experiment notes, and controlled A/B results.
- Revision: [revisions/2026-09-23-v4-flash-exp-dual-l2/README.md](revisions/2026-09-23-v4-flash-exp-dual-l2/README.md)
