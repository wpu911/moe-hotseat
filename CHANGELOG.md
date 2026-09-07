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
