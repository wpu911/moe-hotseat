# MoE HotSeat / Ornith-Qwen：Stop 后上下文全量重读的 Checkpoint Storm 修复

**日期：** 2026-09-07  
**适用环境：** llama.cpp server + hybrid/recurrent model + Q122 incremental PP  
**实测模型：** Huihui-Ornith-1.5-35B-A3B Q8_0  
**同步运行时：** Ornith Text / Ornith Vision / Qwen3.6 Text / Qwen3.6 Vision  
**状态：** 已定位、已补丁、已部署、已完成受控验证

## 1. 问题现象

OpenClaw 长会话中，正常请求可以持续复用 llama.cpp 的 Prompt KV。

例如 ID203 之前的请求已经稳定处于增量 Prefill：

```text
cached ≈ 49K~51K
suffix = 数十到数百 token
```

但在用户按下 **Stop**，随后立即发送新消息后，ID204 出现：

```text
prompt_tokens = 48,683
cached_tokens = 0
prompt_n      = 48,683
PP            = 36.912 s
```

表面现象看起来像：

```text
Stop
→ KV 被清空
→ 下一轮从头读上下文
```

继续检查 llama-server upstream 日志后，发现真实链路并不是这么简单。

## 2. Stop 本身没有立即清 KV

ID203 对应 llama-server task `58191`。

请求开始时：

```text
Q122 incremental PP:
suffix=45
cached=51017
```

用户按下 Stop 后：

```text
srv stop: cancel task, id_task = 58191
slot release: n_tokens = 51341, truncated = 0
```

此时没有出现：

```text
prompt_clear
cache clear
KV empty reset
```

因此可以确认：

> Stop / HTTP cancel 本身并没有立即把整个 slot KV 清空。

真正发生全量 reset，是下一轮 ID204 启动以后。

## 3. ID204 为什么需要回滚上下文

ID203 与 ID204 的原始 OpenAI JSON 请求对比：

```text
model             相同
system prompt      相同
tool schema        相同
reasoning_effort   high → high
```

并且：

```text
ID204 前 40 条 messages
==
ID203 全部 40 条 messages
```

但将两份 request 交给 llama-server 自己的 `/apply-template` 渲染后，结果并不相同：

```text
ID203 rendered prompt = 182,140 chars
ID204 rendered prompt = 171,964 chars

char LCP = 147,632 chars
约 85.85%
```

llama-server 实际 slot 选择日志：

```text
selected slot by LCP similarity
f_sim_best = 0.847
f_keep     = 0.803
```

两者高度一致。

### 原因

在 ID203 中，当前 assistant turn 仍包含 reasoning：

```text
<|im_start|>assistant
<think>
...
</think>

<tool_call>
...
```

按 Stop 并开始新 user turn 后，这一轮已经成为历史消息。

Qwen/Ornith chat template 对历史 assistant reasoning 会做裁剪，ID204 中对应位置变成：

```text
<|im_start|>assistant
<tool_call>
...
```

因此 Stop 后的新一轮并不是简单：

```text
旧 Prompt
+
新 user token
```

而是：

```text
旧 Prompt
→ 回退到更早位置
→ 移除上一轮历史 reasoning
→ 继续拼接后续 tool history
→ 追加新 user
```

这要求 hybrid/recurrent 模型恢复到一个更早的 context checkpoint。

## 4. 真正根因：Incremental PP 触发 Checkpoint Storm

当前 Q122 优化：

```text
Q122_INCREMENTAL_PP_MAX_TOKENS=64
```

当缓存后只追加少量 Prompt，例如 45 token 时，会进入单 token serial PP：

```text
Q122 incremental PP:
serial suffix=45
cached=51017
```

原来的 checkpoint 判断：

```cpp
const bool near_prompt_end =
    slot.task->n_tokens() <
    slot.prompt.n_tokens() + n_ubatch;
```

当前：

```text
n_ubatch = 4096
```

serial PP 每次只推进 1 token，于是一个 45-token suffix 会发生：

```text
剩余 45 < 4096 → near_prompt_end
剩余 44 < 4096 → near_prompt_end
剩余 43 < 4096 → near_prompt_end
...
```

结果是：

> 几乎每推进一个 token，都具备创建尾部 checkpoint 的条件。

### 现场日志

在旧逻辑下，一个短 incremental PP task 中出现：

```text
erasing old context checkpoint ... n_tokens = 32199
erasing old context checkpoint ... n_tokens = 41139
erasing old context checkpoint ... n_tokens = 50463
erasing old context checkpoint ... n_tokens = 51017
erasing old context checkpoint ... n_tokens = 51018
erasing old context checkpoint ... n_tokens = 51019
...
```

llama.cpp 的 checkpoint 数量有限。

短短几十 token 的 serial PP 连续生成 checkpoint 后，会把真正有价值的历史 checkpoint 挤出去。

其中：

```text
n_tokens = 41139
```

恰好是 ID204 新 Prompt 需要回滚附近的重要历史 checkpoint。

这形成完整故障链：

```text
短 incremental PP
→ 每 token 创建尾部 checkpoint
→ 历史 checkpoint 被淘汰
→ 用户 Stop
→ 新 user turn 导致历史 reasoning 被模板裁剪
→ 新 Prompt 需要向前回滚
→ 所需历史 checkpoint 已被淘汰
→ hybrid/recurrent state 无法恢复
→ llama.cpp 只能从 0 重算
→ cached_tokens = 0
```

## 5. ID204 的直接证据

Stop 后，ID204 启动时 llama-server 先看到：

```text
f_sim_best = 0.847
f_keep     = 0.803
```

说明旧 slot 与新 Prompt 明明还有大量公共前缀。

随后却出现：

```text
Q122_DYNKV_SHRINK_STDERR
before=1005.00MiB
after=640.00MiB

Q122_DYNKV_EMPTY_RESET_STDERR
logical_rows=262144

Q122 ADAPT:
session-reset restored historical Static/Borrow baseline
```

紧接着：

```text
Q122 LARGE_PP:
suffix=48683
cached=0
```

最终：

```text
prompt eval time = 36912.13 ms / 48683 tokens
```

因此全量 PP 并不是因为 Prompt 完全不同，而是因为：

> 需要回滚的 recurrent checkpoint 已经不存在。

## 6. 修复方案

修改：

```text
tools/server/server-context.cpp
```

原逻辑：

```cpp
const bool near_prompt_end =
    slot.task->n_tokens() <
    slot.prompt.n_tokens() + n_ubatch;
```

修改为：

```cpp
// Q122 incremental PP processes a short cached suffix one token at a time.
// Treating every one-token micro-batch as "near prompt end" with n_ubatch
// creates one checkpoint per token and can evict useful historical/user-boundary
// checkpoints. Keep only the final few tail checkpoints on the serial path.
static constexpr int q122_inc_pp_checkpoint_tail = 4;

const bool near_prompt_end = q122_inc_pp_serial
    ? slot.task->n_tokens() <= slot.prompt.n_tokens() + q122_inc_pp_checkpoint_tail
    : slot.task->n_tokens() < slot.prompt.n_tokens() + n_ubatch;
```

### 新策略

普通 PP：

```text
保持上游逻辑不变
near_prompt_end 继续使用 n_ubatch
```

Q122 short serial incremental PP：

```text
只有最终 4 token 进入 near_prompt_end
```

同时保留原来的：

```text
user message boundary checkpoint
checkpoint_min_step
last user message checkpoint
```

因此不是关闭 checkpoint，而是避免 serial micro-batch 产生 checkpoint storm。

## 7. 受控验证

生产 Ornith 卸载并部署修正版后重新加载。

先建立：

```text
12,000 token
```

Prompt cache。

再提交：

```text
同一 Prefix
+
45 token suffix
```

服务器确认进入目标优化路径：

```text
Q122 incremental PP:
serial suffix=45
cached=12000
threshold=64/0
```

结果：

```text
cache_n  = 12000
prompt_n = 45
PP       = 1015.20 ms
```

最关键验证：

```text
task 9:
erasing old context checkpoint = 0
```

旧逻辑中，同类 serial incremental PP 会连续淘汰历史 checkpoint。

修复后：

> 45-token serial suffix 不再制造 checkpoint storm。

## 8. 部署范围

本次修正版 `libllama-server-impl.so` 已同步到四个独立模型运行时：

```text
Ornith 1.5 Text
Ornith 1.5 Vision
Qwen3.6 Text
Qwen3.6 Vision
```

运行时 SHA256：

```text
81ef4ce2f07e80775cb563f203fa6c612b497525153d70d71ef5ab7ae0e51740
```

对应 source-bin build variant：

```text
ece9077996d139e1307e7331e0bdec4ac5aff6521b0b9b17af8c35c1f8d39254
```

## 9. 当前生产参数

关键参数仍保持：

```text
-np 1
-b 4096
-ub 4096

Q122_INCREMENTAL_PP_MIN_CACHE=0
Q122_INCREMENTAL_PP_MAX_TOKENS=64
Q122_LARGE_PP_MIN_TOKENS=65
```

本次没有通过：

```text
关闭 incremental PP
降低 ub
关闭 checkpoint
禁止 Stop
```

来规避问题。

因此原有 short PP 性能优化仍保留。

## 10. 备份

补丁前完整备份：

```text
/app/share/backup/ornith-checkpoint-storm-fix-20260907-230605
```

包含：

```text
server-context.cpp.before
libllama-server-impl.so.before
各模型 runtime 原始 server impl
各 runtime manifest
config-rocm714.yaml.before
stage build 文件
```

## 11. 与此前 240K PP 中断恢复测试的关系

此前长上下文测试已经证明：

```text
约 240K 上下文
→ PP 中断
→ 重提基本相同 Prompt
→ cache reuse ≈ 249K
→ 只需补算少量 token
```

所以底层并不是“取消请求必然丢缓存”。

ID204 是另一种场景：

```text
TG / tool loop 中 Stop
+
新 user turn
+
历史 reasoning 被 chat template 裁剪
+
需要回滚较远的 recurrent state
+
关键 checkpoint 又被 serial PP storm 提前淘汰
```

因此本次修复针对的是：

> **短 incremental PP 对历史 rollback checkpoint 的破坏。**

## 12. 最终结论

修复前：

```text
short cached suffix
→ serial PP
→ 每 token 大量建 checkpoint
→ 历史 checkpoint 被挤掉
→ Stop + 新 user turn
→ Prompt template 向前回退
→ 找不到 recurrent checkpoint
→ full reset
→ cached=0
```

修复后：

```text
short cached suffix
→ serial PP
→ 只在最后 4 token 建尾部 checkpoint
→ 历史/user-boundary checkpoint 得以保留
→ Stop + 新 user turn
→ 有机会恢复到最近有效 recurrent checkpoint
→ 避免无必要的全量 Prompt 重读
```

这次修复不改变 HotSeat / Dynamic KV / Adaptive Borrow / Large PP 的总体策略，只修正 serial incremental PP 与 llama.cpp context checkpoint 机制之间的冲突。
