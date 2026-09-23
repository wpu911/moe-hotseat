#pragma once

#include "ggml.h"

#define GGML_HOTEXPERT_HYBRID_MAGIC 0x48313232
#define GGML_HOTEXPERT_HYBRID_MAGIC_INDEX 15
#define GGML_HOTEXPERT_HYBRID_KIND_INDEX  14
#define GGML_HOTEXPERT_HYBRID_LAYER_INDEX 13
#define GGML_HOTEXPERT_HYBRID_MTP_INDEX   12
#define GGML_HOTEXPERT_HYBRID_KIND_GATE    1
#define GGML_HOTEXPERT_HYBRID_KIND_UP      2
#define GGML_HOTEXPERT_HYBRID_KIND_DOWN    3
#define GGML_HOTEXPERT_HYBRID_KIND_GATE_UP 4

#ifdef __cplusplus
extern "C" {
#endif

GGML_API void        ggml_hotexpert_set_model_info(const char * architecture, int n_layers, int n_experts, int n_expert_used);
GGML_API const char * ggml_hotexpert_model_architecture(void);
GGML_API int  ggml_hotexpert_model_layers(void);
GGML_API int  ggml_hotexpert_model_experts(void);
GGML_API int  ggml_hotexpert_model_expert_used(void);

// Q122 per-layer static resident slot plan. Q122_STATIC_LAYER_SLOTS accepts
// comma-separated layer:slots pairs (for example 3:8,4:20). Unspecified
// layers use fallback_slots. The process environment is parsed once.
GGML_API int  ggml_hotexpert_q122_static_slots(int layer, int fallback_slots);
// Runtime-visible Q122 resident ownership. 0 slots is encoded internally, so
// an unset layer falls back to the immutable base static plan.
GGML_API int  ggml_hotexpert_q122_active_slots(int layer, int fallback_slots);
GGML_API void ggml_hotexpert_q122_set_active_slots(int layer, int slots);

// Exact elastic-borrow ownership. Static slots remain the immutable ranked prefix;
// this sidecar describes only the currently exposed dynamic Borrow experts.
GGML_API void ggml_hotexpert_q122_borrow_publish(int layer, const int32_t * experts, int n_experts);
GGML_API void ggml_hotexpert_q122_borrow_clear(int layer);
GGML_API int  ggml_hotexpert_q122_borrow_valid(int layer);
GGML_API int  ggml_hotexpert_q122_borrow_contains(int layer, int expert);

// Exact full resident ownership (adaptive Static tail + active Borrow). When valid,
// CPU and GPU must use this mask instead of inferring ownership from rank prefixes.
GGML_API void ggml_hotexpert_q122_resident_publish(int layer, const int32_t * experts, int n_experts);
GGML_API void ggml_hotexpert_q122_resident_clear(int layer);
GGML_API int  ggml_hotexpert_q122_resident_valid(int layer);
GGML_API int  ggml_hotexpert_q122_resident_contains(int layer, int expert);

// Adaptive HotSeat route-frequency sidecar. CPU decode publishes the complete
// Top-K route once per layer/token; the ROCm cache planner snapshots and resets
// one window only at graph-safe boundaries.
GGML_API void ggml_hotexpert_q122_adaptive_observe(int layer, const int32_t * experts, int n_experts);
GGML_API void ggml_hotexpert_q122_adaptive_add_counts(int layer, const uint32_t * counts, int n_experts);
GGML_API int  ggml_hotexpert_q122_adaptive_snapshot(int layer, uint32_t * hits, int n_experts, int reset);
GGML_API void ggml_hotexpert_q122_adaptive_reset(void);

// HotSeat V3 exact transit bridge. The GPU runtime publishes the expert set
// whose H2D copies and device metadata are fully committed for a token. The
// CPU R1 miss branch consults the same epoch before deciding to skip work.
// This keeps CPU+GPU merge exact without a per-token D2H synchronization.
GGML_API void     ggml_hotexpert_v3_set_current_token(uint64_t token);
GGML_API uint64_t ggml_hotexpert_v3_current_token(void);
GGML_API void     ggml_hotexpert_v3_transit_reset(void);
GGML_API void     ggml_hotexpert_v3_transit_clear(int layer);
GGML_API void     ggml_hotexpert_v3_transit_publish(int layer, uint64_t token, const int32_t * experts, int n_experts);
GGML_API int      ggml_hotexpert_v3_transit_contains(int layer, uint64_t token, int expert);

// Q122 V3 CPU-route sidecar. The first configured split layer starts a decode
// epoch, each split layer publishes its real cold expert IDs, and the last
// split layer marks the epoch complete. The ROCm side consumes only completed
// epochs at graph boundaries.
GGML_API void     ggml_hotexpert_v3_route_reset(void);
GGML_API uint64_t ggml_hotexpert_v3_route_begin(void);
GGML_API void     ggml_hotexpert_v3_route_publish(int layer, uint64_t token, const int32_t * experts, int n_experts, int complete);
GGML_API uint64_t ggml_hotexpert_v3_route_latest(void);
GGML_API void     ggml_hotexpert_v3_route_complete(uint64_t token);
GGML_API int      ggml_hotexpert_v3_route_copy(int layer, uint64_t token, int32_t * experts, int max_experts);
GGML_API int      ggml_hotexpert_v3_route_ready(int layer, uint64_t token);


// Q122 experimental single-node Hybrid MMID bridge. ggml-base owns only the
// callback indirection, keeping ggml-cpu independent of the HIP/CUDA plugin.
typedef int (*ggml_hotexpert_hybrid_start_fn)(
    void * user,
    const struct ggml_tensor * src0,
    const struct ggml_tensor * src1,
    const struct ggml_tensor * ids,
    struct ggml_tensor * dst);
typedef int (*ggml_hotexpert_hybrid_finish_fn)(void * user, struct ggml_tensor * dst);

GGML_API void ggml_hotexpert_hybrid_register(
    ggml_hotexpert_hybrid_start_fn start_fn,
    ggml_hotexpert_hybrid_finish_fn finish_fn,
    void * user);
GGML_API void ggml_hotexpert_hybrid_unregister(void * user);
GGML_API int  ggml_hotexpert_hybrid_start(
    const struct ggml_tensor * src0,
    const struct ggml_tensor * src1,
    const struct ggml_tensor * ids,
    struct ggml_tensor * dst);
GGML_API int  ggml_hotexpert_hybrid_finish(struct ggml_tensor * dst);
GGML_API void ggml_hotexpert_hybrid_set_weight(int layer, int kind, const struct ggml_tensor * weight);
GGML_API const struct ggml_tensor * ggml_hotexpert_hybrid_get_weight(int layer, int kind);

// Q122 current-token spill/L2 sidecar. GPU1 may own multiple experts for the
// current layer; CPU MMID threads consult the per-layer ownership mask after
// the start-callback barrier. publish() remains a single-expert compatibility helper.
GGML_API void ggml_hotexpert_hybrid_spill_clear(int layer);
GGML_API void ggml_hotexpert_hybrid_spill_add(int layer, int expert);
GGML_API void ggml_hotexpert_hybrid_spill_publish(int layer, int expert);
GGML_API int  ggml_hotexpert_hybrid_spill_contains(int layer, int expert);

// Q122 EPLB steal mask. GPU1 may take ownership of an expert that is also
// resident on GPU0. The device MMVQ path consults this mask and emits exact zero
// for the stolen expert, while GPU1 contributes it through the normal spill merge.
GGML_API const uint64_t * ggml_cuda_hotexpert_steal_mask_device(int layer);

#ifdef __cplusplus
}
#endif
