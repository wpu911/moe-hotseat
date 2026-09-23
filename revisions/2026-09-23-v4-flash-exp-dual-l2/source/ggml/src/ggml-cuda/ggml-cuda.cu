#include "hotexpert-cache.cuh"
#include "ggml-cuda.h"
#include "ggml-impl.h"
#include "ggml-backend-impl.h"
#include "ggml-hotexpert.h"

#include "ggml-cuda/allreduce.cuh"
#include "ggml-cuda/common.cuh"
#include "ggml-cuda/acc.cuh"
#include "ggml-cuda/add-id.cuh"
#include "ggml-cuda/arange.cuh"
#include "ggml-cuda/argmax.cuh"
#include "ggml-cuda/argsort.cuh"
#include "ggml-cuda/binbcast.cuh"
#include "ggml-cuda/clamp.cuh"
#include "ggml-cuda/col2im-1d.cuh"
#include "ggml-cuda/concat.cuh"
#include "ggml-cuda/conv-transpose-1d.cuh"
#include "ggml-cuda/conv2d.cuh"
#include "ggml-cuda/conv2d-dw.cuh"
#include "ggml-cuda/conv2d-transpose.cuh"
#include "ggml-cuda/convert.cuh"
#include "ggml-cuda/count-equal.cuh"
#include "ggml-cuda/cpy.cuh"
#include "ggml-cuda/cross-entropy-loss.cuh"
#include "ggml-cuda/cumsum.cuh"
#include "ggml-cuda/diagmask.cuh"
#include "ggml-cuda/diag.cuh"
#include "ggml-cuda/fattn.cuh"
#include "ggml-cuda/fwht.cuh"
#include "ggml-cuda/getrows.cuh"
#include "ggml-cuda/im2col.cuh"
#include "ggml-cuda/mmf.cuh"
#include "ggml-cuda/mmq.cuh"
#include "ggml-cuda/mmvf.cuh"
#include "ggml-cuda/mmvq.cuh"
#include "ggml-cuda/moe-weighted-reduction.cuh"
#include "ggml-cuda/norm.cuh"
#include "ggml-cuda/opt-step-adamw.cuh"
#include "ggml-cuda/opt-step-sgd.cuh"
#include "ggml-cuda/out-prod.cuh"
#include "ggml-cuda/pad.cuh"
#include "ggml-cuda/pool2d.cuh"
#include "ggml-cuda/pool1d.cuh"
#include "ggml-cuda/quantize.cuh"
#include "ggml-cuda/rope.cuh"
#include "ggml-cuda/roll.cuh"
#include "ggml-cuda/scale.cuh"
#include "ggml-cuda/snake.cuh"
#include "ggml-cuda/softcap.cuh"
#include "ggml-cuda/softmax.cuh"
#include "ggml-cuda/ssm-conv.cuh"
#include "ggml-cuda/ssm-scan.cuh"
#include "ggml-cuda/sum.cuh"
#include "ggml-cuda/sumrows.cuh"
#include "ggml-cuda/top-k.cuh"
#include "ggml-cuda/mean.cuh"
#include "ggml-cuda/tsembd.cuh"
#include "ggml-cuda/topk-moe.cuh"
// MoE Hot Layer Stats v0:
// Runtime profiler for fused topk_moe expert ids.
// It reads selected expert ids from GPU after topk_moe fusion and accumulates:
//   layer_id -> expert_id -> hits
// Output:
//   /app/share/llama_box/config/hot_layers_stats.json
//
// This is intentionally a profiler-first implementation. It may add sync overhead.
// Yes, profiling costs something. Reality continues to be rude.
#include <array>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <mutex>
#include <thread>
#include <deque>
#include <regex>
#include <string>
#include <vector>
#include <utility>

#include "../ggml-cpu/q122-r0-rank.inc"

static std::mutex moe_hot_layer_stats_mutex;
static std::array<std::array<uint64_t, 1024>, 256> moe_hot_layer_stats_hits{};
static std::array<uint64_t, 256> moe_hot_layer_stats_total_hits{};
static std::atomic<uint64_t> moe_hot_layer_stats_calls{0};

static int moe_hot_layer_stats_parse_layer_id(const char * name) {
    if (!name) {
        return -1;
    }

    auto parse_after_prefix = [](const char * p) -> int {
        if (!p) {
            return -1;
        }

        if (*p < '0' || *p > '9') {
            return -1;
        }

        int layer = 0;
        while (*p >= '0' && *p <= '9') {
            layer = layer * 10 + (*p - '0');
            ++p;
        }

        if (layer < 0 || layer >= 256) {
            return -1;
        }

        return layer;
    };

    // Name we set in llama-graph.cpp:
    //   ffn_moe_selected_experts_l15
    const char * p = std::strstr(name, "ffn_moe_selected_experts_l");
    if (p) {
        p += std::strlen("ffn_moe_selected_experts_l");
        return parse_after_prefix(p);
    }

    // Names commonly seen in the fused topk_moe path:
    //   ffn_moe_topk-15
    //   ffn_moe_argsort-15
    p = std::strstr(name, "ffn_moe_topk-");
    if (p) {
        p += std::strlen("ffn_moe_topk-");
        return parse_after_prefix(p);
    }

    p = std::strstr(name, "ffn_moe_argsort-");
    if (p) {
        p += std::strlen("ffn_moe_argsort-");
        return parse_after_prefix(p);
    }

    return -1;
}


static int moe_hot_layer_stats_get_expert_count() {
    const char * env = std::getenv("HOTSEAT_EXPERT_COUNT");

    if (env && *env) {
        const int v = std::atoi(env);
        if (v > 0 && v <= 1024) {
            return v;
        }
    }

    // Qwen3.6 35B A3B 当前统计显示 expert id 范围按 256 更合理。
    // 如果未来换 128/64 experts 的模型，用 HOTSEAT_EXPERT_COUNT 覆盖。
    return 256;
}


static double moe_hot_layer_stats_layer_score_for_plan(int layer, int expert_count) {
    const uint64_t total = moe_hot_layer_stats_total_hits[layer];

    if (total == 0) {
        return -1.0;
    }

    uint64_t unique = 0;
    uint64_t top8_hits = 0;

    std::vector<std::pair<int, uint64_t>> experts;

    for (int e = 0; e < 1024; ++e) {
        const uint64_t h = moe_hot_layer_stats_hits[layer][e];

        if (h == 0) {
            continue;
        }

        unique++;
        experts.push_back({e, h});
    }

    std::sort(experts.begin(), experts.end(), [](const auto & a, const auto & b) {
        return a.second > b.second;
    });

    for (size_t i = 0; i < experts.size() && i < 8; ++i) {
        top8_hits += experts[i].second;
    }

    const int expert_count_safe = expert_count > 0 ? expert_count : 256;
    const double unique_ratio = (double) unique / (double) expert_count_safe;
    const double top8_ratio = total ? (double) top8_hits / (double) total : 0.0;

    double entropy = 0.0;

    for (const auto & item : experts) {
        const double p = total ? (double) item.second / (double) total : 0.0;

        if (p > 0.0) {
            entropy -= p * std::log(p);
        }
    }

    const double max_entropy = expert_count_safe > 1 ? std::log((double) expert_count_safe) : 1.0;
    const double entropy_ratio = max_entropy > 0.0 ? entropy / max_entropy : 0.0;
    const double breadth_score = 0.50 * unique_ratio + 0.50 * entropy_ratio;

    const double total_score = std::log1p((double) total);
    const double concentrated_score = top8_ratio * std::log1p((double) top8_hits);
    const double breadth_component = breadth_score * std::log1p((double) unique);

    return
        0.35 * total_score +
        0.30 * concentrated_score +
        0.35 * breadth_component;
}

static void moe_hot_layer_stats_write_plan_json_unlocked(const char * stats_path) {
    const char * enabled = std::getenv("HOTSEAT_LAYER_PLAN_AUTO_ENABLE");

    if (!enabled || std::strcmp(enabled, "1") != 0) {
        return;
    }

    const char * path_env = std::getenv("HOTSEAT_LAYER_PLAN_AUTO_PATH");
    const char * plan_path = path_env && *path_env
        ? path_env
        : "/app/share/llama_box/config/hot_layers_plan.json";

    int max_hot_layers = 18;

    const char * max_layers_env = std::getenv("HOTSEAT_LAYER_PLAN_MAX_LAYERS");
    if (max_layers_env && *max_layers_env) {
        const int v = std::atoi(max_layers_env);
        if (v > 0 && v <= 256) {
            max_hot_layers = v;
        }
    }

    const int expert_count = moe_hot_layer_stats_get_expert_count();

    std::vector<std::pair<double, int>> ranked;

    for (int l = 0; l < 256; ++l) {
        const double score = moe_hot_layer_stats_layer_score_for_plan(l, expert_count);

        if (score >= 0.0) {
            ranked.push_back({score, l});
        }
    }

    std::sort(ranked.begin(), ranked.end(), [](const auto & a, const auto & b) {
        return a.first > b.first;
    });

    std::vector<int> selected;

    for (size_t i = 0; i < ranked.size() && (int) selected.size() < max_hot_layers; ++i) {
        selected.push_back(ranked[i].second);
    }

    std::sort(selected.begin(), selected.end());

    FILE * fp = std::fopen(plan_path, "w");

    if (!fp) {
        GGML_LOG_WARN("MoE HotLayerStats: failed to write auto plan to %s\n", plan_path);
        return;
    }

    std::fprintf(fp, "{\n");
    std::fprintf(fp, "  \"version\": 1,\n");
    std::fprintf(fp, "  \"type\": \"moe_hot_layer_plan\",\n");
    std::fprintf(fp, "  \"generated_by\": \"MoE HotLayerStats auto plan writer inside ggml-cuda.cu\",\n");
    std::fprintf(fp, "  \"source\": \"%s\",\n", stats_path ? stats_path : "");
    std::fprintf(fp, "  \"expert_count\": %d,\n", expert_count);
    std::fprintf(fp, "  \"max_hot_layers\": %d,\n", max_hot_layers);
    std::fprintf(fp, "  \"score_formula\": \"0.35*log1p(total_hits)+0.30*top8_ratio*log1p(top8_hits)+0.35*breadth_score*log1p(unique_experts)\",\n");

    std::fprintf(fp, "  \"hot_layer_plan\": [");
    for (size_t i = 0; i < selected.size(); ++i) {
        if (i) {
            std::fprintf(fp, ", ");
        }
        std::fprintf(fp, "%d", selected[i]);
    }
    std::fprintf(fp, "],\n");

    std::fprintf(fp, "  \"ranked_layers\": [\n");

    for (size_t i = 0; i < ranked.size(); ++i) {
        const int layer = ranked[i].second;
        const double score = ranked[i].first;
        const uint64_t total = moe_hot_layer_stats_total_hits[layer];

        uint64_t unique = 0;
        uint64_t top1_hits = 0;
        int top1_expert = -1;
        uint64_t top8_hits = 0;
        uint64_t top16_hits = 0;
        uint64_t top32_hits = 0;
        uint64_t top64_hits = 0;
        uint64_t top128_hits = 0;

        std::vector<std::pair<int, uint64_t>> experts;

        for (int e = 0; e < 1024; ++e) {
            const uint64_t h = moe_hot_layer_stats_hits[layer][e];
            if (h == 0) {
                continue;
            }

            unique++;
            experts.push_back({e, h});

            if (h > top1_hits) {
                top1_hits = h;
                top1_expert = e;
            }
        }

        std::sort(experts.begin(), experts.end(), [](const auto & a, const auto & b) {
            return a.second > b.second;
        });

        for (size_t k = 0; k < experts.size() && k < 8; ++k) {
            top8_hits += experts[k].second;
        }

        const double top1_ratio = total ? (double) top1_hits / (double) total : 0.0;
        const double top8_ratio = total ? (double) top8_hits / (double) total : 0.0;
        const double top16_ratio = total ? (double) top16_hits / (double) total : 0.0;
        const double top32_ratio = total ? (double) top32_hits / (double) total : 0.0;
        const double top64_ratio = total ? (double) top64_hits / (double) total : 0.0;
        const double top128_ratio = total ? (double) top128_hits / (double) total : 0.0;

        if (i) {
            std::fprintf(fp, ",\n");
        }

        std::fprintf(fp, "    {\n");
        std::fprintf(fp, "      \"layer\": %d,\n", layer);
        std::fprintf(fp, "      \"score\": %.6f,\n", score);
        std::fprintf(fp, "      \"total_hits\": %llu,\n", (unsigned long long) total);
        std::fprintf(fp, "      \"unique_experts\": %llu,\n", (unsigned long long) unique);
        std::fprintf(fp, "      \"top1_expert\": %d,\n", top1_expert);
        std::fprintf(fp, "      \"top1_hits\": %llu,\n", (unsigned long long) top1_hits);
        std::fprintf(fp, "      \"top1_ratio\": %.6f,\n", top1_ratio);
        std::fprintf(fp, "      \"top8_hits\": %llu,\n", (unsigned long long) top8_hits);
        std::fprintf(fp, "      \"top8_ratio\": %.6f\n", top8_ratio);
        std::fprintf(fp, "    }");
    }

    std::fprintf(fp, "\n  ]\n");
    std::fprintf(fp, "}\n");

    std::fclose(fp);

    GGML_LOG_INFO(
        "MoE HotLayerStats: auto-wrote hot layer plan to %s with %zu selected layers\n",
        plan_path,
        selected.size());
}



// Hot Experts Plan v1:
// This does NOT change the existing hot_layers_stats.json format.
// It reads the same in-memory MoE expert hit counters and writes a separate:
//   hot_expert_plan.json
// The plan is for analysis / future Hot Expert cache design.
// It does not currently change runtime expert placement.
static void moe_hot_expert_stats_collect_layer_topk(
        int layer,
        int expert_count,
        uint64_t * out_top1_hits,
        int * out_top1_expert,
        uint64_t * out_top8_hits,
        uint64_t * out_top16_hits,
        uint64_t * out_top32_hits,
        uint64_t * out_top64_hits,
        uint64_t * out_top128_hits,
        std::vector<std::pair<int, uint64_t>> * out_experts) {
    *out_top1_hits = 0;
    *out_top1_expert = -1;
    *out_top8_hits = 0;
    *out_top16_hits = 0;
    *out_top32_hits = 0;
    *out_top64_hits = 0;
    *out_top128_hits = 0;

    out_experts->clear();

    const int max_expert_scan = expert_count > 0 && expert_count <= 1024 ? expert_count : 1024;

    for (int e = 0; e < max_expert_scan; ++e) {
        const uint64_t h = moe_hot_layer_stats_hits[layer][e];

        if (h == 0) {
            continue;
        }

        out_experts->push_back({e, h});

        if (h > *out_top1_hits) {
            *out_top1_hits = h;
            *out_top1_expert = e;
        }
    }

    std::sort(out_experts->begin(), out_experts->end(), [](const auto & a, const auto & b) {
        return a.second > b.second;
    });

    for (size_t i = 0; i < out_experts->size() && i < 128; ++i) {
        const uint64_t h = (*out_experts)[i].second;

        if (i < 8) {
            *out_top8_hits += h;
        }
        if (i < 16) {
            *out_top16_hits += h;
        }
        if (i < 32) {
            *out_top32_hits += h;
        }
        if (i < 64) {
            *out_top64_hits += h;
        }

        *out_top128_hits += h;
    }
}

static int moe_hot_expert_stats_recommend_k(
        double top1_ratio,
        double top8_ratio,
        double top16_ratio,
        double top32_ratio,
        double top64_ratio,
        double top128_ratio) {
    if (top1_ratio >= 0.90) {
        return 1;
    }
    if (top8_ratio >= 0.90) {
        return 8;
    }
    if (top16_ratio >= 0.85) {
        return 16;
    }
    if (top32_ratio >= 0.85) {
        return 32;
    }
    if (top64_ratio >= 0.85) {
        return 64;
    }
    if (top128_ratio >= 0.85) {
        return 128;
    }

    return 0;
}

static const char * moe_hot_expert_stats_category_for_k(int k) {
    switch (k) {
        case 1:
            return "top1_golden";
        case 8:
            return "top8_golden";
        case 16:
            return "top16_good";
        case 32:
            return "top32_ok";
        case 64:
            return "top64_heavy_but_useful";
        case 128:
            return "top128_too_broad_but_coverable";
        default:
            return "too_broad_skip";
    }
}

static double moe_hot_expert_stats_coverage_for_k(
        int k,
        double top1_ratio,
        double top8_ratio,
        double top16_ratio,
        double top32_ratio,
        double top64_ratio,
        double top128_ratio) {
    switch (k) {
        case 1:
            return top1_ratio;
        case 8:
            return top8_ratio;
        case 16:
            return top16_ratio;
        case 32:
            return top32_ratio;
        case 64:
            return top64_ratio;
        case 128:
            return top128_ratio;
        default:
            return 0.0;
    }
}

static void moe_hot_expert_stats_write_plan_json_unlocked(const char * stats_path) {
    const char * enabled = std::getenv("HOTSEAT_EXPERT_PLAN_AUTO_ENABLE");

    if (!enabled || std::strcmp(enabled, "1") != 0) {
        return;
    }

    const char * path_env = std::getenv("HOTSEAT_EXPERT_PLAN_AUTO_PATH");
    const char * plan_path = path_env && *path_env
        ? path_env
        : "/app/share/llama_box/config/hot_expert_plan.json";

    const int expert_count = moe_hot_layer_stats_get_expert_count();
    const int expert_count_safe = expert_count > 0 ? expert_count : 256;

    uint64_t total_hits_all = 0;

    for (int l = 0; l < 256; ++l) {
        total_hits_all += moe_hot_layer_stats_total_hits[l];
    }

    FILE * fp = std::fopen(plan_path, "w");

    if (!fp) {
        GGML_LOG_WARN("MoE HotExperts: failed to write hot expert plan to %s\n", plan_path);
        return;
    }

    int layers_seen = 0;
    int total_recommended_experts = 0;

    std::fprintf(fp, "{\n");
    std::fprintf(fp, "  \"version\": 1,\n");
    std::fprintf(fp, "  \"type\": \"moe_hot_expert_plan\",\n");
    std::fprintf(fp, "  \"generated_by\": \"MoE HotExperts auto plan writer inside ggml-cuda.cu\",\n");
    std::fprintf(fp, "  \"source\": \"%s\",\n", stats_path ? stats_path : "");
    std::fprintf(fp, "  \"expert_count\": %d,\n", expert_count_safe);
    std::fprintf(fp, "  \"calls\": %llu,\n", (unsigned long long) moe_hot_layer_stats_calls.load());
    std::fprintf(fp, "  \"total_hits_all\": %llu,\n", (unsigned long long) total_hits_all);
    std::fprintf(fp, "  \"policy\": {\n");
    std::fprintf(fp, "    \"top1_golden\": \"top1_ratio >= 0.90\",\n");
    std::fprintf(fp, "    \"top8_golden\": \"top8_ratio >= 0.90\",\n");
    std::fprintf(fp, "    \"top16_good\": \"top16_ratio >= 0.85\",\n");
    std::fprintf(fp, "    \"top32_ok\": \"top32_ratio >= 0.85\",\n");
    std::fprintf(fp, "    \"top64_heavy_but_useful\": \"top64_ratio >= 0.85\",\n");
    std::fprintf(fp, "    \"top128_too_broad_but_coverable\": \"top128_ratio >= 0.85\",\n");
    std::fprintf(fp, "    \"too_broad_skip\": \"top128_ratio < 0.85\"\n");
    std::fprintf(fp, "  },\n");
    std::fprintf(fp, "  \"layers\": [\n");

    bool first_layer = true;

    for (int l = 0; l < 256; ++l) {
        const uint64_t total = moe_hot_layer_stats_total_hits[l];

        if (total == 0) {
            continue;
        }

        layers_seen++;

        uint64_t top1_hits = 0;
        int top1_expert = -1;
        uint64_t top8_hits = 0;
        uint64_t top16_hits = 0;
        uint64_t top32_hits = 0;
        uint64_t top64_hits = 0;
        uint64_t top128_hits = 0;
        std::vector<std::pair<int, uint64_t>> experts;

        moe_hot_expert_stats_collect_layer_topk(
            l,
            expert_count_safe,
            &top1_hits,
            &top1_expert,
            &top8_hits,
            &top16_hits,
            &top32_hits,
            &top64_hits,
            &top128_hits,
            &experts);

        const double top1_ratio = total ? (double) top1_hits / (double) total : 0.0;
        const double top8_ratio = total ? (double) top8_hits / (double) total : 0.0;
        const double top16_ratio = total ? (double) top16_hits / (double) total : 0.0;
        const double top32_ratio = total ? (double) top32_hits / (double) total : 0.0;
        const double top64_ratio = total ? (double) top64_hits / (double) total : 0.0;
        const double top128_ratio = total ? (double) top128_hits / (double) total : 0.0;

        const int recommended_k = moe_hot_expert_stats_recommend_k(
            top1_ratio,
            top8_ratio,
            top16_ratio,
            top32_ratio,
            top64_ratio,
            top128_ratio);

        const double coverage = moe_hot_expert_stats_coverage_for_k(
            recommended_k,
            top1_ratio,
            top8_ratio,
            top16_ratio,
            top32_ratio,
            top64_ratio,
            top128_ratio);

        const char * category = moe_hot_expert_stats_category_for_k(recommended_k);

        if (recommended_k > 0) {
            total_recommended_experts += recommended_k;
        }

        if (!first_layer) {
            std::fprintf(fp, ",\n");
        }

        first_layer = false;

        std::fprintf(fp, "    {\n");
        std::fprintf(fp, "      \"layer\": %d,\n", l);
        std::fprintf(fp, "      \"category\": \"%s\",\n", category);
        std::fprintf(fp, "      \"recommended_top_k\": %d,\n", recommended_k);
        std::fprintf(fp, "      \"coverage\": %.6f,\n", coverage);
        std::fprintf(fp, "      \"total_hits\": %llu,\n", (unsigned long long) total);
        std::fprintf(fp, "      \"hit_share\": %.6f,\n", total_hits_all ? (double) total / (double) total_hits_all : 0.0);
        std::fprintf(fp, "      \"unique_experts\": %zu,\n", experts.size());
        std::fprintf(fp, "      \"top1_expert\": %d,\n", top1_expert);
        std::fprintf(fp, "      \"top1_ratio\": %.6f,\n", top1_ratio);
        std::fprintf(fp, "      \"top8_ratio\": %.6f,\n", top8_ratio);
        std::fprintf(fp, "      \"top16_ratio\": %.6f,\n", top16_ratio);
        std::fprintf(fp, "      \"top32_ratio\": %.6f,\n", top32_ratio);
        std::fprintf(fp, "      \"top64_ratio\": %.6f,\n", top64_ratio);
        std::fprintf(fp, "      \"top128_ratio\": %.6f,\n", top128_ratio);

        std::fprintf(fp, "      \"experts\": [");

        if (recommended_k > 0) {
            for (size_t i = 0; i < experts.size() && i < (size_t) recommended_k; ++i) {
                if (i) {
                    std::fprintf(fp, ", ");
                }
                std::fprintf(fp, "%d", experts[i].first);
            }
        }

        std::fprintf(fp, "],\n");

        std::fprintf(fp, "      \"top_experts_preview\": [");

        for (size_t i = 0; i < experts.size() && i < 16; ++i) {
            if (i) {
                std::fprintf(fp, ", ");
            }
            std::fprintf(fp, "{\"expert\": %d, \"hits\": %llu}",
                experts[i].first,
                (unsigned long long) experts[i].second);
        }

        std::fprintf(fp, "]\n");
        std::fprintf(fp, "    }");
    }

    std::fprintf(fp, "\n  ],\n");
    std::fprintf(fp, "  \"summary\": {\n");
    std::fprintf(fp, "    \"layers_seen\": %d,\n", layers_seen);
    std::fprintf(fp, "    \"hot_layer_18_expert_units\": %d,\n", 18 * expert_count_safe);
    std::fprintf(fp, "    \"hot_expert_plan_expert_units\": %d,\n", total_recommended_experts);
    std::fprintf(fp, "    \"hot_expert_vs_hot_layer18_unit_ratio\": %.6f\n",
        (18 * expert_count_safe) ? (double) total_recommended_experts / (double) (18 * expert_count_safe) : 0.0);
    std::fprintf(fp, "  }\n");
    std::fprintf(fp, "}\n");

    std::fclose(fp);

    GGML_LOG_INFO(
        "MoE HotExperts: auto-wrote hot expert plan to %s with %d layers and %d recommended expert units\n",
        plan_path,
        layers_seen,
        total_recommended_experts);
}


static void moe_hot_layer_stats_write_json_unlocked(const char * path) {
    FILE * fp = std::fopen(path, "w");
    if (!fp) {
        return;
    }

    std::fprintf(fp, "{\n");
    std::fprintf(fp, "  \"version\": 1,\n");
    std::fprintf(fp, "  \"type\": \"moe_hot_layer_stats\",\n");
    std::fprintf(fp, "  \"note\": \"generated by MoE Hot Layer Stats v0 inside ggml-cuda.cu\",\n");
    const int expert_count = moe_hot_layer_stats_get_expert_count();

    std::fprintf(fp, "  \"calls\": %llu,\n", (unsigned long long) moe_hot_layer_stats_calls.load());
    std::fprintf(fp, "  \"expert_count\": %d,\n", expert_count);
    std::fprintf(fp, "  \"layers\": {\n");

    bool first_layer = true;

    for (int l = 0; l < 256; ++l) {
        const uint64_t total = moe_hot_layer_stats_total_hits[l];

        if (total == 0) {
            continue;
        }

        uint64_t unique = 0;
        uint64_t top1_hits = 0;
        int top1_expert = -1;

        std::vector<std::pair<int, uint64_t>> experts;

        for (int e = 0; e < 1024; ++e) {
            const uint64_t h = moe_hot_layer_stats_hits[l][e];
            if (h == 0) {
                continue;
            }

            unique++;
            experts.push_back({e, h});

            if (h > top1_hits) {
                top1_hits = h;
                top1_expert = e;
            }
        }

        std::sort(experts.begin(), experts.end(), [](const auto & a, const auto & b) {
            return a.second > b.second;
        });

        uint64_t top8_hits = 0;
        uint64_t top16_hits = 0;
        uint64_t top32_hits = 0;
        uint64_t top64_hits = 0;
        uint64_t top128_hits = 0;
        for (size_t i = 0; i < experts.size() && i < 128; ++i) {
            if (i < 8) {
                top8_hits += experts[i].second;
            }
            if (i < 16) {
                top16_hits += experts[i].second;
            }
            if (i < 32) {
                top32_hits += experts[i].second;
            }
            if (i < 64) {
                top64_hits += experts[i].second;
            }
            top128_hits += experts[i].second;
        }

        const double top1_ratio = total ? (double) top1_hits / (double) total : 0.0;
        const double top8_ratio = total ? (double) top8_hits / (double) total : 0.0;
        const double top16_ratio = total ? (double) top16_hits / (double) total : 0.0;
        const double top32_ratio = total ? (double) top32_hits / (double) total : 0.0;
        const double top64_ratio = total ? (double) top64_hits / (double) total : 0.0;
        const double top128_ratio = total ? (double) top128_hits / (double) total : 0.0;

        const int expert_count_safe = expert_count > 0 ? expert_count : 256;
        const double unique_ratio = (double) unique / (double) expert_count_safe;

        double entropy = 0.0;
        for (const auto & item : experts) {
            const double p = total ? (double) item.second / (double) total : 0.0;
            if (p > 0.0) {
                entropy -= p * std::log(p);
            }
        }

        const double max_entropy = expert_count_safe > 1 ? std::log((double) expert_count_safe) : 1.0;
        const double entropy_ratio = max_entropy > 0.0 ? entropy / max_entropy : 0.0;

        // Breadth foundation:
        // - unique_ratio: how many experts are touched.
        // - entropy_ratio: how evenly the layer touches experts.
        // A layer can be valuable if it has one extremely hot expert OR broad expert coverage.
        const double breadth_score =
            0.50 * unique_ratio +
            0.50 * entropy_ratio;

        // This score is only a rough online score for preview.
        // Final layer selection should be done by Python using the raw fields below.
        const double score =
            0.35 * std::log1p((double) total) +
            0.30 * top8_ratio * std::log1p((double) top8_hits) +
            0.35 * breadth_score * std::log1p((double) unique);

        if (!first_layer) {
            std::fprintf(fp, ",\n");
        }
        first_layer = false;

        std::fprintf(fp, "    \"%d\": {\n", l);
        std::fprintf(fp, "      \"total_hits\": %llu,\n", (unsigned long long) total);
        std::fprintf(fp, "      \"unique_experts\": %llu,\n", (unsigned long long) unique);
        std::fprintf(fp, "      \"unique_ratio\": %.6f,\n", unique_ratio);
        std::fprintf(fp, "      \"top1_expert\": %d,\n", top1_expert);
        std::fprintf(fp, "      \"top1_hits\": %llu,\n", (unsigned long long) top1_hits);
        std::fprintf(fp, "      \"top1_ratio\": %.6f,\n", top1_ratio);
        std::fprintf(fp, "      \"top8_hits\": %llu,\n", (unsigned long long) top8_hits);
        std::fprintf(fp, "      \"top8_ratio\": %.6f,\n", top8_ratio);
        std::fprintf(fp, "      \"top16_hits\": %llu,\n", (unsigned long long) top16_hits);
        std::fprintf(fp, "      \"top16_ratio\": %.6f,\n", top16_ratio);
        std::fprintf(fp, "      \"top32_hits\": %llu,\n", (unsigned long long) top32_hits);
        std::fprintf(fp, "      \"top32_ratio\": %.6f,\n", top32_ratio);
        std::fprintf(fp, "      \"top64_hits\": %llu,\n", (unsigned long long) top64_hits);
        std::fprintf(fp, "      \"top64_ratio\": %.6f,\n", top64_ratio);
        std::fprintf(fp, "      \"top128_hits\": %llu,\n", (unsigned long long) top128_hits);
        std::fprintf(fp, "      \"top128_ratio\": %.6f,\n", top128_ratio);
        std::fprintf(fp, "      \"entropy\": %.6f,\n", entropy);
        std::fprintf(fp, "      \"entropy_ratio\": %.6f,\n", entropy_ratio);
        std::fprintf(fp, "      \"breadth_score\": %.6f,\n", breadth_score);
        std::fprintf(fp, "      \"score\": %.6f,\n", score);
        std::fprintf(fp, "      \"top_experts\": [");

        for (size_t i = 0; i < experts.size() && i < 128; ++i) {
            if (i) {
                std::fprintf(fp, ", ");
            }
            std::fprintf(fp, "{\"expert\": %d, \"hits\": %llu}", experts[i].first, (unsigned long long) experts[i].second);
        }

        std::fprintf(fp, "]\n");
        std::fprintf(fp, "    }");
    }

    std::fprintf(fp, "\n  }\n");
    std::fprintf(fp, "}\n");

    std::fclose(fp);
    moe_hot_layer_stats_write_plan_json_unlocked(path);
    moe_hot_expert_stats_write_plan_json_unlocked(path);
}

static void moe_hot_layer_stats_record_ids(const ggml_tensor * ids) {
    if (!ids) {
        return;
    }

    const char * enabled = std::getenv("HOTSEAT_STATS_ENABLE");
    if (!enabled || std::strcmp(enabled, "1") != 0) {
        return;
    }

    const char * name = ids->name;
    const int layer = moe_hot_layer_stats_parse_layer_id(name);

    if (layer < 0) {
        static std::atomic<uint64_t> moe_hot_layer_stats_unmatched_names{0};
        const uint64_t n_unmatched = ++moe_hot_layer_stats_unmatched_names;
        if (n_unmatched <= 64) {
            GGML_LOG_INFO("MoE HotLayerStats: unmatched ids tensor name: %s\n", name ? name : "(null)");
        }
        return;
    }

    if (ids->type != GGML_TYPE_I32) {
        GGML_LOG_WARN("MoE HotLayerStats: ids tensor %s type is %s, expected I32\n", name, ggml_type_name(ids->type));
        return;
    }

    const int64_t n = ggml_nelements(ids);
    if (n <= 0 || n > 1048576) {
        return;
    }

    std::vector<int32_t> host_ids((size_t) n);

    // This readback is intentionally simple for v0.
    // If it becomes too slow, later versions can sample or async-copy.
    ggml_backend_tensor_get((ggml_tensor *) ids, host_ids.data(), 0, (size_t) n * sizeof(int32_t));

    {
        std::lock_guard<std::mutex> lock(moe_hot_layer_stats_mutex);

        for (int64_t i = 0; i < n; ++i) {
            const int expert = host_ids[(size_t) i];

            if (expert < 0 || expert >= 1024) {
                continue;
            }

            moe_hot_layer_stats_hits[layer][expert]++;
            moe_hot_layer_stats_total_hits[layer]++;
        }

        const uint64_t calls = ++moe_hot_layer_stats_calls;

        const char * path_env = std::getenv("HOTSEAT_STATS_PATH");
        const char * path = path_env && *path_env
            ? path_env
            : "/app/share/llama_box/config/hot_layers_stats.json";

        const char * interval_env = std::getenv("HOTSEAT_STATS_WRITE_INTERVAL");
        uint64_t interval = 128;

        if (interval_env && *interval_env) {
            interval = std::strtoull(interval_env, nullptr, 10);
            if (interval == 0) {
                interval = 128;
            }
        }

        if (calls % interval == 0) {
            moe_hot_layer_stats_write_json_unlocked(path);
            GGML_LOG_INFO("MoE HotLayerStats: wrote stats to %s after %llu calls\n", path, (unsigned long long) calls);
        }
    }
}


#include "ggml-cuda/hotexpert-profiler.cuh"
#include "ggml-cuda/hotexpert-runtime.cuh"
#include "ggml-cuda/hotexpert-descriptor.cuh"
#include "ggml-cuda/unary.cuh"
#include "ggml-cuda/upscale.cuh"
#include "ggml-cuda/wkv.cuh"
#include "ggml-cuda/gla.cuh"
#include "ggml-cuda/gated_delta_net.cuh"
#include "ggml-cuda/dsv4-hc.cuh"
#include "ggml-cuda/set.cuh"
#include "ggml-cuda/set-rows.cuh"
#include "ggml-cuda/pad_reflect_1d.cuh"
#include "ggml-cuda/solve_tri.cuh"
#include "ggml-cuda/tri.cuh"
#include "ggml-cuda/cumsum.cuh"
#include "ggml-cuda/fill.cuh"
#include "ggml-cuda/lightning-indexer.cuh"
#include "ggml.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <charconv>
#include <cinttypes>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cfloat>
#include <initializer_list>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

static_assert(sizeof(half) == sizeof(ggml_fp16_t), "wrong fp16 size");

#define GGML_LOG_WARN_ONCE(str) \
    { static std::once_flag warn_flag; std::call_once(warn_flag, []() { GGML_LOG_WARN(str); }); }

[[noreturn]]
void ggml_cuda_error(const char * stmt, const char * func, const char * file, int line, const char * msg) {
    int id = -1; // in case cudaGetDevice fails
    (void)cudaGetDevice(&id);

    GGML_LOG_ERROR(GGML_CUDA_NAME " error: %s\n", msg);
    GGML_LOG_ERROR("  current device: %d, in function %s at %s:%d\n", id, func, file, line);
    GGML_LOG_ERROR("  %s\n", stmt);
    // abort with GGML_ABORT to get a stack trace
    GGML_ABORT(GGML_CUDA_NAME " error");
}

// map a (possibly virtual) device id to the physical CUDA device that backs it
static int ggml_cuda_get_physical_device(int device) {
    const ggml_cuda_device_info & info = ggml_cuda_info();
    GGML_ASSERT(device >= 0 && device < info.device_count);
    return info.devices[device].physical_device;
}

// Always set the backing physical device explicitly. The early-return optimization
// is unsafe on ROCm multi-GPU when a thread-local HIP context has not been initialized
// even if hipGetDevice() reports the expected device. See llama.cpp #21140 / PR #21170.
void ggml_cuda_set_device(int device) {
    // translate the (possibly virtual) device id to the physical CUDA/HIP device that backs it
    const int physical_device = ggml_cuda_get_physical_device(device);
    CUDA_CHECK(cudaSetDevice(physical_device));
}

int ggml_cuda_get_device() {
    int id;
    CUDA_CHECK(cudaGetDevice(&id));
    return id;
}

static cudaError_t ggml_cuda_device_malloc(void ** ptr, size_t size, int device) {
    ggml_cuda_set_device(device);
    cudaError_t err;
    if (getenv("GGML_CUDA_ENABLE_UNIFIED_MEMORY") != nullptr) {
        err = cudaMallocManaged(ptr, size);
#if defined(GGML_USE_HIP)
        if (err == hipSuccess) {
            // hipMemAdviseSetCoarseGrain is an optional performance hint;
            // ignore errors (e.g. hipErrorInvalidValue on some APU/iGPU configs).
            (void)cudaMemAdvise(*ptr, size, hipMemAdviseSetCoarseGrain, device);
            (void)hipGetLastError(); // clear any error
        }

        // fall back to cudaMalloc if not supported (e.g. on Windows)
        if (err == hipErrorNotSupported) {
            static bool warned_unsupported = false;
            if (!warned_unsupported) {
                GGML_LOG_WARN("hipMallocManaged unsupported, falling back to hipMalloc.\n");
                warned_unsupported = true;
            }

            err = cudaMalloc(ptr, size);
        }
#endif // defined(GGML_USE_HIP)
    } else {
        err = cudaMalloc(ptr, size);
    }
    return err;
}

#if defined(GGML_USE_HIP)
static int ggml_cuda_parse_id(char devName[]) {
    // A list of possible Target IDs can be found under the rocclr/clr repo in device.cpp
    // these values are not stable so this is susceptible to breakage
    // https://github.com/ROCm/clr/blob/amd-staging/rocclr/device/device.cpp
    int archMajor = 0x0;
    int archMinor = 0x0;
    int archNum = GGML_CUDA_CC_OFFSET_AMD;
    int archLen = strlen(devName);
    char archName[archLen + 1];

    // strip leading 'gfx' while copying into our buffer
    if (archLen > 3) {
        strcpy(archName, &devName[3]);
        archLen -= 3;
    }

    // trim trailing :xnack- or :sramecc- statuses
    archLen = strcspn(archName, ":");
    archName[archLen] = '\0';

    // tease out the version information
    if (archLen > 8) {
        // versions labeled generic use '-' as delimiter
        // strip the trailing "-generic" then iterate through what remains
        if ((strstr(archName, "-generic"))) {
            archName[archLen - 8] = '\0';
            char * pch;
            if ((pch = strtok(archName, "-"))) {
                archMajor = (int)strtoul(pch, 0, 16);
                if ((pch = strtok(NULL, "-"))) {
                    archMinor = 0x10 * (int)strtoul(pch, 0, 16);
                }
            }
        }
    } else if (archLen >= 3) {
        // last two digits should be the minor * 0x10 + stepping
        archMinor = (int)strtoul(&archName[archLen - 2], 0, 16);
        archName[archLen - 2] = '\0';

        // only the major version remains
        archMajor = (int)strtoul(archName, 0, 16);
    }
    archNum += archMajor * 0x100;
    archNum += archMinor;

    return archNum;
}
#endif // defined(GGML_USE_HIP)

static ggml_cuda_device_info ggml_cuda_init() {
    ggml_cuda_device_info info = {};

    cudaError_t err = cudaGetDeviceCount(&info.physical_device_count);
    if (err != cudaSuccess) {
        GGML_LOG_ERROR("%s: failed to initialize " GGML_CUDA_NAME ": %s\n", __func__, cudaGetErrorString(err));
        return info;
    }

    GGML_ASSERT(info.physical_device_count <= GGML_CUDA_MAX_DEVICES);

    // by default expose exactly the physical devices; GGML_CUDA_DEVICES can request a different
    // number of (virtual) devices to emulate multi-GPU systems on a machine with fewer GPUs
    info.device_count = info.physical_device_count;

    const char * devices_env = getenv("GGML_CUDA_DEVICES");
    if (devices_env != nullptr && info.physical_device_count > 0) {
        const int requested = atoi(devices_env);
        if (requested > 0) {
            info.device_count = requested;
        } else {
            GGML_LOG_WARN("%s: ignoring invalid GGML_CUDA_DEVICES=\"%s\"\n", __func__, devices_env);
        }
    }

    if (info.device_count > GGML_CUDA_MAX_DEVICES) {
        GGML_LOG_WARN("%s: requested %d devices, clamping to GGML_CUDA_MAX_DEVICES=%d\n",
                      __func__, info.device_count, GGML_CUDA_MAX_DEVICES);
        info.device_count = GGML_CUDA_MAX_DEVICES;
    }

    // map each (virtual) device to a backing physical device (round-robin), assign each its index
    // among the (virtual) devices sharing that physical GPU, and store the per-physical share count
    int physical_share_count[GGML_CUDA_MAX_DEVICES] = {};
    GGML_ASSERT(info.device_count == 0 || info.physical_device_count > 0);
    for (int id = 0; id < info.device_count; ++id) {
        info.devices[id].physical_device = id % info.physical_device_count;
        info.devices[id].virtual_index  = physical_share_count[info.devices[id].physical_device]++;
    }

    int64_t total_vram = 0;
    for (int id = 0; id < info.physical_device_count; ++id) {
        cudaDeviceProp prop;
        CUDA_CHECK(cudaGetDeviceProperties(&prop, id));
        total_vram += prop.totalGlobalMem;
    }
    GGML_LOG_INFO("%s: found %d " GGML_CUDA_NAME " devices (Total VRAM: %zu MiB):\n",
                  __func__, info.physical_device_count, (size_t)(total_vram / (1024 * 1024)));
    if (info.device_count != info.physical_device_count) {
        GGML_LOG_INFO("%s: emulating %d virtual device(s) on %d physical device(s) (GGML_CUDA_DEVICES)\n",
                      __func__, info.device_count, info.physical_device_count);
    }
    total_vram = 0;

    std::vector<std::pair<int, std::string>> turing_devices_without_mma;
    for (int id = 0; id < info.device_count; ++id) {
        const int physical_id = info.devices[id].physical_device;

        int device_vmm = 0;

#if defined(GGML_USE_VMM)
        CUdevice device;
        CU_CHECK(cuDeviceGet(&device, physical_id));
        CU_CHECK(cuDeviceGetAttribute(&device_vmm, CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED, device));

        if (device_vmm) {
            CUmemAllocationProp alloc_prop = {};
            alloc_prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
            alloc_prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
            alloc_prop.location.id = physical_id;
            CU_CHECK(cuMemGetAllocationGranularity(&info.devices[id].vmm_granularity, &alloc_prop, CU_MEM_ALLOC_GRANULARITY_RECOMMENDED));
        }
#endif // defined(GGML_USE_VMM)
        info.devices[id].vmm = !!device_vmm;

        cudaDeviceProp prop;
        CUDA_CHECK(cudaGetDeviceProperties(&prop, physical_id));

        // a virtual device owns only a share of its physical GPU's memory; report that share so the
        // logged per-device VRAM sums to the physical total above.
        GGML_ASSERT(physical_share_count[physical_id] > 0);
        info.devices[id].physical_share_count = physical_share_count[physical_id];
        const size_t device_vram = prop.totalGlobalMem / info.devices[id].physical_share_count;
        const size_t device_vram_mib = device_vram / (1024 * 1024);

        info.default_tensor_split[id] = total_vram;
        total_vram += device_vram;
        info.devices[id].integrated = false; // Temporarily disabled due to issues with corrupted output (e.g. #15034)
        info.devices[id].nsm        = prop.multiProcessorCount;
        info.devices[id].smpb       = prop.sharedMemPerBlock;
        info.devices[id].warp_size  = prop.warpSize;

#ifndef GGML_USE_MUSA
        int supports_coop_launch = 0;
        CUDA_CHECK(cudaDeviceGetAttribute(&supports_coop_launch, cudaDevAttrCooperativeLaunch, physical_id));
        info.devices[id].supports_cooperative_launch = !!supports_coop_launch;
#else
        info.devices[id].supports_cooperative_launch = false;
#endif // !(GGML_USE_MUSA)

#if defined(GGML_USE_HIP)
        info.devices[id].smpbo = prop.sharedMemPerBlock;

        info.devices[id].cc = ggml_cuda_parse_id(prop.gcnArchName);
        if ((info.devices[id].cc & 0xff00) == 0x0) {
            GGML_LOG_WARN("invalid architecture ID received for device %d %s: %s  cc %d.%d\n",
                            id, prop.name, prop.gcnArchName, prop.major, prop.minor);

            // Fallback to prop.major and prop.minor
            if (prop.major > 0) {
                info.devices[id].cc = GGML_CUDA_CC_OFFSET_AMD + prop.major * 0x100;
                info.devices[id].cc += prop.minor * 0x10;
            }
        }
        GGML_LOG_INFO("  Device %d: %s, %s (0x%x), VMM: %s, Wave Size: %d, VRAM: %zu MiB\n",
                      id, prop.name, prop.gcnArchName, info.devices[id].cc & 0xffff,
                      device_vmm ? "yes" : "no", prop.warpSize,
                      device_vram_mib);
#elif defined(GGML_USE_MUSA)
        // FIXME: Ensure compatibility with varying warp sizes across different MUSA archs.
        info.devices[id].warp_size = 32;
        info.devices[id].smpbo = prop.sharedMemPerBlockOptin;
        info.devices[id].cc = GGML_CUDA_CC_OFFSET_MTHREADS + prop.major * 0x100;
        info.devices[id].cc += prop.minor * 0x10;
        GGML_LOG_INFO("  Device %d: %s, compute capability %d.%d, VMM: %s, VRAM: %zu MiB\n",
                      id, prop.name, prop.major, prop.minor, device_vmm ? "yes" : "no",
                      device_vram_mib);
#else
        info.devices[id].smpbo = prop.sharedMemPerBlockOptin;
        info.devices[id].cc = 100*prop.major + 10*prop.minor;
        GGML_LOG_INFO("  Device %d: %s, compute capability %d.%d, VMM: %s, VRAM: %zu MiB\n",
                      id, prop.name, prop.major, prop.minor, device_vmm ? "yes" : "no",
                      device_vram_mib);
        std::string device_name(prop.name);
        if (device_name == "NVIDIA GeForce MX450") {
            turing_devices_without_mma.push_back({ id, device_name });
        } else if (device_name == "NVIDIA GeForce MX550") {
            turing_devices_without_mma.push_back({ id, device_name });
        } else if (device_name.substr(0, 21) == "NVIDIA GeForce GTX 16") {
            turing_devices_without_mma.push_back({ id, device_name });
        }

        // Temporary performance fix:
        // Setting device scheduling strategy for iGPUs with cc121 to "spinning" to avoid delays in cuda synchronize calls.
        // TODO: Check for future drivers the default scheduling strategy and
        // remove this call again when cudaDeviceScheduleSpin is default.
        if (prop.major == 12 && prop.minor == 1) {
            CUDA_CHECK(cudaSetDevice(physical_id));
            CUDA_CHECK(cudaSetDeviceFlags(cudaDeviceScheduleSpin));
        }

#endif  // defined(GGML_USE_HIP)
    }

    if (ggml_cuda_highest_compiled_arch(GGML_CUDA_CC_TURING) >= GGML_CUDA_CC_TURING && !turing_devices_without_mma.empty()) {
        GGML_LOG_INFO("The following devices will have suboptimal performance due to a lack of tensor cores:\n");
        for (size_t device_pos = 0; device_pos < turing_devices_without_mma.size(); device_pos++) {
            GGML_LOG_INFO(
                "  Device %d: %s\n", turing_devices_without_mma[device_pos].first, turing_devices_without_mma[device_pos].second.c_str());
        }
        GGML_LOG_INFO(
            "Consider compiling with CMAKE_CUDA_ARCHITECTURES=61-virtual;80-virtual and DGGML_CUDA_FORCE_MMQ to force the use of the Pascal code for Turing.\n");
    }

    for (int id = 0; id < info.device_count; ++id) {
        info.default_tensor_split[id] /= total_vram;
    }

    // configure logging to stdout
    // CUBLAS_CHECK(cublasLoggerConfigure(1, 1, 0, nullptr));

    if (getenv("GGML_CUDA_P2P") != nullptr) {
        for (int id = 0; id < info.physical_device_count; ++id) {
            CUDA_CHECK(cudaSetDevice(id));
            for (int id_other = 0; id_other < info.physical_device_count; ++id_other) {
                if (id == id_other) {
                    continue;
                }
                int can_access_peer;
                CUDA_CHECK(cudaDeviceCanAccessPeer(&can_access_peer, id, id_other));
                if (can_access_peer) {
                    CUDA_CHECK(cudaDeviceEnablePeerAccess(id_other, 0));
                }
            }
        }
    }

    return info;
}

const ggml_cuda_device_info & ggml_cuda_info() {
    static ggml_cuda_device_info info = ggml_cuda_init();
    return info;
}

// #define DEBUG_CUDA_MALLOC

// buffer pool for cuda (legacy)
struct ggml_cuda_pool_leg : public ggml_cuda_pool {
    static const int MAX_BUFFERS = 256;

    int device;
    struct ggml_cuda_buffer {
        void * ptr = nullptr;
        size_t size = 0;
    };

    ggml_cuda_buffer buffer_pool[MAX_BUFFERS] = {};
    size_t pool_size = 0;

    explicit ggml_cuda_pool_leg(int device) :
        device(device) {
    }

    ~ggml_cuda_pool_leg() {
        clear_pool();
        GGML_ASSERT(pool_size == 0);
    }

    void clear_pool() {
        ggml_cuda_set_device(device);
        for (int i = 0; i < MAX_BUFFERS; ++i) {
            ggml_cuda_buffer & b = buffer_pool[i];
            if (b.ptr != nullptr) {
                CUDA_CHECK(cudaFree(b.ptr));
                pool_size -= b.size;
                b.ptr  = nullptr;
                b.size = 0;
            }
        }
    }

    void * alloc(size_t size, size_t * actual_size) override {
#ifdef DEBUG_CUDA_MALLOC
        int nnz = 0;
        size_t max_size = 0;
#endif
        size_t best_diff = 1ull << 36;
        int ibest = -1;
        for (int i = 0; i < MAX_BUFFERS; ++i) {
            ggml_cuda_buffer& b = buffer_pool[i];
            if (b.ptr != nullptr) {
#ifdef DEBUG_CUDA_MALLOC
                ++nnz;
                if (b.size > max_size) max_size = b.size;
#endif
                if (b.size >= size) {
                    size_t diff = b.size - size;
                    if (diff < best_diff) {
                        best_diff = diff;
                        ibest = i;
                        if (!best_diff) {
                            void * ptr = b.ptr;
                            *actual_size = b.size;
                            b.ptr = nullptr;
                            b.size = 0;
                            return ptr;
                        }
                    }
                }
            }
        }
        if (ibest >= 0) {
            ggml_cuda_buffer& b = buffer_pool[ibest];
            void * ptr = b.ptr;
            *actual_size = b.size;
            b.ptr = nullptr;
            b.size = 0;
            return ptr;
        }
        void * ptr;
        size_t look_ahead_size = (size_t) (1.05 * size);
        look_ahead_size = 256 * ((look_ahead_size + 255)/256);
        ggml_cuda_set_device(device);
        cudaError_t err = ggml_cuda_device_malloc(&ptr, look_ahead_size, device);
        if (err == cudaErrorMemoryAllocation) {
            (void)cudaGetLastError();
            const size_t cached_bytes = pool_size;
            GGML_LOG_DEBUG(GGML_CUDA_NAME " pool[%d]: alloc of %.2f MiB failed, flushing %.2f MiB of cached buffers and retrying\n",
                           device, look_ahead_size/1024.0/1024.0, cached_bytes/1024.0/1024.0);
            CUDA_CHECK(cudaDeviceSynchronize());
            clear_pool();
            err = ggml_cuda_device_malloc(&ptr, look_ahead_size, device);
            if (err == cudaSuccess) {
                GGML_LOG_DEBUG(GGML_CUDA_NAME " pool[%d]: retry succeeded\n", device);
            }
        }
        CUDA_CHECK(err);
        *actual_size = look_ahead_size;
        pool_size += look_ahead_size;
#ifdef DEBUG_CUDA_MALLOC
        GGML_LOG_INFO("%s[%d]: %d buffers, max_size = %u MB, pool_size = %u MB, requested %u MB\n", __func__, device, nnz,
                           (uint32_t)(max_size / 1024 / 1024), (uint32_t)(pool_size / 1024 / 1024), (uint32_t)(size / 1024 / 1024));
#endif
        return ptr;
    }

    void free(void * ptr, size_t size) override {
        for (int i = 0; i < MAX_BUFFERS; ++i) {
            ggml_cuda_buffer& b = buffer_pool[i];
            if (b.ptr == nullptr) {
                b.ptr = ptr;
                b.size = size;
                return;
            }
        }
        GGML_LOG_DEBUG(GGML_CUDA_NAME " buffer pool full, increase MAX_CUDA_BUFFERS\n");
        ggml_cuda_set_device(device);
        CUDA_CHECK(cudaFree(ptr));
        pool_size -= size;
    }
};

// pool with virtual memory
#if defined(GGML_USE_VMM)
struct ggml_cuda_pool_vmm : public ggml_cuda_pool {
    static const size_t CUDA_POOL_VMM_MAX_SIZE = 1ull << 35; // 32 GB

    int device;
    int physical_device;
    CUdeviceptr pool_addr = 0;
    size_t pool_used = 0;
    size_t pool_size = 0;
    size_t granularity;
#if defined(GGML_USE_HIP)
    std::vector<std::pair<CUdeviceptr, size_t>> mappings;
#endif

    explicit ggml_cuda_pool_vmm(int device) :
        device(device),
        physical_device(ggml_cuda_get_physical_device(device)),
        granularity(ggml_cuda_info().devices[device].vmm_granularity) {
    }

    ~ggml_cuda_pool_vmm() {
        if (pool_addr != 0) {
#if defined(GGML_USE_HIP)
            // Workaround for https://github.com/ROCm/ROCR-Runtime/issues/285
            for (std::pair<CUdeviceptr, size_t> & mapping : mappings) {
                CU_CHECK(cuMemUnmap(mapping.first, mapping.second));
            }
#else
            CU_CHECK(cuMemUnmap(pool_addr, pool_size));
#endif
            CU_CHECK(cuMemAddressFree(pool_addr, CUDA_POOL_VMM_MAX_SIZE));
        }
    }

    void * alloc(size_t size, size_t * actual_size) override {
        // round up the allocation size to the alignment to ensure that all allocations are aligned for all data types
        const size_t alignment = 128;
        size = alignment * ((size + alignment - 1) / alignment);

        size_t avail = pool_size - pool_used;

        if (size > avail) {
            // round up to the next multiple of the granularity
            size_t reserve_size = size - avail;
            reserve_size = granularity * ((reserve_size + granularity - 1) / granularity);

            GGML_ASSERT(pool_size + reserve_size <= CUDA_POOL_VMM_MAX_SIZE);

            // allocate more physical memory
            CUmemAllocationProp prop = {};
            prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
            prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
            prop.location.id = physical_device;
            CUmemGenericAllocationHandle handle;
            CU_CHECK(cuMemCreate(&handle, reserve_size, &prop, 0));

            // reserve virtual address space (if not already reserved)
            if (pool_addr == 0) {
                CU_CHECK(cuMemAddressReserve(&pool_addr, CUDA_POOL_VMM_MAX_SIZE, 0, 0, 0));
            }

            // map at the end of the pool
            CUdeviceptr start_ptr = (CUdeviceptr)((char *)(pool_addr) + pool_size);
            CU_CHECK(cuMemMap(start_ptr, reserve_size, 0, handle, 0));
#if defined(GGML_USE_HIP)
            mappings.push_back({start_ptr, reserve_size});
#endif

            // the memory allocation handle is no longer needed after mapping
            CU_CHECK(cuMemRelease(handle));

            // VMM Bug fix for P2P access if GGML_CUDA_P2P is set, or if NCCL build
            bool use_peer_access = getenv("GGML_CUDA_P2P") != nullptr;
#if defined(GGML_USE_NCCL)
            use_peer_access = true;
#endif // defined(GGML_USE_NCCL)

            if (use_peer_access) {
                // NCCL implicitly enables peer access (cudaDeviceEnablePeerAccess), and
                // GGML_CUDA_P2P enables it explicitly. Unlike cudaMalloc buffers, VMM
                // allocations do not become peer-accessible from that alone, so access
                // must be granted explicitly here. With virtual devices, grant access
                // on the backing *physical* devices (deduplicated, since several
                // virtual devices can map to the same physical GPU).
                std::vector<CUmemAccessDesc> access_descs;
                bool physical_seen[GGML_CUDA_MAX_DEVICES] = {};
                const int device_count = ggml_cuda_info().device_count;
                for (int id = 0; id < device_count; ++id) {
                    const int id_physical = ggml_cuda_get_physical_device(id);
                    if (id_physical != physical_device) {
                        int can_access_peer = 0;
                        CUDA_CHECK(cudaDeviceCanAccessPeer(&can_access_peer, id_physical, physical_device));
                        if (!can_access_peer) {
                            continue;
                        }
                    }
                    if (physical_seen[id_physical]) {
                        continue;
                    }
                    physical_seen[id_physical] = true;
                    CUmemAccessDesc access = {};
                    access.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
                    access.location.id = id_physical;
                    access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
                    access_descs.push_back(access);
                }
                CU_CHECK(cuMemSetAccess(start_ptr, reserve_size, access_descs.data(), access_descs.size()));
            } else {
                // set access for non P2P
                CUmemAccessDesc access = {};
                access.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
                access.location.id = physical_device;
                access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
                CU_CHECK(cuMemSetAccess(start_ptr, reserve_size, &access, 1));
            }

            // add to the pool
            pool_size += reserve_size;

            //printf("cuda pool[%d]: size increased to %llu MB (reserved %llu MB)\n",
            //       device, (unsigned long long) (pool_size/1024/1024),
            //       (unsigned long long) (reserve_size/1024/1024));
        }

        GGML_ASSERT(pool_addr != 0);

        void * ptr = (void *) ((CUdeviceptr)((char *)(pool_addr) + pool_used));
        *actual_size = size;
        pool_used += size;

#ifdef DEBUG_CUDA_MALLOC
        printf("cuda pool[%d]: allocated %llu bytes at %llx\n", device, (unsigned long long) size, ptr);
#endif

        return ptr;
    }

    void free(void * ptr, size_t size) override {
#ifdef DEBUG_CUDA_MALLOC
        printf("cuda pool[%d]: freed %llu bytes at %llx\n", device, (unsigned long long) size, ptr);
#endif

        pool_used -= size;

        // all deallocations must be in reverse order of the allocations
        GGML_ASSERT(ptr == (void *) ((char *)(pool_addr) + pool_used));
    }
};
#endif // defined(GGML_USE_VMM)

std::unique_ptr<ggml_cuda_pool> ggml_backend_cuda_context::new_pool_for_device(int                  device,
                                                                               [[maybe_unused]] int stream_no) {
#if defined(GGML_USE_VMM)
    if (ggml_cuda_info().devices[device].vmm) {
        return std::unique_ptr<ggml_cuda_pool>(new ggml_cuda_pool_vmm(device));
    }
#endif // defined(GGML_USE_VMM)
    return std::unique_ptr<ggml_cuda_pool>(new ggml_cuda_pool_leg(device));
}


// Q122 Large-PP: return only already-free legacy pool blocks to VRAM.
// Active allocations are not present in buffer_pool and are therefore untouched.
// Captured graphs are cleared first because they may retain pointers to pool blocks.
static size_t ggml_backend_cuda_trim_free_pool(ggml_backend_t backend) {
    if (!backend || !backend->context) {
        return 0;
    }
#if defined(GGML_USE_VMM)
    // This experimental trim is intentionally legacy-pool only. Flash Next HIP is
    // built with GGML_HIP_NO_VMM, so reaching this branch means "do nothing".
    GGML_UNUSED(backend);
    return 0;
#else
    auto * ctx = static_cast<ggml_backend_cuda_context *>(backend->context);
    int previous_device = ctx->device;
    CUDA_CHECK(cudaGetDevice(&previous_device));

    ggml_cuda_set_device(ctx->device);
    CUDA_CHECK(cudaDeviceSynchronize());
#ifdef USE_CUDA_GRAPH
    ctx->cuda_graphs.clear();
    ctx->last_graph_eviction_sweep = 0;
#endif
    ctx->concurrent_stream_context.reset();

    size_t freed = 0;
    for (int device = 0; device < GGML_CUDA_MAX_DEVICES; ++device) {
        bool have_pool = false;
        for (int stream_no = 0; stream_no < GGML_CUDA_MAX_STREAMS; ++stream_no) {
            if (ctx->pools[device][stream_no]) {
                have_pool = true;
                break;
            }
        }
        if (!have_pool) {
            continue;
        }
        ggml_cuda_set_device(device);
        CUDA_CHECK(cudaDeviceSynchronize());
        for (int stream_no = 0; stream_no < GGML_CUDA_MAX_STREAMS; ++stream_no) {
            auto & pool = ctx->pools[device][stream_no];
            if (!pool) {
                continue;
            }
            auto * legacy = static_cast<ggml_cuda_pool_leg *>(pool.get());
            for (const auto & b : legacy->buffer_pool) {
                if (b.ptr != nullptr) {
                    freed += b.size;
                }
            }
            legacy->clear_pool();
        }
    }
    ggml_cuda_set_device(previous_device);
    return freed;
#endif
}

// destroying a cuBLAS handle while a graph is being captured in a different thread can result in a CUDA error
// this lock is used to ensure that no cuBLAS handle is destroyed while a graph is being captured

static std::mutex ggml_cuda_lock;
static std::condition_variable ggml_cuda_lock_cv;
static std::atomic<int> ggml_cuda_lock_counter;

ggml_backend_cuda_context::~ggml_backend_cuda_context() {
    std::unique_lock<std::mutex> lock(ggml_cuda_lock);
    ggml_cuda_lock_cv.wait(lock, []{ return ggml_cuda_lock_counter.load(std::memory_order_relaxed) == 0; });

    if (copy_event != nullptr) {
        CUDA_CHECK(cudaEventDestroy(copy_event));
    }
    for (int i = 0; i < GGML_CUDA_MAX_DEVICES; ++i) {
        for (int j = 0; j < GGML_CUDA_MAX_STREAMS; ++j) {
            if (streams[i][j] != nullptr) {
                CUDA_CHECK(cudaStreamDestroy(streams[i][j]));
            }
            if (cublas_handles[i][j] != nullptr) {
                CUBLAS_CHECK(cublasDestroy(cublas_handles[i][j]));
            }
            if (cublas_workspaces[i][j] != nullptr) {
                CUDA_CHECK(cudaFree(cublas_workspaces[i][j]));
            }
        }
    }
}


// cuda buffer

struct ggml_backend_cuda_buffer_context {
    int device;
    void * dev_ptr = nullptr;
    std::string name;

    ggml_backend_cuda_buffer_context(int device, void * dev_ptr) :
        device(device), dev_ptr(dev_ptr),
        name(GGML_CUDA_NAME + std::to_string(device)) {
    }

    ~ggml_backend_cuda_buffer_context() {
        CUDA_CHECK(cudaFree(dev_ptr));
    }
};

static void ggml_backend_cuda_buffer_free_buffer(ggml_backend_buffer_t buffer) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *)buffer->context;
    delete ctx;
}

static bool ggml_backend_buffer_is_cuda(ggml_backend_buffer_t buffer) {
    return buffer->iface.free_buffer == ggml_backend_cuda_buffer_free_buffer;
}

static void * ggml_backend_cuda_buffer_get_base(ggml_backend_buffer_t buffer) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *)buffer->context;
    return ctx->dev_ptr;
}

static enum ggml_status ggml_backend_cuda_buffer_init_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *)buffer->context;

    if (tensor->view_src != NULL) {
        assert(tensor->view_src->buffer->buft == buffer->buft);
        return GGML_STATUS_SUCCESS;
    }

    if (ggml_is_quantized(tensor->type) && tensor->view_src == nullptr && ggml_backend_buffer_get_usage(buffer) != GGML_BACKEND_BUFFER_USAGE_COMPUTE) {
        // initialize padding to 0 to avoid possible NaN values
        const size_t original_size = ggml_nbytes(tensor);
        const size_t padded_size = ggml_backend_buft_get_alloc_size(buffer->buft, tensor);

        if (padded_size > original_size) {
            ggml_cuda_set_device(ctx->device);
            CUDA_CHECK(cudaMemset((char *)tensor->data + original_size, 0, padded_size - original_size));
        }
    }
    return GGML_STATUS_SUCCESS;
}

static void ggml_backend_cuda_buffer_memset_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor, uint8_t value, size_t offset, size_t size) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *) buffer->context;

    ggml_cuda_set_device(ctx->device);
    CUDA_CHECK(cudaMemsetAsync((char *) tensor->data + offset, value, size, cudaStreamPerThread));
    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
}

static void ggml_backend_cuda_buffer_set_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *) buffer->context;

    ggml_cuda_set_device(ctx->device);
#if defined(GGML_USE_HIP)
    // ROCm multi-GPU recurrent-state restore can fault inside hipMemcpyAsync when a
    // checkpoint is replayed to tensors split across devices. Keep the normal async
    // path by default, but allow affected runtimes to force a blocking H2D copy.
    // This interface is the synchronous tensor-set path used by host checkpoint restore,
    // so the switch does not touch the hot graph/decode transfer path.
    static const bool hip_blocking_tensor_set = [] {
        const char * v = std::getenv("GGML_HIP_BLOCKING_TENSOR_SET");
        return v && std::strcmp(v, "1") == 0;
    }();
    if (hip_blocking_tensor_set) {
        CUDA_CHECK(cudaMemcpy((char *) tensor->data + offset, data, size, cudaMemcpyHostToDevice));
        return;
    }
#endif
    CUDA_CHECK(cudaMemcpyAsync((char *) tensor->data + offset, data, size, cudaMemcpyHostToDevice, cudaStreamPerThread));
    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
}

static void ggml_backend_cuda_buffer_get_tensor(ggml_backend_buffer_t buffer, const ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *) buffer->context;

    ggml_cuda_set_device(ctx->device);
    CUDA_CHECK(cudaMemcpyAsync(data, (const char *) tensor->data + offset, size, cudaMemcpyDeviceToHost, cudaStreamPerThread));
    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
}

static void ggml_backend_cuda_buffer_set_tensor_2d(ggml_backend_buffer_t buffer, struct ggml_tensor * tensor, const void * data,
        size_t offset, size_t size, size_t n_copies, size_t stride_tensor, size_t stride_data) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *) buffer->context;

    ggml_cuda_set_device(ctx->device);
    CUDA_CHECK(cudaMemcpy2DAsync(
        (char *) tensor->data + offset, stride_tensor, data, stride_data, size, n_copies, cudaMemcpyHostToDevice, cudaStreamPerThread));
    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
}

static void ggml_backend_cuda_buffer_get_tensor_2d(ggml_backend_buffer_t buffer, const struct ggml_tensor * tensor, void * data,
        size_t offset, size_t size, size_t n_copies, size_t stride_tensor, size_t stride_data) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *)buffer->context;

    ggml_cuda_set_device(ctx->device);
    CUDA_CHECK(cudaMemcpy2DAsync(
        data, stride_data, (const char *) tensor->data + offset, stride_tensor, size, n_copies, cudaMemcpyDeviceToHost, cudaStreamPerThread));
    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
}

static bool ggml_backend_cuda_buffer_cpy_tensor(ggml_backend_buffer_t buffer, const ggml_tensor * src, ggml_tensor * dst) {
    if (ggml_backend_buffer_is_cuda(src->buffer)) {
        ggml_backend_cuda_buffer_context * src_ctx = (ggml_backend_cuda_buffer_context *)src->buffer->context;
        ggml_backend_cuda_buffer_context * dst_ctx = (ggml_backend_cuda_buffer_context *)dst->buffer->context;
        // compare the backing physical devices: distinct virtual devices may share one physical GPU,
        // in which case a same-device copy (not a peer copy) is required
        const int src_physical = ggml_cuda_get_physical_device(src_ctx->device);
        const int dst_physical = ggml_cuda_get_physical_device(dst_ctx->device);
        if (src_physical == dst_physical) {
            CUDA_CHECK(cudaMemcpyAsync(dst->data, src->data, ggml_nbytes(src), cudaMemcpyDeviceToDevice, cudaStreamPerThread));
        } else {
#ifdef GGML_CUDA_NO_PEER_COPY
            return false;
#else
            CUDA_CHECK(cudaMemcpyPeerAsync(dst->data, dst_physical, src->data, src_physical, ggml_nbytes(src), cudaStreamPerThread));
#endif
        }
        CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
        return true;
    }
    return false;

    GGML_UNUSED(buffer);
}

static void ggml_backend_cuda_buffer_clear(ggml_backend_buffer_t buffer, uint8_t value) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *)buffer->context;

    ggml_cuda_set_device(ctx->device);
    CUDA_CHECK(cudaMemsetAsync(ctx->dev_ptr, value, buffer->size, cudaStreamPerThread));
    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
}

static const ggml_backend_buffer_i ggml_backend_cuda_buffer_interface = {
    /* .free_buffer     = */ ggml_backend_cuda_buffer_free_buffer,
    /* .get_base        = */ ggml_backend_cuda_buffer_get_base,
    /* .init_tensor     = */ ggml_backend_cuda_buffer_init_tensor,
    /* .memset_tensor   = */ ggml_backend_cuda_buffer_memset_tensor,
    /* .set_tensor      = */ ggml_backend_cuda_buffer_set_tensor,
    /* .get_tensor      = */ ggml_backend_cuda_buffer_get_tensor,
    /* .set_tensor_2d   = */ ggml_backend_cuda_buffer_set_tensor_2d,
    /* .get_tensor_2d   = */ ggml_backend_cuda_buffer_get_tensor_2d,
    /* .cpy_tensor      = */ ggml_backend_cuda_buffer_cpy_tensor,
    /* .clear           = */ ggml_backend_cuda_buffer_clear,
    /* .reset           = */ NULL,
};


#if defined(GGML_USE_HIP)
struct ggml_backend_cuda_vmm_extent {
    size_t off = 0;
    size_t size = 0;
    hipMemGenericAllocationHandle_t handle{};
};

struct ggml_backend_cuda_vmm_range {
    size_t off = 0;
    size_t size = 0;
};

struct ggml_backend_cuda_vmm_buffer_context {
    int device = 0;
    void * dev_ptr = nullptr;
    size_t reserve_size = 0;
    size_t logical_size = 0;
    size_t granularity = 0;
    uint32_t logical_rows = 0;
    uint32_t initial_rows = 0;
    std::vector<uint8_t> page_mapped;
    std::vector<ggml_backend_cuda_vmm_extent> extents;
    std::vector<ggml_backend_cuda_vmm_range> initial_ranges;
    std::mutex mutex;

    bool map_range(size_t off, size_t len) {
        if (len == 0) return true;
        if (off >= logical_size || len > logical_size - off) {
            GGML_LOG_ERROR("Q122 DYNKV VMM: invalid map range off=%zu len=%zu logical=%zu\n", off, len, logical_size);
            return false;
        }
        const size_t p0 = off / granularity;
        const size_t p1 = (off + len + granularity - 1) / granularity;
        std::lock_guard<std::mutex> lock(mutex);
        ggml_cuda_set_device(device);

        hipMemAllocationProp prop{};
        prop.type = hipMemAllocationTypePinned;
        prop.requestedHandleType = hipMemHandleTypeNone;
        prop.location.type = hipMemLocationTypeDevice;
        prop.location.id = ggml_cuda_get_physical_device(device);

        hipMemAccessDesc acc{};
        acc.location.type = hipMemLocationTypeDevice;
        acc.location.id = ggml_cuda_get_physical_device(device);
        acc.flags = hipMemAccessFlagsProtReadWrite;

        size_t i = p0;
        while (i < p1) {
            while (i < p1 && page_mapped[i]) ++i;
            if (i >= p1) break;
            const size_t run0 = i;
            while (i < p1 && !page_mapped[i]) ++i;
            const size_t run1 = i;
            const size_t run_off = run0 * granularity;
            const size_t run_size = (run1 - run0) * granularity;
            // Before sparse KV commits new physical VRAM, repay elastic expert
            // chunks until the configured low-water reserve can survive this
            // exact allocation. This is the real KV<->expert see-saw.
            // Let both elastic expert implementations make room before the
            // sparse KV page is committed. Q122 R1 uses slice borrowing; HotSeat
            // V2 uses whole per-layer expert banks so its fast V2 path stays intact.
            if (!ggml_backend_cuda_hotseat_v2_reserve_bytes(run_size)) {
                GGML_LOG_ERROR("HOTSEAT V2 DYNKV: cannot reserve %.2f MiB while preserving VRAM watermark\n",
                               run_size/1048576.0);
                return false;
            }
            if (!ggml_backend_cuda_q122_dynborrow_reserve_bytes(run_size)) {
                GGML_LOG_ERROR("Q122 DYNKV VMM: cannot reserve %.2f MiB while preserving VRAM watermark\n",
                               run_size/1048576.0);
                return false;
            }
            hipMemGenericAllocationHandle_t handle{};
            hipError_t err = hipMemCreate(&handle, run_size, &prop, 0);
            if (err != hipSuccess) {
                GGML_LOG_ERROR("Q122 DYNKV VMM: hipMemCreate %.2f MiB failed: %s\n", run_size/1048576.0, hipGetErrorString(err));
                return false;
            }
            err = hipMemMap((char *) dev_ptr + run_off, run_size, 0, handle, 0);
            if (err != hipSuccess) {
                hipMemRelease(handle);
                GGML_LOG_ERROR("Q122 DYNKV VMM: hipMemMap failed: %s\n", hipGetErrorString(err));
                return false;
            }
            err = hipMemSetAccess((char *) dev_ptr + run_off, run_size, &acc, 1);
            if (err != hipSuccess) {
                hipMemUnmap((char *) dev_ptr + run_off, run_size);
                hipMemRelease(handle);
                GGML_LOG_ERROR("Q122 DYNKV VMM: hipMemSetAccess failed: %s\n", hipGetErrorString(err));
                return false;
            }
            for (size_t p = run0; p < run1; ++p) page_mapped[p] = 1;
            extents.push_back({run_off, run_size, handle});
        }
        return true;
    }

    bool reset_to_initial(uint8_t value) {
        ggml_cuda_set_device(device);
        CUDA_CHECK(cudaDeviceSynchronize());

        size_t before_pages = 0;
        size_t before_extents = 0;
        {
            std::lock_guard<std::mutex> lock(mutex);
            for (uint8_t v : page_mapped) before_pages += v ? 1 : 0;
            before_extents = extents.size();
            for (auto it = extents.rbegin(); it != extents.rend(); ++it) {
                const hipError_t u = hipMemUnmap((char *) dev_ptr + it->off, it->size);
                if (u != hipSuccess) {
                    GGML_LOG_ERROR("Q122 DYNKV VMM: reset unmap failed off=%zu size=%zu: %s\n",
                                   it->off, it->size, hipGetErrorString(u));
                    return false;
                }
                const hipError_t r = hipMemRelease(it->handle);
                if (r != hipSuccess) {
                    GGML_LOG_ERROR("Q122 DYNKV VMM: reset release failed: %s\n", hipGetErrorString(r));
                    return false;
                }
            }
            extents.clear();
            std::fill(page_mapped.begin(), page_mapped.end(), uint8_t(0));
        }

        // Recreate only the immutable startup footprint. This includes full-size
        // metadata tensors and the initial KV prefix for every K/V stream.
        for (const auto & r : initial_ranges) {
            if (!map_range(r.off, r.size)) return false;
        }

        size_t after_pages = 0;
        size_t after_extents = 0;
        {
            std::lock_guard<std::mutex> lock(mutex);
            for (uint8_t v : page_mapped) after_pages += v ? 1 : 0;
            after_extents = extents.size();
            for (const auto & e : extents) {
                CUDA_CHECK(cudaMemsetAsync((char *) dev_ptr + e.off, value, e.size, cudaStreamPerThread));
            }
        }
        CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
        std::fprintf(stderr,
            "Q122_DYNKV_SHRINK_STDERR before=%.2fMiB after=%.2fMiB extents=%zu->%zu initial_rows=%u ranges=%zu\n",
            before_pages*granularity/1048576.0, after_pages*granularity/1048576.0,
            before_extents, after_extents, initial_rows, initial_ranges.size());
        std::fflush(stderr);
        return true;
    }

    ~ggml_backend_cuda_vmm_buffer_context() {
        ggml_cuda_set_device(device);
        for (auto it = extents.rbegin(); it != extents.rend(); ++it) {
            (void) hipMemUnmap((char *) dev_ptr + it->off, it->size);
            (void) hipMemRelease(it->handle);
        }
        if (dev_ptr) (void) hipMemAddressFree(dev_ptr, reserve_size);
    }
};

static void ggml_backend_cuda_vmm_buffer_free_buffer(ggml_backend_buffer_t buffer) {
    delete (ggml_backend_cuda_vmm_buffer_context *) buffer->context;
}

static void * ggml_backend_cuda_vmm_buffer_get_base(ggml_backend_buffer_t buffer) {
    return ((ggml_backend_cuda_vmm_buffer_context *) buffer->context)->dev_ptr;
}

static bool ggml_backend_cuda_vmm_map_tensor_rows(ggml_backend_buffer_t buffer, ggml_tensor * tensor, uint32_t rows) {
    auto * ctx = (ggml_backend_cuda_vmm_buffer_context *) buffer->context;
    if (tensor->view_src != nullptr) return true;
    const size_t tensor_off = (size_t) ((char *) tensor->data - (char *) ctx->dev_ptr);

    if ((uint64_t) tensor->ne[1] != ctx->logical_rows) {
        const size_t full = ggml_backend_buft_get_alloc_size(buffer->buft, tensor);
        return ctx->map_range(tensor_off, full);
    }

    rows = std::min<uint32_t>(rows, ctx->logical_rows);
    const size_t prefix = rows == ctx->logical_rows
        ? ggml_backend_buft_get_alloc_size(buffer->buft, tensor)
        : size_t(rows) * tensor->nb[1];

    const uint64_t n_streams = std::max<int64_t>(1, tensor->ne[2]) * std::max<int64_t>(1, tensor->ne[3]);
    for (uint64_t sidx = 0; sidx < n_streams; ++sidx) {
        const size_t stream_off = tensor_off + size_t(sidx) * tensor->nb[2];
        if (!ctx->map_range(stream_off, prefix)) return false;
    }
    return true;
}

static enum ggml_status ggml_backend_cuda_vmm_buffer_init_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor) {
    auto * ctx = (ggml_backend_cuda_vmm_buffer_context *) buffer->context;
    if (tensor->view_src != nullptr) {
        assert(tensor->view_src->buffer->buft == buffer->buft);
        return GGML_STATUS_SUCCESS;
    }

    const size_t tensor_off = (size_t) ((char *) tensor->data - (char *) ctx->dev_ptr);
    if ((uint64_t) tensor->ne[1] != ctx->logical_rows) {
        const size_t full = ggml_backend_buft_get_alloc_size(buffer->buft, tensor);
        ctx->initial_ranges.push_back({tensor_off, full});
    } else {
        const uint32_t rows = std::min(ctx->initial_rows, ctx->logical_rows);
        const size_t prefix = rows == ctx->logical_rows
            ? ggml_backend_buft_get_alloc_size(buffer->buft, tensor)
            : size_t(rows) * tensor->nb[1];
        const uint64_t n_streams = std::max<int64_t>(1, tensor->ne[2]) * std::max<int64_t>(1, tensor->ne[3]);
        for (uint64_t sidx = 0; sidx < n_streams; ++sidx) {
            ctx->initial_ranges.push_back({tensor_off + size_t(sidx) * tensor->nb[2], prefix});
        }
    }

    if (!ggml_backend_cuda_vmm_map_tensor_rows(buffer, tensor, ctx->initial_rows)) {
        return GGML_STATUS_FAILED;
    }

    // DSV4 compressed caches use the final logical row as a masked dummy-write
    // target to keep compression graphs shape-stable before a real block closes.
    // Sparse VMM normally maps only the prefix, so keep that tail row mapped too.
    // This is opt-in because ordinary KV caches do not need the extra tail page.
    const char * tail_v = std::getenv("Q122_DSV4_VMM_TAIL_ROW");
    if (tail_v && std::strcmp(tail_v, "1") == 0 &&
        (uint64_t) tensor->ne[1] == ctx->logical_rows && ctx->initial_rows < ctx->logical_rows) {
        const size_t row_bytes = tensor->nb[1];
        const uint64_t n_streams = std::max<int64_t>(1, tensor->ne[2]) * std::max<int64_t>(1, tensor->ne[3]);
        for (uint64_t sidx = 0; sidx < n_streams; ++sidx) {
            const size_t tail_off = tensor_off + size_t(sidx) * tensor->nb[2] + size_t(ctx->logical_rows - 1) * row_bytes;
            ctx->initial_ranges.push_back({tail_off, row_bytes});
            if (!ctx->map_range(tail_off, row_bytes)) {
                return GGML_STATUS_FAILED;
            }
        }
    }

    return GGML_STATUS_SUCCESS;
}

static bool ggml_backend_cuda_vmm_map_bytes(ggml_backend_buffer_t buffer, const ggml_tensor * tensor, size_t off, size_t size) {
    auto * ctx = (ggml_backend_cuda_vmm_buffer_context *) buffer->context;
    const size_t tensor_off = (size_t) ((const char *) tensor->data - (const char *) ctx->dev_ptr);
    return ctx->map_range(tensor_off + off, size);
}

static void ggml_backend_cuda_vmm_buffer_memset_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor, uint8_t value, size_t offset, size_t size) {
    auto * ctx = (ggml_backend_cuda_vmm_buffer_context *) buffer->context;
    GGML_ASSERT(ggml_backend_cuda_vmm_map_bytes(buffer, tensor, offset, size));
    ggml_cuda_set_device(ctx->device);
    CUDA_CHECK(cudaMemsetAsync((char *) tensor->data + offset, value, size, cudaStreamPerThread));
    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
}

static void ggml_backend_cuda_vmm_buffer_set_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    auto * ctx = (ggml_backend_cuda_vmm_buffer_context *) buffer->context;
    GGML_ASSERT(ggml_backend_cuda_vmm_map_bytes(buffer, tensor, offset, size));
    ggml_cuda_set_device(ctx->device);
    CUDA_CHECK(cudaMemcpyAsync((char *) tensor->data + offset, data, size, cudaMemcpyHostToDevice, cudaStreamPerThread));
    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
}

static void ggml_backend_cuda_vmm_buffer_get_tensor(ggml_backend_buffer_t buffer, const ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    auto * ctx = (ggml_backend_cuda_vmm_buffer_context *) buffer->context;
    GGML_ASSERT(ggml_backend_cuda_vmm_map_bytes(buffer, tensor, offset, size));
    ggml_cuda_set_device(ctx->device);
    CUDA_CHECK(cudaMemcpyAsync(data, (const char *) tensor->data + offset, size, cudaMemcpyDeviceToHost, cudaStreamPerThread));
    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
}

static void ggml_backend_cuda_vmm_buffer_set_tensor_2d(ggml_backend_buffer_t buffer, ggml_tensor * tensor, const void * data,
        size_t offset, size_t size, size_t n_copies, size_t stride_tensor, size_t stride_data) {
    auto * ctx = (ggml_backend_cuda_vmm_buffer_context *) buffer->context;
    if (n_copies) GGML_ASSERT(ggml_backend_cuda_vmm_map_bytes(buffer, tensor, offset, (n_copies - 1)*stride_tensor + size));
    ggml_cuda_set_device(ctx->device);
    CUDA_CHECK(cudaMemcpy2DAsync((char *) tensor->data + offset, stride_tensor, data, stride_data, size, n_copies, cudaMemcpyHostToDevice, cudaStreamPerThread));
    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
}

static void ggml_backend_cuda_vmm_buffer_get_tensor_2d(ggml_backend_buffer_t buffer, const ggml_tensor * tensor, void * data,
        size_t offset, size_t size, size_t n_copies, size_t stride_tensor, size_t stride_data) {
    auto * ctx = (ggml_backend_cuda_vmm_buffer_context *) buffer->context;
    if (n_copies) GGML_ASSERT(ggml_backend_cuda_vmm_map_bytes(buffer, tensor, offset, (n_copies - 1)*stride_tensor + size));
    ggml_cuda_set_device(ctx->device);
    CUDA_CHECK(cudaMemcpy2DAsync(data, stride_data, (const char *) tensor->data + offset, stride_tensor, size, n_copies, cudaMemcpyDeviceToHost, cudaStreamPerThread));
    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
}

static void ggml_backend_cuda_vmm_buffer_clear(ggml_backend_buffer_t buffer, uint8_t value) {
    auto * ctx = (ggml_backend_cuda_vmm_buffer_context *) buffer->context;
    if (!ctx->reset_to_initial(value)) {
        GGML_ABORT("Q122 DYNKV VMM: failed to reset sparse buffer to initial footprint");
    }
}

static const ggml_backend_buffer_i ggml_backend_cuda_vmm_buffer_interface = {
    /* .free_buffer     = */ ggml_backend_cuda_vmm_buffer_free_buffer,
    /* .get_base        = */ ggml_backend_cuda_vmm_buffer_get_base,
    /* .init_tensor     = */ ggml_backend_cuda_vmm_buffer_init_tensor,
    /* .memset_tensor   = */ ggml_backend_cuda_vmm_buffer_memset_tensor,
    /* .set_tensor      = */ ggml_backend_cuda_vmm_buffer_set_tensor,
    /* .get_tensor      = */ ggml_backend_cuda_vmm_buffer_get_tensor,
    /* .set_tensor_2d   = */ ggml_backend_cuda_vmm_buffer_set_tensor_2d,
    /* .get_tensor_2d   = */ ggml_backend_cuda_vmm_buffer_get_tensor_2d,
    /* .cpy_tensor      = */ NULL,
    /* .clear           = */ ggml_backend_cuda_vmm_buffer_clear,
    /* .reset           = */ NULL,
};
#endif

// cuda buffer type
struct ggml_backend_cuda_buffer_type_context {
    int device;
    std::string name;
};

static const char * ggml_backend_cuda_buffer_type_get_name(ggml_backend_buffer_type_t buft) {
    ggml_backend_cuda_buffer_type_context * ctx = (ggml_backend_cuda_buffer_type_context *)buft->context;

    return ctx->name.c_str();
}

static bool ggml_backend_buft_is_cuda(ggml_backend_buffer_type_t buft) {
    return buft->iface.get_name == ggml_backend_cuda_buffer_type_get_name;
}

static ggml_backend_buffer_t ggml_backend_cuda_buffer_type_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    ggml_backend_cuda_buffer_type_context * buft_ctx = (ggml_backend_cuda_buffer_type_context *)buft->context;

    ggml_cuda_set_device(buft_ctx->device);

    void * dev_ptr;
    cudaError_t err = ggml_cuda_device_malloc(&dev_ptr, size, buft_ctx->device);
    if (err != cudaSuccess) {
        // clear the error
        (void)cudaGetLastError();
        GGML_LOG_ERROR("%s: allocating %.2f MiB on device %d: cudaMalloc failed: %s\n", __func__, size / 1024.0 / 1024.0, buft_ctx->device, cudaGetErrorString(err));
        return nullptr;
    }

    ggml_backend_cuda_buffer_context * ctx = new ggml_backend_cuda_buffer_context(buft_ctx->device, dev_ptr);

    return ggml_backend_buffer_init(buft, ggml_backend_cuda_buffer_interface, ctx, size);
}

static size_t ggml_backend_cuda_buffer_type_get_alignment(ggml_backend_buffer_type_t buft) {
    return 128;

    GGML_UNUSED(buft);
}

static size_t ggml_backend_cuda_buffer_type_get_alloc_size(ggml_backend_buffer_type_t buft, const ggml_tensor * tensor) {
    ggml_backend_cuda_buffer_type_context * buft_ctx = (ggml_backend_cuda_buffer_type_context *) buft->context;

    size_t size = tensor->op == GGML_OP_FLASH_ATTN_EXT
        ? ggml_cuda_flash_attn_ext_get_alloc_size(buft_ctx->device, tensor)
        : ggml_nbytes(tensor);
    int64_t ne0 = tensor->ne[0];

    // [TAG_ALLOC_SIZE_EXPAND]
    if (ggml_is_quantized(tensor->type)) {
        if (ne0 % MATRIX_ROW_PADDING != 0) {
            GGML_ASSERT(tensor->nb[0] == ggml_element_size(tensor));
            size += ggml_row_size(tensor->type, MATRIX_ROW_PADDING - ne0 % MATRIX_ROW_PADDING);
        }
    }

    return size;
}

static const ggml_backend_buffer_type_i ggml_backend_cuda_buffer_type_interface = {
    /* .get_name         = */ ggml_backend_cuda_buffer_type_get_name,
    /* .alloc_buffer     = */ ggml_backend_cuda_buffer_type_alloc_buffer,
    /* .get_alignment    = */ ggml_backend_cuda_buffer_type_get_alignment,
    /* .get_max_size     = */ NULL, // defaults to SIZE_MAX
    /* .get_alloc_size   = */ ggml_backend_cuda_buffer_type_get_alloc_size,
    /* .is_host          = */ NULL,
};

ggml_backend_buffer_type_t ggml_backend_cuda_buffer_type(int device) {
    static std::mutex mutex;
    std::lock_guard<std::mutex> lock(mutex);

    if (device >= ggml_backend_cuda_get_device_count()) {
        return nullptr;
    }

    static ggml_backend_buffer_type ggml_backend_cuda_buffer_types[GGML_CUDA_MAX_DEVICES];

    static bool ggml_backend_cuda_buffer_type_initialized = false;

    if (!ggml_backend_cuda_buffer_type_initialized) {
        for (int i = 0; i < ggml_backend_cuda_get_device_count(); i++) {
            ggml_backend_cuda_buffer_types[i] = {
                /* .iface    = */ ggml_backend_cuda_buffer_type_interface,
                /* .device   = */ ggml_backend_reg_dev_get(ggml_backend_cuda_reg(), i),
                /* .context  = */ new ggml_backend_cuda_buffer_type_context{i, GGML_CUDA_NAME + std::to_string(i)},
            };
        }
        ggml_backend_cuda_buffer_type_initialized = true;
    }

    return &ggml_backend_cuda_buffer_types[device];
}

ggml_backend_buffer_t ggml_backend_cuda_vmm_alloc_buffer(
        ggml_backend_buffer_type_t buft, size_t size, uint32_t logical_rows, uint32_t initial_rows) {
#if defined(GGML_USE_HIP)
    const bool is_cuda_buft = buft && ggml_backend_buft_is_cuda(buft);
    std::fprintf(stderr, "Q122_DYNKV_ALLOC_STDERR buft=%s is_cuda=%d size=%.2fMiB logical_rows=%u initial=%u\n",
                 buft ? ggml_backend_buft_name(buft) : "null", is_cuda_buft ? 1 : 0, size/1048576.0, logical_rows, initial_rows);
    std::fflush(stderr);
    if (!buft || !is_cuda_buft || size == 0 || logical_rows == 0) return nullptr;
    auto * buft_ctx = (ggml_backend_cuda_buffer_type_context *) buft->context;

    // Multi-GPU Q122: Dynamic KV/VMM is most useful for the target model.
    // Draft models can live on a second GPU and use the ordinary allocator.
    // When Q122_DYNKV_VMM_DEVICE is set, only that logical ROCm device uses VMM;
    // other devices return nullptr so llama-kv-cache.cpp falls back to the
    // standard backend allocation path. Unset preserves the legacy all-device behavior.
    if (const char * v = std::getenv("Q122_DYNKV_VMM_DEVICE")) {
        const int dynkv_device = std::atoi(v);
        if (dynkv_device >= 0 && buft_ctx->device != dynkv_device) {
            std::fprintf(stderr,
                "Q122_DYNKV_DEVICE_SKIP buft=%s device=%d target=%d size=%.2fMiB\n",
                ggml_backend_buft_name(buft), buft_ctx->device, dynkv_device, size/1048576.0);
            std::fflush(stderr);
            return nullptr;
        }
    }

    ggml_cuda_set_device(buft_ctx->device);

    hipMemAllocationProp prop{};
    prop.type = hipMemAllocationTypePinned;
    prop.requestedHandleType = hipMemHandleTypeNone;
    prop.location.type = hipMemLocationTypeDevice;
    prop.location.id = ggml_cuda_get_physical_device(buft_ctx->device);
    size_t gran = 0;
    if (hipMemGetAllocationGranularity(&gran, &prop, hipMemAllocationGranularityMinimum) != hipSuccess || gran == 0) return nullptr;
    const size_t reserve_size = ((size + gran - 1)/gran)*gran;
    void * base = nullptr;
    hipError_t err = hipMemAddressReserve(&base, reserve_size, gran, nullptr, 0);
    std::fprintf(stderr, "Q122_DYNKV_RESERVE_STDERR err=%d base=%p reserve=%.2fMiB gran=%zu device=%d\n", (int)err, base, reserve_size/1048576.0, gran, buft_ctx->device); std::fflush(stderr);
    if (err != hipSuccess) {
        GGML_LOG_WARN("Q122 DYNKV VMM: reserve %.2f MiB failed: %s\n", reserve_size/1048576.0, hipGetErrorString(err));
        return nullptr;
    }
    auto * ctx = new ggml_backend_cuda_vmm_buffer_context();
    ctx->device = buft_ctx->device;
    ctx->dev_ptr = base;
    ctx->reserve_size = reserve_size;
    ctx->logical_size = size;
    ctx->granularity = gran;
    ctx->logical_rows = logical_rows;
    ctx->initial_rows = std::min(initial_rows, logical_rows);
    ctx->page_mapped.assign(reserve_size/gran, 0);
    GGML_LOG_INFO("Q122 DYNKV VMM: reserved %.2f MiB VA, initial_rows=%u/%u gran=%zu\n",
                  reserve_size/1048576.0, ctx->initial_rows, logical_rows, gran);
    return ggml_backend_buffer_init(buft, ggml_backend_cuda_vmm_buffer_interface, ctx, size);
#else
    GGML_UNUSED(buft); GGML_UNUSED(size); GGML_UNUSED(logical_rows); GGML_UNUSED(initial_rows);
    return nullptr;
#endif
}

bool ggml_backend_cuda_vmm_is_buffer(ggml_backend_buffer_t buffer) {
#if defined(GGML_USE_HIP)
    return buffer && buffer->iface.free_buffer == ggml_backend_cuda_vmm_buffer_free_buffer;
#else
    GGML_UNUSED(buffer); return false;
#endif
}

bool ggml_backend_cuda_vmm_ensure_tensor_rows(ggml_tensor * tensor, uint32_t rows) {
#if defined(GGML_USE_HIP)
    if (!tensor || !tensor->buffer || !ggml_backend_cuda_vmm_is_buffer(tensor->buffer)) return false;
    return ggml_backend_cuda_vmm_map_tensor_rows(tensor->buffer, tensor, rows);
#else
    GGML_UNUSED(tensor); GGML_UNUSED(rows); return false;
#endif
}

// Communication context for multi-GPU AllReduce during tensor parallelism.
//
// Created once per meta backend instance.  Resources for the selected mode
// (NCCL communicators or the internal AllReduce pipeline) are initialised
// eagerly during comm_init so any init failure surfaces at startup rather
// than mid-run.
struct ggml_backend_cuda_comm_context {
    using try_allreduce_fn = bool(*)(ggml_backend_cuda_comm_context *, struct ggml_tensor **);

    std::vector<ggml_backend_t> backends;
    std::vector<int>            dev_ids;

    // Set by the init chain (comm_init_{nccl, internal, none}) to one of
    // try_allreduce_{nccl, internal, butterfly}.  nccl needs `comms`,
    // internal needs `ar_pipeline`, butterfly needs nothing.  Per-call
    // failures return false; the meta backend's generic implementation then
    // handles that call.
    try_allreduce_fn            try_allreduce = nullptr;

    ggml_cuda_ar_pipeline *     ar_pipeline = nullptr;

#ifdef GGML_USE_NCCL
    std::vector<ncclComm_t>     comms;
#endif // GGML_USE_NCCL

    ~ggml_backend_cuda_comm_context() {
#ifdef GGML_USE_NCCL
        for (ncclComm_t comm : comms) {
            NCCL_CHECK(ncclCommDestroy(comm));
        }
#endif // GGML_USE_NCCL
        ggml_cuda_ar_pipeline_free(ar_pipeline);
    }
};

#ifdef GGML_USE_NCCL
// AllReduce via NCCL. Reduces as FP32 for small tensors and BF16 for large
// tensors (bandwidth-bound), then converts back to FP32.
static bool ggml_backend_cuda_comm_allreduce_nccl(
        ggml_backend_cuda_comm_context * comm_ctx, struct ggml_tensor ** tensors) {
    const int64_t ne = ggml_nelements(tensors[0]);
    // FIXME the input of llm_graph_context::build_in_out_ids can produce a tensor with 0 elements if n_outputs == 0
    // This then causes a crash in this function
    if (ne == 0) {
        return true;
    }

    const size_t n_backends = comm_ctx->backends.size();

    for (size_t i = 0; i < n_backends; ++i) {
        GGML_ASSERT(tensors[i] != nullptr);
        GGML_ASSERT(ggml_nelements(tensors[i]) == ne);
        GGML_ASSERT(ggml_is_contiguously_allocated(tensors[i]));
    }

    // For small tensors, simply reduce them as FP32.
    // The following heuristic for how "small" a tensor should be is based on RTX 4090s connected via 16x PCIe 4.0.
    if ((n_backends <= 2 && ne < 32768) || (n_backends == 3 && ne < 131072) || (n_backends >= 4 && ne < 262144)) {
        for (size_t i = 0; i < n_backends; ++i) {
            if ((tensors[i]->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
                ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) comm_ctx->backends[i]->context;
                ggml_cuda_set_device(cuda_ctx->device);
                CUDA_CHECK(cudaMemsetAsync(tensors[i]->data, 0, ggml_nbytes(tensors[i]), cuda_ctx->stream()));
            }
        }
        NCCL_CHECK(ncclGroupStart());
        for (size_t i = 0; i < n_backends; ++i) {
            ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) comm_ctx->backends[i]->context;
            NCCL_CHECK(ncclAllReduce(tensors[i]->data, tensors[i]->data, ne, ncclFloat, ncclSum, comm_ctx->comms[i], cuda_ctx->stream()));
        }
        NCCL_CHECK(ncclGroupEnd());
        return true;
    }

    // For large tensors it's faster to compress them to BF16 for the reduction:
    to_bf16_cuda_t to_bf16 = ggml_get_to_bf16_cuda(GGML_TYPE_F32);
    to_fp32_cuda_t to_fp32 = ggml_get_to_fp32_cuda(GGML_TYPE_BF16);

    ggml_cuda_pool_alloc<nv_bfloat16> tmp[GGML_CUDA_MAX_DEVICES];
    for (size_t i = 0; i < n_backends; ++i) {
        ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) comm_ctx->backends[i]->context;
        tmp[i].pool = &cuda_ctx->pool();
        tmp[i].alloc(ne);

        ggml_cuda_set_device(cuda_ctx->device);
        if (tensors[i]->flags & GGML_TENSOR_FLAG_COMPUTE) {
            to_bf16(tensors[i]->data, tmp[i].get(), ne, cuda_ctx->stream());
        } else {
            CUDA_CHECK(cudaMemsetAsync(tmp[i].get(), 0, ne * sizeof(nv_bfloat16), cuda_ctx->stream()));
        }
        CUDA_CHECK(cudaGetLastError());
    }

    NCCL_CHECK(ncclGroupStart());
    for (size_t i = 0; i < n_backends; ++i) {
        ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) comm_ctx->backends[i]->context;
        NCCL_CHECK(ncclAllReduce(tmp[i].get(), tmp[i].get(), ne, ncclBfloat16, ncclSum, comm_ctx->comms[i], cuda_ctx->stream()));
    }
    NCCL_CHECK(ncclGroupEnd());

    for (size_t i = 0; i < n_backends; ++i) {
        ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) comm_ctx->backends[i]->context;

        ggml_cuda_set_device(cuda_ctx->device);
        to_fp32(tmp[i].get(), (float *) tensors[i]->data, ne, cuda_ctx->stream());
        CUDA_CHECK(cudaGetLastError());
    }

    return true;
}
#endif // GGML_USE_NCCL

// Run the internal AR pipeline.  Returns false on unsupported / failed input
// -- the caller decides whether to abort (env-forced) or fall back silently.
static bool ggml_backend_cuda_comm_allreduce_internal(
        ggml_backend_cuda_comm_context * comm_ctx, struct ggml_tensor ** tensors) {
    GGML_ASSERT(comm_ctx->ar_pipeline != nullptr);

    const size_t n_backends = comm_ctx->backends.size();
    GGML_ASSERT(n_backends == 2);
    GGML_ASSERT(tensors[0] != nullptr);

    const int64_t   ne   = ggml_nelements(tensors[0]);
    const ggml_type type = tensors[0]->type;

    if (type != GGML_TYPE_F32 && type != GGML_TYPE_F16 && type != GGML_TYPE_BF16) {
        GGML_LOG_DEBUG("%s: internal unsupported: type=%d\n", __func__, (int) type);
        return false;
    }

    if (ne == 0) {
        return true;
    }

    for (size_t i = 0; i < n_backends; ++i) {
        if (tensors[i] == nullptr) {
            GGML_LOG_ERROR("%s: internal failed: tensor[%zu] is null\n", __func__, i);
            return false;
        }
        if (ggml_nelements(tensors[i]) != ne || tensors[i]->type != type) {
            GGML_LOG_ERROR("%s: internal failed: tensor[%zu] ne=%" PRId64 " type=%d expected ne=%" PRId64 " type=%d\n",
                           __func__, i, ggml_nelements(tensors[i]), (int) tensors[i]->type, ne, (int) type);
            return false;
        }
        if (!ggml_is_contiguously_allocated(tensors[i])) {
            GGML_LOG_DEBUG("%s: internal unsupported: tensor[%zu] is not contiguously allocated: ne=%" PRId64 " nbytes=%zu packed=%zu type=%d\n",
                           __func__, i, ne, ggml_nbytes(tensors[i]),
                           (size_t) ne * ggml_type_size(type) / ggml_blck_size(type), (int) type);
            return false;
        }
        if (((uintptr_t) tensors[i]->data & 0xF) != 0) {
            GGML_LOG_DEBUG("%s: internal unsupported: tensor[%zu] data pointer is not 16-byte aligned: %p type=%d ne=%" PRId64 "\n",
                           __func__, i, tensors[i]->data, (int) type, ne);
            return false;
        }
        GGML_ASSERT((ggml_nbytes(tensors[i]) & 0xF) == 0);
    }

    return ggml_cuda_ar_allreduce(comm_ctx->ar_pipeline, comm_ctx->backends.data(), tensors);
}

// ---------------------------------------------------------------------------
// Per-call dispatch -- three variants, one per backend.  Each is set as
// comm_ctx->try_allreduce by the matching init step.  Per-call failure
// returns false; the meta backend's generic implementation handles that call.
// ---------------------------------------------------------------------------

#ifdef GGML_USE_NCCL
static bool ggml_backend_cuda_comm_try_allreduce_nccl(
        ggml_backend_cuda_comm_context * comm_ctx, struct ggml_tensor ** tensors) {
    return ggml_backend_cuda_comm_allreduce_nccl(comm_ctx, tensors);
}
#endif // GGML_USE_NCCL

static bool ggml_backend_cuda_comm_try_allreduce_internal(
        ggml_backend_cuda_comm_context * comm_ctx, struct ggml_tensor ** tensors) {
    return ggml_backend_cuda_comm_allreduce_internal(comm_ctx, tensors);
}

static bool ggml_backend_cuda_comm_try_allreduce_butterfly(
        ggml_backend_cuda_comm_context *, struct ggml_tensor **) {
    return false;
}

static void ggml_backend_cuda_comm_free(void * comm_ctx_v) {
    if (comm_ctx_v == nullptr) {
        return;
    }
    delete static_cast<ggml_backend_cuda_comm_context *>(comm_ctx_v);
}

// ---------------------------------------------------------------------------
// Init -- chained nccl -> internal -> none.  Each step tries to bring up its
// resource; on failure it warns and recurses into the next step.
// ---------------------------------------------------------------------------
static void ggml_backend_cuda_comm_init_none(ggml_backend_cuda_comm_context * ret) {
    ret->try_allreduce = ggml_backend_cuda_comm_try_allreduce_butterfly;
}

static void ggml_backend_cuda_comm_init_internal(ggml_backend_cuda_comm_context * ret) {
    ret->ar_pipeline = ggml_cuda_ar_pipeline_init(ret->dev_ids.data(), ret->dev_ids.size());
    if (ret->ar_pipeline) {
        ret->try_allreduce = ggml_backend_cuda_comm_try_allreduce_internal;
        return;
    }

    // Clear sticky CUDA error from the failed init.
    (void) cudaGetLastError();
    GGML_LOG_WARN("internal AllReduce init failed (n_devices != 2?); "
                  "falling back to meta-backend butterfly\n");
    ggml_backend_cuda_comm_init_none(ret);
}

static void ggml_backend_cuda_comm_init_nccl(ggml_backend_cuda_comm_context * ret) {
#ifdef GGML_USE_NCCL
    // Disabling NCCL path when CUDA virtual devices are in use since NCCL requires one distinct physical GPU per rank.
    const ggml_cuda_device_info & info = ggml_cuda_info();
    if (info.device_count > info.physical_device_count) {
        GGML_LOG_WARN("NCCL disabled: virtual devices in use; "
                      "falling back to internal AllReduce\n");
        ggml_backend_cuda_comm_init_internal(ret);
        return;
    }

    const size_t n = ret->dev_ids.size();
    ret->comms.resize(n);
    ncclResult_t rc = ncclCommInitAll(ret->comms.data(), (int) n, ret->dev_ids.data());
    if (rc == ncclSuccess) {
        ret->try_allreduce = ggml_backend_cuda_comm_try_allreduce_nccl;
        return;
    }

    ret->comms.clear();
    GGML_LOG_WARN("NCCL init failed (%s); falling back to internal AllReduce\n",
                  ncclGetErrorString(rc));
#else // GGML_USE_NCCL
#ifndef GGML_USE_HIP
    GGML_LOG_WARN("NCCL not compiled in; falling back to internal AllReduce.  "
                  "Recompile with -DGGML_CUDA_NCCL=ON for best multi-GPU performance.\n");
#endif // !GGML_USE_HIP
#endif // GGML_USE_NCCL

    ggml_backend_cuda_comm_init_internal(ret);
}

// Top-level init.  Picks one of the three init paths based on
// GGML_CUDA_ALLREDUCE (or the platform default) and lets the chain handle
// any fallback.  Unrecognised env values warn and fall through to the
// platform default.
static void * ggml_backend_cuda_comm_init(ggml_backend_t * backends, size_t n_backends) {
    for (size_t i = 0; i < n_backends; i++) {
        if (!ggml_backend_is_cuda(backends[i])) {
            return nullptr;
        }
    }

    auto * ret = new ggml_backend_cuda_comm_context;
    ret->backends.assign(backends, backends + n_backends);
    ret->dev_ids.reserve(n_backends);
    for (size_t i = 0; i < n_backends; i++) {
        ret->dev_ids.push_back(static_cast<ggml_backend_cuda_context *>(backends[i]->context)->device);
    }

    const char * env = getenv("GGML_CUDA_ALLREDUCE");
    if (!env) {
        // Platform default: Linux uses NCCL, otherwise (generally Windows) internal
#if defined(__linux__)
        ggml_backend_cuda_comm_init_nccl(ret);
#else
        ggml_backend_cuda_comm_init_internal(ret);
#endif // defined(__linux__)
    } else {
        std::string env_str(env);
        if (env_str == "nccl") {
            ggml_backend_cuda_comm_init_nccl(ret);
        } else if (env_str == "internal") {
            ggml_backend_cuda_comm_init_internal(ret);
        } else if (env_str == "none") {
            ggml_backend_cuda_comm_init_none(ret);
        } else {
            GGML_LOG_WARN("unknown GGML_CUDA_ALLREDUCE value: %s\n", env);
            ggml_backend_cuda_comm_init_none(ret);
        }
    }

    return ret;
}

// Top-level dispatch -- calls the function pointer chosen by comm_init.
// Returns false to let the meta-backend's butterfly run.
static bool ggml_backend_cuda_comm_allreduce_tensor(void * comm_ctx_v, struct ggml_tensor ** tensors) {
    if (comm_ctx_v == nullptr) {
        return false;
    }
    auto * comm_ctx = static_cast<ggml_backend_cuda_comm_context *>(comm_ctx_v);
    return comm_ctx->try_allreduce(comm_ctx, tensors);
}

// host buffer type

static const char * ggml_backend_cuda_host_buffer_type_name(ggml_backend_buffer_type_t buft) {
    return GGML_CUDA_NAME "_Host";

    GGML_UNUSED(buft);
}

static bool ggml_backend_buft_is_cuda_host(ggml_backend_buffer_type_t buft) {
    return buft->iface.get_name == ggml_backend_cuda_host_buffer_type_name;
}

static void ggml_backend_cuda_host_buffer_free_buffer(ggml_backend_buffer_t buffer) {
    CUDA_CHECK(cudaFreeHost(buffer->context));
}

static void * ggml_cuda_host_malloc(size_t size) {
    if (getenv("GGML_CUDA_NO_PINNED") != nullptr) {
        return nullptr;
    }

    void * ptr = nullptr;
    cudaError_t err = cudaMallocHost((void **) &ptr, size);
    if (err != cudaSuccess) {
        // clear the error
        (void)cudaGetLastError();
        GGML_LOG_DEBUG("%s: failed to allocate %.2f MiB of pinned memory: %s\n", __func__,
                           size / 1024.0 / 1024.0, cudaGetErrorString(err));
        return nullptr;
    }

    return ptr;
}

static ggml_backend_buffer_t ggml_backend_cuda_host_buffer_type_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    void * ptr = ggml_cuda_host_malloc(size);

    if (ptr == nullptr) {
        // fallback to cpu buffer
        return ggml_backend_buft_alloc_buffer(ggml_backend_cpu_buffer_type(), size);
    }

    ggml_backend_buffer_t buffer = ggml_backend_cpu_buffer_from_ptr(ptr, size);
    buffer->buft = buft;
    buffer->iface.free_buffer = ggml_backend_cuda_host_buffer_free_buffer;

    return buffer;
}

ggml_backend_buffer_type_t ggml_backend_cuda_host_buffer_type() {
    static struct ggml_backend_buffer_type ggml_backend_cuda_buffer_type_host = {
        /* .iface    = */ {
            /* .get_name         = */ ggml_backend_cuda_host_buffer_type_name,
            /* .alloc_buffer     = */ ggml_backend_cuda_host_buffer_type_alloc_buffer,
            /* .get_alignment    = */ ggml_backend_cpu_buffer_type()->iface.get_alignment,
            /* .get_max_size     = */ NULL, // defaults to SIZE_MAX
            /* .get_alloc_size   = */ ggml_backend_cpu_buffer_type()->iface.get_alloc_size,
            /* .is_host          = */ ggml_backend_cpu_buffer_type()->iface.is_host,
        },
        /* .device   = */ ggml_backend_reg_dev_get(ggml_backend_cuda_reg(), 0),
        /* .context  = */ nullptr,
    };

    return &ggml_backend_cuda_buffer_type_host;
}

//static bool ggml_backend_buffer_is_cuda_host(ggml_backend_buffer_t buffer) {
//    return buffer->buft->iface.get_name == ggml_backend_cuda_host_buffer_type_name;
//}

/// kernels

typedef void (*ggml_cuda_op_mul_mat_t)(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst, const char * src0_dd_i, const float * src1_ddf_i,
    const char * src1_ddq_i, float * dst_dd_i, const int64_t row_low, const int64_t row_high, const int64_t src1_ncols,
    const int64_t src1_padded_row_size, cudaStream_t stream);

static __global__ void k_compute_batched_ptrs(
        const void * src0_as_f16, const void * src1_as_f16, char * dst,
        const void ** ptrs_src, void ** ptrs_dst,
        int64_t ne12, int64_t ne13,
        int64_t ne23,
        size_t  nb02, size_t  nb03,
        size_t  nb12, size_t  nb13,
        size_t  nbd2, size_t  nbd3,
        int64_t r2,   int64_t r3) {
    const int64_t i13 = blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t i12 = blockIdx.y * blockDim.y + threadIdx.y;

    if (i13 >= ne13 || i12 >= ne12) {
        return;
    }

    const int64_t i03 = i13 / r3;
    const int64_t i02 = i12 / r2;

    ptrs_src[0*ne23 + i12 + i13*ne12] = (const char *) src0_as_f16 + i02*nb02 + i03*nb03;
    ptrs_src[1*ne23 + i12 + i13*ne12] = (const char *) src1_as_f16 + i12*nb12 + i13*nb13;
    ptrs_dst[0*ne23 + i12 + i13*ne12] = (      char *)         dst + i12*nbd2 + i13*nbd3;
}

// Type traits for mapping ggml types to CUDA/cuBLAS types
template<ggml_type T>
struct batched_mul_mat_traits;

template<>
struct batched_mul_mat_traits<GGML_TYPE_F32> {
    using cuda_type = float;
    static inline const cublasComputeType_t compute_type = CUBLAS_COMPUTE_32F;
    static inline const cudaDataType_t data_type = CUDA_R_32F;
    static inline const ggml_type ggml_type_val = GGML_TYPE_F32;
    static inline const float alpha = 1.0f;
    static inline const float beta = 0.0f;
    static inline const void* get_alpha() { static const float val = alpha; return &val; }
    static inline const void* get_beta() { static const float val = beta; return &val; }
    static inline auto convert(ggml_type src_type) { return ggml_get_to_fp32_cuda(src_type); }
    static inline auto convert_nc(ggml_type src_type) { return ggml_get_to_fp32_nc_cuda(src_type); }
};

template<>
struct batched_mul_mat_traits<GGML_TYPE_BF16> {
    using cuda_type = nv_bfloat16;
    static inline const cublasComputeType_t compute_type = CUBLAS_COMPUTE_32F;
    static inline const cudaDataType_t data_type = CUDA_R_16BF;
    static inline const ggml_type ggml_type_val = GGML_TYPE_BF16;
    static inline const float alpha = 1.0f;
    static inline const float beta = 0.0f;
    static inline const void* get_alpha() { static const float val = alpha; return &val; }
    static inline const void* get_beta() { static const float val = beta; return &val; }
    static inline auto convert(ggml_type src_type) { return ggml_get_to_bf16_cuda(src_type); }
    static inline auto convert_nc(ggml_type src_type) { return ggml_get_to_bf16_nc_cuda(src_type); }
};

template<>
struct batched_mul_mat_traits<GGML_TYPE_F16> {
    using cuda_type = half;
    static inline const cublasComputeType_t compute_type = CUBLAS_COMPUTE_16F;
    static inline const cudaDataType_t data_type = CUDA_R_16F;
    static inline const ggml_type ggml_type_val = GGML_TYPE_F16;
    static inline const half alpha = 1.0;
    static inline const half beta = 0.0;
    static inline const void* get_alpha() { static const half val = alpha; return &val; }
    static inline const void* get_beta() { static const half val = beta; return &val; }
    static inline auto convert(ggml_type src_type) { return ggml_get_to_fp16_cuda(src_type); }
    static inline auto convert_nc(ggml_type src_type) { return ggml_get_to_fp16_nc_cuda(src_type); }
};

template<ggml_type compute_type>
static void ggml_cuda_mul_mat_cublas_impl(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    using traits = batched_mul_mat_traits<compute_type>;
    using cuda_t = typename traits::cuda_type;

    GGML_ASSERT(ggml_is_contiguous(dst));

    // Byte offsets and tensor dimensions are currently used in an inconsistent way for dst.
    // As long as dst is contiguous this does not matter though.

    GGML_TENSOR_BINARY_OP_LOCALS

    const int64_t ne_dst = ggml_nelements(dst);
    cudaStream_t main_stream = ctx.stream();
    cublasHandle_t cublas_h = ctx.cublas_handle();

    const size_t src0_ts = ggml_type_size(src0->type);
    GGML_ASSERT(nb00 == src0_ts);
    int64_t s01 = nb01 / src0_ts;
    int64_t s02 = nb02 / src0_ts;
    int64_t s03 = nb03 / src0_ts;

    const size_t src1_ts = ggml_type_size(src1->type);
    GGML_ASSERT(nb10 == src1_ts);
    int64_t s11 = nb11 / src1_ts;
    int64_t s12 = nb12 / src1_ts;
    int64_t s13 = nb13 / src1_ts;

    float * dst_ddf = (float *) dst->data;

    const cuda_t * src0_ptr = nullptr;
    const cuda_t * src1_ptr = nullptr;

    ggml_cuda_pool_alloc<cuda_t> src0_alloc(ctx.pool());
    ggml_cuda_pool_alloc<cuda_t> src1_alloc(ctx.pool());

    bool is_src0_cont_2 = ggml_is_contiguous_2(src0);
    bool is_src1_cont_2 = ggml_is_contiguous_2(src1);

    if (src0->type == compute_type) {
        src0_ptr = (const cuda_t *) src0->data;
    } else {
        src0_alloc.alloc(ggml_nelements(src0));

        if (ggml_is_contiguously_allocated(src0)) {
            const auto convert_func = traits::convert(src0->type);
            GGML_ASSERT(convert_func != nullptr);
            convert_func(src0->data, src0_alloc.get(), ggml_nelements(src0), main_stream);
            const size_t src0_bs = ggml_blck_size(src0->type);
            s01 *= src0_bs;
            s02 *= src0_bs;
            s03 *= src0_bs;
        } else {
            const auto convert_func = traits::convert_nc(src0->type);
            GGML_ASSERT(convert_func != nullptr);
            convert_func(src0->data, src0_alloc.get(), ne00, ne01, ne02, ne03, s01, s02, s03, main_stream);
            s01 = ne00;
            s02 = ne01*s01;
            s03 = ne02*s02;
            is_src0_cont_2 = true;
        }
        src0_ptr = src0_alloc.get();
    }

    if (src1->type == compute_type) {
        src1_ptr = (const cuda_t *) src1->data;
    } else {
        src1_alloc.alloc(ggml_nelements(src1));

        if (ggml_is_contiguously_allocated(src1)) {
            const auto convert_func = traits::convert(src1->type);
            GGML_ASSERT(convert_func != nullptr);
            convert_func(src1->data, src1_alloc.get(), ggml_nelements(src1), main_stream);
            const size_t src1_bs = ggml_blck_size(src1->type);
            s11 *= src1_bs;
            s12 *= src1_bs;
            s13 *= src1_bs;
        } else {
            const auto convert_func = traits::convert_nc(src1->type);
            GGML_ASSERT(convert_func != nullptr);
            convert_func(src1->data, src1_alloc.get(), ne10, ne11, ne12, ne13, s11, s12, s13, main_stream);
            s11 = ne10;
            s12 = ne11*s11;
            s13 = ne12*s12;
            is_src1_cont_2 = true;
        }
        src1_ptr = src1_alloc.get();
    }

    ggml_cuda_pool_alloc<cuda_t> dst_temp(ctx.pool());
    char * dst_ptr;
    size_t nbd2 = dst->nb[2];
    size_t nbd3 = dst->nb[3];

    cublasComputeType_t cu_compute_type = traits::compute_type;
    cudaDataType_t cu_data_type = traits::data_type;
    cudaDataType_t cu_data_type_a = traits::data_type;
    cudaDataType_t cu_data_type_b = traits::data_type;
    const void * alpha = traits::get_alpha();
    const void * beta = traits::get_beta();

    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    bool prefer_f32_output = false;
    if (compute_type == GGML_TYPE_F16) {
        prefer_f32_output = cc == GGML_CUDA_CC_VOLTA || GGML_CUDA_CC_IS_RDNA4(cc) || GGML_CUDA_CC_IS_CDNA(cc);
    } else if (compute_type == GGML_TYPE_BF16) {
        prefer_f32_output = !GGML_CUDA_CC_IS_RDNA3(cc) && !GGML_CUDA_CC_IS_CDNA(cc);
    }

    if (prefer_f32_output) {
        dst_ptr = (char *) dst_ddf;
        cu_compute_type = batched_mul_mat_traits<GGML_TYPE_F32>::compute_type;
        cu_data_type = batched_mul_mat_traits<GGML_TYPE_F32>::data_type;
        alpha = batched_mul_mat_traits<GGML_TYPE_F32>::get_alpha();
        beta = batched_mul_mat_traits<GGML_TYPE_F32>::get_beta();
    } else {
        if constexpr (compute_type == GGML_TYPE_F32) {
            dst_ptr = (char *) dst_ddf;  // Direct F32 output
        } else {
            dst_ptr = (char *) dst_temp.alloc(ne_dst);
            nbd2 /= sizeof(float) / sizeof(cuda_t);
            nbd3 /= sizeof(float) / sizeof(cuda_t);
        }
    }

    GGML_ASSERT(ne12 % ne02 == 0);
    GGML_ASSERT(ne13 % ne03 == 0);

    // broadcast factors
    const int64_t r2 = ne12/ne02;
    const int64_t r3 = ne13/ne03;

    // Theoretically cublasGemmStridedBatchedEx would always work, even for a single matrix.
    // However, for some old NVIDIA and AMD GPUs the strided/Ex GEMM is much slower,
    //     probably because the internal kernel selection logic is suboptimal.
    if (compute_type == GGML_TYPE_F32 && ne12 == 1 && ne13 == 1) {
        CUBLAS_CHECK(
            cublasSgemm(cublas_h, CUBLAS_OP_T, CUBLAS_OP_N,
                    ne01, ne11, ne10,
                    (const float *) alpha, (const float *) src0_ptr, s01,
                                           (const float *) src1_ptr, s11,
                    (const float *) beta,  (float       *)  dst_ptr, ne0));
    } else if (ne12 == 1 && ne13 == 1) {
        CUBLAS_CHECK(
            cublasGemmEx(cublas_h, CUBLAS_OP_T, CUBLAS_OP_N,
                    ne01, ne11, ne10,
                    alpha, src0_ptr, cu_data_type_a, s01,
                           src1_ptr, cu_data_type_b, s11,
                    beta,   dst_ptr, cu_data_type,   ne0,
                    cu_compute_type,
                    CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    } else if (r2 == 1 && r3 == 1 && is_src0_cont_2 && is_src1_cont_2) {
        // with a [0, 2, 1, 3] perm. and ne02==1 the matrix strides need to be determined from dim 3:
        const int64_t sma = ne02 == 1 ? s03 : s02;
        const int64_t smb = ne12 == 1 ? s13 : s12;

        // there is no broadcast and src0, src1 are contiguous across dims 2, 3
        // use cublasGemmStridedBatchedEx
        CUBLAS_CHECK(
        cublasGemmStridedBatchedEx(cublas_h, CUBLAS_OP_T, CUBLAS_OP_N,
                ne01, ne11, ne10,
                alpha, src0_ptr, cu_data_type_a, s01, sma,     // strideA
                       src1_ptr, cu_data_type_b, s11, smb,     // strideB
                beta,   dst_ptr, cu_data_type,   ne0, ne1*ne0, // strideC
                ne12*ne13,
                cu_compute_type,
                CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    } else {
        // use cublasGemmBatchedEx
        const int64_t ne23 = ne12*ne13;

        ggml_cuda_pool_alloc<const void *> ptrs_src(ctx.pool(), 2*ne23);
        ggml_cuda_pool_alloc<      void *> ptrs_dst(ctx.pool(), 1*ne23);

        const size_t src_type_size = sizeof(cuda_t);

        const int threads_x = 16;
        const int threads_y = 16;
        const dim3 block_dims(threads_x, threads_y);

        const dim3 grid_dims(
            (ne13 + threads_x - 1) / threads_x,
            (ne12 + threads_y - 1) / threads_y
        );
        k_compute_batched_ptrs<<<grid_dims, block_dims, 0, main_stream>>>(
                src0_ptr, src1_ptr, dst_ptr,
                ptrs_src.get(), ptrs_dst.get(),
                ne12, ne13,
                ne23,
                s02*src_type_size, s03*src_type_size,
                s12*src_type_size, s13*src_type_size,
                nbd2, nbd3,
                r2, r3);

        CUDA_CHECK(cudaGetLastError());

        CUBLAS_CHECK(
        cublasGemmBatchedEx(cublas_h, CUBLAS_OP_T, CUBLAS_OP_N,
                ne01, ne11, ne10,
                alpha, (const void **) (ptrs_src.get() + 0*ne23), cu_data_type_a, s01,
                       (const void **) (ptrs_src.get() + 1*ne23), cu_data_type_b, s11,
                beta,  (      void **) (ptrs_dst.get() + 0*ne23), cu_data_type,   ne0,
                ne23,
                cu_compute_type,
                CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    }

    // Convert output back to F32 if needed
    if (cu_data_type != CUDA_R_32F) {
        const to_fp32_cuda_t to_fp32_cuda = ggml_get_to_fp32_cuda(traits::ggml_type_val);
        to_fp32_cuda(dst_temp.get(), dst_ddf, ne_dst, main_stream);
    }
}

static void ggml_cuda_mul_mat_cublas(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    ggml_type compute_type = src0->type;
    if (ggml_is_quantized(compute_type)) {
        compute_type = fast_fp16_hardware_available(ggml_cuda_info().devices[ctx.device].cc) ? GGML_TYPE_F16 : GGML_TYPE_F32;
    } else if (compute_type == GGML_TYPE_F16 && !fast_fp16_hardware_available(ggml_cuda_info().devices[ctx.device].cc)) {
        compute_type = GGML_TYPE_F32;
    }
    if (dst->op_params[0] == GGML_PREC_F32) {
        compute_type = GGML_TYPE_F32;
    }

    const char * env_c = getenv("GGML_CUDA_CUBLAS_COMPUTE_TYPE");
    if (env_c != nullptr) {
        std::string env_cpp = env_c;
        for (char & c : env_cpp) {
            c = std::tolower(c);
        }
        if (env_cpp == "f32" || env_cpp == "fp32") {
            compute_type = GGML_TYPE_F32;
        } else if (env_cpp == "f16" || env_cpp == "fp16") {
            compute_type = GGML_TYPE_F16;
        } else if (env_cpp == "bf16") {
            compute_type = GGML_TYPE_BF16;
        } else if (env_cpp != "auto") {
            GGML_LOG_WARN("%s: unknown value for GGML_CUDA_CUBLAS_COMPUTE_TYPE: %s", __func__, env_cpp.c_str());
        }
    }

    switch (compute_type) {
        case GGML_TYPE_F32:
            ggml_cuda_mul_mat_cublas_impl<GGML_TYPE_F32>(ctx, src0, src1, dst);
            break;
        case GGML_TYPE_BF16:
            ggml_cuda_mul_mat_cublas_impl<GGML_TYPE_BF16>(ctx, src0, src1, dst);
            break;
        case GGML_TYPE_F16:
            ggml_cuda_mul_mat_cublas_impl<GGML_TYPE_F16>(ctx, src0, src1, dst);
            break;
        default:
            GGML_ABORT("fatal error");
    }
}

static bool ggml_cuda_should_fuse_mul_mat(const ggml_tensor * ffn_up,
                                          const ggml_tensor * ffn_gate,
                                          const ggml_tensor * glu,
                                          const ggml_tensor * ffn_up_bias = nullptr,
                                          const ggml_tensor * ffn_gate_bias = nullptr,
                                          const ggml_tensor * ffn_up_scale = nullptr,
                                          const ggml_tensor * ffn_gate_scale = nullptr) {
    const bool has_bias = ffn_up_bias != nullptr || ffn_gate_bias != nullptr;
    const bool has_scale = ffn_up_scale != nullptr || ffn_gate_scale != nullptr;

    if (has_bias && (!ffn_up_bias || !ffn_gate_bias)) {
        return false;
    }
    if (has_scale && (!ffn_up_scale || !ffn_gate_scale)) {
        return false;
    }

    const bool is_mul_mat     = ffn_up->op == GGML_OP_MUL_MAT     && ffn_gate->op == GGML_OP_MUL_MAT     && glu->op == GGML_OP_GLU;
    const bool is_mul_mat_id  = ffn_up->op == GGML_OP_MUL_MAT_ID  && ffn_gate->op == GGML_OP_MUL_MAT_ID  && glu->op == GGML_OP_GLU;

    GGML_ASSERT(ffn_up && ffn_gate && glu);

    if (!is_mul_mat && !is_mul_mat_id) {
        return false;
    }

    const ggml_op expected_bias_op = is_mul_mat ? GGML_OP_ADD : GGML_OP_ADD_ID;
    const ggml_tensor * ffn_up_bias_src   = has_scale ? ffn_up_scale   : ffn_up;
    const ggml_tensor * ffn_gate_bias_src = has_scale ? ffn_gate_scale : ffn_gate;
    const ggml_tensor * ffn_up_out        = has_bias ? ffn_up_bias     : ffn_up_bias_src;
    const ggml_tensor * ffn_gate_out      = has_bias ? ffn_gate_bias   : ffn_gate_bias_src;

    if (glu->src[0] != ffn_gate_out || glu->src[1] != ffn_up_out) {
        return false;
    }

    if (has_scale) {
        if (ffn_up_scale->op != GGML_OP_MUL || ffn_gate_scale->op != GGML_OP_MUL) {
            return false;
        }
        const bool up_has_mm   = ffn_up_scale->src[0] == ffn_up || ffn_up_scale->src[1] == ffn_up;
        const bool gate_has_mm = ffn_gate_scale->src[0] == ffn_gate || ffn_gate_scale->src[1] == ffn_gate;
        if (!up_has_mm || !gate_has_mm) {
            return false;
        }
    }

    if (has_bias) {
        if (ffn_up_bias->op != expected_bias_op || ffn_gate_bias->op != expected_bias_op) {
            return false;
        }

        if (expected_bias_op == GGML_OP_ADD) {
            const bool up_has_mul   = ffn_up_bias->src[0] == ffn_up_bias_src || ffn_up_bias->src[1] == ffn_up_bias_src;
            const bool gate_has_mul = ffn_gate_bias->src[0] == ffn_gate_bias_src || ffn_gate_bias->src[1] == ffn_gate_bias_src;
            if (!up_has_mul || !gate_has_mul) {
                return false;
            }
        } else { // GGML_OP_ADD_ID
            if (ffn_up_bias->src[0] != ffn_up_bias_src || ffn_gate_bias->src[0] != ffn_gate_bias_src) {
                return false;
            }
            if (ffn_up_bias->src[2] != ffn_up->src[2] || ffn_gate_bias->src[2] != ffn_gate->src[2]) {
                return false;
            }
        }
    }

    if (ffn_up->src[0]->type != ffn_gate->src[0]->type || !ggml_are_same_shape(ffn_up->src[0], ffn_gate->src[0]) ||
        !ggml_are_same_stride(ffn_up->src[0], ffn_gate->src[0])) {
        return false;
    }

    if (ffn_up->src[1] != ffn_gate->src[1]) {
        return false;
    }

    if (is_mul_mat_id && ffn_up->src[2] != ffn_gate->src[2]) {
        return false;
    }

    static constexpr std::array<ggml_glu_op, 4> valid_glu_ops = { GGML_GLU_OP_SWIGLU, GGML_GLU_OP_GEGLU, GGML_GLU_OP_SWIGLU_OAI, GGML_GLU_OP_SWIGLU_CLAMP };

    if (std::find(valid_glu_ops.begin(), valid_glu_ops.end(), ggml_get_glu_op(glu)) == valid_glu_ops.end()) {
        return false;
    }

    if (const bool swapped = ggml_get_op_params_i32(glu, 1); swapped) {
        return false;
    }

    return true;
}

static bool ggml_cuda_should_fuse_mul_mat_vec_f(const ggml_tensor * tensor) {
    ggml_tensor *       src0 = tensor->src[0];
    ggml_tensor *       src1 = tensor->src[1];
    const ggml_tensor * dst  = tensor;

    const bool is_mul_mat_id = tensor->op == GGML_OP_MUL_MAT_ID;

    bool use_mul_mat_vec_f =
        (src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_F16 || src0->type == GGML_TYPE_BF16) &&
        src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32;

    const int cc      = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    use_mul_mat_vec_f = use_mul_mat_vec_f && ggml_cuda_should_use_mmvf(src0->type, cc, src0->ne, src0->nb, is_mul_mat_id ? src1->ne[2] : src1->ne[1]);

    //we only support fusion for ncols_dst = 1
    if (tensor->op == GGML_OP_MUL_MAT && dst->ne[1] != 1) {
        return false;
    }

    if (tensor->op == GGML_OP_MUL_MAT_ID && dst->ne[2] != 1) {
        return false;
    }


    return use_mul_mat_vec_f;
}

static bool ggml_cuda_should_fuse_mul_mat_vec_q(const ggml_tensor * tensor) {
    ggml_tensor *       src0 = tensor->src[0];
    ggml_tensor *       src1 = tensor->src[1];
    const ggml_tensor * dst  = tensor;

    const bool bad_padding_clear = ggml_backend_buffer_get_usage(src0->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE &&
                                   ggml_nbytes(src0) != ggml_backend_buffer_get_alloc_size(src0->buffer, src0) &&
                                   src0->view_src;

    bool use_mul_mat_vec_q = ggml_is_quantized(src0->type) && !bad_padding_clear && src1->type == GGML_TYPE_F32 &&
                             dst->type == GGML_TYPE_F32 && src1->ne[1] <= MMVQ_MAX_BATCH_SIZE;

    // fusion is not universally faster on Pascal
    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    if (cc <= GGML_CUDA_CC_PASCAL) {
        return false;
    }
    //we only support fusion for ncols_dst = 1
    if (tensor->op == GGML_OP_MUL_MAT && dst->ne[1] != 1) {
        return false;
    }

    if (tensor->op == GGML_OP_MUL_MAT_ID && dst->ne[2] > get_mmvq_mmid_max_batch(src0->type, cc)) {
        return false;
    }

    return use_mul_mat_vec_q;
}

static void ggml_cuda_mul_mat(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    GGML_TENSOR_BINARY_OP_LOCALS

    const int32_t hint = ggml_get_op_params_i32(dst, 1);
    if (hint == GGML_HINT_SRC0_IS_HADAMARD && ggml_cuda_op_fwht(ctx, src1, dst)) {
        return;
    }

    // If src0 is a temporary compute buffer it may have some padding that needs to be cleared for mul_mat_vec_q or mul_mat_q.
    // But if src0 is also a view of another tensor then this cannot be done safely because it may overwrite valid tensor data.
    // Therefore, in such cases use cuBLAS.
    const bool bad_padding_clear = ggml_backend_buffer_get_usage(src0->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE
        && ggml_nbytes(src0) != ggml_backend_buffer_get_alloc_size(src0->buffer, src0) && src0->view_src;
    if (bad_padding_clear || src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        ggml_cuda_mul_mat_cublas(ctx, src0, src1, dst);
        return;
    }

    const int cc        = ggml_cuda_info().devices[ctx.device].cc;
    const int warp_size = ggml_cuda_info().devices[ctx.device].warp_size;

    if (ggml_cuda_should_use_mmvf(src0->type, cc, src0->ne, src0->nb, ne11)) {
        // The custom F16 vector kernel can be used over batched cuBLAS GEMM.
        // But this is only faster for GPUs without tensor cores or with a thin src0 matrix (particularly KQV in attention)
        ggml_cuda_mul_mat_vec_f(ctx, src0, src1, nullptr, dst);
        return;
    }
    // A transposed vector can still use MMVQ (i.e. ne01 == 1)
    if (ne01 == 1 && ne11 > MMVF_MAX_BATCH_SIZE && ne2 == 1 && ne3 == 1
            && src0->type == GGML_TYPE_F32
            && ggml_is_contiguous(src0) && ggml_is_contiguous(src1) && ggml_is_contiguous(dst)
            && ggml_cuda_should_use_mmvf(src1->type, cc, src1->ne, src1->nb, /*ne11 =*/ 1)) {
        ggml_tensor dst_vec = *dst;
        dst_vec.ne[0] = ne11;
        dst_vec.ne[1] = 1;
        dst_vec.nb[1] = dst_vec.nb[0]*ne11;
        dst_vec.nb[2] = dst_vec.nb[1];
        dst_vec.nb[3] = dst_vec.nb[1];
        ggml_cuda_mul_mat_vec_f(ctx, src1, src0, nullptr, &dst_vec);
        return;
    }
    if (ggml_cuda_should_use_mmf(src0->type, cc, warp_size, src0->ne, src0->nb, ne11, /*mul_mat_id =*/ false)) {
        ggml_cuda_mul_mat_f(ctx, src0, src1, nullptr, dst);
        return;
    }
    if (ggml_cuda_should_use_mmvq(src0->type, cc, ne11)) {
        ggml_cuda_mul_mat_vec_q(ctx, src0, src1, nullptr, dst);
        return;
    }
    if (ggml_cuda_should_use_mmq(src0->type, cc, ne11, /*n_experts =*/ 0)) {
        ggml_cuda_mul_mat_q(ctx, src0, src1, nullptr, dst);
        return;
    }
    ggml_cuda_mul_mat_cublas(ctx, src0, src1, dst);
}

// returns true when ggml_cuda_mul_mat_id takes the fallback path that requires stream synchronization
// [TAG_MUL_MAT_ID_CUDA_GRAPHS]
static bool ggml_cuda_mul_mat_id_needs_sync(const ggml_tensor * dst, const int cc) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    if (src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return true;
    }

    if (dst->ne[2] <= MMVQ_MAX_BATCH_SIZE) {
        if (ggml_is_quantized(src0->type)) {
            if (dst->ne[2] <= get_mmvq_mmid_max_batch(src0->type, cc)) {
                return false;
            }
        } else if (GGML_CUDA_CC_IS_AMD(cc)) {
            return false;
        }
    }

    if (ggml_cuda_should_use_mmq(src0->type, cc, src1->ne[2], /*n_experts=*/src0->ne[2])) {
        return false;
    }

    if (ggml_cuda_should_use_mmf(src0->type, cc, WARP_SIZE, src0->ne, src0->nb, src1->ne[2], /*mul_mat_id=*/true)) {
        return false;
    }

    return true;
}

static void ggml_cuda_mul_mat_id(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    const ggml_tensor * ids  = dst->src[2];

    ggml_cuda_hotexpert_register_weight(src0);
    ggml_cuda_hotexpert_runtime_register_weight(src0);

    GGML_ASSERT(src1->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type  == GGML_TYPE_F32);

    GGML_TENSOR_BINARY_OP_LOCALS

    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;

    if (std::strstr(dst->name, "q122_r1_gpu_") != nullptr) {
        static int q122_r1_gpu_diag = 0;
        if (q122_r1_gpu_diag < 12) {
            ++q122_r1_gpu_diag;
            const int mmvq_max_dbg = ggml_is_quantized(src0->type) ? get_mmvq_mmid_max_batch(src0->type, cc) : -1;
            std::fprintf(stderr,
                "Q122_R1_GPU_MMID name=%s src0=%s buft=%s host=%d ne2=%lld ne12=%lld mmvq_max=%d type=%s\n",
                dst->name, src0->name,
                src0->buffer ? ggml_backend_buffer_name(src0->buffer) : "NULL",
                src0->buffer ? (ggml_backend_buffer_is_host(src0->buffer) ? 1 : 0) : -1,
                (long long) ne2, (long long) ne12, mmvq_max_dbg, ggml_type_name(src0->type));
            std::fflush(stderr);
        }
    }

    // [TAG_MUL_MAT_ID_CUDA_GRAPHS]
    if (src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32) {
        static_assert(MMVQ_MAX_BATCH_SIZE == MMVF_MAX_BATCH_SIZE);
        if (ne2 <= MMVQ_MAX_BATCH_SIZE) {
            if (ggml_is_quantized(src0->type)) {
                const int mmvq_mmid_max = get_mmvq_mmid_max_batch(src0->type, cc);
                if (ne2 <= mmvq_mmid_max) {
                    ggml_cuda_mul_mat_vec_q(ctx, src0, src1, ids, dst);
                    return;
                }
            } else {
                if (GGML_CUDA_CC_IS_AMD(cc)) {
                    ggml_cuda_mul_mat_vec_f(ctx, src0, src1, ids, dst);
                    return;
                }
            }
        }

        if (ggml_cuda_should_use_mmq(src0->type, cc, ne12, /*n_experts=*/ne02)) {
            ggml_cuda_mul_mat_q(ctx, src0, src1, ids, dst);
            return;
        }

        if (ggml_cuda_should_use_mmf(src0->type, cc, WARP_SIZE, src0->ne, src0->nb, src1->ne[2], /*mul_mat_id=*/true)) {
            ggml_cuda_mul_mat_f(ctx, src0, src1, ids, dst);
            return;
        }
    }

    // note: this path should not be reached when recording CUDA graphs, because it requires stream synchronization
    GGML_ASSERT(ggml_cuda_mul_mat_id_needs_sync(dst, cc));
    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(nb12 % nb11 == 0);
    GGML_ASSERT(nb2  % nb1  == 0);

    const ggml_type type_src1_sorted = (src0->type == GGML_TYPE_F16 && !fast_fp16_hardware_available(cc))
        || ggml_is_quantized(src0->type) ? GGML_TYPE_F32 : src0->type;
    const ggml_type type_dst_sorted  = GGML_TYPE_F32;
    const size_t ts_src1_sorted = ggml_type_size(type_src1_sorted);
    const size_t ts_dst_sorted  = ggml_type_size(type_dst_sorted);

    const int64_t n_expert_used = ids->ne[0];
    const int64_t ne_get_rows = ne12 * n_expert_used;

    std::vector<int32_t> ids_to_sorted_host;
    ids_to_sorted_host.reserve(2*ne_get_rows);
    std::vector<int32_t> ids_from_sorted_host(ne_get_rows);

    ggml_cuda_pool_alloc<int32_t> ids_buf_dev(ctx.pool(), 2*ne_get_rows);

    std::vector<int32_t> tokens_per_expert(ne02);

    ggml_cuda_pool_alloc<char> src1_sorted(ctx.pool(), ne12*n_expert_used*ne10*ts_src1_sorted);
    ggml_cuda_pool_alloc<char>  dst_sorted(ctx.pool(), ne2 *n_expert_used* ne0*ts_dst_sorted);

    std::vector<char> ids_host(ggml_nbytes(ids));
    CUDA_CHECK(cudaMemcpyAsync(ids_host.data(), ids->data, ggml_nbytes(ids), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    for (int64_t i02 = 0; i02 < ne02; ++i02) { // expert matrices
        for (int64_t i12 = 0; i12 < ne12; ++i12) { // tokens
            for (int64_t iex = 0; iex < n_expert_used; ++iex) {
                const int32_t expert_to_use = *(const int32_t *)(ids_host.data() + i12*ids->nb[1] + iex*ids->nb[0]);
                assert(expert_to_use >= 0 && expert_to_use < ne02);
                if (expert_to_use == i02) {
                    ids_from_sorted_host[i12*n_expert_used + iex] = ids_to_sorted_host.size();
                    ids_to_sorted_host.push_back(i12*ne11 + iex % ne11);
                    tokens_per_expert[i02]++;
                    break;
                }
            }
        }
    }
    GGML_ASSERT(ids_to_sorted_host.size() == size_t(ne_get_rows));

    ids_to_sorted_host.insert(ids_to_sorted_host.end(), ids_from_sorted_host.begin(), ids_from_sorted_host.end());

    CUDA_CHECK(cudaMemcpyAsync(ids_buf_dev.ptr, ids_to_sorted_host.data(), 2*ne_get_rows*sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    const int32_t * ids_to_sorted   = ids_buf_dev.ptr + 0*ne_get_rows;
    const int32_t * ids_from_sorted = ids_buf_dev.ptr + 1*ne_get_rows;

    get_rows_cuda(src1->data, src1->type, ids_to_sorted, src1_sorted.ptr, type_src1_sorted,
        ne10, nb11, nb12, nb13,
        ne_get_rows, 1, 1, sizeof(int32_t), ne_get_rows*sizeof(int32_t), ne_get_rows*sizeof(int32_t),
        ne10*ts_src1_sorted, ne_get_rows*ne10*ts_src1_sorted, ne_get_rows*ne10*ts_src1_sorted, stream);
    CUDA_CHECK(cudaGetLastError());

    char * src1_data_cur = (char *) src1_sorted.ptr;
    char *  dst_data_cur = (char *)  dst_sorted.ptr;
    for (int64_t i02 = 0; i02 < ne02; ++i02) {
        if (tokens_per_expert[i02] == 0) {
            continue;
        }

        ggml_tensor src0_slice = *src0;
        src0_slice.ne[2]    = 1;
        src0_slice.nb[3]    = src0_slice.nb[2];
        src0_slice.op       = GGML_OP_VIEW;
        src0_slice.view_src = dst->src[0]; // non-const pointer to src0
        src0_slice.data     = (char *) src0->data + i02*nb02;

        ggml_tensor src1_slice;
        memset(&src1_slice, 0, sizeof(src1_slice));
        src1_slice.buffer = src1->buffer;
        src1_slice.type   = type_src1_sorted;
        src1_slice.ne[0]  = ne10;
        src1_slice.ne[1]  = tokens_per_expert[i02];
        src1_slice.ne[2]  = 1;
        src1_slice.ne[3]  = 1;
        src1_slice.nb[0]  = ts_src1_sorted;
        src1_slice.nb[1]  = src1_slice.ne[0] * src1_slice.nb[0];
        src1_slice.nb[2]  = src1_slice.ne[1] * src1_slice.nb[1];
        src1_slice.nb[3]  = src1_slice.ne[2] * src1_slice.nb[2];
        src1_slice.data   = src1_data_cur;

        ggml_tensor dst_slice;
        memset(&dst_slice, 0, sizeof(dst_slice));
        dst_slice.buffer = dst->buffer;
        dst_slice.type   = type_dst_sorted;
        dst_slice.ne[0]  = ne0;
        dst_slice.ne[1]  = tokens_per_expert[i02];
        dst_slice.ne[2]  = 1;
        dst_slice.ne[3]  = 1;
        dst_slice.nb[0]  = ts_dst_sorted;
        dst_slice.nb[1]  = dst_slice.ne[0] * dst_slice.nb[0];
        dst_slice.nb[2]  = dst_slice.ne[1] * dst_slice.nb[1];
        dst_slice.nb[3]  = dst_slice.ne[2] * dst_slice.nb[2];
        dst_slice.data   = dst_data_cur;

        ggml_cuda_mul_mat(ctx, &src0_slice, &src1_slice, &dst_slice);
        CUDA_CHECK(cudaGetLastError());

        src1_data_cur += src1_slice.nb[2];
        dst_data_cur  +=  dst_slice.nb[2];
    }

    get_rows_cuda(dst_sorted.ptr, type_dst_sorted, ids_from_sorted, dst->data, dst->type,
        ne0, ne0*ts_dst_sorted, ne_get_rows*ne0*ts_dst_sorted, ne_get_rows*ne0*ts_dst_sorted,
        ne_get_rows, 1, 1, sizeof(int32_t), ne_get_rows*sizeof(int32_t), ne_get_rows*sizeof(int32_t),
        nb1, nb2, nb3, stream);
}

static bool ggml_cuda_compute_forward(ggml_backend_cuda_context & ctx, struct ggml_tensor * dst) {
    switch (dst->op) {
        case GGML_OP_ARGMAX:
            ggml_cuda_argmax(ctx, dst);
            break;
        case GGML_OP_COUNT_EQUAL:
            ggml_cuda_count_equal(ctx, dst);
            break;
        case GGML_OP_REPEAT:
            ggml_cuda_op_repeat(ctx, dst);
            break;
        case GGML_OP_REPEAT_BACK:
            ggml_cuda_op_repeat_back(ctx, dst);
            break;
        case GGML_OP_GET_ROWS:
            ggml_cuda_op_get_rows(ctx, dst);
            break;
        case GGML_OP_GET_ROWS_BACK:
            ggml_cuda_op_get_rows_back(ctx, dst);
            break;
        case GGML_OP_SET_ROWS:
            ggml_cuda_op_set_rows(ctx, dst);
            break;
        case GGML_OP_SET:
            ggml_cuda_op_set(ctx, dst);
            break;
        case GGML_OP_DUP:
            ggml_cuda_dup(ctx, dst);
            break;
        case GGML_OP_CPY:
            ggml_cuda_cpy(ctx, dst->src[0], dst->src[1]);
            break;
        case GGML_OP_CONT:
            ggml_cuda_dup(ctx, dst);
            break;
        case GGML_OP_ADD:
        case GGML_OP_ADD1: // TODO: more efficient implementation
            ggml_cuda_op_add(ctx, dst);
            break;
        case GGML_OP_ADD_ID:
            ggml_cuda_op_add_id(ctx, dst);
            break;
        case GGML_OP_SUB:
            ggml_cuda_op_sub(ctx, dst);
            break;
        case GGML_OP_ACC:
            ggml_cuda_op_acc(ctx, dst);
            break;
        case GGML_OP_MUL:
            ggml_cuda_op_mul(ctx, dst);
            break;
        case GGML_OP_DIV:
            ggml_cuda_op_div(ctx, dst);
            break;
        case GGML_OP_UNARY:
            switch (ggml_get_unary_op(dst)) {
                case GGML_UNARY_OP_ABS:
                    ggml_cuda_op_abs(ctx, dst);
                    break;
                case GGML_UNARY_OP_SGN:
                    ggml_cuda_op_sgn(ctx, dst);
                    break;
                case GGML_UNARY_OP_NEG:
                    ggml_cuda_op_neg(ctx, dst);
                    break;
                case GGML_UNARY_OP_STEP:
                    ggml_cuda_op_step(ctx, dst);
                    break;
                case GGML_UNARY_OP_GELU:
                    ggml_cuda_op_gelu(ctx, dst);
                    break;
                case GGML_UNARY_OP_SILU:
                    ggml_cuda_op_silu(ctx, dst);
                    break;
                case GGML_UNARY_OP_GELU_ERF:
                    ggml_cuda_op_gelu_erf(ctx, dst);
                    break;
                case GGML_UNARY_OP_GELU_QUICK:
                    ggml_cuda_op_gelu_quick(ctx, dst);
                    break;
                case GGML_UNARY_OP_TANH:
                    ggml_cuda_op_tanh(ctx, dst);
                    break;
                case GGML_UNARY_OP_RELU:
                    ggml_cuda_op_relu(ctx, dst);
                    break;
                case GGML_UNARY_OP_SIGMOID:
                    ggml_cuda_op_sigmoid(ctx, dst);
                    break;
                case GGML_UNARY_OP_HARDSIGMOID:
                    ggml_cuda_op_hardsigmoid(ctx, dst);
                    break;
                case GGML_UNARY_OP_HARDSWISH:
                    ggml_cuda_op_hardswish(ctx, dst);
                    break;
                case GGML_UNARY_OP_EXP:
                    ggml_cuda_op_exp(ctx, dst);
                    break;
                case GGML_UNARY_OP_ELU:
                    ggml_cuda_op_elu(ctx, dst);
                    break;
                case GGML_UNARY_OP_XIELU:
                    ggml_cuda_op_xielu(ctx, dst);
                    break;
                case GGML_UNARY_OP_FLOOR:
                    ggml_cuda_op_floor(ctx, dst);
                    break;
                case GGML_UNARY_OP_CEIL:
                    ggml_cuda_op_ceil(ctx, dst);
                    break;
                case GGML_UNARY_OP_ROUND:
                    ggml_cuda_op_round(ctx, dst);
                    break;
                case GGML_UNARY_OP_TRUNC:
                    ggml_cuda_op_trunc(ctx, dst);
                    break;
                case GGML_UNARY_OP_EXPM1:
                    ggml_cuda_op_expm1(ctx, dst);
                    break;
                case GGML_UNARY_OP_SOFTPLUS:
                    ggml_cuda_op_softplus(ctx, dst);
                    break;
                default:
                    return false;
            }
            break;
        case GGML_OP_GLU:
            switch (ggml_get_glu_op(dst)) {
                case GGML_GLU_OP_REGLU:
                    ggml_cuda_op_reglu(ctx, dst);
                    break;
                case GGML_GLU_OP_GEGLU:
                    ggml_cuda_op_geglu(ctx, dst);
                    break;
                case GGML_GLU_OP_SWIGLU:
                    ggml_cuda_op_swiglu(ctx, dst);
                    break;
                case GGML_GLU_OP_SWIGLU_OAI:
                    ggml_cuda_op_swiglu_oai(ctx, dst);
                    break;
                case GGML_GLU_OP_GEGLU_ERF:
                    ggml_cuda_op_geglu_erf(ctx, dst);
                    break;
                case GGML_GLU_OP_GEGLU_QUICK:
                    ggml_cuda_op_geglu_quick(ctx, dst);
                    break;
                case GGML_GLU_OP_SWIGLU_CLAMP:
                    ggml_cuda_op_swiglu_clamp(ctx, dst);
                    break;
                default:
                    return false;
            }
            break;
        case GGML_OP_NORM:
            ggml_cuda_op_norm(ctx, dst);
            break;
        case GGML_OP_GROUP_NORM:
            ggml_cuda_op_group_norm(ctx, dst);
            break;
        case GGML_OP_L2_NORM:
            ggml_cuda_op_l2_norm(ctx, dst);
            break;
        case GGML_OP_CONCAT:
            ggml_cuda_op_concat(ctx, dst);
            break;
        case GGML_OP_UPSCALE:
            ggml_cuda_op_upscale(ctx, dst);
            break;
        case GGML_OP_PAD:
            ggml_cuda_op_pad(ctx, dst);
            break;
        case GGML_OP_PAD_REFLECT_1D:
            ggml_cuda_op_pad_reflect_1d(ctx, dst);
            break;
        case GGML_OP_ARANGE:
            ggml_cuda_op_arange(ctx, dst);
            break;
        case GGML_OP_TIMESTEP_EMBEDDING:
            ggml_cuda_op_timestep_embedding(ctx, dst);
            break;
        case GGML_OP_LEAKY_RELU:
            ggml_cuda_op_leaky_relu(ctx, dst);
            break;
        case GGML_OP_SILU_BACK:
            ggml_cuda_op_silu_back(ctx, dst);
            break;
        case GGML_OP_RMS_NORM:
            ggml_cuda_op_rms_norm(ctx, dst);
            break;
        case GGML_OP_RMS_NORM_BACK:
            ggml_cuda_op_rms_norm_back(ctx, dst);
            break;
        case GGML_OP_MUL_MAT:
            ggml_cuda_mul_mat(ctx, dst->src[0], dst->src[1], dst);
            break;
        case GGML_OP_MUL_MAT_ID:
            ggml_cuda_mul_mat_id(ctx, dst);
            break;
        case GGML_OP_OUT_PROD:
            ggml_cuda_out_prod(ctx, dst);
            break;
        case GGML_OP_SCALE:
            ggml_cuda_op_scale(ctx, dst);
            break;
        case GGML_OP_SQR:
            ggml_cuda_op_sqr(ctx, dst);
            break;
        case GGML_OP_SQRT:
            ggml_cuda_op_sqrt(ctx, dst);
            break;
        case GGML_OP_SIN:
            ggml_cuda_op_sin(ctx, dst);
            break;
        case GGML_OP_COS:
            ggml_cuda_op_cos(ctx, dst);
            break;
        case GGML_OP_CLAMP:
            ggml_cuda_op_clamp(ctx, dst);
            break;
        case GGML_OP_LOG:
            ggml_cuda_op_log(ctx, dst);
            break;
        case GGML_OP_NONE:
        case GGML_OP_RESHAPE:
        case GGML_OP_VIEW:
        case GGML_OP_PERMUTE:
        case GGML_OP_TRANSPOSE:
                break;
        case GGML_OP_DIAG:
            ggml_cuda_op_diag(ctx, dst);
            break;
        case GGML_OP_DIAG_MASK_INF:
            ggml_cuda_op_diag_mask_inf(ctx, dst);
            break;
        case GGML_OP_SOFT_MAX:
            ggml_cuda_op_soft_max(ctx, dst);
            break;
        case GGML_OP_SOFT_MAX_BACK:
            ggml_cuda_op_soft_max_back(ctx, dst);
            break;
        case GGML_OP_ROPE:
            ggml_cuda_op_rope(ctx, dst);
            break;
        case GGML_OP_ROPE_BACK:
            ggml_cuda_op_rope_back(ctx, dst);
            break;
        case GGML_OP_ROLL:
            ggml_cuda_op_roll(ctx, dst);
            break;
        case GGML_OP_IM2COL:
            ggml_cuda_op_im2col(ctx, dst);
            break;
        case GGML_OP_IM2COL_3D:
            ggml_cuda_op_im2col_3d(ctx, dst);
            break;
        case GGML_OP_CONV_2D:
            ggml_cuda_op_conv2d(ctx, dst);
            break;
        case GGML_OP_CONV_2D_DW:
            ggml_cuda_op_conv2d_dw(ctx, dst);
            break;
        case GGML_OP_CONV_TRANSPOSE_2D:
            ggml_cuda_conv_2d_transpose_p0(ctx, dst);
            break;
        case GGML_OP_CONV_TRANSPOSE_1D:
            ggml_cuda_op_conv_transpose_1d(ctx,dst);
            break;
        case GGML_OP_COL2IM_1D:
            ggml_cuda_op_col2im_1d(ctx, dst);
            break;
        case GGML_OP_POOL_2D:
            ggml_cuda_op_pool2d(ctx, dst);
            break;
        case GGML_OP_POOL_1D:
            ggml_cuda_op_pool1d(ctx, dst);
            break;
        case GGML_OP_SUM:
            ggml_cuda_op_sum(ctx, dst);
            break;
        case GGML_OP_CUMSUM:
            ggml_cuda_op_cumsum(ctx, dst);
            break;
        case GGML_OP_SUM_ROWS:
            ggml_cuda_op_sum_rows(ctx, dst);
            break;
        case GGML_OP_MEAN:
            ggml_cuda_op_mean(ctx, dst);
            break;
        case GGML_OP_SSM_CONV:
            ggml_cuda_op_ssm_conv(ctx, dst);
            break;
        case GGML_OP_SSM_SCAN:
            ggml_cuda_op_ssm_scan(ctx, dst);
            break;
        case GGML_OP_TOP_K:
            ggml_cuda_op_top_k(ctx, dst);
            break;
        case GGML_OP_ARGSORT:
            ggml_cuda_op_argsort(ctx, dst);
            break;
        case GGML_OP_FLASH_ATTN_EXT:
            ggml_cuda_flash_attn_ext(ctx, dst);
            break;
        case GGML_OP_CROSS_ENTROPY_LOSS:
            ggml_cuda_cross_entropy_loss(ctx, dst);
            break;
        case GGML_OP_TRI:
            ggml_cuda_op_tri(ctx, dst);
            break;
        case GGML_OP_RWKV_WKV6:
            ggml_cuda_op_rwkv_wkv6(ctx, dst);
            break;
        case GGML_OP_GATED_LINEAR_ATTN:
            ggml_cuda_op_gated_linear_attn(ctx, dst);
            break;
        case GGML_OP_GATED_DELTA_NET:
            ggml_cuda_op_gated_delta_net(ctx, dst);
            break;
        case GGML_OP_DSV4_HC_COMB:
            ggml_cuda_op_dsv4_hc_comb(ctx, dst);
            break;
        case GGML_OP_DSV4_HC_PRE:
            ggml_cuda_op_dsv4_hc_pre(ctx, dst);
            break;
        case GGML_OP_DSV4_HC_POST:
            ggml_cuda_op_dsv4_hc_post(ctx, dst);
            break;
        case GGML_OP_RWKV_WKV7:
            ggml_cuda_op_rwkv_wkv7(ctx, dst);
            break;
        case GGML_OP_CROSS_ENTROPY_LOSS_BACK:
            ggml_cuda_cross_entropy_loss_back(ctx, dst);
            break;
        case GGML_OP_OPT_STEP_ADAMW:
            ggml_cuda_opt_step_adamw(ctx, dst);
            break;
        case GGML_OP_OPT_STEP_SGD:
            ggml_cuda_opt_step_sgd(ctx, dst);
            break;
        case GGML_OP_SOLVE_TRI:
            ggml_cuda_op_solve_tri(ctx, dst);
            break;
        case GGML_OP_FILL:
            ggml_cuda_op_fill(ctx, dst);
            break;
        case GGML_OP_LIGHTNING_INDEXER:
            ggml_cuda_lightning_indexer(ctx, dst);
            break;
        default:
            return false;
    }

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        GGML_LOG_ERROR("%s: %s failed\n", __func__, ggml_op_desc(dst));
        CUDA_CHECK(err);
    }

    return true;
}

////////////////////////////////////////////////////////////////////////////////

// Q122 Hybrid MMID bridge. The graph owns a single CPU MUL_MAT_ID node;
// this helper reuses the existing HIP MMVQ + HotExpert tables for resident
// experts while CPU threads calculate misses in parallel.
struct q122_ep2_slot_state {
    int expert = -1;
    void * gate = nullptr;
    void * up = nullptr;
    void * down = nullptr;
    size_t gate_bytes = 0;
    size_t up_bytes = 0;
    size_t down_bytes = 0;
    uint64_t last_use = 0;
    uint16_t dyn_hits = 0;
    bool protected_hot = false;
    bool ready = false;
    // Predictive L2: a staging slot is not visible to ownership until the async
    // H2D event completes. This preserves exact routing/correctness on a late prefetch.
    bool prefetch_pending = false;
    bool prefetched = false;
    bool pending_predictive = false;
    int pending_expert = -1;
    cudaEvent_t prefetch_done = nullptr;
    // 0 = no background copy, 1 = queued/not yet event-recorded, 2 = event recorded.
    std::atomic<int> bg_copy_state{0};
};
static constexpr int Q122_EP2_MAX_SLOTS = 160;
static constexpr int Q122_EP2_MAX_ACTIVE = 8;

struct q122_ep2_pinned_stage {
    unsigned char * host = nullptr;
    size_t cap = 0;
    cudaEvent_t done = nullptr;
    bool busy = false;
};
static constexpr int Q122_EP2_PINNED_RING_MAX = 8;

static constexpr int Q122_EP2_L3_HOST_MAX = 16;
struct q122_ep2_l3_host_layer {
    unsigned char * host = nullptr;
    unsigned char * dev = nullptr;
    size_t bytes = 0;
    size_t stride = 0;
    size_t gate_bytes = 0;
    size_t up_bytes = 0;
    size_t down_bytes = 0;
    int count = 0;
    int experts[Q122_EP2_L3_HOST_MAX] = {-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1};
};

struct q122_hybrid_cuda_state {
    std::mutex mutex;
    ggml_backend_cuda_context * ctx = nullptr;
    void * d_src1 = nullptr;
    void * d_ids = nullptr;
    void * d_dst = nullptr;
    void * d_full_gate = nullptr;
    void * d_full_up = nullptr;
    void * d_full_act = nullptr;
    void * d_spill_w = nullptr;
    void * d_spill_src = nullptr;
    float * h_spill_src_pinned = nullptr;
    void * d_spill_ids = nullptr;
    void * d_spill_gate = nullptr;
    void * d_spill_up = nullptr;
    void * d_spill_act = nullptr;
    void * d_spill_out = nullptr;
    float * h_spill_out = nullptr;
    float * h_dst = nullptr;
    float * h_deferred = nullptr;
    float * h_lookahead = nullptr;
    size_t src1_cap = 0;
    size_t ids_cap = 0;
    size_t dst_cap = 0;
    size_t full_gate_cap = 0;
    size_t full_up_cap = 0;
    size_t full_act_cap = 0;
    size_t spill_w_cap = 0;
    size_t spill_src_cap = 0;
    size_t h_spill_src_pinned_cap = 0;
    size_t spill_ids_cap = 0;
    size_t spill_gate_cap = 0;
    size_t spill_up_cap = 0;
    size_t spill_act_cap = 0;
    size_t spill_out_cap = 0;
    size_t h_spill_out_cap = 0;
    size_t h_dst_cap = 0;
    size_t h_deferred_cap = 0;
    size_t h_lookahead_cap = 0;
    cudaEvent_t done = nullptr;
    cudaEvent_t lookahead_done = nullptr;
    cudaEvent_t prof_begin = nullptr;
    cudaEvent_t prof_end = nullptr;
    bool pending = false;
    ggml_tensor * pending_dst = nullptr;
    int pending_kind = 0;
    int pending_layer = -1;
    bool deferred_gate = false;
    ggml_tensor * deferred_dst = nullptr;
    int deferred_layer = -1;
    bool lookahead_up_valid = false;
    int lookahead_layer = -1;
    bool pending_lookahead = false;
    bool full_gate_valid = false;
    bool full_up_valid = false;
    bool full_up_parallel = false;
    bool full_fused_gu = false;
    cudaEvent_t full_input_ready = nullptr;
    cudaEvent_t full_up_done = nullptr;
    cudaEvent_t spill_done = nullptr;
    // Phase3C Expert Parallel prototype: optional private CUDA/HIP backend on a
    // second accelerator. It is not registered with the model scheduler; only
    // CURRENT_SPILL expert work uses it.
    ggml_backend_t spill_backend = nullptr;
    ggml_backend_cuda_context * spill_ctx = nullptr;
    int spill_device = -1;
    std::array<std::array<q122_ep2_slot_state, Q122_EP2_MAX_SLOTS>, 48> ep2_cache{};
    std::array<void *, 48> ep2_slab_gate{};
    std::array<void *, 48> ep2_slab_up{};
    std::array<void *, 48> ep2_slab_down{};
    std::array<size_t, 48> ep2_slab_gate_bytes{};
    std::array<size_t, 48> ep2_slab_up_bytes{};
    std::array<size_t, 48> ep2_slab_down_bytes{};
    std::array<std::array<uint64_t, 8>, 48> ep2_profile_mask{};
    std::array<bool, 48> ep2_profile_ready{};
    std::array<std::array<uint8_t, 512>, 48> ep2_seen{};
    uint64_t ep2_cache_hits = 0;
    uint64_t ep2_cache_misses = 0;
    uint64_t ep2_cache_h2d_bytes = 0;
    uint64_t ep2_clock = 0;
    std::array<int, 48> ep2_static_count{};
    std::array<int, 48> ep2_alloc_slots{};
    uint64_t ep2_dyn_epoch = UINT64_MAX;
    int ep2_dyn_swaps_epoch = 0;
    uint64_t ep2_dyn_swaps_total = 0;
    uint64_t ep2_route_calls = 0;

    // Predictive L2 state. Transitions are allocated lazily per source layer:
    // [source expert][next-layer expert] saturated uint16 co-occurrence counts.
    std::array<std::vector<uint16_t>, 48> ep2_transition{};
    int ep2_prev_layer = -1;
    int ep2_prev_route[Q122_EP2_MAX_ACTIVE] = {-1,-1,-1,-1,-1,-1,-1,-1};
    int ep2_prev_count = 0;
    std::array<const ggml_tensor *, 48> ep2_gate_weight{};
    std::array<const ggml_tensor *, 48> ep2_up_weight{};
    std::array<const ggml_tensor *, 48> ep2_down_weight{};
    uint64_t ep2_predict_token = 0;
    int ep2_predict_issued_this_token = 0;
    uint64_t ep2_predict_issued = 0;
    uint64_t ep2_predict_published = 0;
    uint64_t ep2_predict_hits = 0;
    uint64_t ep2_predict_late = 0;
    uint64_t ep2_predict_wasted = 0;
    uint64_t ep2_predict_h2d_bytes = 0;
    uint64_t ep2_async_admit_issued = 0;
    uint64_t ep2_async_admit_published = 0;
    uint64_t ep2_async_admit_late = 0;
    uint64_t ep2_async_admit_h2d_bytes = 0;
    std::array<q122_ep2_pinned_stage, Q122_EP2_PINNED_RING_MAX> ep2_pinned_ring{};
    int ep2_pinned_ring_cursor = 0;
    uint64_t ep2_pinned_ring_used = 0;
    uint64_t ep2_pinned_ring_busy_skip = 0;
    uint64_t ep2_pinned_stage_bytes = 0;
    std::array<q122_ep2_l3_host_layer, 48> ep2_l3_host{};
    uint64_t ep2_l3_host_hits = 0;
    uint64_t ep2_l3_host_layers = 0;
    uint64_t ep2_l3_host_bytes = 0;

    // EPLB steal: tiny per-layer device bitmask on GPU0. A set bit means that
    // this token's duplicated resident expert is owned by GPU1 instead.
    std::array<void *, 48> ep2_steal_mask_device{};
    alignas(64) uint64_t ep2_steal_mask_host[48][8] = {};
    uint64_t ep2_steal_layers = 0;
    uint64_t ep2_steal_experts = 0;

    bool spill_active = false;
    bool ep2_mtp_only = false;
    int spill_layer = -1;
    int spill_expert = -1;
    int spill_pos = -1;
    int spill_rows = 1;
    int spill_pos_rows[4] = {-1, -1, -1, -1};
    int spill_count = 0;
    int spill_experts[Q122_EP2_MAX_ACTIVE] = {-1,-1,-1,-1,-1,-1,-1,-1};
    int spill_positions[Q122_EP2_MAX_ACTIVE] = {-1,-1,-1,-1,-1,-1,-1,-1};
    uint64_t spill_layers = 0;
    uint64_t spill_bytes = 0;
    uint64_t spill_wait_us = 0;
    int full_layer = -1;
    size_t full_mid_bytes = 0;
    uint64_t starts = 0;
    uint64_t prof_calls = 0;
    uint64_t prof_ready_at_finish = 0;
    uint64_t prof_start_us = 0;
    uint64_t prof_wait_us = 0;
    uint64_t prof_merge_us = 0;
    uint64_t prof_calls_lk[48][5] = {};
    uint64_t prof_ready_lk[48][5] = {};
    uint64_t prof_wait_us_lk[48][5] = {};
    uint64_t prof_gpu_us_lk[48][5] = {};
    bool compact_active = false;
    int compact_count = 0;
    int compact_pos[16] = {-1,-1,-1,-1,-1,-1,-1,-1};
    alignas(64) int32_t compact_ids_host[16] = {-1,-1,-1,-1,-1,-1,-1,-1};
    size_t compact_row_bytes = 0;
};

static q122_hybrid_cuda_state g_q122_hybrid_cuda;

static bool q122_hybrid_requested() {
    const char * v = std::getenv("Q122_HYBRID_MMID");
    return v && std::strcmp(v, "1") == 0;
}

static bool q122_hybrid_full_layer_requested() {
    static const bool enabled = [] {
        const char * v = std::getenv("Q122_HYBRID_FULL_LAYER");
        return v && std::strcmp(v, "1") == 0;
    }();
    return enabled;
}

static bool q122_hybrid_full_compact_requested() {
    static const bool enabled = [] {
        const char * v = std::getenv("Q122_HYBRID_FULL_COMPACT");
        return v && std::strcmp(v, "1") == 0;
    }();
    return enabled;
}

static bool q122_hybrid_full_par_up_requested() {
    static const bool enabled = [] {
        const char * v = std::getenv("Q122_HYBRID_FULL_PAR_UP");
        return v && std::strcmp(v, "1") == 0;
    }();
    return enabled;
}

static bool q122_hybrid_full_fused_gu_requested() {
    static const bool enabled = [] {
        const char * v = std::getenv("Q122_HYBRID_FULL_FUSED_GU");
        return v && std::strcmp(v, "1") == 0;
    }();
    return enabled;
}

static bool q122_hybrid_mtp_fused_gu_requested() {
    static const bool enabled = [] {
        const char * v = std::getenv("Q122_HYBRID_MTP_FUSED_GU");
        return v && std::strcmp(v, "1") == 0;
    }();
    return enabled;
}

static bool q122_hybrid_current_spill_requested() {
    static const bool enabled = [] {
        const char * v = std::getenv("Q122_HYBRID_CURRENT_SPILL");
        return v && std::strcmp(v, "1") == 0;
    }();
    return enabled;
}

static int q122_hybrid_spill_device_requested() {
    static const int device = [] {
        const char * v = std::getenv("Q122_HYBRID_SPILL_DEVICE");
        return v && *v ? std::max(0, std::atoi(v)) : 0;
    }();
    return device;
}

static bool q122_ep2_persist_requested() {
    static const bool enabled = [] {
        const char * v = std::getenv("Q122_EP2_PERSIST");
        return v && std::strcmp(v, "1") == 0;
    }();
    return enabled;
}

static bool q122_ep2_static_requested() {
    static const bool enabled = [] {
        const char * v = std::getenv("Q122_EP2_STATIC");
        return v && std::strcmp(v, "1") == 0;
    }();
    return enabled;
}

static bool q122_ep2_multi_requested() {
    static const bool enabled = [] {
        const char * v = std::getenv("Q122_EP2_MULTI");
        return v && std::strcmp(v, "1") == 0;
    }();
    return enabled;
}

static bool q122_ep2_batched_requested() {
    static const bool enabled = [] {
        const char * v = std::getenv("Q122_EP2_BATCHED");
        return v && std::strcmp(v, "1") == 0;
    }();
    return enabled;
}

static bool q122_ep2_fused_gu_requested() {
    static const bool enabled = [] {
        const char * v = std::getenv("Q122_EP2_FUSED_GU");
        return v && std::strcmp(v, "1") == 0;
    }();
    return enabled;
}

static int q122_ep2_dynamic_tail_requested() {
    static const int value = [] { const char * v = std::getenv("Q122_EP2_DYNAMIC_TAIL"); return std::clamp(v && *v ? std::atoi(v) : 0, 0, 32); }();
    return value;
}
static int q122_ep2_dynamic_admit_hits_requested() {
    static const int value = [] { const char * v = std::getenv("Q122_EP2_DYNAMIC_ADMIT_HITS"); return std::clamp(v && *v ? std::atoi(v) : 4, 1, 255); }();
    return value;
}
static int q122_ep2_dynamic_interval_requested() {
    static const int value = [] { const char * v = std::getenv("Q122_EP2_DYNAMIC_INTERVAL"); return std::clamp(v && *v ? std::atoi(v) : 64, 1, 4096); }();
    return value;
}
static int q122_ep2_dynamic_max_swaps_requested() {
    static const int value = [] { const char * v = std::getenv("Q122_EP2_DYNAMIC_MAX_SWAPS"); return std::clamp(v && *v ? std::atoi(v) : 4, 0, 64); }();
    return value;
}
static uint64_t q122_ep2_dynamic_fast_until_requested() {
    static const uint64_t value = [] { const char * v = std::getenv("Q122_EP2_DYNAMIC_FAST_UNTIL"); return v && *v ? std::strtoull(v, nullptr, 10) : 0ull; }();
    return value;
}
static int q122_ep2_dynamic_fast_swaps_requested() {
    static const int value = [] { const char * v = std::getenv("Q122_EP2_DYNAMIC_FAST_SWAPS"); return std::clamp(v && *v ? std::atoi(v) : q122_ep2_dynamic_max_swaps_requested(), 0, 64); }();
    return value;
}

static uint64_t q122_ep2_dynamic_freeze_after_requested() {
    static const uint64_t value = [] {
        const char * v = std::getenv("Q122_EP2_DYNAMIC_FREEZE_AFTER");
        return (v && *v) ? std::strtoull(v, nullptr, 10) : 0ULL;
    }();
    return value;
}

static bool q122_ep2_predict_requested() {
    static const bool enabled = [] { const char * v = std::getenv("Q122_EP2_PREDICT"); return v && std::strcmp(v, "1") == 0; }();
    return enabled;
}
static int q122_ep2_predict_slots_requested() {
    static const int value = [] { const char * v = std::getenv("Q122_EP2_PREDICT_SLOTS"); return std::clamp(v && *v ? std::atoi(v) : 4, 1, 16); }();
    return value;
}
static int q122_ep2_predict_max_per_token_requested() {
    static const int value = [] { const char * v = std::getenv("Q122_EP2_PREDICT_MAX_PER_TOKEN"); return std::clamp(v && *v ? std::atoi(v) : 4, 0, 32); }();
    return value;
}
static int q122_ep2_predict_warmup_requested() {
    static const int value = [] { const char * v = std::getenv("Q122_EP2_PREDICT_WARMUP"); return std::clamp(v && *v ? std::atoi(v) : 32, 0, 4096); }();
    return value;
}
static int q122_ep2_predict_min_score_requested() {
    static const int value = [] { const char * v = std::getenv("Q122_EP2_PREDICT_MIN_SCORE"); return std::clamp(v && *v ? std::atoi(v) : 8, 1, 65535); }();
    return value;
}
static int q122_ep2_predict_margin_pct_requested() {
    static const int value = [] { const char * v = std::getenv("Q122_EP2_PREDICT_MARGIN_PCT"); return std::clamp(v && *v ? std::atoi(v) : 100, 100, 300); }();
    return value;
}
static bool q122_ep2_async_admit_requested() {
    static const bool enabled = [] { const char * v = std::getenv("Q122_EP2_ASYNC_ADMIT"); return v && std::strcmp(v, "1") == 0; }();
    return enabled;
}
static bool q122_ep2_slru_requested() {
    static const bool enabled = [] { const char * v = std::getenv("Q122_EP2_SLRU"); return v && std::strcmp(v, "1") == 0; }();
    return enabled;
}
static int q122_ep2_slru_protected_requested() {
    static const int value = [] { const char * v = std::getenv("Q122_EP2_SLRU_PROTECTED"); return std::clamp(v && *v ? std::atoi(v) : 8, 1, 32); }();
    return value;
}
static int q122_ep2_slru_promote_hits_requested() {
    static const int value = [] { const char * v = std::getenv("Q122_EP2_SLRU_PROMOTE_HITS"); return std::clamp(v && *v ? std::atoi(v) : 2, 1, 32); }();
    return value;
}
static bool q122_ep2_prefill_warmstart_requested() {
    static const bool enabled = [] { const char * v = std::getenv("Q122_EP2_PREFILL_WARMSTART"); return v && std::strcmp(v, "1") == 0; }();
    return enabled;
}
static int q122_ep2_prefill_recent_rows_requested() {
    static const int value = [] { const char * v = std::getenv("Q122_EP2_PREFILL_RECENT_ROWS"); return std::clamp(v && *v ? std::atoi(v) : 64, 4, 1024); }();
    return value;
}
static bool q122_ep2_steal_requested() {
    static const bool enabled = [] { const char * v = std::getenv("Q122_EP2_STEAL"); return v && std::strcmp(v, "1") == 0; }();
    return enabled;
}
static int q122_ep2_steal_max_requested() {
    static const int value = [] { const char * v = std::getenv("Q122_EP2_STEAL_MAX"); return std::clamp(v && *v ? std::atoi(v) : 1, 0, 4); }();
    return value;
}

static bool q122_ep2_profile_only_requested() {
    static const bool enabled = [] {
        const char * v = std::getenv("Q122_EP2_PROFILE_ONLY");
        return v && std::strcmp(v, "1") == 0;
    }();
    return enabled;
}

static int q122_ep2_profile_start_requested(int layer) {
    static const int fallback = [] {
        const char * v = std::getenv("Q122_EP2_PROFILE_START");
        return std::clamp(v && *v ? std::atoi(v) : 16, 0, 511);
    }();
    static const std::array<int, 48> per_layer = [] {
        std::array<int, 48> out{};
        out.fill(-1);
        const char * spec = std::getenv("Q122_EP2_PROFILE_START_LAYER");
        if (!spec || !*spec) return out;
        const char * p = spec;
        while (*p) {
            while (*p == ' ' || *p == ',') ++p;
            if (!*p) break;
            char * end = nullptr;
            long l = std::strtol(p, &end, 10);
            if (end == p || *end != ':') break;
            p = end + 1;
            long v = std::strtol(p, &end, 10);
            if (end == p) break;
            if (l >= 0 && l < 48) out[size_t(l)] = int(std::clamp(v, 0L, 511L));
            p = end;
        }
        return out;
    }();
    if (layer >= 0 && layer < 48 && per_layer[size_t(layer)] >= 0) return per_layer[size_t(layer)];
    return fallback;
}

static int q122_ep2_profile_count_requested(int layer) {
    static const int fallback = [] {
        const char * v = std::getenv("Q122_EP2_PROFILE_COUNT");
        return std::clamp(v && *v ? std::atoi(v) : 16, 1, Q122_EP2_MAX_SLOTS);
    }();
    static const std::array<int, 48> per_layer = [] {
        std::array<int, 48> out{};
        out.fill(-1);
        const char * spec = std::getenv("Q122_EP2_PROFILE_COUNT_LAYER");
        if (!spec || !*spec) return out;
        const char * p = spec;
        while (*p) {
            while (*p == ' ' || *p == ',') ++p;
            if (!*p) break;
            char * end = nullptr;
            long l = std::strtol(p, &end, 10);
            if (end == p || *end != ':') break;
            p = end + 1;
            long v = std::strtol(p, &end, 10);
            if (end == p) break;
            if (l >= 0 && l < 48) out[size_t(l)] = int(std::clamp(v, 1L, long(Q122_EP2_MAX_SLOTS)));
            p = end;
        }
        return out;
    }();
    if (layer >= 0 && layer < 48 && per_layer[size_t(layer)] > 0) return per_layer[size_t(layer)];
    return fallback;
}

static void q122_ep2_profile_prepare(q122_hybrid_cuda_state & st, int layer) {
    if (layer < 0 || layer >= 48 || st.ep2_profile_ready[size_t(layer)]) return;
    auto & mask = st.ep2_profile_mask[size_t(layer)];
    mask.fill(0);
    const int start = q122_ep2_profile_start_requested(layer);
    const int count = q122_ep2_profile_count_requested(layer);
    for (int r = start; r < start + count && r < 512; ++r) {
        const int e = ggml_cuda_hotexpert_ranked_expert(layer, r);
        if (e >= 0 && e < 512) mask[size_t(e >> 6)] |= uint64_t(1) << (e & 63);
    }
    st.ep2_profile_ready[size_t(layer)] = true;
}

static bool q122_ep2_profile_contains(q122_hybrid_cuda_state & st, int layer, int expert) {
    if (!q122_ep2_profile_only_requested()) return true;
    if (layer < 0 || layer >= 48 || expert < 0 || expert >= 512) return false;
    q122_ep2_profile_prepare(st, layer);
    const auto & mask = st.ep2_profile_mask[size_t(layer)];
    return (mask[size_t(expert >> 6)] & (uint64_t(1) << (expert & 63))) != 0;
}

static int q122_ep2_slots_requested();

static int q122_ep2_admit_hits_requested() {
    static const int value = [] {
        const char * v = std::getenv("Q122_EP2_ADMIT_HITS");
        return std::clamp(v && *v ? std::atoi(v) : 1, 1, 8);
    }();
    return value;
}

static uint64_t q122_ep2_admit_fast_after_requested() {
    static const uint64_t value = [] {
        const char * v = std::getenv("Q122_EP2_ADMIT_FAST_AFTER");
        return v && *v ? uint64_t(std::max(0, std::atoi(v))) : uint64_t(0);
    }();
    return value;
}

static bool q122_ep2_candidate_admitted(q122_hybrid_cuda_state & st, int layer, int expert) {
    if (layer < 0 || layer >= 48 || expert < 0 || expert >= 512) return false;
    const int slots = q122_ep2_slots_requested();
    for (int i = 0; i < slots; ++i) {
        const auto & c = st.ep2_cache[size_t(layer)][size_t(i)];
        if (c.ready && c.expert == expert) return true;
    }
    int need = q122_ep2_admit_hits_requested();
    const uint64_t fast_after = q122_ep2_admit_fast_after_requested();
    if (fast_after > 0 && ggml_hotexpert_v3_current_token() >= fast_after) need = 1;
    if (need <= 1) return true;
    auto & seen = st.ep2_seen[size_t(layer)][size_t(expert)];
    if (seen < 255) ++seen;
    return int(seen) >= need;
}

static int q122_ep2_l3_host_slots_requested() {
    static const int value = [] {
        const char * v = std::getenv("Q122_EP2_L3_HOST_SLOTS");
        return std::clamp(v && *v ? std::atoi(v) : 0, 0, Q122_EP2_L3_HOST_MAX);
    }();
    return value;
}

static int q122_ep2_l3_host_start_requested(int layer, int fallback) {
    GGML_UNUSED(layer);
    const char * v = std::getenv("Q122_EP2_L3_HOST_START");
    return std::clamp(v && *v ? std::atoi(v) : fallback, 0, 511);
}

static bool q122_ep2_single_device_epoch_requested() {
    static const bool enabled = [] {
        const char * v = std::getenv("Q122_EP2_SINGLE_DEVICE_EPOCH");
        return v && std::strcmp(v, "1") == 0;
    }();
    return enabled;
}

static bool q122_ep2_bg_admit_requested() {
    static const bool enabled = [] {
        const char * v = std::getenv("Q122_EP2_BG_ADMIT");
        return v && std::strcmp(v, "1") == 0;
    }();
    return enabled;
}

static bool q122_ep2_bg_pinned_requested() {
    static const bool enabled = [] {
        const char * v = std::getenv("Q122_EP2_BG_PINNED");
        return v && std::strcmp(v, "1") == 0;
    }();
    return enabled;
}

static int q122_ep2_bg_queue_requested() {
    static const int value = [] {
        const char * v = std::getenv("Q122_EP2_BG_QUEUE");
        return std::clamp(v && *v ? std::atoi(v) : 16, 1, 128);
    }();
    return value;
}

static bool q122_ep2_pinned_admit_requested() {
    static const bool enabled = [] {
        const char * v = std::getenv("Q122_EP2_PINNED_ADMIT");
        return v && std::strcmp(v, "1") == 0;
    }();
    return enabled;
}

static int q122_ep2_pinned_ring_requested() {
    static const int value = [] {
        const char * v = std::getenv("Q122_EP2_PINNED_RING");
        return std::clamp(v && *v ? std::atoi(v) : 4, 1, Q122_EP2_PINNED_RING_MAX);
    }();
    return value;
}

static bool q122_ep2_pinned_input_requested() {
    static const bool enabled = [] {
        const char * v = std::getenv("Q122_EP2_PINNED_INPUT");
        return v && std::strcmp(v, "1") == 0;
    }();
    return enabled;
}

static int q122_ep2_slots_requested() {
    static const int slots = [] {
        const char * v = std::getenv("Q122_EP2_SLOTS");
        return std::clamp(v && *v ? std::atoi(v) : 8, 1, Q122_EP2_MAX_SLOTS);
    }();
    return slots;
}

static int q122_hybrid_zerocopy_permille_local() {
    static const int value = [] {
        const char * v = std::getenv("Q122_HYBRID_ZEROCOPY_PERMILLE");
        return std::clamp(v && *v ? std::atoi(v) : 0, 0, 1000);
    }();
    return value;
}

static bool q122_hybrid_zerocopy_gpu_owner_local(int layer, int expert) {
    const int pm = q122_hybrid_zerocopy_permille_local();
    if (pm <= 0 || layer < 0 || expert < 0) return false;
    const uint32_t bucket = (uint32_t(expert) * 73u + uint32_t(layer) * 37u) & 255u;
    return bucket * 1000u < uint32_t(pm) * 256u;
}

static int q122_hybrid_spill_min_cold() {
    static const int value = [] {
        const char * v = std::getenv("Q122_HYBRID_SPILL_MIN_COLD");
        return std::clamp(v && *v ? std::atoi(v) : 5, 1, 8);
    }();
    return value;
}

static bool q122_hybrid_spill_layer_allowed(int layer) {
    static const std::array<bool, 48> mask = [] {
        std::array<bool, 48> out{};
        const char * v = std::getenv("Q122_HYBRID_SPILL_LAYERS");
        if (!v || !*v) { out.fill(true); return out; }
        const char * p = v;
        while (*p) {
            while (*p == ' ' || *p == ',') ++p;
            if (!*p) break;
            char * end = nullptr;
            long x = std::strtol(p, &end, 10);
            if (end == p) break;
            if (x >= 0 && x < 48) out[size_t(x)] = true;
            p = end;
        }
        return out;
    }();
    return layer >= 0 && layer < 48 && mask[size_t(layer)];
}

static __global__ void q122_hybrid_swiglu_f32_kernel(const float * gate, const float * up, float * out, size_t n) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        const float x = gate[i];
        out[i] = (x / (1.0f + expf(-x))) * up[i];
    }
}

static bool q122_hybrid_profile_requested() {
    static const bool enabled = [] {
        const char * v = std::getenv("Q122_HYBRID_PROFILE");
        return v && std::strcmp(v, "1") == 0;
    }();
    return enabled;
}

static bool q122_hybrid_pair_requested() {
    static const bool enabled = [] {
        const char * v = std::getenv("Q122_HYBRID_PAIR");
        return v && std::strcmp(v, "1") == 0;
    }();
    return enabled;
}

static bool q122_hybrid_fast_wait_requested() {
    static const bool enabled = [] {
        const char * v = std::getenv("Q122_HYBRID_FAST_WAIT");
        return v && std::strcmp(v, "1") == 0;
    }();
    return enabled;
}

static bool q122_hybrid_lookahead_up_requested() {
    static const bool enabled = [] {
        const char * v = std::getenv("Q122_HYBRID_LOOKAHEAD_UP");
        return v && std::strcmp(v, "1") == 0;
    }();
    return enabled;
}

static bool q122_hybrid_compact_requested() {
    static const bool enabled = [] {
        const char * v = std::getenv("Q122_HYBRID_COMPACT");
        return v && std::strcmp(v, "1") == 0;
    }();
    return enabled;
}

static int q122_hybrid_static_fallback_slots() {
    static const int slots = [] {
        const char * v = std::getenv("Q122_R0_SKIP_SLOTS");
        return std::clamp(v && *v ? std::atoi(v) : 21, 0, 256);
    }();
    return slots;
}

static bool q122_hybrid_gpu_owns_expert(int layer, int expert) {
    if (layer < 0 || layer >= 48 || expert < 0 || expert >= 512) return false;
    if (ggml_hotexpert_q122_resident_valid(layer)) {
        if (ggml_hotexpert_q122_resident_contains(layer, expert)) return true;
    } else {
        const int base_slots = std::clamp(
            ggml_hotexpert_q122_static_slots(layer, q122_hybrid_static_fallback_slots()), 0, 256);
        for (int i = 0; i < base_slots; ++i) {
            if (q122_r0_rank[layer][i] == expert) return true;
        }
        if (ggml_hotexpert_q122_borrow_valid(layer)) {
            if (ggml_hotexpert_q122_borrow_contains(layer, expert)) return true;
        } else {
            const int active_slots = std::clamp(
                ggml_hotexpert_q122_active_slots(layer, q122_hybrid_static_fallback_slots()), 0, 256);
            for (int i = base_slots; i < active_slots; ++i) {
                if (q122_r0_rank[layer][i] == expert) return true;
            }
        }
    }
    const uint64_t token = ggml_hotexpert_v3_current_token();
    return ggml_hotexpert_v3_transit_contains(layer, token, expert) != 0;
}

static bool q122_hybrid_ensure_device_buffer(void ** ptr, size_t * cap, size_t need) {
    if (*cap >= need && *ptr) return true;
    if (*ptr) {
        CUDA_CHECK(cudaFree(*ptr));
        *ptr = nullptr;
        *cap = 0;
    }
    CUDA_CHECK(cudaMalloc(ptr, need));
    *cap = need;
    return true;
}

static bool q122_hybrid_ensure_host_buffer(float ** ptr, size_t * cap, size_t need) {
    if (*cap >= need && *ptr) return true;
    if (*ptr) {
        CUDA_CHECK(cudaFreeHost(*ptr));
        *ptr = nullptr;
        *cap = 0;
    }
    CUDA_CHECK(cudaMallocHost((void **) ptr, need));
    *cap = need;
    return true;
}

static void q122_hybrid_make_contig_f32(ggml_tensor & t, void * data, int64_t ne0, int64_t ne1 = 1) {
    t.data = data;
    t.type = GGML_TYPE_F32;
    t.ne[0] = ne0; t.ne[1] = ne1; t.ne[2] = 1; t.ne[3] = 1;
    t.nb[0] = sizeof(float);
    t.nb[1] = size_t(ne0) * sizeof(float);
    t.nb[2] = t.nb[1] * size_t(ne1);
    t.nb[3] = t.nb[2];
}

static void q122_hybrid_make_single_q8_weight(ggml_tensor & t, const ggml_tensor * src, void * data) {
    t = *src;
    t.data = data;
    t.ne[2] = 1;
    t.ne[3] = 1;
}

static bool q122_ep2_slab_requested() {
    static const bool enabled = [] { const char * v = std::getenv("Q122_EP2_SLAB"); return v && std::strcmp(v,"1") == 0; }();
    return enabled;
}

static bool q122_ep2_static_prewarm_layer(
        ggml_backend_cuda_context * run_ctx,
        q122_hybrid_cuda_state & st,
        int layer,
        const ggml_tensor * gate_w,
        const ggml_tensor * up_w,
        const ggml_tensor * down_w) {
    if (!q122_ep2_static_requested() || !run_ctx || layer < 0 || layer >= 48 ||
        !gate_w || !up_w || !down_w) return false;
    const auto ep2_type_ok = [](ggml_type t) {
        return t == GGML_TYPE_Q8_0 || t == GGML_TYPE_Q4_K || t == GGML_TYPE_MXFP4;
    };
    if (!ep2_type_ok(gate_w->type) || !ep2_type_ok(up_w->type) || !ep2_type_ok(down_w->type)) return false;
    const int slots = q122_ep2_slots_requested();
    const int start = q122_ep2_profile_start_requested(layer);
    const int dyn_tail_req = std::min(q122_ep2_dynamic_tail_requested(), slots - 1);
    int count = std::min(q122_ep2_profile_count_requested(layer), slots - dyn_tail_req);
    if (count <= 0) return false;
    if (st.ep2_alloc_slots[size_t(layer)] > 0 && st.ep2_static_count[size_t(layer)] > 0) {
        bool ready = true;
        for (int i=0; i<st.ep2_static_count[size_t(layer)]; ++i) { if (!st.ep2_cache[size_t(layer)][size_t(i)].ready) { ready=false; break; } }
        if (ready) return true;
    }
    // Fill GPU1 aggressively, but retain a hard workspace reserve so late layers
    // do not turn a nearly-full cache into a fatal hipMalloc failure.
    size_t free_now = 0, total_now = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_now, &total_now));
    const size_t reserve = size_t([] {
        const char * v = std::getenv("Q122_EP2_RESERVE_MB");
        return std::max(256, v && *v ? std::atoi(v) : 1024);
    }()) << 20;
    const size_t per_expert = gate_w->nb[2] + up_w->nb[2] + down_w->nb[2];
    if (free_now <= reserve + per_expert) return false;
    const int fit = int((free_now - reserve) / per_expert);
    int alloc_slots = std::min(slots, count + dyn_tail_req);
    alloc_slots = std::min(alloc_slots, fit);
    const int dyn_tail = std::min(dyn_tail_req, std::max(0, alloc_slots - 1));
    count = std::min(count, alloc_slots - dyn_tail);
    if (count <= 0 || alloc_slots <= 0) return false;
    // Already warmed when all configured slots are ready.
    bool complete = true;
    for (int i = 0; i < count; ++i) {
        const auto & c = st.ep2_cache[size_t(layer)][size_t(i)];
        if (!c.ready) { complete = false; break; }
    }
    if (complete && st.ep2_alloc_slots[size_t(layer)] == alloc_slots && st.ep2_static_count[size_t(layer)] == count) return true;

    ggml_cuda_set_device(run_ctx->device);
    constexpr int stream_no = GGML_CUDA_MAX_STREAMS - 2;
    cudaStream_t stream = run_ctx->stream(run_ctx->device, stream_no);
    const size_t gate_slice = gate_w->nb[2];
    const size_t up_slice = up_w->nb[2];
    const size_t down_slice = down_w->nb[2];
    const bool q122_ep2_slab = q122_ep2_slab_requested();
    if (q122_ep2_slab) {
        auto ensure = [&](void * & p, size_t & cap, size_t need) { if (!p) { CUDA_CHECK(cudaMalloc(&p, need)); cap = need; } };
        ensure(st.ep2_slab_gate[size_t(layer)], st.ep2_slab_gate_bytes[size_t(layer)], size_t(alloc_slots)*gate_slice);
        ensure(st.ep2_slab_up[size_t(layer)], st.ep2_slab_up_bytes[size_t(layer)], size_t(alloc_slots)*up_slice);
        ensure(st.ep2_slab_down[size_t(layer)], st.ep2_slab_down_bytes[size_t(layer)], size_t(alloc_slots)*down_slice);
        for (int i=0;i<alloc_slots;++i) { auto & slot=st.ep2_cache[size_t(layer)][size_t(i)]; slot.gate=(char*)st.ep2_slab_gate[size_t(layer)]+size_t(i)*gate_slice; slot.up=(char*)st.ep2_slab_up[size_t(layer)]+size_t(i)*up_slice; slot.down=(char*)st.ep2_slab_down[size_t(layer)]+size_t(i)*down_slice; slot.gate_bytes=gate_slice; slot.up_bytes=up_slice; slot.down_bytes=down_slice; }
    }
    size_t copied = 0;
    int warmed = 0;
    for (int i = 0; i < count; ++i) {
        const int expert = ggml_cuda_hotexpert_ranked_expert(layer, start + i);
        if (expert < 0 || expert >= int(gate_w->ne[2])) continue;
        auto & slot = st.ep2_cache[size_t(layer)][size_t(i)];
        if (!q122_ep2_slab && (!slot.gate || slot.gate_bytes < gate_slice)) {
            if (slot.gate) CUDA_CHECK(cudaFree(slot.gate));
            CUDA_CHECK(cudaMalloc(&slot.gate, gate_slice)); slot.gate_bytes = gate_slice;
        }
        if (!q122_ep2_slab && (!slot.up || slot.up_bytes < up_slice)) {
            if (slot.up) CUDA_CHECK(cudaFree(slot.up));
            CUDA_CHECK(cudaMalloc(&slot.up, up_slice)); slot.up_bytes = up_slice;
        }
        if (!q122_ep2_slab && (!slot.down || slot.down_bytes < down_slice)) {
            if (slot.down) CUDA_CHECK(cudaFree(slot.down));
            CUDA_CHECK(cudaMalloc(&slot.down, down_slice)); slot.down_bytes = down_slice;
        }
        CUDA_CHECK(cudaMemcpyAsync(slot.gate,
            static_cast<const char *>(gate_w->data) + size_t(expert) * gate_slice,
            gate_slice, cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(slot.up,
            static_cast<const char *>(up_w->data) + size_t(expert) * up_slice,
            up_slice, cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(slot.down,
            static_cast<const char *>(down_w->data) + size_t(expert) * down_slice,
            down_slice, cudaMemcpyHostToDevice, stream));
        slot.expert = expert;
        slot.ready = true;
        slot.last_use = ++st.ep2_clock;
        copied += gate_slice + up_slice + down_slice;
        ++warmed;
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));
    st.ep2_static_count[size_t(layer)] = count;
    st.ep2_alloc_slots[size_t(layer)] = alloc_slots;
    st.ep2_cache_misses += warmed;
    st.ep2_cache_h2d_bytes += copied;
    std::fprintf(stderr,
        "Q122 STATIC_HOTLAYER GPU1 layer=%d start=%d warmed=%d copied_mib=%.2f device=%d slab=%d\n",
        layer, start, warmed, double(copied)/(1024.0*1024.0), run_ctx->device, q122_ep2_slab ? 1 : 0);
    std::fflush(stderr);
    return warmed > 0;
}

static bool q122_ep2_l3_host_prewarm_layer(
        ggml_backend_cuda_context * run_ctx,
        q122_hybrid_cuda_state & st,
        int layer,
        const ggml_tensor * gate_w,
        const ggml_tensor * up_w,
        const ggml_tensor * down_w) {
    const int req = q122_ep2_l3_host_slots_requested();
    if (req <= 0 || !run_ctx || layer < 0 || layer >= 48 || !gate_w || !up_w || !down_w) return false;
    auto & l3 = st.ep2_l3_host[size_t(layer)];
    if (l3.count > 0 && l3.host && l3.dev) return true;
    const int start_fallback = q122_ep2_profile_start_requested(layer) + std::max(0, st.ep2_static_count[size_t(layer)]);
    const int start = q122_ep2_l3_host_start_requested(layer, start_fallback);
    const size_t gs = gate_w->nb[2], us = up_w->nb[2], ds = down_w->nb[2];
    const size_t stride = gs + us + ds;
    const int count = std::min(req, std::max(0, int(gate_w->ne[2]) - start));
    if (count <= 0) return false;
    const size_t bytes = stride * size_t(count);
    int olddev = -1; (void) cudaGetDevice(&olddev);
    ggml_cuda_set_device(run_ctx->device);
    CUDA_CHECK(cudaHostAlloc((void **) &l3.host, bytes, cudaHostAllocMapped | cudaHostAllocPortable));
    CUDA_CHECK(cudaHostGetDevicePointer((void **) &l3.dev, l3.host, 0));
    l3.bytes = bytes; l3.stride = stride; l3.gate_bytes = gs; l3.up_bytes = us; l3.down_bytes = ds;
    l3.count = count;
    for (int i = 0; i < count; ++i) {
        const int expert = ggml_cuda_hotexpert_ranked_expert(layer, start + i);
        l3.experts[i] = expert;
        if (expert < 0 || expert >= int(gate_w->ne[2])) continue;
        unsigned char * dst = l3.host + size_t(i) * stride;
        std::memcpy(dst, static_cast<const char *>(gate_w->data) + size_t(expert) * gs, gs);
        std::memcpy(dst + gs, static_cast<const char *>(up_w->data) + size_t(expert) * us, us);
        std::memcpy(dst + gs + us, static_cast<const char *>(down_w->data) + size_t(expert) * ds, ds);
    }
    ++st.ep2_l3_host_layers;
    st.ep2_l3_host_bytes += bytes;
    std::fprintf(stderr, "Q122 L3_HOST layer=%d start=%d count=%d bytes=%.1fMiB dev=%d total=%.1fMiB\n",
        layer, start, count, double(bytes)/(1024.0*1024.0), run_ctx->device,
        double(st.ep2_l3_host_bytes)/(1024.0*1024.0));
    std::fflush(stderr);
    if (olddev >= 0) ggml_cuda_set_device(olddev);
    return true;
}

static void q122_ep2_slru_touch(
        q122_hybrid_cuda_state & st,
        int layer,
        int slot_id,
        int static_count,
        int reactive_end) {
    if (!q122_ep2_slru_requested() || layer < 0 || layer >= 48 ||
        slot_id < static_count || slot_id >= reactive_end) return;
    auto & c = st.ep2_cache[size_t(layer)][size_t(slot_id)];
    if (c.dyn_hits != UINT16_MAX) ++c.dyn_hits;
    if (c.protected_hot || c.dyn_hits < q122_ep2_slru_promote_hits_requested()) return;

    int protected_count = 0;
    int demote = -1;
    uint64_t oldest = UINT64_MAX;
    for (int si = static_count; si < reactive_end; ++si) {
        if (si == slot_id) continue;
        auto & x = st.ep2_cache[size_t(layer)][size_t(si)];
        if (!x.protected_hot) continue;
        ++protected_count;
        if (x.last_use < oldest) { oldest = x.last_use; demote = si; }
    }
    const int cap = std::min(q122_ep2_slru_protected_requested(), std::max(1, reactive_end - static_count - 1));
    if (protected_count >= cap && demote >= 0) st.ep2_cache[size_t(layer)][size_t(demote)].protected_hot = false;
    c.protected_hot = true;
}

static void q122_ep2_publish_prefetches(q122_hybrid_cuda_state & st, int layer) {
    if ((!q122_ep2_predict_requested() && !q122_ep2_async_admit_requested()) || layer < 0 || layer >= 48) return;
    const int alloc = st.ep2_alloc_slots[size_t(layer)];
    const int stat = st.ep2_static_count[size_t(layer)];
    if (alloc <= stat) return;
    for (int si = stat; si < alloc; ++si) {
        auto & c = st.ep2_cache[size_t(layer)][size_t(si)];
        if (!c.prefetch_pending || !c.prefetch_done) continue;
        const int bg_state = c.bg_copy_state.load(std::memory_order_acquire);
        if (bg_state == 1) continue;
        const hipError_t q = hipEventQuery(c.prefetch_done);
        if (q == hipSuccess) {
            const bool predictive = c.pending_predictive;
            c.expert = c.pending_expert;
            c.pending_expert = -1;
            c.prefetch_pending = false;
            c.pending_predictive = false;
            c.ready = true;
            c.prefetched = predictive;
            c.dyn_hits = 0;
            c.protected_hot = false;
            c.last_use = ++st.ep2_clock;
            c.bg_copy_state.store(0, std::memory_order_release);
            if (predictive) ++st.ep2_predict_published;
            else ++st.ep2_async_admit_published;
        } else if (q != hipErrorNotReady) {
            CUDA_CHECK(q);
        }
    }
}

static q122_ep2_pinned_stage * q122_ep2_acquire_pinned_stage(
        q122_hybrid_cuda_state & st, size_t need) {
    if (!q122_ep2_pinned_admit_requested()) return nullptr;
    const int ring_n = q122_ep2_pinned_ring_requested();
    for (int attempt = 0; attempt < ring_n; ++attempt) {
        const int idx = (st.ep2_pinned_ring_cursor + attempt) % ring_n;
        auto & r = st.ep2_pinned_ring[size_t(idx)];
        if (r.busy && r.done) {
            const hipError_t q = hipEventQuery(r.done);
            if (q == hipSuccess) r.busy = false;
            else if (q != hipErrorNotReady) CUDA_CHECK(q);
        }
        if (r.busy) continue;
        if (!r.host || r.cap < need) {
            if (r.host) CUDA_CHECK(cudaFreeHost(r.host));
            CUDA_CHECK(cudaMallocHost((void **) &r.host, need));
            r.cap = need;
        }
        if (!r.done) CUDA_CHECK(cudaEventCreateWithFlags(&r.done, cudaEventDisableTiming));
        st.ep2_pinned_ring_cursor = (idx + 1) % ring_n;
        return &r;
    }
    ++st.ep2_pinned_ring_busy_skip;
    return nullptr;
}

struct q122_ep2_bg_copy_task {
    int device = -1;
    void * gate_dst = nullptr;
    void * up_dst = nullptr;
    void * down_dst = nullptr;
    const void * gate_src = nullptr;
    const void * up_src = nullptr;
    const void * down_src = nullptr;
    size_t gate_bytes = 0;
    size_t up_bytes = 0;
    size_t down_bytes = 0;
    cudaEvent_t done = nullptr;
    std::atomic<int> * state = nullptr;
};

struct q122_ep2_bg_worker_state {
    std::mutex mutex;
    std::condition_variable cv;
    std::deque<q122_ep2_bg_copy_task> queue;
    bool started = false;
    uint64_t submitted = 0;
    uint64_t completed = 0;
    uint64_t rejected = 0;
};

static q122_ep2_bg_worker_state & q122_ep2_bg_worker() {
    static auto * w = new q122_ep2_bg_worker_state();
    return *w;
}

static void q122_ep2_bg_worker_start_locked(q122_ep2_bg_worker_state & w) {
    if (w.started) return;
    w.started = true;
    std::thread([&w] {
        int stream_device = -1;
        cudaStream_t stream = nullptr;
        unsigned char * pinned[2] = {nullptr, nullptr};
        size_t pinned_cap[2] = {0, 0};
        cudaEvent_t pinned_done[2] = {nullptr, nullptr};
        bool pinned_busy[2] = {false, false};
        int pinned_cursor = 0;
        for (;;) {
            q122_ep2_bg_copy_task task;
            {
                std::unique_lock<std::mutex> lock(w.mutex);
                w.cv.wait(lock, [&] { return !w.queue.empty(); });
                task = w.queue.front();
                w.queue.pop_front();
            }
            if (task.device < 0 || !task.state || !task.done) continue;
            ggml_cuda_set_device(task.device);
            if (!stream || stream_device != task.device) {
                if (stream) CUDA_CHECK(cudaStreamDestroy(stream));
                CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
                stream_device = task.device;
            }
            if (q122_ep2_bg_pinned_requested()) {
                const int pi = pinned_cursor++ & 1;
                const size_t total = task.gate_bytes + task.up_bytes + task.down_bytes;
                if (pinned_busy[pi] && pinned_done[pi]) CUDA_CHECK(cudaEventSynchronize(pinned_done[pi]));
                if (!pinned[pi] || pinned_cap[pi] < total) {
                    if (pinned[pi]) CUDA_CHECK(cudaFreeHost(pinned[pi]));
                    CUDA_CHECK(cudaMallocHost((void **) &pinned[pi], total));
                    pinned_cap[pi] = total;
                }
                if (!pinned_done[pi]) CUDA_CHECK(cudaEventCreateWithFlags(&pinned_done[pi], cudaEventDisableTiming));
                std::memcpy(pinned[pi], task.gate_src, task.gate_bytes);
                std::memcpy(pinned[pi] + task.gate_bytes, task.up_src, task.up_bytes);
                std::memcpy(pinned[pi] + task.gate_bytes + task.up_bytes, task.down_src, task.down_bytes);
                CUDA_CHECK(cudaMemcpyAsync(task.gate_dst, pinned[pi], task.gate_bytes, cudaMemcpyHostToDevice, stream));
                CUDA_CHECK(cudaMemcpyAsync(task.up_dst, pinned[pi] + task.gate_bytes, task.up_bytes, cudaMemcpyHostToDevice, stream));
                CUDA_CHECK(cudaMemcpyAsync(task.down_dst, pinned[pi] + task.gate_bytes + task.up_bytes, task.down_bytes, cudaMemcpyHostToDevice, stream));
                CUDA_CHECK(cudaEventRecord(task.done, stream));
                CUDA_CHECK(cudaEventRecord(pinned_done[pi], stream));
                pinned_busy[pi] = true;
            } else {
                CUDA_CHECK(cudaMemcpyAsync(task.gate_dst, task.gate_src, task.gate_bytes, cudaMemcpyHostToDevice, stream));
                CUDA_CHECK(cudaMemcpyAsync(task.up_dst, task.up_src, task.up_bytes, cudaMemcpyHostToDevice, stream));
                CUDA_CHECK(cudaMemcpyAsync(task.down_dst, task.down_src, task.down_bytes, cudaMemcpyHostToDevice, stream));
                CUDA_CHECK(cudaEventRecord(task.done, stream));
            }
            task.state->store(2, std::memory_order_release);
            {
                std::lock_guard<std::mutex> lock(w.mutex);
                ++w.completed;
            }
        }
    }).detach();
}

static bool q122_ep2_bg_submit(const q122_ep2_bg_copy_task & task) {
    auto & w = q122_ep2_bg_worker();
    std::lock_guard<std::mutex> lock(w.mutex);
    q122_ep2_bg_worker_start_locked(w);
    if (int(w.queue.size()) >= q122_ep2_bg_queue_requested()) {
        ++w.rejected;
        return false;
    }
    w.queue.push_back(task);
    ++w.submitted;
    w.cv.notify_one();
    return true;
}

static bool q122_ep2_async_admit_enqueue(
        ggml_backend_cuda_context * run_ctx,
        q122_hybrid_cuda_state & st,
        int layer,
        int slot_id,
        int expert,
        const ggml_tensor * gate_w,
        const ggml_tensor * up_w,
        const ggml_tensor * down_w) {
    if (!q122_ep2_async_admit_requested() || !run_ctx || layer < 0 || layer >= 48 ||
        slot_id < 0 || expert < 0 || !gate_w || !up_w || !down_w) return false;
    auto & c = st.ep2_cache[size_t(layer)][size_t(slot_id)];
    if (!c.gate || !c.up || !c.down || c.prefetch_pending) return false;
    int olddev = -1;
    (void) cudaGetDevice(&olddev);
    ggml_cuda_set_device(run_ctx->device);
    constexpr int async_stream_no = GGML_CUDA_MAX_STREAMS - 3;
    cudaStream_t as = run_ctx->stream(run_ctx->device, async_stream_no);
    if (!c.prefetch_done) CUDA_CHECK(cudaEventCreateWithFlags(&c.prefetch_done, cudaEventDisableTiming));
    const size_t gs = gate_w->nb[2], us = up_w->nb[2], ds = down_w->nb[2];
    if (q122_ep2_bg_admit_requested()) {
        c.ready = false;
        c.prefetched = false;
        c.prefetch_pending = true;
        c.pending_predictive = false;
        c.pending_expert = expert;
        c.expert = -1;
        c.bg_copy_state.store(1, std::memory_order_release);
        q122_ep2_bg_copy_task task;
        task.device = run_ctx->device;
        task.gate_dst = c.gate; task.up_dst = c.up; task.down_dst = c.down;
        task.gate_src = static_cast<const char *>(gate_w->data) + size_t(expert) * gs;
        task.up_src = static_cast<const char *>(up_w->data) + size_t(expert) * us;
        task.down_src = static_cast<const char *>(down_w->data) + size_t(expert) * ds;
        task.gate_bytes = gs; task.up_bytes = us; task.down_bytes = ds;
        task.done = c.prefetch_done; task.state = &c.bg_copy_state;
        if (!q122_ep2_bg_submit(task)) {
            c.prefetch_pending = false; c.pending_expert = -1; c.bg_copy_state.store(0, std::memory_order_release);
            if (olddev >= 0) ggml_cuda_set_device(olddev);
            return false;
        }
        c.last_use = ++st.ep2_clock;
        ++st.ep2_async_admit_issued;
        st.ep2_async_admit_h2d_bytes += gs + us + ds;
        if (olddev >= 0) ggml_cuda_set_device(olddev);
        return true;
    }
    q122_ep2_pinned_stage * stage = nullptr;
    const size_t total = gs + us + ds;
    if (q122_ep2_pinned_admit_requested()) {
        stage = q122_ep2_acquire_pinned_stage(st, total);
        if (!stage) {
            if (olddev >= 0) ggml_cuda_set_device(olddev);
            return false;
        }
        std::memcpy(stage->host, static_cast<const char *>(gate_w->data) + size_t(expert) * gs, gs);
        std::memcpy(stage->host + gs, static_cast<const char *>(up_w->data) + size_t(expert) * us, us);
        std::memcpy(stage->host + gs + us, static_cast<const char *>(down_w->data) + size_t(expert) * ds, ds);
    }
    c.ready = false;
    c.prefetched = false;
    c.prefetch_pending = true;
    c.pending_predictive = false;
    c.pending_expert = expert;
    c.expert = -1;
    if (stage) {
        CUDA_CHECK(cudaMemcpyAsync(c.gate, stage->host, gs, cudaMemcpyHostToDevice, as));
        CUDA_CHECK(cudaMemcpyAsync(c.up, stage->host + gs, us, cudaMemcpyHostToDevice, as));
        CUDA_CHECK(cudaMemcpyAsync(c.down, stage->host + gs + us, ds, cudaMemcpyHostToDevice, as));
        CUDA_CHECK(cudaEventRecord(c.prefetch_done, as));
        CUDA_CHECK(cudaEventRecord(stage->done, as));
        stage->busy = true;
        ++st.ep2_pinned_ring_used;
        st.ep2_pinned_stage_bytes += total;
    } else {
        CUDA_CHECK(cudaMemcpyAsync(c.gate, static_cast<const char *>(gate_w->data) + size_t(expert) * gs, gs, cudaMemcpyHostToDevice, as));
        CUDA_CHECK(cudaMemcpyAsync(c.up, static_cast<const char *>(up_w->data) + size_t(expert) * us, us, cudaMemcpyHostToDevice, as));
        CUDA_CHECK(cudaMemcpyAsync(c.down, static_cast<const char *>(down_w->data) + size_t(expert) * ds, ds, cudaMemcpyHostToDevice, as));
        CUDA_CHECK(cudaEventRecord(c.prefetch_done, as));
    }
    c.last_use = ++st.ep2_clock;
    ++st.ep2_async_admit_issued;
    st.ep2_async_admit_h2d_bytes += gs + us + ds;
    if (st.ep2_async_admit_issued <= 16 || (st.ep2_async_admit_issued % 128u) == 0u) {
        std::fprintf(stderr,
            "Q122 L2_ASYNC issue=%llu layer=%d slot=%d expert=%d h2d=%.1fMiB published=%llu late=%llu\n",
            (unsigned long long)st.ep2_async_admit_issued, layer, slot_id, expert,
            double(st.ep2_async_admit_h2d_bytes)/(1024.0*1024.0),
            (unsigned long long)st.ep2_async_admit_published,
            (unsigned long long)st.ep2_async_admit_late);
        std::fflush(stderr);
    }
    if (olddev >= 0) ggml_cuda_set_device(olddev);
    return true;
}

static void q122_ep2_predict_process(
        ggml_backend_cuda_context * run_ctx,
        q122_hybrid_cuda_state & st,
        int layer,
        const ggml_tensor * ids,
        int n_ids) {
    if (!q122_ep2_predict_requested() || !run_ctx || !ids || ids->ne[1] != 1 || layer < 3 || layer > 42) return;

    int route[Q122_EP2_MAX_ACTIVE] = {-1,-1,-1,-1,-1,-1,-1,-1};
    int route_n = 0;
    for (int i = 0; i < n_ids && route_n < Q122_EP2_MAX_ACTIVE; ++i) {
        const int e = *reinterpret_cast<const int32_t *>(static_cast<const char *>(ids->data) + size_t(i) * ids->nb[0]);
        if (e >= 0 && e < 256) route[route_n++] = e;
    }
    if (route_n <= 0) return;

    // Learn the real cross-layer transition using exact native-router outputs.
    if (st.ep2_prev_layer == layer - 1 && st.ep2_prev_count > 0) {
        auto & tr = st.ep2_transition[size_t(layer - 1)];
        if (tr.empty()) tr.assign(256u * 256u, uint16_t(0));
        for (int a = 0; a < st.ep2_prev_count; ++a) {
            const int pe = st.ep2_prev_route[a];
            if (pe < 0 || pe >= 256) continue;
            uint16_t * row = tr.data() + size_t(pe) * 256u;
            for (int b = 0; b < route_n; ++b) {
                const int ne = route[b];
                if (row[ne] != UINT16_MAX) ++row[ne];
            }
        }
    }
    st.ep2_prev_layer = layer;
    st.ep2_prev_count = route_n;
    for (int i = 0; i < Q122_EP2_MAX_ACTIVE; ++i) st.ep2_prev_route[i] = i < route_n ? route[i] : -1;

    if (layer == 3) {
        ++st.ep2_predict_token;
        st.ep2_predict_issued_this_token = 0;
    }
    if (layer >= 42 || int(st.ep2_predict_token) < q122_ep2_predict_warmup_requested() ||
        st.ep2_predict_issued_this_token >= q122_ep2_predict_max_per_token_requested()) return;

    const int next = layer + 1;
    const auto * gw = st.ep2_gate_weight[size_t(next)];
    const auto * uw = st.ep2_up_weight[size_t(next)];
    const auto * dw = st.ep2_down_weight[size_t(next)];
    const int alloc = st.ep2_alloc_slots[size_t(next)];
    const int stat = st.ep2_static_count[size_t(next)];
    if (!gw || !uw || !dw || alloc <= stat) return;
    const int pslots = std::min(q122_ep2_predict_slots_requested(), alloc - stat);
    if (pslots <= 0) return;

    const auto & tr = st.ep2_transition[size_t(layer)];
    if (tr.empty()) return;

    // Publish completed prior prefetches for the target layer without waiting.
    int olddev = -1;
    (void) cudaGetDevice(&olddev);
    ggml_cuda_set_device(run_ctx->device);
    q122_ep2_publish_prefetches(st, next);

    uint32_t best_score = 0, second_score = 0;
    int best = -1;
    for (int cand = 0; cand < 256; ++cand) {
        if (q122_hybrid_gpu_owns_expert(next, cand) || q122_hybrid_zerocopy_gpu_owner_local(next, cand)) continue;
        bool present = false;
        for (int si = 0; si < alloc; ++si) {
            const auto & c = st.ep2_cache[size_t(next)][size_t(si)];
            if ((c.ready && c.expert == cand) || (c.prefetch_pending && c.pending_expert == cand)) { present = true; break; }
        }
        if (present) continue;
        uint32_t score = 0;
        for (int a = 0; a < route_n; ++a) score += tr[size_t(route[a]) * 256u + size_t(cand)];
        if (score > best_score) {
            second_score = best_score;
            best_score = score;
            best = cand;
        } else if (score > second_score) {
            second_score = score;
        }
    }
    const int min_score = q122_ep2_predict_min_score_requested();
    const int margin = q122_ep2_predict_margin_pct_requested();
    if (best < 0 || best_score < uint32_t(min_score) ||
        (second_score > 0 && uint64_t(best_score) * 100u < uint64_t(second_score) * uint64_t(margin))) {
        if (olddev >= 0) ggml_cuda_set_device(olddev);
        return;
    }

    const int first = alloc - pslots;
    int victim = -1;
    uint64_t oldest = UINT64_MAX;
    for (int si = first; si < alloc; ++si) {
        auto & c = st.ep2_cache[size_t(next)][size_t(si)];
        if (c.prefetch_pending) continue;
        if (!c.ready) { victim = si; break; }
        if (c.last_use < oldest) { oldest = c.last_use; victim = si; }
    }
    if (victim < 0) {
        if (olddev >= 0) ggml_cuda_set_device(olddev);
        return;
    }

    auto & c = st.ep2_cache[size_t(next)][size_t(victim)];
    if (c.prefetched) ++st.ep2_predict_wasted;
    const size_t gs = gw->nb[2], us = uw->nb[2], ds = dw->nb[2];
    constexpr int prefetch_stream_no = GGML_CUDA_MAX_STREAMS - 3;
    cudaStream_t ps = run_ctx->stream(run_ctx->device, prefetch_stream_no);
    if (!c.prefetch_done) CUDA_CHECK(cudaEventCreateWithFlags(&c.prefetch_done, cudaEventDisableTiming));

    // Deferred publication: invalidate now, copy asynchronously, publish only
    // after cudaEventQuery reports completion on a later layer/token.
    c.ready = false;
    c.prefetched = false;
    c.prefetch_pending = true;
    c.pending_predictive = true;
    c.pending_expert = best;
    c.expert = -1;
    CUDA_CHECK(cudaMemcpyAsync(c.gate, static_cast<const char *>(gw->data) + size_t(best) * gs, gs, cudaMemcpyHostToDevice, ps));
    CUDA_CHECK(cudaMemcpyAsync(c.up,   static_cast<const char *>(uw->data) + size_t(best) * us, us, cudaMemcpyHostToDevice, ps));
    CUDA_CHECK(cudaMemcpyAsync(c.down, static_cast<const char *>(dw->data) + size_t(best) * ds, ds, cudaMemcpyHostToDevice, ps));
    CUDA_CHECK(cudaEventRecord(c.prefetch_done, ps));
    c.last_use = ++st.ep2_clock;
    ++st.ep2_predict_issued;
    ++st.ep2_predict_issued_this_token;
    st.ep2_predict_h2d_bytes += gs + us + ds;
    if (st.ep2_predict_issued <= 16 || (st.ep2_predict_issued % 128u) == 0u) {
        std::fprintf(stderr,
            "Q122 L2_PRED issue=%llu token=%llu src_layer=%d dst_layer=%d expert=%d score=%u second=%u slot=%d h2d=%.1fMiB\n",
            (unsigned long long) st.ep2_predict_issued,
            (unsigned long long) st.ep2_predict_token,
            layer, next, best, best_score, second_score, victim,
            double(st.ep2_predict_h2d_bytes)/(1024.0*1024.0));
        std::fflush(stderr);
    }
    if (olddev >= 0) ggml_cuda_set_device(olddev);
}

static void q122_ep2_steal_publish(
        ggml_backend_cuda_context * ctx,
        q122_hybrid_cuda_state & st,
        int layer,
        const int * experts,
        int n_experts) {
    if (!ctx || layer < 0 || layer >= 48) return;
    auto & host = st.ep2_steal_mask_host[size_t(layer)];
    for (int w = 0; w < 8; ++w) host[w] = 0;
    for (int i = 0; i < n_experts; ++i) {
        const int e = experts[i];
        if (e >= 0 && e < 512) host[e >> 6] |= uint64_t(1) << (e & 63);
    }
    ggml_cuda_set_device(ctx->device);
    if (!st.ep2_steal_mask_device[size_t(layer)]) {
        CUDA_CHECK(cudaMalloc(&st.ep2_steal_mask_device[size_t(layer)], sizeof(uint64_t) * 8));
    }
    CUDA_CHECK(cudaMemcpyAsync(st.ep2_steal_mask_device[size_t(layer)], host,
        sizeof(uint64_t) * 8, cudaMemcpyHostToDevice, ctx->stream()));
    if (n_experts > 0) {
        ++st.ep2_steal_layers;
        st.ep2_steal_experts += uint64_t(n_experts);
        if (st.ep2_steal_layers <= 16 || (st.ep2_steal_layers % 512u) == 0u) {
            std::fprintf(stderr, "Q122 EPLB_STEAL layer=%d n=%d total=%llu", layer, n_experts,
                (unsigned long long) st.ep2_steal_experts);
            for (int i = 0; i < n_experts; ++i) std::fprintf(stderr, " e%d=%d", i, experts[i]);
            std::fprintf(stderr, "\n"); std::fflush(stderr);
        }
    }
}

const uint64_t * ggml_cuda_hotexpert_steal_mask_device(int layer) {
    if (layer < 0 || layer >= 48 || !q122_ep2_steal_requested()) return nullptr;
    return static_cast<const uint64_t *>(g_q122_hybrid_cuda.ep2_steal_mask_device[size_t(layer)]);
}

static bool q122_hybrid_launch_l2_multi(
        ggml_backend_cuda_context * ctx,
        q122_hybrid_cuda_state & st,
        int layer,
        const ggml_tensor * gate_w,
        const ggml_tensor * gate_src1,
        const ggml_tensor * ids,
        const ggml_tensor * gate_dst) {
    if (!q122_ep2_multi_requested() || !q122_ep2_persist_requested() || !q122_ep2_static_requested() ||
        !ctx || !gate_w || !gate_src1 || !ids || !gate_dst || ids->ne[1] != 1) return false;
    static const bool ep2_stage_profile = [] {
        const char * v = std::getenv("Q122_EP2_STAGE_PROFILE");
        return v && std::strcmp(v, "1") == 0;
    }();
    const uint64_t ep2_t0 = ep2_stage_profile ? uint64_t(ggml_time_us()) : 0;
    uint64_t ep2_t_pre = ep2_t0, ep2_t_route = ep2_t0, ep2_t_setup = ep2_t0;
    const ggml_tensor * up_w = ggml_hotexpert_hybrid_get_weight(layer, GGML_HOTEXPERT_HYBRID_KIND_UP);
    const ggml_tensor * down_w = ggml_hotexpert_hybrid_get_weight(layer, GGML_HOTEXPERT_HYBRID_KIND_DOWN);
    if (!up_w || !down_w) return false;
    const auto type_ok = [](ggml_type t) { return t == GGML_TYPE_Q8_0 || t == GGML_TYPE_Q4_K || t == GGML_TYPE_MXFP4; };
    if (!type_ok(gate_w->type) || !type_ok(up_w->type) || !type_ok(down_w->type)) return false;

    const int requested_device = q122_hybrid_spill_device_requested();
    if (requested_device == ctx->device || requested_device < 0 || requested_device >= ggml_backend_cuda_get_device_count()) return false;
    if (!st.spill_backend || !st.spill_ctx || st.spill_device != requested_device) {
        st.spill_backend = ggml_backend_cuda_init(requested_device);
        if (!st.spill_backend) return false;
        st.spill_ctx = static_cast<ggml_backend_cuda_context *>(st.spill_backend->context);
        st.spill_device = requested_device;
        std::fprintf(stderr, "Q122 L2: private backend device=%d ctx=%p\n", requested_device, (void *) st.spill_ctx);
        std::fflush(stderr);
    }
    ggml_backend_cuda_context * run_ctx = st.spill_ctx;
    st.ep2_gate_weight[size_t(layer)] = gate_w;
    st.ep2_up_weight[size_t(layer)] = up_w;
    st.ep2_down_weight[size_t(layer)] = down_w;
    ggml_cuda_set_device(run_ctx->device);
    (void) q122_ep2_static_prewarm_layer(run_ctx, st, layer, gate_w, up_w, down_w);
    (void) q122_ep2_l3_host_prewarm_layer(run_ctx, st, layer, gate_w, up_w, down_w);
    q122_ep2_publish_prefetches(st, layer);
    const bool single_device_epoch = q122_ep2_single_device_epoch_requested();
    if (!single_device_epoch) ggml_cuda_set_device(ctx->device);
    const uint64_t ep2_token_est = (++st.ep2_route_calls) / 40u;
    if (ep2_stage_profile) ep2_t_pre = uint64_t(ggml_time_us());

    const int slots = q122_ep2_slots_requested();
    const int alloc_slots = st.ep2_alloc_slots[size_t(layer)] > 0 ? st.ep2_alloc_slots[size_t(layer)] : slots;
    const int static_count = st.ep2_static_count[size_t(layer)] > 0 ? st.ep2_static_count[size_t(layer)] : alloc_slots;
    const int predict_slots = q122_ep2_predict_requested() ?
        std::min(q122_ep2_predict_slots_requested(), std::max(0, alloc_slots - static_count)) : 0;
    const int reactive_end = alloc_slots - predict_slots;
    const int n_ids = std::min<int>(ids->ne[0], Q122_EP2_MAX_ACTIVE);
    int selected = 0;
    int l1_selected = 0;
    int dyn_candidate = -1, dyn_candidate_pos = -1, dyn_candidate_hits = -1, dyn_victim = -1;
    bool dyn_async = false;
    int sel_expert[Q122_EP2_MAX_ACTIVE] = {-1,-1,-1,-1,-1,-1,-1,-1};
    int sel_pos[Q122_EP2_MAX_ACTIVE] = {-1,-1,-1,-1,-1,-1,-1,-1};
    int sel_slot[Q122_EP2_MAX_ACTIVE] = {-1,-1,-1,-1,-1,-1,-1,-1};
    bool sel_l3[Q122_EP2_MAX_ACTIVE] = {false,false,false,false,false,false,false,false};
    int l3_selected = 0;
    int steal_count = 0;
    int steal_expert[4] = {-1,-1,-1,-1};
    for (int i = 0; i < n_ids && selected < Q122_EP2_MAX_ACTIVE; ++i) {
        const int e = *reinterpret_cast<const int32_t *>(static_cast<const char *>(ids->data) + size_t(i) * ids->nb[0]);
        if (e < 0 || e >= 512) continue;
        const bool l1_owned = q122_hybrid_gpu_owns_expert(layer, e) ||
            q122_hybrid_zerocopy_gpu_owner_local(layer, e);
        int slot_id = -1;
        bool late_predict = false, late_async = false;
        for (int si = 0; si < alloc_slots; ++si) {
            auto & c = st.ep2_cache[size_t(layer)][size_t(si)];
            if (c.ready && c.expert == e) {
                slot_id = si;
                if (c.prefetched) { ++st.ep2_predict_hits; c.prefetched = false; }
                q122_ep2_slru_touch(st, layer, si, static_count, reactive_end);
                break;
            }
            if (c.prefetch_pending && c.pending_expert == e) {
                if (c.pending_predictive) late_predict = true; else late_async = true;
            }
        }
        int l3_slot = -1;
        if (slot_id < 0 && q122_ep2_l3_host_slots_requested() > 0) {
            const auto & l3 = st.ep2_l3_host[size_t(layer)];
            for (int li = 0; li < l3.count; ++li) { if (l3.experts[li] == e) { l3_slot = li; break; } }
        }
        if (l1_owned) {
            const bool can_steal = q122_ep2_steal_requested() && slot_id >= 0 &&
                steal_count < q122_ep2_steal_max_requested();
            if (!can_steal) { ++l1_selected; continue; }
            steal_expert[steal_count++] = e;
        }
        if (slot_id < 0) { if (late_predict) ++st.ep2_predict_late; if (late_async) ++st.ep2_async_admit_late; }
        if (slot_id < 0 && l3_slot >= 0) {
            sel_expert[selected] = e; sel_pos[selected] = i; sel_slot[selected] = l3_slot; sel_l3[selected] = true;
            ++selected; ++l3_selected; ++st.ep2_l3_host_hits;
            if (reactive_end > static_count) {
                auto & seen = st.ep2_seen[size_t(layer)][size_t(e)];
                if (seen < 255) ++seen;
                if (int(seen) > dyn_candidate_hits) { dyn_candidate=e; dyn_candidate_pos=i; dyn_candidate_hits=int(seen); }
            }
            continue;
        }
        if (slot_id < 0) {
            if (reactive_end > static_count) {
                auto & seen = st.ep2_seen[size_t(layer)][size_t(e)];
                if (seen < 255) ++seen;
                if (int(seen) > dyn_candidate_hits) { dyn_candidate=e; dyn_candidate_pos=i; dyn_candidate_hits=int(seen); }
            }
            continue;
        }
        sel_expert[selected] = e;
        sel_pos[selected] = i;
        sel_slot[selected] = slot_id;
        ++selected;
    }
    const uint64_t dyn_freeze_after = q122_ep2_dynamic_freeze_after_requested();
    if (dyn_candidate >= 0 && dyn_candidate_hits >= q122_ep2_dynamic_admit_hits_requested() && selected < Q122_EP2_MAX_ACTIVE &&
        (dyn_freeze_after == 0 || ep2_token_est < dyn_freeze_after)) {
        const uint64_t tok = ep2_token_est;
        const uint64_t epoch = tok / uint64_t(q122_ep2_dynamic_interval_requested());
        if (st.ep2_dyn_epoch != epoch) { st.ep2_dyn_epoch=epoch; st.ep2_dyn_swaps_epoch=0; }
        const uint64_t dyn_fast_until = q122_ep2_dynamic_fast_until_requested();
        const int dyn_swap_limit = (dyn_fast_until > 0 && tok < dyn_fast_until) ?
            q122_ep2_dynamic_fast_swaps_requested() : q122_ep2_dynamic_max_swaps_requested();
        if (st.ep2_dyn_swaps_epoch < dyn_swap_limit) {
            uint64_t oldest=UINT64_MAX;
            int protected_fallback=-1; uint64_t protected_oldest=UINT64_MAX;
            for (int si=static_count; si<reactive_end; ++si) {
                const auto & c=st.ep2_cache[size_t(layer)][size_t(si)];
                if (c.prefetch_pending) continue;
                bool in_use = false;
                for (int j=0; j<selected; ++j) if (sel_slot[j] == si) { in_use = true; break; }
                if (in_use) continue;
                if (!c.ready) { dyn_victim=si; break; }
                if (q122_ep2_slru_requested() && c.protected_hot) {
                    if (c.last_use < protected_oldest) { protected_oldest=c.last_use; protected_fallback=si; }
                    continue;
                }
                if (c.last_use < oldest) { oldest=c.last_use; dyn_victim=si; }
            }
            if (dyn_victim < 0 && protected_fallback >= 0) dyn_victim=protected_fallback;
            if (dyn_victim >= 0) {
                ++st.ep2_dyn_swaps_epoch; ++st.ep2_dyn_swaps_total;
                if (q122_ep2_async_admit_requested()) {
                    dyn_async = q122_ep2_async_admit_enqueue(run_ctx, st, layer, dyn_victim, dyn_candidate, gate_w, up_w, down_w);
                    if (!dyn_async) dyn_victim = -1;
                } else {
                    sel_expert[selected]=dyn_candidate; sel_pos[selected]=dyn_candidate_pos; sel_slot[selected]=dyn_victim; ++selected;
                }
            }
        }
    }
    if (q122_ep2_steal_requested() || st.ep2_steal_mask_device[size_t(layer)]) {
        q122_ep2_steal_publish(ctx, st, layer, steal_expert, steal_count);
        if (single_device_epoch) ggml_cuda_set_device(run_ctx->device);
    }
    {
        static uint64_t diag_layers = 0, diag_l1 = 0, diag_l2 = 0, diag_cpu = 0;
        static uint64_t diag_l3 = 0;
        ++diag_layers; diag_l1 += uint64_t(l1_selected); diag_l2 += uint64_t(selected - l3_selected); diag_l3 += uint64_t(l3_selected);
        diag_cpu += uint64_t(std::max(0, n_ids - l1_selected - selected));
        if ((diag_layers % 512u) == 0u) {
            const double den = double(diag_layers) * double(n_ids);
            std::fprintf(stderr, "Q122 L123_DIAG layers=%llu l1=%.2f%% l2=%.2f%% l3=%.2f%% cpu=%.2f%% avg_cpu=%.3f\n",
                (unsigned long long) diag_layers, 100.0*diag_l1/den, 100.0*diag_l2/den, 100.0*diag_l3/den, 100.0*diag_cpu/den,
                double(diag_cpu)/double(diag_layers));
            if (q122_ep2_predict_requested()) {
                const double hr = st.ep2_predict_published ? 100.0 * double(st.ep2_predict_hits) / double(st.ep2_predict_published) : 0.0;
                std::fprintf(stderr, "Q122 L2_PRED summary issued=%llu published=%llu hits=%llu late=%llu wasted=%llu hit_pct=%.2f h2d=%.1fMiB\n",
                    (unsigned long long)st.ep2_predict_issued, (unsigned long long)st.ep2_predict_published,
                    (unsigned long long)st.ep2_predict_hits, (unsigned long long)st.ep2_predict_late,
                    (unsigned long long)st.ep2_predict_wasted, hr, double(st.ep2_predict_h2d_bytes)/(1024.0*1024.0));
            }
            if (q122_ep2_async_admit_requested()) {
                std::fprintf(stderr, "Q122 L2_ASYNC summary issued=%llu published=%llu late=%llu h2d=%.1fMiB ring_used=%llu ring_busy_skip=%llu staged=%.1fMiB\n",
                    (unsigned long long)st.ep2_async_admit_issued, (unsigned long long)st.ep2_async_admit_published,
                    (unsigned long long)st.ep2_async_admit_late, double(st.ep2_async_admit_h2d_bytes)/(1024.0*1024.0),
                    (unsigned long long)st.ep2_pinned_ring_used, (unsigned long long)st.ep2_pinned_ring_busy_skip,
                    double(st.ep2_pinned_stage_bytes)/(1024.0*1024.0));
            }
            if (q122_ep2_bg_admit_requested()) {
                auto & bw = q122_ep2_bg_worker();
                std::lock_guard<std::mutex> bl(bw.mutex);
                std::fprintf(stderr, "Q122 L2_BG submitted=%llu completed=%llu rejected=%llu queued=%zu\n",
                    (unsigned long long)bw.submitted, (unsigned long long)bw.completed,
                    (unsigned long long)bw.rejected, bw.queue.size());
            }
            std::fflush(stderr);
        }
    }
    if (ep2_stage_profile) ep2_t_route = uint64_t(ggml_time_us());
    if (selected <= 0) {
        q122_ep2_predict_process(run_ctx, st, layer, ids, n_ids);
        if (single_device_epoch) ggml_cuda_set_device(ctx->device);
        return false;
    }

    ggml_hotexpert_hybrid_spill_clear(layer);
    for (int j = 0; j < selected; ++j) ggml_hotexpert_hybrid_spill_add(layer, sel_expert[j]);

    const size_t in_bytes = size_t(gate_src1->ne[0]) * sizeof(float);
    const int64_t mid_dim = gate_w->ne[1];
    const int64_t out_dim = down_w->ne[1];
    const size_t mid_bytes = size_t(mid_dim) * sizeof(float);
    const size_t out_bytes = size_t(out_dim) * sizeof(float);
    if (up_w->ne[1] != mid_dim || down_w->ne[0] != mid_dim || gate_src1->ne[0] != gate_w->ne[0]) {
        if (single_device_epoch) ggml_cuda_set_device(ctx->device);
        return false;
    }

    if (!single_device_epoch) ggml_cuda_set_device(run_ctx->device);
    const bool ep2_batched = q122_ep2_batched_requested() && selected > 1 && l3_selected == 0;
    const size_t active_rows = ep2_batched ? size_t(selected) : size_t(1);
    q122_hybrid_ensure_device_buffer(&st.d_spill_src, &st.spill_src_cap, in_bytes);
    if (ep2_batched) q122_hybrid_ensure_device_buffer(&st.d_spill_ids, &st.spill_ids_cap, size_t(selected) * sizeof(int32_t));
    q122_hybrid_ensure_device_buffer(&st.d_spill_gate, &st.spill_gate_cap, mid_bytes * active_rows);
    q122_hybrid_ensure_device_buffer(&st.d_spill_up, &st.spill_up_cap, mid_bytes * active_rows);
    q122_hybrid_ensure_device_buffer(&st.d_spill_act, &st.spill_act_cap, mid_bytes * active_rows);
    q122_hybrid_ensure_device_buffer(&st.d_spill_out, &st.spill_out_cap, out_bytes * active_rows);
    q122_hybrid_ensure_host_buffer(&st.h_spill_out, &st.h_spill_out_cap, out_bytes * size_t(selected));
    if (!st.spill_done) CUDA_CHECK(cudaEventCreateWithFlags(&st.spill_done, cudaEventDisableTiming));

    constexpr int spill_stream_no = GGML_CUDA_MAX_STREAMS - 2;
    cudaStream_t stream = run_ctx->stream(run_ctx->device, spill_stream_no);
    const int saved_stream_no = run_ctx->curr_stream_no;
    run_ctx->curr_stream_no = spill_stream_no;
    if (q122_ep2_pinned_input_requested()) {
        q122_hybrid_ensure_host_buffer(&st.h_spill_src_pinned, &st.h_spill_src_pinned_cap, in_bytes);
        std::memcpy(st.h_spill_src_pinned, gate_src1->data, in_bytes);
        CUDA_CHECK(cudaMemcpyAsync(st.d_spill_src, st.h_spill_src_pinned, in_bytes, cudaMemcpyHostToDevice, stream));
    } else {
        CUDA_CHECK(cudaMemcpyAsync(st.d_spill_src, gate_src1->data, in_bytes, cudaMemcpyHostToDevice, stream));
    }
    if (dyn_victim >= 0 && !dyn_async) {
        auto & slot = st.ep2_cache[size_t(layer)][size_t(dyn_victim)];
        const size_t gs=gate_w->nb[2], us=up_w->nb[2], ds=down_w->nb[2];
        CUDA_CHECK(cudaMemcpyAsync(slot.gate, static_cast<const char *>(gate_w->data)+size_t(dyn_candidate)*gs, gs, cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(slot.up, static_cast<const char *>(up_w->data)+size_t(dyn_candidate)*us, us, cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(slot.down, static_cast<const char *>(down_w->data)+size_t(dyn_candidate)*ds, ds, cudaMemcpyHostToDevice, stream));
        slot.expert=dyn_candidate; slot.ready=true; slot.dyn_hits=0; slot.protected_hot=false; slot.last_use=++st.ep2_clock;
        st.ep2_cache_h2d_bytes += gs+us+ds;
        if (st.ep2_dyn_swaps_total <= 16 || (st.ep2_dyn_swaps_total % 64u)==0u) {
            std::fprintf(stderr, "Q122 L2_DYN swap=%llu token=%llu layer=%d slot=%d expert=%d hits=%d epoch_swaps=%d\n",
                (unsigned long long)st.ep2_dyn_swaps_total, (unsigned long long)ep2_token_est,
                layer, dyn_victim, dyn_candidate, dyn_candidate_hits, st.ep2_dyn_swaps_epoch);
            std::fflush(stderr);
        }
    }

    if (ep2_stage_profile) ep2_t_setup = uint64_t(ggml_time_us());
    ggml_tensor x_gate = *gate_src1;
    q122_hybrid_make_contig_f32(x_gate, st.d_spill_src, gate_w->ne[0], 1);
    ggml_tensor out_gate = *gate_dst;
    q122_hybrid_make_contig_f32(out_gate, st.d_spill_gate, mid_dim, 1);
    ggml_tensor out_up = out_gate; out_up.data = st.d_spill_up;
    ggml_tensor x_down = x_gate;
    q122_hybrid_make_contig_f32(x_down, st.d_spill_act, mid_dim, 1);
    ggml_tensor out_down = out_gate;
    q122_hybrid_make_contig_f32(out_down, st.d_spill_out, out_dim, 1);

    if (ep2_batched) {
        int32_t slot_ids[Q122_EP2_MAX_ACTIVE] = {};
        for (int j = 0; j < selected; ++j) {
            slot_ids[j] = sel_slot[j];
            st.ep2_cache[size_t(layer)][size_t(sel_slot[j])].last_use = ++st.ep2_clock;
        }
        CUDA_CHECK(cudaMemcpyAsync(st.d_spill_ids, slot_ids, size_t(selected) * sizeof(int32_t), cudaMemcpyHostToDevice, stream));

        ggml_tensor ids_d = *ids;
        ids_d.data = st.d_spill_ids;
        ids_d.ne[0] = selected; ids_d.ne[1] = 1; ids_d.ne[2] = 1; ids_d.ne[3] = 1;
        ids_d.nb[0] = sizeof(int32_t); ids_d.nb[1] = size_t(selected) * sizeof(int32_t);
        ids_d.nb[2] = ids_d.nb[1]; ids_d.nb[3] = ids_d.nb[2];

        const int cache_slots = q122_ep2_slots_requested();
        ggml_tensor w_gate = *gate_w, w_up = *up_w, w_down = *down_w;
        w_gate.data = st.ep2_slab_gate[size_t(layer)]; w_gate.ne[2] = cache_slots; w_gate.ne[3] = 1;
        w_up.data   = st.ep2_slab_up[size_t(layer)];   w_up.ne[2]   = cache_slots; w_up.ne[3]   = 1;
        w_down.data = st.ep2_slab_down[size_t(layer)]; w_down.ne[2] = cache_slots; w_down.ne[3] = 1;

        q122_hybrid_make_contig_f32(out_gate, st.d_spill_gate, mid_dim, selected);
        out_up = out_gate; out_up.data = st.d_spill_up;
        const bool ep2_fused_gu = q122_ep2_fused_gu_requested() &&
            (w_up.type == GGML_TYPE_Q8_0 || w_up.type == GGML_TYPE_MXFP4) && w_gate.type == w_up.type;
        if (ep2_fused_gu) {
            ggml_tensor fused_dst = out_gate;
            fused_dst.data = st.d_spill_act;
            ggml_cuda_mm_fusion_args_host fusion_data{};
            fusion_data.gate = &w_gate;
            fusion_data.glu_op = GGML_GLU_OP_SWIGLU;
            ggml_cuda_mul_mat_vec_q(*run_ctx, &w_up, &x_gate, &ids_d, &fused_dst, &fusion_data);
        } else {
            ggml_cuda_mul_mat_vec_q(*run_ctx, &w_gate, &x_gate, &ids_d, &out_gate, nullptr);
            ggml_cuda_mul_mat_vec_q(*run_ctx, &w_up, &x_gate, &ids_d, &out_up, nullptr);
            const size_t act_elems = size_t(mid_dim) * size_t(selected);
            const int threads = 256;
            const int blocks = int((act_elems + threads - 1) / threads);
            q122_hybrid_swiglu_f32_kernel<<<blocks, threads, 0, stream>>>(
                static_cast<const float *>(st.d_spill_gate), static_cast<const float *>(st.d_spill_up),
                static_cast<float *>(st.d_spill_act), act_elems);
            CUDA_CHECK(cudaGetLastError());
        }
        q122_hybrid_make_contig_f32(x_down, st.d_spill_act, mid_dim, selected);
        q122_hybrid_make_contig_f32(out_down, st.d_spill_out, out_dim, selected);
        ggml_cuda_mul_mat_vec_q(*run_ctx, &w_down, &x_down, &ids_d, &out_down, nullptr);
        CUDA_CHECK(cudaMemcpyAsync(st.h_spill_out, st.d_spill_out, out_bytes * size_t(selected), cudaMemcpyDeviceToHost, stream));
    } else {
        for (int j = 0; j < selected; ++j) {
            void * gate_ptr = nullptr; void * up_ptr = nullptr; void * down_ptr = nullptr;
            if (sel_l3[j]) {
                auto & l3 = st.ep2_l3_host[size_t(layer)];
                unsigned char * base = l3.dev + size_t(sel_slot[j]) * l3.stride;
                gate_ptr = base; up_ptr = base + l3.gate_bytes; down_ptr = base + l3.gate_bytes + l3.up_bytes;
            } else {
                auto & slot = st.ep2_cache[size_t(layer)][size_t(sel_slot[j])];
                slot.last_use = ++st.ep2_clock;
                gate_ptr = slot.gate; up_ptr = slot.up; down_ptr = slot.down;
            }
            ggml_tensor w_gate{}, w_up{}, w_down{};
            q122_hybrid_make_single_q8_weight(w_gate, gate_w, gate_ptr);
            q122_hybrid_make_single_q8_weight(w_up, up_w, up_ptr);
            q122_hybrid_make_single_q8_weight(w_down, down_w, down_ptr);
            const bool ep2_fused_gu = q122_ep2_fused_gu_requested() &&
                (w_up.type == GGML_TYPE_Q8_0 || w_up.type == GGML_TYPE_MXFP4) && w_gate.type == w_up.type;
            if (ep2_fused_gu) {
                ggml_tensor fused_dst = out_gate;
                fused_dst.data = st.d_spill_act;
                ggml_cuda_mm_fusion_args_host fusion_data{};
                fusion_data.gate = &w_gate;
                fusion_data.glu_op = GGML_GLU_OP_SWIGLU;
                ggml_cuda_mul_mat_vec_q(*run_ctx, &w_up, &x_gate, nullptr, &fused_dst, &fusion_data);
            } else {
                ggml_cuda_mul_mat_vec_q(*run_ctx, &w_gate, &x_gate, nullptr, &out_gate, nullptr);
                ggml_cuda_mul_mat_vec_q(*run_ctx, &w_up, &x_gate, nullptr, &out_up, nullptr);
                const int threads = 256;
                const int blocks = int((size_t(mid_dim) + threads - 1) / threads);
                q122_hybrid_swiglu_f32_kernel<<<blocks, threads, 0, stream>>>(
                    static_cast<const float *>(st.d_spill_gate), static_cast<const float *>(st.d_spill_up),
                    static_cast<float *>(st.d_spill_act), size_t(mid_dim));
                CUDA_CHECK(cudaGetLastError());
            }
            ggml_cuda_mul_mat_vec_q(*run_ctx, &w_down, &x_down, nullptr, &out_down, nullptr);
            CUDA_CHECK(cudaMemcpyAsync(st.h_spill_out + size_t(j) * size_t(out_dim), st.d_spill_out,
                out_bytes, cudaMemcpyDeviceToHost, stream));
        }
    }
    CUDA_CHECK(cudaEventRecord(st.spill_done, stream));
    if (ep2_stage_profile) {
        const uint64_t ep2_t_end = uint64_t(ggml_time_us());
        static uint64_t prof_n = 0, prof_pre = 0, prof_route = 0, prof_setup = 0, prof_enqueue = 0;
        ++prof_n;
        prof_pre += ep2_t_pre - ep2_t0;
        prof_route += ep2_t_route - ep2_t_pre;
        prof_setup += ep2_t_setup - ep2_t_route;
        prof_enqueue += ep2_t_end - ep2_t_setup;
        if ((prof_n % 512u) == 0u) {
            std::fprintf(stderr,
                "Q122 EP2_STAGE n=%llu pre=%.2fus route=%.2fus setup=%.2fus enqueue=%.2fus total=%.2fus\n",
                (unsigned long long) prof_n,
                double(prof_pre)/double(prof_n), double(prof_route)/double(prof_n),
                double(prof_setup)/double(prof_n), double(prof_enqueue)/double(prof_n),
                double(prof_pre+prof_route+prof_setup+prof_enqueue)/double(prof_n));
            std::fflush(stderr);
        }
    }
    q122_ep2_predict_process(run_ctx, st, layer, ids, n_ids);
    run_ctx->curr_stream_no = saved_stream_no;
    ggml_cuda_set_device(ctx->device);

    st.spill_active = true;
    st.spill_layer = layer;
    st.spill_count = selected;
    st.spill_expert = sel_expert[0];
    st.spill_pos = sel_pos[0];
    st.spill_rows = 1;
    for (int j = 0; j < Q122_EP2_MAX_ACTIVE; ++j) {
        st.spill_experts[j] = j < selected ? sel_expert[j] : -1;
        st.spill_positions[j] = j < selected ? sel_pos[j] : -1;
    }
    ++st.spill_layers;
    if (st.spill_layers <= 20 || (st.spill_layers % 512u) == 0u) {
        std::fprintf(stderr, "Q122 L2_MULTI layer=%d count=%d l3=%d", layer, selected, l3_selected);
        for (int j = 0; j < selected; ++j) std::fprintf(stderr, " e%d=%d@%d", j, sel_expert[j], sel_pos[j]);
        std::fprintf(stderr, "\n"); std::fflush(stderr);
    }
    return true;
}

static bool q122_hybrid_launch_current_spill(
        ggml_backend_cuda_context * ctx,
        q122_hybrid_cuda_state & st,
        int layer,
        const ggml_tensor * gate_w,
        const ggml_tensor * gate_src1,
        const ggml_tensor * ids,
        const ggml_tensor * gate_dst) {
    st.spill_active = false;
    st.spill_layer = layer;
    st.spill_expert = -1;
    st.spill_pos = -1;
    st.spill_rows = 1;
    st.spill_count = 0;
    for (int r = 0; r < 4; ++r) st.spill_pos_rows[r] = -1;
    for (int j = 0; j < Q122_EP2_MAX_ACTIVE; ++j) { st.spill_experts[j] = -1; st.spill_positions[j] = -1; }
    ggml_hotexpert_hybrid_spill_publish(layer, -1);

    const int spill_rows = ids ? int(ids->ne[1]) : 1;
    const bool ep2_mtp_rows = spill_rows >= 2 && spill_rows <= 4 && [] {
        const char * v = std::getenv("Q122_EP2_MTP_MULTIROW");
        return v && std::strcmp(v, "1") == 0;
    }();
    if (!q122_hybrid_current_spill_requested() || !q122_hybrid_full_layer_requested() ||
        !q122_hybrid_spill_layer_allowed(layer) ||
        q122_hybrid_full_compact_requested() || q122_hybrid_full_par_up_requested() ||
        (q122_hybrid_full_fused_gu_requested() && !ep2_mtp_rows && !q122_ep2_multi_requested()) || q122_hybrid_compact_requested() ||
        (q122_hybrid_zerocopy_permille_local() > 0 && !q122_ep2_multi_requested())) {
        return false;
    }
    if (!gate_w || !gate_src1 || !ids || !gate_dst || ids->ne[0] <= 0) return false;

    if (spill_rows == 1 && q122_ep2_multi_requested() &&
        q122_hybrid_launch_l2_multi(ctx, st, layer, gate_w, gate_src1, ids, gate_dst)) {
        return true;
    }

    const ggml_tensor * up_w = ggml_hotexpert_hybrid_get_weight(layer, GGML_HOTEXPERT_HYBRID_KIND_UP);
    const ggml_tensor * down_w = ggml_hotexpert_hybrid_get_weight(layer, GGML_HOTEXPERT_HYBRID_KIND_DOWN);
    if (!up_w || !down_w || gate_w->type != GGML_TYPE_Q8_0 || up_w->type != GGML_TYPE_Q8_0 || down_w->type != GGML_TYPE_Q8_0) return false;

    // Static HotLayer prewarming is layer-driven, not route-driven. Build the
    // private GPU1 context and populate the entire configured rank window before
    // inspecting the current token. This guarantees all MoE layers are resident
    // even when the first warmup token does not route through that rank window.
    ggml_backend_cuda_context * run_ctx = ctx;
    const int requested_device = q122_hybrid_spill_device_requested();
    if (requested_device != ctx->device) {
        if (requested_device < 0 || requested_device >= ggml_backend_cuda_get_device_count()) return false;
        if (!st.spill_backend || !st.spill_ctx || st.spill_device != requested_device) {
            st.spill_backend = ggml_backend_cuda_init(requested_device);
            if (!st.spill_backend) return false;
            st.spill_ctx = static_cast<ggml_backend_cuda_context *>(st.spill_backend->context);
            st.spill_device = requested_device;
            std::fprintf(stderr, "Q122 EP2: private spill backend device=%d ctx=%p\n", requested_device, (void *) st.spill_ctx);
            std::fflush(stderr);
        }
        run_ctx = st.spill_ctx;
    }
    ggml_cuda_set_device(run_ctx->device);
    const bool ep2_persist = q122_ep2_persist_requested() && requested_device != ctx->device;
    if (ep2_persist && q122_ep2_static_requested()) {
        (void) q122_ep2_static_prewarm_layer(run_ctx, st, layer, gate_w, up_w, down_w);
    }
    ggml_cuda_set_device(ctx->device);

    int cold_count = 0;
    int spill_expert = -1;
    int spill_pos = -1;
    int spill_positions[4] = {-1, -1, -1, -1};
    int ep2_slot = -1;

    const int n_ids = std::min<int>(ids->ne[0], 16);
    if (spill_rows == 1) {
        for (int i = 0; i < n_ids; ++i) {
            const int e = *reinterpret_cast<const int32_t *>(static_cast<const char *>(ids->data) + size_t(i) * ids->nb[0]);
            if (e < 0 || e >= 512) continue;
            if (!q122_ep2_profile_contains(st, layer, e)) continue;
            if (!q122_ep2_candidate_admitted(st, layer, e)) continue;
            if (!q122_hybrid_gpu_owns_expert(layer, e)) {
                ++cold_count;
                if (spill_expert < 0) {
                    spill_expert = e;
                    spill_pos = i;
                    spill_positions[0] = i;
                }
            }
        }
    } else if (ep2_mtp_rows) {
        // Safe multirow ownership: only offload an expert that appears in EVERY
        // verification row. CPU may then skip the whole expert without a row mask.
        // Prefer an already-cached common expert to avoid PCIe refill on MTP verify.
        int first_common = -1;
        int first_pos[4] = {-1,-1,-1,-1};
        int hit_common = -1;
        int hit_pos[4] = {-1,-1,-1,-1};
        const int slots = q122_ep2_slots_requested();
        for (int i = 0; i < n_ids; ++i) {
            const int e = *reinterpret_cast<const int32_t *>(static_cast<const char *>(ids->data) + size_t(i) * ids->nb[0]);
            if (e < 0 || e >= 512 || q122_hybrid_gpu_owns_expert(layer, e) ||
                !q122_ep2_profile_contains(st, layer, e)) continue;
            int pos[4] = {i,-1,-1,-1};
            bool common = true;
            for (int r = 1; r < spill_rows && common; ++r) {
                for (int j = 0; j < n_ids; ++j) {
                    const int er = *reinterpret_cast<const int32_t *>(static_cast<const char *>(ids->data) + size_t(r) * ids->nb[1] + size_t(j) * ids->nb[0]);
                    if (er == e) { pos[r] = j; break; }
                }
                if (pos[r] < 0) common = false;
            }
            if (!common) continue;
            if (!q122_ep2_candidate_admitted(st, layer, e)) continue;
            ++cold_count;
            if (first_common < 0) {
                first_common = e;
                for (int r = 0; r < spill_rows; ++r) first_pos[r] = pos[r];
            }
            for (int si = 0; si < slots; ++si) {
                const auto & c = st.ep2_cache[size_t(layer)][size_t(si)];
                if (c.ready && c.expert == e) {
                    hit_common = e;
                    for (int r = 0; r < spill_rows; ++r) hit_pos[r] = pos[r];
                    break;
                }
            }
            if (hit_common >= 0) break;
        }
        spill_expert = hit_common >= 0 ? hit_common : first_common;
        const int * chosen = hit_common >= 0 ? hit_pos : first_pos;
        if (spill_expert >= 0) {
            for (int r = 0; r < spill_rows; ++r) spill_positions[r] = chosen[r];
            spill_pos = spill_positions[0];
        }
    }
    if (ep2_persist) {
        if (spill_expert < 0 || spill_pos < 0) return false;
    } else if (cold_count < q122_hybrid_spill_min_cold() || spill_expert < 0 || spill_pos < 0) {
        return false;
    }

        ggml_cuda_set_device(run_ctx->device);

    bool ep2_selected_hit = false;
    if (ep2_persist) {
        const int slots = q122_ep2_slots_requested();
        uint64_t oldest = UINT64_MAX;
        int victim = 0;
        for (int i = 0; i < slots; ++i) {
            auto & c = st.ep2_cache[size_t(layer)][size_t(i)];
            if (c.ready && c.expert == spill_expert) {
                ep2_slot = i;
                ep2_selected_hit = true;
                break;
            }
            if (!c.ready) {
                victim = i;
                oldest = 0;
                continue;
            }
            if (oldest != 0 && c.last_use < oldest) {
                oldest = c.last_use;
                victim = i;
            }
        }
        if (ep2_slot < 0 && q122_ep2_static_requested()) return false;
        if (ep2_slot < 0) ep2_slot = victim;
    }

    const size_t gate_slice = gate_w->nb[2];
    const size_t up_slice = up_w->nb[2];
    const size_t down_slice = down_w->nb[2];
    const size_t max_slice = std::max({gate_slice, up_slice, down_slice});
    const size_t in_row_bytes = size_t(gate_src1->ne[0]) * sizeof(float);
    const size_t in_bytes = in_row_bytes * size_t(spill_rows);
    const int64_t mid_dim = gate_w->ne[1];
    const int64_t out_dim = down_w->ne[1];
    const size_t mid_row_bytes = size_t(mid_dim) * sizeof(float);
    const size_t out_row_bytes = size_t(out_dim) * sizeof(float);
    const size_t mid_bytes = mid_row_bytes * size_t(spill_rows);
    const size_t out_bytes = out_row_bytes * size_t(spill_rows);
    if (up_w->ne[1] != mid_dim || down_w->ne[0] != mid_dim || gate_src1->ne[0] != gate_w->ne[0]) return false;

    void * gate_weight_ptr = nullptr;
    void * up_weight_ptr = nullptr;
    void * down_weight_ptr = nullptr;
    bool ep2_cache_hit = false;
    size_t ep2_h2d_this = 0;
    if (ep2_persist) {
        auto & slot = st.ep2_cache[size_t(layer)][size_t(ep2_slot)];
        if (!ep2_selected_hit || !slot.ready || slot.expert != spill_expert) {
            if (!slot.gate || slot.gate_bytes < gate_slice) {
                if (slot.gate) CUDA_CHECK(cudaFree(slot.gate));
                CUDA_CHECK(cudaMalloc(&slot.gate, gate_slice)); slot.gate_bytes = gate_slice;
            }
            if (!slot.up || slot.up_bytes < up_slice) {
                if (slot.up) CUDA_CHECK(cudaFree(slot.up));
                CUDA_CHECK(cudaMalloc(&slot.up, up_slice)); slot.up_bytes = up_slice;
            }
            if (!slot.down || slot.down_bytes < down_slice) {
                if (slot.down) CUDA_CHECK(cudaFree(slot.down));
                CUDA_CHECK(cudaMalloc(&slot.down, down_slice)); slot.down_bytes = down_slice;
            }
            CUDA_CHECK(cudaMemcpyAsync(slot.gate,
                static_cast<const char *>(gate_w->data) + size_t(spill_expert) * gate_slice,
                gate_slice, cudaMemcpyHostToDevice, run_ctx->stream(run_ctx->device, GGML_CUDA_MAX_STREAMS - 2)));
            CUDA_CHECK(cudaMemcpyAsync(slot.up,
                static_cast<const char *>(up_w->data) + size_t(spill_expert) * up_slice,
                up_slice, cudaMemcpyHostToDevice, run_ctx->stream(run_ctx->device, GGML_CUDA_MAX_STREAMS - 2)));
            CUDA_CHECK(cudaMemcpyAsync(slot.down,
                static_cast<const char *>(down_w->data) + size_t(spill_expert) * down_slice,
                down_slice, cudaMemcpyHostToDevice, run_ctx->stream(run_ctx->device, GGML_CUDA_MAX_STREAMS - 2)));
            slot.expert = spill_expert;
            slot.ready = true;
            ++st.ep2_cache_misses;
            ep2_h2d_this = gate_slice + up_slice + down_slice;
            st.ep2_cache_h2d_bytes += ep2_h2d_this;
        } else {
            ep2_cache_hit = true;
            ++st.ep2_cache_hits;
        }
        slot.last_use = ++st.ep2_clock;
        gate_weight_ptr = slot.gate;
        up_weight_ptr = slot.up;
        down_weight_ptr = slot.down;
    } else {
        q122_hybrid_ensure_device_buffer(&st.d_spill_w, &st.spill_w_cap, max_slice);
        gate_weight_ptr = up_weight_ptr = down_weight_ptr = st.d_spill_w;
    }
    q122_hybrid_ensure_device_buffer(&st.d_spill_src, &st.spill_src_cap, in_bytes);
    q122_hybrid_ensure_device_buffer(&st.d_spill_gate, &st.spill_gate_cap, mid_bytes);
    q122_hybrid_ensure_device_buffer(&st.d_spill_up, &st.spill_up_cap, mid_bytes);
    q122_hybrid_ensure_device_buffer(&st.d_spill_act, &st.spill_act_cap, mid_bytes);
    q122_hybrid_ensure_device_buffer(&st.d_spill_out, &st.spill_out_cap, out_bytes);
    q122_hybrid_ensure_host_buffer(&st.h_spill_out, &st.h_spill_out_cap, out_bytes);
    if (!st.spill_done) CUDA_CHECK(cudaEventCreateWithFlags(&st.spill_done, cudaEventDisableTiming));

    constexpr int spill_stream_no = GGML_CUDA_MAX_STREAMS - 2;
    cudaStream_t spill_stream = run_ctx->stream(run_ctx->device, spill_stream_no);
    const int saved_stream_no = run_ctx->curr_stream_no;
    run_ctx->curr_stream_no = spill_stream_no;

    // Gather one activation vector per verification row into a contiguous tiny
    // matrix on GPU1. src1 uses ne[2] for MTP rows while ne[1] is typically 1.
    for (int r = 0; r < spill_rows; ++r) {
        const char * src_row = static_cast<const char *>(gate_src1->data) + size_t(r) * gate_src1->nb[2];
        CUDA_CHECK(cudaMemcpyAsync(static_cast<char *>(st.d_spill_src) + size_t(r) * in_row_bytes,
            src_row, in_row_bytes, cudaMemcpyHostToDevice, spill_stream));
    }

    ggml_tensor x_gate = *gate_src1;
    q122_hybrid_make_contig_f32(x_gate, st.d_spill_src, gate_w->ne[0], spill_rows);
    ggml_tensor out_gate = *gate_dst;
    q122_hybrid_make_contig_f32(out_gate, st.d_spill_gate, mid_dim, spill_rows);
    ggml_tensor w_gate{};
    q122_hybrid_make_single_q8_weight(w_gate, gate_w, gate_weight_ptr);
    if (!ep2_persist) CUDA_CHECK(cudaMemcpyAsync(st.d_spill_w,
        static_cast<const char *>(gate_w->data) + size_t(spill_expert) * gate_slice,
        gate_slice, cudaMemcpyHostToDevice, spill_stream));
    ggml_cuda_mul_mat_vec_q(*run_ctx, &w_gate, &x_gate, nullptr, &out_gate, nullptr);

    ggml_tensor out_up = out_gate;
    out_up.data = st.d_spill_up;
    ggml_tensor w_up{};
    q122_hybrid_make_single_q8_weight(w_up, up_w, up_weight_ptr);
    if (!ep2_persist) CUDA_CHECK(cudaMemcpyAsync(st.d_spill_w,
        static_cast<const char *>(up_w->data) + size_t(spill_expert) * up_slice,
        up_slice, cudaMemcpyHostToDevice, spill_stream));
    ggml_cuda_mul_mat_vec_q(*run_ctx, &w_up, &x_gate, nullptr, &out_up, nullptr);

    const int threads = 256;
    const size_t act_elems = size_t(mid_dim) * size_t(spill_rows);
    const int blocks = int((act_elems + threads - 1) / threads);
    q122_hybrid_swiglu_f32_kernel<<<blocks, threads, 0, spill_stream>>>(
        static_cast<const float *>(st.d_spill_gate), static_cast<const float *>(st.d_spill_up),
        static_cast<float *>(st.d_spill_act), act_elems);
    CUDA_CHECK(cudaGetLastError());

    ggml_tensor x_down = x_gate;
    q122_hybrid_make_contig_f32(x_down, st.d_spill_act, mid_dim, spill_rows);
    ggml_tensor out_down = out_gate;
    q122_hybrid_make_contig_f32(out_down, st.d_spill_out, out_dim, spill_rows);
    ggml_tensor w_down{};
    q122_hybrid_make_single_q8_weight(w_down, down_w, down_weight_ptr);
    if (!ep2_persist) CUDA_CHECK(cudaMemcpyAsync(st.d_spill_w,
        static_cast<const char *>(down_w->data) + size_t(spill_expert) * down_slice,
        down_slice, cudaMemcpyHostToDevice, spill_stream));
    ggml_cuda_mul_mat_vec_q(*run_ctx, &w_down, &x_down, nullptr, &out_down, nullptr);
    CUDA_CHECK(cudaMemcpyAsync(st.h_spill_out, st.d_spill_out, out_bytes, cudaMemcpyDeviceToHost, spill_stream));
    CUDA_CHECK(cudaEventRecord(st.spill_done, spill_stream));
    run_ctx->curr_stream_no = saved_stream_no;
    ggml_cuda_set_device(ctx->device);

    st.spill_active = true;
    st.spill_layer = layer;
    st.spill_expert = spill_expert;
    st.spill_pos = spill_pos;
    st.spill_rows = spill_rows;
    for (int r = 0; r < spill_rows && r < 4; ++r) st.spill_pos_rows[r] = spill_positions[r];
    ++st.spill_layers;
    st.spill_bytes += ep2_persist ? uint64_t(ep2_h2d_this) : uint64_t(gate_slice + up_slice + down_slice);
    if (st.spill_layers <= 12 || (st.spill_layers % 512u) == 0u) {
        std::fprintf(stderr,
            "Q122 EP2_LAUNCH layer=%d expert=%d pos=%d persist=%d slot=%d cache_hit=%d spill_layers=%llu cache_hits=%llu cache_misses=%llu h2d_mib=%.2f\n",
            layer, spill_expert, spill_pos, ep2_persist ? 1 : 0, ep2_slot, ep2_cache_hit ? 1 : 0,
            (unsigned long long) st.spill_layers,
            (unsigned long long) st.ep2_cache_hits,
            (unsigned long long) st.ep2_cache_misses,
            double(st.ep2_cache_h2d_bytes)/(1024.0*1024.0));
        std::fflush(stderr);
    }
    ggml_hotexpert_hybrid_spill_publish(layer, spill_expert);
    return true;
}

static void q122_ep2_prefill_observe(const ggml_tensor * ids, const ggml_tensor * dst) {
    if (!q122_ep2_prefill_warmstart_requested() || !ids || !dst || ids->ne[1] < 5 ||
        dst->op != GGML_OP_MUL_MAT_ID ||
        dst->op_params[GGML_HOTEXPERT_HYBRID_MAGIC_INDEX] != GGML_HOTEXPERT_HYBRID_MAGIC ||
        dst->op_params[GGML_HOTEXPERT_HYBRID_KIND_INDEX] != GGML_HOTEXPERT_HYBRID_KIND_GATE) return;
    const int layer = dst->op_params[GGML_HOTEXPERT_HYBRID_LAYER_INDEX];
    if (layer < 0 || layer >= 48 || ids->type != GGML_TYPE_I32) return;
    auto & st = g_q122_hybrid_cuda;
    std::lock_guard<std::mutex> lock(st.mutex);
    // A layer-3 prefill starts a new recent semantic window. For chunked PP this
    // deliberately keeps the latest chunk only, which is usually the best TG hint.
    if (layer == 3) {
        for (auto & a : st.ep2_seen) a.fill(0);
    }
    const int64_t rows = ids->ne[1];
    const int64_t keep = std::min<int64_t>(rows, q122_ep2_prefill_recent_rows_requested());
    const int64_t r0 = rows - keep;
    const int n_ids = std::min<int>(ids->ne[0], Q122_EP2_MAX_ACTIVE);
    uint64_t observed = 0;
    for (int64_t r = r0; r < rows; ++r) {
        for (int i = 0; i < n_ids; ++i) {
            const int e = *reinterpret_cast<const int32_t *>(
                static_cast<const char *>(ids->data) + size_t(r) * ids->nb[1] + size_t(i) * ids->nb[0]);
            if (e < 0 || e >= 512) continue;
            auto & seen = st.ep2_seen[size_t(layer)][size_t(e)];
            if (seen < 255) ++seen;
            ++observed;
        }
    }
    static uint64_t logs = 0;
    if (logs++ < 16 || (logs % 128u) == 0u) {
        std::fprintf(stderr, "Q122 L2_WARMSTART layer=%d rows=%lld keep=%lld observed=%llu\n",
            layer, (long long)rows, (long long)keep, (unsigned long long)observed);
        std::fflush(stderr);
    }
}

static bool q122_fullstart_profile_requested() {
    static const bool enabled = [] {
        const char * v = std::getenv("Q122_FULL_START_PROFILE");
        return v && std::strcmp(v, "1") == 0;
    }();
    return enabled;
}

static void q122_fullstart_profile_record(int kind, uint64_t a, uint64_t b, uint64_t c, uint64_t total) {
    if (!q122_fullstart_profile_requested() || kind < 1 || kind > 3) return;
    static uint64_t n[4] = {}, sa[4] = {}, sb[4] = {}, sc[4] = {}, st[4] = {};
    ++n[kind]; sa[kind] += a; sb[kind] += b; sc[kind] += c; st[kind] += total;
    if ((n[kind] % 512u) == 0u) {
        std::fprintf(stderr,
            "Q122 FULL_START kind=%d n=%llu a=%.2fus b=%.2fus c=%.2fus total=%.2fus\\n",
            kind, (unsigned long long)n[kind],
            double(sa[kind])/double(n[kind]), double(sb[kind])/double(n[kind]),
            double(sc[kind])/double(n[kind]), double(st[kind])/double(n[kind]));
        std::fflush(stderr);
    }
}

static int q122_hybrid_cuda_start_cb(
        void * user,
        const ggml_tensor * src0,
        const ggml_tensor * src1,
        const ggml_tensor * ids,
        ggml_tensor * dst) {
    q122_ep2_prefill_observe(ids, dst);
    static const bool q122_large_pp_hybrid_bypass = [] {
        const char * v = std::getenv("Q122_LARGE_PP_HYBRID_BYPASS");
        return v && std::strcmp(v, "1") == 0;
    }();
    if (q122_large_pp_hybrid_bypass && ggml_cuda_hotexpert_large_pp_suspended()) {
        static int q122_pp_bypass_log = 0;
        if (q122_pp_bypass_log++ < 4) {
            std::fprintf(stderr, "Q122 LARGE_PP_HYBRID_BYPASS rows=%lld tensor=%s\n",
                ids ? (long long) ids->ne[1] : -1LL, src0 && src0->name[0] ? src0->name : "?");
            std::fflush(stderr);
        }
        return 0;
    }
    if (!q122_hybrid_requested() || !user || !src0 || !src1 || !ids || !dst) return 0;
    if ((src0->type != GGML_TYPE_Q8_0 && src0->type != GGML_TYPE_Q4_K && src0->type != GGML_TYPE_MXFP4) || src1->type != GGML_TYPE_F32 || ids->type != GGML_TYPE_I32 || dst->type != GGML_TYPE_F32) return 0;
    const int64_t hybrid_rows = ids->ne[1];
    const bool multirow_verify = hybrid_rows >= 2 && hybrid_rows <= 4;
    if ((hybrid_rows != 1 && !multirow_verify) || dst->ne[2] != hybrid_rows) return 0;
    // Multi-row Hybrid is deliberately limited to the full-layer path. Pair/lookahead,
    // compact/current-spill and transit all encode one-token ownership epochs.
    if (multirow_verify && !q122_hybrid_full_layer_requested()) return 0;

    auto * ctx = static_cast<ggml_backend_cuda_context *>(user);
    {
        static int q122_tp_hybrid_trace = 0;
        if (q122_tp_hybrid_trace++ < 12) {
            int cur = -1; cudaGetDevice(&cur);
            std::fprintf(stderr, "Q122_TP_HYBRID_ENTRY ctx=%p ctxdev=%d cur=%d stream=%p name=%s\n",
                (void *) ctx, ctx ? ctx->device : -1, cur, ctx ? (void *) ctx->stream() : nullptr, dst ? dst->name : "null");
            std::fflush(stderr);
        }
    }
    auto & st = g_q122_hybrid_cuda;
    const int kind = dst->op_params[GGML_HOTEXPERT_HYBRID_KIND_INDEX];
    const int layer = dst->op_params[GGML_HOTEXPERT_HYBRID_LAYER_INDEX];
    const bool pair = !multirow_verify && q122_hybrid_pair_requested();
    const uint64_t prof_t0 = q122_hybrid_profile_requested() ? uint64_t(ggml_time_us()) : 0;
    std::lock_guard<std::mutex> lock(st.mutex);
    if (st.pending || (st.ctx && st.ctx != ctx)) return 0;
    const bool ep2_mtp_only = multirow_verify &&
        dst->op_params[GGML_HOTEXPERT_HYBRID_MTP_INDEX] == 2;
    const bool mtp_transit = multirow_verify &&
        dst->op_params[GGML_HOTEXPERT_HYBRID_MTP_INDEX] == 1 &&
        [] { const char * v = std::getenv("Q122_HYBRID_MTP_TRANSIT"); return v && std::strcmp(v, "1") == 0; }();
    if (mtp_transit && kind == GGML_HOTEXPERT_HYBRID_KIND_GATE && layer == 0) {
        const uint64_t target_token = ggml_hotexpert_v3_current_token();
        (void) ggml_cuda_hotexpert_runtime_mtp_boundary(*ctx, target_token);
        static int mtp_ctx_diag = 0;
        const char * mtp_diag = std::getenv("Q122_HYBRID_MTP_DIAG");
        if (mtp_diag && std::strcmp(mtp_diag, "1") == 0 && mtp_ctx_diag++ < 8) {
            std::fprintf(stderr, "Q122 MTP_CALLBACK ctx=%p layer=%d rows=%lld token=%llu\n",
                (void *) ctx, layer, (long long) hybrid_rows, (unsigned long long) target_token);
            std::fflush(stderr);
        }
    }
    const bool lookahead = !multirow_verify && q122_hybrid_lookahead_up_requested() && !q122_hybrid_pair_requested();
    if (st.lookahead_up_valid) {
        if (!lookahead || kind != GGML_HOTEXPERT_HYBRID_KIND_UP || layer != st.lookahead_layer) return 0;
        st.pending = true;
        st.pending_dst = dst;
        st.pending_kind = kind;
        st.pending_layer = layer;
        st.pending_lookahead = true;
        ++st.starts;
        if (st.starts <= 12) {
            std::fprintf(stderr, "Q122 HYBRID GPU adopt-lookahead name=%s layer=%d\n", dst->name, layer);
            std::fflush(stderr);
        }
        return 1;
    }
    st.pending_lookahead = false;
    // Runtime scheduler order for this Qwen3.5 graph is GATE -> UP -> DOWN.
    // A deferred GATE is therefore only legal immediately before matching UP.
    // No expert scale/bias node consumes GATE between these two MMIDs.
    if (st.deferred_gate && (!pair || kind != GGML_HOTEXPERT_HYBRID_KIND_UP || layer != st.deferred_layer)) return 0;

    ggml_cuda_set_device(ctx->device);
    {
        static int q122_tp_hybrid_set_trace = 0;
        if (q122_tp_hybrid_set_trace++ < 12) {
            int cur = -1; cudaGetDevice(&cur);
            std::fprintf(stderr, "Q122_TP_HYBRID_SET ctxdev=%d cur=%d stream=%p\n",
                ctx->device, cur, (void *) ctx->stream());
            std::fflush(stderr);
        }
    }

    // EP2-only MTP verification. GPU0 does no resident/full Hybrid work here;
    // CPU computes the normal multirow node except for one cold expert common
    // to every row. GPU1 runs that expert's GATE+UP+DOWN once at GATE time.
    if (ep2_mtp_only) {
        if (kind == GGML_HOTEXPERT_HYBRID_KIND_GATE) {
            st.ep2_mtp_only = true;
            (void) q122_hybrid_launch_current_spill(ctx, st, layer, src0, src1, ids, dst);
        }
        st.ctx = ctx;
        st.pending = true;
        st.pending_dst = dst;
        st.pending_kind = kind;
        st.pending_layer = layer;
        ++st.starts;
        return 1;
    }

    // Q122 Full-Layer Hybrid: keep resident GATE/UP intermediates on device and
    // synchronize only once at DOWN. Optional FULL_COMPACT determines GPU-owned
    // selected experts once at GATE, then reuses that compact ordering for the
    // entire GATE -> UP -> SwiGLU -> DOWN device path. This is safe for DOWN
    // because the device activation is itself produced in compact order.
    if (q122_hybrid_full_layer_requested()) {
        if (pair || lookahead || q122_hybrid_compact_requested()) return 0;
        const bool full_compact = !multirow_verify && q122_hybrid_full_compact_requested();
        cudaStream_t stream = ctx->stream();
        const size_t full_ids_bytes = ggml_nbytes(ids);
        const size_t full_dst_bytes = ggml_nbytes(dst);

        if (kind == GGML_HOTEXPERT_HYBRID_KIND_GATE) {
            const uint64_t q122_fs0 = q122_fullstart_profile_requested() ? uint64_t(ggml_time_us()) : 0;
            uint64_t q122_fs1 = q122_fs0, q122_fs2 = q122_fs0;
            st.full_gate_valid = false;
            st.full_up_valid = false;
            st.full_up_parallel = false;
            st.full_fused_gu = false;
            st.full_layer = layer;
            // Publish/enqueue one extra cold expert before CPU threads leave the
            // start-callback barrier. The temporary path is independent of P5 Transit.
            const bool ep2_mtp_assist = multirow_verify && [] {
                const char * v = std::getenv("Q122_EP2_MTP_MULTIROW");
                return v && std::strcmp(v, "1") == 0;
            }();
            if (!multirow_verify || ep2_mtp_assist) {
                (void) q122_hybrid_launch_current_spill(ctx, st, layer, src0, src1, ids, dst);
            } else {
                st.spill_active = false;
                ggml_hotexpert_hybrid_spill_publish(layer, -1);
            }
            if (q122_fs0) q122_fs1 = uint64_t(ggml_time_us());

            int compact_count = int(ids->ne[0]);
            if (full_compact) {
                compact_count = 0;
                const int n_ids = std::min<int>(ids->ne[0], 16);
                for (int i = 0; i < n_ids; ++i) {
                    const int expert = *reinterpret_cast<const int32_t *>(
                        static_cast<const char *>(ids->data) + size_t(i) * ids->nb[0]);
                    if (q122_hybrid_gpu_owns_expert(layer, expert)) {
                        st.compact_pos[compact_count] = i;
                        // Keep IDs in persistent state memory: the H2D copy is async.
                        reinterpret_cast<int32_t *>(st.compact_ids_host)[compact_count] = expert;
                        ++compact_count;
                    }
                }
                for (int i = compact_count; i < 16; ++i) st.compact_pos[i] = -1;
            }
            st.compact_active = full_compact;
            st.compact_count = compact_count;

            const size_t mid_row_bytes = size_t(dst->ne[0]) * sizeof(float);
            const size_t ids_bytes = full_compact ? size_t(compact_count) * sizeof(int32_t) : full_ids_bytes;
            const size_t dst_bytes = full_compact ? size_t(compact_count) * mid_row_bytes : full_dst_bytes;
            st.compact_row_bytes = mid_row_bytes;
            st.full_mid_bytes = dst_bytes;

            if (compact_count == 0) {
                st.full_gate_valid = true;
                st.ctx = ctx; st.pending = true; st.pending_dst = dst; st.pending_kind = kind; st.pending_layer = layer;
                ++st.starts;
                return 1;
            }

            const size_t src1_bytes = ggml_nbytes(src1);
            q122_hybrid_ensure_device_buffer(&st.d_src1, &st.src1_cap, src1_bytes);
            q122_hybrid_ensure_device_buffer(&st.d_ids, &st.ids_cap, std::max<size_t>(ids_bytes, sizeof(int32_t)));
            q122_hybrid_ensure_device_buffer(&st.d_full_gate, &st.full_gate_cap, dst_bytes);
            CUDA_CHECK(cudaMemcpyAsync(st.d_src1, src1->data, src1_bytes, cudaMemcpyHostToDevice, stream));
            const void * ids_src = full_compact ? static_cast<const void *>(st.compact_ids_host) : ids->data;
            CUDA_CHECK(cudaMemcpyAsync(st.d_ids, ids_src, ids_bytes, cudaMemcpyHostToDevice, stream));
            const bool par_up = !multirow_verify && q122_hybrid_full_par_up_requested() && !full_compact;
            if (par_up) {
                if (!st.full_input_ready) CUDA_CHECK(cudaEventCreateWithFlags(&st.full_input_ready, cudaEventDisableTiming));
                if (!st.full_up_done) CUDA_CHECK(cudaEventCreateWithFlags(&st.full_up_done, cudaEventDisableTiming));
                CUDA_CHECK(cudaEventRecord(st.full_input_ready, stream));
            }
            CUDA_CHECK(cudaMemsetAsync(st.d_full_gate, 0, dst_bytes, stream));
            ggml_tensor src1_d = *src1, ids_d = *ids, dst_d = *dst;
            src1_d.data = st.d_src1; ids_d.data = st.d_ids; dst_d.data = st.d_full_gate;
            if (full_compact) {
                ids_d.ne[0] = compact_count;
                ids_d.nb[1] = size_t(compact_count) * sizeof(int32_t);
                dst_d.ne[1] = compact_count;
                dst_d.nb[1] = mid_row_bytes;
                dst_d.nb[2] = mid_row_bytes * size_t(compact_count);
            }

            if (q122_fs0) q122_fs2 = uint64_t(ggml_time_us());
            const bool fused_gu = q122_hybrid_full_fused_gu_requested() && !full_compact && !par_up &&
                (!multirow_verify || q122_hybrid_mtp_fused_gu_requested());
            if (fused_gu) {
                const ggml_tensor * up_w = ggml_hotexpert_hybrid_get_weight(layer, GGML_HOTEXPERT_HYBRID_KIND_UP);
                if (up_w && (up_w->type == GGML_TYPE_Q8_0 || up_w->type == GGML_TYPE_MXFP4) &&
                    up_w->type == src0->type &&
                    up_w->ne[0] == src0->ne[0] && up_w->ne[1] == src0->ne[1] && up_w->ne[2] == src0->ne[2]) {
                    q122_hybrid_ensure_device_buffer(&st.d_full_act, &st.full_act_cap, dst_bytes);
                    CUDA_CHECK(cudaMemsetAsync(st.d_full_act, 0, dst_bytes, stream));
                    ggml_tensor fused_dst = dst_d;
                    fused_dst.data = st.d_full_act;
                    ggml_cuda_mm_fusion_args_host fusion_data{};
                    fusion_data.gate = src0;
                    fusion_data.glu_op = GGML_GLU_OP_SWIGLU;
                    ggml_cuda_mul_mat_vec_q(*ctx, up_w, &src1_d, &ids_d, &fused_dst, &fusion_data);
                    st.full_gate_valid = true;
                    st.full_up_valid = true;
                    st.full_fused_gu = true;
                }
            }
            if (!st.full_fused_gu) {
                ggml_cuda_mul_mat_vec_q(*ctx, src0, &src1_d, &ids_d, &dst_d, nullptr);
                st.full_gate_valid = true;
            }

            if (par_up) {
                const ggml_tensor * up_w = ggml_hotexpert_hybrid_get_weight(layer, GGML_HOTEXPERT_HYBRID_KIND_UP);
                if (up_w && up_w->type == GGML_TYPE_Q8_0 &&
                    up_w->ne[0] == src0->ne[0] && up_w->ne[1] == src0->ne[1] && up_w->ne[2] == src0->ne[2]) {
                    q122_hybrid_ensure_device_buffer(&st.d_full_up, &st.full_up_cap, dst_bytes);
                    constexpr int aux_stream_no = GGML_CUDA_MAX_STREAMS - 1;
                    cudaStream_t aux = ctx->stream(ctx->device, aux_stream_no);
                    CUDA_CHECK(cudaStreamWaitEvent(aux, st.full_input_ready, 0));
                    CUDA_CHECK(cudaMemsetAsync(st.d_full_up, 0, dst_bytes, aux));
                    ggml_tensor up_dst = dst_d;
                    up_dst.data = st.d_full_up;
                    const int saved_stream_no = ctx->curr_stream_no;
                    ctx->curr_stream_no = aux_stream_no;
                    ggml_cuda_mul_mat_vec_q(*ctx, up_w, &src1_d, &ids_d, &up_dst, nullptr);
                    ctx->curr_stream_no = saved_stream_no;
                    CUDA_CHECK(cudaEventRecord(st.full_up_done, aux));
                    st.full_up_valid = true;
                    st.full_up_parallel = true;
                }
            }
            st.ctx = ctx; st.pending = true; st.pending_dst = dst; st.pending_kind = kind; st.pending_layer = layer;
            ++st.starts;
            if (q122_fs0) { const uint64_t e=uint64_t(ggml_time_us()); q122_fullstart_profile_record(kind, q122_fs1-q122_fs0, q122_fs2-q122_fs1, e-q122_fs2, e-q122_fs0); }
            return 1;
        }

        if (kind == GGML_HOTEXPERT_HYBRID_KIND_UP) {
            const uint64_t q122_fs0 = q122_fullstart_profile_requested() ? uint64_t(ggml_time_us()) : 0;
            if (!st.full_gate_valid || st.full_layer != layer) return 0;
            const int compact_count = st.compact_count;
            if (compact_count == 0) {
                st.full_up_valid = true;
                st.ctx = ctx; st.pending = true; st.pending_dst = dst; st.pending_kind = kind; st.pending_layer = layer;
                ++st.starts;
                return 1;
            }
            const size_t mid_row_bytes = size_t(dst->ne[0]) * sizeof(float);
            const size_t dst_bytes = st.compact_active ? size_t(compact_count) * mid_row_bytes : full_dst_bytes;
            if (dst_bytes != st.full_mid_bytes) return 0;
            if (st.full_fused_gu && st.full_up_valid) {
                st.ctx = ctx; st.pending = true; st.pending_dst = dst; st.pending_kind = kind; st.pending_layer = layer;
                ++st.starts;
                return 1;
            }
            if (st.full_up_parallel && st.full_up_valid) {
                st.ctx = ctx; st.pending = true; st.pending_dst = dst; st.pending_kind = kind; st.pending_layer = layer;
                ++st.starts;
                return 1;
            }
            q122_hybrid_ensure_device_buffer(&st.d_full_up, &st.full_up_cap, dst_bytes);
            CUDA_CHECK(cudaMemsetAsync(st.d_full_up, 0, dst_bytes, stream));
            ggml_tensor src1_d = *src1, ids_d = *ids, dst_d = *dst;
            src1_d.data = st.d_src1; ids_d.data = st.d_ids; dst_d.data = st.d_full_up;
            if (st.compact_active) {
                ids_d.ne[0] = compact_count;
                ids_d.nb[1] = size_t(compact_count) * sizeof(int32_t);
                dst_d.ne[1] = compact_count;
                dst_d.nb[1] = mid_row_bytes;
                dst_d.nb[2] = mid_row_bytes * size_t(compact_count);
            }
            const uint64_t q122_fs1 = q122_fs0 ? uint64_t(ggml_time_us()) : 0;
            ggml_cuda_mul_mat_vec_q(*ctx, src0, &src1_d, &ids_d, &dst_d, nullptr);
            const uint64_t q122_fs2 = q122_fs0 ? uint64_t(ggml_time_us()) : 0;
            st.full_up_valid = true;
            st.ctx = ctx; st.pending = true; st.pending_dst = dst; st.pending_kind = kind; st.pending_layer = layer;
            ++st.starts;
            if (q122_fs0) { const uint64_t e=uint64_t(ggml_time_us()); q122_fullstart_profile_record(kind, q122_fs1-q122_fs0, q122_fs2-q122_fs1, e-q122_fs2, e-q122_fs0); }
            return 1;
        }

        if (kind == GGML_HOTEXPERT_HYBRID_KIND_DOWN) {
            const uint64_t q122_fs0 = q122_fullstart_profile_requested() ? uint64_t(ggml_time_us()) : 0;
            if (!st.full_gate_valid || !st.full_up_valid || st.full_layer != layer) return 0;
            const int compact_count = st.compact_count;
            if (compact_count == 0) {
                st.ctx = ctx; st.pending = true; st.pending_dst = dst; st.pending_kind = kind; st.pending_layer = layer;
                ++st.starts;
                return 1;
            }
            const size_t mid_row_bytes = size_t(src1->ne[0]) * sizeof(float);
            const size_t act_bytes = st.compact_active ? size_t(compact_count) * mid_row_bytes : ggml_nbytes(src1);
            if (act_bytes != st.full_mid_bytes) return 0;
            const size_t out_row_bytes = size_t(dst->ne[0]) * sizeof(float);
            const size_t dst_bytes = st.compact_active ? size_t(compact_count) * out_row_bytes : full_dst_bytes;
            q122_hybrid_ensure_device_buffer(&st.d_full_act, &st.full_act_cap, act_bytes);
            q122_hybrid_ensure_device_buffer(&st.d_dst, &st.dst_cap, std::max<size_t>(dst_bytes, out_row_bytes));
            q122_hybrid_ensure_host_buffer(&st.h_dst, &st.h_dst_cap, std::max<size_t>(dst_bytes, out_row_bytes));
            if (!st.done) CUDA_CHECK(cudaEventCreateWithFlags(&st.done, cudaEventDisableTiming));
            if (st.full_up_parallel && st.full_up_done) {
                CUDA_CHECK(cudaStreamWaitEvent(stream, st.full_up_done, 0));
            }
            if (!st.full_fused_gu) {
                const size_t nf = act_bytes / sizeof(float);
                const int threads = 256;
                const int blocks = int((nf + threads - 1) / threads);
                q122_hybrid_swiglu_f32_kernel<<<blocks, threads, 0, stream>>>(
                    static_cast<const float *>(st.d_full_gate), static_cast<const float *>(st.d_full_up),
                    static_cast<float *>(st.d_full_act), nf);
                CUDA_CHECK(cudaGetLastError());
            }
            CUDA_CHECK(cudaMemsetAsync(st.d_dst, 0, dst_bytes, stream));
            ggml_tensor src1_d = *src1, ids_d = *ids, dst_d = *dst;
            src1_d.data = st.d_full_act; ids_d.data = st.d_ids; dst_d.data = st.d_dst;
            if (st.compact_active) {
                src1_d.ne[1] = compact_count;
                src1_d.nb[1] = mid_row_bytes;
                src1_d.nb[2] = mid_row_bytes * size_t(compact_count);
                ids_d.ne[0] = compact_count;
                ids_d.nb[1] = size_t(compact_count) * sizeof(int32_t);
                dst_d.ne[1] = compact_count;
                dst_d.nb[1] = out_row_bytes;
                dst_d.nb[2] = out_row_bytes * size_t(compact_count);
                st.compact_row_bytes = out_row_bytes;
            }
            const uint64_t q122_fs1 = q122_fs0 ? uint64_t(ggml_time_us()) : 0;
            ggml_cuda_mul_mat_vec_q(*ctx, src0, &src1_d, &ids_d, &dst_d, nullptr);
            CUDA_CHECK(cudaMemcpyAsync(st.h_dst, st.d_dst, dst_bytes, cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaEventRecord(st.done, stream));
            const uint64_t q122_fs2 = q122_fs0 ? uint64_t(ggml_time_us()) : 0;
            st.ctx = ctx; st.pending = true; st.pending_dst = dst; st.pending_kind = kind; st.pending_layer = layer;
            ++st.starts;
            if (q122_fs0) { const uint64_t e=uint64_t(ggml_time_us()); q122_fullstart_profile_record(kind, q122_fs1-q122_fs0, q122_fs2-q122_fs1, e-q122_fs2, e-q122_fs0); }
            return 1;
        }
        return 0;
    }

    const bool compact = q122_hybrid_compact_requested() && !pair && !lookahead;
    int32_t compact_ids[16] = {-1,-1,-1,-1,-1,-1,-1,-1};
    int compact_pos[16] = {-1,-1,-1,-1,-1,-1,-1,-1};
    int compact_count = 0;
    if (compact) {
        const int n_ids = std::min<int>(ids->ne[0], 16);
        for (int i = 0; i < n_ids; ++i) {
            const int expert = *reinterpret_cast<const int32_t *>(static_cast<const char *>(ids->data) + size_t(i) * ids->nb[0]);
            if (q122_hybrid_gpu_owns_expert(layer, expert)) {
                compact_ids[compact_count] = expert;
                compact_pos[compact_count] = i;
                ++compact_count;
            }
        }
    }
    const size_t src1_bytes = ggml_nbytes(src1);
    const size_t full_ids_bytes = ggml_nbytes(ids);
    const size_t full_dst_bytes = ggml_nbytes(dst);
    const size_t row_bytes = size_t(dst->ne[0]) * sizeof(float);
    const size_t ids_bytes = compact ? size_t(compact_count) * sizeof(int32_t) : full_ids_bytes;
    const size_t dst_bytes = compact ? size_t(compact_count) * row_bytes : full_dst_bytes;
    st.compact_active = compact;
    st.compact_count = compact_count;
    st.compact_row_bytes = row_bytes;
    for (int i = 0; i < 16; ++i) st.compact_pos[i] = compact_pos[i];
    if (compact && compact_count == 0) {
        st.ctx = ctx;
        st.pending = true;
        st.pending_dst = dst;
        st.pending_kind = kind;
        st.pending_layer = layer;
        ++st.starts;
        return 1;
    }
    q122_hybrid_ensure_device_buffer(&st.d_src1, &st.src1_cap, src1_bytes);
    q122_hybrid_ensure_device_buffer(&st.d_ids, &st.ids_cap, std::max<size_t>(ids_bytes, sizeof(int32_t)));
    q122_hybrid_ensure_device_buffer(&st.d_dst, &st.dst_cap, std::max<size_t>(dst_bytes, row_bytes));
    if (pair && kind == GGML_HOTEXPERT_HYBRID_KIND_GATE) {
        q122_hybrid_ensure_host_buffer(&st.h_deferred, &st.h_deferred_cap, dst_bytes);
        // Preallocate the normal buffer as well, so UP start never allocates
        // pinned memory while the deferred GATE is still in flight.
        q122_hybrid_ensure_host_buffer(&st.h_dst, &st.h_dst_cap, dst_bytes);
    } else {
        q122_hybrid_ensure_host_buffer(&st.h_dst, &st.h_dst_cap, dst_bytes);
    }
    if (!st.done) CUDA_CHECK(cudaEventCreateWithFlags(&st.done, cudaEventDisableTiming));
    if (lookahead && kind == GGML_HOTEXPERT_HYBRID_KIND_GATE) {
        q122_hybrid_ensure_host_buffer(&st.h_lookahead, &st.h_lookahead_cap, dst_bytes);
        if (!st.lookahead_done) CUDA_CHECK(cudaEventCreateWithFlags(&st.lookahead_done, cudaEventDisableTiming));
    }
    st.ctx = ctx;

    cudaStream_t stream = ctx->stream();
    if (q122_hybrid_profile_requested()) {
        if (!st.prof_begin) CUDA_CHECK(cudaEventCreateWithFlags(&st.prof_begin, 0));
        if (!st.prof_end) CUDA_CHECK(cudaEventCreateWithFlags(&st.prof_end, 0));
        CUDA_CHECK(cudaEventRecord(st.prof_begin, stream));
    }
    CUDA_CHECK(cudaMemcpyAsync(st.d_src1, src1->data, src1_bytes, cudaMemcpyHostToDevice, stream));
    const void * ids_source = compact ? static_cast<const void *>(compact_ids) : ids->data;
    CUDA_CHECK(cudaMemcpyAsync(st.d_ids, ids_source, ids_bytes, cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemsetAsync(st.d_dst, 0, dst_bytes, stream));

    ggml_tensor src1_d = *src1;
    ggml_tensor ids_d = *ids;
    ggml_tensor dst_d = *dst;
    src1_d.data = st.d_src1;
    ids_d.data = st.d_ids;
    dst_d.data = st.d_dst;
    if (compact) {
        ids_d.ne[0] = compact_count;
        ids_d.nb[1] = size_t(compact_count) * sizeof(int32_t);
        dst_d.ne[1] = compact_count;
        dst_d.nb[1] = row_bytes;
        dst_d.nb[2] = row_bytes * size_t(compact_count);
    }

    ggml_cuda_mul_mat_vec_q(*ctx, src0, &src1_d, &ids_d, &dst_d, nullptr);
    float * host_target = (pair && kind == GGML_HOTEXPERT_HYBRID_KIND_GATE) ? st.h_deferred : st.h_dst;
    CUDA_CHECK(cudaMemcpyAsync(host_target, st.d_dst, dst_bytes, cudaMemcpyDeviceToHost, stream));
    if (q122_hybrid_profile_requested() && st.prof_end) CUDA_CHECK(cudaEventRecord(st.prof_end, stream));
    CUDA_CHECK(cudaEventRecord(st.done, stream));
    if (lookahead && kind == GGML_HOTEXPERT_HYBRID_KIND_GATE) {
        const ggml_tensor * up_w = ggml_hotexpert_hybrid_get_weight(layer, GGML_HOTEXPERT_HYBRID_KIND_UP);
        if (up_w && up_w->type == GGML_TYPE_Q8_0 && up_w->ne[0] == src0->ne[0] && up_w->ne[1] == src0->ne[1] && up_w->ne[2] == src0->ne[2]) {
            CUDA_CHECK(cudaMemsetAsync(st.d_dst, 0, dst_bytes, stream));
            ggml_tensor look_dst = dst_d;
            look_dst.data = st.d_dst;
            ggml_cuda_mul_mat_vec_q(*ctx, up_w, &src1_d, &ids_d, &look_dst, nullptr);
            CUDA_CHECK(cudaMemcpyAsync(st.h_lookahead, st.d_dst, dst_bytes, cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaEventRecord(st.lookahead_done, stream));
            st.lookahead_up_valid = true;
            st.lookahead_layer = layer;
        }
    }
    st.pending = true;
    st.pending_dst = dst;
    st.pending_kind = kind;
    st.pending_layer = layer;
    ++st.starts;
    if (q122_hybrid_profile_requested()) {
        st.prof_start_us += uint64_t(ggml_time_us()) - prof_t0;
    }
    if (st.starts <= 12) {
        std::fprintf(stderr, "Q122 HYBRID GPU start name=%s src=%zu ids=%zu dst=%zu\n",
            dst->name, src1_bytes, ids_bytes, dst_bytes);
        std::fflush(stderr);
    }
    return 1;
}

static int q122_hybrid_cuda_finish_cb(void * user, ggml_tensor * dst) {
    if (!user || !dst) return 0;
    auto * ctx = static_cast<ggml_backend_cuda_context *>(user);
    auto & st = g_q122_hybrid_cuda;
    std::lock_guard<std::mutex> lock(st.mutex);
    if (!st.pending || st.ctx != ctx || st.pending_dst != dst) return 0;
    const int kind = st.pending_kind;
    const int layer = st.pending_layer;
    if (st.ep2_mtp_only) {
        if (kind == GGML_HOTEXPERT_HYBRID_KIND_DOWN) {
            if (st.spill_active && st.spill_layer == layer && st.spill_done) {
                const int spill_dev = st.spill_device >= 0 ? st.spill_device : ctx->device;
                ggml_cuda_set_device(spill_dev);
                CUDA_CHECK(cudaEventSynchronize(st.spill_done));
                ggml_cuda_set_device(ctx->device);
                const size_t nspill = size_t(dst->ne[0]);
                for (int r = 0; r < st.spill_rows && r < 4; ++r) {
                    const int pos = st.spill_pos_rows[r];
                    if (pos < 0) continue;
                    float * spill_row = reinterpret_cast<float *>(
                        static_cast<char *>(dst->data) + size_t(pos) * dst->nb[1] + size_t(r) * dst->nb[2]);
                    const float * in = st.h_spill_out + size_t(r) * nspill;
                    for (size_t i = 0; i < nspill; ++i) spill_row[i] += in[i];
                }
                ggml_hotexpert_hybrid_spill_publish(layer, -1);
                st.spill_active = false;
                st.spill_layer = -1;
                st.spill_expert = -1;
                st.spill_pos = -1;
                st.spill_rows = 1;
                for (int r = 0; r < 4; ++r) st.spill_pos_rows[r] = -1;
            }
            st.ep2_mtp_only = false;
        }
        st.pending = false;
        st.pending_dst = nullptr;
        st.pending_kind = 0;
        st.pending_layer = -1;
        return 1;
    }
    if (q122_hybrid_full_layer_requested() &&
        (kind == GGML_HOTEXPERT_HYBRID_KIND_GATE || kind == GGML_HOTEXPERT_HYBRID_KIND_UP)) {
        // Device work stays ordered on the same stream. Do not wait or merge;
        // the CPU graph continues with zero resident rows and DOWN will join.
        st.pending = false;
        st.pending_dst = nullptr;
        st.pending_kind = 0;
        st.pending_layer = -1;
        return 1;
    }
    if (q122_hybrid_pair_requested() && kind == GGML_HOTEXPERT_HYBRID_KIND_GATE) {
        st.deferred_gate = true;
        st.deferred_dst = dst;
        st.deferred_layer = layer;
        st.pending = false;
        st.pending_dst = nullptr;
        st.pending_kind = 0;
        st.pending_layer = -1;
        return 1;
    }

    if (st.compact_active && st.compact_count == 0) {
        st.compact_active = false;
        st.compact_count = 0;
        st.pending = false;
        st.pending_dst = nullptr;
        st.pending_kind = 0;
        st.pending_layer = -1;
        return 1;
    }
    ggml_cuda_set_device(ctx->device);
    const bool use_lookahead = st.pending_lookahead;
    cudaEvent_t finish_event = use_lookahead ? st.lookahead_done : st.done;
    float * finish_host = use_lookahead ? st.h_lookahead : st.h_dst;
    uint64_t wait_t0 = 0;
    bool prof_ready = false;
    if (q122_hybrid_profile_requested()) {
        ++st.prof_calls;
        if (layer >= 0 && layer < 48 && kind >= 0 && kind < 5) ++st.prof_calls_lk[layer][kind];
#if defined(GGML_USE_HIP)
        const hipError_t q = hipEventQuery(finish_event);
        if (q == hipSuccess) { ++st.prof_ready_at_finish; prof_ready = true; }
        else if (q != hipErrorNotReady) CUDA_CHECK(q);
#else
        const cudaError_t q = cudaEventQuery(finish_event);
        if (q == cudaSuccess) { ++st.prof_ready_at_finish; prof_ready = true; }
        else if (q != hipErrorNotReady) CUDA_CHECK(q);
#endif
        if (prof_ready && layer >= 0 && layer < 48 && kind >= 0 && kind < 5) ++st.prof_ready_lk[layer][kind];
        wait_t0 = uint64_t(ggml_time_us());
    }
    bool event_ready = false;
    if (q122_hybrid_fast_wait_requested()) {
#if defined(GGML_USE_HIP)
        const hipError_t q = hipEventQuery(finish_event);
        if (q == hipSuccess) event_ready = true;
        else if (q != hipErrorNotReady) CUDA_CHECK(q);
#else
        const cudaError_t q = cudaEventQuery(finish_event);
        if (q == cudaSuccess) event_ready = true;
        else if (q != hipErrorNotReady) CUDA_CHECK(q);
#endif
    }
    if (!event_ready) CUDA_CHECK(cudaEventSynchronize(finish_event));
    if (q122_hybrid_profile_requested() && !use_lookahead && st.prof_begin && st.prof_end &&
        layer >= 0 && layer < 48 && kind >= 0 && kind < 5) {
        float gpu_ms = 0.0f;
        #if defined(GGML_USE_HIP)
        CUDA_CHECK(hipEventElapsedTime(&gpu_ms, st.prof_begin, st.prof_end));
#else
        CUDA_CHECK(cudaEventElapsedTime(&gpu_ms, st.prof_begin, st.prof_end));
#endif
        st.prof_gpu_us_lk[layer][kind] += (uint64_t) (gpu_ms * 1000.0f + 0.5f);
    }
    if (q122_hybrid_current_spill_requested() && kind == GGML_HOTEXPERT_HYBRID_KIND_DOWN &&
        st.spill_active && st.spill_layer == layer && st.spill_done) {
        const uint64_t spill_wait_t0 = uint64_t(ggml_time_us());
        const int spill_dev = st.spill_device >= 0 ? st.spill_device : ctx->device;
        ggml_cuda_set_device(spill_dev);
        CUDA_CHECK(cudaEventSynchronize(st.spill_done));
        ggml_cuda_set_device(ctx->device);
        st.spill_wait_us += uint64_t(ggml_time_us()) - spill_wait_t0;
        if ((st.spill_layers & 255u) == 0u && st.spill_layers > 0) {
            std::fprintf(stderr,
                "Q122 HYBRID SPILL live layers=%llu h2d_mib=%.2f wait_us_per=%.2f\n",
                (unsigned long long) st.spill_layers,
                double(st.spill_bytes) / (1024.0 * 1024.0),
                double(st.spill_wait_us) / double(st.spill_layers));
            std::fflush(stderr);
        }
    }
    const uint64_t merge_t0 = q122_hybrid_profile_requested() ? uint64_t(ggml_time_us()) : 0;
    if (q122_hybrid_profile_requested()) {
        const uint64_t wait_us = merge_t0 - wait_t0;
        st.prof_wait_us += wait_us;
        if (layer >= 0 && layer < 48 && kind >= 0 && kind < 5) st.prof_wait_us_lk[layer][kind] += wait_us;
    }
    if (st.compact_active) {
        char * outb = static_cast<char *>(dst->data);
        const char * inb = reinterpret_cast<const char *>(finish_host);
        for (int j = 0; j < st.compact_count; ++j) {
            const int pos = st.compact_pos[j];
            if (pos >= 0) std::memcpy(outb + size_t(pos) * dst->nb[1], inb + size_t(j) * st.compact_row_bytes, st.compact_row_bytes);
        }
    } else {
        const size_t n = ggml_nelements(dst);
        float * out = static_cast<float *>(dst->data);
        for (size_t i = 0; i < n; ++i) out[i] += finish_host[i];
    }
    if (q122_hybrid_current_spill_requested() && kind == GGML_HOTEXPERT_HYBRID_KIND_DOWN &&
        st.spill_active && st.spill_layer == layer && st.spill_pos >= 0 && st.h_spill_out) {
        const size_t nspill = size_t(dst->ne[0]);
        if (st.spill_rows == 1 && st.spill_count > 0) {
            for (int j = 0; j < st.spill_count; ++j) {
                const int pos = st.spill_positions[j];
                if (pos < 0) continue;
                float * spill_row = reinterpret_cast<float *>(
                    static_cast<char *>(dst->data) + size_t(pos) * dst->nb[1]);
                const float * in = st.h_spill_out + size_t(j) * nspill;
                for (size_t i = 0; i < nspill; ++i) spill_row[i] += in[i];
            }
        } else {
            const int rows = std::max(1, std::min(st.spill_rows, 4));
            for (int r = 0; r < rows; ++r) {
                const int pos = st.spill_pos_rows[r] >= 0 ? st.spill_pos_rows[r] : st.spill_pos;
                if (pos < 0) continue;
                float * spill_row = reinterpret_cast<float *>(
                    static_cast<char *>(dst->data) + size_t(pos) * dst->nb[1] + size_t(r) * dst->nb[2]);
                const float * in = st.h_spill_out + size_t(r) * nspill;
                for (size_t i = 0; i < nspill; ++i) spill_row[i] += in[i];
            }
        }
        ggml_hotexpert_hybrid_spill_publish(layer, -1);
        st.spill_active = false;
        st.spill_layer = -1;
        st.spill_expert = -1;
        st.spill_pos = -1;
        st.spill_rows = 1;
        st.spill_count = 0;
        for (int r = 0; r < 4; ++r) st.spill_pos_rows[r] = -1;
        for (int j = 0; j < Q122_EP2_MAX_ACTIVE; ++j) { st.spill_experts[j] = -1; st.spill_positions[j] = -1; }
    }
    if (q122_hybrid_pair_requested() && kind == GGML_HOTEXPERT_HYBRID_KIND_UP &&
        st.deferred_gate && st.deferred_layer == layer && st.deferred_dst) {
        const size_t un = ggml_nelements(st.deferred_dst);
        float * uout = static_cast<float *>(st.deferred_dst->data);
        for (size_t i = 0; i < un; ++i) uout[i] += st.h_deferred[i];
        st.deferred_gate = false;
        st.deferred_dst = nullptr;
        st.deferred_layer = -1;
    }
    if (q122_hybrid_profile_requested()) st.prof_merge_us += uint64_t(ggml_time_us()) - merge_t0;
    if (use_lookahead) {
        st.lookahead_up_valid = false;
        st.lookahead_layer = -1;
    }
    st.pending_lookahead = false;
    if (q122_hybrid_full_layer_requested() && kind == GGML_HOTEXPERT_HYBRID_KIND_DOWN) {
        st.full_gate_valid = false;
        st.full_up_valid = false;
        st.full_up_parallel = false;
        st.full_fused_gu = false;
        st.full_layer = -1;
        st.full_mid_bytes = 0;
    }
    st.compact_active = false;
    st.compact_count = 0;
    st.pending = false;
    st.pending_dst = nullptr;
    st.pending_kind = 0;
    st.pending_layer = -1;
    return 1;
}

static void q122_hybrid_cuda_cleanup(ggml_backend_cuda_context * ctx) {
    auto & st = g_q122_hybrid_cuda;
    std::lock_guard<std::mutex> lock(st.mutex);
    if (st.ctx != ctx) return;
    if (q122_hybrid_profile_requested() && st.prof_calls) {
        std::fprintf(stderr,
            "Q122 HYBRID PROFILE calls=%llu ready_at_finish=%llu ready_pct=%.2f start_us_per=%.2f wait_us_per=%.2f merge_us_per=%.2f\n",
            (unsigned long long) st.prof_calls, (unsigned long long) st.prof_ready_at_finish,
            100.0 * double(st.prof_ready_at_finish) / double(st.prof_calls),
            double(st.prof_start_us) / double(st.prof_calls),
            double(st.prof_wait_us) / double(st.prof_calls),
            double(st.prof_merge_us) / double(st.prof_calls));
        std::fflush(stderr);
        if (const char * vv = std::getenv("Q122_HYBRID_PROFILE_VERBOSE"); vv && std::strcmp(vv, "1") == 0) {
            for (int l = 0; l < 48; ++l) {
                for (int k = 1; k < 5; ++k) {
                    const uint64_t c = st.prof_calls_lk[l][k];
                    if (!c) continue;
                    std::fprintf(stderr,
                        "Q122 HYBRID PROFILE_LK layer=%d kind=%d calls=%llu ready_pct=%.2f wait_us_per=%.2f gpu_us_per=%.2f\n",
                        l, k, (unsigned long long)c,
                        100.0 * double(st.prof_ready_lk[l][k]) / double(c),
                        double(st.prof_wait_us_lk[l][k]) / double(c),
                        double(st.prof_gpu_us_lk[l][k]) / double(c));
                }
            }
            std::fflush(stderr);
        }
    }
    if (q122_hybrid_current_spill_requested() && st.spill_layers) {
        std::fprintf(stderr,
            "Q122 HYBRID SPILL summary layers=%llu h2d_mib=%.2f wait_us_per=%.2f\n",
            (unsigned long long) st.spill_layers,
            double(st.spill_bytes) / (1024.0 * 1024.0),
            double(st.spill_wait_us) / double(st.spill_layers));
        std::fflush(stderr);
    }
    if (st.ep2_cache_hits || st.ep2_cache_misses) {
        std::fprintf(stderr,
            "Q122 EP2_CACHE summary hits=%llu misses=%llu hit_pct=%.2f h2d_mib=%.2f\n",
            (unsigned long long) st.ep2_cache_hits,
            (unsigned long long) st.ep2_cache_misses,
            100.0 * double(st.ep2_cache_hits) / double(std::max<uint64_t>(1, st.ep2_cache_hits + st.ep2_cache_misses)),
            double(st.ep2_cache_h2d_bytes)/(1024.0*1024.0));
        std::fflush(stderr);
    }
    ggml_cuda_set_device(ctx->device);
    if (st.pending && st.done) (void) cudaEventSynchronize(st.done);
    if (st.done) CUDA_CHECK(cudaEventDestroy(st.done));
    if (st.lookahead_done) CUDA_CHECK(cudaEventDestroy(st.lookahead_done));
    if (st.full_input_ready) CUDA_CHECK(cudaEventDestroy(st.full_input_ready));
    if (st.full_up_done) CUDA_CHECK(cudaEventDestroy(st.full_up_done));
    // Spill event and device allocations belong to the private EP2 device when enabled.
    if (st.spill_done || st.d_spill_w || st.d_spill_src || st.d_spill_ids || st.d_spill_gate || st.d_spill_up || st.d_spill_act || st.d_spill_out) {
        const int spill_dev = st.spill_device >= 0 ? st.spill_device : ctx->device;
        ggml_cuda_set_device(spill_dev);
        if (st.spill_done) CUDA_CHECK(cudaEventDestroy(st.spill_done));
        if (st.d_spill_w) CUDA_CHECK(cudaFree(st.d_spill_w));
        if (st.d_spill_src) CUDA_CHECK(cudaFree(st.d_spill_src));
        if (st.d_spill_ids) CUDA_CHECK(cudaFree(st.d_spill_ids));
        if (st.d_spill_gate) CUDA_CHECK(cudaFree(st.d_spill_gate));
        if (st.d_spill_up) CUDA_CHECK(cudaFree(st.d_spill_up));
        if (st.d_spill_act) CUDA_CHECK(cudaFree(st.d_spill_act));
        if (st.d_spill_out) CUDA_CHECK(cudaFree(st.d_spill_out));
        ggml_cuda_set_device(ctx->device);
    }
    if (st.prof_begin) CUDA_CHECK(cudaEventDestroy(st.prof_begin));
    if (st.prof_end) CUDA_CHECK(cudaEventDestroy(st.prof_end));
    if (st.d_src1) CUDA_CHECK(cudaFree(st.d_src1));
    if (st.d_ids) CUDA_CHECK(cudaFree(st.d_ids));
    if (st.d_dst) CUDA_CHECK(cudaFree(st.d_dst));
    if (st.d_full_gate) CUDA_CHECK(cudaFree(st.d_full_gate));
    if (st.d_full_up) CUDA_CHECK(cudaFree(st.d_full_up));
    if (st.d_full_act) CUDA_CHECK(cudaFree(st.d_full_act));
    if (st.h_spill_src_pinned) CUDA_CHECK(cudaFreeHost(st.h_spill_src_pinned));
    if (st.h_spill_out) CUDA_CHECK(cudaFreeHost(st.h_spill_out));
    if (st.h_dst) CUDA_CHECK(cudaFreeHost(st.h_dst));
    if (st.h_lookahead) CUDA_CHECK(cudaFreeHost(st.h_lookahead));
    if (st.h_deferred) CUDA_CHECK(cudaFreeHost(st.h_deferred));
    st.done = nullptr;
    st.lookahead_done = nullptr;
    st.full_input_ready = st.full_up_done = nullptr;
    st.spill_done = nullptr;
    st.prof_begin = st.prof_end = nullptr;
    st.d_src1 = st.d_ids = st.d_dst = nullptr;
    st.d_full_gate = st.d_full_up = st.d_full_act = nullptr;
    st.d_spill_w = st.d_spill_src = st.d_spill_ids = st.d_spill_gate = st.d_spill_up = st.d_spill_act = st.d_spill_out = nullptr;
    st.h_spill_src_pinned = nullptr;
    st.h_spill_out = nullptr;
    st.h_dst = st.h_deferred = nullptr;
    st.src1_cap = st.ids_cap = st.dst_cap = st.h_dst_cap = st.h_deferred_cap = 0;
    st.full_gate_cap = st.full_up_cap = st.full_act_cap = 0;
    st.spill_w_cap = st.spill_src_cap = st.h_spill_src_pinned_cap = st.spill_ids_cap = st.spill_gate_cap = st.spill_up_cap = st.spill_act_cap = st.spill_out_cap = st.h_spill_out_cap = 0;
    st.spill_active = false; st.ep2_mtp_only = false; st.spill_layer = st.spill_expert = st.spill_pos = -1; st.spill_rows = 1; st.spill_count = 0;
    for (int r = 0; r < 4; ++r) st.spill_pos_rows[r] = -1;
    for (int j = 0; j < Q122_EP2_MAX_ACTIVE; ++j) { st.spill_experts[j] = -1; st.spill_positions[j] = -1; }
    st.spill_ctx = nullptr; st.spill_backend = nullptr; st.spill_device = -1;
    st.full_gate_valid = st.full_up_valid = st.full_up_parallel = false;
    st.full_fused_gu = false;
    st.full_layer = -1; st.full_mid_bytes = 0;
    st.pending = false;
    st.pending_dst = nullptr;
    st.pending_kind = 0;
    st.pending_layer = -1;
    st.deferred_gate = false;
    st.deferred_dst = nullptr;
    st.deferred_layer = -1;
    st.ctx = nullptr;
}

static const char * ggml_backend_cuda_get_name(ggml_backend_t backend) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *)backend->context;

    return cuda_ctx->name.c_str();
}

static void ggml_backend_cuda_free(ggml_backend_t backend) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *)backend->context;

    if (q122_hybrid_requested() && cuda_ctx->device == 0) {
        std::fprintf(stderr, "Q122 HYBRID: unregister HIP MMID callback ctx=%p\n", (void *) cuda_ctx); std::fflush(stderr);
        ggml_hotexpert_hybrid_unregister(cuda_ctx);
        q122_hybrid_cuda_cleanup(cuda_ctx);
    }
    delete cuda_ctx;
    delete backend;
}

static void ggml_backend_cuda_set_tensor_async(ggml_backend_t backend, ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
    ggml_backend_buffer_t buf = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;

    GGML_ASSERT(buf->buft == ggml_backend_cuda_buffer_type(cuda_ctx->device) && "unsupported buffer type");

    // Recurrent-state/context-checkpoint restore can enter this path from a thread
    // whose active HIP device is stale/uninitialized. Bind the backend device first.
    ggml_cuda_set_device(cuda_ctx->device);
    CUDA_CHECK(cudaMemcpyAsync((char *) tensor->data + offset, data, size, cudaMemcpyHostToDevice, cuda_ctx->stream()));
}

static void ggml_backend_cuda_get_tensor_async(ggml_backend_t backend, const ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
    ggml_backend_buffer_t buf = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;

    GGML_ASSERT(buf->buft == ggml_backend_cuda_buffer_type(cuda_ctx->device) && "unsupported buffer type");

    CUDA_CHECK(cudaMemcpyAsync(data, (const char *) tensor->data + offset, size, cudaMemcpyDeviceToHost, cuda_ctx->stream()));
}

static void ggml_backend_cuda_set_tensor_2d_async(ggml_backend_t backend, struct ggml_tensor * tensor, const void * data,
        size_t offset, size_t size, size_t n_copies, size_t stride_tensor, size_t stride_data) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
    ggml_backend_buffer_t buf = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;

    GGML_ASSERT(buf->buft == ggml_backend_cuda_buffer_type(cuda_ctx->device) && "unsupported buffer type");

    CUDA_CHECK(cudaMemcpy2DAsync(
        (char *) tensor->data + offset, stride_tensor, data, stride_data, size, n_copies, cudaMemcpyHostToDevice, cuda_ctx->stream()));
}

static void ggml_backend_cuda_get_tensor_2d_async(ggml_backend_t backend, const struct ggml_tensor * tensor, void * data,
        size_t offset, size_t size, size_t n_copies, size_t stride_tensor, size_t stride_data) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
    ggml_backend_buffer_t buf = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;

    GGML_ASSERT(buf->buft == ggml_backend_cuda_buffer_type(cuda_ctx->device) && "unsupported buffer type");

    CUDA_CHECK(cudaMemcpy2DAsync(
        data, stride_data, (const char *) tensor->data + offset, stride_tensor, size, n_copies, cudaMemcpyDeviceToHost, cuda_ctx->stream()));
}

static bool ggml_backend_cuda_cpy_tensor_async(ggml_backend_t backend_src, ggml_backend_t backend_dst, const ggml_tensor * src, ggml_tensor * dst) {
    ggml_backend_buffer_t buf_src = src->view_src ? src->view_src->buffer : src->buffer;
    ggml_backend_buffer_t buf_dst = dst->view_src ? dst->view_src->buffer : dst->buffer;

    if (!ggml_backend_is_cuda(backend_src) || !ggml_backend_is_cuda(backend_dst)) {
        return false;
    }

    if (!ggml_backend_buffer_is_cuda(buf_src) || !ggml_backend_buffer_is_cuda(buf_dst)) {
        return false;
    }

    // device -> device copy
    ggml_backend_cuda_context * cuda_ctx_src = (ggml_backend_cuda_context *) backend_src->context;
    ggml_backend_cuda_context * cuda_ctx_dst = (ggml_backend_cuda_context *) backend_dst->context;

    ggml_backend_cuda_buffer_context * buf_ctx_src = (ggml_backend_cuda_buffer_context *) buf_src->context;
    ggml_backend_cuda_buffer_context * buf_ctx_dst = (ggml_backend_cuda_buffer_context *) buf_dst->context;

    if (cuda_ctx_src->device != buf_ctx_src->device || cuda_ctx_dst->device != buf_ctx_dst->device) {
#ifndef NDEBUG
        GGML_LOG_DEBUG("%s: backend and buffer devices do not match\n", __func__);
#endif // NDEBUG
        return false;
    }

    if (backend_src != backend_dst) {
        // copy on src stream
        // compare the backing physical devices: distinct virtual devices may share one physical GPU,
        // in which case a same-device copy (not a peer copy) is required
        const int src_physical = ggml_cuda_get_physical_device(cuda_ctx_src->device);
        const int dst_physical = ggml_cuda_get_physical_device(cuda_ctx_dst->device);
        if (src_physical == dst_physical) {
            CUDA_CHECK(cudaMemcpyAsync(dst->data, src->data, ggml_nbytes(dst), cudaMemcpyDeviceToDevice, cuda_ctx_src->stream()));
        } else {
#ifdef GGML_CUDA_NO_PEER_COPY
            return false;
#else
            CUDA_CHECK(cudaMemcpyPeerAsync(dst->data, dst_physical, src->data, src_physical, ggml_nbytes(dst), cuda_ctx_src->stream()));
#endif // GGML_CUDA_NO_PEER_COPY
        }

        // record event on src stream after the copy
        if (!cuda_ctx_src->copy_event) {
            ggml_cuda_set_device(cuda_ctx_src->device);
            CUDA_CHECK(cudaEventCreateWithFlags(&cuda_ctx_src->copy_event, cudaEventDisableTiming));
        }

        CUDA_CHECK(cudaEventRecord(cuda_ctx_src->copy_event, cuda_ctx_src->stream()));

        // wait on dst stream for the copy to complete
        CUDA_CHECK(cudaStreamWaitEvent(cuda_ctx_dst->stream(), cuda_ctx_src->copy_event, 0));
    } else {
        // src and dst are on the same backend
        CUDA_CHECK(cudaMemcpyAsync(dst->data, src->data, ggml_nbytes(dst), cudaMemcpyDeviceToDevice, cuda_ctx_src->stream()));
    }
    return true;
}

static void ggml_backend_cuda_synchronize(ggml_backend_t backend) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *)backend->context;

    CUDA_CHECK(cudaStreamSynchronize(cuda_ctx->stream()));

    GGML_UNUSED(backend);
}

static bool ggml_cuda_is_view_or_noop(const ggml_tensor * t) {
    return ggml_is_empty(t) || t->op == GGML_OP_RESHAPE || t->op == GGML_OP_TRANSPOSE ||
           t->op == GGML_OP_VIEW || t->op == GGML_OP_PERMUTE || t->op == GGML_OP_NONE;
}

#ifdef USE_CUDA_GRAPH
static bool ggml_cuda_graph_check_compability(ggml_cgraph * cgraph) {

    // Historical EP2 diagnostic escape hatch. The earlier unconditional graph
    // disable was based on a misdiagnosis; MTP gating, not HIP graph replay, was
    // why the sidecar only appeared on the first token. Keep graphs enabled by
    // default and disable them only for an explicit A/B diagnostic.
    if (q122_hybrid_current_spill_requested() && q122_ep2_persist_requested() && ggml_cuda_get_device() == 0) {
        const char * v = std::getenv("Q122_EP2_DISABLE_GRAPHS");
        if (v && std::strcmp(v, "1") == 0) return false;
    }

    bool use_cuda_graph = true;
    // Loop over nodes in GGML graph to obtain info needed for CUDA graph

    for (int i = 0; i < cgraph->n_nodes; i++) {
        ggml_tensor * node = cgraph->nodes[i];

        if (ggml_cuda_is_view_or_noop(node)) {
            continue;
        }

        // [TAG_MUL_MAT_ID_CUDA_GRAPHS]
        if (node->op == GGML_OP_MUL_MAT_ID) {
            // PP staging is released before decode; captured graphs must not retain it.
            if (ggml_cuda_hotexpert_pp_stream_reclaim(node->src[0], node->src[2])) {
                use_cuda_graph = false;
            }
            const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
            if (ggml_cuda_mul_mat_id_needs_sync(node, cc)) {
                // the mul_mat_id fallback path synchronizes the stream, so we cannot use CUDA graphs
                // ref: https://github.com/ggml-org/llama.cpp/pull/18958
                use_cuda_graph = false;
#ifndef NDEBUG
                GGML_LOG_DEBUG("%s: disabling CUDA graphs due to unsupported node type\n", __func__);
#endif
            }
        }

        if (!use_cuda_graph) {
            break;
        }
    }

    return use_cuda_graph;
}

static const void * ggml_cuda_graph_get_key(ggml_cgraph * cgraph) {
    return cgraph->nodes[0];
}

static bool ggml_cuda_graph_update_required(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph) {
    bool res = false;

    const void * graph_key = ggml_cuda_graph_get_key(cgraph);
    ggml_cuda_graph * graph = cuda_ctx->cuda_graph(graph_key);

    if (cgraph->uid != 0 &&
        cgraph->uid == graph->uid) {
        GGML_LOG_DEBUG("CUDA Graph id %zu reused\n", cgraph->uid);
        GGML_ASSERT((int)graph->node_props.size() == cgraph->n_nodes);
        return false;
    }

    graph->uid = cgraph->uid;

    // Check if the graph size has changed
    if ((int)graph->node_props.size() != cgraph->n_nodes) {
        res = true;
        graph->node_props.resize(cgraph->n_nodes);
    }

    for (int i = 0; i < cgraph->n_nodes; i++) {
        ggml_cuda_graph::node_properties prop = {};
        memcpy(&prop.node, cgraph->nodes[i], sizeof(ggml_tensor));

        for (int j = 0; j < GGML_MAX_SRC; ++j) {
            if (cgraph->nodes[i]->src[j]) {
                prop.node_src_data_ptrs[j] = cgraph->nodes[i]->src[j]->data;
                memcpy(prop.node_src_ne[j], cgraph->nodes[i]->src[j]->ne, sizeof(prop.node_src_ne[j]));
                memcpy(prop.node_src_nb[j], cgraph->nodes[i]->src[j]->nb, sizeof(prop.node_src_nb[j]));
            }
        }

        if (res || memcmp(&graph->node_props[i], &prop, sizeof(prop)) != 0) {
            graph->node_props[i] = prop;
            res = true;
        }
    }

    return res;
}

static void ggml_cuda_graph_update_executable(ggml_backend_cuda_context * cuda_ctx, const void * graph_key) {
    ggml_cuda_graph * graph = cuda_ctx->cuda_graph(graph_key);

#if CUDART_VERSION >= 12000
    cudaGraphExecUpdateResultInfo result_info;
    cudaError_t stat = cudaGraphExecUpdate(graph->instance, graph->graph, &result_info);
#else
    cudaGraphNode_t errorNode;
    cudaGraphExecUpdateResult result_info;
    cudaError_t stat = cudaGraphExecUpdate(graph->instance, graph->graph, &errorNode, &result_info);
#endif // CUDART_VERSION >= 12000

    if (stat == cudaErrorGraphExecUpdateFailure) {
#ifndef NDEBUG
        GGML_LOG_DEBUG("%s: CUDA graph update failed\n", __func__);
#endif

        // The pre-existing graph exec cannot be updated due to violated constraints
        // so instead clear error and re-instantiate
        (void)cudaGetLastError();
        CUDA_CHECK(cudaGraphExecDestroy(graph->instance));
        graph->instance = nullptr;
        CUDA_CHECK(cudaGraphInstantiate(&graph->instance, graph->graph, NULL, NULL, 0));
    } else {
        GGML_ASSERT(stat == cudaSuccess);
    }
}
#endif // USE_CUDA_GRAPH

static bool ggml_cuda_should_fuse_rope_set_rows(const ggml_tensor * rope,
                                                const ggml_tensor * view,
                                                const ggml_tensor * set_rows) {

    if (rope->op != GGML_OP_ROPE || view->op != GGML_OP_VIEW || set_rows->op != GGML_OP_SET_ROWS) {
        return false;
    }
    // ne3 not tested
    if (rope->src[0]->ne[3] != 1) {
        return false;
    }

    if (set_rows->type != GGML_TYPE_F32 && set_rows->type != GGML_TYPE_F16) {
        return false;
    }

    if (set_rows->src[1]->type != GGML_TYPE_I64) {
        return false;
    }

    // The view should flatten two dims of rope into one dim
    if (!ggml_is_contiguous(view) || view->ne[0] != rope->ne[0] * rope->ne[1]) {
        return false;
    }

    // Only norm/neox shaders have the fusion code
    const int mode = ((const int32_t *) rope->op_params)[2];
    if (mode != GGML_ROPE_TYPE_NORMAL && mode != GGML_ROPE_TYPE_NEOX) {
        return false;
    }

    return true;
}

static bool ggml_cuda_should_fuse_rms_norm_mul_rope(const ggml_tensor * rms_norm,
                                                    const ggml_tensor * mul,
                                                    const ggml_tensor * rope) {
    if (rms_norm->op != GGML_OP_RMS_NORM || mul->op != GGML_OP_MUL || rope->op != GGML_OP_ROPE) {
        return false;
    }

    if (rms_norm->src[0]->type != GGML_TYPE_F32 || rms_norm->type != GGML_TYPE_F32 ||
        mul->src[0]->type != GGML_TYPE_F32 || mul->src[1]->type != GGML_TYPE_F32 ||
        mul->type != GGML_TYPE_F32 || rope->type != GGML_TYPE_F32) {
        return false;
    }

    if (rope->src[0] != mul) {
        return false;
    }

    //if rms norm is the B operand, then we don't handle broadcast
    if (rms_norm == mul->src[1] && !ggml_are_same_shape(mul->src[0], rms_norm)) {
        return false;
    }

    if (!ggml_are_same_shape(rms_norm, mul)) {
        return false;
    }

    //rms_norm kernel assumes contiguous rows
    if (!ggml_is_contiguous_rows(rms_norm->src[0]) ||
        !ggml_is_contiguous_rows(mul->src[0]) || !ggml_is_contiguous_rows(mul->src[1])) {
        return false;
    }

    // the fused kernel handles the norm/neox rope modes only
    const int mode = ((const int32_t *) rope->op_params)[2];
    if (mode != GGML_ROPE_TYPE_NORMAL && mode != GGML_ROPE_TYPE_NEOX) {
        return false;
    }

    const int n_dims = ((const int32_t *) rope->op_params)[1];
    if (n_dims % 2 != 0 || rope->src[0]->ne[0] % 2 != 0) {
        return false;
    }

    // ggml_rope_set_offset is not yet supported in the fused kernel
    const int n_offs = ((const int32_t *) rope->op_params)[15];
    if (n_offs != 0) {
        return false;
    }

    return true;
}

// match gated_delta_net + the strided cpy that scatters its state snapshots into the cache
// (slot i -> rollback group i, slot 0 newest), so the kernel can write them and skip the cpy.
static int ggml_cuda_try_gdn_cache_fusion(
        const ggml_cgraph * cgraph, int node_idx, ggml_cuda_gated_delta_net_fused_cache & fused_state_cpy) {
    const ggml_tensor * gdn = cgraph->nodes[node_idx];
    // the kernel skips the snapshot tail, so the gdn output must not be a graph output
    if (gdn->op != GGML_OP_GATED_DELTA_NET || gdn->type != GGML_TYPE_F32 ||
        (gdn->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        return 0;
    }

    const ggml_tensor * src_v     = gdn->src[2];
    const int64_t       S_v       = src_v->ne[0];
    const int64_t       H         = src_v->ne[1];
    const int64_t       n_tokens  = src_v->ne[2];
    const int64_t       n_seqs    = src_v->ne[3];
    const int64_t       D         = S_v * S_v * H;
    const int64_t       K         = ggml_get_op_params_i32(gdn, 0); // snapshot slot count
    const int64_t       n_written = std::min<int64_t>(n_tokens, K); // newest n_written slots are written

    // snapshot tail starts right after the attention scores
    const size_t tail_off = ggml_row_size(GGML_TYPE_F32, S_v * H * n_tokens * n_seqs);

    // snapshot cpy is the first real node after the gdn (skip views/no-ops)
    const ggml_tensor * cpy  = nullptr;
    int                 skip = 0;
    for (int j = node_idx + 1; j < cgraph->n_nodes && cpy == nullptr; ++j) {
        const ggml_tensor * n = cgraph->nodes[j];
        if (ggml_cuda_is_view_or_noop(n)) {
            continue;
        }
        if (n->op != GGML_OP_CPY || (n->flags & GGML_TENSOR_FLAG_OUTPUT)) {
            return 0;
        }
        cpy  = n;
        skip = j - node_idx;
    }
    if (cpy == nullptr) {
        return 0;
    }

    const ggml_tensor * src = cpy->src[0]; // view of the gdn snapshot tail
    const ggml_tensor * dst = cpy->src[1]; // cache view the kernel writes to

    // src must be this gdn's snapshot tail (contiguous, at the tail offset)
    if (src->op != GGML_OP_VIEW || src->view_src != gdn || src->view_offs != tail_off ||
        !ggml_is_contiguous(src)) {
        return 0;
    }

    // dst is the [D, n_seqs, n_written] cache view; require nb[1] == D (the per-seq stride the kernel
    // assumes). ggml_cpy pins src to the same element count.
    const std::array<int64_t, GGML_MAX_DIMS> expected_ne = { D, n_seqs, n_written, 1 };
    if (dst->op != GGML_OP_VIEW || dst->type != GGML_TYPE_F32 || dst->data == nullptr ||
        !std::equal(expected_ne.begin(), expected_ne.end(), dst->ne) ||
        dst->nb[0] != ggml_type_size(GGML_TYPE_F32) || dst->nb[1] != (size_t) ggml_row_size(GGML_TYPE_F32, D)) {
        return 0;
    }

    fused_state_cpy.data        = (float *) dst->data; // rollback group 0 (newest)
    fused_state_cpy.slot_stride = K > 1 ? (int64_t) (dst->nb[2] / sizeof(float)) : 0;
    return skip;
}

static bool ggml_cuda_topk_moe_fusion(const struct ggml_cgraph * cgraph, int node_idx, ggml_cuda_topk_moe_args & args) {
    args.sigmoid         = false;
    args.sqrt_softplus   = false;
    args.softmax         = false;
    args.delayed_softmax = false;
    args.prob_bias       = false;
    args.norm            = false;

    const int      n_nodes = cgraph->n_nodes;
    ggml_tensor ** nodes   = cgraph->nodes;

    if (nodes[node_idx]->op == GGML_OP_SOFT_MAX) {
        args.softmax = true;
    }

    if (nodes[node_idx]->op == GGML_OP_UNARY) {
        const ggml_unary_op unary_op = ggml_get_unary_op(nodes[node_idx]);
        if (unary_op == GGML_UNARY_OP_SIGMOID) {
            args.sigmoid = true;
        } else if (unary_op == GGML_UNARY_OP_SOFTPLUS && node_idx + 1 < n_nodes &&
                   nodes[node_idx + 1]->op == GGML_OP_SQRT && nodes[node_idx + 1]->src[0] == nodes[node_idx]) {
            // sqrt(softplus(x)) scoring (DeepSeek-V4)
            args.sqrt_softplus = true;
            node_idx++;
        } else {
            return false;
        }
    }

    if (nodes[node_idx]->op == GGML_OP_ARGSORT) {
        args.delayed_softmax = true;
    }

    node_idx++;

    if (args.sigmoid || args.sqrt_softplus || args.softmax) {
        // SOFTMAX -> RESHAPE
        if (node_idx >= n_nodes || nodes[node_idx]->op != GGML_OP_RESHAPE ||
                nodes[node_idx]->src[0] != nodes[node_idx - 1]) {
            return false;
        }
        ggml_tensor * probs_reshaped = nodes[node_idx];
        node_idx++;

        if (node_idx >= n_nodes) {
            return false;
        }

        // src of bias add is the unreshaped probs (-2 instead of -1)
        if (nodes[node_idx]->op == GGML_OP_ADD && nodes[node_idx]->src[0] == nodes[node_idx - 2]) {
            args.prob_bias = true;
            node_idx++;
        }
        // RESHAPE/ADD -> ARGSORT
        if (node_idx >= n_nodes || nodes[node_idx]->op != GGML_OP_ARGSORT) {
            return false;
        }

        if (args.prob_bias && nodes[node_idx]->src[0] != nodes[node_idx - 1]) {
            return false;
        } else if (!args.prob_bias && nodes[node_idx]->src[0] != nodes[node_idx - 2]) {
            return false;
        }

        node_idx++;

        // ARGSORT-> VIEW
        if (node_idx >= n_nodes || nodes[node_idx]->op != GGML_OP_VIEW ||
                nodes[node_idx]->src[0] != nodes[node_idx - 1]) {
            return false;
        }
        node_idx++;

        if (node_idx >= n_nodes || nodes[node_idx]->op != GGML_OP_GET_ROWS) {
            return false;
        }

        // GET_ROWS
        if (nodes[node_idx]->src[0] != probs_reshaped || nodes[node_idx]->src[1] != nodes[node_idx - 1]) {
            return false;
        }
        node_idx++;
    } else if (args.delayed_softmax) {
        if (node_idx - 2 < 0) {
            return false;
        }
        ggml_tensor * probs_reshaped = nodes[node_idx - 2];

        // VIEW->ARGSORT
        if (node_idx >= n_nodes || nodes[node_idx]->op != GGML_OP_VIEW ||
            nodes[node_idx]->src[0] != nodes[node_idx - 1]) {
            return false;
        }
        node_idx++;

        // GET_ROWS
        if (node_idx >= n_nodes || nodes[node_idx]->src[1] != nodes[node_idx - 1] ||
                nodes[node_idx]->src[0] != probs_reshaped) {
            return false;
        }
        node_idx++;

        static const std::vector<ggml_op> remaining_ops = { GGML_OP_RESHAPE, GGML_OP_SOFT_MAX, GGML_OP_RESHAPE };

        for (const ggml_op op : remaining_ops) {
            if (node_idx >= n_nodes || nodes[node_idx]->op != op || nodes[node_idx]->src[0] != nodes[node_idx - 1]) {
                return false;
            }
            node_idx++;
        }
    }

    // At this point we can check for norm + scale. Everything is now at least valid till the norm
    if (node_idx >= n_nodes) {
        return true;
    }

    if (nodes[node_idx]->op == GGML_OP_RESHAPE) {
        //check RESHAPE->SUM_ROWS->CLAMP->DIV->RESHAPE
        static const std::vector<ggml_op> norm_ops = { GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, GGML_OP_CLAMP };

        args.norm = true;
        for (const ggml_op op : norm_ops) {
            if (nodes[node_idx]->op == op && nodes[node_idx]->src[0] == nodes[node_idx - 1]) {
                node_idx++;
            } else {
                args.norm = false;
                return true;
            }
        }

        // DIV <- CLAMP, RESHAPE
        if (nodes[node_idx]->op != GGML_OP_DIV || nodes[node_idx]->src[1] != nodes[node_idx - 1] ||
            nodes[node_idx]->src[0] != nodes[node_idx - 3]) {
            args.norm = false;
            return true;
        }
        node_idx++;

        if (nodes[node_idx]->op != GGML_OP_RESHAPE || nodes[node_idx]->src[0] != nodes[node_idx - 1]) {
            args.norm = false;
            return true;
        }

        node_idx++;
    }

    if (nodes[node_idx]->op == GGML_OP_SCALE && nodes[node_idx]->src[0] == nodes[node_idx - 1]) {
        args.scale = true;
    }

    return true;
}

// returns whether the write (out) nodes overwrite the read nodes in operation
static bool ggml_cuda_check_fusion_memory_ranges(const ggml_cgraph * cgraph,
                                                 const int           node_idx,
                                                 const int           node_count,
                                                 const int *         out_nodes,
                                                 const int           out_count,
                                                 const bool          is_topk_moe = false) {
    auto nodes_overlap = [&](const ggml_tensor * a, const ggml_tensor * b) {
        const int64_t a_start = (int64_t) a->data;
        const int64_t a_end   = a_start + ggml_backend_buft_get_alloc_size(a->buffer->buft, a);

        const int64_t b_start = (int64_t) b->data;
        const int64_t b_end   = b_start + ggml_backend_buft_get_alloc_size(b->buffer->buft, b);

        if ((b_start <= a_start && a_start < b_end) || (a_start <= b_start && b_start < a_end)) {
            return true;
        }

        return false;
    };

    bool is_ok = true;
    // one block reads all logits before it writes, so logits may alias the out nodes
    const ggml_tensor * logits_may_alias = nullptr;
    if (is_topk_moe && ggml_nrows(cgraph->nodes[node_idx]) <= TOPK_MOE_ROWS_PER_BLOCK) {
        logits_may_alias = cgraph->nodes[node_idx]->src[0];
    }

    for (int i = 0; i < out_count; ++i) {
        const ggml_tensor * dst = cgraph->nodes[out_nodes[i]];

        for (int j = node_idx; j < node_idx + node_count; ++j) {
            // Loop over all srcs of all nodes in the fusion. If the src overlaps
            // the destination and the src is not an intermediate node that's being
            // elided, then disable fusion.

            for (int src_idx = 0; src_idx < GGML_MAX_SRC; ++src_idx) {
                const ggml_tensor * src = cgraph->nodes[j]->src[src_idx];

                if (!src || src->op == GGML_OP_NONE || src == logits_may_alias) {
                    continue;
                }

                if (nodes_overlap(dst, src)) {
                    bool found = false;

                    for (int k = node_idx; k < j; ++k) {
                        if (cgraph->nodes[k] == src) {
                            found = true;
                            break;
                        }
                    }

                    if (!found) {
                        is_ok = false;
                        break;
                    }
                }
            }
        }
    }

    return is_ok;
}

// The long form spans 2*k + 1 nodes. ggml_can_fuse_subgraph() accepts at most
// 31 nodes, so k <= 15; larger values use the per-operation path.
static constexpr int MOE_WEIGHTED_REDUCTION_MAX_EXPERTS = 15;

struct ggml_cuda_moe_weighted_reduction_match {
    const ggml_tensor * experts      = nullptr;
    const ggml_tensor * expert_scale = nullptr;
    const ggml_tensor * weights      = nullptr;
    ggml_tensor *       dst          = nullptr;
    int                 node_count   = 0;
};

static bool ggml_cuda_match_moe_weighted_reduction(
        const ggml_cgraph * cgraph,
        int node_idx,
        ggml_cuda_moe_weighted_reduction_match & match) {
    const ggml_tensor * first = cgraph->nodes[node_idx];
    if (first->op != GGML_OP_MUL || first->type != GGML_TYPE_F32 || !ggml_is_contiguous(first)) {
        return false;
    }

    auto split_mul = [](const ggml_tensor * mul, const ggml_tensor *& full, const ggml_tensor *& broadcast) {
        auto is_weights = [mul](const ggml_tensor * tensor) {
            return tensor && tensor->type == GGML_TYPE_F32 && ggml_is_contiguous(tensor) && tensor->ne[0] == 1 &&
                tensor->ne[1] == mul->ne[1] && tensor->ne[2] == mul->ne[2] && tensor->ne[3] == mul->ne[3];
        };
        auto is_experts = [mul](const ggml_tensor * tensor) {
            return tensor && tensor->type == GGML_TYPE_F32 && ggml_is_contiguous(tensor) &&
                ggml_are_same_shape(tensor, mul);
        };

        if (is_experts(mul->src[0]) && is_weights(mul->src[1])) {
            full      = mul->src[0];
            broadcast = mul->src[1];
            return true;
        }
        if (is_experts(mul->src[1]) && is_weights(mul->src[0])) {
            full      = mul->src[1];
            broadcast = mul->src[0];
            return true;
        }
        return false;
    };

    const ggml_tensor * weighted     = first;
    const ggml_tensor * experts      = nullptr;
    const ggml_tensor * expert_scale = nullptr;
    const ggml_tensor * weights      = nullptr;
    int                 mul_count    = 1;

    // Match both structural forms:
    //   (experts * expert_scale) * router_weight
    //   experts * router_weight
    // The matcher does not depend on the model or quantization type.
    if (node_idx + 1 < cgraph->n_nodes) {
        const ggml_tensor * second = cgraph->nodes[node_idx + 1];
        const ggml_tensor * scaled = nullptr;
        const ggml_tensor * route  = nullptr;
        const ggml_tensor * raw    = nullptr;
        const ggml_tensor * scale  = nullptr;
        if (second->op == GGML_OP_MUL && second->type == GGML_TYPE_F32 && ggml_is_contiguous(second) &&
                split_mul(second, scaled, route) && scaled == first && split_mul(first, raw, scale)) {
            weighted     = second;
            experts      = raw;
            expert_scale = scale;
            weights      = route;
            mul_count    = 2;
        }
    }

    if (experts == nullptr && !split_mul(first, experts, weights)) {
        return false;
    }

    const int     n_expert_used = (int) weighted->ne[1];
    const int64_t n_tokens      = weighted->ne[2] * weighted->ne[3];
    if (n_expert_used < 2 || n_expert_used > MOE_WEIGHTED_REDUCTION_MAX_EXPERTS || n_tokens <= 0) {
        return false;
    }

    const int node_count = 2 * n_expert_used + mul_count - 1;
    if (node_idx + node_count > cgraph->n_nodes) {
        return false;
    }

    std::vector<ggml_op> ops(node_count, GGML_OP_VIEW);
    ops[0] = GGML_OP_MUL;
    if (mul_count == 2) {
        ops[1] = GGML_OP_MUL;
    }
    std::vector<const ggml_tensor *> views;
    views.reserve(n_expert_used);
    const ggml_tensor * previous = nullptr;
    int n_adds = 0;
    for (int offset = mul_count; offset < node_count; ++offset) {
        const ggml_tensor * candidate = cgraph->nodes[node_idx + offset];
        ops[offset] = candidate->op;

        if (candidate->op == GGML_OP_VIEW) {
            const int expert = (int) views.size();
            if (expert >= n_expert_used || candidate->src[0] != weighted || candidate->view_src != weighted ||
                    candidate->type != GGML_TYPE_F32 || candidate->ne[0] != weighted->ne[0] ||
                    candidate->ne[1] != n_tokens || candidate->ne[2] != 1 || candidate->ne[3] != 1 ||
                    candidate->nb[0] != weighted->nb[0] || candidate->nb[1] != weighted->nb[2] ||
                    candidate->view_offs != (size_t) expert * weighted->nb[1]) {
                return false;
            }
            views.push_back(candidate);
            continue;
        }

        if (candidate->op != GGML_OP_ADD || views.size() < 2 || n_adds + 1 >= (int) views.size()) {
            return false;
        }
        const ggml_tensor * lhs = n_adds == 0 ? views[0] : previous;
        const ggml_tensor * rhs = views[n_adds + 1];
        if (candidate->src[0] != lhs || candidate->src[1] != rhs || candidate->type != GGML_TYPE_F32) {
            return false;
        }
        previous = candidate;
        ++n_adds;
    }

    if ((int) views.size() != n_expert_used || n_adds != n_expert_used - 1 || previous == nullptr) {
        return false;
    }
    if (!ggml_is_contiguous(previous) || previous->ne[0] != weighted->ne[0] ||
            previous->ne[1] != n_tokens || previous->ne[2] != 1 || previous->ne[3] != 1) {
        return false;
    }

    const int output_idx = node_idx + node_count - 1;
    if (!ggml_can_fuse_subgraph(cgraph, node_idx, node_count, ops.data(), &output_idx, 1)) {
        return false;
    }

    match.experts      = experts;
    match.expert_scale = expert_scale;
    match.weights      = weights;
    match.dst          = cgraph->nodes[output_idx];
    match.node_count   = node_count;
    return true;
}


static bool ggml_cuda_can_fuse(const struct ggml_cgraph *                cgraph,
                               int                                       node_idx,
                               std::initializer_list<enum ggml_op>       ops,
                               std::initializer_list<enum ggml_unary_op> unary_ops) {
#ifndef NDEBUG
    const size_t num_unary = std::count(ops.begin(), ops.end(), GGML_OP_UNARY);
    GGML_ASSERT(unary_ops.size() == num_unary);
#endif

    const auto is_equal = [](const std::initializer_list<enum ggml_op> & list1,
                             const std::initializer_list<enum ggml_op> & list2) {
        return std::equal(list1.begin(), list1.end(), list2.begin(), list2.end());
    };

    std::initializer_list<enum ggml_op> mul_mat_bias_glu_ops    = { GGML_OP_MUL_MAT,    GGML_OP_ADD,    GGML_OP_MUL_MAT,    GGML_OP_ADD,    GGML_OP_GLU };
    std::initializer_list<enum ggml_op> mul_mat_id_bias_glu_ops = { GGML_OP_MUL_MAT_ID, GGML_OP_ADD_ID, GGML_OP_MUL_MAT_ID, GGML_OP_ADD_ID, GGML_OP_GLU };

    std::initializer_list<enum ggml_op> mul_mat_id_glu_ops = { GGML_OP_MUL_MAT_ID, GGML_OP_MUL_MAT_ID, GGML_OP_GLU };
    std::initializer_list<enum ggml_op> mul_mat_glu_ops    = { GGML_OP_MUL_MAT,    GGML_OP_MUL_MAT,    GGML_OP_GLU };

    if ((is_equal(mul_mat_bias_glu_ops, ops) || is_equal(mul_mat_id_bias_glu_ops, ops)) &&
        ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 4 })) {
        const ggml_tensor * ffn_gate      = cgraph->nodes[node_idx];
        const ggml_tensor * ffn_gate_bias = cgraph->nodes[node_idx + 1];
        const ggml_tensor * ffn_up        = cgraph->nodes[node_idx + 2];
        const ggml_tensor * ffn_up_bias   = cgraph->nodes[node_idx + 3];
        const ggml_tensor * glu           = cgraph->nodes[node_idx + 4];

        if (ggml_cuda_should_fuse_mul_mat(ffn_up, ffn_gate, glu, ffn_up_bias, ffn_gate_bias)) {
            int out_nodes[] = { node_idx + 4 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1);
        }
    }

    if ((is_equal(mul_mat_id_glu_ops, ops) || is_equal(mul_mat_glu_ops, ops)) &&
        ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 2 })) {
        const ggml_tensor * ffn_gate = cgraph->nodes[node_idx];
        const ggml_tensor * ffn_up   = cgraph->nodes[node_idx + 1];
        const ggml_tensor * glu      = cgraph->nodes[node_idx + 2];

        if (ggml_cuda_should_fuse_mul_mat(ffn_up, ffn_gate, glu)) {
            int out_nodes[] = { node_idx + 2 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1);
        }
    }

    std::initializer_list<enum ggml_op> rms_norm_mul_rope_ops          = { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ROPE };
    std::initializer_list<enum ggml_op> rms_norm_mul_rope_set_rows_ops = { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ROPE, GGML_OP_VIEW, GGML_OP_SET_ROWS };

    if (is_equal(rms_norm_mul_rope_set_rows_ops, ops) && ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 4 })) {
        const ggml_tensor * rms_norm = cgraph->nodes[node_idx];
        const ggml_tensor * mul      = cgraph->nodes[node_idx + 1];
        const ggml_tensor * rope     = cgraph->nodes[node_idx + 2];
        const ggml_tensor * view     = cgraph->nodes[node_idx + 3];
        const ggml_tensor * set_rows = cgraph->nodes[node_idx + 4];

        if (ggml_check_edges(cgraph, node_idx, {{1, 0, 0}, {2, 0, 1}, {3, 0, 2}, {4, 0, 3}}) &&
            ggml_cuda_should_fuse_rms_norm_mul_rope(rms_norm, mul, rope) &&
            ggml_cuda_should_fuse_rope_set_rows(rope, view, set_rows)) {
            int out_nodes[] = { node_idx + 4 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1);
        }
    }

    if (is_equal(rms_norm_mul_rope_ops, ops) && ggml_can_fuse(cgraph, node_idx, ops)) {
        const ggml_tensor * rms_norm = cgraph->nodes[node_idx];
        const ggml_tensor * mul      = cgraph->nodes[node_idx + 1];
        const ggml_tensor * rope     = cgraph->nodes[node_idx + 2];

        if (ggml_cuda_should_fuse_rms_norm_mul_rope(rms_norm, mul, rope)) {
            int out_nodes[] = { node_idx + 2 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1);
        }
        return false;
    }

    std::initializer_list<enum ggml_op> rope_set_rows_ops = { GGML_OP_ROPE, GGML_OP_VIEW, GGML_OP_SET_ROWS };

    if (is_equal(rope_set_rows_ops, ops) && ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 2 })) {
        const ggml_tensor * rope     = cgraph->nodes[node_idx];
        const ggml_tensor * view     = cgraph->nodes[node_idx + 1];
        const ggml_tensor * set_rows = cgraph->nodes[node_idx + 2];

        if (ggml_cuda_should_fuse_rope_set_rows(rope, view, set_rows)) {
            int out_nodes[] = { node_idx + 2 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1);
        }
    }

    if (!ggml_can_fuse(cgraph, node_idx, ops)) {
        return false;
    }

    if ((ops.size() == 2 || ops.size() == 3) && ops.begin()[0] == GGML_OP_RMS_NORM && ops.begin()[1] == GGML_OP_MUL) {
        const ggml_tensor *rms_norm = cgraph->nodes[node_idx];
        const ggml_tensor *mul      = cgraph->nodes[node_idx+1];
        const ggml_tensor *add      = nullptr;

        if (ops.size() == 3 && ops.begin()[2] == GGML_OP_ADD) {
            add = cgraph->nodes[node_idx+2];
        }

        GGML_ASSERT(rms_norm->src[0]->type == GGML_TYPE_F32);
        GGML_ASSERT(rms_norm->type == GGML_TYPE_F32);

        //rms norm only supports F32
        if (mul->src[0]->type != GGML_TYPE_F32 ||
            mul->src[1]->type != GGML_TYPE_F32 ||
            mul->type != GGML_TYPE_F32) {
            return false;
        }

        if (add && (add->src[0]->type != GGML_TYPE_F32 ||
            add->src[1]->type != GGML_TYPE_F32 ||
            add->type != GGML_TYPE_F32) ) {
            return false;
        }

        //if rms norm is the B operand, then we don't handle broadcast
        if (rms_norm == mul->src[1] && !ggml_are_same_shape(mul->src[0], rms_norm)) {
            return false;
        }

        //rms_norm kernel assumes contiguous rows
        if (!ggml_is_contiguous_rows(mul->src[0]) || !ggml_is_contiguous_rows(mul->src[1])) {
            return false;
        }

        if (add && (!ggml_is_contiguous(add->src[0]) || !ggml_is_contiguous_rows(add->src[1]))) {
            return false;
        }

        return true;
    }

    if (ops.size() == 2 && ops.begin()[0] == GGML_OP_SSM_CONV && ops.begin()[1] == GGML_OP_UNARY
     && unary_ops.size() == 1 && unary_ops.begin()[0] == GGML_UNARY_OP_SILU) {
        const ggml_tensor * ssm_conv = cgraph->nodes[node_idx];
        const ggml_tensor * silu     = cgraph->nodes[node_idx+1];
        if (ggml_get_unary_op(silu) != unary_ops.begin()[0]) {
            return false;
        }

        if (ssm_conv->type != GGML_TYPE_F32 || silu->type != GGML_TYPE_F32) {
            return false;
        }

        return true;
    }

    if (ops.size() == 3 && ops.begin()[0] == GGML_OP_SSM_CONV && ops.begin()[1] == GGML_OP_ADD
     && ops.begin()[2] == GGML_OP_UNARY && unary_ops.size() == 1 && unary_ops.begin()[0] == GGML_UNARY_OP_SILU) {
        const ggml_tensor * ssm_conv = cgraph->nodes[node_idx];
        const ggml_tensor * add      = cgraph->nodes[node_idx+1];
        const ggml_tensor * silu     = cgraph->nodes[node_idx+2];
        if (ggml_get_unary_op(silu) != unary_ops.begin()[0]) {
            return false;
        }

        if (ssm_conv->type != GGML_TYPE_F32 || add->type != GGML_TYPE_F32 || silu->type != GGML_TYPE_F32) {
            return false;
        }

        // ADD must consume ssm_conv's output and broadcast a 1-D channel-wise bias.
        const ggml_tensor * bias = (add->src[0] == ssm_conv) ? add->src[1] : add->src[0];
        if (bias->type != GGML_TYPE_F32 || !ggml_is_contiguous(bias)) {
            return false;
        }
        if (ggml_nelements(bias) != ssm_conv->ne[0] || bias->ne[0] != ssm_conv->ne[0]) {
            return false;
        }

        return true;
    }

    if (ops.size() == 2 && ops.begin()[0] == GGML_OP_UNARY && ops.begin()[1] == GGML_OP_MUL
     && unary_ops.size() == 1 && (unary_ops.begin()[0] == GGML_UNARY_OP_SILU || unary_ops.begin()[0] == GGML_UNARY_OP_SIGMOID || unary_ops.begin()[0] == GGML_UNARY_OP_SOFTPLUS)) {
        const ggml_tensor * unary = cgraph->nodes[node_idx];
        const ggml_tensor * mul   = cgraph->nodes[node_idx+1];

        if (ggml_get_unary_op(unary) != unary_ops.begin()[0]) {
            return false;
        }

        if (unary->type != GGML_TYPE_F32 && unary->type != GGML_TYPE_F16) {
            return false;
        }

        if (unary->type != mul->type) {
            return false;
        }

        const ggml_tensor * other = (mul->src[0] == unary) ? mul->src[1] : mul->src[0];
        if (other->type != unary->type) {
            return false;
        }
        if (!ggml_is_contiguous_1(other) || !ggml_is_contiguous_1(unary->src[0]) || !ggml_are_same_shape(other, unary)) {
            return false;
        }

        return true;
    }

    if (ops.size() == 2 && ops.begin()[0] == GGML_OP_UNARY && ops.begin()[1] == GGML_OP_SQR
     && unary_ops.size() == 1 && unary_ops.begin()[0] == GGML_UNARY_OP_RELU) {
        const ggml_tensor * unary = cgraph->nodes[node_idx];
        const ggml_tensor * sqr   = cgraph->nodes[node_idx+1];

        if (ggml_get_unary_op(unary) != GGML_UNARY_OP_RELU) {
            return false;
        }

        if (unary->type != GGML_TYPE_F32 && unary->type != GGML_TYPE_F16) {
            return false;
        }

        if (unary->type != sqr->type) {
            return false;
        }

        if (!ggml_is_contiguous(unary->src[0])) {
            return false;
        }

        return true;
    }

    if (ops.size() == 3 && ops.begin()[0] == GGML_OP_SCALE && ops.begin()[1] == GGML_OP_UNARY && ops.begin()[2] == GGML_OP_SCALE
     && unary_ops.size() == 1 && unary_ops.begin()[0] == GGML_UNARY_OP_TANH) {
        const ggml_tensor *scale  = cgraph->nodes[node_idx];
        const ggml_tensor *tanh   = cgraph->nodes[node_idx+1];
        const ggml_tensor *scale2 = cgraph->nodes[node_idx+2];

        GGML_ASSERT(scale->src[0]->type == GGML_TYPE_F32);
        GGML_ASSERT(scale->type == GGML_TYPE_F32);

        if (ggml_get_unary_op(tanh) != GGML_UNARY_OP_TANH) {
            return false;
        }

        // Check for bias
        if (ggml_get_op_params_f32(scale, 1) != 0.0f || ggml_get_op_params_f32(scale2, 1) != 0.0f) {
            return false;
        }

        return true;
    }

    return false;
}

// try and fuse nodes and return the number of nodes to skip
static int ggml_cuda_try_fuse(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {

    static bool disable_fusion = getenv("GGML_CUDA_DISABLE_FUSION") != nullptr && std::atoi(getenv("GGML_CUDA_DISABLE_FUSION"));
    if (disable_fusion) {
        return 0;
    }

    ggml_tensor * node = cgraph->nodes[i];

    if (node->op == GGML_OP_MUL) {
        ggml_cuda_moe_weighted_reduction_match match;
        if (ggml_cuda_match_moe_weighted_reduction(cgraph, i, match)) {
            const int output_idx = i + match.node_count - 1;
            if (ggml_cuda_check_fusion_memory_ranges(cgraph, i, match.node_count, &output_idx, 1)) {
                ggml_cuda_op_moe_weighted_reduction(
                    *cuda_ctx, match.experts, match.expert_scale, match.weights, match.dst);
                return match.node_count - 1;
            }
        }
    }

    // gated_delta_net -> cpy: scatter recurrent-state snapshots into the cache
    if (node->op == GGML_OP_GATED_DELTA_NET) {
        ggml_cuda_gated_delta_net_fused_cache fused_state_cpy;
        const int nodes_to_skip = ggml_cuda_try_gdn_cache_fusion(cgraph, i, fused_state_cpy);
        if (nodes_to_skip > 0) {
#ifdef GGML_CUDA_DEBUG
            GGML_LOG_INFO("%s: fused gated_delta_net snapshot copies for %s (skipped %d nodes)\n",
                          __func__, node->name, nodes_to_skip);
#endif
            ggml_cuda_op_gated_delta_net_fused_cache(*cuda_ctx, node, fused_state_cpy);
            return nodes_to_skip;
        }
    }

    //topk-moe
    if (cgraph->nodes[i]->op == GGML_OP_UNARY || cgraph->nodes[i]->op == GGML_OP_SOFT_MAX ||
            cgraph->nodes[i]->op == GGML_OP_ARGSORT) {
        ggml_cuda_topk_moe_args args;
        const bool              can_fuse = ggml_cuda_topk_moe_fusion(cgraph, i, args);
        std::vector<ggml_op>    ops;

        if (can_fuse) {
            const ggml_tensor * logits  = node->src[0];
            ggml_tensor *       weights = nullptr;
            ggml_tensor *       ids     = nullptr;
            const ggml_tensor * bias    = nullptr;
            const ggml_tensor * clamp   = nullptr;
            const ggml_tensor * scale   = nullptr;

            if (!args.delayed_softmax) {
                int out_nodes[2];  // nodes which can't be elided

                if (args.sigmoid) {
                    ops.insert(ops.end(), { GGML_OP_UNARY });
                } else if (args.sqrt_softplus) {
                    ops.insert(ops.end(), { GGML_OP_UNARY, GGML_OP_SQRT });
                } else {
                    ops.insert(ops.end(), { GGML_OP_SOFT_MAX });
                }
                const int i_probs = i + (int) ops.size() - 1;  // last node of the gating activation

                if (args.prob_bias) {
                    bias = cgraph->nodes[i_probs + 2]->src[1];
                    ops.insert(ops.end(), { GGML_OP_RESHAPE, GGML_OP_ADD, GGML_OP_ARGSORT, GGML_OP_VIEW,
                                            GGML_OP_GET_ROWS });
                    out_nodes[0] = i_probs + 4;
                } else {
                    ops.insert(ops.end(), { GGML_OP_RESHAPE, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS });
                    out_nodes[0] = i_probs + 3;
                }
                ids = cgraph->nodes[out_nodes[0]];

                if (args.norm) {
                    ops.insert(ops.end(),
                               { GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, GGML_OP_CLAMP, GGML_OP_DIV, GGML_OP_RESHAPE });
                    clamp = cgraph->nodes[i + ops.size() - 3];
                }
                if (args.scale) {
                    ops.insert(ops.end(), { GGML_OP_SCALE });
                    scale = cgraph->nodes[i + ops.size() - 1];
                }

                weights      = cgraph->nodes[i + ops.size() - 1];
                out_nodes[1] = i + ops.size() - 1;

                if (ggml_can_fuse_subgraph(cgraph, i, ops.size(), ops.data(), out_nodes, 2) &&
                        ggml_cuda_should_use_topk_moe(node, logits, weights, ids) &&
                        ggml_cuda_check_fusion_memory_ranges(cgraph, i, ops.size(), out_nodes, 2, /*is_topk_moe=*/true)) {
                    ggml_cuda_op_topk_moe(*cuda_ctx, logits, weights, ids, clamp, scale, bias, args);
                    moe_hot_layer_stats_record_ids(ids);
                    return ops.size() - 1;
                }
            } else if (!args.norm && !args.prob_bias) {
                //special case gpt-oss, no norm, no bias.
                ops.insert(ops.end(), { GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS, GGML_OP_RESHAPE,
                                        GGML_OP_SOFT_MAX, GGML_OP_RESHAPE });
                weights                     = cgraph->nodes[i + 5];
                ids                         = cgraph->nodes[i + 1];
                const ggml_tensor * softmax = cgraph->nodes[i + 4];

                int out_nodes[2] = { i + 1, i + 5 };
                if (ggml_can_fuse_subgraph(cgraph, i, ops.size(), ops.data(), out_nodes, 2) &&
                        ggml_cuda_should_use_topk_moe(softmax, logits, weights, ids) &&
                        ggml_cuda_check_fusion_memory_ranges(cgraph, i, ops.size(), out_nodes, 2, /*is_topk_moe=*/true)) {
                    ggml_cuda_op_topk_moe(*cuda_ctx, logits, weights, ids, clamp, scale, bias, args);
                    moe_hot_layer_stats_record_ids(ids);
                    return ops.size() - 1;
                }
            }
        }
    }

    //RoPE + view + set-rows
    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_ROPE, GGML_OP_VIEW, GGML_OP_SET_ROWS }, {})) {
        ggml_tensor * rope     = cgraph->nodes[i];
        ggml_tensor * set_rows = cgraph->nodes[i + 2];

        ggml_cuda_op_rope_fused(*cuda_ctx, rope, set_rows);
        return 2;
    }

    // Snake activation: y = x + sin(a*x)^2 * inv_b
    // Naive 5-op decomposition emitted by frontends: mul -> sin -> sqr -> mul -> add
    if (ggml_can_fuse_subgraph(cgraph, i,
            { GGML_OP_MUL, GGML_OP_SIN, GGML_OP_SQR, GGML_OP_MUL, GGML_OP_ADD },
            { i + 4 })) {
        const ggml_tensor * mul0 = cgraph->nodes[i];
        const ggml_tensor * sqr  = cgraph->nodes[i + 2];
        const ggml_tensor * mul1 = cgraph->nodes[i + 3];
        ggml_tensor *       add  = cgraph->nodes[i + 4];

        // x carries the full activation shape, a is the broadcast operand
        const ggml_tensor * x = ggml_are_same_shape(mul0, mul0->src[0]) ? mul0->src[0] : mul0->src[1];
        const ggml_tensor * a = (x == mul0->src[0]) ? mul0->src[1] : mul0->src[0];

        // mul1 reads sqr and inv_b in either operand order
        const ggml_tensor * inv_b = (mul1->src[0] == sqr) ? mul1->src[1] : mul1->src[0];

        // closure check: the trailing add must read the same x as the leading mul
        const ggml_tensor * x_in_add = (add->src[0] == mul1) ? add->src[1] : add->src[0];

        // Kernel iterates over total = T * C, so x and add must be 2D and
        // a / inv_b must collapse to [1, C, 1, 1]. Higher dims are not handled.
        const bool dim_ok   = (x->ne[2]   == 1 && x->ne[3]   == 1) &&
                              (add->ne[2] == 1 && add->ne[3] == 1) &&
                              (a->ne[2]   == 1 && a->ne[3]   == 1);
        const bool shape_ok = ggml_are_same_shape(a, inv_b) && a->ne[0] == 1 && a->ne[1] == x->ne[1];

        // x is in the supported whitelist and every chain intermediate shares
        // x's type. launch_snake reads a and inv_b as const float *, so they
        // stay F32.
        const ggml_tensor * sin1 = cgraph->nodes[i + 1];
        const bool types_ok = (x->type == GGML_TYPE_F32 || x->type == GGML_TYPE_F16 || x->type == GGML_TYPE_BF16) &&
                              (a->type    == GGML_TYPE_F32) && (inv_b->type == GGML_TYPE_F32) &&
                              (mul0->type == x->type) && (sin1->type  == x->type) &&
                              (sqr->type  == x->type) && (mul1->type  == x->type) &&
                              (add->type  == x->type);

        // kernel reads x[idx] and a[c] / inv_b[c] linearly, so every operand is contiguous
        const bool contig_ok = ggml_is_contiguous(x) && ggml_is_contiguous(add) &&
                               ggml_is_contiguous(a) && ggml_is_contiguous(inv_b);

        if (types_ok && shape_ok && dim_ok && contig_ok && x_in_add == x) {
            ggml_cuda_op_snake_fused(*cuda_ctx, x, a, inv_b, add);
            return 4;
        }
    }

    // multi-(add or mul)
    if (node->op == GGML_OP_ADD || node->op == GGML_OP_MUL) {
        int     n_fuse = 0;
        ggml_op ops[8];
        std::fill(ops, ops + 8, node->op);

        for (; n_fuse <= 6; ++n_fuse) {
            if (!ggml_can_fuse(cgraph, i + n_fuse, ops + n_fuse, 2)) {
                break;
            }
            if (cgraph->nodes[i + n_fuse] != cgraph->nodes[i + n_fuse + 1]->src[0]) {
                break;
            }
            if (!ggml_are_same_layout(cgraph->nodes[i + n_fuse]->src[1], cgraph->nodes[i + n_fuse + 1]->src[1])) {
                break;
            }
        }

        n_fuse++;

        if (n_fuse > 1) {
            ggml_tensor fused_node;
            memcpy(&fused_node, node, sizeof(ggml_tensor));
            for (int j = 0; j < n_fuse - 1; ++j) {
                fused_node.src[j + 2] = cgraph->nodes[i + j + 1]->src[1];
            }
            fused_node.data = cgraph->nodes[i + n_fuse - 1]->data;
            if (node->op == GGML_OP_ADD) {
                ggml_cuda_op_fused_add(*cuda_ctx, &fused_node, n_fuse);
            } else {
                ggml_cuda_op_fused_mul(*cuda_ctx, &fused_node, n_fuse);
            }
            return n_fuse - 1;
        }
    }

    bool fused_mul_mat_vec = false;
    int  fused_node_count  = 0;

    auto get_mul_mat_scale = [](const ggml_tensor * scale_node, const ggml_tensor * mm_node) -> const ggml_tensor * {
        const bool scale_lhs_mm = scale_node->src[0] == mm_node;
        const bool scale_rhs_mm = scale_node->src[1] == mm_node;
        if (!scale_lhs_mm && !scale_rhs_mm) {
            return nullptr;
        }

        const ggml_tensor * scale = scale_lhs_mm ? scale_node->src[1] : scale_node->src[0];
        if (mm_node->src[0]->type != GGML_TYPE_NVFP4 || scale_node->type != GGML_TYPE_F32 ||
                scale->type != GGML_TYPE_F32 || !ggml_is_contiguous(scale) || ggml_nelements(scale) != 1 ||
                !ggml_are_same_shape(scale_node, mm_node)) {
            return nullptr;
        }

        return scale;
    };

    auto get_mul_mat_id_scale = [](const ggml_tensor * reshape, const ggml_tensor * repeat, const ggml_tensor * getrows,
            const ggml_tensor * scale_node, const ggml_tensor * mm_node) -> const ggml_tensor * {
        if (repeat->src[0] != reshape || getrows->src[0] != repeat || getrows->src[1] != mm_node->src[2]) {
            return nullptr;
        }
        if (!((scale_node->src[0] == mm_node && scale_node->src[1] == getrows) ||
                (scale_node->src[0] == getrows && scale_node->src[1] == mm_node))) {
            return nullptr;
        }

        const ggml_tensor * scale = reshape->src[0];
        if (mm_node->src[0]->type != GGML_TYPE_NVFP4 || scale_node->type != GGML_TYPE_F32 ||
                scale->type != GGML_TYPE_F32 || !ggml_is_contiguous(scale) || ggml_nelements(scale) != mm_node->src[0]->ne[2] ||
                !ggml_are_same_shape(scale_node, mm_node)) {
            return nullptr;
        }

        return scale;
    };

    auto get_bias_tensor = [](const ggml_tensor * bias_node, const ggml_tensor * mul_node, ggml_op op_bias) -> const ggml_tensor * {
        if (op_bias == GGML_OP_ADD) {
            if (bias_node->src[0] == mul_node) {
                return bias_node->src[1];
            }
            if (bias_node->src[1] == mul_node) {
                return bias_node->src[0];
            }
            return nullptr;
        }
        GGML_ASSERT(op_bias == GGML_OP_ADD_ID);
        GGML_ASSERT(bias_node->src[0] == mul_node);
        return bias_node->src[1];
    };

    // gate + glu + up, with optional scale/bias on both lanes.
    for (ggml_op op : { GGML_OP_MUL_MAT, GGML_OP_MUL_MAT_ID }) {
        const ggml_op bias_op = op == GGML_OP_MUL_MAT ? GGML_OP_ADD : GGML_OP_ADD_ID;

        if (op == GGML_OP_MUL_MAT) {
            for (const bool with_bias : { false, true }) {
                const int gate_idx       = i;
                const int gate_scale_idx = i + 1;
                const int gate_bias_idx  = with_bias ? i + 2 : -1;
                const int up_idx         = with_bias ? i + 3 : i + 2;
                const int up_scale_idx   = up_idx + 1;
                const int up_bias_idx    = with_bias ? up_idx + 2 : -1;
                const int glu_idx        = with_bias ? up_idx + 3 : up_idx + 2;

                const int out_nodes[] = { glu_idx };
                ggml_op ops[7];
                if (with_bias) {
                    ops[0] = op;
                    ops[1] = GGML_OP_MUL;
                    ops[2] = bias_op;
                    ops[3] = op;
                    ops[4] = GGML_OP_MUL;
                    ops[5] = bias_op;
                    ops[6] = GGML_OP_GLU;
                } else {
                    ops[0] = op;
                    ops[1] = GGML_OP_MUL;
                    ops[2] = op;
                    ops[3] = GGML_OP_MUL;
                    ops[4] = GGML_OP_GLU;
                }
                const int n_ops = with_bias ? 7 : 5;

                if (!ggml_can_fuse_subgraph(cgraph, i, n_ops, ops, out_nodes, 1) ||
                        !ggml_cuda_check_fusion_memory_ranges(cgraph, i, n_ops, out_nodes, 1)) {
                    continue;
                }

                ggml_tensor * gate_n       = cgraph->nodes[gate_idx];
                ggml_tensor * gate_scale_n = cgraph->nodes[gate_scale_idx];
                ggml_tensor * gate_out_n   = with_bias ? cgraph->nodes[gate_bias_idx] : gate_scale_n;
                ggml_tensor * up_n         = cgraph->nodes[up_idx];
                ggml_tensor * up_scale_n   = cgraph->nodes[up_scale_idx];
                ggml_tensor * up_out_n     = with_bias ? cgraph->nodes[up_bias_idx] : up_scale_n;
                const ggml_tensor * glu = cgraph->nodes[glu_idx];

                if (!ggml_cuda_should_fuse_mul_mat(up_n, gate_n, glu,
                        with_bias ? up_out_n : nullptr, with_bias ? gate_out_n : nullptr, up_scale_n, gate_scale_n)) {
                    continue;
                }

                const ggml_tensor * gate_scale = get_mul_mat_scale(gate_scale_n, gate_n);
                const ggml_tensor * up_scale   = get_mul_mat_scale(up_scale_n, up_n);
                if (!gate_scale || !up_scale) {
                    continue;
                }

                const ggml_tensor * up_bias   = with_bias ? get_bias_tensor(up_out_n, up_scale_n, bias_op) : nullptr;
                const ggml_tensor * gate_bias = with_bias ? get_bias_tensor(gate_out_n, gate_scale_n, bias_op) : nullptr;
                if (with_bias && (!ggml_are_same_shape(gate_out_n->src[0], gate_out_n->src[1]) ||
                        !ggml_are_same_shape(up_out_n->src[0], up_out_n->src[1]))) {
                    continue;
                }

                const ggml_tensor * src0 = up_n->src[0];
                const ggml_tensor * src1 = up_n->src[1];
                const ggml_tensor * ids  = up_n->src[2];

                ggml_cuda_mm_fusion_args_host fusion_data{};
                fusion_data.gate       = gate_n->src[0];
                fusion_data.x_bias     = up_bias;
                fusion_data.gate_bias  = gate_bias;
                fusion_data.x_scale    = up_scale;
                fusion_data.gate_scale = gate_scale;
                fusion_data.glu_op     = ggml_get_glu_op(glu);
                fusion_data.glu_limit  = ggml_get_op_params_f32(glu, 3);

                if (ggml_cuda_should_fuse_mul_mat_vec_q(up_n)) {
                    ggml_cuda_mul_mat_vec_q(*cuda_ctx, src0, src1, ids, cgraph->nodes[glu_idx], &fusion_data);
                    fused_mul_mat_vec = true;
                    fused_node_count  = n_ops;
                    break;
                }
            }

            if (fused_mul_mat_vec) {
                break;
            }
        } else {
            for (const bool with_bias : { false, true }) {
                const int gate_idx       = i;
                const int gate_scale_idx = i + 4;
                const int gate_bias_idx  = with_bias ? i + 5 : -1;
                const int up_idx         = with_bias ? i + 6 : i + 5;
                const int up_scale_idx   = up_idx + 4;
                const int up_bias_idx    = with_bias ? up_idx + 5 : -1;
                const int glu_idx        = with_bias ? up_idx + 6 : up_idx + 5;

                const int out_nodes[] = { glu_idx };
                ggml_op ops[13];
                if (with_bias) {
                    ops[0]  = op;
                    ops[1]  = GGML_OP_RESHAPE;
                    ops[2]  = GGML_OP_REPEAT;
                    ops[3]  = GGML_OP_GET_ROWS;
                    ops[4]  = GGML_OP_MUL;
                    ops[5]  = bias_op;
                    ops[6]  = op;
                    ops[7]  = GGML_OP_RESHAPE;
                    ops[8]  = GGML_OP_REPEAT;
                    ops[9]  = GGML_OP_GET_ROWS;
                    ops[10] = GGML_OP_MUL;
                    ops[11] = bias_op;
                    ops[12] = GGML_OP_GLU;
                } else {
                    ops[0]  = op;
                    ops[1]  = GGML_OP_RESHAPE;
                    ops[2]  = GGML_OP_REPEAT;
                    ops[3]  = GGML_OP_GET_ROWS;
                    ops[4]  = GGML_OP_MUL;
                    ops[5]  = op;
                    ops[6]  = GGML_OP_RESHAPE;
                    ops[7]  = GGML_OP_REPEAT;
                    ops[8]  = GGML_OP_GET_ROWS;
                    ops[9]  = GGML_OP_MUL;
                    ops[10] = GGML_OP_GLU;
                }
                const int n_ops = with_bias ? 13 : 11;

                if (!ggml_can_fuse_subgraph(cgraph, i, n_ops, ops, out_nodes, 1) ||
                        !ggml_cuda_check_fusion_memory_ranges(cgraph, i, n_ops, out_nodes, 1)) {
                    continue;
                }

                ggml_tensor * gate_n       = cgraph->nodes[gate_idx];
                ggml_tensor * gate_scale_n = cgraph->nodes[gate_scale_idx];
                ggml_tensor * gate_out_n   = with_bias ? cgraph->nodes[gate_bias_idx] : gate_scale_n;
                ggml_tensor * up_n         = cgraph->nodes[up_idx];
                ggml_tensor * up_scale_n   = cgraph->nodes[up_scale_idx];
                ggml_tensor * up_out_n     = with_bias ? cgraph->nodes[up_bias_idx] : up_scale_n;
                const ggml_tensor * glu = cgraph->nodes[glu_idx];

                if (!ggml_cuda_should_fuse_mul_mat(up_n, gate_n, glu,
                        with_bias ? up_out_n : nullptr, with_bias ? gate_out_n : nullptr, up_scale_n, gate_scale_n)) {
                    continue;
                }

                const ggml_tensor * gate_scale = get_mul_mat_id_scale(cgraph->nodes[gate_idx + 1], cgraph->nodes[gate_idx + 2],
                        cgraph->nodes[gate_idx + 3], gate_scale_n, gate_n);
                const ggml_tensor * up_scale = get_mul_mat_id_scale(cgraph->nodes[up_idx + 1], cgraph->nodes[up_idx + 2],
                        cgraph->nodes[up_idx + 3], up_scale_n, up_n);
                if (!gate_scale || !up_scale) {
                    continue;
                }

                const ggml_tensor * up_bias   = with_bias ? get_bias_tensor(up_out_n, up_scale_n, bias_op) : nullptr;
                const ggml_tensor * gate_bias = with_bias ? get_bias_tensor(gate_out_n, gate_scale_n, bias_op) : nullptr;

                const ggml_tensor * src0 = up_n->src[0];
                const ggml_tensor * src1 = up_n->src[1];
                const ggml_tensor * ids  = up_n->src[2];

                ggml_cuda_mm_fusion_args_host fusion_data{};
                fusion_data.gate       = gate_n->src[0];
                fusion_data.x_bias     = up_bias;
                fusion_data.gate_bias  = gate_bias;
                fusion_data.x_scale    = up_scale;
                fusion_data.gate_scale = gate_scale;
                fusion_data.glu_op     = ggml_get_glu_op(glu);
                fusion_data.glu_limit  = ggml_get_op_params_f32(glu, 3);

                if (ggml_cuda_should_fuse_mul_mat_vec_q(up_n)) {
                    ggml_cuda_mul_mat_vec_q(*cuda_ctx, src0, src1, ids, cgraph->nodes[glu_idx], &fusion_data);
                    fused_mul_mat_vec = true;
                    fused_node_count  = n_ops;
                    break;
                }
            }

            if (fused_mul_mat_vec) {
                break;
            }
        }

        if (ggml_cuda_can_fuse(cgraph, i, { op, bias_op, op, bias_op, GGML_OP_GLU }, {})) {
            ggml_tensor * glu         = cgraph->nodes[i + 4];
            ggml_tensor * gate_bias_n = glu->src[0];
            ggml_tensor * up_bias_n   = glu->src[1];

            //we don't assume the order for {gate, up}. Instead infer it from the bias tensor
            ggml_tensor * gate_n = nullptr;
            ggml_tensor * up_n   = nullptr;

            if (gate_bias_n->src[0] == cgraph->nodes[i] || gate_bias_n->src[1] == cgraph->nodes[i]) {
                gate_n = cgraph->nodes[i];
                up_n   = cgraph->nodes[i + 2];
            } else if (gate_bias_n->src[0] == cgraph->nodes[i + 2] || gate_bias_n->src[1] == cgraph->nodes[i + 2]) {
                gate_n = cgraph->nodes[i + 2];
                up_n   = cgraph->nodes[i];
            } else {
                continue;
            }

            const ggml_tensor * up_bias_tensor   = get_bias_tensor(up_bias_n, up_n, bias_op);
            const ggml_tensor * gate_bias_tensor = get_bias_tensor(gate_bias_n, gate_n, bias_op);

            if (!up_bias_tensor || !gate_bias_tensor) {
                continue;
            }

            // we don't support repeating adds
            if (bias_op == GGML_OP_ADD && (!ggml_are_same_shape(gate_bias_n->src[0], gate_bias_n->src[1]) ||
                                           !ggml_are_same_shape(up_bias_n->src[0], up_bias_n->src[1]))) {
                continue;
            }

            const ggml_tensor * src0 = up_n->src[0];
            const ggml_tensor * src1 = up_n->src[1];
            const ggml_tensor * ids  = up_n->src[2];

            if (ggml_cuda_should_fuse_mul_mat_vec_f(up_n)) {
                ggml_cuda_mm_fusion_args_host fusion_data{};
                fusion_data.gate      = gate_n->src[0];
                fusion_data.x_bias    = up_bias_tensor;
                fusion_data.gate_bias = gate_bias_tensor;
                fusion_data.glu_op    = ggml_get_glu_op(glu);
                fusion_data.glu_limit = ggml_get_op_params_f32(glu, 3);

                ggml_cuda_mul_mat_vec_f(*cuda_ctx, src0, src1, ids, glu, &fusion_data);
                fused_mul_mat_vec = true;
                fused_node_count  = 5;
                break;
            }

            if (ggml_cuda_should_fuse_mul_mat_vec_q(up_n)) {
                ggml_cuda_mm_fusion_args_host fusion_data{};
                fusion_data.gate      = gate_n->src[0];
                fusion_data.x_bias    = up_bias_tensor;
                fusion_data.gate_bias = gate_bias_tensor;
                fusion_data.glu_op    = ggml_get_glu_op(glu);
                fusion_data.glu_limit = ggml_get_op_params_f32(glu, 3);

                ggml_cuda_mul_mat_vec_q(*cuda_ctx, src0, src1, ids, glu, &fusion_data);
                fused_mul_mat_vec = true;
                fused_node_count  = 5;
                break;
            }
        } else if (ggml_cuda_can_fuse(cgraph, i, { op, op, GGML_OP_GLU }, {})) {
            ggml_tensor * glu  = cgraph->nodes[i + 2];
            ggml_tensor * gate = glu->src[0];
            ggml_tensor * up   = glu->src[1];

            bool ok = (gate == cgraph->nodes[i] && up == cgraph->nodes[i + 1]) ||
                      (gate == cgraph->nodes[i + 1] && up == cgraph->nodes[i]);

            if (!ok) {
                continue;
            }

            const ggml_tensor * src0 = up->src[0];
            const ggml_tensor * src1 = up->src[1];
            const ggml_tensor * ids  = up->src[2];

            if (ggml_cuda_should_fuse_mul_mat_vec_f(up)) {
                ggml_cuda_mm_fusion_args_host fusion_data{};
                fusion_data.gate      = gate->src[0];
                fusion_data.glu_op    = ggml_get_glu_op(glu);
                fusion_data.glu_limit = ggml_get_op_params_f32(glu, 3);

                ggml_cuda_mul_mat_vec_f(*cuda_ctx, src0, src1, ids, glu, &fusion_data);
                fused_mul_mat_vec = true;
                fused_node_count  = 3;
                break;
            }

            if (ggml_cuda_should_fuse_mul_mat_vec_q(up)) {
                ggml_cuda_mm_fusion_args_host fusion_data{};
                fusion_data.gate      = gate->src[0];
                fusion_data.glu_op    = ggml_get_glu_op(glu);
                fusion_data.glu_limit = ggml_get_op_params_f32(glu, 3);

                ggml_cuda_mul_mat_vec_q(*cuda_ctx, src0, src1, ids, glu, &fusion_data);
                fused_mul_mat_vec = true;
                fused_node_count  = 3;
                break;
            }
        }
    }

    if (fused_mul_mat_vec) {
        return fused_node_count - 1;
    }

    fused_mul_mat_vec = false;
    fused_node_count  = 0;

    // mul_mat + scale + optional bias
    for (ggml_op op : { GGML_OP_MUL_MAT, GGML_OP_MUL_MAT_ID }) {
        const ggml_op bias_op = op == GGML_OP_MUL_MAT ? GGML_OP_ADD : GGML_OP_ADD_ID;

        for (const bool with_bias : { false, true }) {
            const int n_ops = op == GGML_OP_MUL_MAT ? (with_bias ? 3 : 2) : (with_bias ? 6 : 5);
            const int out_nodes[] = { i + n_ops - 1 };
            ggml_op ops[6];
            if (op == GGML_OP_MUL_MAT) {
                if (with_bias) {
                    ops[0] = op;
                    ops[1] = GGML_OP_MUL;
                    ops[2] = bias_op;
                } else {
                    ops[0] = op;
                    ops[1] = GGML_OP_MUL;
                }
            } else {
                if (with_bias) {
                    ops[0] = op;
                    ops[1] = GGML_OP_RESHAPE;
                    ops[2] = GGML_OP_REPEAT;
                    ops[3] = GGML_OP_GET_ROWS;
                    ops[4] = GGML_OP_MUL;
                    ops[5] = bias_op;
                } else {
                    ops[0] = op;
                    ops[1] = GGML_OP_RESHAPE;
                    ops[2] = GGML_OP_REPEAT;
                    ops[3] = GGML_OP_GET_ROWS;
                    ops[4] = GGML_OP_MUL;
                }
            }

            if (!ggml_can_fuse_subgraph(cgraph, i, n_ops, ops, out_nodes, 1) ||
                    !ggml_cuda_check_fusion_memory_ranges(cgraph, i, n_ops, out_nodes, 1)) {
                continue;
            }

            ggml_tensor * mm_node    = cgraph->nodes[i];
            ggml_tensor * scale_node = op == GGML_OP_MUL_MAT ? cgraph->nodes[i + 1] : cgraph->nodes[i + 4];
            ggml_tensor * out_node   = with_bias ? cgraph->nodes[i + n_ops - 1] : scale_node;

            const ggml_tensor * scale = nullptr;
            if (op == GGML_OP_MUL_MAT) {
                scale = get_mul_mat_scale(scale_node, mm_node);
            } else {
                scale = get_mul_mat_id_scale(cgraph->nodes[i + 1], cgraph->nodes[i + 2], cgraph->nodes[i + 3], scale_node, mm_node);
            }
            if (!scale) {
                continue;
            }

            const ggml_tensor * bias = with_bias ? get_bias_tensor(out_node, scale_node, bias_op) : nullptr;
            if (with_bias && !bias) {
                continue;
            }
            if (with_bias && bias_op == GGML_OP_ADD && !ggml_are_same_shape(out_node->src[0], out_node->src[1])) {
                continue;
            }
            if (with_bias && bias_op == GGML_OP_ADD_ID && out_node->src[2] != mm_node->src[2]) {
                continue;
            }

            const ggml_tensor * src0 = mm_node->src[0];
            const ggml_tensor * src1 = mm_node->src[1];
            const ggml_tensor * ids  = mm_node->src[2];

            ggml_cuda_mm_fusion_args_host fusion_data{};
            fusion_data.x_bias  = bias;
            fusion_data.x_scale = scale;

            if (ggml_cuda_should_fuse_mul_mat_vec_q(mm_node)) {
                ggml_cuda_mul_mat_vec_q(*cuda_ctx, src0, src1, ids, out_node, &fusion_data);
                fused_mul_mat_vec = true;
                fused_node_count  = n_ops;
                break;
            }
        }
        if (fused_mul_mat_vec) {
            break;
        }
    }

    if (fused_mul_mat_vec) {
        return fused_node_count - 1;
    }

    // mul_mat + add
    for (ggml_op op : { GGML_OP_MUL_MAT, GGML_OP_MUL_MAT_ID }) {
        const ggml_op bias_op = op == GGML_OP_MUL_MAT ? GGML_OP_ADD : GGML_OP_ADD_ID;

        if (!ggml_can_fuse(cgraph, i, { op, bias_op })) {
            continue;
        }

        ggml_tensor * mm_node   = cgraph->nodes[i];
        ggml_tensor * bias_node = cgraph->nodes[i + 1];

        ggml_tensor * bias_tensor = nullptr;
        if (bias_op == GGML_OP_ADD) {
            if (bias_node->src[0] == mm_node) {
                bias_tensor = bias_node->src[1];
            } else if (bias_node->src[1] == mm_node) {
                bias_tensor = bias_node->src[0];
            } else {
                continue;
            }
        } else {
            if (bias_node->src[0] != mm_node) {
                continue;
            }
            bias_tensor = bias_node->src[1];
        }

        const ggml_tensor * src0 = mm_node->src[0];
        const ggml_tensor * src1 = mm_node->src[1];
        const ggml_tensor * ids  = mm_node->src[2];

        if (bias_op == GGML_OP_ADD_ID && bias_node->src[2] != ids) {
            continue;
        }

        if (bias_op == GGML_OP_ADD && !ggml_are_same_shape(bias_node->src[0], bias_node->src[1])) {
            continue;
        }

        ggml_cuda_mm_fusion_args_host fusion_data{};
        fusion_data.x_bias = bias_tensor;

        if (ggml_cuda_should_fuse_mul_mat_vec_f(mm_node)) {
            ggml_cuda_mul_mat_vec_f(*cuda_ctx, src0, src1, ids, bias_node, &fusion_data);
            fused_mul_mat_vec = true;
            fused_node_count  = 2;
            break;
        }

        if (ggml_cuda_should_fuse_mul_mat_vec_q(mm_node)) {
            ggml_cuda_mul_mat_vec_q(*cuda_ctx, src0, src1, ids, bias_node, &fusion_data);
            fused_mul_mat_vec = true;
            fused_node_count  = 2;
            break;
        }
    }

    if (fused_mul_mat_vec) {
        return fused_node_count - 1;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ROPE, GGML_OP_VIEW, GGML_OP_SET_ROWS }, {})) {
        ggml_cuda_op_rms_norm_mul_rope_fused(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2], cgraph->nodes[i + 4]);
        return 4;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ROPE }, {})) {
        ggml_cuda_op_rms_norm_mul_rope_fused(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2], nullptr);
        return 2;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ADD }, {})) {
        ggml_cuda_op_rms_norm_fused_add(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2]);
        return 2;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_MUL }, {})) {
        ggml_cuda_op_rms_norm_fused(*cuda_ctx, node, cgraph->nodes[i + 1]);
        return 1;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_SSM_CONV, GGML_OP_ADD, GGML_OP_UNARY }, { GGML_UNARY_OP_SILU })) {
        ggml_cuda_op_ssm_conv(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2]);
        return 2;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_SSM_CONV, GGML_OP_UNARY }, { GGML_UNARY_OP_SILU })) {
        ggml_cuda_op_ssm_conv(*cuda_ctx, node, /*bias_add_node=*/ nullptr, cgraph->nodes[i + 1]);
        return 1;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_UNARY, GGML_OP_MUL }, { GGML_UNARY_OP_SILU }) ||
        ggml_cuda_can_fuse(cgraph, i, { GGML_OP_UNARY, GGML_OP_MUL }, { GGML_UNARY_OP_SIGMOID }) ||
        ggml_cuda_can_fuse(cgraph, i, { GGML_OP_UNARY, GGML_OP_MUL }, { GGML_UNARY_OP_SOFTPLUS })) {
        ggml_cuda_op_unary_mul(*cuda_ctx, node, cgraph->nodes[i + 1]);
        return 1;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_UNARY, GGML_OP_SQR }, { GGML_UNARY_OP_RELU })) {
        ggml_cuda_op_relu_sqr(*cuda_ctx, node, cgraph->nodes[i + 1]);
        return 1;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE }, { GGML_UNARY_OP_TANH })) {
        ggml_cuda_op_softcap(*cuda_ctx, cgraph->nodes[i + 2], node);
        return 2;
    }

    return 0;
}

static void ggml_cuda_graph_evaluate_and_capture(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, const bool use_cuda_graph, const bool cuda_graph_update_required, const void * graph_key) {
    bool graph_evaluated_or_captured = false;

    // flag used to determine whether it is an integrated_gpu
    const bool integrated            = ggml_cuda_info().devices[cuda_ctx->device].integrated;

    ggml_cuda_stream_context & stream_ctx = cuda_ctx->stream_context();
    bool                         is_concurrent_event_active = false;
    ggml_cuda_concurrent_event * concurrent_event           = nullptr;
    bool                         should_launch_concurrent_events = false;

    const auto try_launch_concurrent_event = [&](const ggml_tensor * node) {
        if (stream_ctx.concurrent_events.find(node) != stream_ctx.concurrent_events.end()) {
            concurrent_event = &stream_ctx.concurrent_events[node];

            is_concurrent_event_active = true;

            GGML_LOG_DEBUG("Launching %d streams at %s\n", concurrent_event->n_streams, node->name);

            cudaStream_t main_stream = cuda_ctx->stream();  // this should be stream 0
            GGML_ASSERT(cuda_ctx->curr_stream_no == 0);
            CUDA_CHECK(cudaEventRecord(concurrent_event->fork_event, main_stream));

            for (int i = 1; i <= concurrent_event->n_streams; ++i) {
                cudaStream_t stream = cuda_ctx->stream(cuda_ctx->device, i);
                CUDA_CHECK(cudaStreamWaitEvent(stream, concurrent_event->fork_event));
            }
        }
    };

    while (!graph_evaluated_or_captured) {
        // Only perform the graph execution if CUDA graphs are not enabled, or we are capturing the graph.
        // With the use of CUDA graphs, the execution will be performed by the graph launch.
        if (!use_cuda_graph || cuda_graph_update_required) {
            [[maybe_unused]] int prev_i = 0;

            if (stream_ctx.concurrent_events.size() > 0) {
                should_launch_concurrent_events = true;
                for (const auto & [tensor, event] : stream_ctx.concurrent_events) {
                    should_launch_concurrent_events = should_launch_concurrent_events && event.is_valid();
                }
            }

            if (should_launch_concurrent_events) {
                // Restore original node order within each concurrent region to enable fusion within streams

                std::unordered_map<const ggml_tensor *, int> node_to_idx;
                node_to_idx.reserve(cgraph->n_nodes);
                for (int i = 0; i < cgraph->n_nodes; ++i) {
                    node_to_idx[cgraph->nodes[i]] = i;
                }

                for (auto & [fork_node, event] : stream_ctx.concurrent_events) {
                    // Find positions of all nodes from this event in the current graph
                    std::vector<int> positions;
                    positions.reserve(event.original_order.size());

                    bool all_found = true;
                    for (const ggml_tensor * orig_node : event.original_order) {
                        auto it = node_to_idx.find(orig_node);
                        if (it != node_to_idx.end()) {
                            positions.push_back(it->second);
                        } else {
                            all_found = false;
                            break;
                        }
                    }

                    if (!all_found || positions.size() != event.original_order.size()) {
                        continue;
                    }

                    // Sort positions to get contiguous range
                    std::vector<int> sorted_positions = positions;
                    std::sort(sorted_positions.begin(), sorted_positions.end());

                    bool is_contiguous = true;
                    for (size_t i = 1; i < sorted_positions.size(); ++i) {
                        if (sorted_positions[i] != sorted_positions[i-1] + 1) {
                            is_contiguous = false;
                            break;
                        }
                    }

                    if (!is_contiguous) {
                        continue;
                    }

                    // Restore original order at the sorted positions
                    int start_pos = sorted_positions[0];
                    for (size_t i = 0; i < event.original_order.size(); ++i) {
                        cgraph->nodes[start_pos + i] = const_cast<ggml_tensor *>(event.original_order[i]);
                    }
                }
            } else {
                stream_ctx.concurrent_events.clear();
            }

            for (int i = 0; i < cgraph->n_nodes; i++) {
                ggml_tensor * node = cgraph->nodes[i];
                if (is_concurrent_event_active) {
                    GGML_ASSERT(concurrent_event);

                    if (node == concurrent_event->join_node) {
                        cuda_ctx->curr_stream_no = 0;
                        for (int i = 1; i <= concurrent_event->n_streams; ++i) {
                            // Wait on join events of forked streams in the main stream
                            CUDA_CHECK(cudaEventRecord(concurrent_event->join_events[i - 1],
                                                       cuda_ctx->stream(cuda_ctx->device, i)));
                            CUDA_CHECK(cudaStreamWaitEvent(cuda_ctx->stream(), concurrent_event->join_events[i - 1]));
                        }

                        is_concurrent_event_active = false;
                        concurrent_event           = nullptr;
                    } else {
                        GGML_ASSERT (concurrent_event->stream_mapping.find(node) != concurrent_event->stream_mapping.end());
                        cuda_ctx->curr_stream_no = concurrent_event->stream_mapping[node];
                        GGML_LOG_DEBUG("Setting stream no to %d for node %s\n", cuda_ctx->curr_stream_no, node->name);
                    }
                } else if (i - prev_i > 1) {
                    //the previous node was fused
                    const ggml_tensor * prev_node = cgraph->nodes[i - 1];
                    try_launch_concurrent_event(prev_node);

                    if (is_concurrent_event_active) {
                        cuda_ctx->curr_stream_no = concurrent_event->stream_mapping[node];
                        GGML_LOG_DEBUG("Setting stream no to %d for node %s\n", cuda_ctx->curr_stream_no, node->name);
                    }
                }

                prev_i = i;

                if (ggml_cuda_is_view_or_noop(node)) {
                    continue;
                }

                if ((node->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
                    continue;
                }

                int nodes_to_skip = ggml_cuda_try_fuse(cuda_ctx, cgraph, i);

                if (nodes_to_skip != 0) {
#ifdef GGML_CUDA_DEBUG
                    const int last_fused = i + nodes_to_skip;
                    GGML_LOG_INFO("nodes_fused: %d, first: %s (%s), last: %s (%s)\n",
                            nodes_to_skip + 1, ggml_op_name(node->op), node->name,
                            ggml_op_name(cgraph->nodes[last_fused]->op), cgraph->nodes[last_fused]->name);
#endif
                    i += nodes_to_skip;
                    continue;
                }
#ifndef NDEBUG
                // On integrated GPUs (APUs, e.g. RDNA3.5) the scheduler may place a
                // node's output on the host-visible buffer, which the compute path
                // handles. Allow that here, mirroring the src-tensor check below.
                assert(node->buffer->buft == ggml_backend_cuda_buffer_type(cuda_ctx->device) ||
                       (integrated && ggml_backend_buft_is_cuda_host(node->buffer->buft)));
                for (int j = 0; j < GGML_MAX_SRC; j++) {
                    if (node->src[j] != nullptr) {
                        assert(node->src[j]->buffer);
                        assert(node->src[j]->buffer->buft == ggml_backend_cuda_buffer_type(cuda_ctx->device) ||
                               (integrated && ggml_backend_buft_is_cuda_host(node->src[j]->buffer->buft)));
                    }
                }
#else
                GGML_UNUSED(integrated);
#endif  // NDEBUG

                bool ok = ggml_cuda_compute_forward(*cuda_ctx, node);
                if (!ok) {
                    GGML_LOG_ERROR("%s: op not supported %s (%s)\n", __func__, node->name, ggml_op_name(node->op));
                }
                GGML_ASSERT(ok);

                if (!is_concurrent_event_active) {
                    try_launch_concurrent_event(node);
               }
            }
        }

#ifdef USE_CUDA_GRAPH
        ggml_cuda_graph * graph = cuda_ctx->cuda_graph(graph_key);
        if (use_cuda_graph && cuda_graph_update_required) { // End CUDA graph capture
            if (graph->graph != nullptr) {
                CUDA_CHECK(cudaGraphDestroy(graph->graph));
                graph->graph = nullptr;
            }

            CUDA_CHECK(cudaStreamEndCapture(cuda_ctx->stream(), &graph->graph));
            graph_evaluated_or_captured = true; // CUDA graph has been captured

            std::lock_guard<std::mutex> lock(ggml_cuda_lock);
            if (ggml_cuda_lock_counter.fetch_sub(1, std::memory_order_relaxed) == 1) {
                ggml_cuda_lock_cv.notify_all();
            }
        } else {
            graph_evaluated_or_captured = true; // ggml graph has been directly evaluated
        }
    }

    if (use_cuda_graph) {
        ggml_cuda_graph * graph = cuda_ctx->cuda_graph(graph_key);
        if (graph->instance == nullptr) { // Create executable graph from captured graph.
            CUDA_CHECK(cudaGraphInstantiate(&graph->instance, graph->graph, NULL, NULL, 0));
        }
        if (cuda_graph_update_required) { // Update graph executable
            ggml_cuda_graph_update_executable(cuda_ctx, graph_key);
        }
        // Launch graph
        CUDA_CHECK(cudaGraphLaunch(graph->instance, cuda_ctx->stream()));
#else
        GGML_UNUSED(graph_key);
        graph_evaluated_or_captured = true;
#endif  // USE_CUDA_GRAPH
    }
}

#ifdef USE_CUDA_GRAPH
static bool ggml_cuda_graph_set_enabled(ggml_backend_cuda_context * cuda_ctx, const void * graph_key) {
    ggml_cuda_graph * graph = cuda_ctx->cuda_graph(graph_key);

    if (graph->graph == nullptr) {
        if (ggml_cuda_info().devices[cuda_ctx->device].cc < GGML_CUDA_CC_VOLTA) {
            if (!graph->disable_due_to_gpu_arch) {
                GGML_LOG_DEBUG("%s: disabling CUDA graphs due to GPU architecture\n", __func__);
            }
            graph->disable_due_to_gpu_arch = true;
        }
    }

    return graph->is_enabled();
}
#endif // USE_CUDA_GRAPH

static enum ggml_status ggml_backend_cuda_graph_compute(ggml_backend_t backend, ggml_cgraph * cgraph) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;

    ggml_cuda_set_device(cuda_ctx->device);
    ggml_cuda_hotexpert_prepare_graph(*cuda_ctx, cgraph);
    ggml_cuda_hotexpert_descriptor_probe(cgraph);
    ggml_cuda_hotexpert_runtime_prepare_graph(*cuda_ctx, cgraph);
    ggml_cuda_hotexpert_runtime_maybe_invalidate_graph(*cuda_ctx, cgraph);

    bool use_cuda_graph             = false;
    bool cuda_graph_update_required = false;
    const void * graph_key = nullptr;

#ifdef USE_CUDA_GRAPH
    graph_key = ggml_cuda_graph_get_key(cgraph);

    ggml_cuda_graph_set_enabled(cuda_ctx, graph_key);

    ggml_cuda_graph * graph = cuda_ctx->cuda_graph(graph_key);
    if (graph->is_enabled()) {
        const bool graph_compatible = ggml_cuda_graph_check_compability(cgraph);
        if (graph_compatible) {
            const bool properties_changed = ggml_cuda_graph_update_required(cuda_ctx, cgraph);

            if (!graph->warmup_complete) {
                // Warmup: need at least 2 calls with no property change on the 2nd call
                if (!properties_changed) {
                    graph->warmup_complete = true;
                    GGML_LOG_DEBUG("%s: CUDA graph warmup complete\n", __func__);
                    use_cuda_graph = true;
                    cuda_graph_update_required = true;
                }
                // else: properties changed or first call - execute directly (use_cuda_graph stays false)
            } else {
                // Post-warmup: normal CUDA graph operation
                if (properties_changed) {
                    // Properties changed - reset warmup, execute directly until stable again
                    graph->warmup_complete = false;
                    GGML_LOG_DEBUG("%s: CUDA graph warmup reset\n", __func__);
                } else {
                    use_cuda_graph = true;
                    cuda_graph_update_required = graph->instance == nullptr;
                }
            }
        }
    }
#endif // USE_CUDA_GRAPH

    if (use_cuda_graph && cuda_graph_update_required) {
        // Start CUDA graph capture
        {
            std::lock_guard<std::mutex> lock(ggml_cuda_lock);
            ggml_cuda_lock_counter.fetch_add(1, std::memory_order_relaxed);
        }

        CUDA_CHECK(cudaStreamBeginCapture(cuda_ctx->stream(), cudaStreamCaptureModeRelaxed));
    }

    ggml_cuda_graph_evaluate_and_capture(cuda_ctx, cgraph, use_cuda_graph, cuda_graph_update_required, graph_key);

    return GGML_STATUS_SUCCESS;
}

static void ggml_backend_cuda_event_record(ggml_backend_t backend, ggml_backend_event_t event) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *)backend->context;

    CUDA_CHECK(cudaEventRecord((cudaEvent_t)event->context, cuda_ctx->stream()));
}

static void ggml_backend_cuda_event_wait(ggml_backend_t backend, ggml_backend_event_t event) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *)backend->context;

    if (ggml_backend_is_cuda(backend)) {
        CUDA_CHECK(cudaStreamWaitEvent(cuda_ctx->stream(), (cudaEvent_t)event->context, 0));
    } else {
#if 0
        // untested
        auto wait_fn = [](void * user_data) {
            ggml_backend_event_t event = (ggml_backend_event_t)user_data;
            ggml_backend_event_synchronize(event);
        };

        CUDA_CHECK(cudaLaunchHostFunc(cuda_ctx->stream(), wait_fn, event));
#endif
        GGML_ABORT("fatal error");
    }
}

static void ggml_backend_cuda_graph_optimize(ggml_backend_t backend, ggml_cgraph * cgraph, ggml_backend_graph_optimize_params * params) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;

    static const bool disable_fusion = getenv("GGML_CUDA_DISABLE_FUSION") != nullptr && std::atoi(getenv("GGML_CUDA_DISABLE_FUSION"));
    if (!disable_fusion) {
        for (int i = 0; i < cgraph->n_nodes; ++i) {
            if (cgraph->nodes[i]->op != GGML_OP_MUL) {
                continue;
            }

            ggml_cuda_moe_weighted_reduction_match match;
            if (!ggml_cuda_match_moe_weighted_reduction(cgraph, i, match)) {
                continue;
            }

            params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(match.experts), match.dst);
            params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(match.weights), match.dst);
            if (match.expert_scale != nullptr) {
                params->add_alloc_dep(
                    params->user_data, const_cast<ggml_tensor *>(match.expert_scale), match.dst);
            }
            i += match.node_count - 1;
        }
    }

#ifdef USE_CUDA_GRAPH
    const void * graph_key = ggml_cuda_graph_get_key(cgraph);
    const bool use_cuda_graph = ggml_cuda_graph_set_enabled(cuda_ctx, graph_key);
#else
    const bool use_cuda_graph = false;
    GGML_UNUSED(cuda_ctx);
    GGML_UNUSED(cgraph);
#endif

    static bool enable_graph_optimization = [] {
        const char * env     = getenv("GGML_CUDA_GRAPH_OPT");
        return env != nullptr && atoi(env) == 1;
    }();

    if (!enable_graph_optimization) {
        return;
    }

    ggml_cuda_stream_context & stream_context = cuda_ctx->stream_context();
    stream_context.reset();

    if (!use_cuda_graph) {
        return;
    }

    ggml_cuda_set_device(cuda_ctx->device);

    // number of out-degrees for a particular node
    std::unordered_map<const ggml_tensor *, int> fan_out;
    // reverse mapping of node to index in the cgraph
    std::unordered_map<const ggml_tensor *, int> node_indices;

    const auto & is_noop = [](const ggml_tensor * node) -> bool {
        return ggml_is_empty(node) || node->op == GGML_OP_NONE || node->op == GGML_OP_RESHAPE ||
               node->op == GGML_OP_TRANSPOSE || node->op == GGML_OP_VIEW || node->op == GGML_OP_PERMUTE;
    };

    const auto & depends_on = [](const ggml_tensor * dst, const ggml_tensor * src) -> bool {
        for (uint32_t s = 0; s < GGML_MAX_SRC; ++s) {
            if (dst->src[s] == src) {
                return true;
            }
        }
        // implicit dependency if they view the same tensor
        const ggml_tensor * dst2 = dst->view_src ? dst->view_src : dst;
        const ggml_tensor * src2 = src->view_src ? src->view_src : src;
        if (dst2 == src2) {
            return true;
        }
        return false;
    };

    for (int node_idx = 0; node_idx < cgraph->n_nodes; node_idx++) {
        const ggml_tensor * node = cgraph->nodes[node_idx];
        node_indices[node]       = node_idx;

        if (is_noop(node)) {
            continue;
        }
        for (int src_idx = 0; src_idx < GGML_MAX_SRC; ++src_idx) {
            const ggml_tensor * src = cgraph->nodes[node_idx]->src[src_idx];
            //TODO: check why nrows > 1 fails
            if (node && !is_noop(node) && ggml_nrows(node) <= 1) {
                fan_out[src] += 1;
            }
        }
    }

    // Target Q, K, V for concurrency
    // this is a more general way to find nodes which can be candidates for concurrency (although it has not been tested for anything else):
    // 1. find fan-out (fork) nodes where the same input is used at least N times (in QKV, it would be "attn-norm")
    // 2. find the join node, where 2 or more of the outputs are required (in QKV, this would "KQ" or "flash-attn")
    // 3. account for all branches from the fork to the join
    // 4. To extend lifetimes of the tensors, we interleave the branches (see below for more details)
    // 5. save the original cgraph and restore it in graph_compute, to enable fusion within streams
    // See discussion: https://github.com/ggml-org/llama.cpp/pull/16991#issuecomment-3522620030

    const int min_fan_out = 3;
    const int max_fan_out = 3;

    // store {fork_idx, join_idx}
    std::vector<std::pair<int, int>> concurrent_node_ranges;

    for (const auto & [root_node, count] : fan_out) {
        if (count >= min_fan_out && count <= max_fan_out) {
            const int root_node_idx = node_indices[root_node];

            // only optimize for attn_norm
            // TODO: make this more generic
            if (!strstr(root_node->name, "attn_norm")) {
                continue;
            }

            bool is_part_of_event = false;
            for (const auto & [start, end] : concurrent_node_ranges) {
                if (root_node_idx >= start && root_node_idx <= end) {
                    is_part_of_event = true;
                }
            }

            if (is_part_of_event) {
                continue;
            }

            std::vector<std::vector<const ggml_tensor *>> nodes_per_branch;
            for (int i = root_node_idx + 1; i < cgraph->n_nodes; ++i) {
                const ggml_tensor * node = cgraph->nodes[i];
                if (!is_noop(node) && depends_on(node, root_node)) {
                    nodes_per_branch.push_back({ node });
                }
            }

            GGML_ASSERT(nodes_per_branch.size() == (size_t) count);

            //find the join point
            const ggml_tensor * join_node = nullptr;

            const auto & belongs_to_branch = [&](const ggml_tensor *                      node,
                                                 const std::vector<const ggml_tensor *> & branch) -> bool {
                for (const ggml_tensor * n : branch) {
                    if (depends_on(node, n)) {
                        return true;
                    }
                }
                return false;
            };

            for (int i = root_node_idx + 1; i < cgraph->n_nodes; ++i) {
                const ggml_tensor * curr_node = cgraph->nodes[i];

                int num_joins = 0;
                for (size_t branch_idx = 0; branch_idx < nodes_per_branch.size(); branch_idx++) {
                    if (belongs_to_branch(curr_node, nodes_per_branch[branch_idx])) {
                        num_joins++;
                    }
                }

                if (num_joins >= 2) {
                    join_node = curr_node;
                    break;
                }

                bool found_branch = false;
                for (size_t branch_idx = 0; branch_idx < nodes_per_branch.size(); branch_idx++) {
                    std::vector<const ggml_tensor *> & branch_vec = nodes_per_branch[branch_idx];
                    if (belongs_to_branch(curr_node, branch_vec)) {
                        //continue accumulating
                        if (std::find(branch_vec.begin(), branch_vec.end(), curr_node) == branch_vec.end()) {
                            branch_vec.push_back(curr_node);
                        }
                        found_branch = true;
                    }
                }

                if (!found_branch && is_noop(curr_node)) {
                    // we can put it in any branch because it will be ignored
                    nodes_per_branch[0].push_back({ curr_node });
                }
            }

            if (join_node) {
                //Create ggml_cuda_concurrent_event
                ggml_cuda_concurrent_event concurrent_event(nodes_per_branch.size());
                concurrent_event.join_node = join_node;

                for (size_t branch_idx = 0; branch_idx < nodes_per_branch.size(); branch_idx++) {
                    for (const ggml_tensor * n : nodes_per_branch[branch_idx]) {
                        concurrent_event.stream_mapping[n] = branch_idx + 1;
                    }
                }

                int fork_node_idx = node_indices[root_node];
                int join_node_idx = node_indices[join_node];

                int       current_branch_idx = 0;
                int       current_node_idx   = fork_node_idx + 1;
                const int n_branches         = nodes_per_branch.size();

                int total_branch_nodes = 0;
                for (std::vector<const ggml_tensor *> branch_nodes : nodes_per_branch) {
                    total_branch_nodes += branch_nodes.size();
                }

                // there are other nodes in the middle which are unaccounted for
                // usually (cpy) nodes, then ignore this fork
                if (join_node_idx - fork_node_idx - 1 != total_branch_nodes) {
                    GGML_LOG_DEBUG(
                        "Skipping %s because the number of nodes in the middle is not equal to the total number of "
                        "branch nodes %d != %d\n",
                        root_node->name, join_node_idx - fork_node_idx - 1, total_branch_nodes);
                    continue;
                }

                // Save the original order of nodes in this region before interleaving
                // This is used later to restore grouping for fusion within streams
                concurrent_event.original_order.reserve(total_branch_nodes);
                for (int i = fork_node_idx + 1; i < join_node_idx; ++i) {
                    concurrent_event.original_order.push_back(cgraph->nodes[i]);
                }

                std::unordered_map<const ggml_tensor *, ggml_cuda_concurrent_event> & concurrent_events = cuda_ctx->stream_context().concurrent_events;
                GGML_ASSERT(concurrent_events.find(root_node) == concurrent_events.end());
                concurrent_events.emplace(root_node, std::move(concurrent_event));
                GGML_LOG_DEBUG("Adding stream at node %s %p\n", root_node->name, root_node);
                concurrent_node_ranges.emplace_back(fork_node_idx, join_node_idx);

                // interleave tensors to extend lifetimes so that ggml graph doesn't recycle them
                // example transformation:
                // [attn-norm, QMul, QNorm, QRope, KMul, KNorm, KRope, VMul, attn] ->
                // [attn-norm, QMul, KMul, VMul, QNorm, VNorm, QRope, KRope, attn]
                while (current_node_idx < join_node_idx) {
                    std::vector<const ggml_tensor *> & branch_nodes = nodes_per_branch[current_branch_idx];

                    bool has_node = false;
                    for (std::vector<const ggml_tensor *> branch_node : nodes_per_branch) {
                        has_node |= branch_node.size() > 0;
                    }

                    GGML_ASSERT(has_node);

                    if (branch_nodes.empty()) {
                        current_branch_idx = (current_branch_idx + 1) % n_branches;
                        continue;
                    }

                    cgraph->nodes[current_node_idx] = const_cast<ggml_tensor *>(branch_nodes.front());
                    current_node_idx++;
                    branch_nodes.erase(branch_nodes.begin());

                    // append all empty nodes
                    while (!branch_nodes.empty() && is_noop(branch_nodes.front())) {
                        cgraph->nodes[current_node_idx] = const_cast<ggml_tensor *>(branch_nodes.front());
                        current_node_idx++;
                        branch_nodes.erase(branch_nodes.begin());
                    }

                    current_branch_idx = (current_branch_idx + 1) % n_branches;
                }
            }
        }
    }
}

static const ggml_backend_i ggml_backend_cuda_interface = {
    /* .get_name                = */ ggml_backend_cuda_get_name,
    /* .free                    = */ ggml_backend_cuda_free,
    /* .set_tensor_async        = */ ggml_backend_cuda_set_tensor_async,
    /* .get_tensor_async        = */ ggml_backend_cuda_get_tensor_async,
    /* .set_tensor_2d_async     = */ ggml_backend_cuda_set_tensor_2d_async,
    /* .get_tensor_2d_async     = */ ggml_backend_cuda_get_tensor_2d_async,
    /* .cpy_tensor_async        = */ ggml_backend_cuda_cpy_tensor_async,
    /* .synchronize             = */ ggml_backend_cuda_synchronize,
    /* .graph_plan_create       = */ NULL,
    /* .graph_plan_free         = */ NULL,
    /* .graph_plan_update       = */ NULL,
    /* .graph_plan_compute      = */ NULL,
    /* .graph_compute           = */ ggml_backend_cuda_graph_compute,
    /* .event_record            = */ ggml_backend_cuda_event_record,
    /* .event_wait              = */ ggml_backend_cuda_event_wait,
    /* .graph_optimize          = */ ggml_backend_cuda_graph_optimize,
};

static ggml_guid_t ggml_backend_cuda_guid() {
    static ggml_guid guid = { 0x2c, 0xdd, 0xe8, 0x1c, 0x65, 0xb3, 0x65, 0x73, 0x6a, 0x12, 0x88, 0x61, 0x1c, 0xc9, 0xdc, 0x25 };
    return &guid;
}

bool ggml_backend_is_cuda(ggml_backend_t backend) {
    return backend != NULL && ggml_guid_matches(backend->guid, ggml_backend_cuda_guid());
}

int ggml_backend_cuda_get_device_count() {
    return ggml_cuda_info().device_count;
}

static std::string ggml_cuda_device_description(int device) {
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, ggml_cuda_get_physical_device(device)));

    const ggml_cuda_device_info & info = ggml_cuda_info();
    std::string description = prop.name;
    if (info.device_count > info.physical_device_count) {
        description += " (dev p" + std::to_string(info.devices[device].physical_device) +
                       "/v" + std::to_string(info.devices[device].virtual_index) + ")";
    }
    return description;
}

void ggml_backend_cuda_get_device_description(int device, char * description, size_t description_size) {
    snprintf(description, description_size, "%s", ggml_cuda_device_description(device).c_str());
}

static int ggml_cuda_physical_device_share_count(int device) {
    const ggml_cuda_device_info & info = ggml_cuda_info();
    GGML_ASSERT(device >= 0 && device < info.device_count);
    return info.devices[device].physical_share_count;
}

void ggml_backend_cuda_get_device_memory(int device, size_t * free, size_t * total) {
    ggml_cuda_set_device(device);

    CUDA_CHECK(cudaMemGetInfo(free, total));

    // virtual devices sharing one physical GPU share its memory pool; split it between them
    const int share_count = ggml_cuda_physical_device_share_count(device);
    *free  /= share_count;
    *total /= share_count;
}

bool ggml_backend_cuda_register_host_buffer(void * buffer, size_t size) {
    if (getenv("GGML_CUDA_REGISTER_HOST") == nullptr) {
        return false;
    }

#if CUDART_VERSION >= 11010 || defined(GGML_USE_MUSA) || defined(GGML_USE_HIP)
    cudaError_t err = cudaHostRegister(buffer, size, cudaHostRegisterPortable | cudaHostRegisterReadOnly);
    if (err != cudaSuccess) {
        // clear the error
        (void)cudaGetLastError();

        GGML_LOG_DEBUG("%s: failed to register %.2f MiB of pinned memory: %s\n", __func__,
                           size / 1024.0 / 1024.0, cudaGetErrorString(err));
        return false;
    }
    return true;
#else
    GGML_UNUSED(buffer);
    GGML_UNUSED(size);
    return false;
#endif // CUDART_VERSION >= 11010 || defined(GGML_USE_MUSA)
}

void ggml_backend_cuda_unregister_host_buffer(void * buffer) {
    if (getenv("GGML_CUDA_REGISTER_HOST") == nullptr) {
        return;
    }

    cudaError_t err = cudaHostUnregister(buffer);
    if (err != cudaSuccess) {
        // clear the error
        (void)cudaGetLastError();
    }
}


// backend device

struct ggml_backend_cuda_device_context {
    int device;
    std::string name;
    std::string description;
    std::string pci_bus_id;
    int op_offload_min_batch_size;
};

static const char * ggml_backend_cuda_device_get_name(ggml_backend_dev_t dev) {
    ggml_backend_cuda_device_context * ctx = (ggml_backend_cuda_device_context *)dev->context;
    return ctx->name.c_str();
}

static const char * ggml_backend_cuda_device_get_description(ggml_backend_dev_t dev) {
    ggml_backend_cuda_device_context * ctx = (ggml_backend_cuda_device_context *)dev->context;
    return ctx->description.c_str();
}

#if defined(__linux__)
// Helper function to get available memory from /proc/meminfo for UMA systems
static bool ggml_backend_cuda_get_available_uma_memory(long * available_memory_kb, long * free_swap_kb) {
    FILE * meminfo_file = nullptr;
    // 2KB buffer for reading /proc/meminfo since it does not report size info, should be enough
    const size_t BUFFER_SIZE = 2048;
    auto file_buffer = std::make_unique<char[]>(BUFFER_SIZE);
    size_t bytes_read = 0;
    long huge_tlb_total_pages = -1;
    long huge_tlb_free_pages = -1;
    long huge_tlb_page_size = -1;

    if (available_memory_kb == nullptr || free_swap_kb == nullptr) {
        return false;
    }

    meminfo_file = fopen("/proc/meminfo", "r");
    if (meminfo_file == nullptr) {
        GGML_LOG_ERROR("%s: failed to open /proc/meminfo\n", __func__);
        return false;
    }

    // Read file into buffer
    bytes_read = fread(file_buffer.get(), 1, BUFFER_SIZE - 1, meminfo_file);
    fclose(meminfo_file);

    if (bytes_read == 0) {
        GGML_LOG_ERROR("%s: failed to read from /proc/meminfo\n", __func__);
        return false;
    }
    file_buffer[bytes_read] = '\0';

    *available_memory_kb = -1;
    *free_swap_kb = -1;

    // Parse the file buffer line by line
    char * line = file_buffer.get();
    char * line_next;
    while (line < file_buffer.get() + bytes_read) {
        // Find the end of the current line
        line_next = strchr(line, '\n');
        if (line_next != nullptr) {
            *line_next = '\0';
            line_next++;
        } else {
            line_next = file_buffer.get() + bytes_read;
        }

        long value;
        if (sscanf(line, "MemAvailable: %ld kB", &value) == 1) {
            *available_memory_kb = value;
        } else if (sscanf(line, "SwapFree: %ld kB", &value) == 1) {
            *free_swap_kb = value;
        } else if (sscanf(line, "HugePages_Total: %ld", &value) == 1) {
            huge_tlb_total_pages = value;
        } else if (sscanf(line, "HugePages_Free: %ld", &value) == 1) {
            huge_tlb_free_pages = value;
        } else if (sscanf(line, "Hugepagesize: %ld kB", &value) == 1) {
            huge_tlb_page_size = value;
        }

        line = line_next;
    }

    if (huge_tlb_total_pages != 0 && huge_tlb_total_pages != -1) {
        *available_memory_kb = huge_tlb_free_pages * huge_tlb_page_size;

        // Hugetlbfs pages are not swappable.
        *free_swap_kb = 0;
    }

    GGML_LOG_DEBUG("%s: final available_memory_kb: %ld\n", __func__, *available_memory_kb);
    return true;
}
#endif // defined(__linux__)

static void ggml_backend_cuda_device_get_memory(ggml_backend_dev_t dev, size_t * free, size_t * total) {
    ggml_backend_cuda_device_context * ctx = (ggml_backend_cuda_device_context *)dev->context;
    ggml_cuda_set_device(ctx->device);
    cudaError_t err = cudaMemGetInfo(free, total);
    if (err != cudaSuccess) {
        (void)cudaGetLastError();
        GGML_LOG_WARN("%s: cudaMemGetInfo failed (%s), returning 0/0\n", __func__, cudaGetErrorString(err));
        *free = 0;
        *total = 0;
        return;
    }

// ref: https://github.com/ggml-org/llama.cpp/pull/17368
#if defined(__linux__) && !defined(GGML_USE_HIP)
    // Check if this is a UMA (Unified Memory Architecture) system
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, ggml_cuda_get_physical_device(ctx->device)));

    // Check if UMA is explicitly enabled via environment variable
    bool uma_env = getenv("GGML_CUDA_ENABLE_UNIFIED_MEMORY") != nullptr;
    bool is_uma = prop.integrated > 0 || uma_env;

    if (is_uma) {
        // For UMA systems (like DGX Spark), use system memory info
        long available_memory_kb = 0;
        long free_swap_kb = 0;

        if (ggml_backend_cuda_get_available_uma_memory(&available_memory_kb, &free_swap_kb) && available_memory_kb > 0) {
            *free = (size_t)available_memory_kb * 1024;
        } else {
            GGML_LOG_ERROR("%s: /proc/meminfo reading failed, using cudaMemGetInfo\n", __func__);
        }
    }
#endif // defined(__linux__) && !defined(GGML_USE_HIP)

    // virtual devices sharing one physical GPU share its memory pool; split it between them
    const int share_count = ggml_cuda_physical_device_share_count(ctx->device);
    *free  /= share_count;
    *total /= share_count;
}

static enum ggml_backend_dev_type ggml_backend_cuda_device_get_type(ggml_backend_dev_t dev) {
    ggml_backend_cuda_device_context * ctx = (ggml_backend_cuda_device_context *) dev->context;

    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, ggml_cuda_get_physical_device(ctx->device)));

    return prop.integrated
        ? GGML_BACKEND_DEVICE_TYPE_IGPU
        : GGML_BACKEND_DEVICE_TYPE_GPU;
}

static void ggml_backend_cuda_device_get_props(ggml_backend_dev_t dev, ggml_backend_dev_props * props) {
    ggml_backend_cuda_device_context * ctx = (ggml_backend_cuda_device_context *)dev->context;

    props->name        = ggml_backend_cuda_device_get_name(dev);
    props->description = ggml_backend_cuda_device_get_description(dev);
    props->type        = ggml_backend_cuda_device_get_type(dev);
    props->device_id   = ctx->pci_bus_id.empty() ? nullptr : ctx->pci_bus_id.c_str();
    ggml_backend_cuda_device_get_memory(dev, &props->memory_free, &props->memory_total);

    bool host_buffer = getenv("GGML_CUDA_NO_PINNED") == nullptr;
#ifdef GGML_CUDA_NO_PEER_COPY
    bool events = false;
#else
    bool events = true;
#endif

    props->caps = {
        /* .async                 = */ true,
        /* .host_buffer           = */ host_buffer,
        /* .buffer_from_host_ptr  = */ false,
        /* .events                = */ events,
        /* .mmap_support          = */ props->type != GGML_BACKEND_DEVICE_TYPE_IGPU,
    };
}

static ggml_backend_t ggml_backend_cuda_device_init_backend(ggml_backend_dev_t dev, const char * params) {
    GGML_UNUSED(params);
    ggml_backend_cuda_device_context * ctx = (ggml_backend_cuda_device_context *)dev->context;
    return ggml_backend_cuda_init(ctx->device);
}

static ggml_backend_buffer_type_t ggml_backend_cuda_device_get_buffer_type(ggml_backend_dev_t dev) {
    ggml_backend_cuda_device_context * ctx = (ggml_backend_cuda_device_context *)dev->context;
    return ggml_backend_cuda_buffer_type(ctx->device);
}

static ggml_backend_buffer_type_t ggml_backend_cuda_device_get_host_buffer_type(ggml_backend_dev_t dev) {
    GGML_UNUSED(dev);
    return ggml_backend_cuda_host_buffer_type();
}

// TODO: move these functions here
static bool ggml_backend_cuda_device_supports_op(ggml_backend_dev_t dev, const ggml_tensor * op) {
    ggml_backend_cuda_device_context * dev_ctx = (ggml_backend_cuda_device_context *) dev->context;

    // check if all the sources are allocated on this device
    for (int i = 0; i < GGML_MAX_SRC; i++) {
        if (op->src[i] && op->src[i]->buffer && ggml_backend_buft_is_cuda(op->src[i]->buffer->buft)) {
            ggml_backend_cuda_buffer_type_context * buft_ctx = (ggml_backend_cuda_buffer_type_context *)op->src[i]->buffer->buft->context;
            if (buft_ctx->device != dev_ctx->device) {
                return false;
            }
        }
    }

    switch (op->op) {
        case GGML_OP_UNARY:
            switch (ggml_get_unary_op(op)) {
                case GGML_UNARY_OP_ABS:
                case GGML_UNARY_OP_SGN:
                case GGML_UNARY_OP_NEG:
                case GGML_UNARY_OP_STEP:
                case GGML_UNARY_OP_GELU:
                case GGML_UNARY_OP_SILU:
                case GGML_UNARY_OP_RELU:
                case GGML_UNARY_OP_SIGMOID:
                case GGML_UNARY_OP_HARDSIGMOID:
                case GGML_UNARY_OP_HARDSWISH:
                case GGML_UNARY_OP_GELU_ERF:
                case GGML_UNARY_OP_GELU_QUICK:
                case GGML_UNARY_OP_TANH:
                case GGML_UNARY_OP_EXP:
                case GGML_UNARY_OP_EXPM1:
                case GGML_UNARY_OP_SOFTPLUS:
                case GGML_UNARY_OP_ELU:
                case GGML_UNARY_OP_XIELU:
                case GGML_UNARY_OP_FLOOR:
                case GGML_UNARY_OP_CEIL:
                case GGML_UNARY_OP_ROUND:
                case GGML_UNARY_OP_TRUNC:
                    // TODO: should become:
                    //return ggml_is_contiguous_rows(op->src[0]);
                    return ggml_is_contiguous(op->src[0]);
                default:
                    return false;
            }
            break;
        case GGML_OP_GLU:
            switch (ggml_get_glu_op(op)) {
                case GGML_GLU_OP_REGLU:
                case GGML_GLU_OP_GEGLU:
                case GGML_GLU_OP_SWIGLU:
                case GGML_GLU_OP_SWIGLU_OAI:
                case GGML_GLU_OP_GEGLU_ERF:
                case GGML_GLU_OP_GEGLU_QUICK:
                case GGML_GLU_OP_SWIGLU_CLAMP:
                    return ggml_is_contiguous_1(op->src[0]);
                default:
                    return false;
            }
            break;
        case GGML_OP_MUL_MAT:
        case GGML_OP_MUL_MAT_ID:
            {
                struct ggml_tensor * a = op->src[0];
                struct ggml_tensor * b = op->src[1];
                if (a->nb[0] != ggml_element_size(a) || b->nb[0] != ggml_element_size(b)) {
                    return false; // TODO this could in principle be implemented though currently there is no use case.
                }
                if (b->type == GGML_TYPE_F16 && a->type != GGML_TYPE_F16) {
                    return false;
                }
#ifdef GGML_USE_MUSA
                const int cc = ggml_cuda_info().devices[dev_ctx->device].cc;
                if (b->ne[2]*b->ne[3] > 1 && !ggml_is_transposed(a) && !ggml_is_transposed(b)) {
                    if (GGML_CUDA_CC_IS_QY1(cc) && op->op == GGML_OP_MUL_MAT &&
                            a->type == GGML_TYPE_F16 && b->type == GGML_TYPE_F16) {
                        return false;
                    }
                    if (GGML_CUDA_CC_IS_QY2(cc) && op->op == GGML_OP_MUL_MAT_ID &&
                            a->type == GGML_TYPE_Q2_K && b->type == GGML_TYPE_F32) {
                        return false;
                    }
                }
#endif // GGML_USE_MUSA
                switch (a->type) {
                    case GGML_TYPE_F32:
                    case GGML_TYPE_F16:
                    case GGML_TYPE_Q1_0:
                    case GGML_TYPE_Q2_0:
                    case GGML_TYPE_Q4_0:
                    case GGML_TYPE_Q4_1:
                    case GGML_TYPE_Q5_0:
                    case GGML_TYPE_Q5_1:
                    case GGML_TYPE_Q8_0:
                    case GGML_TYPE_MXFP4:
                    case GGML_TYPE_NVFP4:
                    case GGML_TYPE_Q2_K:
                    case GGML_TYPE_Q3_K:
                    case GGML_TYPE_Q4_K:
                    case GGML_TYPE_Q5_K:
                    case GGML_TYPE_Q6_K:
                    case GGML_TYPE_Q8_K:
                    case GGML_TYPE_IQ1_M:
                    case GGML_TYPE_IQ1_S:
                    case GGML_TYPE_IQ2_S:
                    case GGML_TYPE_IQ2_XS:
                    case GGML_TYPE_IQ2_XXS:
                    case GGML_TYPE_IQ3_S:
                    case GGML_TYPE_IQ3_XXS:
                    case GGML_TYPE_IQ4_NL:
                    case GGML_TYPE_IQ4_XS:
                    case GGML_TYPE_BF16:
                        return true;
                    default:
                        return false;
                }
            } break;
        case GGML_OP_OUT_PROD:
            return op->type == GGML_TYPE_F32 && op->src[0]->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_F32;
        case GGML_OP_GET_ROWS:
            {
                switch (op->src[0]->type) {
                    case GGML_TYPE_F16:
                    case GGML_TYPE_F32:
                    case GGML_TYPE_BF16:
                    case GGML_TYPE_I32:
                    case GGML_TYPE_Q1_0:
                    case GGML_TYPE_Q2_0:
                    case GGML_TYPE_Q4_0:
                    case GGML_TYPE_Q4_1:
                    case GGML_TYPE_Q5_0:
                    case GGML_TYPE_Q5_1:
                    case GGML_TYPE_Q8_0:
                    case GGML_TYPE_Q2_K:
                    case GGML_TYPE_Q3_K:
                    case GGML_TYPE_Q4_K:
                    case GGML_TYPE_Q5_K:
                    case GGML_TYPE_Q6_K:
                    case GGML_TYPE_IQ2_XXS:
                    case GGML_TYPE_IQ2_XS:
                    case GGML_TYPE_IQ2_S:
                    case GGML_TYPE_IQ3_XXS:
                    case GGML_TYPE_IQ3_S:
                    case GGML_TYPE_IQ1_S:
                    case GGML_TYPE_IQ1_M:
                    case GGML_TYPE_IQ4_XS:
                        return true;
                    case GGML_TYPE_IQ4_NL:
                    case GGML_TYPE_MXFP4:
                        // 32-value sub-blocks, the row size does not guarantee
                        // the QK_K super-blocks the get_rows kernel iterates on
                        return op->src[0]->ne[0] % QK_K == 0;
                    default:
                        return false;
                }
            } break;
        case GGML_OP_GET_ROWS_BACK:
            {
                return op->type == GGML_TYPE_F32 && op->src[0]->type == GGML_TYPE_F32 && op->ne[2] == 1 && op->ne[3] == 1;
            } break;
        case GGML_OP_SET_ROWS:
            {
                return (
                           (
                               (op->type == GGML_TYPE_F32 || op->type == GGML_TYPE_F16 || op->type == GGML_TYPE_BF16 ||
                               op->type == GGML_TYPE_Q4_0 || op->type == GGML_TYPE_Q4_1 || op->type == GGML_TYPE_Q5_0 ||
                               op->type == GGML_TYPE_Q5_1 || op->type == GGML_TYPE_Q8_0 || op->type == GGML_TYPE_IQ4_NL) &&
                               op->src[0]->type == GGML_TYPE_F32
                           ) || (
                               op->type == GGML_TYPE_F16 && op->src[0]->type == GGML_TYPE_F16
                           )
                       ) &&
                       (op->src[1]->type == GGML_TYPE_I64 || op->src[1]->type == GGML_TYPE_I32);
            } break;
        case GGML_OP_SET:
            {
                const ggml_type t = op->type;
                return (t == GGML_TYPE_F32 || t == GGML_TYPE_I32) &&
                    t == op->src[0]->type &&
                    t == op->src[1]->type;
            } break;
        case GGML_OP_CPY:
            {
                ggml_type src0_type = op->src[0]->type;
                ggml_type src1_type = op->src[1]->type;
                if ((src0_type == GGML_TYPE_F32 || src0_type == GGML_TYPE_BF16 || src0_type == GGML_TYPE_F16) &&
                    (src1_type == GGML_TYPE_F32 || src1_type == GGML_TYPE_BF16 || src1_type == GGML_TYPE_F16)
                ) {
                    return true;
                }
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_Q8_0) {
                    return true;
                }
                if (src0_type == GGML_TYPE_Q8_0 && src1_type == GGML_TYPE_F32) {
                    return true;
                }
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_Q4_0) {
                    return true;
                }
                if (src0_type == GGML_TYPE_Q4_0 && src1_type == GGML_TYPE_F32) {
                    return true;
                }
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_Q4_1) {
                    return true;
                }
                if (src0_type == GGML_TYPE_Q4_1 && src1_type == GGML_TYPE_F32) {
                    return true;
                }
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_Q5_0) {
                    return true;
                }
                if (src0_type == GGML_TYPE_Q5_0 && src1_type == GGML_TYPE_F32) {
                    return true;
                }
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_Q5_1) {
                    return true;
                }
                if (src0_type == GGML_TYPE_Q5_1 && src1_type == GGML_TYPE_F32) {
                    return true;
                }
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_IQ4_NL) {
                    return true;
                }
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_I32) {
                    return true;
                }
                if (src0_type == GGML_TYPE_I32 && src1_type == GGML_TYPE_F32) {
                    return true;
                }
                if (src0_type == GGML_TYPE_I32 && src1_type == GGML_TYPE_I32) {
                    return true;
                }
                if (src0_type == src1_type && ggml_is_contiguous(op->src[0]) && ggml_is_contiguous(op->src[1])) {
                    return true;
                }
                return false;
            } break;
        case GGML_OP_DUP:
            {
                ggml_type src0_type = op->src[0]->type;
                return src0_type != GGML_TYPE_I32 && src0_type != GGML_TYPE_I16;
            } break;
        case GGML_OP_ARGMAX:
        case GGML_OP_COUNT_EQUAL:
            {
                return true;
            } break;
        case GGML_OP_REPEAT:
            {
                // the CUDA REPEAT path only implements F32/F16; other types assert at runtime
                ggml_type src0_type = op->src[0]->type;
                return src0_type == GGML_TYPE_F32 || src0_type == GGML_TYPE_F16;
            } break;
        case GGML_OP_REPEAT_BACK:
                return op->type == GGML_TYPE_F32 && (op->src[0]->ne[2]*op->src[0]->ne[3]) <= (1 << 15);
        case GGML_OP_CONCAT:
            {
                ggml_type src0_type = op->src[0]->type;
                ggml_type src1_type = op->src[1]->type;
                const int32_t dim = op->op_params[0];
                return src0_type == src1_type &&
                       src0_type == op->type &&
                       (
                           (
                               ggml_is_quantized(src0_type) &&
                               (
                                   (
                                       dim == 3 &&
                                       ggml_is_contiguous(op->src[0]) &&
                                       ggml_is_contiguous(op->src[1])
                                   ) || (
                                       dim != 3 &&
                                       ggml_is_contiguous_to_3(op->src[0]) &&
                                       ggml_is_contiguous_to_3(op->src[1])
                                   )
                               ) &&
                               op->src[0]->ne[0] % ggml_blck_size(src0_type) == 0 &&
                               op->src[1]->ne[0] % ggml_blck_size(src0_type) == 0
                           ) || (
                               !ggml_is_quantized(src0_type) &&
                               ggml_blck_size(src0_type) == 1 &&
                               (
                                   ggml_type_size(src0_type) == 1 ||
                                   ggml_type_size(src0_type) == 2 ||
                                   ggml_type_size(src0_type) == 4 ||
                                   ggml_type_size(src0_type) == 8
                               )
                           )
                       );
            } break;
        case GGML_OP_CONV_TRANSPOSE_1D:
            {
                ggml_type src0_type = op->src[0]->type;
                ggml_type src1_type = op->src[1]->type;
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_F32) {
                    return true;
                }
                return false;
            } break;
        case GGML_OP_COL2IM_1D:
            {
                ggml_type src0_type = op->src[0]->type;
                return (src0_type == GGML_TYPE_F32 || src0_type == GGML_TYPE_F16 || src0_type == GGML_TYPE_BF16) &&
                    op->type == src0_type &&
                    ggml_is_contiguous(op->src[0]) &&
                    ggml_is_contiguous(op);
            } break;
        case GGML_OP_SILU_BACK:
            return ggml_is_contiguous(op->src[0]) && op->src[0]->type == GGML_TYPE_F32;
            break;
        case GGML_OP_NORM:
        case GGML_OP_RMS_NORM:
        case GGML_OP_L2_NORM:
            return ggml_is_contiguous_rows(op->src[0]);
        case GGML_OP_RMS_NORM_BACK:
            return ggml_is_contiguous(op->src[0]);
            break;
        case GGML_OP_NONE:
        case GGML_OP_RESHAPE:
        case GGML_OP_VIEW:
        case GGML_OP_PERMUTE:
        case GGML_OP_TRANSPOSE:
        case GGML_OP_ADD_ID:
        case GGML_OP_ADD1:
        case GGML_OP_SCALE:
        case GGML_OP_SQR:
        case GGML_OP_SQRT:
        case GGML_OP_SIN:
        case GGML_OP_COS:
        case GGML_OP_CLAMP:
        case GGML_OP_LOG:
            return true;
        case GGML_OP_ADD:
        case GGML_OP_SUB:
        case GGML_OP_MUL:
        case GGML_OP_DIV:
            return (op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_F16) &&
                   (op->src[1]->type == GGML_TYPE_F32 || op->src[1]->type == GGML_TYPE_F16) &&
                   (op->type         == GGML_TYPE_F32 || op->type         == GGML_TYPE_F16);
        case GGML_OP_SSM_SCAN: {
            const int32_t K = ggml_get_op_params_i32(op, 0);

            if (op->src[3]->ne[0] == 1) {
                // Mamba2
                // (kernel only supports (d_state == 128 || d_state == 256) && d_head % 16 == 0)
                return (op->src[0]->ne[0] == 128 || op->src[0]->ne[0] == 256) && op->src[0]->ne[1] % 16 == 0;
            } else {
                if (K > 1) {
                    return false;
                }

                // Mamba
                // (kernel only supports d_state == 16, d_head == 1, n_head % 128 == 0, n_group == 1)
                return op->src[0]->ne[0] == 16 && op->src[0]->ne[1] == 1 && op->src[0]->ne[2] % 128 == 0 && op->src[4]->ne[1] == 1;
            }
        }
        case GGML_OP_SSM_CONV: {
            // assumes d_inner % threads == 0
            return op->src[0]->ne[1] % 128 == 0;
        }
        case GGML_OP_CONT:
            return true;
        case GGML_OP_DIAG_MASK_INF:
            return true;
        case GGML_OP_SOFT_MAX:
            return true;
        case GGML_OP_SOFT_MAX_BACK: {
            float max_bias = 0.0f;
            memcpy(&max_bias, (const float *) op->op_params + 1, sizeof(float));
            return max_bias == 0.0f;
        }
        case GGML_OP_ROLL:
            if(op->src[0]->type == GGML_TYPE_F32 && ggml_is_contiguous(op->src[0])) {
                return true;
            }
            return false;
        case GGML_OP_ROPE:
        case GGML_OP_ROPE_BACK: {
            return op->src[0]->nb[0] == ggml_type_size(op->src[0]->type) && ggml_is_contiguous_2(op->src[0]);
        }
        case GGML_OP_IM2COL:
            // The CUDA/HIP im2col kernel only reads src1 data; src0 supplies
            // kernel dimensions (ne[]) and may legitimately be a non-contiguous
            // view in multimodal/CLIP graphs. Requiring src0 contiguity forces an
            // unnecessary CPU fallback for DeepSeek4V patch embedding.
            return op->src[1]->type == GGML_TYPE_F32 &&
                   (op->type == GGML_TYPE_F16 || op->type == GGML_TYPE_F32) &&
                   ggml_is_contiguous(op->src[1]);
        case GGML_OP_IM2COL_3D:
            // The 3D kernel consumes explicit src1 strides and likewise uses
            // src0 only for shape metadata.
            return op->src[1]->type == GGML_TYPE_F32 &&
                   (op->type == GGML_TYPE_F16 || op->type == GGML_TYPE_F32);
        case GGML_OP_CONV_2D:
            return (ggml_is_contiguous(op->src[0]) && ggml_is_contiguous(op->src[1]));
        case GGML_OP_CONV_2D_DW:
            return op->src[0]->type == GGML_TYPE_F32;
        case GGML_OP_CONV_TRANSPOSE_2D:
        case GGML_OP_POOL_1D:
        case GGML_OP_POOL_2D:
            return true;
        case GGML_OP_ACC:
            // TODO: extend support like so:
            //return ggml_is_contiguous_rows(op->src[0]) && ggml_is_contiguous_rows(op->src[1]);
            return ggml_is_contiguous(op->src[0]) && ggml_is_contiguous(op->src[1]);
        case GGML_OP_SUM:
            return ggml_is_contiguous_rows(op->src[0]);
        case GGML_OP_TOP_K:
#if defined(GGML_USE_HIP) || defined(GGML_CUDA_USE_CUB)
            return true;
#else
            return op->src[0]->ne[0] <= 1024;
#endif // defined(GGML_USE_HIP) || defined(GGML_CUDA_USE_CUB)
        case GGML_OP_ARGSORT:
#ifndef GGML_CUDA_USE_CUB
            return op->src[0]->ne[0] <= 1024;
#else
            return true;
#endif
        case GGML_OP_SUM_ROWS:
        case GGML_OP_MEAN:
        case GGML_OP_GROUP_NORM:
            return ggml_is_contiguous(op->src[0]);
        case GGML_OP_PAD:
            return true;
        case GGML_OP_UPSCALE:
        case GGML_OP_PAD_REFLECT_1D:
        case GGML_OP_ARANGE:
        case GGML_OP_TIMESTEP_EMBEDDING:
        case GGML_OP_LEAKY_RELU:
        case GGML_OP_RWKV_WKV6:
        case GGML_OP_GATED_LINEAR_ATTN:
        case GGML_OP_RWKV_WKV7:
            return true;
        case GGML_OP_GATED_DELTA_NET:
            //TODO: enable once MUSA compiler is solved https://github.com/ggml-org/llama.cpp/pull/19504#issuecomment-4018634327
#ifdef GGML_USE_MUSA
            return false;
#else
            return true;
#endif // GGML_USE_MUSA
        case GGML_OP_DSV4_HC_COMB:
            return op->src[0]->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_F32 &&
                op->src[2]->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32;
        case GGML_OP_DSV4_HC_PRE:
            return op->src[0]->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_F32 &&
                op->type == GGML_TYPE_F32;
        case GGML_OP_DSV4_HC_POST:
            return op->src[0]->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_F32 &&
                op->src[2]->type == GGML_TYPE_F32 && op->src[3]->type == GGML_TYPE_F32 &&
                op->type == GGML_TYPE_F32;
        case GGML_OP_FLASH_ATTN_EXT:
            return ggml_cuda_flash_attn_ext_supported(dev_ctx->device, op);
        case GGML_OP_CROSS_ENTROPY_LOSS:
        case GGML_OP_CROSS_ENTROPY_LOSS_BACK:
        case GGML_OP_OPT_STEP_ADAMW:
        case GGML_OP_OPT_STEP_SGD:
        case GGML_OP_FILL:
        case GGML_OP_CUMSUM:
        case GGML_OP_TRI:
        case GGML_OP_DIAG:
        case GGML_OP_SOLVE_TRI:
            return true;
        case GGML_OP_LIGHTNING_INDEXER:
            return ggml_cuda_lightning_indexer_supported(dev_ctx->device, op);

        default:
            return false;
    }
}

static bool ggml_backend_cuda_device_supports_buft(ggml_backend_dev_t dev, ggml_backend_buffer_type_t buft) {
    ggml_backend_cuda_device_context * dev_ctx = (ggml_backend_cuda_device_context *) dev->context;
    const bool integrated = ggml_cuda_info().devices[dev_ctx->device].integrated;
    static const bool hotexpert_host_gpu = [] {
        const char * cache = std::getenv("HOTEXPERT_CACHE");
        const char * force = std::getenv("HOTEXPERT_FORCE_GPU");
        const char * mode  = std::getenv("HOTSEAT_RUNTIME_MODE");
        const char * auto_ = std::getenv("HOTSEAT_AUTO");
        const bool dynamic = mode &&
            (std::strcmp(mode, "dynamic-experts") == 0 || std::strcmp(mode, "dynamic-hybrid") == 0);
        return (cache && std::strcmp(cache, "1") == 0) ||
               (force && std::strcmp(force, "1") == 0) ||
               dynamic ||
               (auto_ && std::strcmp(auto_, "1") == 0);
    }();
    return (ggml_backend_buft_is_cuda(buft) && buft->device == dev) ||
           ((integrated || hotexpert_host_gpu) && ggml_backend_buft_is_cuda_host(buft));
}

static int64_t get_op_batch_size(const ggml_tensor * op) {
    switch (op->op) {
        case GGML_OP_GET_ROWS:
            return 0;
        case GGML_OP_MUL_MAT:
            return op->ne[1];
        case GGML_OP_MUL_MAT_ID:
        case GGML_OP_ROPE:
        case GGML_OP_ROPE_BACK:
            return op->ne[2];
        default:
            return ggml_nrows(op);
    }
}

static bool ggml_backend_cuda_device_offload_op(ggml_backend_dev_t dev, const ggml_tensor * op) {
    ggml_backend_cuda_device_context * dev_ctx = (ggml_backend_cuda_device_context *) dev->context;

    // Qwen3.5-122B R1 owns placement explicitly at graph level. HOTEXPERT_CACHE
    // remains enabled only so the pinned resident branch can use ROCm_Host
    // weights without copying; it must not make every cold Host MMID eligible
    // for automatic GPU offload.
    const char * q122_r1 = std::getenv("Q122_R1");
    if (q122_r1 && std::strcmp(q122_r1, "1") == 0) {
        return false;
    }

    return get_op_batch_size(op) >= dev_ctx->op_offload_min_batch_size;
}

static ggml_backend_event_t ggml_backend_cuda_device_event_new(ggml_backend_dev_t dev) {
#ifdef GGML_CUDA_NO_PEER_COPY
    GGML_UNUSED(dev);
    return nullptr;
#else
    ggml_backend_cuda_device_context * dev_ctx = (ggml_backend_cuda_device_context *)dev->context;

    ggml_cuda_set_device(dev_ctx->device);

    cudaEvent_t event;
    CUDA_CHECK(cudaEventCreateWithFlags(&event, cudaEventDisableTiming));

    return new ggml_backend_event {
        /* .device  = */ dev,
        /* .context = */ event,
    };
#endif
}

static void ggml_backend_cuda_device_event_free(ggml_backend_dev_t dev, ggml_backend_event_t event) {
    GGML_UNUSED(dev);

    CUDA_CHECK(cudaEventDestroy((cudaEvent_t)event->context));
    delete event;
}

static void ggml_backend_cuda_device_event_synchronize(ggml_backend_dev_t dev, ggml_backend_event_t event) {
    GGML_UNUSED(dev);
    CUDA_CHECK(cudaEventSynchronize((cudaEvent_t)event->context));
}

static const ggml_backend_device_i ggml_backend_cuda_device_interface = {
    /* .get_name                = */ ggml_backend_cuda_device_get_name,
    /* .get_description         = */ ggml_backend_cuda_device_get_description,
    /* .get_memory              = */ ggml_backend_cuda_device_get_memory,
    /* .get_type                = */ ggml_backend_cuda_device_get_type,
    /* .get_props               = */ ggml_backend_cuda_device_get_props,
    /* .init_backend            = */ ggml_backend_cuda_device_init_backend,
    /* .get_buffer_type         = */ ggml_backend_cuda_device_get_buffer_type,
    /* .get_host_buffer_type    = */ ggml_backend_cuda_device_get_host_buffer_type,
    /* .buffer_from_host_ptr    = */ NULL,
    /* .supports_op             = */ ggml_backend_cuda_device_supports_op,
    /* .supports_buft           = */ ggml_backend_cuda_device_supports_buft,
    /* .offload_op              = */ ggml_backend_cuda_device_offload_op,
    /* .event_new               = */ ggml_backend_cuda_device_event_new,
    /* .event_free              = */ ggml_backend_cuda_device_event_free,
    /* .event_synchronize       = */ ggml_backend_cuda_device_event_synchronize,
};

// backend reg

struct ggml_backend_cuda_reg_context {
    std::vector<ggml_backend_dev_t> devices;
};

static const char * ggml_backend_cuda_reg_get_name(ggml_backend_reg_t reg) {
    GGML_UNUSED(reg);
    return GGML_CUDA_NAME;
}

static size_t ggml_backend_cuda_reg_get_device_count(ggml_backend_reg_t reg) {
    ggml_backend_cuda_reg_context * ctx = (ggml_backend_cuda_reg_context *)reg->context;
    return ctx->devices.size();
}

static ggml_backend_dev_t ggml_backend_cuda_reg_get_device(ggml_backend_reg_t reg, size_t index) {
    ggml_backend_cuda_reg_context * ctx = (ggml_backend_cuda_reg_context *)reg->context;
    GGML_ASSERT(index < ctx->devices.size());
    return ctx->devices[index];
}

static ggml_backend_feature * ggml_backend_cuda_get_features(ggml_backend_reg_t reg) {
    static std::vector<ggml_backend_feature> features = []() {
        std::vector<ggml_backend_feature> features;
    #define _STRINGIFY(...) #__VA_ARGS__
    #define STRINGIFY(...) _STRINGIFY(__VA_ARGS__)

    #ifdef __CUDA_ARCH_LIST__
        features.push_back({ "ARCHS", STRINGIFY(__CUDA_ARCH_LIST__) });
    #endif

    #ifdef GGML_CUDA_FORCE_MMQ
        features.push_back({ "FORCE_MMQ", "1" });
    #endif

    #ifdef GGML_CUDA_FORCE_CUBLAS
        features.push_back({ "FORCE_CUBLAS", "1" });
    #endif

    #ifndef GGML_USE_VMM
        features.push_back({ "NO_VMM", "1" });
    #endif

    #ifdef GGML_CUDA_NO_PEER_COPY
        features.push_back({ "NO_PEER_COPY", "1" });
    #endif

    #ifdef GGML_CUDA_USE_GRAPHS
        features.push_back({ "USE_GRAPHS", "1" });
    #endif

    #ifdef GGML_CUDA_FA_QUANTS
        features.push_back({ "FA_QUANTS", GGML_CUDA_FA_QUANTS });
    #endif

    {
        const auto & info = ggml_cuda_info();
        for (int id = 0; id < info.device_count; ++id) {
            if (blackwell_mma_available(info.devices[id].cc)) {
                features.push_back({ "BLACKWELL_NATIVE_FP4", "1"});
                break;
            }
        }
    }

    #undef _STRINGIFY
    #undef STRINGIFY

        features.push_back({ nullptr, nullptr });

        return features;
    }();

    return features.data();

    GGML_UNUSED(reg);
}

static void * ggml_backend_cuda_reg_get_proc_address(ggml_backend_reg_t reg, const char * name) {
    GGML_UNUSED(reg);
    if (strcmp(name, "ggml_backend_comm_init") == 0) {
        return (void *)ggml_backend_cuda_comm_init;
    }
    if (strcmp(name, "ggml_backend_comm_free") == 0) {
        return (void *)ggml_backend_cuda_comm_free;
    }
    if (strcmp(name, "ggml_backend_comm_allreduce_tensor") == 0) {
        return (void *)ggml_backend_cuda_comm_allreduce_tensor;
    }
    if (strcmp(name, "ggml_backend_register_host_buffer") == 0) {
        return (void *)ggml_backend_cuda_register_host_buffer;
    }
    if (strcmp(name, "ggml_backend_unregister_host_buffer") == 0) {
        return (void *)ggml_backend_cuda_unregister_host_buffer;
    }
    if (strcmp(name, "ggml_backend_get_features") == 0) {
        return (void *)ggml_backend_cuda_get_features;
    }
    if (strcmp(name, "ggml_backend_cuda_trim_free_pool") == 0) {
        return (void *)ggml_backend_cuda_trim_free_pool;
    }
    return nullptr;
}

static const ggml_backend_reg_i ggml_backend_cuda_reg_interface = {
    /* .get_name          = */ ggml_backend_cuda_reg_get_name,
    /* .get_device_count  = */ ggml_backend_cuda_reg_get_device_count,
    /* .get_device        = */ ggml_backend_cuda_reg_get_device,
    /* .get_proc_address  = */ ggml_backend_cuda_reg_get_proc_address,
};

// backend registry
ggml_backend_reg_t ggml_backend_cuda_reg() {
    static ggml_backend_reg reg;
    static bool initialized = false;

    {
        static std::mutex mutex;
        std::lock_guard<std::mutex> lock(mutex);
        if (!initialized) {
            ggml_backend_cuda_reg_context * ctx = new ggml_backend_cuda_reg_context;
            const int min_batch_size = getenv("GGML_OP_OFFLOAD_MIN_BATCH") ? atoi(getenv("GGML_OP_OFFLOAD_MIN_BATCH")) : 32;

            const ggml_cuda_device_info & info = ggml_cuda_info();
            const bool virtual_devices = info.device_count > info.physical_device_count;

            for (int i = 0; i < info.device_count; i++) {
                const int physical_id = info.devices[i].physical_device;

                ggml_backend_cuda_device_context * dev_ctx = new ggml_backend_cuda_device_context;
                dev_ctx->device = i;
                dev_ctx->name = GGML_CUDA_NAME + std::to_string(i);
                dev_ctx->description = ggml_cuda_device_description(i);

                char pci_bus_id[32] = {};
                CUDA_CHECK(cudaDeviceGetPCIBusId(pci_bus_id, sizeof(pci_bus_id), physical_id));
                dev_ctx->pci_bus_id = pci_bus_id;
                if (virtual_devices) {
                    // make the pci bus id unique for virtual devices
                    dev_ctx->pci_bus_id += "-v" + std::to_string(i);
                }
                for (char & c : dev_ctx->pci_bus_id) {
                    c = std::tolower(c);
                }
                dev_ctx->op_offload_min_batch_size = min_batch_size;

                ggml_backend_dev_t dev = new ggml_backend_device {
                    /* .iface   = */ ggml_backend_cuda_device_interface,
                    /* .reg     = */ &reg,
                    /* .context = */ dev_ctx
                };
                ctx->devices.push_back(dev);
            }

            reg = ggml_backend_reg {
                /* .api_version = */ GGML_BACKEND_API_VERSION,
                /* .iface       = */ ggml_backend_cuda_reg_interface,
                /* .context     = */ ctx
            };
        }

        initialized = true;
    }

    return &reg;
}

ggml_backend_t ggml_backend_cuda_init(int device) {
    if (device < 0 || device >= ggml_backend_cuda_get_device_count()) {
        GGML_LOG_ERROR("%s: invalid device %d\n", __func__, device);
        return nullptr;
    }

    ggml_backend_cuda_context * ctx = new ggml_backend_cuda_context(device);
    if (ctx == nullptr) {
        GGML_LOG_ERROR("%s: failed to allocate context\n", __func__);
        return nullptr;
    }

    if (q122_hybrid_requested() && device == 0) {
        ggml_hotexpert_hybrid_register(q122_hybrid_cuda_start_cb, q122_hybrid_cuda_finish_cb, ctx);
        std::fprintf(stderr, "Q122 HYBRID: registered HIP MMID callback on device %d ctx=%p\n", device, (void *) ctx);
        std::fflush(stderr);
    }

    ggml_backend_t cuda_backend = new ggml_backend {
        /* .guid    = */ ggml_backend_cuda_guid(),
        /* .iface   = */ ggml_backend_cuda_interface,
        /* .device  = */ ggml_backend_reg_dev_get(ggml_backend_cuda_reg(), device),
        /* .context = */ ctx,
    };

    return cuda_backend;
}

GGML_BACKEND_DL_IMPL(ggml_backend_cuda_reg)
