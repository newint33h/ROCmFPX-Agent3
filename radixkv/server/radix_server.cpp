// radix-server: RadixKV's standalone entry point. SPEC.md §11 Fase 5.
//
// Deliberately a minimal, RadixKV-specific CLI -- not common_params_parse's
// full surface (hundreds of flags for features this design doesn't use:
// sampling overrides, LoRA, batching knobs, etc.). SPEC.md §2.2 is explicit
// that the point of a custom server is to shed server.cpp's slot/chat/LCP
// machinery, not to inherit its entire flag surface either. GGUF loading
// itself is still fully reused from common/ (common_init_from_params), per
// SPEC.md §2.2's "conservar" list.

#include "chat.h"
#include "common.h"
#include "llama-hparams.h"
#include "llama-kv-cache.h"
#include "llama-memory-hybrid.h"
#include "llama-model.h"
#include "llama.h"
#include "radix_cache.h"
#include "radix_forest.h"
#include "radix_http.h"
#include "radix_scheduler.h"
#include "state_store.h"

#include <algorithm>
#include <atomic>
#include <csignal>
#include <cstdio>
#include <cstring>
#include <chrono>
#include <stdexcept>
#include <string>
#include <thread>

namespace {

struct radix_server_args {
    std::string model_path;
    std::string host          = "127.0.0.1";
    int      port             = 8090;
    int32_t  n_ctx            = 4096;
    int32_t  n_parallel       = 4;      // concurrent active decodes (SPEC §10.3's small live-seq pool)
    int32_t  n_gpu_layers     = -1;     // -1 == let common_init_from_params decide
    uint32_t kv_fragment_size = 64;     // SPEC §4.3 recommendation
    uint32_t kv_fragments     = 0;      // 0 == compute a default from n_ctx below
    uint32_t state_slots      = 16;     // SPEC §10.5
    uint32_t max_nodes        = 4096;   // SPEC §10.5
    bool     state_offload    = false;  // accepted for SPEC §10.5 compatibility; not implemented yet
};

void print_usage(const char * argv0) {
    fprintf(stderr,
        "Usage: %s -m <model.gguf> [options]\n"
        "\n"
        "RadixKV standalone server (SPEC.md). Exactly two endpoints:\n"
        "  POST /message         SPEC.md §6.1\n"
        "  POST /message/delete  SPEC.md §6.2\n"
        "\n"
        "Options:\n"
        "  -m, --model <path>        path to GGUF model file (required)\n"
        "  --host <addr>             bind address (default: 127.0.0.1)\n"
        "  --port <n>                port (default: 8090)\n"
        "  -c, --ctx-size <n>        context size per sequence (default: 4096)\n"
        "  -np, --parallel <n>       max concurrent active decodes (default: 4)\n"
        "  -ngl, --gpu-layers <n>    layers to offload to GPU (default: auto)\n"
        "  --kv-fragment-size <n>    tokens per fragment, SPEC §4.3 (default: 64)\n"
        "  --kv-fragments <n>        fragment pool capacity (default: derived from ctx-size)\n"
        "  --state-slots <n>         max resumable committed checkpoints (default: 16)\n"
        "  --max-nodes <n>           max forest nodes (default: 4096)\n"
        "  --state-offload           accepted, not implemented yet (SPEC §10.5)\n"
        "  -h, --help                show this help\n",
        argv0);
}

bool parse_args(int argc, char ** argv, radix_server_args & args) {
    auto need_value = [&](int & i) -> const char * {
        if (i + 1 >= argc) {
            fprintf(stderr, "error: %s requires a value\n", argv[i]);
            return nullptr;
        }
        return argv[++i];
    };

    for (int i = 1; i < argc; i++) {
        const std::string arg = argv[i];
        const char * v = nullptr;

        if (arg == "-h" || arg == "--help") {
            print_usage(argv[0]);
            std::exit(0);
        } else if (arg == "-m" || arg == "--model") {
            if (!(v = need_value(i))) return false;
            args.model_path = v;
        } else if (arg == "--host") {
            if (!(v = need_value(i))) return false;
            args.host = v;
        } else if (arg == "--port") {
            if (!(v = need_value(i))) return false;
            args.port = std::atoi(v);
        } else if (arg == "-c" || arg == "--ctx-size") {
            if (!(v = need_value(i))) return false;
            args.n_ctx = std::atoi(v);
        } else if (arg == "-np" || arg == "--parallel") {
            if (!(v = need_value(i))) return false;
            args.n_parallel = std::atoi(v);
        } else if (arg == "-ngl" || arg == "--gpu-layers") {
            if (!(v = need_value(i))) return false;
            args.n_gpu_layers = std::atoi(v);
        } else if (arg == "--kv-fragment-size") {
            if (!(v = need_value(i))) return false;
            args.kv_fragment_size = static_cast<uint32_t>(std::atoi(v));
        } else if (arg == "--kv-fragments") {
            if (!(v = need_value(i))) return false;
            args.kv_fragments = static_cast<uint32_t>(std::atoi(v));
        } else if (arg == "--state-slots") {
            if (!(v = need_value(i))) return false;
            args.state_slots = static_cast<uint32_t>(std::atoi(v));
        } else if (arg == "--max-nodes") {
            if (!(v = need_value(i))) return false;
            args.max_nodes = static_cast<uint32_t>(std::atoi(v));
        } else if (arg == "--state-offload") {
            args.state_offload = true;
        } else {
            fprintf(stderr, "error: unknown argument '%s'\n", arg.c_str());
            return false;
        }
    }

    if (args.model_path.empty()) {
        fprintf(stderr, "error: -m/--model is required\n");
        return false;
    }
    if (args.kv_fragment_size == 0) {
        fprintf(stderr, "error: --kv-fragment-size must be > 0\n");
        return false;
    }

    return true;
}

bool model_has_recurrent_layers(const llama_model * model) {
    const llama_hparams & h = model->hparams;
    for (uint32_t il = 0; il < h.n_layer; il++) {
        if (h.is_recurrent(il)) {
            return true;
        }
    }
    return false;
}

// RadixKV doesn't have one canonical "bytes per token" figure yet (see
// radix_forest.h's Phase 1 notes) -- estimate it from the model's own
// KV-carrying layers, assuming F32 (only used for the non-hybrid fallback
// below; real per-tensor dtype accounting lands with the graph-builder
// wiring radix_scheduler.h describes as still missing).
size_t estimate_kv_bytes_per_token(const llama_model * model) {
    const llama_hparams & h = model->hparams;

    size_t per_token_floats = 0;
    for (uint32_t il = 0; il < h.n_layer; il++) {
        if (!h.has_kv(il)) {
            continue;
        }
        per_token_floats += static_cast<size_t>(h.n_embd_k_gqa(il) + h.n_embd_v_gqa(il));
    }
    return per_token_floats * sizeof(float);
}

// Decodes a handful of throwaway tokens on seq_id 0 so its per-sequence
// state is actually populated before we measure anything against it.
void run_throwaway_decode(llama_context * ctx, int32_t n_tokens) {
    llama_batch batch = llama_batch_init(n_tokens, 0, 1);
    batch.n_tokens = 0;
    for (int32_t i = 0; i < n_tokens; i++) {
        const int32_t idx = batch.n_tokens;
        batch.token[idx]     = 1;
        batch.pos[idx]       = i;
        batch.n_seq_id[idx]  = 1;
        batch.seq_id[idx][0] = 0;
        batch.logits[idx]    = (i + 1 == n_tokens) ? 1 : 0;
        batch.n_tokens++;
    }
    llama_decode(ctx, batch);
    llama_batch_free(batch);
}

// state_store's slot_bytes (SPEC §4.4.1): for a hybrid attn+recurrent model,
// LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY makes the engine serialize *only* the
// recurrent state, whose size is fixed once a sequence has actually decoded
// at least one token -- but measuring it against a completely untouched
// context undercounts badly in practice (confirmed empirically: it returned
// ~900 bytes against this fork's real hybrid CHADROCK-35B, clearly just
// metadata -- some per-sequence recurrent-memory state appears to be sized
// lazily on first use, not at construction). So a real throwaway decode
// always runs first, then the seq is cleared before real use. For a plain
// (non-hybrid) model, llama_kv_cache::state_write ignores that flag entirely
// and always serializes the whole KV cache, so there's no way to keep this
// "GDN checkpoint" concept lean -- every checkpoint has to budget for a
// whole context's worth of KV instead. That case still works, it just isn't
// RadixKV's intended shape (SPEC §4.4).
size_t compute_state_slot_bytes(llama_context * ctx, const llama_model * model, int32_t n_ctx) {
    run_throwaway_decode(ctx, std::min<int32_t>(64, n_ctx));
    const size_t measured = llama_state_seq_get_size_ext(ctx, /*seq_id=*/0, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
    llama_memory_seq_rm(llama_get_memory(ctx), /*seq_id=*/0, -1, -1); // clean slate for real use

    if (model_has_recurrent_layers(model)) {
        return measured + measured / 2; // +50% margin: this is our first real measurement against this fork's hybrid path, so err generous
    }

    fprintf(stderr,
        "radix-server: warning: model has no recurrent (Gated DeltaNet) layers; "
        "LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY snapshots the WHOLE KV cache for this "
        "model, so each --state-slots slot must budget for a full context's worth "
        "of KV instead of a small fixed-size checkpoint. This works but doesn't "
        "match RadixKV's intended design (SPEC.md §4.4) -- it targets hybrid "
        "attention+recurrent models.\n");

    const size_t estimate = estimate_kv_bytes_per_token(model) * static_cast<size_t>(n_ctx);
    return estimate + estimate / 5; // +20% margin for serialization metadata
}

// For a hybrid model, llama_get_memory() returns a llama_memory_hybrid*, not
// a llama_kv_cache* -- radix_cache needs specifically the attention sub-cache.
llama_kv_cache & resolve_attention_kv_cache(llama_context * ctx) {
    llama_memory_t mem = llama_get_memory(ctx);

    if (auto * hybrid = dynamic_cast<llama_memory_hybrid *>(mem)) {
        return *hybrid->get_mem_attn();
    }
    if (auto * plain = dynamic_cast<llama_kv_cache *>(mem)) {
        return *plain;
    }

    throw std::runtime_error("radix-server: model's memory type has no attention KV cache "
            "(RadixKV needs at least some full-attention layers -- SPEC.md §4.4)");
}

std::atomic<bool> g_should_stop{false};

void handle_shutdown_signal(int) {
    // async-signal-safe: only touches an atomic flag; the actual shutdown
    // work happens on the watcher thread below, not in this handler.
    g_should_stop.store(true, std::memory_order_relaxed);
}

} // namespace

int main(int argc, char ** argv) {
    radix_server_args args;
    if (!parse_args(argc, argv, args)) {
        print_usage(argv[0]);
        return 1;
    }

    common_params params;
    params.model.path  = args.model_path;
    params.n_ctx        = args.n_ctx;
    params.n_parallel   = args.n_parallel;
    params.n_gpu_layers = args.n_gpu_layers;
    params.kv_unified   = true; // RadixKV needs a single unified KV stream (radix_scheduler.h)

    common_init();
    ggml_backend_load_all();

    common_init_result_ptr init = common_init_from_params(params);
    if (!init || !init->model() || !init->context()) {
        fprintf(stderr, "radix-server: failed to load model '%s'\n", args.model_path.c_str());
        return 1;
    }

    llama_model *   model = init->model();
    llama_context * ctx   = init->context();

    if (args.kv_fragments == 0) {
        // A generous default: enough fragments for many branches' worth of
        // full-context history to accumulate before an admin needs to tune
        // this (SPEC §10.5 explicitly leaves sizing to the deployer).
        args.kv_fragments = (static_cast<uint32_t>(args.n_ctx) / args.kv_fragment_size) * 64;
    }

    llama_kv_cache * kv_cache = nullptr;
    try {
        kv_cache = &resolve_attention_kv_cache(ctx);
    } catch (const std::exception & e) {
        fprintf(stderr, "radix-server: %s\n", e.what());
        return 1;
    }

    const size_t slot_bytes = compute_state_slot_bytes(ctx, model, args.n_ctx);

    radix_forest forest(args.max_nodes, args.kv_fragments, args.kv_fragment_size);
    state_store  states(slot_bytes, args.state_slots);
    radix_cache  cache(ctx, *kv_cache, forest, states);
    radix_scheduler sched(ctx, cache);

    if (args.state_offload) {
        fprintf(stderr, "radix-server: warning: --state-offload was requested but isn't "
                "implemented yet (SPEC.md §10.5); ignoring.\n");
    }

    std::unique_ptr<radix_http_server> server;
    try {
        server = std::make_unique<radix_http_server>(sched, forest, model, args.port, args.host);
    } catch (const std::exception & e) {
        fprintf(stderr, "radix-server: %s\n", e.what());
        return 1;
    }

    std::signal(SIGINT,  handle_shutdown_signal);
    std::signal(SIGTERM, handle_shutdown_signal);

    std::thread shutdown_watcher([&] {
        while (!g_should_stop.load(std::memory_order_relaxed)) {
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
        }
        server->stop();
    });

    fprintf(stdout,
        "radix-server: listening on %s:%d\n"
        "radix-server: model=%s ctx=%d parallel=%d\n"
        "radix-server: kv-fragments=%u kv-fragment-size=%u state-slots=%u max-nodes=%u "
        "(state_slot_bytes=%zu)\n",
        args.host.c_str(), args.port, args.model_path.c_str(), args.n_ctx, args.n_parallel,
        args.kv_fragments, args.kv_fragment_size, args.state_slots, args.max_nodes, slot_bytes);

    server->start(); // blocks until stop()

    g_should_stop.store(true, std::memory_order_relaxed); // in case start() returned on its own
    shutdown_watcher.join();

    fprintf(stdout, "radix-server: stopped\n");
    return 0;
}
