// RadixKV Phase 2 unit tests: get_k_fragmented/get_v_fragmented gather
// correctness against a standalone llama_kv_cache (no GGUF model needed).
// See SPEC.md §4.2, §9.3-§9.4.

#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml.h"
#include "llama-arch.h"
#include "llama-hparams.h"
#include "llama-kv-cache.h"
#include "llama-model.h"
#include "llama.h"

#undef NDEBUG
#include <algorithm>
#include <cassert>
#include <cstdio>
#include <memory>
#include <vector>

// A KV cache big enough to hold N_FRAGMENTS fragments of FRAGMENT_SIZE
// tokens each, for a 1-layer toy model.
static constexpr uint32_t N_EMBD_HEAD    = 4;
static constexpr uint32_t N_HEAD_KV      = 2;
static constexpr uint32_t N_EMBD_KV_GQA  = N_EMBD_HEAD * N_HEAD_KV; // 8
static constexpr uint32_t FRAGMENT_SIZE  = 4;
static constexpr uint32_t N_FRAGMENTS    = 4;
static constexpr uint32_t KV_SIZE        = FRAGMENT_SIZE * N_FRAGMENTS; // 16

// llama_model is an abstract base in this fork (per-arch subclasses live in
// src/models/); llama_model_create() gives us a concrete, GGUF-free instance
// whose constructor does nothing but store params -- exactly enough to build
// a standalone llama_kv_cache from, with no model file needed.
static std::unique_ptr<llama_model> make_test_model() {
    llama_model_params mp = llama_model_default_params();
    std::unique_ptr<llama_model> model(llama_model_create(LLM_ARCH_LLAMA, mp));

    model->hparams.n_layer = 1;
    model->hparams.n_embd_head_k_full = N_EMBD_HEAD;
    model->hparams.n_embd_head_v_full = N_EMBD_HEAD;
    model->hparams.n_head_kv_arr[0] = N_HEAD_KV;
    model->hparams.n_head_arr[0]    = N_HEAD_KV;

    return model;
}

// Fills fragment `f` (tokens [f*FRAGMENT_SIZE, (f+1)*FRAGMENT_SIZE)) with a
// per-token constant `tag_base + local_token_idx`, replicated across the
// n_embd_gqa dim, so a gathered fragment's identity and intra-fragment token
// order can both be checked from the readback.
static void fill_fragment(ggml_tensor * full_view, uint32_t f, float tag_base) {
    std::vector<float> row(N_EMBD_KV_GQA);
    for (uint32_t t = 0; t < FRAGMENT_SIZE; t++) {
        std::fill(row.begin(), row.end(), tag_base + (float) t);
        const size_t byte_off = (size_t) (f * FRAGMENT_SIZE + t) * N_EMBD_KV_GQA * sizeof(float);
        ggml_backend_tensor_set(full_view, row.data(), byte_off, N_EMBD_KV_GQA * sizeof(float));
    }
}

static void run_graph(ggml_context * ctx, ggml_tensor * out) {
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);

    ggml_cplan plan = ggml_graph_plan(gf, 1, nullptr);
    std::vector<uint8_t> work(plan.work_size);
    if (plan.work_size > 0) {
        plan.work_data = work.data();
    }
    ggml_status status = ggml_graph_compute(gf, &plan);
    assert(status == GGML_STATUS_SUCCESS);
    (void) status;
}

// Reads back `out` (shape [head_dim, n_head_kv, n_tokens, 1], F32) as one
// value per gathered token (all n_embd_gqa entries are identical by
// construction). `out` is a fresh op result in our self-allocating (no_alloc
// = false) test context, not a backend-buffer tensor, so plain pointer access
// is correct here -- ggml_backend_tensor_get requires tensor->buffer to be
// set, which only backend-allocated tensors (like the real KV cache's k/v)
// have.
static std::vector<float> read_per_token_tags(ggml_tensor * out, uint32_t n_tokens) {
    const float * data = (const float *) out->data;

    std::vector<float> tags(n_tokens);
    for (uint32_t t = 0; t < n_tokens; t++) {
        tags[t] = data[(size_t) t * N_EMBD_KV_GQA]; // first embd element of token t
    }
    return tags;
}

// ============================================================
// Test 1: gathering a permuted, non-contiguous fragment_ids list preserves
// per-fragment content and requested order (K side).
// ============================================================

static int test_get_k_fragmented_gather_order() {
    printf("  get_k_fragmented gathers fragments in requested order... ");

    std::unique_ptr<llama_model> model = make_test_model();

    llama_memory_i::layer_filter_cb filter;
    llama_memory_i::layer_reuse_cb  reuse;

    llama_kv_cache kv(*model, GGML_TYPE_F32, GGML_TYPE_F32,
            /*v_trans=*/false, /*offload=*/false, /*unified=*/true,
            KV_SIZE, /*n_seq_max=*/1, /*n_pad=*/1, /*n_swa=*/0,
            LLAMA_SWA_TYPE_NONE, filter, reuse);

    kv.set_fragment_size(FRAGMENT_SIZE);

    ggml_init_params gp = { /*mem_size=*/16*1024*1024, /*mem_buffer=*/nullptr, /*no_alloc=*/false };
    ggml_context * ctx = ggml_init(gp);

    llama_kv_cache::slot_info sinfo{};
    sinfo.s0 = 0;
    sinfo.s1 = 0;

    ggml_tensor * k_full = kv.get_k(ctx, /*il=*/0, KV_SIZE, sinfo);
    for (uint32_t f = 0; f < N_FRAGMENTS; f++) {
        fill_fragment(k_full, f, (float) f * 1000.0f);
    }

    const std::vector<uint32_t> chain = { 2, 0, 3 }; // permuted, non-contiguous, skips fragment 1
    ggml_tensor * gathered = kv.get_k_fragmented(ctx, /*il=*/0, chain);

    bool pass = gathered->ne[0] == N_EMBD_HEAD;
    pass = pass && gathered->ne[1] == N_HEAD_KV;
    pass = pass && gathered->ne[2] == (int64_t) (chain.size() * FRAGMENT_SIZE);
    pass = pass && gathered->ne[3] == 1;
    pass = pass && gathered->type == GGML_TYPE_F32;

    run_graph(ctx, gathered);

    const auto tags = read_per_token_tags(gathered, (uint32_t) chain.size() * FRAGMENT_SIZE);
    for (size_t ci = 0; ci < chain.size(); ci++) {
        for (uint32_t t = 0; t < FRAGMENT_SIZE; t++) {
            const float expected = (float) chain[ci] * 1000.0f + (float) t;
            const float actual   = tags[ci * FRAGMENT_SIZE + t];
            pass = pass && (actual == expected);
        }
    }

    ggml_free(ctx);

    printf("%s\n", pass ? "ok" : "FAILED");
    return pass ? 0 : 1;
}

// ============================================================
// Test 2: same, for V (non-transposed layout).
// ============================================================

static int test_get_v_fragmented_gather_order() {
    printf("  get_v_fragmented gathers fragments in requested order... ");

    std::unique_ptr<llama_model> model = make_test_model();

    llama_memory_i::layer_filter_cb filter;
    llama_memory_i::layer_reuse_cb  reuse;

    llama_kv_cache kv(*model, GGML_TYPE_F32, GGML_TYPE_F32,
            /*v_trans=*/false, /*offload=*/false, /*unified=*/true,
            KV_SIZE, /*n_seq_max=*/1, /*n_pad=*/1, /*n_swa=*/0,
            LLAMA_SWA_TYPE_NONE, filter, reuse);

    kv.set_fragment_size(FRAGMENT_SIZE);

    ggml_init_params gp = { /*mem_size=*/16*1024*1024, /*mem_buffer=*/nullptr, /*no_alloc=*/false };
    ggml_context * ctx = ggml_init(gp);

    llama_kv_cache::slot_info sinfo{};
    sinfo.s0 = 0;
    sinfo.s1 = 0;

    ggml_tensor * v_full = kv.get_v(ctx, /*il=*/0, KV_SIZE, sinfo);
    for (uint32_t f = 0; f < N_FRAGMENTS; f++) {
        fill_fragment(v_full, f, (float) f * 1000.0f);
    }

    const std::vector<uint32_t> chain = { 1, 1, 3 }; // repeats a fragment: not just a permutation
    ggml_tensor * gathered = kv.get_v_fragmented(ctx, /*il=*/0, chain);

    run_graph(ctx, gathered);

    const auto tags = read_per_token_tags(gathered, (uint32_t) chain.size() * FRAGMENT_SIZE);
    bool pass = true;
    for (size_t ci = 0; ci < chain.size(); ci++) {
        for (uint32_t t = 0; t < FRAGMENT_SIZE; t++) {
            const float expected = (float) chain[ci] * 1000.0f + (float) t;
            const float actual   = tags[ci * FRAGMENT_SIZE + t];
            pass = pass && (actual == expected);
        }
    }

    ggml_free(ctx);

    printf("%s\n", pass ? "ok" : "FAILED");
    return pass ? 0 : 1;
}

// ============================================================
// Test 3: gathering a single fragment out of a larger pool doesn't leak
// neighboring fragments' data.
// ============================================================

static int test_get_k_fragmented_single_fragment_isolated() {
    printf("  get_k_fragmented on a single fragment doesn't leak neighbors... ");

    std::unique_ptr<llama_model> model = make_test_model();

    llama_memory_i::layer_filter_cb filter;
    llama_memory_i::layer_reuse_cb  reuse;

    llama_kv_cache kv(*model, GGML_TYPE_F32, GGML_TYPE_F32,
            /*v_trans=*/false, /*offload=*/false, /*unified=*/true,
            KV_SIZE, /*n_seq_max=*/1, /*n_pad=*/1, /*n_swa=*/0,
            LLAMA_SWA_TYPE_NONE, filter, reuse);

    kv.set_fragment_size(FRAGMENT_SIZE);

    ggml_init_params gp = { /*mem_size=*/16*1024*1024, /*mem_buffer=*/nullptr, /*no_alloc=*/false };
    ggml_context * ctx = ggml_init(gp);

    llama_kv_cache::slot_info sinfo{};
    sinfo.s0 = 0;
    sinfo.s1 = 0;

    ggml_tensor * k_full = kv.get_k(ctx, /*il=*/0, KV_SIZE, sinfo);
    for (uint32_t f = 0; f < N_FRAGMENTS; f++) {
        fill_fragment(k_full, f, (float) f * 1000.0f);
    }

    ggml_tensor * gathered = kv.get_k_fragmented(ctx, /*il=*/0, { 2 });
    run_graph(ctx, gathered);

    const auto tags = read_per_token_tags(gathered, FRAGMENT_SIZE);
    bool pass = (int64_t) tags.size() == FRAGMENT_SIZE;
    for (uint32_t t = 0; t < FRAGMENT_SIZE; t++) {
        pass = pass && (tags[t] == 2000.0f + (float) t);
    }

    ggml_free(ctx);

    printf("%s\n", pass ? "ok" : "FAILED");
    return pass ? 0 : 1;
}

// ============================================================
// Main
// ============================================================

int main(void) {
    printf("RadixKV Phase 2 tests (get_k/v_fragmented)\n");
    printf("===========================================\n\n");

    int n_fail = 0;
    int n_total = 0;

    auto run = [&](int (*fn)()) {
        n_fail  += fn();
        n_total += 1;
    };

    run(test_get_k_fragmented_gather_order);
    run(test_get_v_fragmented_gather_order);
    run(test_get_k_fragmented_single_fragment_isolated);

    printf("\n===========================================\n");
    printf("%d/%d tests passed\n", n_total - n_fail, n_total);

    return n_fail > 0 ? 1 : 0;
}
