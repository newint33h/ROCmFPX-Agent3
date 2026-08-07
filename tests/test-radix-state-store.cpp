// RadixKV Phase 2 unit tests: state_store + radix_cache, against a real
// (tiny, downloaded) model+context. See SPEC.md §4.4, §4.4.1, §8.2.
//
// state_store::save/load drive llama_state_seq_get/set_data_ext with
// LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY. For the plain (non-hybrid) model used
// here, llama_kv_cache::state_write ignores that flag entirely (it does
// GGML_UNUSED(flags)) and always serializes the whole KV cache -- so this
// exercises the real save/load/round-trip *plumbing* (slot lifecycle,
// byte sizing, public API calls, usability of the restored state for further
// decode) but not the "skip attention KV, recurrent-only" behavior itself,
// which only a hybrid attention+recurrent model exhibits. That behavior was
// verified by reading llama_memory_hybrid::state_write/state_read directly
// (it does check the flag and skips mem_attn) -- no small hybrid GDN GGUF
// fixture exists in this repo to exercise it end-to-end.

#include "arg.h"
#include "common.h"
#include "llama-kv-cache.h"
#include "llama.h"
#include "radix_cache.h"
#include "radix_forest.h"
#include "state_store.h"

#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <vector>

static common_init_result_ptr init_test_model(common_params & params, int argc, char ** argv) {
    params.sampling.seed = 1234;
    params.kv_unified = true;
    params.n_parallel = 4;
    params.n_ctx = 256;

    common_init();

    if (!common_params_parse(argc, argv, params, LLAMA_EXAMPLE_COMMON)) {
        return nullptr;
    }

    ggml_backend_load_all();

    return common_init_from_params(params);
}

static bool decode_prompt(llama_context * ctx, llama_seq_id seq, int n_tokens, llama_pos p0) {
    llama_batch batch = llama_batch_init(n_tokens, 0, 1);
    for (int i = 0; i < n_tokens; i++) {
        common_batch_add(batch, /*token=*/1, p0 + i, { seq }, i == n_tokens - 1);
    }
    const int rc = llama_decode(ctx, batch);
    llama_batch_free(batch);
    return rc == 0;
}

// ============================================================
// Test 1: state_store acquire/release lifecycle
// ============================================================

static int test_state_store_slot_lifecycle(llama_context *) {
    printf("  state_store acquire/release lifecycle... ");

    state_store store(/*slot_bytes=*/64, /*n_slots=*/2);

    bool pass = store.free_slots() == 2;

    const int32_t s0 = store.acquire();
    const int32_t s1 = store.acquire();
    pass = pass && s0 != s1 && s0 >= 0 && s1 >= 0;
    pass = pass && store.free_slots() == 0;

    const int32_t s2 = store.acquire();
    pass = pass && s2 == -1; // pool exhausted

    store.release(s0);
    pass = pass && store.free_slots() == 1;

    const int32_t s3 = store.acquire();
    pass = pass && s3 == s0; // freed slot reused

    bool threw = false;
    try {
        store.release(99);
    } catch (const std::invalid_argument &) {
        threw = true;
    }
    pass = pass && threw;

    printf("%s\n", pass ? "ok" : "FAILED");
    return pass ? 0 : 1;
}

// ============================================================
// Test 2: save/load round-trips real context state and the restored state
// is actually usable for further decode (mirrors test-state-restore-fragmented.cpp).
// ============================================================

static int test_state_store_save_load_roundtrip(llama_context * ctx) {
    printf("  state_store save/load round-trip is usable for decode... ");

    if (!decode_prompt(ctx, /*seq=*/0, /*n_tokens=*/16, /*p0=*/0)) {
        printf("FAILED (prompt decode)\n");
        return 1;
    }

    const size_t slot_bytes = llama_state_seq_get_size_ext(ctx, 0, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
    state_store store(slot_bytes, /*n_slots=*/2);

    const int32_t slot = store.acquire();
    bool pass = slot >= 0;

    store.save(slot, ctx, /*seq_id=*/0);

    // Restore into a different, previously-unused sequence and confirm it
    // can decode the next token (proves the restored state is real/usable).
    store.load(slot, ctx, /*dest_seq_id=*/1);
    pass = pass && decode_prompt(ctx, /*seq=*/1, /*n_tokens=*/1, /*p0=*/16);

    // loading into an unsaved slot must throw, not silently no-op.
    const int32_t empty_slot = store.acquire();
    bool threw = false;
    try {
        store.load(empty_slot, ctx, /*dest_seq_id=*/1);
    } catch (const std::runtime_error &) {
        threw = true;
    }
    pass = pass && threw;

    printf("%s\n", pass ? "ok" : "FAILED");
    return pass ? 0 : 1;
}

// ============================================================
// Test 3: radix_cache ties forest + state_store + kv_cache together
// (create_branch -> commit -> resume -> delete_branch). Uses seq 2/3 (fresh,
// untouched by test 2) since this test shares the long-lived ctx/model with
// the other tests and must not re-decode over seq 0/1's existing positions.
// ============================================================

static int test_radix_cache_commit_resume_delete(llama_context * ctx) {
    printf("  radix_cache commit/resume/delete_branch... ");

    constexpr llama_seq_id SRC_SEQ    = 2;
    constexpr llama_seq_id RESUME_SEQ = 3;

    if (!decode_prompt(ctx, SRC_SEQ, /*n_tokens=*/8, /*p0=*/0)) {
        printf("FAILED (prompt decode)\n");
        return 1;
    }

    llama_memory_t mem = llama_get_memory(ctx);
    llama_kv_cache * kv = static_cast<llama_kv_cache *>(mem); // plain (non-hybrid) model

    const size_t slot_bytes = llama_state_seq_get_size_ext(ctx, SRC_SEQ, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);

    radix_forest forest(/*max_nodes=*/16, /*n_fragments=*/16, /*fragment_size=*/4);
    state_store  states(slot_bytes, /*n_slots=*/1);
    radix_cache  cache(ctx, *kv, forest, states);

    auto br = cache.create_branch(-1);
    bool pass = cache.is_temporary(br.node_id());
    pass = pass && forest.get_node(br.node_id())->state_slot == -1;

    cache.commit(br.node_id(), SRC_SEQ);
    pass = pass && !cache.is_temporary(br.node_id());
    pass = pass && forest.get_node(br.node_id())->state_slot != -1;

    // committing again must fail: it's no longer temporary.
    bool threw = false;
    try {
        cache.commit(br.node_id(), SRC_SEQ);
    } catch (const std::invalid_argument &) {
        threw = true;
    }
    pass = pass && threw;

    // resume into RESUME_SEQ and confirm the state is actually usable.
    cache.resume(br.node_id(), RESUME_SEQ);
    pass = pass && decode_prompt(ctx, RESUME_SEQ, /*n_tokens=*/1, /*p0=*/8);

    // slot pool has size 1 and is occupied -> a second branch can't commit.
    auto br2 = cache.create_branch(-1);
    bool threw_exhausted = false;
    try {
        cache.commit(br2.node_id(), SRC_SEQ);
    } catch (const std::runtime_error &) {
        threw_exhausted = true;
    }
    pass = pass && threw_exhausted;

    cache.delete_branch(br.node_id());
    pass = pass && forest.get_node(br.node_id()) == nullptr;
    pass = pass && states.free_slots() == 1; // slot released back

    // now br2 can commit since the slot is free again.
    cache.commit(br2.node_id(), SRC_SEQ);
    pass = pass && !cache.is_temporary(br2.node_id());

    printf("%s\n", pass ? "ok" : "FAILED");
    return pass ? 0 : 1;
}

// ============================================================
// Main
// ============================================================

int main(int argc, char ** argv) {
    common_params params;
    auto init = init_test_model(params, argc, argv);
    if (!init || !init->model() || !init->context()) {
        fprintf(stderr, "failed to init test model\n");
        return 1;
    }
    llama_context * ctx = init->context();

    printf("RadixKV Phase 2 tests (state_store, radix_cache)\n");
    printf("=================================================\n\n");

    int n_fail = 0;
    int n_total = 0;

    auto run = [&](int (*fn)(llama_context *)) {
        n_fail  += fn(ctx);
        n_total += 1;
    };

    run(test_state_store_slot_lifecycle);
    run(test_state_store_save_load_roundtrip);
    run(test_radix_cache_commit_resume_delete);

    printf("\n=================================================\n");
    printf("%d/%d tests passed\n", n_total - n_fail, n_total);

    return n_fail > 0 ? 1 : 0;
}
