// RadixKV Phase 3 unit tests: radix_scheduler, against a real (tiny,
// downloaded) model+context. See SPEC.md §5, §8.3, §11 (Fase 3).
//
// Each test function shares one long-lived ctx (loading the model once is
// expensive; the tiny prompts here are not) but starts by wiping the whole
// KV cache (llama_memory_clear) and building fresh radix_forest/state_store/
// radix_cache/radix_scheduler instances, so tests don't leak seq_id/position
// state into each other despite sharing ctx. n_parallel=4 throughout, chosen
// so the multi-branch and eviction tests (which need several simultaneous
// warm branches) fit without any test starving another for capacity.

#include "arg.h"
#include "common.h"
#include "llama-kv-cache.h"
#include "llama.h"
#include "radix_cache.h"
#include "radix_forest.h"
#include "radix_scheduler.h"
#include "state_store.h"

#include <cstdio>
#include <functional>
#include <memory>
#include <vector>

struct captured_result {
    bool done = false;
    radix_task_result result;
};

struct captured_delete {
    bool done = false;
    radix_delete_result result;
};

static std::shared_ptr<captured_result> submit_prefill(
        radix_scheduler & sched, int32_t parent_id, std::vector<llama_token> prompt,
        bool decode, bool commit, int32_t max_tokens = -1) {
    auto cap = std::make_shared<captured_result>();

    radix_task task;
    task.type        = task_type::PREFILL;
    task.parent_id   = parent_id;
    task.prompt      = std::move(prompt);
    task.decode      = decode;
    task.commit      = commit;
    task.max_tokens  = max_tokens;
    task.temperature = 0.0f;
    task.on_complete = [cap](radix_task_result r) {
        cap->result = std::move(r);
        cap->done   = true;
    };

    sched.submit_task(std::move(task));
    return cap;
}

static void run_until(radix_scheduler & sched, const std::function<bool()> & done, int max_ticks = 200) {
    for (int i = 0; i < max_ticks && !done(); i++) {
        sched.step();
    }
}

static std::vector<llama_token> make_prompt(size_t n) {
    return std::vector<llama_token>(n, /*token=*/1);
}

// state_write for this (non-hybrid) test model ignores PARTIAL_ONLY entirely
// and serializes the whole per-seq KV cache, so its size scales with token
// count -- measuring it against an empty sequence would undersize every real
// commit(). Decode a generously-sized throwaway prompt first so the measured
// slot_bytes comfortably covers what these tests actually do (well under 32
// tokens per branch everywhere), then wipe the cache before real use.
static size_t measure_slot_bytes(llama_context * ctx) {
    llama_memory_clear(llama_get_memory(ctx), true);

    llama_batch batch = llama_batch_init(32, 0, 1);
    batch.n_tokens = 0;
    for (int i = 0; i < 32; i++) {
        const int idx = batch.n_tokens;
        batch.token[idx]     = 1;
        batch.pos[idx]       = i;
        batch.n_seq_id[idx]  = 1;
        batch.seq_id[idx][0] = 0;
        batch.logits[idx]    = (i == 31) ? 1 : 0;
        batch.n_tokens++;
    }
    llama_decode(ctx, batch);
    llama_batch_free(batch);

    const size_t size = llama_state_seq_get_size_ext(ctx, 0, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);

    llama_memory_clear(llama_get_memory(ctx), true);
    return size + size / 2; // safety margin
}

// Bundles everything a test needs, freshly constructed after wiping ctx's
// KV cache so tests never see each other's leftover seq_id/position state.
struct test_rig {
    radix_forest    forest;
    state_store     states;
    radix_cache     cache;
    radix_scheduler sched;

    explicit test_rig(llama_context * ctx)
        : forest(64, 64, 4),
          states(measure_slot_bytes(ctx), 8),
          cache(ctx, *static_cast<llama_kv_cache *>(llama_get_memory(ctx)), forest, states),
          sched(ctx, cache) {}
};

// ============================================================
// Test 1: basic prefill + decode + commit
// ============================================================

static int test_basic_prefill_decode_commit(llama_context * ctx) {
    printf("  basic prefill+decode+commit... ");

    test_rig rig(ctx);

    auto cap = submit_prefill(rig.sched, -1, make_prompt(8), /*decode=*/true, /*commit=*/true, /*max_tokens=*/5);
    run_until(rig.sched, [&] { return cap->done; });

    // Note: branch_id == 0 is a perfectly valid id (the first branch created
    // in a fresh forest gets id 0) -- `committed` is the actual validity flag.
    bool pass = cap->done && cap->result.ok;
    pass = pass && cap->result.committed;
    pass = pass && cap->result.generated.size() >= 1 && cap->result.generated.size() <= 5;
    pass = pass && rig.sched.n_active_decodes() == 0;
    pass = pass && rig.sched.n_warm_branches() == 1;

    const radix_node * node = rig.forest.get_node(cap->result.branch_id);
    pass = pass && node != nullptr;
    pass = pass && node->state_slot != -1;
    // The scheduler must keep the forest's own bookkeeping in sync with what
    // was actually decoded (8 prompt tokens + however many were generated),
    // even though attention doesn't read from these fragments yet.
    pass = pass && node != nullptr && node->n_tokens == 8 + cap->result.generated.size();
    pass = pass && node != nullptr && !node->fragments.empty();

    printf("%s\n", pass ? "ok" : "FAILED");
    return pass ? 0 : 1;
}

// ============================================================
// Test 2: decode=false, commit=true -- prefill-only, immediately warm+committed
// ============================================================

static int test_prefill_only_commit(llama_context * ctx) {
    printf("  decode=false,commit=true prefills without generating... ");

    test_rig rig(ctx);

    auto cap = submit_prefill(rig.sched, -1, make_prompt(6), /*decode=*/false, /*commit=*/true);
    run_until(rig.sched, [&] { return cap->done; });

    bool pass = cap->done && cap->result.ok;
    pass = pass && cap->result.committed;
    pass = pass && cap->result.generated.empty();
    pass = pass && rig.sched.n_warm_branches() == 1;

    printf("%s\n", pass ? "ok" : "FAILED");
    return pass ? 0 : 1;
}

// ============================================================
// Test 3: decode=true, commit=false -- exploratory decode is discarded
// ============================================================

static int test_decode_discard(llama_context * ctx) {
    printf("  decode=true,commit=false discards the branch on completion... ");

    test_rig rig(ctx);
    const uint32_t nodes_before = rig.forest.n_nodes();

    auto cap = submit_prefill(rig.sched, -1, make_prompt(6), /*decode=*/true, /*commit=*/false, /*max_tokens=*/4);
    run_until(rig.sched, [&] { return cap->done; });

    bool pass = cap->done && cap->result.ok;
    pass = pass && !cap->result.committed;
    pass = pass && cap->result.branch_id == 0; // SPEC §6.1: commit=false -> no branch_id in the response
    pass = pass && cap->result.generated.size() >= 1 && cap->result.generated.size() <= 4;
    pass = pass && rig.sched.n_warm_branches() == 0;
    pass = pass && rig.forest.n_nodes() == nodes_before; // discarded, nothing leaked into the forest

    printf("%s\n", pass ? "ok" : "FAILED");
    return pass ? 0 : 1;
}

// ============================================================
// Test 4: no starvation -- exactly one prefill per tick, one token per
// active decode per tick (SPEC §5.3's "regla de oro").
// ============================================================

static int test_no_starvation(llama_context * ctx) {
    printf("  no starvation: one prefill/tick, every active decode advances/tick... ");

    test_rig rig(ctx);

    auto cap_a = submit_prefill(rig.sched, -1, make_prompt(4), /*decode=*/true, /*commit=*/false, /*max_tokens=*/6);
    auto cap_b = submit_prefill(rig.sched, -1, make_prompt(4), /*decode=*/true, /*commit=*/false, /*max_tokens=*/6);

    rig.sched.step(); // tick 1: prefill A runs (+ its first decode token in the same tick); B still queued
    bool pass = rig.sched.n_active_decodes() == 1;

    rig.sched.step(); // tick 2: prefill B runs; both A and B now active
    pass = pass && rig.sched.n_active_decodes() == 2;

    run_until(rig.sched, [&] { return cap_a->done && cap_b->done; });

    pass = pass && cap_a->done && cap_a->result.ok && cap_a->result.generated.size() <= 6;
    pass = pass && cap_b->done && cap_b->result.ok && cap_b->result.generated.size() <= 6;

    printf("%s\n", pass ? "ok" : "FAILED");
    return pass ? 0 : 1;
}

// ============================================================
// Test 5: cancel an existing (committed/warm) branch; idempotent re-cancel.
// ============================================================

static int test_cancel_existing_branch(llama_context * ctx) {
    printf("  cancel deletes a committed branch and frees its seq_id (idempotently)... ");

    test_rig rig(ctx);

    auto cap = submit_prefill(rig.sched, -1, make_prompt(5), /*decode=*/false, /*commit=*/true);
    run_until(rig.sched, [&] { return cap->done; });

    bool pass = cap->done && cap->result.committed;
    const uint32_t branch_id = cap->result.branch_id;
    const uint32_t free_before = rig.sched.n_free_seq_ids();

    auto deleted = std::make_shared<captured_delete>();
    rig.sched.cancel(branch_id, [deleted](radix_delete_result r) {
        deleted->result = std::move(r);
        deleted->done   = true;
    });
    run_until(rig.sched, [&] { return deleted->done; });

    pass = pass && deleted->done;
    pass = pass && !deleted->result.freed_fragments.empty();   // the 5-token prefill did allocate fragments
    pass = pass && deleted->result.freed_state_slots.size() == 1; // the one state_store slot from commit()
    pass = pass && rig.forest.get_node(branch_id) == nullptr;
    pass = pass && rig.sched.n_warm_branches() == 0;
    pass = pass && rig.sched.n_free_seq_ids() == free_before + 1;

    // Cancelling again must not crash, must remain a no-op, and on_deleted
    // must still fire (with nothing freed) so a caller blocking on it never hangs.
    auto deleted2 = std::make_shared<captured_delete>();
    rig.sched.cancel(branch_id, [deleted2](radix_delete_result r) {
        deleted2->result = std::move(r);
        deleted2->done   = true;
    });
    run_until(rig.sched, [&] { return deleted2->done; });
    pass = pass && deleted2->done && deleted2->result.freed_fragments.empty();
    pass = pass && rig.forest.get_node(branch_id) == nullptr;

    printf("%s\n", pass ? "ok" : "FAILED");
    return pass ? 0 : 1;
}

// ============================================================
// Test 6: resuming from a warm parent (llama_memory_seq_cp bridge) supports
// more than one independent child branching from the same live parent.
// ============================================================

static int test_resume_from_warm_parent(llama_context * ctx) {
    printf("  resume forks a warm parent's KV for two independent children... ");

    test_rig rig(ctx);

    auto cap_p = submit_prefill(rig.sched, -1, make_prompt(5), /*decode=*/false, /*commit=*/true);
    run_until(rig.sched, [&] { return cap_p->done; });
    bool pass = cap_p->done && cap_p->result.committed;
    const uint32_t p = cap_p->result.branch_id;

    auto cap_c1 = submit_prefill(rig.sched, (int32_t) p, make_prompt(3), /*decode=*/true, /*commit=*/true, /*max_tokens=*/3);
    run_until(rig.sched, [&] { return cap_c1->done; });
    pass = pass && cap_c1->done && cap_c1->result.ok && cap_c1->result.committed;

    auto cap_c2 = submit_prefill(rig.sched, (int32_t) p, make_prompt(2), /*decode=*/false, /*commit=*/true);
    run_until(rig.sched, [&] { return cap_c2->done; });
    pass = pass && cap_c2->done && cap_c2->result.ok && cap_c2->result.committed;

    // The parent itself must survive being branched from twice, and still be warm.
    pass = pass && rig.forest.get_node(p) != nullptr;
    pass = pass && rig.sched.n_warm_branches() == 3; // parent + 2 children, no eviction (n_seq_max=8)

    const auto & children = rig.forest.get_node(p)->children;
    pass = pass && children.size() == 2;

    printf("%s\n", pass ? "ok" : "FAILED");
    return pass ? 0 : 1;
}

// ============================================================
// Test 7: resuming from an unknown parent_id fails cleanly.
// ============================================================

static int test_resume_unknown_parent_fails(llama_context * ctx) {
    printf("  resuming from an unknown parent_id fails with a clear error... ");

    test_rig rig(ctx);

    auto cap = submit_prefill(rig.sched, /*parent_id=*/999999, make_prompt(3), /*decode=*/true, /*commit=*/false, 2);
    run_until(rig.sched, [&] { return cap->done; });

    bool pass = cap->done && !cap->result.ok && !cap->result.error.empty();

    printf("%s\n", pass ? "ok" : "FAILED");
    return pass ? 0 : 1;
}

// ============================================================
// Test 8: LRU eviction of warm branches once every seq_id slot is taken,
// and resuming from an evicted branch fails (only state_store's recurrent
// snapshot would still be recoverable, not the attention KV -- SPEC §4.4).
// ============================================================

static int test_warm_branch_lru_eviction(llama_context * ctx) {
    printf("  warm branches are LRU-evicted under seq_id pressure... ");

    test_rig rig(ctx); // n_seq_max = 4 fits exactly 4 warm branches before eviction

    auto cap_a = submit_prefill(rig.sched, -1, make_prompt(3), false, true);
    run_until(rig.sched, [&] { return cap_a->done; });
    auto cap_b = submit_prefill(rig.sched, -1, make_prompt(3), false, true);
    run_until(rig.sched, [&] { return cap_b->done; });
    auto cap_c = submit_prefill(rig.sched, -1, make_prompt(3), false, true);
    run_until(rig.sched, [&] { return cap_c->done; });
    auto cap_d = submit_prefill(rig.sched, -1, make_prompt(3), false, true);
    run_until(rig.sched, [&] { return cap_d->done; });

    bool pass = cap_a->done && cap_b->done && cap_c->done && cap_d->done;
    pass = pass && cap_a->result.committed && cap_b->result.committed;
    pass = pass && cap_c->result.committed && cap_d->result.committed;
    pass = pass && rig.sched.n_warm_branches() == 4;
    pass = pass && rig.sched.n_free_seq_ids() == 0;

    // A fifth branch needs a slot; none free -> evicts A (oldest warm branch).
    auto cap_e = submit_prefill(rig.sched, -1, make_prompt(3), false, true);
    run_until(rig.sched, [&] { return cap_e->done; });
    pass = pass && cap_e->done && cap_e->result.ok && cap_e->result.committed;
    pass = pass && rig.sched.n_warm_branches() == 4; // A evicted, E added: still 4

    // A's forest node survives (only its live KV/seq_id was reclaimed), but
    // resuming from it must fail now.
    pass = pass && rig.forest.get_node(cap_a->result.branch_id) != nullptr;

    auto cap_resume_a = submit_prefill(rig.sched, (int32_t) cap_a->result.branch_id, make_prompt(1), true, false, 1);
    run_until(rig.sched, [&] { return cap_resume_a->done; });
    pass = pass && cap_resume_a->done && !cap_resume_a->result.ok;

    // D was never evicted (still most-recently-used among the originals) -> still resumable.
    auto cap_resume_d = submit_prefill(rig.sched, (int32_t) cap_d->result.branch_id, make_prompt(1), true, false, 1);
    run_until(rig.sched, [&] { return cap_resume_d->done; });
    pass = pass && cap_resume_d->done && cap_resume_d->result.ok;

    printf("%s\n", pass ? "ok" : "FAILED");
    return pass ? 0 : 1;
}

// ============================================================
// Main
// ============================================================

int main(int argc, char ** argv) {
    common_params params;
    params.sampling.seed = 1234;
    params.kv_unified = true;
    params.n_parallel = 4;
    params.n_ctx = 512;

    common_init();
    if (!common_params_parse(argc, argv, params, LLAMA_EXAMPLE_COMMON)) {
        return 1;
    }

    ggml_backend_load_all();
    common_init_result_ptr init = common_init_from_params(params);
    if (!init || !init->model() || !init->context()) {
        fprintf(stderr, "failed to init test model\n");
        return 1;
    }
    llama_context * ctx = init->context();

    printf("RadixKV Phase 3 tests (radix_scheduler)\n");
    printf("========================================\n\n");

    int n_fail = 0;
    int n_total = 0;

    auto run = [&](int (*fn)(llama_context *)) {
        n_fail  += fn(ctx);
        n_total += 1;
    };

    run(test_basic_prefill_decode_commit);
    run(test_prefill_only_commit);
    run(test_decode_discard);
    run(test_no_starvation);
    run(test_cancel_existing_branch);
    run(test_resume_from_warm_parent);
    run(test_resume_unknown_parent_fails);
    run(test_warm_branch_lru_eviction);

    printf("\n========================================\n");
    printf("%d/%d tests passed\n", n_total - n_fail, n_total);

    return n_fail > 0 ? 1 : 0;
}
