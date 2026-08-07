#pragma once

// radix_scheduler: cooperative priority scheduler driving real llama_decode()
// calls for RadixKV branches. See SPEC.md §5 (Scheduler Cooperativo), §8.3.
//
// Phase 3 scope and honest limitations (see radix_cache.h / llama-kv-cache.h
// RadixKV comments for the Phase 2 side of this):
//  - get_k_fragmented/get_v_fragmented are NOT wired into any model's live
//    attention graph builder yet (that needs src/models/*.cpp changes SPEC.md
//    §9 doesn't list, and no small hybrid-GDN GGUF fixture exists to test
//    against). So decode here runs through the model's normal, contiguous
//    llama_kv_cache -- the fragment pool and forest are tracked in parallel
//    for their own sake (bookkeeping, state_store checkpoints), not actually
//    read from during attention.
//  - Because of that, a branch's attention KV only survives as long as its
//    llama_seq_id slot stays assigned to it. A branch_id only becomes known
//    to a caller once its task fully closes (via on_complete) -- so a
//    committed branch's seq_id is deliberately kept "warm" (not released)
//    after commit, so it stays genuinely resumable. Warm branches are
//    reclaimed LRU-first once free_seq_ids_ runs dry and a new prefill needs
//    a slot. A branch whose seq_id has since been evicted this way can no
//    longer be resumed (only its recurrent state, via state_store, would be
//    recoverable) -- resuming it fails with a clear error rather than
//    silently starting from nothing.
//  - Resuming forks the parent's warm seq_id into the child's own seq_id via
//    llama_memory_seq_cp, so more than one child can branch from the same
//    live parent independently. SPEC.md §2.2 rules out seq_cp as RadixKV's
//    *primary* branching mechanism -- this is a deliberate bridge for as
//    long as fragment-based KV persistence isn't wired into decode.
//  - radix_cache already wraps radix_forest, so the scheduler only needs
//    radix_cache -- unlike SPEC §8.3's constructor sketch, no separate
//    radix_forest& is threaded through (nothing here would use it).
//  - Every real prefill/decode step also calls radix_cache::alloc() so the
//    forest's own bookkeeping (fragment_chain, padding_mask, usage reporting
//    for radix_http) tracks what was actually decoded, even though attention
//    doesn't read from those fragments yet.

#include <atomic>
#include <cstdint>
#include <deque>
#include <functional>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#include "llama.h"
#include "radix_forest.h"

class radix_cache;

enum class task_priority : int32_t {
    CANCEL  = 1000,
    COMMIT  = 500,
    PREFILL = 100,
    DECODE  = 10,
};

// PREFILL and CANCEL are the two valid *external* task types (they mirror
// SPEC §6's two HTTP endpoints). COMMIT and DECODE are scheduler-internal
// follow-ups created after a PREFILL completes (§5.3) -- submitting them
// directly fails the task via on_complete.
enum class task_type : int32_t { PREFILL, DECODE, COMMIT, CANCEL };

// Delivered via radix_task::on_complete once a task closes. There's no HTTP
// layer yet (a later phase), so this callback is the hook a caller (test, or
// eventually radix_http) uses to observe the result -- it stands in for
// SPEC §5.3's inline respond(t).
struct radix_task_result {
    bool ok = false;              // false on error, see `error`
    bool committed = false;
    uint32_t branch_id = 0;       // valid iff committed
    std::vector<llama_token> generated;
    std::string error;

    // Wall-clock time actually spent inside llama_decode() (SPEC §12's
    // throughput metrics), not counting scheduling/queueing overhead or
    // sampling. 0.0 if that phase never ran (e.g. decode_ms for a
    // decode=false request). Tokens/sec is left for the caller to derive
    // (radix_http.cpp) since the raw ms is more broadly useful on its own.
    double prefill_ms = 0.0;
    double decode_ms  = 0.0;
};

struct radix_task {
    task_type     type;
    task_priority priority;

    uint32_t branch_id = 0;   // CANCEL: the branch to delete
    int32_t  parent_id = -1;  // PREFILL: create_branch(parent_id), -1 == new root

    std::vector<llama_token> prompt; // PREFILL: tokens to prefill
    int32_t max_tokens  = -1;        // -1 == unbounded (stop at EOS only)
    float   temperature = 0.0f;      // SPEC §10.1: 0.0 default (greedy, reproducible)
    bool    decode = true;           // PREFILL: start decoding afterwards?
    bool    commit = false;          // on close: commit vs discard

    std::function<void(radix_task_result)> on_complete;   // PREFILL/DECODE/COMMIT closes
    std::function<void(radix_delete_result)> on_deleted;   // CANCEL closes

    // --- scheduler-owned bookkeeping for in-flight tasks; ignore when submitting ---
    llama_seq_id seq_id = -1;
    llama_pos    next_pos = 0;
    llama_token  last_token = LLAMA_TOKEN_NULL;
    uint32_t     n_generated = 0;
    std::vector<llama_token> generated;
    double       prefill_ms = 0.0; // set once, by the single prefill llama_decode() call
    double       decode_ms  = 0.0; // accumulated across every decode-loop tick (one llama_decode() call each)
};

class radix_scheduler {
public:
    radix_scheduler(llama_context * ctx, radix_cache & cache);

    // External entry points, mirroring SPEC §6's two endpoints.
    void submit_task(radix_task task);          // PREFILL (or CANCEL, equivalently to cancel())

    // POST /message/delete. Async (processed on the next step(), same as
    // everything else); on_deleted reports what was actually freed once it
    // runs, so an HTTP handler can block on it exactly like a PREFILL task.
    void cancel(uint32_t branch_id, std::function<void(radix_delete_result)> on_deleted = nullptr);

    // One iteration of the cooperative loop (SPEC §5.3): cancels, pending
    // commits/discards, at most one prefill, then one token for every active
    // decode. Exposed so tests can drive the scheduler deterministically
    // instead of racing a background thread.
    void step();

    // Blocking: calls step() until stop() is called from another thread.
    void run();
    void stop();

    uint32_t n_active_decodes() const;
    uint32_t n_free_seq_ids()   const;
    uint32_t n_warm_branches()  const;

    // True if step() has something to do right now (any queue non-empty or
    // any decode active). Lets a caller running step() in a loop (e.g.
    // radix_http's background thread) avoid busy-spinning when idle without
    // adding latency to real work.
    bool has_pending_work() const;

private:
    void process_cancels();
    void process_commits();
    void process_one_prefill();
    void process_decodes();

    void finish_task(radix_task & task);
    void fail_task(radix_task & task, const std::string & error) const;

    // Pops a free seq_id, or evicts the least-recently-used warm branch if
    // none are free. Returns -1 if there's truly no capacity (all seq_ids
    // are actively decoding). Caller must hold mutex_.
    int32_t reclaim_seq_id_locked();
    void touch_warm_locked(uint32_t branch_id);

    bool decode_tokens(llama_seq_id seq_id, const std::vector<llama_token> & tokens, llama_pos pos_start) const;
    llama_token sample_next(float temperature) const;
    bool should_stop(const radix_task & task, llama_token candidate) const;

    llama_context * ctx_;
    radix_cache &   cache_;
    const llama_vocab * vocab_;

    mutable std::mutex mutex_;
    std::atomic<bool> running_{false};

    std::deque<radix_task> cancel_queue_;
    std::deque<radix_task> commit_queue_;   // closes: decode=false requests (commit=true or false)
    std::deque<radix_task> prefill_queue_;
    std::vector<radix_task> active_decodes_;

    std::vector<llama_seq_id> free_seq_ids_;
    std::unordered_map<uint32_t, llama_seq_id> branch_to_seq_;   // active decodes AND warm committed branches
    std::deque<uint32_t> warm_branches_lru_;                     // committed, idle, evictable; front == oldest
};
