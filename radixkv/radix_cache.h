#pragma once

// radix_cache: ties a fragment-addressed llama_kv_cache + radix_forest +
// state_store together and owns the temporary/committed lifecycle from
// SPEC.md §3.4 and §8.2: every branch starts temporary; commit() snapshots
// its recurrent state and makes it permanent; delete_branch() (whether
// called on a temporary or a committed branch) tears it down and returns
// both its fragments and any state_store slot to their pools.

#include <cstdint>
#include <unordered_set>
#include <vector>

#include "llama.h"
#include "radix_forest.h"

class llama_kv_cache;
class state_store;
struct ggml_context;
struct ggml_tensor;

class radix_cache {
public:
    radix_cache(llama_context * ctx, llama_kv_cache & kv_cache, radix_forest & forest, state_store & states);

    // Wraps radix_forest::create_branch, tracking the result as temporary (§3.4).
    radix_branch create_branch(int32_t parent_id);

    // Snapshots seq_id's recurrent state into a new state_store slot and makes
    // branch_id permanent. Throws if branch_id isn't temporary, or if
    // state_store has no free slots (the harness must delete branches and
    // retry -- SPEC §10.5 explicitly rules out automatic eviction).
    void commit(uint32_t branch_id, llama_seq_id seq_id);

    // Restores branch_id's snapshotted recurrent state into seq_id so decode
    // can resume from that checkpoint. Throws if branch_id has no state_slot
    // (never committed, or committed with decode=false and no decode ever ran
    // the recurrent layers for it).
    void resume(uint32_t branch_id, llama_seq_id seq_id) const;

    // Deletes branch_id and all its descendants: returns their fragments to
    // the pool and releases any state_store slots they held. Works on both
    // temporary and committed branches (SPEC §6.2 "borrado en cascada").
    // Returns what was freed so callers (e.g. the /message/delete handler)
    // can report freed_fragments/freed_vram_bytes accurately.
    radix_delete_result delete_branch(uint32_t branch_id);

    bool is_temporary(uint32_t branch_id) const;

    // Reserves space for n_tokens new tokens in branch_id's fragment chain
    // (SPEC §3.3). The scheduler calls this after every real prefill/decode
    // step so the forest's bookkeeping (fragment_chain, padding_mask, usage
    // reporting) tracks what was actually decoded, even though attention
    // itself doesn't read from these fragments yet (see radix_scheduler.h).
    kv_write_slot alloc(uint32_t branch_id, uint32_t n_tokens);

    // Pass-throughs to the underlying llama_kv_cache (SPEC §4.2).
    ggml_tensor * get_k_fragmented(ggml_context * ctx, int32_t il, const std::vector<uint32_t> & fragment_ids) const;
    ggml_tensor * get_v_fragmented(ggml_context * ctx, int32_t il, const std::vector<uint32_t> & fragment_ids) const;

private:
    llama_context * ctx_;
    llama_kv_cache & kv_cache_;
    radix_forest &   forest_;
    state_store &    states_;

    std::unordered_set<uint32_t> temporary_;
};
