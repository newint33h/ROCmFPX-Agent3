#pragma once

// state_store: fixed-size pool of host-memory slots holding the recurrent
// (Gated DeltaNet) state of one resumable checkpoint each. See SPEC.md §4.4,
// §4.4.1.
//
// save()/load() drive the existing public llama_state_seq_*_ext API with
// LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY. For a hybrid attention+recurrent model
// (llama_memory_hybrid), that flag makes the engine skip the attention KV
// cache entirely and serialize only the recurrent sub-memory -- exactly the
// split SPEC.md §4.4 wants between the fragment pool (attention, handled by
// radix_forest/llama_kv_cache) and state_store (GDN state).

#include <cstddef>
#include <cstdint>
#include <vector>

#include "llama.h"

class state_store {
public:
    // slot_bytes must be large enough to hold one checkpoint's serialized
    // recurrent state (computed by the caller from the model's hparams, or
    // measured once via llama_state_seq_get_size_ext -- SPEC §4.4.1 is
    // explicit that this is an argument, not something state_store derives
    // on its own). n_slots bounds how many resumable checkpoints can be live
    // at once (--state-slots, SPEC §10.5).
    state_store(size_t slot_bytes, uint32_t n_slots);

    // Takes a free slot, or -1 if the pool is full (SPEC §4.4.1).
    int32_t acquire();
    void    release(int32_t slot);

    // Snapshots seq_id's recurrent-only state (read from ctx) into `slot`.
    // Throws if slot is invalid, or if the live state doesn't fit slot_bytes
    // (a --state-slots sizing error, not a runtime condition to recover from).
    void save(int32_t slot, llama_context * ctx, llama_seq_id seq_id);

    // Restores slot's snapshot into dest_seq_id so decode can resume from
    // that checkpoint. Throws if slot is invalid or was never save()'d.
    void load(int32_t slot, llama_context * ctx, llama_seq_id dest_seq_id) const;

    uint32_t free_slots() const;
    size_t   slot_bytes() const { return slot_bytes_; }
    uint32_t n_slots()    const { return n_slots_; }

private:
    size_t   slot_bytes_;
    uint32_t n_slots_;

    std::vector<uint8_t>  data_;       // slot_bytes_ * n_slots_, contiguous
    std::vector<size_t>   used_bytes_; // per-slot: bytes actually written by save()
    std::vector<bool>     saved_;      // per-slot: has save() ever succeeded
    std::vector<uint32_t> free_list_;
};
