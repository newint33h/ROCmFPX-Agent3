#pragma once

// RadixKV core data structure — see SPEC.md §3 (bosque radix) and §8.1.
//
// Phase 1 scope: the forest/fragment bookkeeping. No KV tensors are touched
// here (that's llama-kv-cache integration, radixkv/radix_cache.h). Phase 2
// adds state_slot wiring (set_state_slot, delete_branch returning freed
// slots) and the padding mask for partial tails (§4.3); state_store itself
// and the scheduler/HTTP layers still live elsewhere.

#include <cstdint>
#include <mutex>
#include <unordered_map>
#include <vector>

#include "llama.h"

// A checkpoint in the radix forest: KV state up to this point in a branch.
struct radix_node {
    uint32_t node_id  = 0;
    int32_t  parent_id = -1;   // -1 == root (distinct system prompt)

    // Position range contributed by THIS node (not accumulated from the root).
    llama_pos pos_start = 0;
    llama_pos pos_end   = 0;

    std::vector<uint32_t> fragments;    // fragment ids, in position order
    uint32_t n_tokens = 0;              // tokens actually written (<= fragments.size() * fragment_size)

    // For debugging/reconstruction only; not used for prefix matching. Left
    // empty until a caller that has the actual token ids populates it.
    std::vector<llama_token> tokens;

    int32_t state_slot = -1;            // index into state_store (Phase 2), -1 == not snapshotted

    std::vector<uint32_t> children;
};

// One contiguous destination within a single fragment.
struct kv_write_span {
    uint32_t fragment_id;
    uint32_t offset;      // token offset within the fragment
    uint32_t n_tokens;    // tokens landing in this span
};

// Destination for writing the KV of a newly allocated batch. A single alloc()
// call can span several fragments (e.g. a multi-thousand-token prefill), so
// this is an ordered list of spans rather than one (fragment, offset) pair.
struct kv_write_slot {
    std::vector<kv_write_span> spans;
    uint32_t n_tokens = 0;
};

// Result of delete_branch(): everything returned to the free pools so the
// caller (radix_cache) can release the state_store slots too (SPEC §4.4.1).
struct radix_delete_result {
    std::vector<uint32_t> deleted_nodes;       // branch_id + all cascaded descendants (SPEC §6.2)
    std::vector<uint32_t> freed_fragments;
    std::vector<int32_t>  freed_state_slots;   // excludes nodes with state_slot == -1
};

class radix_forest;

// Mutable handle for writing into one branch. Fragments are assigned lazily
// as alloc() is called; create_branch() reserves nothing up front (SPEC §3.3).
class radix_branch {
public:
    radix_branch(radix_forest & forest, uint32_t node_id);

    uint32_t node_id() const { return node_id_; }

    // Reserves space for n_tokens new tokens, taking fragments from the pool
    // only once the node's last fragment is full.
    kv_write_slot alloc(uint32_t n_tokens);

    // Ordered root->node fragment ids needed to attend over this branch.
    std::vector<uint32_t> fragment_chain() const;

private:
    radix_forest & forest_;
    uint32_t node_id_;
};

// Multi-root forest of KV checkpoints backed by a fixed-size fragment pool.
// See SPEC.md §3 and §4.1-§4.3.
class radix_forest {
public:
    radix_forest(uint32_t max_nodes, uint32_t n_fragments, uint32_t fragment_size);

    // parent_id == -1 creates a new root (distinct system prompt / conversation).
    radix_branch create_branch(int32_t parent_id);

    // Deletes branch_id and all its descendants (DFS); returns the freed
    // fragment ids and any state_store slots those nodes held (SPEC §4.4.1).
    radix_delete_result delete_branch(uint32_t branch_id);

    // Ordered root->node fragment ids needed to attend over this branch.
    std::vector<uint32_t> fragment_chain(uint32_t branch_id) const;

    // Same length as fragment_chain(branch_id) * fragment_size: true for
    // positions with real KV data, false for the unwritten tail of any
    // ancestor's (or this node's) last fragment (SPEC §4.3).
    std::vector<bool> padding_mask(uint32_t branch_id) const;

    // Records the state_store slot snapshotted for this checkpoint (SPEC
    // §4.4.1); called by radix_cache::commit(). node_id must exist.
    void set_state_slot(uint32_t node_id, int32_t slot);

    const radix_node * get_node(uint32_t node_id) const;
    std::vector<uint32_t> roots() const;

    uint32_t fragment_size() const { return fragment_size_; }
    uint32_t n_nodes() const;
    uint32_t n_free_fragments() const;

private:
    friend class radix_branch;

    kv_write_slot alloc_for_node(uint32_t node_id, uint32_t n_tokens);
    void collect_descendants(uint32_t node_id, std::vector<uint32_t> & out) const;

    // Root-first list of nodes on the path to branch_id (inclusive). Shared
    // by fragment_chain()/padding_mask() so they agree on traversal order.
    std::vector<const radix_node *> collect_path(uint32_t branch_id) const;

    mutable std::mutex mutex_;

    uint32_t max_nodes_;
    uint32_t fragment_size_;

    std::unordered_map<uint32_t, radix_node> nodes_;
    std::vector<uint32_t> roots_;
    uint32_t next_node_id_ = 0;

    std::vector<uint32_t> free_fragments_;
};
