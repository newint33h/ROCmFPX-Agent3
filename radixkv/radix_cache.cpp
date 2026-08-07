#include "radix_cache.h"

#include "llama-kv-cache.h"
#include "state_store.h"

#include <stdexcept>

radix_cache::radix_cache(llama_context * ctx, llama_kv_cache & kv_cache, radix_forest & forest, state_store & states)
    : ctx_(ctx), kv_cache_(kv_cache), forest_(forest), states_(states) {}

radix_branch radix_cache::create_branch(int32_t parent_id) {
    auto br = forest_.create_branch(parent_id);
    temporary_.insert(br.node_id());
    return br;
}

void radix_cache::commit(uint32_t branch_id, llama_seq_id seq_id) {
    if (temporary_.find(branch_id) == temporary_.end()) {
        throw std::invalid_argument("radix_cache: commit() on a branch that isn't temporary");
    }

    const int32_t slot = states_.acquire();
    if (slot < 0) {
        throw std::runtime_error("radix_cache: no free state_store slots; harness must delete branches and retry");
    }

    states_.save(slot, ctx_, seq_id);
    forest_.set_state_slot(branch_id, slot);

    temporary_.erase(branch_id);
}

void radix_cache::resume(uint32_t branch_id, llama_seq_id seq_id) const {
    const radix_node * node = forest_.get_node(branch_id);
    if (node == nullptr) {
        throw std::invalid_argument("radix_cache: resume() on an unknown branch");
    }
    if (node->state_slot < 0) {
        throw std::runtime_error("radix_cache: branch has no snapshotted state to resume from");
    }

    states_.load(node->state_slot, ctx_, seq_id);
}

radix_delete_result radix_cache::delete_branch(uint32_t branch_id) {
    auto freed = forest_.delete_branch(branch_id);
    for (int32_t slot : freed.freed_state_slots) {
        states_.release(slot);
    }
    temporary_.erase(branch_id);
    return freed;
}

kv_write_slot radix_cache::alloc(uint32_t branch_id, uint32_t n_tokens) {
    radix_branch br(forest_, branch_id);
    return br.alloc(n_tokens);
}

bool radix_cache::is_temporary(uint32_t branch_id) const {
    return temporary_.find(branch_id) != temporary_.end();
}

ggml_tensor * radix_cache::get_k_fragmented(ggml_context * ctx, int32_t il, const std::vector<uint32_t> & fragment_ids) const {
    return kv_cache_.get_k_fragmented(ctx, il, fragment_ids);
}

ggml_tensor * radix_cache::get_v_fragmented(ggml_context * ctx, int32_t il, const std::vector<uint32_t> & fragment_ids) const {
    return kv_cache_.get_v_fragmented(ctx, il, fragment_ids);
}
