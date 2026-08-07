#include "radix_forest.h"

#include <algorithm>
#include <stdexcept>

radix_branch::radix_branch(radix_forest & forest, uint32_t node_id)
    : forest_(forest), node_id_(node_id) {}

kv_write_slot radix_branch::alloc(uint32_t n_tokens) {
    return forest_.alloc_for_node(node_id_, n_tokens);
}

std::vector<uint32_t> radix_branch::fragment_chain() const {
    return forest_.fragment_chain(node_id_);
}

radix_forest::radix_forest(uint32_t max_nodes, uint32_t n_fragments, uint32_t fragment_size)
    : max_nodes_(max_nodes), fragment_size_(fragment_size) {
    if (fragment_size_ == 0) {
        throw std::invalid_argument("radix_forest: fragment_size must be > 0");
    }

    // Fill so that pop_back() hands out fragment ids in ascending order.
    free_fragments_.reserve(n_fragments);
    for (uint32_t i = n_fragments; i-- > 0; ) {
        free_fragments_.push_back(i);
    }
}

radix_branch radix_forest::create_branch(int32_t parent_id) {
    std::lock_guard<std::mutex> lock(mutex_);

    if (nodes_.size() >= max_nodes_) {
        throw std::runtime_error("radix_forest: max_nodes exceeded");
    }

    llama_pos pos_start = 0;
    if (parent_id != -1) {
        auto it = nodes_.find(static_cast<uint32_t>(parent_id));
        if (it == nodes_.end()) {
            throw std::invalid_argument("radix_forest: unknown parent_id");
        }
        pos_start = it->second.pos_end;
    }

    const uint32_t node_id = next_node_id_++;

    radix_node node;
    node.node_id   = node_id;
    node.parent_id = parent_id;
    node.pos_start = pos_start;
    node.pos_end   = pos_start;

    nodes_.emplace(node_id, std::move(node));

    if (parent_id == -1) {
        roots_.push_back(node_id);
    } else {
        nodes_.at(static_cast<uint32_t>(parent_id)).children.push_back(node_id);
    }

    return radix_branch(*this, node_id);
}

kv_write_slot radix_forest::alloc_for_node(uint32_t node_id, uint32_t n_tokens) {
    std::lock_guard<std::mutex> lock(mutex_);

    auto it = nodes_.find(node_id);
    if (it == nodes_.end()) {
        throw std::invalid_argument("radix_forest: unknown node_id");
    }
    radix_node & node = it->second;

    kv_write_slot slot;
    slot.n_tokens = n_tokens;

    uint32_t remaining = n_tokens;

    // Top up the last fragment's free space before taking new ones.
    const uint32_t used_in_last = node.n_tokens % fragment_size_;
    if (used_in_last != 0 && remaining > 0) {
        const uint32_t free_in_last = fragment_size_ - used_in_last;
        const uint32_t take = std::min(free_in_last, remaining);
        slot.spans.push_back({ node.fragments.back(), used_in_last, take });
        remaining -= take;
    }

    while (remaining > 0) {
        if (free_fragments_.empty()) {
            throw std::runtime_error("radix_forest: fragment pool exhausted");
        }
        const uint32_t frag_id = free_fragments_.back();
        free_fragments_.pop_back();
        node.fragments.push_back(frag_id);

        const uint32_t take = std::min(fragment_size_, remaining);
        slot.spans.push_back({ frag_id, 0, take });
        remaining -= take;
    }

    node.n_tokens += n_tokens;
    node.pos_end  += static_cast<llama_pos>(n_tokens);

    return slot;
}

radix_delete_result radix_forest::delete_branch(uint32_t branch_id) {
    std::lock_guard<std::mutex> lock(mutex_);

    auto it = nodes_.find(branch_id);
    if (it == nodes_.end()) {
        throw std::invalid_argument("radix_forest: unknown branch_id");
    }
    const int32_t parent_id = it->second.parent_id;

    std::vector<uint32_t> to_delete;
    collect_descendants(branch_id, to_delete);

    radix_delete_result result;
    result.deleted_nodes = to_delete;
    for (uint32_t id : to_delete) {
        auto nit = nodes_.find(id);
        if (nit == nodes_.end()) {
            continue;
        }
        for (uint32_t frag : nit->second.fragments) {
            result.freed_fragments.push_back(frag);
            free_fragments_.push_back(frag);
        }
        if (nit->second.state_slot != -1) {
            result.freed_state_slots.push_back(nit->second.state_slot);
        }
    }

    if (parent_id == -1) {
        roots_.erase(std::remove(roots_.begin(), roots_.end(), branch_id), roots_.end());
    } else {
        auto pit = nodes_.find(static_cast<uint32_t>(parent_id));
        if (pit != nodes_.end()) {
            auto & siblings = pit->second.children;
            siblings.erase(std::remove(siblings.begin(), siblings.end(), branch_id), siblings.end());
        }
    }

    for (uint32_t id : to_delete) {
        nodes_.erase(id);
    }

    return result;
}

void radix_forest::collect_descendants(uint32_t node_id, std::vector<uint32_t> & out) const {
    out.push_back(node_id);
    auto it = nodes_.find(node_id);
    if (it == nodes_.end()) {
        return;
    }
    for (uint32_t child : it->second.children) {
        collect_descendants(child, out);
    }
}

std::vector<const radix_node *> radix_forest::collect_path(uint32_t branch_id) const {
    auto it = nodes_.find(branch_id);
    if (it == nodes_.end()) {
        throw std::invalid_argument("radix_forest: unknown branch_id");
    }

    std::vector<const radix_node *> path; // leaf-first for now
    const radix_node * cur = &it->second;
    while (true) {
        path.push_back(cur);
        if (cur->parent_id == -1) {
            break;
        }
        auto pit = nodes_.find(static_cast<uint32_t>(cur->parent_id));
        if (pit == nodes_.end()) {
            throw std::runtime_error("radix_forest: broken parent chain");
        }
        cur = &pit->second;
    }

    std::reverse(path.begin(), path.end()); // root-first
    return path;
}

std::vector<uint32_t> radix_forest::fragment_chain(uint32_t branch_id) const {
    std::lock_guard<std::mutex> lock(mutex_);

    std::vector<uint32_t> chain;
    for (const radix_node * node : collect_path(branch_id)) {
        chain.insert(chain.end(), node->fragments.begin(), node->fragments.end());
    }
    return chain;
}

std::vector<bool> radix_forest::padding_mask(uint32_t branch_id) const {
    std::lock_guard<std::mutex> lock(mutex_);

    std::vector<bool> mask;
    for (const radix_node * node : collect_path(branch_id)) {
        const uint32_t capacity = static_cast<uint32_t>(node->fragments.size()) * fragment_size_;
        mask.insert(mask.end(), node->n_tokens, true);
        mask.insert(mask.end(), capacity - node->n_tokens, false);
    }
    return mask;
}

void radix_forest::set_state_slot(uint32_t node_id, int32_t slot) {
    std::lock_guard<std::mutex> lock(mutex_);

    auto it = nodes_.find(node_id);
    if (it == nodes_.end()) {
        throw std::invalid_argument("radix_forest: unknown node_id");
    }
    it->second.state_slot = slot;
}

const radix_node * radix_forest::get_node(uint32_t node_id) const {
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = nodes_.find(node_id);
    return it == nodes_.end() ? nullptr : &it->second;
}

std::vector<uint32_t> radix_forest::roots() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return roots_;
}

uint32_t radix_forest::n_nodes() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return static_cast<uint32_t>(nodes_.size());
}

uint32_t radix_forest::n_free_fragments() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return static_cast<uint32_t>(free_fragments_.size());
}
