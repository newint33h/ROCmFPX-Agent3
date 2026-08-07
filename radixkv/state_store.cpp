#include "state_store.h"

#include <stdexcept>

state_store::state_store(size_t slot_bytes, uint32_t n_slots)
    : slot_bytes_(slot_bytes), n_slots_(n_slots) {
    if (slot_bytes_ == 0) {
        throw std::invalid_argument("state_store: slot_bytes must be > 0");
    }

    data_.resize(slot_bytes_ * n_slots_);
    used_bytes_.assign(n_slots_, 0);
    saved_.assign(n_slots_, false);

    // Fill so that pop_back() hands out slot ids in ascending order.
    free_list_.reserve(n_slots_);
    for (uint32_t i = n_slots_; i-- > 0; ) {
        free_list_.push_back(i);
    }
}

int32_t state_store::acquire() {
    if (free_list_.empty()) {
        return -1;
    }
    const uint32_t slot = free_list_.back();
    free_list_.pop_back();
    saved_[slot]      = false;
    used_bytes_[slot] = 0;
    return static_cast<int32_t>(slot);
}

void state_store::release(int32_t slot) {
    if (slot < 0 || static_cast<uint32_t>(slot) >= n_slots_) {
        throw std::invalid_argument("state_store: invalid slot");
    }
    saved_[slot]      = false;
    used_bytes_[slot] = 0;
    free_list_.push_back(static_cast<uint32_t>(slot));
}

void state_store::save(int32_t slot, llama_context * ctx, llama_seq_id seq_id) {
    if (slot < 0 || static_cast<uint32_t>(slot) >= n_slots_) {
        throw std::invalid_argument("state_store: invalid slot");
    }

    const size_t needed = llama_state_seq_get_size_ext(ctx, seq_id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
    if (needed > slot_bytes_) {
        throw std::runtime_error("state_store: recurrent state does not fit slot_bytes "
                "(--state-slots was sized too small for this model)");
    }

    uint8_t * dst = data_.data() + static_cast<size_t>(slot) * slot_bytes_;
    const size_t written = llama_state_seq_get_data_ext(ctx, dst, slot_bytes_, seq_id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
    if (written == 0 && needed != 0) {
        throw std::runtime_error("state_store: llama_state_seq_get_data_ext failed to write state");
    }

    used_bytes_[slot] = written;
    saved_[slot]      = true;
}

void state_store::load(int32_t slot, llama_context * ctx, llama_seq_id dest_seq_id) const {
    if (slot < 0 || static_cast<uint32_t>(slot) >= n_slots_) {
        throw std::invalid_argument("state_store: invalid slot");
    }
    if (!saved_[slot]) {
        throw std::runtime_error("state_store: slot has no saved state to load");
    }

    const uint8_t * src = data_.data() + static_cast<size_t>(slot) * slot_bytes_;
    const size_t consumed = llama_state_seq_set_data_ext(ctx, src, used_bytes_[slot], dest_seq_id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
    if (consumed != used_bytes_[slot]) {
        throw std::runtime_error("state_store: llama_state_seq_set_data_ext failed to restore state");
    }
}

uint32_t state_store::free_slots() const {
    return static_cast<uint32_t>(free_list_.size());
}
