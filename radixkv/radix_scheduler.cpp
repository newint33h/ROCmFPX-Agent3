#include "radix_scheduler.h"

#include "radix_cache.h"

#include <algorithm>
#include <chrono>
#include <random>

namespace {
double elapsed_ms_since(const std::chrono::steady_clock::time_point & t0) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}
} // namespace

radix_scheduler::radix_scheduler(llama_context * ctx, radix_cache & cache)
    : ctx_(ctx), cache_(cache), vocab_(llama_model_get_vocab(llama_get_model(ctx))) {
    const uint32_t n_seq_max = llama_n_seq_max(ctx);
    free_seq_ids_.reserve(n_seq_max);
    for (llama_seq_id s = static_cast<llama_seq_id>(n_seq_max); s-- > 0; ) {
        free_seq_ids_.push_back(s);
    }
}

void radix_scheduler::submit_task(radix_task task) {
    switch (task.type) {
        case task_type::PREFILL:
            task.priority = task_priority::PREFILL;
            {
                std::lock_guard<std::mutex> lock(mutex_);
                prefill_queue_.push_back(std::move(task));
            }
            return;
        case task_type::CANCEL:
            task.priority = task_priority::CANCEL;
            {
                std::lock_guard<std::mutex> lock(mutex_);
                cancel_queue_.push_back(std::move(task));
            }
            return;
        case task_type::COMMIT:
        case task_type::DECODE:
            break; // not a valid external entry point, see header comment
    }
    fail_task(task, "submit_task: COMMIT/DECODE are scheduler-internal follow-up "
            "task types, not valid external submissions");
}

void radix_scheduler::cancel(uint32_t branch_id, std::function<void(radix_delete_result)> on_deleted) {
    radix_task task;
    task.type       = task_type::CANCEL;
    task.priority   = task_priority::CANCEL;
    task.branch_id  = branch_id;
    task.on_deleted = std::move(on_deleted);

    std::lock_guard<std::mutex> lock(mutex_);
    cancel_queue_.push_back(std::move(task));
}

void radix_scheduler::step() {
    process_cancels();
    process_commits();
    process_one_prefill();
    process_decodes();
}

void radix_scheduler::run() {
    running_.store(true, std::memory_order_relaxed);
    while (running_.load(std::memory_order_relaxed)) {
        step();
    }
}

void radix_scheduler::stop() {
    running_.store(false, std::memory_order_relaxed);
}

uint32_t radix_scheduler::n_active_decodes() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return static_cast<uint32_t>(active_decodes_.size());
}

uint32_t radix_scheduler::n_free_seq_ids() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return static_cast<uint32_t>(free_seq_ids_.size());
}

uint32_t radix_scheduler::n_warm_branches() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return static_cast<uint32_t>(warm_branches_lru_.size());
}

bool radix_scheduler::has_pending_work() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return !cancel_queue_.empty() || !commit_queue_.empty() || !prefill_queue_.empty() || !active_decodes_.empty();
}

// ============================================================
// Seq-id pool: free list first, then LRU-evict a warm committed branch.
// ============================================================

int32_t radix_scheduler::reclaim_seq_id_locked() {
    if (!free_seq_ids_.empty()) {
        const llama_seq_id s = free_seq_ids_.back();
        free_seq_ids_.pop_back();
        return s;
    }
    if (!warm_branches_lru_.empty()) {
        const uint32_t victim = warm_branches_lru_.front();
        warm_branches_lru_.pop_front();

        auto it = branch_to_seq_.find(victim);
        const llama_seq_id s = it->second;
        branch_to_seq_.erase(it);

        llama_memory_seq_rm(llama_get_memory(ctx_), s, -1, -1);
        return s;
    }
    return -1;
}

void radix_scheduler::touch_warm_locked(uint32_t branch_id) {
    auto it = std::find(warm_branches_lru_.begin(), warm_branches_lru_.end(), branch_id);
    if (it != warm_branches_lru_.end()) {
        warm_branches_lru_.erase(it);
        warm_branches_lru_.push_back(branch_id);
    }
}

// ============================================================
// Priority tier 1: cancellations (SPEC §5.2-§5.3)
// ============================================================

void radix_scheduler::process_cancels() {
    std::deque<radix_task> cancels;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        cancels.swap(cancel_queue_);
    }

    for (auto & t : cancels) {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            auto it = branch_to_seq_.find(t.branch_id);
            if (it != branch_to_seq_.end()) {
                // Only a warm (committed, idle) branch can be found here --
                // an actively-decoding branch's id isn't known to any
                // external caller yet, so it can never be a cancel target.
                llama_memory_seq_rm(llama_get_memory(ctx_), it->second, -1, -1);
                free_seq_ids_.push_back(it->second);
                branch_to_seq_.erase(it);

                auto lru_it = std::find(warm_branches_lru_.begin(), warm_branches_lru_.end(), t.branch_id);
                if (lru_it != warm_branches_lru_.end()) {
                    warm_branches_lru_.erase(lru_it);
                }
            }
        }

        radix_delete_result freed;
        try {
            freed = cache_.delete_branch(t.branch_id);
        } catch (const std::exception &) {
            // Unknown or already-deleted branch_id: DELETE is idempotent,
            // `freed` just stays empty -- on_deleted must still fire so a
            // caller blocking on it (e.g. an HTTP handler) doesn't hang.
        }

        if (t.on_deleted) {
            t.on_deleted(std::move(freed));
        }
    }
}

// ============================================================
// Priority tier 2: closing non-decoding requests (decode=false, whether
// commit=true or commit=false) and completed/failed decodes.
// ============================================================

void radix_scheduler::process_commits() {
    std::deque<radix_task> commits;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        commits.swap(commit_queue_);
    }

    for (auto & t : commits) {
        finish_task(t);
    }
}

void radix_scheduler::finish_task(radix_task & task) {
    bool committed = false;
    std::string commit_error;

    if (task.commit) {
        try {
            cache_.commit(task.branch_id, task.seq_id);
            committed = true;
        } catch (const std::exception & e) {
            commit_error = e.what();
        }
    }

    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (committed) {
            // Keep the seq_id warm/resumable (SPEC §4.4.1's checkpoint is
            // saved; the attention KV bridge in this phase relies on the
            // seq_id itself staying alive until something evicts it).
            warm_branches_lru_.push_back(task.branch_id);
        } else {
            llama_memory_seq_rm(llama_get_memory(ctx_), task.seq_id, -1, -1);
            free_seq_ids_.push_back(task.seq_id);
            branch_to_seq_.erase(task.branch_id);
        }
    }

    if (!committed) {
        cache_.delete_branch(task.branch_id);
    }

    if (task.on_complete) {
        radix_task_result result;
        result.ok         = commit_error.empty();
        result.committed  = committed;
        result.branch_id  = committed ? task.branch_id : 0;
        result.generated  = std::move(task.generated);
        result.error      = commit_error;
        result.prefill_ms = task.prefill_ms;
        result.decode_ms  = task.decode_ms;
        task.on_complete(std::move(result));
    }
}

void radix_scheduler::fail_task(radix_task & task, const std::string & error) const {
    if (task.on_complete) {
        radix_task_result result;
        result.ok    = false;
        result.error = error;
        task.on_complete(std::move(result));
    }
}

// ============================================================
// Priority tier 3: exactly one prefill per tick (SPEC §5.3, "regla de oro")
// ============================================================

void radix_scheduler::process_one_prefill() {
    std::unique_lock<std::mutex> lock(mutex_);
    if (prefill_queue_.empty()) {
        return;
    }

    if (prefill_queue_.front().parent_id != -1) {
        const uint32_t pid = static_cast<uint32_t>(prefill_queue_.front().parent_id);
        if (branch_to_seq_.find(pid) == branch_to_seq_.end()) {
            radix_task task = std::move(prefill_queue_.front());
            prefill_queue_.pop_front();
            lock.unlock();
            fail_task(task, "parent branch has no live KV to resume from "
                    "(fragment-based resume is not wired into decode yet)");
            return;
        }
    }

    const int32_t seq_id = reclaim_seq_id_locked();
    if (seq_id < 0) {
        return; // no capacity right now; leave it queued and try again next tick
    }

    radix_task task = std::move(prefill_queue_.front());
    prefill_queue_.pop_front();

    llama_seq_id parent_seq = -1;
    if (task.parent_id != -1) {
        parent_seq = branch_to_seq_.at(static_cast<uint32_t>(task.parent_id));
        touch_warm_locked(static_cast<uint32_t>(task.parent_id));
    }

    lock.unlock();

    llama_pos pos_start = 0;
    if (parent_seq != -1) {
        llama_memory_t mem = llama_get_memory(ctx_);
        pos_start = llama_memory_seq_pos_max(mem, parent_seq) + 1;
        llama_memory_seq_cp(mem, parent_seq, seq_id, 0, -1);
    }

    radix_branch br = cache_.create_branch(task.parent_id);
    task.branch_id = br.node_id();
    task.seq_id    = seq_id;

    {
        std::lock_guard<std::mutex> lk(mutex_);
        branch_to_seq_[task.branch_id] = seq_id;
    }

    const auto prefill_t0 = std::chrono::steady_clock::now();
    bool prefill_ok = decode_tokens(seq_id, task.prompt, pos_start);
    task.prefill_ms = elapsed_ms_since(prefill_t0);
    const char * prefill_error = "prefill llama_decode failed";
    if (prefill_ok && !task.prompt.empty()) {
        try {
            cache_.alloc(task.branch_id, static_cast<uint32_t>(task.prompt.size()));
        } catch (const std::exception &) {
            prefill_ok = false; // fragment pool exhausted: treat like a failed prefill
            prefill_error = "radix fragment pool exhausted during prefill";
        }
    }

    if (!prefill_ok) {
        {
            std::lock_guard<std::mutex> lk(mutex_);
            free_seq_ids_.push_back(seq_id);
            branch_to_seq_.erase(task.branch_id);
        }
        cache_.delete_branch(task.branch_id);
        fail_task(task, prefill_error);
        return;
    }

    task.next_pos = pos_start + static_cast<llama_pos>(task.prompt.size());

    if (!task.decode) {
        std::lock_guard<std::mutex> lk(mutex_);
        commit_queue_.push_back(std::move(task));
        return;
    }

    const llama_token c0 = sample_next(task.temperature);
    if (should_stop(task, c0)) {
        finish_task(task);
        return;
    }

    task.last_token = c0;
    std::lock_guard<std::mutex> lk(mutex_);
    active_decodes_.push_back(std::move(task));
}

// ============================================================
// Priority tier 4: one token for every active decode (SPEC §5.3-§5.4)
// ============================================================

void radix_scheduler::process_decodes() {
    std::vector<radix_task> current;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        current.swap(active_decodes_);
    }

    for (auto & task : current) {
        const auto decode_t0 = std::chrono::steady_clock::now();
        const bool decode_ok = decode_tokens(task.seq_id, { task.last_token }, task.next_pos);
        task.decode_ms += elapsed_ms_since(decode_t0);

        if (!decode_ok) {
            task.commit = false; // can't trust a partially-failed KV state to be resumable
            finish_task(task);
            continue;
        }

        try {
            cache_.alloc(task.branch_id, 1);
        } catch (const std::exception &) {
            task.commit = false; // fragment pool exhausted: can't keep tracking this branch's growth
            finish_task(task);
            continue;
        }

        task.generated.push_back(task.last_token);
        task.n_generated++;
        task.next_pos++;

        const llama_token next = sample_next(task.temperature);
        if (should_stop(task, next)) {
            finish_task(task);
        } else {
            task.last_token = next;
            std::lock_guard<std::mutex> lock(mutex_);
            active_decodes_.push_back(std::move(task));
        }
    }
}

// ============================================================
// Decode/sampling primitives
// ============================================================

bool radix_scheduler::decode_tokens(llama_seq_id seq_id, const std::vector<llama_token> & tokens, llama_pos pos_start) const {
    if (tokens.empty()) {
        return true;
    }

    llama_batch batch = llama_batch_init(static_cast<int32_t>(tokens.size()), 0, 1);
    batch.n_tokens = 0;
    for (size_t i = 0; i < tokens.size(); i++) {
        const int32_t idx = batch.n_tokens;
        batch.token[idx]     = tokens[i];
        batch.pos[idx]       = pos_start + static_cast<llama_pos>(i);
        batch.n_seq_id[idx]  = 1;
        batch.seq_id[idx][0] = seq_id;
        batch.logits[idx]    = (i + 1 == tokens.size()) ? 1 : 0;
        batch.n_tokens++;
    }

    const int rc = llama_decode(ctx_, batch);
    llama_batch_free(batch);
    return rc == 0;
}

llama_token radix_scheduler::sample_next(float temperature) const {
    // SPEC §10.1: temperature 0.0 (greedy, stateless) is the reproducible
    // default. Non-zero temperature builds a fresh dist sampler per call
    // rather than a persistent per-task RNG stream -- simple and correct,
    // just not a proper continuous RNG across steps; a refinement for later.
    llama_sampler * smpl = temperature <= 0.0f
        ? llama_sampler_init_greedy()
        : llama_sampler_init_dist(std::random_device{}());

    const llama_token tok = llama_sampler_sample(smpl, ctx_, -1);
    llama_sampler_free(smpl);
    return tok;
}

bool radix_scheduler::should_stop(const radix_task & task, llama_token candidate) const {
    if (llama_vocab_is_eog(vocab_, candidate)) {
        return true;
    }
    if (task.max_tokens >= 0 && static_cast<int32_t>(task.n_generated) >= task.max_tokens) {
        return true;
    }
    return false;
}
