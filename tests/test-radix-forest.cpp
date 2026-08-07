// RadixKV Phase 1 unit tests: forest/fragment bookkeeping only.
// See SPEC.md §3 (bosque radix), §8.1 (radix_forest.h), §11 (Fase 1).

#include "radix_forest.h"

#undef NDEBUG
#include <algorithm>
#include <cassert>
#include <cstdio>
#include <set>
#include <stdexcept>
#include <thread>
#include <vector>

// ============================================================
// Test 1: multi-root creation
// ============================================================

static int test_multi_root_creation() {
    printf("  multi-root creation... ");

    radix_forest forest(/*max_nodes=*/16, /*n_fragments=*/16, /*fragment_size=*/4);

    auto root_a = forest.create_branch(-1);
    auto root_b = forest.create_branch(-1);

    bool pass = root_a.node_id() != root_b.node_id();
    pass = pass && forest.get_node(root_a.node_id())->parent_id == -1;
    pass = pass && forest.get_node(root_b.node_id())->parent_id == -1;

    auto roots = forest.roots();
    pass = pass && roots.size() == 2;
    pass = pass && std::find(roots.begin(), roots.end(), root_a.node_id()) != roots.end();
    pass = pass && std::find(roots.begin(), roots.end(), root_b.node_id()) != roots.end();

    printf("%s\n", pass ? "ok" : "FAILED");
    return pass ? 0 : 1;
}

// ============================================================
// Test 2: parent/child linkage and pos_start snapshot semantics
// ============================================================

static int test_parent_child_linkage_and_pos_snapshot() {
    printf("  parent/child linkage + pos_start snapshot... ");

    radix_forest forest(16, 16, 4);

    auto root = forest.create_branch(-1);
    root.alloc(5); // root now spans [0, 5)

    auto child = forest.create_branch(root.node_id());

    bool pass = forest.get_node(child.node_id())->parent_id == (int32_t) root.node_id();
    pass = pass && forest.get_node(child.node_id())->pos_start == 5;

    // Child's pos_start is captured at creation time; further writes to the
    // parent must not retroactively move it.
    root.alloc(3); // root now spans [0, 8)
    pass = pass && forest.get_node(child.node_id())->pos_start == 5;
    pass = pass && forest.get_node(root.node_id())->pos_end == 8;

    const auto & parent_children = forest.get_node(root.node_id())->children;
    pass = pass && parent_children.size() == 1 && parent_children[0] == child.node_id();

    printf("%s\n", pass ? "ok" : "FAILED");
    return pass ? 0 : 1;
}

// ============================================================
// Test 3: alloc within a single fragment (top-up behavior)
// ============================================================

static int test_alloc_top_up_same_fragment() {
    printf("  alloc top-up reuses partially-filled fragment... ");

    radix_forest forest(16, 16, /*fragment_size=*/64);
    auto br = forest.create_branch(-1);

    auto s1 = br.alloc(10);
    bool pass = s1.n_tokens == 10;
    pass = pass && s1.spans.size() == 1;
    pass = pass && s1.spans[0].offset == 0 && s1.spans[0].n_tokens == 10;

    auto s2 = br.alloc(5);
    pass = pass && s2.spans.size() == 1;
    pass = pass && s2.spans[0].fragment_id == s1.spans[0].fragment_id;
    pass = pass && s2.spans[0].offset == 10 && s2.spans[0].n_tokens == 5;

    pass = pass && forest.get_node(br.node_id())->fragments.size() == 1;
    pass = pass && forest.get_node(br.node_id())->n_tokens == 15;

    printf("%s\n", pass ? "ok" : "FAILED");
    return pass ? 0 : 1;
}

// ============================================================
// Test 4: a single alloc() spanning multiple fragments
// ============================================================

static int test_alloc_spans_multiple_fragments() {
    printf("  alloc spanning multiple fragments... ");

    radix_forest forest(16, 16, /*fragment_size=*/4);
    auto br = forest.create_branch(-1);

    auto slot = br.alloc(10); // expect fragments of 4, 4, 2

    bool pass = slot.n_tokens == 10;
    pass = pass && slot.spans.size() == 3;
    if (pass) {
        pass = slot.spans[0].offset == 0 && slot.spans[0].n_tokens == 4;
        pass = pass && slot.spans[1].offset == 0 && slot.spans[1].n_tokens == 4;
        pass = pass && slot.spans[2].offset == 0 && slot.spans[2].n_tokens == 2;
        pass = pass && slot.spans[0].fragment_id != slot.spans[1].fragment_id;
        pass = pass && slot.spans[1].fragment_id != slot.spans[2].fragment_id;
    }
    pass = pass && forest.get_node(br.node_id())->fragments.size() == 3;

    printf("%s\n", pass ? "ok" : "FAILED");
    return pass ? 0 : 1;
}

// ============================================================
// Test 5: decode loop (alloc(1) repeatedly) crosses fragment boundaries correctly
// ============================================================

static int test_decode_loop_single_token_allocs() {
    printf("  decode loop (alloc(1) x N) crosses fragment boundaries... ");

    radix_forest forest(16, 16, /*fragment_size=*/4);
    auto br = forest.create_branch(-1);

    std::vector<uint32_t> expected_offsets = { 0, 1, 2, 3, 0, 1, 2, 3, 0 };
    bool pass = true;
    uint32_t prev_frag = UINT32_MAX;
    int new_fragment_count = 0;

    for (size_t i = 0; i < expected_offsets.size(); i++) {
        auto slot = br.alloc(1);
        pass = pass && slot.spans.size() == 1 && slot.spans[0].n_tokens == 1;
        pass = pass && slot.spans[0].offset == expected_offsets[i];
        if (slot.spans[0].fragment_id != prev_frag) {
            new_fragment_count++;
            prev_frag = slot.spans[0].fragment_id;
        }
    }
    // 9 tokens at fragment_size=4 -> ceil(9/4) = 3 fragments used.
    pass = pass && new_fragment_count == 3;
    pass = pass && forest.get_node(br.node_id())->n_tokens == 9;

    printf("%s\n", pass ? "ok" : "FAILED");
    return pass ? 0 : 1;
}

// ============================================================
// Test 6: free-list reuse after delete_branch
// ============================================================

static int test_free_list_reuse_after_delete() {
    printf("  fragment free-list reuse after delete... ");

    radix_forest forest(16, /*n_fragments=*/4, /*fragment_size=*/4);
    auto root = forest.create_branch(-1);

    root.alloc(16); // fills all 4 fragments
    bool pass = forest.n_free_fragments() == 0;

    auto freed = forest.delete_branch(root.node_id());
    pass = pass && freed.freed_fragments.size() == 4;
    pass = pass && forest.n_free_fragments() == 4;
    pass = pass && forest.get_node(root.node_id()) == nullptr;

    // Pool must be usable again after the reset.
    auto root2 = forest.create_branch(-1);
    auto slot = root2.alloc(16);
    pass = pass && slot.spans.size() == 4;
    pass = pass && forest.n_free_fragments() == 0;

    printf("%s\n", pass ? "ok" : "FAILED");
    return pass ? 0 : 1;
}

// ============================================================
// Test 7: cascade delete with no ref-counting (sibling untouched)
// ============================================================

static int test_cascade_delete_no_refcount() {
    printf("  cascade delete (siblings untouched, no ref-count)... ");

    radix_forest forest(16, 16, 4);

    auto root       = forest.create_branch(-1);
    root.alloc(4);
    auto child1     = forest.create_branch(root.node_id());
    child1.alloc(4);
    auto grandchild = forest.create_branch(child1.node_id());
    grandchild.alloc(4);
    auto child2     = forest.create_branch(root.node_id()); // sibling of child1
    child2.alloc(4);

    const uint32_t free_before = forest.n_free_fragments();

    auto freed = forest.delete_branch(child1.node_id());

    // child1 + grandchild each used exactly 1 fragment -> 2 freed.
    bool pass = freed.freed_fragments.size() == 2;
    pass = pass && forest.n_free_fragments() == free_before + 2;

    // root and child2 (and their fragments) must survive untouched.
    pass = pass && forest.get_node(root.node_id()) != nullptr;
    pass = pass && forest.get_node(child2.node_id()) != nullptr;
    pass = pass && forest.get_node(child1.node_id()) == nullptr;
    pass = pass && forest.get_node(grandchild.node_id()) == nullptr;

    const auto & root_children = forest.get_node(root.node_id())->children;
    pass = pass && root_children.size() == 1 && root_children[0] == child2.node_id();

    printf("%s\n", pass ? "ok" : "FAILED");
    return pass ? 0 : 1;
}

// ============================================================
// Test 8: deleting a root removes it from roots()
// ============================================================

static int test_delete_root_updates_roots_list() {
    printf("  deleting a root updates roots()... ");

    radix_forest forest(16, 16, 4);
    auto root_a = forest.create_branch(-1);
    auto root_b = forest.create_branch(-1);

    forest.delete_branch(root_a.node_id());

    auto roots = forest.roots();
    bool pass = roots.size() == 1 && roots[0] == root_b.node_id();

    printf("%s\n", pass ? "ok" : "FAILED");
    return pass ? 0 : 1;
}

// ============================================================
// Test 9: fragment_chain concatenates root->node in order
// ============================================================

static int test_fragment_chain_ordering() {
    printf("  fragment_chain concatenates root->node in order... ");

    radix_forest forest(16, 16, 4);

    auto root       = forest.create_branch(-1);
    auto s_root     = root.alloc(4);
    auto child      = forest.create_branch(root.node_id());
    auto s_child    = child.alloc(4);
    auto grandchild = forest.create_branch(child.node_id());
    auto s_grand    = grandchild.alloc(4);

    auto chain = forest.fragment_chain(grandchild.node_id());

    std::vector<uint32_t> expected = {
        s_root.spans[0].fragment_id,
        s_child.spans[0].fragment_id,
        s_grand.spans[0].fragment_id,
    };

    bool pass = chain == expected;
    pass = pass && grandchild.fragment_chain() == expected;

    printf("%s\n", pass ? "ok" : "FAILED");
    return pass ? 0 : 1;
}

// ============================================================
// Test 10: max_nodes is enforced
// ============================================================

static int test_max_nodes_limit() {
    printf("  max_nodes limit is enforced... ");

    radix_forest forest(/*max_nodes=*/2, 16, 4);
    forest.create_branch(-1);
    forest.create_branch(-1);

    bool threw = false;
    try {
        forest.create_branch(-1);
    } catch (const std::runtime_error &) {
        threw = true;
    }

    printf("%s\n", threw ? "ok" : "FAILED");
    return threw ? 0 : 1;
}

// ============================================================
// Test 11: fragment pool exhaustion is reported, not silently corrupted
// ============================================================

static int test_fragment_pool_exhaustion() {
    printf("  fragment pool exhaustion throws... ");

    radix_forest forest(16, /*n_fragments=*/2, /*fragment_size=*/4);
    auto br = forest.create_branch(-1);

    bool threw = false;
    try {
        br.alloc(9); // needs 3 fragments, only 2 exist
    } catch (const std::runtime_error &) {
        threw = true;
    }

    printf("%s\n", threw ? "ok" : "FAILED");
    return threw ? 0 : 1;
}

// ============================================================
// Test 12: unknown ids raise errors instead of silently doing nothing
// ============================================================

static int test_unknown_id_errors() {
    printf("  unknown ids raise errors... ");

    radix_forest forest(16, 16, 4);
    auto root = forest.create_branch(-1);
    (void) root;

    bool pass = true;

    try {
        forest.create_branch(999);
        pass = false;
    } catch (const std::invalid_argument &) {}

    try {
        forest.delete_branch(999);
        pass = false;
    } catch (const std::invalid_argument &) {}

    try {
        forest.fragment_chain(999);
        pass = false;
    } catch (const std::invalid_argument &) {}

    pass = pass && forest.get_node(999) == nullptr;

    printf("%s\n", pass ? "ok" : "FAILED");
    return pass ? 0 : 1;
}

// ============================================================
// Test 13: concurrent create/delete does not corrupt bookkeeping
// ============================================================

static int test_concurrent_create_delete() {
    printf("  concurrent create/delete stress (mutex sanity)... ");

    radix_forest forest(/*max_nodes=*/100000, /*n_fragments=*/4096, /*fragment_size=*/4);

    const int n_threads = 4;
    const int n_per_thread = 200;
    std::vector<std::thread> threads;

    for (int t = 0; t < n_threads; t++) {
        threads.emplace_back([&forest, n_per_thread]() {
            for (int i = 0; i < n_per_thread; i++) {
                auto br = forest.create_branch(-1);
                br.alloc(4);
                forest.delete_branch(br.node_id());
            }
        });
    }
    for (auto & th : threads) {
        th.join();
    }

    // Every branch created was also deleted, so nothing should be left live,
    // and all fragments must have made it back to the free-list.
    bool pass = forest.n_nodes() == 0;
    pass = pass && forest.n_free_fragments() == 4096;
    pass = pass && forest.roots().empty();

    printf("%s\n", pass ? "ok" : "FAILED");
    return pass ? 0 : 1;
}

// ============================================================
// Test 14: padding_mask marks only the unwritten tail of each node
// ============================================================

static int test_padding_mask() {
    printf("  padding_mask marks unwritten fragment tails... ");

    radix_forest forest(16, 16, /*fragment_size=*/4);

    auto root  = forest.create_branch(-1);
    root.alloc(3); // 1 fragment, 3/4 used -> tail padding of 1
    auto child = forest.create_branch(root.node_id());
    child.alloc(8); // 2 fragments, fully used -> no padding

    auto mask = forest.padding_mask(child.node_id());

    std::vector<bool> expected = { true, true, true, false, true, true, true, true, true, true, true, true };
    bool pass = mask == expected;

    printf("%s\n", pass ? "ok" : "FAILED");
    return pass ? 0 : 1;
}

// ============================================================
// Test 15: set_state_slot is recorded and surfaced by delete_branch
// ============================================================

static int test_state_slot_wiring() {
    printf("  set_state_slot recorded on the node and freed on delete... ");

    radix_forest forest(16, 16, 4);

    auto root  = forest.create_branch(-1);
    root.alloc(4);
    auto child = forest.create_branch(root.node_id());
    child.alloc(4);

    bool pass = forest.get_node(root.node_id())->state_slot == -1;

    forest.set_state_slot(root.node_id(), 7);
    forest.set_state_slot(child.node_id(), 9);
    pass = pass && forest.get_node(root.node_id())->state_slot == 7;
    pass = pass && forest.get_node(child.node_id())->state_slot == 9;

    auto freed = forest.delete_branch(root.node_id());
    pass = pass && freed.freed_state_slots.size() == 2;
    pass = pass && std::find(freed.freed_state_slots.begin(), freed.freed_state_slots.end(), 7)
                       != freed.freed_state_slots.end();
    pass = pass && std::find(freed.freed_state_slots.begin(), freed.freed_state_slots.end(), 9)
                       != freed.freed_state_slots.end();

    bool threw = false;
    try {
        forest.set_state_slot(999, 0);
    } catch (const std::invalid_argument &) {
        threw = true;
    }
    pass = pass && threw;

    printf("%s\n", pass ? "ok" : "FAILED");
    return pass ? 0 : 1;
}

// ============================================================
// Main
// ============================================================

int main(void) {
    printf("RadixKV Phase 1 tests (radix_forest)\n");
    printf("=====================================\n\n");

    int n_fail = 0;
    int n_total = 0;

    auto run = [&](int (*fn)()) {
        n_fail  += fn();
        n_total += 1;
    };

    run(test_multi_root_creation);
    run(test_parent_child_linkage_and_pos_snapshot);
    run(test_alloc_top_up_same_fragment);
    run(test_alloc_spans_multiple_fragments);
    run(test_decode_loop_single_token_allocs);
    run(test_free_list_reuse_after_delete);
    run(test_cascade_delete_no_refcount);
    run(test_delete_root_updates_roots_list);
    run(test_fragment_chain_ordering);
    run(test_max_nodes_limit);
    run(test_fragment_pool_exhaustion);
    run(test_unknown_id_errors);
    run(test_concurrent_create_delete);
    run(test_padding_mask);
    run(test_state_slot_wiring);

    printf("\n=====================================\n");
    printf("%d/%d tests passed\n", n_total - n_fail, n_total);

    return n_fail > 0 ? 1 : 0;
}
