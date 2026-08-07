// RadixKV Phase 4 integration test: radix_http_server, driven by a real
// httplib::Client against a real (tiny, downloaded) model+context. See
// SPEC.md §6, §8.4, §11 (Fase 4).
//
// This is one flowing scenario (not independent test functions) because it
// exercises one running server through a realistic sequence of requests,
// threading branch_ids returned by earlier steps into later ones -- exactly
// how a harness would actually use these two endpoints.

#include "arg.h"
#include "common.h"
#include "llama-kv-cache.h"
#include "llama.h"
#include "radix_cache.h"
#include "radix_forest.h"
#include "radix_http.h"
#include "radix_scheduler.h"
#include "state_store.h"

#include <cpp-httplib/httplib.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <thread>

using json = nlohmann::ordered_json;

static const int TEST_PORT = 18337;

// See tests/test-radix-scheduler.cpp for why this measures against a
// throwaway decode instead of an empty sequence. Unlike that file, requests
// here go through the *real* chat-template pipeline (apply_chat_template_and_tokenize),
// and this tiny non-instruction-tuned model falls back to a verbose ChatML
// template -- ~150 tokens comfortably covers the real per-branch token
// counts (raw content + template boilerplate + resumed history) this test
// produces.
static size_t measure_slot_bytes(llama_context * ctx) {
    llama_memory_clear(llama_get_memory(ctx), true);

    const int n_measure = 150;
    llama_batch batch = llama_batch_init(n_measure, 0, 1);
    batch.n_tokens = 0;
    for (int i = 0; i < n_measure; i++) {
        const int idx = batch.n_tokens;
        batch.token[idx]     = 1;
        batch.pos[idx]       = i;
        batch.n_seq_id[idx]  = 1;
        batch.seq_id[idx][0] = 0;
        batch.logits[idx]    = (i == n_measure - 1) ? 1 : 0;
        batch.n_tokens++;
    }
    llama_decode(ctx, batch);
    llama_batch_free(batch);

    const size_t size = llama_state_seq_get_size_ext(ctx, 0, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
    llama_memory_clear(llama_get_memory(ctx), true);
    return size + size / 2;
}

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
    llama_model *   model = init->model();
    llama_context * ctx   = init->context();

    radix_forest forest(64, 64, 4);
    state_store  states(measure_slot_bytes(ctx), 8);
    radix_cache  cache(ctx, *static_cast<llama_kv_cache *>(llama_get_memory(ctx)), forest, states);
    radix_scheduler sched(ctx, cache);

    std::unique_ptr<radix_http_server> server;
    try {
        server = std::make_unique<radix_http_server>(sched, forest, model, TEST_PORT);
    } catch (const std::exception & e) {
        fprintf(stderr, "failed to start radix_http_server: %s\n", e.what());
        return 1;
    }

    std::thread server_thread([&] { server->start(); });
    std::this_thread::sleep_for(std::chrono::milliseconds(50));

    httplib::Client cli("127.0.0.1", TEST_PORT);
    cli.set_connection_timeout(5);
    cli.set_read_timeout(20);

    printf("RadixKV Phase 4 tests (radix_http)\n");
    printf("===================================\n\n");

    int n_fail = 0;
    int n_total = 0;
    auto check = [&](const char * name, bool cond) {
        n_total++;
        n_fail += cond ? 0 : 1;
        printf("  %s... %s\n", name, cond ? "ok" : "FAILED");
    };

    auto post = [&](const std::string & path, const json & body) {
        return cli.Post(path, body.dump(), "application/json");
    };
    auto post_raw = [&](const std::string & path, const std::string & raw_body) {
        return cli.Post(path, raw_body, "application/json");
    };

    uint32_t branch_a = 0;
    uint32_t branch_b = 0;
    uint32_t branch_c = 0;

    // 1. decode=true, commit=true: full response shape.
    {
        json body = { { "messages", json::array({ { {"role", "user"}, {"content", "hi"} } }) },
                       { "max_tokens", 5 } };
        auto res = post("/message?commit=true&decode=true", body);

        bool ok = res && res->status == 200;
        json parsed;
        if (ok) {
            try { parsed = json::parse(res->body); } catch (const std::exception &) { ok = false; }
        }
        ok = ok && parsed.value("committed", false);
        ok = ok && parsed.contains("branch_id");
        ok = ok && parsed.contains("message") && parsed["message"].value("role", "") == "assistant";
        ok = ok && parsed["message"].contains("content");
        ok = ok && parsed.value("tokens_generated", -1) >= 1;
        ok = ok && parsed.contains("usage")
                && parsed["usage"].value("prefill_tokens", 0) > 0
                && parsed["usage"].value("fragments_allocated", 0) > 0;

        if (ok) branch_a = parsed["branch_id"].get<uint32_t>();
        check("POST /message decode=true,commit=true returns full shape", ok);

        // Tokens/sec metrics (SPEC §12): raw ms + derived rate for both phases.
        bool metrics_ok = ok
                && parsed["usage"].value("prefill_ms", -1.0) > 0.0
                && parsed["usage"].value("prefill_tokens_per_second", -1.0) > 0.0
                && parsed["usage"].value("decode_ms", -1.0) > 0.0
                && parsed["usage"].value("decode_tokens_per_second", -1.0) > 0.0;
        check("POST /message usage reports prefill/decode tokens-per-second", metrics_ok);
    }

    // 1b. enable_thinking=false must be accepted and not break the pipeline.
    // The tiny test model has no <think> chat-template branch to actually
    // exercise, so this only proves the field is plumbed through safely --
    // the real effect (verified manually against CHADROCK-35B) is that it
    // suppresses the model's <think>...</think> preamble entirely.
    {
        json body = { { "messages", json::array({ { {"role", "user"}, {"content", "hi"} } }) },
                       { "max_tokens", 5 }, { "enable_thinking", false } };
        auto res = post("/message?decode=true", body);
        check("POST /message accepts enable_thinking=false", res && res->status == 200);
    }

    // 2. decode=false, commit=true: prefill-only.
    {
        json body = { { "messages", json::array({ { {"role", "user"}, {"content", "prep"} } }) } };
        auto res = post("/message?commit=true&decode=false", body);

        bool ok = res && res->status == 200;
        json parsed;
        if (ok) {
            try { parsed = json::parse(res->body); } catch (const std::exception &) { ok = false; }
        }
        ok = ok && parsed.value("committed", false);
        ok = ok && parsed.contains("branch_id");
        ok = ok && parsed.contains("tokens_prefilled") && !parsed.contains("message");

        if (ok) branch_b = parsed["branch_id"].get<uint32_t>();
        check("POST /message decode=false,commit=true prefills only", ok);

        // No decode happened, so only prefill's tokens-per-second should be reported.
        bool metrics_ok = ok
                && parsed["usage"].value("prefill_tokens_per_second", -1.0) > 0.0
                && !parsed["usage"].contains("decode_tokens_per_second");
        check("POST /message decode=false usage reports prefill-only tokens-per-second", metrics_ok);
    }

    // 3. decode=true, commit=false: no branch_id in the response (SPEC §6.1).
    {
        json body = { { "messages", json::array({ { {"role", "user"}, {"content", "explore"} } }) },
                       { "max_tokens", 4 } };
        auto res = post("/message?decode=true", body); // commit omitted -> defaults to false

        bool ok = res && res->status == 200;
        json parsed;
        if (ok) {
            try { parsed = json::parse(res->body); } catch (const std::exception &) { ok = false; }
        }
        ok = ok && !parsed.value("committed", true);
        ok = ok && !parsed.contains("branch_id");

        check("POST /message decode=true,commit=false omits branch_id", ok);
    }

    // 4. Resume from branch_b (warm parent) via the branch_id query param.
    {
        json body = { { "messages", json::array({ { {"role", "user"}, {"content", "continue"} } }) },
                       { "max_tokens", 3 } };
        auto res = post("/message?branch_id=" + std::to_string(branch_b) + "&commit=true&decode=true", body);

        bool ok = res && res->status == 200;
        json parsed;
        if (ok) {
            try { parsed = json::parse(res->body); } catch (const std::exception &) { ok = false; }
        }
        ok = ok && parsed.value("committed", false);
        ok = ok && parsed.contains("branch_id");

        if (ok) branch_c = parsed["branch_id"].get<uint32_t>();
        check("POST /message?branch_id=<warm parent> resumes successfully", ok);
    }

    // 5. Resuming from an unknown branch_id fails clearly.
    {
        json body = { { "messages", json::array({ { {"role", "user"}, {"content", "x"} } }) } };
        auto res = post("/message?branch_id=999999&decode=true", body);

        bool ok = res && res->status == 500;
        json parsed;
        if (ok) {
            try { parsed = json::parse(res->body); } catch (const std::exception &) { ok = false; }
        }
        ok = ok && parsed.contains("error");

        check("POST /message with unknown branch_id fails with 500 + error", ok);
    }

    // 6. Malformed JSON body -> 400.
    {
        auto res = post_raw("/message", "{not valid json");
        check("POST /message with malformed JSON returns 400", res && res->status == 400);
    }

    // 7. Missing "messages" field -> 400.
    {
        auto res = post("/message", json::object());
        check("POST /message without \"messages\" returns 400", res && res->status == 400);
    }

    // 8. Delete branch_a.
    {
        auto res = cli.Post(("/message/delete?branch_id=" + std::to_string(branch_a)).c_str());

        bool ok = res && res->status == 200;
        json parsed;
        if (ok) {
            try { parsed = json::parse(res->body); } catch (const std::exception &) { ok = false; }
        }
        ok = ok && parsed.contains("deleted_branches")
                && std::find(parsed["deleted_branches"].begin(), parsed["deleted_branches"].end(), branch_a)
                       != parsed["deleted_branches"].end();
        ok = ok && parsed.value("freed_fragments", 0) >= 1;

        check("POST /message/delete?branch_id=<a> deletes it and reports freed fragments", ok);
    }

    // 9. Deleting the same branch again is idempotent: nothing to free, no error.
    {
        auto res = cli.Post(("/message/delete?branch_id=" + std::to_string(branch_a)).c_str());

        bool ok = res && res->status == 200;
        json parsed;
        if (ok) {
            try { parsed = json::parse(res->body); } catch (const std::exception &) { ok = false; }
        }
        ok = ok && parsed.value("deleted_branches", json::array()).empty();
        ok = ok && parsed.value("freed_fragments", -1) == 0;

        check("POST /message/delete on an already-deleted branch is idempotent", ok);
    }

    // 10. Delete everything: branch_b (root) cascades to branch_c (its child).
    {
        auto res = cli.Post("/message/delete");

        bool ok = res && res->status == 200;
        json parsed;
        if (ok) {
            try { parsed = json::parse(res->body); } catch (const std::exception &) { ok = false; }
        }
        auto & deleted = parsed["deleted_branches"];
        ok = ok && std::find(deleted.begin(), deleted.end(), branch_b) != deleted.end();
        ok = ok && std::find(deleted.begin(), deleted.end(), branch_c) != deleted.end();

        check("POST /message/delete (no branch_id) cascades root+child", ok);
    }

    server->stop();
    server_thread.join();

    printf("\n===================================\n");
    printf("%d/%d tests passed\n", n_total - n_fail, n_total);

    return n_fail > 0 ? 1 : 0;
}
