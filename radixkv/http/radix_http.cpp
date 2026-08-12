#include "radix_http.h"

#include <cpp-httplib/httplib.h>
#include <nlohmann/json.hpp>

#include "common.h"
#include "llama-hparams.h"
#include "llama-model.h"
#include "radix_forest.h"
#include "radix_scheduler.h"

#include <chrono>
#include <future>
#include <stdexcept>
#include <string>
#include <vector>

using json = nlohmann::ordered_json;

// SPEC §8.4's apply_chat_template as a free function -- see radix_http.h for why.
//
// enable_thinking mirrors llama-server's `--reasoning on/off` (SPEC.md has no
// equivalent server-wide flag): both ultimately just set the same
// `enable_thinking` Jinja variable the chat template checks
// (common/chat.cpp:782, :2170) to decide whether to inject a <think> scaffold.
// Unlike llama-server, this isn't a server-startup flag here -- it's a
// per-request field in /message's body, same as temperature/max_tokens,
// since RadixKV has no other per-request generation knobs at the server
// level. There's no reasoning-content split (llama-server's
// --reasoning-format) or reasoning token budget (--reasoning-budget) yet:
// this server never parses the generated text at all, it's returned verbatim
// (including any <think>...</think> the model produces) in `message.content`.
//
// tools/tool_choice/parallel_tool_calls follow llama-server's oaicompat parse
// (tools/server/server-common.cpp:918-921, :1036-1041): the tool schemas are
// fed to the chat template so the prompt tells the model what's callable, but
// -- like thinking -- the server never parses the output, so a model-issued
// assistant `tool_calls` comes back verbatim inside `message.content` and the
// caller is responsible for the tool-result round-trip (POST /message with a
// `role: "tool"` message, SPEC.md §6.1). `common_chat_msgs_parse_oaicompat`
// already understands `tool_calls` in incoming assistant messages.
static std::vector<llama_token> apply_chat_template_and_tokenize(
        const common_chat_templates * tmpls, const llama_model * model,
        const json & messages, bool add_generation_prompt, bool enable_thinking,
        const json & tools, const std::string & tool_choice, bool parallel_tool_calls) {
    common_chat_templates_inputs inputs;
    inputs.messages             = common_chat_msgs_parse_oaicompat(messages);
    inputs.tools                = common_chat_tools_parse_oaicompat(tools);
    inputs.tool_choice          = common_chat_tool_choice_parse_oaicompat(tool_choice);
    inputs.parallel_tool_calls  = parallel_tool_calls;
    inputs.use_jinja            = true;
    inputs.add_generation_prompt = add_generation_prompt;
    inputs.enable_thinking      = enable_thinking;

    const common_chat_params params = common_chat_templates_apply(tmpls, inputs);

    const llama_vocab * vocab = llama_model_get_vocab(model);
    return common_tokenize(vocab, params.prompt, /*add_special=*/true, /*parse_special=*/true);
}

// RadixKV doesn't have one canonical "bytes per fragment" yet (see
// radix_forest.h) -- estimate it from the model's own KV-carrying layers,
// assuming F32 (the real per-tensor dtype lands with the graph-builder
// wiring radix_scheduler.h describes as still missing).
static size_t estimate_bytes_per_fragment(const llama_model * model, uint32_t fragment_size) {
    const llama_hparams & h = model->hparams;

    size_t per_token_floats = 0;
    for (uint32_t il = 0; il < h.n_layer; il++) {
        if (!h.has_kv(il)) {
            continue;
        }
        per_token_floats += static_cast<size_t>(h.n_embd_k_gqa(il) + h.n_embd_v_gqa(il));
    }

    return per_token_floats * sizeof(float) * fragment_size;
}

static bool parse_bool_param(const httplib::Request & req, const char * name, bool def) {
    if (!req.has_param(name)) {
        return def;
    }
    const std::string v = req.get_param_value(name);
    return v == "true" || v == "1";
}

// Absent -> parent_id = -1 (new root). Present but unparseable -> false.
static bool parse_branch_id_param(const httplib::Request & req, int32_t & out) {
    if (!req.has_param("branch_id")) {
        out = -1;
        return true;
    }
    try {
        out = std::stoi(req.get_param_value("branch_id"));
        return true;
    } catch (const std::exception &) {
        return false;
    }
}

static void set_json_error(httplib::Response & res, int status, const std::string & message) {
    res.status = status;
    res.set_content(json{{"error", message}}.dump(), "application/json");
}

radix_http_server::radix_http_server(radix_scheduler & scheduler, radix_forest & forest, const llama_model * model, int port,
                                      const std::string & host)
    : scheduler_(scheduler), forest_(forest), model_(model),
      tmpls_(common_chat_templates_init(model, "")),
      srv_(std::make_unique<httplib::Server>()) {
    srv_->Post("/message", [this](const httplib::Request & req, httplib::Response & res) {
        handle_message(req, res);
    });
    srv_->Post("/message/delete", [this](const httplib::Request & req, httplib::Response & res) {
        handle_message_delete(req, res);
    });

    if (!srv_->bind_to_port(host, port)) {
        throw std::runtime_error("radix_http_server: failed to bind " + host + ":" + std::to_string(port));
    }
}

radix_http_server::~radix_http_server() {
    stop();
}

void radix_http_server::start() {
    running_.store(true, std::memory_order_relaxed);
    scheduler_thread_ = std::thread([this] {
        while (running_.load(std::memory_order_relaxed)) {
            scheduler_.step();
            if (!scheduler_.has_pending_work()) {
                std::this_thread::sleep_for(std::chrono::milliseconds(2));
            }
        }
    });

    srv_->listen_after_bind(); // blocks until stop()
}

void radix_http_server::stop() {
    running_.store(false, std::memory_order_relaxed);
    srv_->stop();
    if (scheduler_thread_.joinable()) {
        scheduler_thread_.join();
    }
}

// POST /message?branch_id=N&commit=true&decode=true, body: {messages, max_tokens, temperature, tools, tool_choice, parallel_tool_calls} (SPEC §6.1)
void radix_http_server::handle_message(const httplib::Request & req, httplib::Response & res) {
    int32_t parent_id = -1;
    if (!parse_branch_id_param(req, parent_id)) {
        set_json_error(res, 400, "invalid branch_id");
        return;
    }

    const bool commit = parse_bool_param(req, "commit", false);
    const bool decode = parse_bool_param(req, "decode", true);

    json body;
    try {
        body = json::parse(req.body);
    } catch (const std::exception & e) {
        set_json_error(res, 400, std::string("invalid JSON body: ") + e.what());
        return;
    }

    if (!body.contains("messages") || !body["messages"].is_array()) {
        set_json_error(res, 400, "\"messages\" array is required");
        return;
    }

    const bool enable_thinking = body.value("enable_thinking", true);

    std::vector<llama_token> prompt_tokens;
    try {
        // Tools (SPEC §6.1, §8.4): parsed OpenAI-compat like llama-server. The
        // default for parallel_tool_calls is the template's real capability
        // (common_chat_templates_get_caps), mirroring server-common.cpp:1041.
        const json tools = body.value("tools", json());
        const std::string tool_choice = body.value("tool_choice", std::string("auto"));
        auto caps = common_chat_templates_get_caps(tmpls_.get());
        const bool parallel_tool_calls = body.value("parallel_tool_calls", caps["supports_parallel_tool_calls"]);

        prompt_tokens = apply_chat_template_and_tokenize(tmpls_.get(), model_, body["messages"], decode,
                                                         enable_thinking, tools, tool_choice, parallel_tool_calls);
    } catch (const std::exception & e) {
        set_json_error(res, 400, std::string("failed to apply chat template: ") + e.what());
        return;
    }

    radix_task task;
    task.type        = task_type::PREFILL;
    task.parent_id   = parent_id;
    task.prompt      = prompt_tokens;
    task.decode      = decode;
    task.commit      = commit;
    task.max_tokens  = body.value("max_tokens", -1);
    task.temperature = body.value("temperature", 0.0f);

    auto prom = std::make_shared<std::promise<radix_task_result>>();
    std::future<radix_task_result> fut = prom->get_future();
    task.on_complete = [prom](radix_task_result r) {
        prom->set_value(std::move(r));
    };

    scheduler_.submit_task(std::move(task));
    const radix_task_result result = fut.get();

    if (!result.ok) {
        set_json_error(res, 500, result.error);
        return;
    }

    json out;
    if (result.committed) {
        out["branch_id"] = result.branch_id;
    }
    out["committed"] = result.committed;

    // Tokens/sec metrics (SPEC §12): wall-clock time actually spent inside
    // llama_decode() for this request, not counting scheduling/queueing
    // overhead or sampling. Omitted when the phase didn't run (e.g. no
    // decode_* fields for a decode=false request) or would divide by zero.
    json usage;
    usage["prefill_tokens"] = prompt_tokens.size();
    if (result.prefill_ms > 0.0 && !prompt_tokens.empty()) {
        usage["prefill_ms"] = result.prefill_ms;
        usage["prefill_tokens_per_second"] = prompt_tokens.size() / (result.prefill_ms / 1000.0);
    }
    if (result.committed) {
        const radix_node * node = forest_.get_node(result.branch_id);
        if (node != nullptr) {
            usage["fragments_allocated"] = node->fragments.size();
        }
    }

    if (decode) {
        const llama_vocab * vocab = llama_model_get_vocab(model_);
        out["message"] = {
            { "role",    "assistant" },
            { "content", common_detokenize(vocab, result.generated, /*special=*/false) },
        };
        out["tokens_generated"] = result.generated.size();

        if (result.decode_ms > 0.0 && !result.generated.empty()) {
            usage["decode_ms"] = result.decode_ms;
            usage["decode_tokens_per_second"] = result.generated.size() / (result.decode_ms / 1000.0);
        }
    } else {
        out["tokens_prefilled"] = prompt_tokens.size();
    }

    out["usage"] = usage;

    res.set_content(out.dump(), "application/json");
}

// POST /message/delete?branch_id=N (absent branch_id -> delete everything, SPEC §6.2)
void radix_http_server::handle_message_delete(const httplib::Request & req, httplib::Response & res) {
    std::vector<uint32_t> targets;

    if (req.has_param("branch_id")) {
        int32_t id = -1;
        if (!parse_branch_id_param(req, id) || id < 0) {
            set_json_error(res, 400, "invalid branch_id");
            return;
        }
        targets.push_back(static_cast<uint32_t>(id));
    } else {
        targets = forest_.roots(); // a snapshot; roots created concurrently after this aren't included
    }

    std::vector<uint32_t> deleted_branches;
    size_t freed_fragments = 0;

    for (uint32_t id : targets) {
        auto prom = std::make_shared<std::promise<radix_delete_result>>();
        std::future<radix_delete_result> fut = prom->get_future();

        scheduler_.cancel(id, [prom](radix_delete_result r) {
            prom->set_value(std::move(r));
        });

        const radix_delete_result freed = fut.get();
        deleted_branches.insert(deleted_branches.end(), freed.deleted_nodes.begin(), freed.deleted_nodes.end());
        freed_fragments += freed.freed_fragments.size();
    }

    json out;
    out["deleted_branches"] = deleted_branches;
    out["freed_fragments"]  = freed_fragments;
    out["freed_vram_bytes"] = freed_fragments * estimate_bytes_per_fragment(model_, forest_.fragment_size());

    res.set_content(out.dump(), "application/json");
}
