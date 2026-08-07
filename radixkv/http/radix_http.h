#pragma once

// radix_http: minimal HTTP layer over radix_scheduler -- exactly the two
// endpoints SPEC.md §6 defines. See SPEC.md §8.4.
//
// Deviations from SPEC's sketch (disclosed):
//  - The constructor also builds the model's chat-template machinery
//    (common_chat_templates_ptr) once, and binds the listening socket
//    immediately (fail-fast, like llama_kv_cache's own constructor throwing
//    on bad setup) -- so start() itself stays exactly SPEC's `void start();
//    // bloqueante`, while a caller/test still learns synchronously whether
//    the port bound before spawning a thread to run it.
//  - apply_chat_template (SPEC's sketch has it as a method taking
//    nlohmann::json) is implemented as a free function in radix_http.cpp
//    instead of a class method, purely so this header doesn't need to pull
//    in nlohmann/json.hpp (a template-alias type that can't be forward
//    declared) for what both spec and this implementation treat as a
//    private helper with one call site.
//  - freed_vram_bytes in the /message/delete response is an estimate
//    (n_embd_k_gqa + n_embd_v_gqa per KV layer, assumed F32) since RadixKV
//    doesn't have one canonical "bytes per fragment" yet -- see
//    radix_forest.h's Phase 1 notes on why total_vram_bytes() was left out,
//    and radix_scheduler.h's notes on why fragments aren't actually read
//    during attention yet.

#include <atomic>
#include <cstdint>
#include <memory>
#include <string>
#include <thread>

#include "chat.h" // common_chat_templates_ptr
#include "llama.h"

namespace httplib { class Server; struct Request; struct Response; }

class radix_scheduler;
class radix_forest;

class radix_http_server {
public:
    // Binds the listening socket immediately; throws std::runtime_error if
    // the port can't be bound. host defaults to loopback-only; pass "0.0.0.0"
    // to accept external connections.
    radix_http_server(radix_scheduler & scheduler, radix_forest & forest, const llama_model * model, int port,
                       const std::string & host = "127.0.0.1");
    ~radix_http_server();

    // Spawns the background thread that repeatedly calls scheduler.step()
    // (SPEC's cooperative loop, SPEC §5.3), then blocks accepting HTTP
    // connections until stop() is called from another thread.
    void start();
    void stop();

private:
    void handle_message(const httplib::Request & req, httplib::Response & res);
    void handle_message_delete(const httplib::Request & req, httplib::Response & res);

    radix_scheduler & scheduler_;
    radix_forest &    forest_;
    const llama_model * model_;
    common_chat_templates_ptr tmpls_;

    std::unique_ptr<httplib::Server> srv_;
    std::thread scheduler_thread_;
    std::atomic<bool> running_{false};
};
