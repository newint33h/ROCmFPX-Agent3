// RadixKV Phase 5 end-to-end test: spawns the real, compiled radix-server
// binary as a subprocess and drives it purely over HTTP -- the same way an
// actual harness would. See SPEC.md §7 (Flujo de Trabajo del Harness), §11
// Fase 5.
//
// This is deliberately different from tests/test-radix-http.cpp (Phase 4),
// which wires radix_http_server in-process against hand-built forest/cache/
// scheduler objects. That's a fine test of the HTTP layer's own logic, but
// it never compiles/runs the actual executable, exercises its CLI parsing,
// or confirms process-level concerns like startup, port binding, and
// graceful shutdown on a real signal -- which is exactly what could still be
// broken even with every other RadixKV test passing.

#include <cpp-httplib/httplib.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

#include <sys/wait.h>
#include <unistd.h>

using json = nlohmann::ordered_json;

static const int TEST_PORT = 18338;

static std::string get_arg(int argc, char ** argv, const char * name) {
    for (int i = 1; i + 1 < argc; i++) {
        if (std::strcmp(argv[i], name) == 0) {
            return argv[i + 1];
        }
    }
    return "";
}

static pid_t spawn_server(const std::string & server_bin, const std::string & model_path, const std::string & log_path) {
    const pid_t pid = fork();
    if (pid < 0) {
        perror("fork");
        return -1;
    }
    if (pid == 0) {
        // child: redirect stdout/stderr to a log file so ctest output stays clean
        // (dumped by the parent on failure), then exec the real binary.
        FILE * log = freopen(log_path.c_str(), "w", stdout);
        (void) log;
        dup2(fileno(stdout), STDERR_FILENO);

        std::vector<std::string> args = {
            server_bin, "-m", model_path, "--port", std::to_string(TEST_PORT),
            "-c", "512", "-np", "4",
        };
        std::vector<char *> argv;
        argv.reserve(args.size() + 1);
        for (auto & a : args) {
            argv.push_back(a.data());
        }
        argv.push_back(nullptr);

        execv(server_bin.c_str(), argv.data());
        perror("execv"); // only reached if exec failed
        _exit(127);
    }
    return pid;
}

static void dump_log(const std::string & log_path) {
    FILE * f = fopen(log_path.c_str(), "r");
    if (!f) {
        return;
    }
    fprintf(stderr, "--- radix-server log (%s) ---\n", log_path.c_str());
    char buf[4096];
    size_t n;
    while ((n = fread(buf, 1, sizeof(buf), f)) > 0) {
        fwrite(buf, 1, n, stderr);
    }
    fprintf(stderr, "--- end log ---\n");
    fclose(f);
}

int main(int argc, char ** argv) {
    const std::string server_bin = get_arg(argc, argv, "--server-bin");
    const std::string model_path = get_arg(argc, argv, "-m");
    if (server_bin.empty() || model_path.empty()) {
        fprintf(stderr, "usage: %s --server-bin <path> -m <model.gguf>\n", argv[0]);
        return 1;
    }

    const std::string log_path = "/tmp/radix-server-e2e.log";
    const pid_t pid = spawn_server(server_bin, model_path, log_path);
    if (pid < 0) {
        return 1;
    }

    httplib::Client cli("127.0.0.1", TEST_PORT);
    cli.set_connection_timeout(5);
    cli.set_read_timeout(20);

    printf("RadixKV Phase 5 end-to-end test (real radix-server subprocess, PID %d)\n", pid);
    printf("========================================================================\n\n");

    // Poll for readiness: an idempotent, side-effect-free-enough no-op
    // (deletes nothing, since nothing exists yet) that also confirms a real
    // HTTP round trip works.
    bool ready = false;
    for (int i = 0; i < 100 && !ready; i++) {
        auto res = cli.Post("/message/delete");
        if (res && res->status == 200) {
            ready = true;
            break;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(100));

        int status;
        if (waitpid(pid, &status, WNOHANG) == pid) {
            fprintf(stderr, "radix-server exited early during startup (status %d)\n", status);
            dump_log(log_path);
            return 1;
        }
    }
    if (!ready) {
        fprintf(stderr, "radix-server never became ready\n");
        kill(pid, SIGKILL);
        waitpid(pid, nullptr, 0);
        dump_log(log_path);
        return 1;
    }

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

    // SPEC §7.1 step 1: new conversation (system + user code), save without generating.
    uint32_t branch_50 = 0;
    {
        json body = { { "messages", json::array({
            { {"role", "system"}, {"content", "You are a code reviewer."} },
            { {"role", "user"},   {"content", "def add(a, b):\n    return a + b"} },
        }) } };
        auto res = post("/message?commit=true&decode=false", body);

        bool ok = res && res->status == 200;
        json parsed;
        if (ok) { try { parsed = json::parse(res->body); } catch (const std::exception &) { ok = false; } }
        ok = ok && parsed.value("committed", false) && parsed.contains("branch_id") && parsed.contains("tokens_prefilled");

        if (ok) branch_50 = parsed["branch_id"].get<uint32_t>();
        check("step 1: save system+user prompt without generating (decode=false,commit=true)", ok);
    }

    // SPEC §7.1 step 2: ask "is it safe?" WITHOUT saving (exploration).
    {
        json body = { { "messages", json::array({ { {"role", "user"}, {"content", "Is it safe?"} } }) },
                       { "max_tokens", 4 } };
        auto res = post("/message?branch_id=" + std::to_string(branch_50) + "&decode=true", body); // commit defaults false

        bool ok = res && res->status == 200;
        json parsed;
        if (ok) { try { parsed = json::parse(res->body); } catch (const std::exception &) { ok = false; } }
        ok = ok && !parsed.value("committed", true) && !parsed.contains("branch_id") && parsed.contains("message");

        check("step 2: explore without saving (commit=false) discards the branch", ok);
    }

    // SPEC §7.1 step 3: ask "does it have bugs?" and SAVE the useful answer.
    uint32_t branch_54 = 0;
    {
        json body = { { "messages", json::array({ { {"role", "user"}, {"content", "Does it have bugs?"} } }) },
                       { "max_tokens", 4 } };
        auto res = post("/message?branch_id=" + std::to_string(branch_50) + "&decode=true&commit=true", body);

        bool ok = res && res->status == 200;
        json parsed;
        if (ok) { try { parsed = json::parse(res->body); } catch (const std::exception &) { ok = false; } }
        ok = ok && parsed.value("committed", false) && parsed.contains("branch_id") && parsed.contains("message");

        if (ok) branch_54 = parsed["branch_id"].get<uint32_t>();
        check("step 3: ask and save the answer (decode=true,commit=true)", ok);
    }

    // Branch 50 must still be independently resumable (step 2's exploration
    // off it was discarded, but 50 itself was committed in step 1).
    {
        json body = { { "messages", json::array({ { {"role", "user"}, {"content", "One more question."} } }) },
                       { "max_tokens", 2 } };
        auto res = post("/message?branch_id=" + std::to_string(branch_50) + "&decode=true", body);
        check("branch 50 is still independently resumable after step 2's discard", res && res->status == 200);
    }

    // SPEC §7.1 step 4: continue from the saved response.
    uint32_t branch_56 = 0;
    {
        json body = { { "messages", json::array({ { {"role", "user"}, {"content", "Fix the bug."} } }) },
                       { "max_tokens", 4 } };
        auto res = post("/message?branch_id=" + std::to_string(branch_54) + "&decode=true&commit=true", body);

        bool ok = res && res->status == 200;
        json parsed;
        if (ok) { try { parsed = json::parse(res->body); } catch (const std::exception &) { ok = false; } }
        ok = ok && parsed.value("committed", false) && parsed.contains("branch_id");

        if (ok) branch_56 = parsed["branch_id"].get<uint32_t>();
        check("step 4: continue decoding from the saved branch (branch_id=54-equivalent)", ok);
    }

    // SPEC §7.2: harness decides subtree 54 (and its child 56) is no longer useful.
    {
        auto res = cli.Post(("/message/delete?branch_id=" + std::to_string(branch_54)).c_str());

        bool ok = res && res->status == 200;
        json parsed;
        if (ok) { try { parsed = json::parse(res->body); } catch (const std::exception &) { ok = false; } }
        auto & deleted = parsed["deleted_branches"];
        ok = ok && std::find(deleted.begin(), deleted.end(), branch_54) != deleted.end();
        ok = ok && std::find(deleted.begin(), deleted.end(), branch_56) != deleted.end();

        check("§7.2: delete subtree 54 cascades to child 56", ok);
    }

    // SPEC §7.2: clean everything between sessions.
    {
        auto res = cli.Post("/message/delete");

        bool ok = res && res->status == 200;
        json parsed;
        if (ok) { try { parsed = json::parse(res->body); } catch (const std::exception &) { ok = false; } }
        auto & deleted = parsed["deleted_branches"];
        // branch_50 is the only root left standing at this point.
        ok = ok && std::find(deleted.begin(), deleted.end(), branch_50) != deleted.end();

        check("§7.2: full reset deletes everything remaining", ok);
    }

    // Graceful shutdown: SIGTERM must make the real process exit cleanly.
    kill(pid, SIGTERM);
    bool exited_cleanly = false;
    for (int i = 0; i < 50; i++) {
        int status = 0;
        const pid_t r = waitpid(pid, &status, WNOHANG);
        if (r == pid) {
            exited_cleanly = WIFEXITED(status) && WEXITSTATUS(status) == 0;
            break;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
    if (!exited_cleanly) {
        kill(pid, SIGKILL);
        waitpid(pid, nullptr, 0);
    }
    check("SIGTERM shuts the real process down cleanly (exit code 0)", exited_cleanly);

    if (n_fail > 0) {
        dump_log(log_path);
    }

    printf("\n========================================================================\n");
    printf("%d/%d tests passed\n", n_total - n_fail, n_total);

    return n_fail > 0 ? 1 : 0;
}
