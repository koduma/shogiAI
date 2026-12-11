// Workaround for MinGW-w64 GCC Bug 65782 / 54412:
// `-march=native` on AVX-512 CPUs emits `.seh_savexmm %xmm16..31` (rejected by GNU as on Win64 SEH)
// and 64-byte ZMM stack spills. Disable AVX-512 on MinGW GCC while keeping full AVX2/FMA/BMI2 active.
#if (defined(_WIN32) && defined(__GNUC__) && !defined(__clang__)) || defined(SHOGIAI_FORCE_NO_AVX512_TEST)
#pragma GCC target("no-avx512f,no-avx512vl,no-avx512bw,no-avx512dq,no-avx512cd")
#ifndef SHOGIAI_NO_AVX512
#define SHOGIAI_NO_AVX512 1
#endif
#endif
#include "board.hpp"
#include "movegen.hpp"
#include "usi_proc.hpp"
#include "winrate_book.hpp"
#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <condition_variable>
#include <future>
#include <iomanip>
#include <iostream>
#include <memory>
#include <mutex>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace {

std::string to_lower_str(std::string s) {
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

std::string format_signed_cp(int cp) {
    return (cp >= 0) ? ("+" + std::to_string(cp)) : std::to_string(cp);
}

int default_threads_count() {
    const unsigned hw = std::thread::hardware_concurrency();
    return std::clamp(static_cast<int>(hw > 0 ? hw : 4), 1, 4);
}

int effective_child_threads(int requested_threads, uint64_t nodelimit, bool auto_scale) {
    const int req = std::clamp(requested_threads, 1, 256);
    if (!auto_scale || nodelimit == 0) return req;
    const int max_useful = std::max(1, static_cast<int>(nodelimit / 1600000ULL));
    return std::clamp(max_useful, 1, req);
}

uint64_t fresh_game_seed() {
    const auto now_ns = static_cast<uint64_t>(
        std::chrono::high_resolution_clock::now().time_since_epoch().count());
    std::random_device rd;
    const uint64_t r = (static_cast<uint64_t>(rd()) << 32) ^ static_cast<uint64_t>(rd());
    const uint64_t s = now_ns ^ (r + 0x9E3779B97F4A7C15ULL);
    return (s == 0) ? 0xCAFEBABE12345678ULL : s;
}

} // namespace

// ============================================================
// `winrate_book_player` - USI Evaluation Book Minimax + External Engine Proxy
//   Register THIS executable directly in ShogiGUI:
//   1. Checks whether current `board.hash()` is registered in the book DB file
//      (with at least one recorded book continuation). If registered, runs
//      in-DB minimax search over `(hash, black_eval)` and plays the optimal move.
//   2. When the current position is NOT in the book DB (or reaches a book leaf),
//      hands off seamlessly to another Shogi engine (`ChildEnginePath` / `--engine`:
//      `shogi_engine.exe`, Suisho 5, TsuyouraOu, YaneuraOu, etc.).
// ============================================================
int main(int argc, char** argv) {
    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);

    Zobrist::init();

    std::string book_file_opt          = "winrate_book.db";
    int         book_minimax_depth     = DEFAULT_BOOK_MINIMAX_DEPTH;
    int         book_random_margin_cp  = 0;
    bool        auto_scale_threads_opt = true;

#if defined(_WIN32)
    std::string child_engine_opt       = "shogi_engine.exe";
#else
    std::string child_engine_opt       = "./shogi_engine";
#endif

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        auto next_str = [&]() -> std::string {
            return (i + 1 < argc) ? std::string(argv[++i]) : "";
        };
        if (arg == "--book" || arg == "--db") {
            book_file_opt = next_str();
        } else if (arg == "--engine" || arg == "--child-engine") {
            child_engine_opt = next_str();
        } else if (arg == "--depth") {
            try { book_minimax_depth = std::clamp(std::stoi(next_str()), 1, 512); } catch (...) {}
        } else if (arg == "--margin-cp") {
            try { book_random_margin_cp = std::clamp(std::stoi(next_str()), 0, 100); } catch (...) {}
        }
    }

    bool        child_own_book_opt     = false;
    int         child_threads_opt      = default_threads_count();
    int         child_hash_opt         = 256;
    uint64_t    opt_nodelimit          = 0;
    uint64_t    opt_nodeslimit         = 0;
    auto get_configured_nodelimit = [&]() -> uint64_t {
        if (opt_nodelimit > 0 && opt_nodeslimit > 0) return std::min(opt_nodelimit, opt_nodeslimit);
        return (opt_nodelimit > 0) ? opt_nodelimit : opt_nodeslimit;
    };
    std::string child_eval_dir_opt     = "";
    std::string child_eval_file_opt    = "";
    std::string child_prog_file_opt    = "";
    int         child_fv_scale_opt     = 0;
    std::vector<std::pair<std::string, std::string>> custom_passthrough_opts;

    bool        book_dirty             = true;
    bool        child_dirty            = true;
    int         applied_child_threads  = -1;
    WinrateBook book;
    ExternalUsiEngine child_engine;

    Board board;
    board.set_startpos();
    std::string last_position_cmd = "position startpos";
    uint64_t game_rng_seed = fresh_game_seed();

    std::atomic<bool>       proxy_searching{false};
    std::atomic<bool>       book_ponder_waiting{false};
    std::mutex              ponder_mtx;
    std::condition_variable ponder_cv;
    bool                    ponder_released = false;
    std::thread             go_thread;

    auto release_book_ponder = [&]() {
        if (book_ponder_waiting.load(std::memory_order_relaxed)) {
            {
                std::lock_guard<std::mutex> lk(ponder_mtx);
                ponder_released = true;
            }
            ponder_cv.notify_all();
        }
    };

    auto sync_child_threads = [&](uint64_t active_nodelimit) {
        if (!child_engine.is_running()) return;
        const int eff_t = effective_child_threads(child_threads_opt, active_nodelimit, auto_scale_threads_opt);
        if (eff_t != applied_child_threads) {
            child_engine.configure_threads(eff_t);
            applied_child_threads = eff_t;
        }
    };

    auto ensure_book_and_child_loaded = [&](uint64_t active_nodelimit) {
        if (book_dirty) {
            book_dirty = false;
            const std::string resolved_book = resolve_sibling_or_cwd_path(book_file_opt);
            std::string b_err;
            if (book.load(resolved_book, &b_err)) {
                std::cout << "info string [EvalBook] Loaded " << book.size()
                          << " (hash,eval) entries from " << resolved_book << "\n";
            } else {
                book.clear();
                std::cout << "info string [EvalBook] Book not loaded (" << b_err
                          << ") -> using ChildEnginePath directly\n";
            }
        }

        const uint64_t eff_nl = (active_nodelimit > 0) ? active_nodelimit : get_configured_nodelimit();
        if (child_dirty || !child_engine.is_running()) {
            child_dirty = false;
            applied_child_threads = -1;
            std::string c_err;
            if (child_engine.start(child_engine_opt, {}, &c_err, /*defer_isready=*/true)) {
                child_engine.configure_own_book(child_own_book_opt);
                child_engine.configure_zero_overhead_local_pipe();
                const int eff_t = effective_child_threads(child_threads_opt, eff_nl, auto_scale_threads_opt);
                child_engine.configure_threads(eff_t);
                applied_child_threads = eff_t;
                child_engine.configure_hash_mb(child_hash_opt);
                child_engine.configure_node_limit(get_configured_nodelimit());

                if (!child_eval_dir_opt.empty())  child_engine.set_option_if_supported("EvalDir", child_eval_dir_opt);
                if (!child_eval_file_opt.empty()) child_engine.set_option_if_supported("EvalFile", child_eval_file_opt);
                if (!child_prog_file_opt.empty()) child_engine.set_option_if_supported("ProgressFile", child_prog_file_opt);
                if (child_fv_scale_opt > 0) {
                    child_engine.set_option_if_supported("FV_SCALE", std::to_string(child_fv_scale_opt));
                }
                for (const auto& kv : custom_passthrough_opts) {
                    child_engine.set_option_if_supported(kv.first, kv.second);
                }

                if (child_engine.ensure_ready()) {
                    const std::string label = child_engine.engine_id_name().empty()
                        ? child_engine.exe_path()
                        : (child_engine.engine_id_name() + " (" + child_engine.exe_path() + ")");
                    std::cout << "info string [EvalBook] Connected child engine: " << label
                              << " [threads=" << applied_child_threads
                              << ", hash_mb=" << child_hash_opt
                              << ", nodelimit=" << eff_nl << "]\n";
                } else {
                    std::cout << "info string [EvalBook] WARNING: Child engine failed during isready: "
                              << child_engine.exe_path() << "\n";
                }
            } else {
                std::cout << "info string [EvalBook] WARNING: Child engine failed to start ("
                          << c_err << ")\n";
            }
        } else {
            sync_child_threads(eff_nl);
            child_engine.ensure_ready();
        }
    };

    std::string line;
    while (std::getline(std::cin, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();

        std::istringstream iss(line);
        std::string cmd;
        iss >> cmd;
        if (cmd.empty()) continue;

        if (go_thread.joinable() && cmd != "stop" && cmd != "ponderhit") {
            release_book_ponder();
            if (proxy_searching.load(std::memory_order_relaxed)) {
                child_engine.send_stop();
            }
            go_thread.join();
        }

        if (cmd == "usi") {
            std::cout << "id name ShogiEngine_EvalBook\n";
            std::cout << "id author ShogiAI\n";
            std::cout << "option name BookFile type string default " << book_file_opt << "\n";
            std::cout << "option name BookMinimaxDepth type spin default " << book_minimax_depth << " min 1 max 512\n";
            std::cout << "option name BookRandomMarginCp type spin default " << book_random_margin_cp << " min 0 max 100\n";
            std::cout << "option name AutoScaleThreadsOnNodeLimit type check default true\n";
            std::cout << "option name ChildEnginePath type string default " << child_engine_opt << "\n";
            std::cout << "option name ChildOwnBook type check default false\n";
            std::cout << "option name Threads type spin default " << child_threads_opt << " min 1 max 256\n";
            std::cout << "option name USI_Hash type spin default " << child_hash_opt << " min 4 max 65536\n";
            std::cout << "option name nodelimit type spin default 0 min 0 max 2147483647\n";
            std::cout << "option name NodesLimit type spin default 0 min 0 max 2147483647\n";
            std::cout << "option name EvalDir type string default \n";
            std::cout << "option name EvalFile type string default \n";
            std::cout << "option name ProgressFile type string default \n";
            std::cout << "option name FV_SCALE type spin default 0 min 0 max 256\n";
            std::cout << "usiok\n";
            std::cout.flush();

        } else if (cmd == "isready") {
            ensure_book_and_child_loaded(get_configured_nodelimit());
            std::cout << "readyok\n";
            std::cout.flush();

        } else if (cmd == "setoption") {
            std::string tok, name, value;
            iss >> tok; // "name"
            while (iss >> tok && tok != "value") {
                if (!name.empty()) name += ' ';
                name += tok;
            }
            while (iss >> tok) {
                if (!value.empty()) value += ' ';
                value += tok;
            }
            const std::string lname = to_lower_str(name);
            if (lname == "bookfile") {
                book_file_opt = value;
                book_dirty    = true;
            } else if (lname == "bookminimaxdepth" && !value.empty()) {
                try { book_minimax_depth = std::clamp(std::stoi(value), 1, 512); } catch (...) {}
            } else if (lname == "bookrandommargincp" && !value.empty()) {
                try { book_random_margin_cp = std::clamp(std::stoi(value), 0, 100); } catch (...) {}
            } else if (lname == "autoscalethreadsonnodelimit") {
                auto_scale_threads_opt = (to_lower_str(value) == "true" || value == "1");
                sync_child_threads(get_configured_nodelimit());
            } else if (lname == "childenginepath") {
                if (!value.empty() && value != child_engine_opt) {
                    child_engine_opt = value;
                    child_dirty      = true;
                }
            } else if (lname == "childownbook") {
                child_own_book_opt = (to_lower_str(value) == "true" || value == "1");
                if (child_engine.is_running()) child_engine.configure_own_book(child_own_book_opt);
            } else if ((lname == "threads" || lname == "usi_threads") && !value.empty()) {
                try {
                    child_threads_opt = std::clamp(std::stoi(value), 1, 256);
                    sync_child_threads(get_configured_nodelimit());
                } catch (...) {}
            } else if ((lname == "usi_hash" || lname == "hash") && !value.empty()) {
                try {
                    child_hash_opt = std::clamp(std::stoi(value), 4, 65536);
                    if (child_engine.is_running()) child_engine.configure_hash_mb(child_hash_opt);
                } catch (...) {}
            } else if ((lname == "nodelimit" || lname == "nodeslimit") && !value.empty()) {
                try {
                    const uint64_t parsed = (!value.empty() && value[0] == '-') ? 0ULL : std::stoull(value);
                    if (lname == "nodelimit") opt_nodelimit  = parsed;
                    else                      opt_nodeslimit = parsed;
                    const uint64_t eff_nl = get_configured_nodelimit();
                    if (child_engine.is_running()) {
                        child_engine.configure_node_limit(eff_nl);
                        sync_child_threads(eff_nl);
                    }
                } catch (...) {}
            } else if (lname == "evaldir") {
                child_eval_dir_opt = value;
                if (!value.empty() && child_engine.is_running()) {
                    child_engine.set_option_if_supported("EvalDir", value);
                }
            } else if (lname == "evalfile") {
                child_eval_file_opt = value;
                if (!value.empty() && child_engine.is_running()) {
                    child_engine.set_option_if_supported("EvalFile", value);
                }
            } else if (lname == "progressfile") {
                child_prog_file_opt = value;
                if (!value.empty() && child_engine.is_running()) {
                    child_engine.set_option_if_supported("ProgressFile", value);
                }
            } else if (lname == "fv_scale" && !value.empty()) {
                try {
                    child_fv_scale_opt = std::clamp(std::stoi(value), 0, 256);
                    if (child_fv_scale_opt > 0 && child_engine.is_running()) {
                        child_engine.set_option_if_supported("FV_SCALE", std::to_string(child_fv_scale_opt));
                    }
                } catch (...) {}
            } else if (!name.empty()) {
                custom_passthrough_opts.emplace_back(name, value);
                if (child_engine.is_running()) {
                    child_engine.set_option_if_supported(name, value);
                }
            }

        } else if (cmd == "usinewgame") {
            board.set_startpos();
            last_position_cmd = "position startpos";
            game_rng_seed = fresh_game_seed();
            if (child_engine.is_running()) {
                child_engine.send_usinewgame();
            }

        } else if (cmd == "gameover") {
            if (child_engine.is_running()) {
                child_engine.send_raw_line(line);
            }

        } else if (cmd == "position") {
            last_position_cmd = line;
            std::string type;
            iss >> type;

            if (type == "startpos") {
                board.set_startpos();
                std::string moves_tok;
                if (iss >> moves_tok && moves_tok == "moves") {
                    std::string mv;
                    while (iss >> mv) board.do_move(usi_to_move(mv));
                }
            } else if (type == "sfen") {
                std::string sfen, tok;
                int fields = 0;
                while (fields < 4 && iss >> tok) {
                    if (tok == "moves") break;
                    if (fields > 0) sfen += ' ';
                    sfen += tok;
                    ++fields;
                }
                board.parse_sfen(sfen);
                if (tok != "moves") iss >> tok;
                if (tok == "moves") {
                    std::string mv;
                    while (iss >> mv) board.do_move(usi_to_move(mv));
                }
            }

        } else if (cmd == "go") {
            uint64_t go_nodes = 0;
            bool is_ponder_go = false;
            bool is_mate_go   = false;
            {
                std::string gtok;
                while (iss >> gtok) {
                    if (gtok == "nodes")       iss >> go_nodes;
                    else if (gtok == "ponder") is_ponder_go = true;
                    else if (gtok == "mate")   is_mate_go   = true;
                }
            }
            const uint64_t active_nl = (go_nodes > 0) ? go_nodes : get_configured_nodelimit();
            ensure_book_and_child_loaded(active_nl);

            // 1. If not a dedicated `go mate` problem, check whether current board hash is in the DB
            //    and run in-DB minimax search over `(hash, black_eval)`.
            BookMinimaxResult bres{};
            const auto t0 = std::chrono::steady_clock::now();
            if (!is_mate_go) {
                Board book_board = board;
                const uint64_t seed_for_turn = (book_random_margin_cp > 0) ? game_rng_seed : 0ULL;
                bres = book.search_minimax(
                    book_board, book_minimax_depth, book_random_margin_cp, seed_for_turn);
            }

            if (bres.in_book && bres.best_move != MOVE_NONE) {
                const int elapsed = std::max(1, static_cast<int>(
                    std::chrono::duration_cast<std::chrono::milliseconds>(
                        std::chrono::steady_clock::now() - t0).count()));
                const uint64_t nps = (bres.visited_nodes * 1000ULL) / static_cast<uint64_t>(elapsed);

                auto emit_book_hit = [bres, elapsed, nps]() {
                    std::cout << "info string [EvalBook HIT] move=" << move_to_usi(bres.best_move)
                              << " black_eval=" << format_signed_cp(bres.black_eval)
                              << " stm_eval=" << format_signed_cp(bres.stm_eval)
                              << " (node_black_eval=" << format_signed_cp(bres.node_black_eval)
                              << ", minimax_depth=" << bres.reached_depth
                              << ", book_nodes=" << bres.visited_nodes << ")\n";

                    std::cout << "info depth " << bres.reached_depth
                              << " seldepth " << bres.reached_depth
                              << " time " << elapsed
                              << " nodes " << bres.visited_nodes
                              << " nps " << nps
                              << " score cp " << bres.score_cp_stm
                              << " pv";
                    for (Move pm : bres.pv) std::cout << ' ' << move_to_usi(pm);
                    std::cout << "\n";
                    std::cout << "bestmove " << move_to_usi(bres.best_move) << "\n";
                    std::cout.flush();
                };

                if (!is_ponder_go) {
                    emit_book_hit();
                } else {
                    {
                        std::lock_guard<std::mutex> lk(ponder_mtx);
                        ponder_released = false;
                    }
                    book_ponder_waiting.store(true, std::memory_order_relaxed);
                    go_thread = std::thread([&, emit_book_hit]() {
                        {
                            std::unique_lock<std::mutex> lk(ponder_mtx);
                            ponder_cv.wait(lk, [&]() { return ponder_released; });
                        }
                        book_ponder_waiting.store(false, std::memory_order_relaxed);
                        emit_book_hit();
                    });
                }
                continue;
            }

            // 2. Out of book (or book leaf with 0 continuations): hand off to external Shogi engine
            const std::string engine_tag = child_engine.engine_id_name().empty()
                ? child_engine.exe_path()
                : child_engine.engine_id_name();

            if (bres.hash_present) {
                std::cout << "info string [EvalBook LEAF] node_black_eval="
                          << format_signed_cp(bres.node_black_eval)
                          << " -> handing off to engine (" << engine_tag << ")\n";
            } else {
                std::cout << "info string [EvalBook OUT] out of book -> handing off to engine ("
                          << engine_tag << ")\n";
            }
            std::cout.flush();

            if (!child_engine.is_running()) {
                MoveList legal;
                generate_legal_moves(board, legal);
                if (legal.empty()) std::cout << "bestmove resign\n";
                else               std::cout << "bestmove " << move_to_usi(legal[0]) << "\n";
                std::cout.flush();
                continue;
            }

            const std::string pos_cmd_copy = last_position_cmd;
            std::string go_cmd_copy = line;
            if (active_nl > 0 && go_nodes == 0 &&
                to_lower_str(line).find("searchmoves") == std::string::npos &&
                to_lower_str(line).find("infinite") == std::string::npos &&
                to_lower_str(line).find("mate") == std::string::npos) {
                child_engine.configure_node_limit(active_nl);
                go_cmd_copy += " nodes " + std::to_string(active_nl);
            }
            std::promise<void> started;
            std::future<void> fut = started.get_future();

            proxy_searching.store(true, std::memory_order_relaxed);
            go_thread = std::thread([&child_engine, &proxy_searching, pos_cmd_copy, go_cmd_copy,
                                     started = std::move(started)]() mutable {
                started.set_value();
                const UsiEvalResult r = child_engine.run_search(
                    pos_cmd_copy, go_cmd_copy,
                    [](const std::string& info_line) {
                        std::cout << info_line << "\n";
                        std::cout.flush();
                    });
                proxy_searching.store(false, std::memory_order_relaxed);
                std::cout << "bestmove " << (r.ok ? r.best_usi : "resign") << "\n";
                std::cout.flush();
            });
            fut.wait();

        } else if (cmd == "ponderhit") {
            if (book_ponder_waiting.load(std::memory_order_relaxed)) {
                release_book_ponder();
                if (go_thread.joinable()) go_thread.join();
            } else if (proxy_searching.load(std::memory_order_relaxed)) {
                child_engine.send_raw_line("ponderhit");
            }

        } else if (cmd == "stop") {
            release_book_ponder();
            if (proxy_searching.load(std::memory_order_relaxed)) {
                child_engine.send_stop();
            }
            if (go_thread.joinable()) go_thread.join();

        } else if (cmd == "quit") {
            break;
        }
    }

    if (go_thread.joinable()) {
        release_book_ponder();
        if (proxy_searching.load(std::memory_order_relaxed)) {
            child_engine.send_stop();
        }
        go_thread.join();
    }
    child_engine.stop_process();
    return 0;
}
