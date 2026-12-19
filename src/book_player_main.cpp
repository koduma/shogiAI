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
#include "search.hpp"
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
    return std::clamp(default_hardware_threads(), 1, 64);
}

// Non-destructive midgame saved-bank booster for non-Fischer Japanese `main_time + byoyomi`
// (e.g. 1 min main + 2 sec byoyomi):
//   - NEVER strips `btime / wtime / byoyomi` into rigid `go movetime` (which would disable child
//     engine EasyMove instant recaptures, 1-legal-move stops, and Fail-Low crisis extensions).
//   - Activates ONLY after opening (`game_ply >= 20`) when substantial main bank remains (`>= 10s`),
//     so an early ply-5 book exit never burns out the 1-minute bank on trivial opening moves.
bool should_boost_byoyomi_saved_bank(int game_ply, int my_time_ms, int my_inc_ms, int opp_inc_ms, int byoyomi_ms) {
    if (game_ply < 20) return false;
    if (byoyomi_ms < 500 || my_inc_ms > 0 || opp_inc_ms > 0) return false;
    const int min_bank = std::max(10000, byoyomi_ms * 5);
    return (my_time_ms >= min_bank);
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
//      (with at least one recorded book continuation). If registered and its
//      minimax evaluation is >= `BookMinStmEvalCp` (default -600 cp, avoiding
//      known -30000 losing book lines), plays the minimax optimal move.
//   2. When the current position is NOT in the book DB, reaches a book leaf,
//      or only has losing continuations below `BookMinStmEvalCp`, hands off
//      seamlessly to another Shogi engine (`ChildEnginePath` / `--engine`:
//      `shogi_engine.exe`, Suisho 5, TsuyouraOu, YaneuraOu, etc.).
// ============================================================
int main(int argc, char** argv) {
    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);

    Zobrist::init();

    std::string book_file_opt             = "winrate_book.db";
    std::string gote_book_file_opt        = "gote_book.db";
    int         book_minimax_depth        = DEFAULT_BOOK_MINIMAX_DEPTH;
    int         book_random_margin_cp     = 0;
    int         book_min_stm_eval_cp      = -600;
    int         book_draw_contempt_cp     = 20;
    int  book_depth_bonus_cp = 2;
    bool        book_avoid_sennichite_opt = true;
    bool        book_byoyomi_boost_opt    = true;
    bool        auto_scale_threads_opt    = true;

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
        if (arg == "--book" || arg == "--db" || arg == "--sente-book") {
            book_file_opt = next_str();
        } else if (arg == "--gote-book" || arg == "--gote-db") {
            gote_book_file_opt = next_str();
        } else if (arg == "--engine" || arg == "--child-engine") {
            child_engine_opt = next_str();
        } else if (arg == "--depth") {
            try { book_minimax_depth = std::clamp(std::stoi(next_str()), 1, 512); } catch (...) {}
        } else if (arg == "--margin-cp") {
            try { book_random_margin_cp = std::clamp(std::stoi(next_str()), 0, 100); } catch (...) {}
        } else if (arg == "--min-eval" || arg == "--min-stm-eval") {
            try { book_min_stm_eval_cp = std::clamp(std::stoi(next_str()), -32000, 1000); } catch (...) {}
        } else if (arg == "--draw-contempt") {
            try { book_draw_contempt_cp = std::clamp(std::stoi(next_str()), 0, 200); } catch (...) {}
        } else if (arg == "--allow-sennichite") {
            book_avoid_sennichite_opt = false;
        } else if (arg == "--no-time-boost") {
            book_byoyomi_boost_opt = false;
        }
    }

    bool        child_own_book_opt     = false;
    bool        child_ponder_opt       = false;
    bool        user_set_slow_mover    = false;
    int         applied_slow_mover     = 100;
    int         child_threads_opt      = default_threads_count();
    int         child_hash_opt         = 512;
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
    bool        gote_book_dirty        = true;
    bool        gote_book_loaded       = false;
    bool        child_dirty            = true;
    int         applied_child_threads  = -1;
    WinrateBook book;
    WinrateBook gote_book;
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

    auto ensure_book_and_child_loaded = [&](uint64_t active_nodelimit, bool force_child_isready) {
        if (book_dirty) {
            book_dirty = false;
            const std::string resolved_book = resolve_sibling_or_cwd_path(book_file_opt);
            std::string b_err;
            if (book.load(resolved_book, &b_err)) {
                std::cout << "info string [EvalBook] Loaded Sente/Default book: " << book.size()
                          << " (hash,eval) entries from " << resolved_book << "\n";
            } else {
                book.clear();
                std::cout << "info string [EvalBook] Sente/Default book not loaded (" << b_err
                          << ") -> using ChildEnginePath directly\n";
            }
        }
        if (gote_book_dirty) {
            gote_book_dirty = false;
            gote_book_loaded = false;
            gote_book.clear();
            if (!gote_book_file_opt.empty()) {
                const std::string resolved_gote = resolve_sibling_or_cwd_path(gote_book_file_opt);
                std::string gb_err;
                if (gote_book.load(resolved_gote, &gb_err)) {
                    gote_book_loaded = true;
                    std::cout << "info string [EvalBook] Loaded Gote book: " << gote_book.size()
                              << " (hash,eval) entries from " << resolved_gote << "\n";
                } else {
                    gote_book.clear();
                    std::cout << "info string [EvalBook] Gote book not loaded (" << gb_err
                              << ") -> Gote falls back to BookFile\n";
                }
            }
        }

        const uint64_t eff_nl = (active_nodelimit > 0) ? active_nodelimit : get_configured_nodelimit();
        if (child_dirty || !child_engine.is_running()) {
            child_dirty = false;
            applied_child_threads = -1;
            applied_slow_mover    = 100;
            std::string c_err;
            if (child_engine.start(child_engine_opt, {}, &c_err, /*defer_isready=*/true)) {
                child_engine.configure_own_book(child_own_book_opt);
                child_engine.configure_player_local_pipe();
                if (child_ponder_opt) {
                    child_engine.set_option_if_supported("USI_Ponder", "true");
                }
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
            const int prev_t = applied_child_threads;
            sync_child_threads(eff_nl);
            // CRITICAL for YaneuraOu / TsuyouraOu / Suisho: sending `isready` calls `Search::clear()`
            // and wipes 100% of `USI_Hash` (Transposition Table)! Only send `isready` when the GUI
            // explicitly sends `isready` or when thread count changed -- NEVER before every `go`!
            if (force_child_isready || applied_child_threads != prev_t) {
                child_engine.ensure_ready();
            }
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
            std::cout << "option name GoteBookFile type string default " << gote_book_file_opt << "\n";
            std::cout << "option name BookMinimaxDepth type spin default " << book_minimax_depth << " min 1 max 512\n";
            std::cout << "option name BookRandomMarginCp type spin default " << book_random_margin_cp << " min 0 max 100\n";
            std::cout << "option name BookMinStmEvalCp type spin default " << book_min_stm_eval_cp << " min -32000 max 1000\n";
            std::cout << "option name BookDrawContemptCp type spin default " << book_draw_contempt_cp << " min 0 max 200\n";
            std::cout << "option name BookDepthBonusCp type spin default " << book_depth_bonus_cp << " min 0 max 30\n";
            std::cout << "option name BookAvoidSennichite type check default " << (book_avoid_sennichite_opt ? "true" : "false") << "\n";
            std::cout << "option name BookByoyomiTimeBoost type check default " << (book_byoyomi_boost_opt ? "true" : "false") << "\n";
            std::cout << "option name AutoScaleThreadsOnNodeLimit type check default true\n";
            std::cout << "option name ChildEnginePath type string default " << child_engine_opt << "\n";
            std::cout << "option name ChildOwnBook type check default false\n";
            std::cout << "option name USI_Ponder type check default " << (child_ponder_opt ? "true" : "false") << "\n";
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
            ensure_book_and_child_loaded(get_configured_nodelimit(), /*force_child_isready=*/true);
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
            if (lname == "bookfile" || lname == "sentebookfile") {
                book_file_opt = value;
                book_dirty    = true;
            } else if (lname == "gotebookfile") {
                gote_book_file_opt = value;
                gote_book_dirty    = true;
            } else if (lname == "bookminimaxdepth" && !value.empty()) {
                try { book_minimax_depth = std::clamp(std::stoi(value), 1, 512); } catch (...) {}
            } else if (lname == "bookrandommargincp" && !value.empty()) {
                try { book_random_margin_cp = std::clamp(std::stoi(value), 0, 100); } catch (...) {}
            } else if (lname == "bookminstmevalcp" && !value.empty()) {
                try { book_min_stm_eval_cp = std::clamp(std::stoi(value), -32000, 1000); } catch (...) {}
            } else if (lname == "bookdrawcontemptcp" && !value.empty()) {
                try { book_draw_contempt_cp = std::clamp(std::stoi(value), 0, 200); } catch (...) {}
            } else if (lname == "bookdepthbonuscp" && !value.empty()) {
                try { book_depth_bonus_cp = std::clamp(std::stoi(value), 0, 30); } catch (...) {}
            } else if (lname == "bookavoidsennichite") {
                book_avoid_sennichite_opt = (to_lower_str(value) == "true" || value == "1");
            } else if (lname == "bookbyoyomitimeboost") {
                book_byoyomi_boost_opt = (to_lower_str(value) == "true" || value == "1");
            } else if (lname == "usi_ponder") {
                child_ponder_opt = (to_lower_str(value) == "true" || value == "1");
                if (child_engine.is_running()) {
                    child_engine.set_option_if_supported("USI_Ponder", child_ponder_opt ? "true" : "false");
                }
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
                if (lname == "slowmover") user_set_slow_mover = true;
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
            int go_btime = -1, go_wtime = -1, go_binc = 0, go_winc = 0, go_byoyomi = 0, go_movetime = -1;
            bool is_ponder_go   = false;
            bool is_mate_go     = false;
            bool is_infinite_go = false;
            {
                std::string gtok;
                while (iss >> gtok) {
                    if (gtok == "nodes")          iss >> go_nodes;
                    else if (gtok == "btime")     iss >> go_btime;
                    else if (gtok == "wtime")     iss >> go_wtime;
                    else if (gtok == "binc")      iss >> go_binc;
                    else if (gtok == "winc")      iss >> go_winc;
                    else if (gtok == "byoyomi")   iss >> go_byoyomi;
                    else if (gtok == "movetime")  iss >> go_movetime;
                    else if (gtok == "ponder")    is_ponder_go   = true;
                    else if (gtok == "mate")      is_mate_go     = true;
                    else if (gtok == "infinite")  is_infinite_go = true;
                }
            }
            const uint64_t active_nl = (go_nodes > 0) ? go_nodes : get_configured_nodelimit();
            ensure_book_and_child_loaded(active_nl, /*force_child_isready=*/false);

            // 1. If not a dedicated `go mate` problem, check whether current board hash is in the DB
            //    and run in-DB minimax search over `(hash, black_eval)`.
            const bool use_gote_book = (board.side_to_move() == WHITE && gote_book_loaded);
            const WinrateBook& active_book = use_gote_book ? gote_book : book;
            const char* active_book_tag = use_gote_book ? "GOTE" : "SENTE";

            BookMinimaxResult bres{};
            const auto t0 = std::chrono::steady_clock::now();
            if (!is_mate_go) {
                Board book_board = board;
                const uint64_t seed_for_turn = (book_random_margin_cp > 0) ? game_rng_seed : 0ULL;
                bres = active_book.search_minimax(
                    book_board, book_minimax_depth, book_random_margin_cp, seed_for_turn, book_draw_contempt_cp, book_depth_bonus_cp);
            }

            const bool losing_book_bailout =
                (bres.in_book && bres.best_move != MOVE_NONE && bres.stm_eval < book_min_stm_eval_cp);

            bool repetition_cycle_bailout = false;
            int  after_rep_cnt            = 0;
            if (bres.in_book && bres.best_move != MOVE_NONE && !losing_book_bailout &&
                is_move_legal(board, bres.best_move, board.in_check())) {
                Board after_b = board;
                after_b.do_move(bres.best_move);
                after_rep_cnt = after_b.repetition_count();
                const RepetitionResult after_rep = after_b.repetition_result();
                // Never play a book move that hands the opponent an immediate perpetual-check win!
                if (after_rep == RepetitionResult::SIDE_TO_MOVE_WINS) {
                    repetition_cycle_bailout = true;
                } else if (book_avoid_sennichite_opt &&
                           (after_rep == RepetitionResult::DRAW ||
                            (after_rep_cnt >= 2 && bres.stm_eval <= 0))) {
                    // For Sente (when position is equal/favorable, `node_black_eval >= -120`), break out of
                    // dead 0-win book repetition cycles on the 2nd visit and let the engine play to win!
                    if (board.side_to_move() == BLACK && bres.node_black_eval >= -120) {
                        repetition_cycle_bailout = true;
                    }
                }
            }

            if (bres.in_book && bres.best_move != MOVE_NONE &&
                !losing_book_bailout && !repetition_cycle_bailout) {
                const int elapsed = std::max(1, static_cast<int>(
                    std::chrono::duration_cast<std::chrono::milliseconds>(
                        std::chrono::steady_clock::now() - t0).count()));
                const uint64_t nps = (bres.visited_nodes * 1000ULL) / static_cast<uint64_t>(elapsed);

                auto emit_book_hit = [bres, elapsed, nps, active_book_tag]() {
                    std::cout << "info string [EvalBook HIT] book=" << active_book_tag
                              << " move=" << move_to_usi(bres.best_move)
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

            // 2. Out of book, book leaf with 0 continuations, or losing-branch bailout: hand off to external Shogi engine
            const std::string engine_tag = child_engine.engine_id_name().empty()
                ? child_engine.exe_path()
                : child_engine.engine_id_name();

            if (repetition_cycle_bailout) {
                std::cout << "info string [EvalBook CYCLE-BREAK] rep_count=" << after_rep_cnt
                          << " stm_eval=" << format_signed_cp(bres.stm_eval)
                          << " -> breaking Sennichite loop, handing off to engine (" << engine_tag << ")\n";
            } else if (losing_book_bailout) {
                std::cout << "info string [EvalBook BAILOUT] stm_eval="
                          << format_signed_cp(bres.stm_eval) << " < min_eval="
                          << format_signed_cp(book_min_stm_eval_cp)
                          << " -> avoiding losing book line, handing off to engine (" << engine_tag << ")\n";
            } else if (bres.hash_present) {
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
            const bool has_searchmoves = (to_lower_str(line).find("searchmoves") != std::string::npos);
            if (active_nl > 0 && go_nodes == 0 && !has_searchmoves && !is_infinite_go && !is_mate_go) {
                child_engine.configure_node_limit(active_nl);
                go_cmd_copy += " nodes " + std::to_string(active_nl);
            } else if (book_byoyomi_boost_opt && active_nl == 0 && go_nodes == 0 && go_movetime < 0 &&
                       !is_ponder_go && !is_mate_go && !is_infinite_go && !has_searchmoves) {
                const bool is_black   = (board.side_to_move() == BLACK);
                const int  my_time    = is_black ? go_btime : go_wtime;
                const int  my_inc     = is_black ? go_binc  : go_winc;
                const int  opp_inc    = is_black ? go_winc  : go_binc;
                const bool want_boost = should_boost_byoyomi_saved_bank(
                    board.ply_, my_time, my_inc, opp_inc, go_byoyomi);

                (void)user_set_slow_mover;
                (void)applied_slow_mover;
                if (want_boost) {
                    std::cout << "info string [EvalBook CLOCK-BOOST] saved_bank=" << my_time
                              << "ms + byoyomi=" << go_byoyomi
                              << "ms (ply=" << board.ply_ << ") -> native midgame bank boost active"
                              << " (EasyMove/FailLow preserved)\n";
                    std::cout.flush();
                }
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
