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
#include <cmath>
#include <csignal>
#include <cstdint>
#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace {

std::atomic<bool> g_stop_requested{false};

extern "C" void on_sigint_bookgen(int sig) {
    if (g_stop_requested.exchange(true)) {
        std::signal(sig, SIG_DFL);
        std::raise(sig);
    }
}

#if defined(_WIN32)
BOOL WINAPI on_win32_ctrl_bookgen(DWORD ctrl_type) {
    if (ctrl_type == CTRL_C_EVENT || ctrl_type == CTRL_BREAK_EVENT || ctrl_type == CTRL_CLOSE_EVENT) {
        if (!g_stop_requested.exchange(true)) {
            return TRUE;
        }
    }
    return FALSE;
}
#endif

void install_ctrl_c_handler() {
    std::signal(SIGINT, on_sigint_bookgen);
#if defined(SIGTERM)
    std::signal(SIGTERM, on_sigint_bookgen);
#endif
#if defined(_WIN32)
    SetConsoleCtrlHandler(on_win32_ctrl_bookgen, TRUE);
#endif
}

constexpr uint64_t DEFAULT_12M8_NODES     = 12'800'000ULL;
constexpr int      DEFAULT_CUTOFF_EVAL_CP = 600;

enum class RepertoireSideMode {
    BOTH,      // Odd lines = Sente repertoire (Black 0cp, White diverse); Even lines = Gote repertoire (White 0cp, Black diverse)
    SENTE,     // All lines = Sente repertoire (Black 0cp best, White diverse)
    GOTE,      // All lines = Gote repertoire  (White 0cp best, Black diverse)
    SYMMETRIC  // Legacy mode: both sides use diversity margins
};

struct GenConfig {
#if defined(_WIN32)
    std::string engine_path = "shogi_engine.exe";
#else
    std::string engine_path = "./shogi_engine";
#endif
    std::string book_path            = "winrate_book.db";
    std::string eval_dir             = "";
    std::string eval_file            = "";
    std::string progress_file        = "";
    int         fv_scale             = 0;

    // Asymmetric 12.8M-node self-play line generation controls:
    //   - Self turns use `self_margin_cp` (default 0 = strict 12,800,000-node pure best move, MultiPV=1).
    //   - Opponent turns use `opening_margin_cp` / `midgame_margin_cp` + novelty bonus so opponent replies diversify.
    //   - If `black_eval > +600` -> record `(hash, 30000)` and finish current line immediately.
    //   - If `black_eval < -600` -> record `(hash, -30000)` and finish current line immediately.
    RepertoireSideMode side_mode     = RepertoireSideMode::BOTH;
    int         num_lines            = 20;
    int         target_total_nodes   = 0;
    int         max_ply              = 50;
    uint64_t    global_nodes         = DEFAULT_12M8_NODES;
    int         eval_threshold_cp    = DEFAULT_CUTOFF_EVAL_CP;

    // Move diversity controls (applied to OPPONENT turns in asymmetric mode; self turns use `self_margin_cp = 0`)
    int         self_margin_cp       = 0;    // default 0 = pure best move only on our own repertoire turns!
    int         diversity_candidates = 5;    // top K opponent moves considered per opponent ply
    int         opening_margin_cp    = 35;   // max opponent eval drop (cp) allowed in opening (ply < opening_plies)
    int         midgame_margin_cp    = 20;   // max opponent eval drop (cp) allowed after opening_plies
    int         opening_plies        = 20;   // ply boundary between opening and midgame margin
    double      novelty_bonus_cp     = 24.0; // exploration bonus (cp) for unvisited opponent branches
    double      softmax_temp_cp      = 12.0; // softmax temperature (cp) among eligible opponent moves

    // Targeted Minimax PV Hole-Fixer (`--fix-holes` / `--repair-zeros`) controls
    bool        fix_holes            = false;
    bool        repair_zeros         = false; // also re-evaluate all reachable `eval==0` internal & leaf entries
    int         fix_branch_plies     = 30;    // Stage 2 BFS ply horizon for reachable in-DB opponent side-deviations
    int         max_fix_evals        = 2000;  // max live 12.8M-node engine evaluations (0 = unlimited)

    // Suisho-Style Counterexample-Driven Win-Streak Book Builder (`--auto-99` / `--1m2s` / `--target-streak`) controls
    bool        streak_gen            = false;
    bool        auto_99_1m2s_preset   = false;       // `--auto-99` / `--1m2s`: 1-min main + 2-sec byoyomi (0 Fischer) dual Sente+Gote builder
    bool        use_byoyomi_clock_sim = false;       // true when simulating `main_time + byoyomi` (0 Fischer) clocks
    int         match_main_time_ms    = 60'000;      // initial main clock ms per side (default 60000 = 1 minute, 0 increment)
    double      clock_scale           = 0.25;        // time-compression scale for sparring clocks (0.25 = 4x faster, 1.0 = real wall-clock)
    int         target_streak         = 100;         // consecutive self-play wins required (per active side)
    uint64_t    match_nodes           = 400'000ULL;  // live sparring nodes/move when clock/byoyomi mode is not active
    int         match_byoyomi_ms      = 0;           // byoyomi ms/move after main clock expires (2000 in `--auto-99` / `--1m2s`)
    int         match_jitter_pct      = 20;          // +-pct jitter on sparring search budget (0..50)
    int         match_max_ply         = 220;         // max game plies per sparring trial (timeout = draw)
    int         adjudicate_cp         = 1200;        // out-of-book 4-ply mutual adjudication cp (0 = disabled)
    int         streak_extend_plies   = 28;          // max 12.8M-node plies mined per loss/draw chunk
    int         max_streak_evals      = 1500;        // hard compute cap on 12.8M-node searches (0 = unlimited)
    int         max_streak_trials     = 0;           // hard cap on sparring trials (0 = auto)
    int         near_miss_cp          = 100;         // mine winning games if post-book eval dips <= -near_miss_cp (0 = off)
    int         near_miss_window      = 16;          // plies after book exit monitored for near-miss dips
    double      opp_strength_mult     = 2.0;         // sparring opponent time/node multiplier (>1.0 = stronger opponent)

    // Worker / thread & persistence controls
    int         workers              = 0;
    int         threads_per_worker   = 0;
    int         hash_mb_per_worker   = 256;
    uint64_t    rng_seed             = 0;
    bool        reset_book           = false;
    bool        re_eval_existing     = false;
    bool        stats_only           = false;
};

std::string to_lower_ascii(std::string s) {
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

std::string build_position_cmd(const std::vector<Move>& history) {
    std::ostringstream oss;
    oss << "position startpos";
    if (!history.empty()) {
        oss << " moves";
        for (Move m : history) oss << ' ' << move_to_usi(m);
    }
    return oss.str();
}

Board replay_from_startpos(const std::vector<Move>& history) {
    Board b;
    b.set_startpos();
    for (Move m : history) b.do_move(m);
    return b;
}

int move_opening_heuristic_priority(Board& b, Move m) {
    int p = 0;
    if (!is_drop(m) && b.piece_at(to_sq(m)) != NO_PIECE) {
        p += see_ge(b, m, 0) ? 5000 : -2500;
    }
    if (is_promote(m)) p += 2500;
    if (!is_drop(m)) {
        const Square fsq = from_sq(m);
        const PieceType pt = type_of(b.piece_at(fsq));
        if (pt == PAWN)                        p += 450;
        else if (pt == SILVER || pt == GOLD)   p += 380;
        else if (pt == KING)                   p += 260;
        else if (pt == ROOK || pt == BISHOP)   p += 240;
        else if (pt == LANCE || pt == KNIGHT)  p -= 350;
    }
    return p;
}

int usi_result_to_stm_cp(const UsiEvalResult& r) {
    if (r.is_declare_win) return +BOOK_MATE_EVAL;
    if (!r.ok || r.is_resign) return -BOOK_MATE_EVAL;
    if (r.is_mate) {
        const int dist = std::min(999, std::abs(r.mate_plies));
        return (r.mate_plies >= 0) ? +(BOOK_MATE_EVAL - dist) : -(BOOK_MATE_EVAL - dist);
    }
    return std::clamp(r.score_stm_cp, -(BOOK_MATE_EVAL - 1000), +(BOOK_MATE_EVAL - 1000));
}


int child_eval_result_to_mover_cp(const UsiEvalResult& child_r) {
    if (child_r.is_declare_win) return -(BOOK_MATE_EVAL - 1);
    if (!child_r.ok)            return -(BOOK_MATE_EVAL - 1);
    if (child_r.is_resign)      return +(BOOK_MATE_EVAL - 1);
    if (child_r.is_mate) {
        const int dist = std::min(998, std::abs(child_r.mate_plies));
        return (child_r.mate_plies >= 0)
            ? -(BOOK_MATE_EVAL - (dist + 1))
            : +(BOOK_MATE_EVAL - (dist + 1));
    }
    return -std::clamp(child_r.score_stm_cp, -(BOOK_MATE_EVAL - 1000), +(BOOK_MATE_EVAL - 1000));
}

int apply_decisive_cutoff(int raw_black_eval, int threshold_cp, bool& out_triggered) noexcept {
    out_triggered = false;
    if (threshold_cp > 0) {
        if (raw_black_eval > threshold_cp) {
            out_triggered = true;
            return +BOOK_MATE_EVAL; // +30000
        }
        if (raw_black_eval < -threshold_cp) {
            out_triggered = true;
            return -BOOK_MATE_EVAL; // -30000
        }
    }
    return raw_black_eval;
}

int watchdog_ms_for_nodes(uint64_t nodes) {
    const uint64_t est_ms = (nodes / 2ULL) + 60000ULL;
    return static_cast<int>(std::min<uint64_t>(est_ms, 3600000ULL));
}

// Defense-in-depth score extractor: even if an external engine omits `info ... score cp ...`
// on an instant TT/forced move despite `PvInterval=0`, probes the child position once so a
// fake `0 cp` is NEVER written into `winrate_book.db`.
int verified_usi_stm_cp(ExternalUsiEngine& eng,
                        const std::vector<Move>& hist,
                        const UsiEvalResult& r,
                        uint64_t fallback_nodes) {
    if (r.is_declare_win || !r.ok || r.is_resign || r.has_score || r.best_move == MOVE_NONE) {
        return usi_result_to_stm_cp(r);
    }
    std::vector<Move> ch_hist = hist;
    ch_hist.push_back(r.best_move);
    const uint64_t fnodes = std::max<uint64_t>(2000ULL, fallback_nodes / 8ULL);
    std::ostringstream foss;
    foss << "go nodes " << fnodes;
    const UsiEvalResult cr = eng.run_search(build_position_cmd(ch_hist), foss.str(), {}, watchdog_ms_for_nodes(fnodes));
    return child_eval_result_to_mover_cp(cr);
}

std::string format_signed_cp(int cp) {
    return (cp >= 0) ? ("+" + std::to_string(cp)) : std::to_string(cp);
}

struct GlobalPlyEval {
    std::vector<GreedyCandidateMove> raw_candidates; // unfiltered sorted candidates (for session caching)
    std::vector<GreedyCandidateMove> candidates;     // cycle-filtered candidates for move selection
    int      root_stm_cp     = 0;
    int      reached_depth   = 0;
    uint64_t searched_nodes  = 0;
    bool     is_declare_win  = false;
    bool     is_resign       = false;
};

// ============================================================================
// Evaluate Current Position at `cfg.global_nodes` (12,800,000 nodes):
//   - On SELF turns (`active_margin_cp == 0`): runs pure `MultiPV=1` full-depth search (`want_k = 1`).
//   - On OPPONENT turns (`active_margin_cp > 0`): runs `MultiPV = K + 1` (or parallel worker pool)
//     to discover diverse strong opponent replies within `active_margin_cp`.
// ============================================================================
GlobalPlyEval evaluate_global_ply(
    std::vector<std::unique_ptr<ExternalUsiEngine>>& pool,
    const std::vector<Move>& hist,
    int active_margin_cp,
    const GenConfig& cfg,
    const std::unordered_map<uint64_t, uint32_t>& visit_counts,
    const std::unordered_set<uint64_t>& episode_seen_hashes) {

    GlobalPlyEval res{};

    Board b = replay_from_startpos(hist);
    MoveList legal;
    generate_legal_moves(b, legal);
    if (legal.empty()) {
        res.is_resign = true;
        return res;
    }

    const size_t total_legal = static_cast<size_t>(legal.size());
    const int want_k = (active_margin_cp <= 0)
        ? 1
        : std::clamp(cfg.diversity_candidates + 1, 2, static_cast<int>(total_legal));

    auto lookup_visits = [&](uint64_t ch) -> uint32_t {
        const auto it = visit_counts.find(ch);
        return (it != visit_counts.end()) ? it->second : 0u;
    };

    auto finalize_candidates = [&](std::vector<GreedyCandidateMove>& out) {
        if (out.empty()) return;
        std::sort(out.begin(), out.end(), [](const GreedyCandidateMove& a, const GreedyCandidateMove& b2) {
            return a.mover_cp > b2.mover_cp;
        });
        res.root_stm_cp    = out.front().mover_cp;
        res.raw_candidates = out;

        if (out.size() > 1) {
            std::vector<GreedyCandidateMove> non_cycle;
            non_cycle.reserve(out.size());
            for (const auto& c : out) {
                if (episode_seen_hashes.find(c.child_hash) == episode_seen_hashes.end()) {
                    non_cycle.push_back(c);
                }
            }
            if (!non_cycle.empty()) {
                out = std::move(non_cycle);
            }
        }
        res.candidates = std::move(out);
    };

    ExternalUsiEngine& main_eng = *pool[0];

    // Path A: Native MultiPV search on OPPONENT turns when supported (TsuyouraOu / Suisho 5 / YaneuraOu)
    if (want_k >= 2 && total_legal > 1 && main_eng.has_option("MultiPV")) {
        const int mpv = std::min<int>(static_cast<int>(total_legal), want_k);
        if (main_eng.set_option_if_supported("MultiPV", std::to_string(mpv))) {
            main_eng.set_option_if_supported("PvInterval", "0");

            struct MpvSlot {
                int  depth    = -1;
                Move move     = MOVE_NONE;
                int  mover_cp = -BOOK_MATE_EVAL;
                bool is_exact = false;
            };
            std::unordered_map<int, MpvSlot> mpv_map;

            const uint64_t mpv_nodes = cfg.global_nodes;
            std::ostringstream go_oss;
            go_oss << "go nodes " << mpv_nodes;

            const UsiEvalResult root_r = main_eng.run_search(
                build_position_cmd(hist), go_oss.str(),
                [&](const std::string& info_line) {
                    std::istringstream iss(info_line);
                    std::string tok;
                    iss >> tok; // "info"
                    int cur_mpv = 1;
                    int cur_depth = 0;
                    bool has_sc = false;
                    bool is_bound = false;
                    int sc_cp = 0;
                    std::string first_pv;

                    while (iss >> tok) {
                        if (tok == "string") return;
                        if (tok == "multipv") {
                            iss >> cur_mpv;
                        } else if (tok == "depth") {
                            iss >> cur_depth;
                        } else if (tok == "score") {
                            std::string kind;
                            if (iss >> kind) {
                                if (kind == "cp") {
                                    int raw_cp = 0;
                                    if (iss >> raw_cp) {
                                        has_sc = true;
                                        sc_cp  = std::clamp(raw_cp, -(BOOK_MATE_EVAL - 1000), +(BOOK_MATE_EVAL - 1000));
                                    }
                                } else if (kind == "mate") {
                                    std::string ms;
                                    if (iss >> ms) {
                                        has_sc = true;
                                        if (ms == "+") sc_cp = BOOK_MATE_EVAL - 1;
                                        else if (ms == "-") sc_cp = -(BOOK_MATE_EVAL - 1);
                                        else {
                                            try {
                                                int m = std::stoi(ms);
                                                sc_cp = (m >= 0)
                                                    ? +(BOOK_MATE_EVAL - std::min(999, std::abs(m)))
                                                    : -(BOOK_MATE_EVAL - std::min(999, std::abs(m)));
                                            } catch (...) {}
                                        }
                                    }
                                }
                            }
                        } else if (tok == "lowerbound" || tok == "upperbound") {
                            is_bound = true;
                        } else if (tok == "pv") {
                            iss >> first_pv;
                            break;
                        }
                    }
                    if (has_sc && !first_pv.empty()) {
                        const Move pm = usi_to_move(first_pv);
                        if (pm != MOVE_NONE && is_move_legal(b, pm, b.in_check())) {
                            auto& slot = mpv_map[cur_mpv];
                            const bool exact = !is_bound;
                            if (cur_depth > slot.depth ||
                                (cur_depth == slot.depth && (exact || !slot.is_exact))) {
                                slot = MpvSlot{cur_depth, pm, sc_cp, exact};
                            }
                        }
                    }
                }, watchdog_ms_for_nodes(mpv_nodes));

            main_eng.set_option_if_supported("MultiPV", "1");

            res.reached_depth  = root_r.depth;
            res.searched_nodes = root_r.nodes;

            if (root_r.is_declare_win) { res.is_declare_win = true; return res; }
            if (!root_r.ok || root_r.is_resign) { res.is_resign = true; return res; }

            std::vector<GreedyCandidateMove> out;
            std::unordered_set<uint32_t> seen_m;
            for (int idx = 1; idx <= mpv; ++idx) {
                auto it = mpv_map.find(idx);
                if (it == mpv_map.end() || it->second.move == MOVE_NONE) continue;
                const Move m = it->second.move;
                if (!seen_m.insert(static_cast<uint32_t>(m)).second) continue;
                b.do_move(m, false);
                const uint64_t ch = b.hash();
                b.undo_move(m);
                out.push_back(GreedyCandidateMove{m, ch, it->second.mover_cp, lookup_visits(ch)});
            }
            if (root_r.best_move != MOVE_NONE &&
                is_move_legal(b, root_r.best_move, b.in_check()) &&
                seen_m.insert(static_cast<uint32_t>(root_r.best_move)).second) {
                b.do_move(root_r.best_move, false);
                const uint64_t ch = b.hash();
                b.undo_move(root_r.best_move);
                out.push_back(GreedyCandidateMove{
                    root_r.best_move, ch, usi_result_to_stm_cp(root_r), lookup_visits(ch)
                });
            }
            if (!out.empty()) {
                finalize_candidates(out);
                return res;
            }
        }
    }

    // Path B1: SELF turns (`want_k == 1`) or forced 1-move turns -> pure 12.8M-node `MultiPV=1` best-move search!
    if (want_k <= 1 || total_legal == 1) {
        std::ostringstream root_go;
        root_go << "go nodes " << cfg.global_nodes;
        const UsiEvalResult root_r = main_eng.run_search(
            build_position_cmd(hist), root_go.str(), {}, watchdog_ms_for_nodes(cfg.global_nodes));
        res.reached_depth  = root_r.depth;
        res.searched_nodes = root_r.nodes;

        if (root_r.is_declare_win) { res.is_declare_win = true; return res; }
        if (!root_r.ok || root_r.is_resign || root_r.best_move == MOVE_NONE ||
            !is_move_legal(b, root_r.best_move, b.in_check())) {
            res.is_resign = true;
            return res;
        }
        b.do_move(root_r.best_move, false);
        const uint64_t ch = b.hash();
        b.undo_move(root_r.best_move);
        const int sc = verified_usi_stm_cp(main_eng, hist, root_r, cfg.global_nodes);
        res.root_stm_cp = sc;
        GreedyCandidateMove gcm{root_r.best_move, ch, sc, lookup_visits(ch)};
        res.raw_candidates.push_back(gcm);
        res.candidates.push_back(gcm);
        return res;
    }

    // Path B2: Non-MultiPV engine (`shogi_engine`) on OPPONENT turns
    const uint64_t root_probe_nodes = std::max<uint64_t>(200ULL, cfg.global_nodes / 8ULL);
    std::ostringstream probe_go;
    probe_go << "go nodes " << root_probe_nodes;
    const UsiEvalResult root_r = main_eng.run_search(
        build_position_cmd(hist), probe_go.str(), {}, watchdog_ms_for_nodes(root_probe_nodes));
    if (root_r.is_declare_win) { res.is_declare_win = true; return res; }
    if (!root_r.ok || root_r.is_resign || root_r.best_move == MOVE_NONE ||
         !is_move_legal(b, root_r.best_move, b.in_check())) {
        res.is_resign = true;
        return res;
    }

    std::atomic<uint64_t> total_ply_nodes{root_r.nodes};
    std::atomic<int>      max_ply_depth{root_r.depth};

    struct PreMove {
        Move     m;
        uint64_t ch;
        int      heur;
        int      pre_cp;
    };
    std::vector<PreMove> pre;
    pre.reserve(total_legal);
    for (int i = 0; i < legal.size(); ++i) {
        const Move m = legal[i];
        const int hp = (m == root_r.best_move) ? 1000000 : move_opening_heuristic_priority(b, m);
        b.do_move(m, false);
        const uint64_t ch = b.hash();
        b.undo_move(m);
        pre.push_back(PreMove{m, ch, hp, -BOOK_MATE_EVAL});
    }
    std::sort(pre.begin(), pre.end(), [](const PreMove& a, const PreMove& b2) {
        return a.heur > b2.heur;
    });
    if (pre.size() > 14) {
        pre.resize(14);
    }

    const size_t other_cnt = (pre.size() > 1) ? (pre.size() - 1) : 1;
    const uint64_t pre_nodes = std::clamp<uint64_t>(
        (cfg.global_nodes / 8ULL) / static_cast<uint64_t>(other_cnt), 100ULL, 200000ULL);
    std::ostringstream pre_go;
    pre_go << "go nodes " << pre_nodes;
    const std::string pre_go_str = pre_go.str();

    {
        std::atomic<size_t> next_p{0};
        const int use_w = std::min<int>(static_cast<int>(pool.size()), static_cast<int>(pre.size()));
        const int pre_wd_ms = watchdog_ms_for_nodes(pre_nodes);
        std::vector<std::thread> ths;
        for (int w = 0; w < use_w; ++w) {
            ths.emplace_back([&, w]() {
                ExternalUsiEngine& eng = *pool[static_cast<size_t>(w)];
                std::vector<Move> ch_hist = hist;
                while (true) {
                    const size_t idx = next_p.fetch_add(1);
                    if (idx >= pre.size()) break;
                    if (pre[idx].m == root_r.best_move) {
                        pre[idx].pre_cp = usi_result_to_stm_cp(root_r);
                        continue;
                    }
                    ch_hist.push_back(pre[idx].m);
                    const UsiEvalResult r = eng.run_search(build_position_cmd(ch_hist), pre_go_str, {}, pre_wd_ms);
                    ch_hist.pop_back();
                    total_ply_nodes.fetch_add(r.nodes, std::memory_order_relaxed);
                    pre[idx].pre_cp = child_eval_result_to_mover_cp(r);
                }
            });
        }
        for (auto& th : ths) th.join();
    }

    std::sort(pre.begin(), pre.end(), [&](const PreMove& a, const PreMove& b2) {
        if ((a.m == root_r.best_move) != (b2.m == root_r.best_move)) return a.m == root_r.best_move;
        return a.pre_cp > b2.pre_cp;
    });
    if (pre.size() > static_cast<size_t>(want_k)) {
        pre.resize(static_cast<size_t>(want_k));
    }

    const uint64_t spent_nodes = root_probe_nodes + pre_nodes * static_cast<uint64_t>(other_cnt);
    const uint64_t rem_budget  = (cfg.global_nodes > spent_nodes)
        ? (cfg.global_nodes - spent_nodes)
        : (cfg.global_nodes / 2ULL);
    const uint64_t cand_nodes  = std::max<uint64_t>(
        250ULL, rem_budget / static_cast<uint64_t>(std::max<size_t>(1, pre.size())));

    std::vector<GreedyCandidateMove> out(pre.size());
    {
        std::atomic<size_t> next_f{0};
        const int use_w = std::min<int>(static_cast<int>(pool.size()), static_cast<int>(pre.size()));
        std::ostringstream cand_go;
        cand_go << "go nodes " << cand_nodes;
        const std::string full_go_str = cand_go.str();
        const int cand_wd_ms = watchdog_ms_for_nodes(cand_nodes);
        std::vector<std::thread> ths;
        for (int w = 0; w < use_w; ++w) {
            ths.emplace_back([&, w]() {
                ExternalUsiEngine& eng = *pool[static_cast<size_t>(w)];
                std::vector<Move> ch_hist = hist;
                while (true) {
                    const size_t idx = next_f.fetch_add(1);
                    if (idx >= pre.size()) break;
                    ch_hist.push_back(pre[idx].m);
                    const UsiEvalResult r = eng.run_search(build_position_cmd(ch_hist), full_go_str, {}, cand_wd_ms);
                    ch_hist.pop_back();
                    total_ply_nodes.fetch_add(r.nodes, std::memory_order_relaxed);
                    int prev_d = max_ply_depth.load(std::memory_order_relaxed);
                    const int d1 = r.depth + 1;
                    while (d1 > prev_d && !max_ply_depth.compare_exchange_weak(prev_d, d1)) {}
                    out[idx] = GreedyCandidateMove{
                        pre[idx].m, pre[idx].ch, child_eval_result_to_mover_cp(r), lookup_visits(pre[idx].ch)
                    };
                }
            });
        }
        for (auto& th : ths) th.join();
    }

    res.reached_depth  = max_ply_depth.load(std::memory_order_relaxed);
    res.searched_nodes = total_ply_nodes.load(std::memory_order_relaxed);
    finalize_candidates(out);
    return res;
}

// ============================================================================
// Pure ASCII Diagnostics Reporter (`--stats`)
// ============================================================================
void print_book_diagnostics(const WinrateBook& book, const std::string& label) {
    std::cout << "\n=== [" << label << " | Total Entries: " << book.size() << "] ===\n";
    if (book.empty()) {
        std::cout << "  (Book is empty)\n";
        return;
    }

    size_t sente_blessed = 0, gote_blessed = 0, opp_only = 0;
    for (const auto& kv : book.entries()) {
        const uint8_t m = book.get_rep_mask(kv.first);
        if (m & BOOK_REP_SENTE) ++sente_blessed;
        if (m & BOOK_REP_GOTE)  ++gote_blessed;
        if (m == BOOK_REP_NONE) ++opp_only;
    }
    std::cout << "  [Repertoire Entries] Sente-best=" << sente_blessed
              << ", Gote-best=" << gote_blessed
              << ", Opponent-branch=" << opp_only << "\n";

    Board root;
    root.set_startpos();
    const BookMinimaxResult root_mm = book.search_minimax(root, DEFAULT_BOOK_MINIMAX_DEPTH);
    if (root_mm.in_book && root_mm.best_move != MOVE_NONE) {
        std::cout << "  [Sente Root Minimax Best] " << move_to_usi(root_mm.best_move)
                  << " (black_eval=" << format_signed_cp(root_mm.black_eval)
                  << " cp, pv_len=" << root_mm.reached_depth << " ply:";
        for (size_t i = 0; i < std::min<size_t>(12, root_mm.pv.size()); ++i) {
            std::cout << ' ' << move_to_usi(root_mm.pv[i]);
        }
        if (root_mm.pv.size() > 12) std::cout << " ...";
        std::cout << ")\n";
    } else {
        std::cout << "  [Sente Root Minimax Best] NO BOOK HIT (0 ply)\n";
    }

    const char* major_first_moves[] = {"7g7f", "2g2f", "5g5f", "6i7h", "7i6h", "3g3f", "3i4h", "6g6f"};
    std::cout << "  [Gote Minimax Replies vs 8 Major First Moves]\n";
    int gote_covered = 0;
    for (const char* m_usi : major_first_moves) {
        Board b;
        b.set_startpos();
        b.do_move(usi_to_move(m_usi));
        const BookMinimaxResult gr = book.search_minimax(b, DEFAULT_BOOK_MINIMAX_DEPTH);
        if (gr.in_book && gr.best_move != MOVE_NONE) {
            ++gote_covered;
            std::cout << "    vs B:" << m_usi << " -> W:" << move_to_usi(gr.best_move)
                      << " (gote_eval=" << format_signed_cp(gr.stm_eval)
                      << " cp, black_eval=" << format_signed_cp(gr.black_eval)
                      << " cp, pv_len=" << gr.reached_depth << " ply)\n";
        } else {
            std::cout << "    vs B:" << m_usi << " -> [NOT IN BOOK / 0 ply]\n";
        }
    }
    std::cout << "  => Gote Major-8 First-Move Coverage: " << gote_covered << " / 8 ("
              << (gote_covered * 100 / 8) << "%)\n";
    std::cout.flush();
}

// ============================================================================
// Targeted Minimax PV Hole-Fixer Mode (`--fix-holes` / `--verify-pv`)
//   Directly targets & collapses fake high-eval minimax main lines ("holes"
//   where an opponent's 1st-best reply PV1 was missing in a partial margin-2 DB,
//   or truncated mid-line leaves) without needing 300k-1M brute-force nodes:
//     - Stage 1: Certifies primary Sente root minimax PV (`startpos`) and
//                primary Gote root minimax PVs (all DB-present 1st moves) 100% hole-free.
//     - Stage 2: BFS over reachable in-DB opponent side-deviations up to
//                `--fix-branch-plies` (shallowest ply first) so multi-threaded
//                opponent deviations in the opening also hit certified hole-free sub-PVs.
// ============================================================================
int run_fix_holes_mode(WinrateBook& book,
                       ExternalUsiEngine& eng,
                       const GenConfig& cfg) {
    const size_t initial_db_size = book.size();
    const auto t_start = std::chrono::steady_clock::now();

    bool pure_two_col = (cfg.side_mode == RepertoireSideMode::SYMMETRIC);
    if (!pure_two_col && !book.empty()) {
        bool any_non_both = false;
        for (const auto& kv : book.entries()) {
            if (book.get_rep_mask(kv.first) != BOOK_REP_BOTH) {
                any_non_both = true;
                break;
            }
        }
        if (!any_non_both) pure_two_col = true;
    }

    PvHoleFixSession sess;
    sess.cutoff_threshold_cp = cfg.eval_threshold_cp;
    sess.max_ply             = cfg.max_ply;
    sess.minimax_depth       = DEFAULT_BOOK_MINIMAX_DEPTH;
    sess.symmetric_rep_tags  = pure_two_col;

    eng.set_option_if_supported("MultiPV", "1");
    eng.send_usinewgame();
    eng.ensure_ready();

    std::ostringstream go_oss;
    go_oss << "go nodes " << cfg.global_nodes;
    const std::string go_cmd = go_oss.str();
    const int wd_ms = watchdog_ms_for_nodes(cfg.global_nodes);

    auto eval_fn = [&](const Board& b, const std::vector<Move>& hist) -> PvBestEvalQueryResult {
        const auto t0 = std::chrono::steady_clock::now();
        const UsiEvalResult r = eng.run_search(build_position_cmd(hist), go_cmd, {}, wd_ms);
        const int ms = static_cast<int>(
            std::chrono::duration_cast<std::chrono::milliseconds>(
                std::chrono::steady_clock::now() - t0).count());

        PvBestEvalQueryResult out{};
        out.ok             = r.ok;
        out.is_declare_win = r.is_declare_win;
        out.is_resign      = (!r.ok || r.is_resign);
        out.best_move      = r.best_move;
        out.depth          = r.depth;
        out.nodes          = r.nodes;
        out.elapsed_ms     = ms;

        Board b_mut = b;
        if (r.ok && !r.is_declare_win && !r.is_resign &&
            r.best_move != MOVE_NONE && is_move_legal(b_mut, r.best_move, b_mut.in_check())) {
            const int sc = verified_usi_stm_cp(eng, hist, r, cfg.global_nodes);
            out.raw_black_eval = (b.side_to_move() == BLACK) ? sc : -sc;
        } else if (r.is_declare_win) {
            out.raw_black_eval = (b.side_to_move() == BLACK) ? +BOOK_MATE_EVAL : -BOOK_MATE_EVAL;
        } else {
            out.raw_black_eval = (b.side_to_move() == BLACK) ? -BOOK_MATE_EVAL : +BOOK_MATE_EVAL;
        }
        return out;
    };

    size_t unsaved_mutations = 0;
    auto on_record_fn = [&](uint64_t h, int beval, uint8_t rmask) {
        WinrateBook::append_record(cfg.book_path, h, beval, rmask);
        ++unsaved_mutations;
        if (unsaved_mutations >= 25) {
            std::string serr;
            book.save_atomic(cfg.book_path, &serr);
            unsaved_mutations = 0;
        }
    };

    auto budget_reached = [&]() -> bool {
        if (g_stop_requested.load(std::memory_order_relaxed)) return true;
        return (cfg.max_fix_evals > 0 && sess.eval_calls >= static_cast<size_t>(cfg.max_fix_evals));
    };

    auto log_step = [&](const char* stage_tag, const std::string& label, const PvRepairStepReport& rep) {
        const char side_ch = (rep.mover_color == BLACK) ? 'B' : 'W';
        const std::string mv_str = (rep.move != MOVE_NONE) ? move_to_usi(rep.move) : "(leaf)";
        std::cout << "  [FixHoles #" << std::setw(3) << sess.eval_calls
                  << " | " << stage_tag << " " << label
                  << " | ply=" << rep.ply_from_startpos << "/" << rep.pv_total_plies << "] ";
        if (rep.action == PvStepAction::PLUGGED_OPPONENT_PV1) {
            std::cout << "HOLE PLUGGED: " << side_ch << ":" << mv_str
                      << " (missing PV1) -> black_eval=" << format_signed_cp(rep.stored_black_eval)
                      << " cp (minimax " << format_signed_cp(rep.old_minimax_black_eval)
                      << " -> " << format_signed_cp(rep.new_minimax_black_eval) << " cp)";
        } else if (rep.action == PvStepAction::EXTENDED_LEAF) {
            std::cout << "LEAF EXTENDED: " << side_ch << ":" << mv_str
                      << " -> black_eval=" << format_signed_cp(rep.stored_black_eval)
                      << " cp (minimax " << format_signed_cp(rep.old_minimax_black_eval)
                      << " -> " << format_signed_cp(rep.new_minimax_black_eval) << " cp)";
        } else if (rep.action == PvStepAction::UPGRADED_LEAF_REP) {
            std::cout << "REP BLESSED: " << side_ch << ":" << mv_str
                      << " -> black_eval=" << format_signed_cp(rep.stored_black_eval)
                      << " cp (minimax " << format_signed_cp(rep.old_minimax_black_eval)
                      << " -> " << format_signed_cp(rep.new_minimax_black_eval) << " cp)";
        } else if (rep.action == PvStepAction::CORRECTED_CUTOFF_LEAF) {
            std::cout << "CUTOFF CORRECTED: " << side_ch << ":" << mv_str
                      << " -> black_eval=" << format_signed_cp(rep.stored_black_eval)
                      << " cp (minimax " << format_signed_cp(rep.old_minimax_black_eval)
                      << " -> " << format_signed_cp(rep.new_minimax_black_eval) << " cp)";
        } else {
            std::cout << "VERIFIED OK: " << side_ch << ":" << mv_str
                      << " (PV1 in DB, minimax=" << format_signed_cp(rep.old_minimax_black_eval) << " cp)";
        }
        std::cout << " (d=" << rep.depth << ", " << rep.elapsed_ms << " ms) [DB=" << book.size() << "]\n";
        std::cout.flush();
    };

    std::cout << "\n[FixHoles] Starting Targeted Minimax PV Hole-Fixer on '" << cfg.book_path << "'\n"
              << "  max_ply=" << cfg.max_ply
              << ", fix_branch_plies=" << cfg.fix_branch_plies
              << ", max_fix_evals=" << (cfg.max_fix_evals > 0 ? std::to_string(cfg.max_fix_evals) : "unlimited")
              << ", global_nodes=" << cfg.global_nodes
              << ", repair_zeros=" << (cfg.repair_zeros ? "all-zero-nodes" : "zero-leaves")
              << ", rep_tag_mode=" << (pure_two_col ? "2-col symmetric" : "S/G repertoire") << "\n";
    std::cout.flush();

    // Repertoire-scoped repair for suspicious stored `eval == 0` non-draw leaves (or all
    // reachable `eval == 0` nodes when `--repair-zeros` is set) created by external engines
    // whose `PvInterval` previously defaulted to 300 ms.
    if (!book.empty() && !budget_reached()) {
        struct ZeroTarget {
            std::vector<Move> hist;
            uint64_t          hash;
        };
        std::vector<ZeroTarget> zero_targets;
        std::unordered_set<uint64_t> queued_zero_hashes;

        auto collect_repertoire_zeros = [&](Color rep_side) {
            Board start_z;
            start_z.set_startpos();
            if (!book.contains(start_z.hash())) return;
            const uint8_t our_bit = (rep_side == BLACK) ? BOOK_REP_SENTE : BOOK_REP_GOTE;

            std::deque<std::vector<Move>> zq;
            std::unordered_set<uint64_t> zseen;
            zq.push_back({});
            zseen.insert(start_z.hash());

            while (!zq.empty()) {
                std::vector<Move> cur_h = std::move(zq.front());
                zq.pop_front();
                Board zb = replay_from_startpos(cur_h);
                const uint64_t zh = zb.hash();
                const bool is_our_turn = (zb.side_to_move() == rep_side);

                MoveList zleg;
                generate_legal_moves(zb, zleg);
                int eligible_kids = 0;
                for (int li = 0; li < zleg.size(); ++li) {
                    const Move zm = zleg[li];
                    zb.do_move(zm, false);
                    const uint64_t zch = zb.hash();
                    zb.undo_move(zm);
                    if (!book.contains(zch)) continue;
                    if (!pure_two_col && is_our_turn && (book.get_rep_mask(zch) & our_bit) == 0) {
                        continue;
                    }
                    ++eligible_kids;
                    if (static_cast<int>(cur_h.size()) < cfg.max_ply && zseen.insert(zch).second) {
                        auto nh = cur_h;
                        nh.push_back(zm);
                        zq.push_back(std::move(nh));
                    }
                }

                if (!cur_h.empty() &&
                    book.get_black_eval(zh, 1) == 0 &&
                    zb.repetition_result() == RepetitionResult::NONE &&
                    !zleg.empty()) {
                    if (cfg.repair_zeros || eligible_kids == 0) {
                        if (queued_zero_hashes.insert(zh).second) {
                            zero_targets.push_back(ZeroTarget{std::move(cur_h), zh});
                        }
                    }
                }
            }
        };

        if (cfg.side_mode != RepertoireSideMode::GOTE)  collect_repertoire_zeros(BLACK);
        if (cfg.side_mode != RepertoireSideMode::SENTE) collect_repertoire_zeros(WHITE);

        if (!zero_targets.empty()) {
            std::cout << "\n--- [Stage 0: Re-verifying " << zero_targets.size()
                      << " suspicious stored 0-cp " << (cfg.repair_zeros ? "node(s)" : "repertoire leaf/leaves")
                      << " with PvInterval=0] ---\n";
            std::cout.flush();
            size_t repaired_zeros = 0;
            for (const auto& zt : zero_targets) {
                if (budget_reached()) break;
                Board zb = replay_from_startpos(zt.hist);
                ++sess.eval_calls;
                PvBestEvalQueryResult vr = eval_fn(zb, zt.hist);
                sess.verified_pv1_cache.emplace(zt.hash, vr);
                if (vr.ok) {
                    bool cut = false;
                    const int fixed_beval = apply_decisive_cutoff(vr.raw_black_eval, cfg.eval_threshold_cp, cut);
                    if (fixed_beval != 0) {
                        book.put(zt.hash, fixed_beval, 1u, book.get_rep_mask(zt.hash));
                        on_record_fn(zt.hash, fixed_beval, book.get_rep_mask(zt.hash));
                        ++repaired_zeros;
                        std::cout << "  [ZeroRepair #" << std::setw(3) << sess.eval_calls
                                  << " | ply=" << std::setw(2) << zt.hist.size()
                                  << "] 0 cp -> " << format_signed_cp(fixed_beval)
                                  << " cp (d=" << vr.depth << ", " << vr.elapsed_ms << " ms)\n";
                        std::cout.flush();
                    }
                }
            }
            std::string serr;
            book.save_atomic(cfg.book_path, &serr);
            unsaved_mutations = 0;
            std::cout << "  => Stage 0 complete: repaired " << repaired_zeros << " / " << zero_targets.size()
                      << " stored 0-cp entries.\n";
            std::cout.flush();
        }
    }

    // Build Stage-1 primary root targets (Sente startpos + Gote against all DB-present 1st moves)
    struct FixTarget {
        std::string       label;
        std::vector<Move> root_hist;
    };
    std::vector<FixTarget> stage1_targets;

    const bool do_sente = (cfg.side_mode != RepertoireSideMode::GOTE);
    const bool do_gote  = (cfg.side_mode != RepertoireSideMode::SENTE);

    if (do_sente) {
        stage1_targets.push_back(FixTarget{"Sente-Root", {}});
    }

    if (do_gote) {
        Board start_b;
        start_b.set_startpos();
        const uint64_t sp_hash = start_b.hash();

        // Ensure `startpos` + Black's true 12.8M-node #1 first move exist in `book`
        if (!budget_reached()) {
            Move true_b1 = MOVE_NONE;
            auto it = sess.verified_pv1_cache.find(sp_hash);
            if (it == sess.verified_pv1_cache.end()) {
                ++sess.eval_calls;
                PvBestEvalQueryResult vr = eval_fn(start_b, {});
                sess.verified_pv1_cache.emplace(sp_hash, vr);
                true_b1 = vr.best_move;
                if (!book.contains(sp_hash) && vr.ok) {
                    bool cut = false;
                    const int sp_ev = apply_decisive_cutoff(vr.raw_black_eval, cfg.eval_threshold_cp, cut);
                    book.put(sp_hash, sp_ev, 1u, BOOK_REP_BOTH);
                    on_record_fn(sp_hash, sp_ev, book.get_rep_mask(sp_hash));
                }
                if (vr.ok && true_b1 != MOVE_NONE && is_move_legal(start_b, true_b1, start_b.in_check())) {
                    Board cb = start_b;
                    cb.do_move(true_b1);
                    const uint64_t ch = cb.hash();
                    if (!book.contains(ch)) {
                        bool cut = false;
                        const int cev = apply_decisive_cutoff(vr.raw_black_eval, cfg.eval_threshold_cp, cut);
                        const uint8_t rbit = pure_two_col ? BOOK_REP_BOTH : BOOK_REP_SENTE;
                        book.put(ch, cev, 1u, rbit);
                        on_record_fn(ch, cev, book.get_rep_mask(ch));
                        ++sess.holes_plugged;
                    }
                }
            } else {
                true_b1 = it->second.best_move;
            }

            MoveList legal1;
            generate_legal_moves(start_b, legal1);
            struct FirstMoveEntry {
                Move m;
                int  beval;
                bool is_pv1;
            };
            std::vector<FirstMoveEntry> gote_firsts;
            for (int i = 0; i < legal1.size(); ++i) {
                const Move m = legal1[i];
                start_b.do_move(m, false);
                const uint64_t ch = start_b.hash();
                start_b.undo_move(m);
                if (book.contains(ch)) {
                    gote_firsts.push_back(FirstMoveEntry{m, book.get_black_eval(ch, 0), m == true_b1});
                }
            }
            std::sort(gote_firsts.begin(), gote_firsts.end(), [](const FirstMoveEntry& a, const FirstMoveEntry& b) {
                if (a.is_pv1 != b.is_pv1) return a.is_pv1 > b.is_pv1;
                return a.beval > b.beval;
            });
            for (const auto& fm : gote_firsts) {
                stage1_targets.push_back(FixTarget{"Gote-vs-" + move_to_usi(fm.m), {fm.m}});
            }
        }
    }

    auto sweep_stage1 = [&](bool announce_each_cert) -> bool {
        bool all_clean_single_pass = true;
        while (!budget_reached()) {
            bool any_work_this_pass = false;
            for (const auto& t : stage1_targets) {
                bool worked_on_t = false;
                while (!budget_reached()) {
                    const PvRepairStepReport rep = book.step_certify_root_pv(
                        sess, t.root_hist, eval_fn, on_record_fn);
                    if (rep.action == PvStepAction::CERTIFIED) {
                        if (worked_on_t && announce_each_cert) {
                            std::cout << "  [FixHoles CERTIFIED] " << t.label
                                      << " PV certified hole-free! move="
                                      << (rep.move != MOVE_NONE ? move_to_usi(rep.move) : "(terminal)")
                                      << ", minimax_black_eval=" << format_signed_cp(rep.new_minimax_black_eval)
                                      << " cp, end_ply=" << rep.pv_total_plies << "\n";
                            std::cout.flush();
                        }
                        break;
                    }
                    worked_on_t        = true;
                    any_work_this_pass = true;
                    all_clean_single_pass = false;
                    log_step("Stage1", t.label, rep);
                }
                if (budget_reached()) break;
            }
            if (!any_work_this_pass) break;
        }
        return all_clean_single_pass || !budget_reached();
    };

    // ---- STAGE 1: Certify Primary Sente & Gote Minimax Main Lines ----
    std::cout << "\n--- [Stage 1/2: Certifying " << stage1_targets.size()
              << " Primary Minimax Main Line(s)] ---\n";
    for (const auto& t : stage1_targets) {
        Board tb = replay_from_startpos(t.root_hist);
        const BookMinimaxResult mr = book.search_minimax(tb, DEFAULT_BOOK_MINIMAX_DEPTH);
        std::cout << "  [Initial " << t.label << "] "
                  << (mr.in_book && mr.best_move != MOVE_NONE ? move_to_usi(mr.best_move) : "(no-book)")
                  << " (minimax_black_eval=" << format_signed_cp(mr.in_book ? mr.black_eval : book.get_black_eval(tb.hash(), 0))
                  << " cp, pv_len=" << mr.reached_depth << " ply)\n";
    }
    std::cout.flush();

    const bool stage1_done = sweep_stage1(/*announce_each_cert=*/true);
    {
        std::string serr;
        if (!book.save_atomic(cfg.book_path, &serr)) {
            std::cerr << "[FixHoles] ERROR saving '" << cfg.book_path << "': " << serr << "\n";
            return 1;
        }
        unsaved_mutations = 0;
    }

    if (stage1_done) {
        std::cout << "\n=== [FixHoles Stage 1 COMPLETE: All " << stage1_targets.size()
                  << " Primary Minimax Main Line(s) Certified 100% Hole-Free! Saved to "
                  << cfg.book_path << "] ===\n";
        for (const auto& t : stage1_targets) {
            Board tb = replay_from_startpos(t.root_hist);
            const BookMinimaxResult mr = book.search_minimax(tb, DEFAULT_BOOK_MINIMAX_DEPTH);
            std::cout << "  [Certified " << t.label << "] "
                      << (mr.in_book && mr.best_move != MOVE_NONE ? move_to_usi(mr.best_move) : "(terminal)")
                      << " (minimax_black_eval=" << format_signed_cp(mr.in_book ? mr.black_eval : book.get_black_eval(tb.hash(), 0))
                      << " cp, pv_len=" << mr.reached_depth << " ply)\n";
        }
        std::cout.flush();
    }

    // ---- STAGE 2: Shallowest-First BFS Over Reachable In-DB Opponent Side-Deviations ----
    size_t certified_side_subroots = 0;
    if (cfg.fix_branch_plies > 0 && !budget_reached()) {
        std::cout << "\n--- [Stage 2/2: Certifying Reachable In-DB Opponent Side-Branches (ply <= "
                  << cfg.fix_branch_plies << ")] ---\n";
        std::cout.flush();

        struct BfsItem {
            std::vector<Move> hist;
            Color             us_color;
            std::string       label;
            int               deviations;
        };

        std::unordered_set<uint64_t> counted_subroots;

        while (!budget_reached()) {
            // Re-verify Stage-1 primary roots in 0 ms in case a Stage-2 repair shifted an ancestor MIN score
            sweep_stage1(/*announce_each_cert=*/true);
            if (budget_reached()) break;

            std::deque<BfsItem> q;
            std::unordered_set<uint64_t> seen_bfs;

            for (const auto& t : stage1_targets) {
                Board rb = replay_from_startpos(t.root_hist);
                const Color us = rb.side_to_move();
                const uint64_t key = (rb.hash() << 1) ^ (us == WHITE ? 1ULL : 0ULL);
                if (seen_bfs.insert(key).second) {
                    q.push_back(BfsItem{t.root_hist, us, t.label, 0});
                }
            }

            bool did_step = false;
            while (!q.empty() && !budget_reached()) {
                BfsItem cur = std::move(q.front());
                q.pop_front();

                Board b = replay_from_startpos(cur.hist);
                const uint64_t cur_h = b.hash();
                const int ply = static_cast<int>(cur.hist.size());
                if (!book.contains(cur_h) || b.repetition_result() != RepetitionResult::NONE) {
                    continue;
                }

                if (b.side_to_move() == cur.us_color) {
                    if (cur.deviations > 0) {
                        const PvRepairStepReport rep = book.step_certify_root_pv(
                            sess, cur.hist, eval_fn, on_record_fn);
                        if (rep.action != PvStepAction::CERTIFIED) {
                            log_step("Stage2", cur.label, rep);
                            did_step = true;
                            break;
                        }
                        const uint64_t skey = (cur_h << 1) ^ (cur.us_color == WHITE ? 1ULL : 0ULL);
                        if (counted_subroots.insert(skey).second) {
                            ++certified_side_subroots;
                        }
                    }

                    if (ply < cfg.fix_branch_plies) {
                        Board pb = b;
                        const BookMinimaxResult mr = book.search_minimax(pb, DEFAULT_BOOK_MINIMAX_DEPTH);
                        if (mr.in_book && mr.best_move != MOVE_NONE &&
                            is_move_legal(b, mr.best_move, b.in_check())) {
                            b.do_move(mr.best_move, false);
                            const uint64_t nh = b.hash();
                            b.undo_move(mr.best_move);
                            const uint64_t nkey = (nh << 1) ^ (cur.us_color == WHITE ? 1ULL : 0ULL);
                            if (seen_bfs.insert(nkey).second) {
                                std::vector<Move> nhist = cur.hist;
                                nhist.push_back(mr.best_move);
                                q.push_back(BfsItem{std::move(nhist), cur.us_color, cur.label, cur.deviations});
                            }
                        }
                    }
                } else {
                    if (ply >= cfg.fix_branch_plies) {
                        continue;
                    }
                    // Ensure opponent turn itself has its PV1 verified
                    if (sess.verified_pv1_cache.find(cur_h) == sess.verified_pv1_cache.end()) {
                        // Trigger via parent or direct evaluation
                        ++sess.eval_calls;
                        PvBestEvalQueryResult vr = eval_fn(b, cur.hist);
                        sess.verified_pv1_cache.emplace(cur_h, vr);
                        if (vr.ok && !vr.is_declare_win && !vr.is_resign &&
                            vr.best_move != MOVE_NONE && is_move_legal(b, vr.best_move, b.in_check())) {
                            Board cb = b;
                            cb.do_move(vr.best_move);
                            const uint64_t nh = cb.hash();
                            if (!book.contains(nh)) {
                                bool cut = false;
                                int cev = apply_decisive_cutoff(vr.raw_black_eval, cfg.eval_threshold_cp, cut);
                                const RepetitionResult crep = cb.repetition_result();
                                if (crep == RepetitionResult::DRAW) cev = 0;
                                else if (crep == RepetitionResult::SIDE_TO_MOVE_WINS)
                                    cev = (cb.side_to_move() == BLACK) ? +BOOK_MATE_EVAL : -BOOK_MATE_EVAL;
                                else if (crep == RepetitionResult::SIDE_TO_MOVE_LOSES)
                                    cev = (cb.side_to_move() == BLACK) ? -BOOK_MATE_EVAL : +BOOK_MATE_EVAL;
                                const uint8_t rbit = pure_two_col
                                    ? BOOK_REP_BOTH
                                    : ((b.side_to_move() == BLACK) ? BOOK_REP_SENTE : BOOK_REP_GOTE);
                                book.put(nh, cev, 1u, rbit);
                                on_record_fn(nh, cev, book.get_rep_mask(nh));
                                ++sess.holes_plugged;
                            }
                        }
                        did_step = true;
                        break;
                    }

                    MoveList legal;
                    generate_legal_moves(b, legal);
                    struct OppReply {
                        Move     m;
                        uint64_t ch;
                        int      beval;
                    };
                    std::vector<OppReply> replies;
                    for (int i = 0; i < legal.size(); ++i) {
                        const Move m = legal[i];
                        b.do_move(m, false);
                        const uint64_t ch = b.hash();
                        b.undo_move(m);
                        if (book.contains(ch)) {
                            replies.push_back(OppReply{m, ch, book.get_black_eval(ch, 0)});
                        }
                    }
                    const bool opp_is_black = (b.side_to_move() == BLACK);
                    std::sort(replies.begin(), replies.end(), [opp_is_black](const OppReply& a, const OppReply& b2) {
                        return opp_is_black ? (a.beval > b2.beval) : (a.beval < b2.beval);
                    });

                    for (size_t ri = 0; ri < replies.size(); ++ri) {
                        const uint64_t nkey = (replies[ri].ch << 1) ^ (cur.us_color == WHITE ? 1ULL : 0ULL);
                        if (seen_bfs.insert(nkey).second) {
                            std::vector<Move> nhist = cur.hist;
                            nhist.push_back(replies[ri].m);
                            const int next_dev = cur.deviations + (ri == 0 ? 0 : 1);
                            std::string nlabel = (ri == 0 && cur.deviations == 0)
                                ? cur.label
                                : (cur.label + "@p" + std::to_string(ply + 1) + ":" + move_to_usi(replies[ri].m));
                            q.push_back(BfsItem{std::move(nhist), cur.us_color, std::move(nlabel), next_dev});
                        }
                    }
                }
            }

            if (!did_step) {
                std::cout << "\n=== [FixHoles Stage 2 COMPLETE: Certified all " << certified_side_subroots
                          << " reachable opponent side-branch sub-PV(s) up to ply "
                          << cfg.fix_branch_plies << "!] ===\n";
                std::cout.flush();
                break;
            }
        }
    }

    {
        std::string serr;
        if (!book.save_atomic(cfg.book_path, &serr)) {
            std::cerr << "[FixHoles] ERROR saving '" << cfg.book_path << "': " << serr << "\n";
            return 1;
        }
    }

    const int total_sec = static_cast<int>(
        std::chrono::duration_cast<std::chrono::seconds>(
            std::chrono::steady_clock::now() - t_start).count());

    print_book_diagnostics(book, "After FixHoles Evaluation Book (" + cfg.book_path + ")");
    std::cout << "[FixHoles] Summary: DB grew " << initial_db_size << " -> " << book.size()
              << " (+" << (book.size() >= initial_db_size ? (book.size() - initial_db_size) : 0) << " positions)"
              << " | live_evals=" << sess.eval_calls
              << ", holes_plugged=" << sess.holes_plugged
              << ", leaves_extended=" << sess.leaves_extended
              << ", verified_ok=" << sess.verified_ok
              << ", side_subPVs_certified=" << certified_side_subroots
              << " (" << total_sec << " s).\n";
    return 0;
}

// ============================================================================
// Suisho-Style Counterexample-Driven Win-Streak Book Builder (`--streak-gen`)
//   Plays fast live sparring games (`Book + Engine` vs `Bookless Opponent Engine`)
//   and ONLY spends 12.8M-node evaluations on the exact opponent deviation /
//   book leaf where a loss or draw actually occurred, repeating until
//   `cfg.target_streak` consecutive wins are achieved (or hard budget cap hits).
// ============================================================================
int run_streak_book_mode(
    WinrateBook& book,
    ExternalUsiEngine& us_eng,
    const GenConfig& cfg,
    int actual_threads,
    const std::function<bool(ExternalUsiEngine&, int, int)>& configure_eng_fn) {

    const size_t initial_db_size = book.size();
    const auto   t_start         = std::chrono::steady_clock::now();

    // Start an isolated bookless opponent engine so its Transposition Table never
    // shares 12.8M-node mining entries with `us_eng` (falls back cleanly if needed).
    auto opp_eng_holder = std::make_unique<ExternalUsiEngine>();
    ExternalUsiEngine* opp_eng_ptr = &us_eng;
    bool separate_opp_proc = false;
    {
        std::string opp_err;
        const int opp_hash_mb = std::clamp(cfg.hash_mb_per_worker, 16, 128);
        if (opp_eng_holder->start(cfg.engine_path, {}, &opp_err, /*defer_isready=*/true) &&
            configure_eng_fn(*opp_eng_holder, actual_threads, opp_hash_mb)) {
            opp_eng_ptr       = opp_eng_holder.get();
            separate_opp_proc = true;
        }
    }

    us_eng.set_option_if_supported("MultiPV", "1");
    us_eng.ensure_ready();
    opp_eng_ptr->set_option_if_supported("MultiPV", "1");
    opp_eng_ptr->ensure_ready();

    std::ostringstream deep_go_oss;
    deep_go_oss << "go nodes " << cfg.global_nodes;
    const std::string deep_go_cmd = deep_go_oss.str();
    const int deep_wd_ms = watchdog_ms_for_nodes(cfg.global_nodes);

    StreakCounterexampleConfig mcfg;
    mcfg.cutoff_threshold_cp = cfg.eval_threshold_cp;
    mcfg.extend_plies        = std::clamp(cfg.streak_extend_plies, 4, 120);
    mcfg.hard_max_book_ply   = std::clamp(cfg.max_ply, 30, 240);
    mcfg.minimax_depth       = DEFAULT_BOOK_MINIMAX_DEPTH;
    mcfg.draw_contempt_cp    = 20;
    mcfg.symmetric_rep_tags  = false; // always tag new own moves S/G and opponent branches O!

    StreakMineSession sess;
    size_t unsaved_mutations = 0;

    auto on_record_fn = [&](uint64_t h, int beval, uint8_t rmask) {
        WinrateBook::append_record(cfg.book_path, h, beval, rmask);
        ++unsaved_mutations;
        if (unsaved_mutations >= 20) {
            std::string serr;
            book.save_atomic(cfg.book_path, &serr);
            unsaved_mutations = 0;
        }
    };

    auto remaining_deep_budget = [&]() -> size_t {
        if (g_stop_requested.load(std::memory_order_relaxed)) return 0u;
        if (cfg.max_streak_evals <= 0) return static_cast<size_t>(1'000'000'000ULL);
        const size_t cap = static_cast<size_t>(cfg.max_streak_evals);
        return (sess.pv_sess.eval_calls < cap) ? (cap - sess.pv_sess.eval_calls) : 0u;
    };

    auto deep_eval_fn = [&](const Board& b, const std::vector<Move>& hist) -> PvBestEvalQueryResult {
        PvBestEvalQueryResult out{};
        if (g_stop_requested.load(std::memory_order_relaxed)) {
            return out;
        }
        const auto t0 = std::chrono::steady_clock::now();
        const UsiEvalResult r = us_eng.run_search(build_position_cmd(hist), deep_go_cmd, {}, deep_wd_ms);
        const int ms = static_cast<int>(
            std::chrono::duration_cast<std::chrono::milliseconds>(
                std::chrono::steady_clock::now() - t0).count());

        out.ok             = r.ok;
        out.is_declare_win = r.is_declare_win;
        out.is_resign      = (!r.ok || r.is_resign);
        out.best_move      = r.best_move;
        out.depth          = r.depth;
        out.nodes          = r.nodes;
        out.elapsed_ms     = ms;

        Board b_mut = b;
        if (r.ok && !r.is_declare_win && !r.is_resign &&
            r.best_move != MOVE_NONE && is_move_legal(b_mut, r.best_move, b_mut.in_check())) {
            const int sc = verified_usi_stm_cp(us_eng, hist, r, cfg.global_nodes);
            out.raw_black_eval = (b.side_to_move() == BLACK) ? sc : -sc;
        } else if (r.is_declare_win) {
            out.raw_black_eval = (b.side_to_move() == BLACK) ? +BOOK_MATE_EVAL : -BOOK_MATE_EVAL;
        } else {
            out.raw_black_eval = (b.side_to_move() == BLACK) ? -BOOK_MATE_EVAL : +BOOK_MATE_EVAL;
        }
        return out;
    };

    auto step_log_fn = [&](const StreakMineStepLog& slog) {
        const char side_ch = (slog.mover_color == BLACK) ? 'B' : 'W';
        const char* m_tag  = (slog.stored_rep_mask == BOOK_REP_SENTE) ? "S"
                           : (slog.stored_rep_mask == BOOK_REP_GOTE)  ? "G"
                           : (slog.stored_rep_mask == BOOK_REP_NONE)  ? "O" : "B";
        const std::string mv_s = (slog.best_move != MOVE_NONE) ? move_to_usi(slog.best_move) : "(end)";
        std::cout << "    [Mine #" << std::setw(3) << sess.pv_sess.eval_calls
                  << " | ply=" << std::setw(2) << slog.ply_from_startpos
                  << "] " << (slog.pinned_opp_pv1 ? "PIN-OPP-PV1 " : "EXTEND-0CP  ")
                  << side_ch << ":" << std::setw(6) << mv_s
                  << " [" << m_tag << "] -> black_eval=" << std::setw(6) << format_signed_cp(slog.stored_black_eval)
                  << (slog.cutoff_reached ? " [DECISIVE CUTOFF]" : "")
                  << " (d=" << slog.depth << ", " << slog.elapsed_ms << " ms) [DB=" << book.size() << "]\n";
        std::cout.flush();
    };

    // Dead-end / Sennichite cycle escape: if `in-book-sennichite` occurs OR our deterministic
    // 0-margin trunk gets stuck at `root stm_eval <= -draw_contempt_cp`, unlock ONE near-best
    // non-repeating fighting alternative for `us_color` (breaking directly out of the repetition
    // loop first when `cycle_game_hist` is supplied) and mine a fresh trunk immediately.
    std::unordered_set<uint64_t> unlocked_alt_nodes;
    auto try_unlock_fighting_alternative = [&](Color us_color,
                                               const std::vector<Move>& root_hist,
                                               const std::vector<Move>* cycle_game_hist = nullptr) -> bool {
        if (remaining_deep_budget() < 3u) return false;
        Board rb = replay_from_startpos(root_hist);
        const BookMinimaxResult mr = book.search_minimax(rb, mcfg.minimax_depth, 0, 0, mcfg.draw_contempt_cp);
        const bool force_cycle_break = (cycle_game_hist != nullptr && !cycle_game_hist->empty());
        if (!force_cycle_break && (!mr.in_book || mr.stm_eval > -mcfg.draw_contempt_cp)) {
            return false;
        }

        struct EscapeSpot {
            Board             b;
            std::vector<Move> hist;
            Move              avoid_m;
        };
        std::vector<EscapeSpot> spots;
        std::unordered_set<uint64_t> cycle_hashes;

        if (force_cycle_break) {
            Board cb;
            cb.set_startpos();
            cycle_hashes.insert(cb.hash());
            std::vector<Move> ch;
            std::vector<EscapeSpot> cyc_spots;
            for (Move gm : *cycle_game_hist) {
                Board b_leg = cb;
                if (gm == MOVE_NONE || !is_move_legal(b_leg, gm, b_leg.in_check())) break;
                if (cb.side_to_move() == us_color) {
                    cyc_spots.push_back(EscapeSpot{cb, ch, gm});
                }
                cb.do_move(gm);
                ch.push_back(gm);
                cycle_hashes.insert(cb.hash());
            }
            // Prefer breaking the loop at the latest `us_color` turn inside the repetition cycle!
            for (auto it = cyc_spots.rbegin(); it != cyc_spots.rend(); ++it) {
                spots.push_back(std::move(*it));
            }
        }

        if (mr.in_book) {
            Board cur = rb;
            std::vector<Move> chist = root_hist;
            const size_t lim = std::min<size_t>(mr.pv.size(), 36u);
            for (size_t idx = 0; idx < lim; ++idx) {
                const Move pv_m = mr.pv[idx];
                if (cur.side_to_move() == us_color) {
                    spots.push_back(EscapeSpot{cur, chist, pv_m});
                }
                Board b_leg = cur;
                if (pv_m == MOVE_NONE || !is_move_legal(b_leg, pv_m, b_leg.in_check())) break;
                cur.do_move(pv_m);
                chist.push_back(pv_m);
            }
        }

        const int allowed_drop_cp = force_cycle_break ? 65 : 45;
        const int min_accept_stm  = force_cycle_break
            ? -std::max(120, mcfg.draw_contempt_cp * 4)
            : mr.stm_eval;

        for (auto& sp : spots) {
            if (remaining_deep_budget() < 2u) break;
            Board& cur = sp.b;
            const std::vector<Move>& chist = sp.hist;
            const Move pv_m = sp.avoid_m;
            const uint64_t uh = cur.hash();
            if (!unlocked_alt_nodes.insert(uh).second) continue;

            MoveList legal;
            generate_legal_moves(cur, legal);
            if (legal.size() < 2) continue;

            const uint8_t our_bit = (us_color == BLACK) ? BOOK_REP_SENTE : BOOK_REP_GOTE;
            Move best_alt     = MOVE_NONE;
            int  best_alt_stm = -BOOK_MATE_EVAL;

            if (us_eng.has_option("MultiPV") && us_eng.set_option_if_supported("MultiPV", "4")) {
                us_eng.set_option_if_supported("PvInterval", "0");
                struct Slot { int depth = -1; Move m = MOVE_NONE; int cp = -BOOK_MATE_EVAL; };
                std::unordered_map<int, Slot> slots;
                ++sess.pv_sess.eval_calls;
                us_eng.run_search(
                    build_position_cmd(chist), deep_go_cmd,
                    [&](const std::string& line) {
                        std::istringstream iss(line);
                        std::string tok, fpv;
                        iss >> tok;
                        int mpv = 1, d = 0, sc = 0;
                        bool has_sc = false, bound = false;
                        while (iss >> tok) {
                            if (tok == "string") return;
                            if (tok == "multipv") iss >> mpv;
                            else if (tok == "depth") iss >> d;
                            else if (tok == "lowerbound" || tok == "upperbound") bound = true;
                            else if (tok == "score") {
                                std::string k;
                                if (iss >> k && k == "cp" && (iss >> sc)) has_sc = true;
                            } else if (tok == "pv") { iss >> fpv; break; }
                        }
                        if (has_sc && !bound && !fpv.empty()) {
                            const Move cand_m = usi_to_move(fpv);
                            Board b_leg = cur;
                            if (cand_m != MOVE_NONE && is_move_legal(b_leg, cand_m, b_leg.in_check())) {
                                auto& sl = slots[mpv];
                                if (d >= sl.depth) sl = Slot{d, cand_m, sc};
                            }
                        }
                    }, deep_wd_ms);
                us_eng.set_option_if_supported("MultiPV", "1");

                int top_cp = -BOOK_MATE_EVAL;
                for (const auto& kv : slots) top_cp = std::max(top_cp, kv.second.cp);
                for (const auto& kv : slots) {
                    const Move cm = kv.second.m;
                    if (cm == MOVE_NONE || cm == pv_m) continue;
                    cur.do_move(cm, false);
                    const uint64_t ch = cur.hash();
                    cur.undo_move(cm);
                    if (force_cycle_break && cycle_hashes.find(ch) != cycle_hashes.end()) continue;
                    if (book.contains(ch) && (book.get_rep_mask(ch) & our_bit) != 0) continue;
                    if (top_cp - kv.second.cp <= allowed_drop_cp && kv.second.cp > best_alt_stm) {
                        best_alt     = cm;
                        best_alt_stm = kv.second.cp;
                    }
                }
            } else {
                struct Cand { Move m; int heur; };
                std::vector<Cand> cands;
                for (int li = 0; li < legal.size(); ++li) {
                    const Move cm = legal[li];
                    if (cm == pv_m) continue;
                    cur.do_move(cm, false);
                    const uint64_t ch = cur.hash();
                    cur.undo_move(cm);
                    if (force_cycle_break && cycle_hashes.find(ch) != cycle_hashes.end()) continue;
                    if (book.contains(ch) && (book.get_rep_mask(ch) & our_bit) != 0) continue;
                    cands.push_back(Cand{cm, move_opening_heuristic_priority(cur, cm)});
                }
                std::sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b2) {
                    return a.heur > b2.heur;
                });
                if (cands.size() > 4) cands.resize(4);

                const uint64_t screen_nodes = std::max<uint64_t>(1000ULL, cfg.global_nodes / 8ULL);
                std::ostringstream sgo;
                sgo << "go nodes " << screen_nodes;
                const int swd = watchdog_ms_for_nodes(screen_nodes);
                for (const auto& c : cands) {
                    if (g_stop_requested.load(std::memory_order_relaxed)) break;
                    std::vector<Move> th = chist;
                    th.push_back(c.m);
                    const UsiEvalResult sr = us_eng.run_search(build_position_cmd(th), sgo.str(), {}, swd);
                    const int sc = child_eval_result_to_mover_cp(sr);
                    if (sc > best_alt_stm) {
                        best_alt_stm = sc;
                        best_alt     = c.m;
                    }
                }
                ++sess.pv_sess.eval_calls;
            }

            if (best_alt != MOVE_NONE && best_alt_stm > min_accept_stm && remaining_deep_budget() > 0u) {
                Board nb = cur;
                nb.do_move(best_alt);
                std::vector<Move> nhist = chist;
                nhist.push_back(best_alt);
                const int raw_beval = (us_color == BLACK) ? best_alt_stm : -best_alt_stm;
                bool cut = false;
                const int st_beval = apply_decisive_cutoff(raw_beval, cfg.eval_threshold_cp, cut);
                book.put(nb.hash(), st_beval, 1u, our_bit);
                on_record_fn(nb.hash(), book.get_black_eval(nb.hash()), book.get_rep_mask(nb.hash()));

                std::cout << "  [StreakGen Escape] Unlocked fighting alternative at ply "
                          << chist.size() << ": " << move_to_usi(best_alt)
                          << " (est_stm=" << format_signed_cp(best_alt_stm) << " cp"
                          << (force_cycle_break ? ", broke Sennichite loop" : "") << ")\n";
                std::cout.flush();

                StreakCounterexampleConfig sub_cfg = mcfg;
                sub_cfg.extend_plies = std::max(8, mcfg.extend_plies / 2);
                book.mine_counterexample_line(
                    sess, sub_cfg, us_color, nhist, static_cast<int>(nhist.size()),
                    StreakGameOutcome::US_LOSS, remaining_deep_budget(),
                    deep_eval_fn, on_record_fn, step_log_fn);
                return true;
            }
        }
        return false;
    };

    const bool dual_side = (cfg.side_mode == RepertoireSideMode::BOTH);
    const char* side_desc =
        (cfg.side_mode == RepertoireSideMode::SENTE) ? "SENTE (Black repertoire vs live White)"
      : (cfg.side_mode == RepertoireSideMode::GOTE)  ? "GOTE (White repertoire vs live Black)"
                                                     : "BOTH (independent Sente + Gote consecutive win-streak locking)";

    const double eff_scale   = std::clamp(cfg.clock_scale, 0.05, 1.0);
    const int    eff_main_ms = cfg.use_byoyomi_clock_sim
        ? std::max(0, static_cast<int>(std::llround(static_cast<double>(cfg.match_main_time_ms) * eff_scale)))
        : 0;
    const int    eff_byo_ms  = cfg.use_byoyomi_clock_sim
        ? std::max(80, static_cast<int>(std::llround(static_cast<double>(std::max(100, cfg.match_byoyomi_ms)) * eff_scale)))
        : cfg.match_byoyomi_ms;

    const int eff_max_trials = (cfg.max_streak_trials > 0)
        ? cfg.max_streak_trials
        : std::max(600, cfg.target_streak * (dual_side ? 12 : 6));

    std::ostringstream spar_desc;
    if (cfg.use_byoyomi_clock_sim) {
        spar_desc << "Japanese clock (NO Fischer): main=" << cfg.match_main_time_ms
                  << "ms + byoyomi=" << cfg.match_byoyomi_ms << "ms";
        if (std::abs(eff_scale - 1.0) > 1e-6) {
            spar_desc << " [fast " << std::fixed << std::setprecision(2) << eff_scale
                      << "x sim: " << eff_main_ms << "ms + " << eff_byo_ms << "ms, 30:1 bank ratio preserved]";
        } else {
            spar_desc << " [1:1 real wall-clock]";
        }
    } else if (cfg.match_byoyomi_ms > 0) {
        spar_desc << "byoyomi " << cfg.match_byoyomi_ms << " ms/move (NO Fischer)";
    } else {
        spar_desc << cfg.match_nodes << " nodes/move (+-" << cfg.match_jitter_pct << "% jitter)";
    }

    std::cout << "\n[StreakGen] Starting Suisho-Style Counterexample-Driven Win-Streak Book Builder\n"
              << "  book='" << cfg.book_path << "' (initial_entries=" << initial_db_size << ")\n"
              << "  side=" << side_desc << "\n"
              << "  target_streak="
              << (dual_side
                  ? (std::to_string(cfg.target_streak) + " Sente + " + std::to_string(cfg.target_streak) + " Gote consecutive wins")
                  : (std::to_string(cfg.target_streak) + " consecutive wins")) << "\n"
              << "  sparring_rule=" << spar_desc.str()
              << ", separate_opp_TT=" << (separate_opp_proc ? "yes" : "shared") << "\n"
              << "  deep_mine_nodes=" << cfg.global_nodes
              << ", extend_plies_per_loss=" << mcfg.extend_plies
              << ", hard_max_book_ply=" << mcfg.hard_max_book_ply
              << ", cutoff=+-" << cfg.eval_threshold_cp << " cp\n"
              << "  sparring_pressure : opp_strength=" << std::fixed << std::setprecision(2) << cfg.opp_strength_mult << "x"
              << ", near_miss=" << (cfg.near_miss_cp > 0 ? ("<=-" + std::to_string(cfg.near_miss_cp) + "cp within " + std::to_string(cfg.near_miss_window) + " plies") : "off") << "\n"
              << "  compute_guardrails: max_streak_evals="
              << (cfg.max_streak_evals > 0 ? std::to_string(cfg.max_streak_evals) : "unlimited")
              << ", max_trials=" << eff_max_trials << "\n";
    std::cout.flush();

    // Seed initial Sente trunk immediately if `startpos` has no Sente book move yet
    if (cfg.side_mode != RepertoireSideMode::GOTE && remaining_deep_budget() > 0u) {
        Board sb;
        sb.set_startpos();
        const BookMinimaxResult smr = book.search_minimax(sb, mcfg.minimax_depth);
        if (!smr.in_book || smr.stm_eval < -cfg.eval_threshold_cp) {
            std::cout << "\n[StreakGen Seed] Seeding initial " << mcfg.extend_plies
                      << "-ply Sente 0-margin trunk at " << cfg.global_nodes << " nodes/ply...\n";
            std::cout.flush();
            book.mine_counterexample_line(
                sess, mcfg, BLACK, {}, 0, StreakGameOutcome::US_LOSS,
                remaining_deep_budget(), deep_eval_fn, on_record_fn, step_log_fn);
            std::string serr;
            book.save_atomic(cfg.book_path, &serr);
            unsaved_mutations = 0;
        }
    }

    std::mt19937_64 rng(cfg.rng_seed);
    const int jitter_pct = std::clamp(cfg.match_jitter_pct, 0, 50);

    int applied_us_slow_mover = 100;
    const double opp_mult = std::clamp(cfg.opp_strength_mult, 0.5, 10.0);
    auto build_sparring_go = [&](bool is_us_turn, int cur_ply, const int rem_clock_ms[2], Color stm, int& out_wd_ms) -> std::string {
        if (cfg.use_byoyomi_clock_sim) {
            int byo = is_us_turn
                ? eff_byo_ms
                : std::max(50, static_cast<int>(std::llround(static_cast<double>(eff_byo_ms) * opp_mult)));
            if (!is_us_turn && jitter_pct > 0) {
                const int jlim = std::min(15, jitter_pct);
                std::uniform_int_distribution<int> jdist(-jlim, +jlim);
                byo = std::max(50, (byo * (100 + jdist(rng))) / 100);
            }
            if (is_us_turn && us_eng.has_option("SlowMover")) {
                const int min_bank = std::max(static_cast<int>(std::llround(10000.0 * eff_scale)), byo * 5);
                const int target_sm = (cur_ply >= 20 && rem_clock_ms[stm] >= min_bank) ? 140 : 100;
                if (target_sm != applied_us_slow_mover) {
                    us_eng.set_option_if_supported("SlowMover", std::to_string(target_sm));
                    applied_us_slow_mover = target_sm;
                }
            }
            out_wd_ms = std::max(15000, (rem_clock_ms[stm] + byo) * 2 + 15000);
            std::ostringstream oss;
            oss << "go btime " << rem_clock_ms[BLACK]
                << " wtime " << rem_clock_ms[WHITE]
                << " byoyomi " << byo;
            return oss.str();
        }
        if (cfg.match_byoyomi_ms > 0) {
            const int byo = is_us_turn
                ? cfg.match_byoyomi_ms
                : std::max(50, static_cast<int>(std::llround(static_cast<double>(cfg.match_byoyomi_ms) * opp_mult)));
            out_wd_ms = std::max(15000, byo * 10 + 15000);
            return "go byoyomi " + std::to_string(byo);
        }
        uint64_t n = std::max<uint64_t>(100ULL, cfg.match_nodes);
        if (!is_us_turn) {
            n = std::max<uint64_t>(100ULL, static_cast<uint64_t>(std::llround(static_cast<double>(n) * opp_mult)));
            if (jitter_pct > 0) {
                std::uniform_int_distribution<int> jdist(-jitter_pct, +jitter_pct);
                const int pct = jdist(rng);
                n = std::max<uint64_t>(100ULL, (n * static_cast<uint64_t>(100 + pct)) / 100ULL);
            }
        }
        out_wd_ms = watchdog_ms_for_nodes(n);
        return "go nodes " + std::to_string(n);
    };

    bool sente_locked  = (cfg.side_mode == RepertoireSideMode::GOTE);
    bool gote_locked   = (cfg.side_mode == RepertoireSideMode::SENTE);
    int  sente_streak  = 0, best_sente_streak = 0;
    int  gote_streak   = 0, best_gote_streak  = 0;
    int  total_wins    = 0, total_draws = 0, total_losses = 0;
    int  sente_wins    = 0, sente_draws = 0, sente_losses = 0;
    int  gote_wins     = 0, gote_draws  = 0, gote_losses  = 0;
    bool next_is_sente = !sente_locked;
    std::unordered_set<uint64_t> unique_opp_line_hashes;
    bool achieved_target = false;

    for (int trial = 1; trial <= eff_max_trials; ++trial) {
        if (g_stop_requested.load(std::memory_order_relaxed)) {
            std::cout << "\n[StreakGen] Ctrl+C interrupt received; saving book DB cleanly...\n";
            break;
        }
        if (sente_locked && gote_locked) {
            achieved_target = true;
            break;
        }

        Color us_color = BLACK;
        if (sente_locked) {
            us_color = WHITE;
        } else if (gote_locked) {
            us_color = BLACK;
        } else {
            us_color      = next_is_sente ? BLACK : WHITE;
            next_is_sente = !next_is_sente;
        }

        const auto trial_t0 = std::chrono::steady_clock::now();
        us_eng.send_usinewgame();
        us_eng.ensure_ready();
        if (separate_opp_proc) {
            opp_eng_ptr->send_usinewgame();
            opp_eng_ptr->ensure_ready();
        }

        Board b;
        b.set_startpos();
        std::vector<Move> game_hist;
        game_hist.reserve(static_cast<size_t>(cfg.match_max_ply));

        int  rem_clock_ms[2]   = {eff_main_ms, eff_main_ms}; // Japanese main bank (0 Fischer increment!)
        if (cfg.use_byoyomi_clock_sim && opp_mult > 1.0) {
            rem_clock_ms[~us_color] = static_cast<int>(std::llround(static_cast<double>(eff_main_ms) * opp_mult));
        }
        bool left_book             = false;
        int  book_exit_ply         = 0;
        int  book_moves_played     = 0;
        int  last_book_stm_cp      = 0;
        int  worst_post_book_us_cp = +BOOK_MATE_EVAL;
        int  worst_post_book_ply   = -1;
        int  consec_adj_win        = 0;
        int  consec_adj_loss       = 0;
        uint64_t opp_line_sig  = 0xCBF29CE484222325ULL ^ (us_color == WHITE ? 1ULL : 0ULL);
        std::string end_reason = "max-ply";
        StreakGameOutcome outcome = StreakGameOutcome::DRAW;

        for (int ply = 0; ply < cfg.match_max_ply; ++ply) {
            if (g_stop_requested.load(std::memory_order_relaxed)) break;

            const RepetitionResult rrep = b.repetition_result();
            if (rrep != RepetitionResult::NONE) {
                if (rrep == RepetitionResult::DRAW) {
                    outcome    = StreakGameOutcome::DRAW;
                    end_reason = left_book ? "sennichite" : "in-book-sennichite";
                } else {
                    const bool stm_wins = (rrep == RepetitionResult::SIDE_TO_MOVE_WINS);
                    const Color winner  = stm_wins ? b.side_to_move() : ~b.side_to_move();
                    outcome    = (winner == us_color) ? StreakGameOutcome::US_WIN : StreakGameOutcome::US_LOSS;
                    end_reason = "perpetual-check-rule";
                }
                if (!left_book) book_exit_ply = ply;
                break;
            }

            MoveList legal;
            generate_legal_moves(b, legal);
            if (legal.empty()) {
                const Color winner = ~b.side_to_move();
                outcome    = (winner == us_color) ? StreakGameOutcome::US_WIN : StreakGameOutcome::US_LOSS;
                end_reason = "checkmate";
                if (!left_book) book_exit_ply = ply;
                break;
            }

            const Color stm = b.side_to_move();
            if (stm == us_color) {
                // On Gote's very first encounter with an unbooked Black 1st move, seed Gote's reply trunk immediately!
                if (!left_book && us_color == WHITE && ply == 1 && remaining_deep_budget() > 0u) {
                    Board probe = b;
                    const BookMinimaxResult gmr = book.search_minimax(probe, mcfg.minimax_depth);
                    if (!gmr.in_book) {
                        std::cout << "  [StreakGen Seed] Seeding initial Gote trunk vs B:"
                                  << move_to_usi(game_hist[0]) << "...\n";
                        std::cout.flush();
                        book.mine_counterexample_line(
                            sess, mcfg, WHITE, game_hist, 1, StreakGameOutcome::US_LOSS,
                            remaining_deep_budget(), deep_eval_fn, on_record_fn, step_log_fn);
                    }
                }

                if (!left_book) {
                    Board probe = b;
                    const BookMinimaxResult mr = book.search_minimax(probe, mcfg.minimax_depth, 0, 0, mcfg.draw_contempt_cp);
                    const int min_bailout_cp = (cfg.eval_threshold_cp > 0) ? -cfg.eval_threshold_cp : -600;
                    if (mr.in_book && mr.best_move != MOVE_NONE &&
                        is_move_legal(b, mr.best_move, b.in_check()) &&
                        mr.stm_eval >= min_bailout_cp) {
                        b.do_move(mr.best_move);
                        game_hist.push_back(mr.best_move);
                        ++book_moves_played;
                        last_book_stm_cp = mr.stm_eval;
                        // 0 ms spent on book hit -> `rem_clock_ms[us_color]` stays 100% preserved!
                        continue;
                    }
                    left_book     = true;
                    book_exit_ply = ply;
                }

                int wd_ms = 60000;
                const std::string go_s = build_sparring_go(/*is_us_turn=*/true, ply, rem_clock_ms, stm, wd_ms);
                const auto mv_t0       = std::chrono::steady_clock::now();
                const UsiEvalResult r  = us_eng.run_search(build_position_cmd(game_hist), go_s, {}, wd_ms);
                const int mv_ms        = static_cast<int>(
                    std::chrono::duration_cast<std::chrono::milliseconds>(
                        std::chrono::steady_clock::now() - mv_t0).count());
                if (cfg.use_byoyomi_clock_sim) {
                    rem_clock_ms[stm] = std::max(0, rem_clock_ms[stm] - mv_ms);
                }

                if (r.is_declare_win) {
                    outcome    = StreakGameOutcome::US_WIN;
                    end_reason = "nyugyoku-declare";
                    break;
                }
                if (!r.ok || r.is_resign || r.best_move == MOVE_NONE ||
                    !is_move_legal(b, r.best_move, b.in_check())) {
                    outcome    = StreakGameOutcome::US_LOSS;
                    end_reason = "resign";
                    break;
                }
                const int us_cp = usi_result_to_stm_cp(r);
                if (left_book && (ply - book_exit_ply) <= cfg.near_miss_window && us_cp < worst_post_book_us_cp) {
                    worst_post_book_us_cp = us_cp;
                    worst_post_book_ply   = ply;
                }
                if (cfg.adjudicate_cp > 0) {
                    if (us_cp >= cfg.adjudicate_cp)       { ++consec_adj_win;  consec_adj_loss = 0; }
                    else if (us_cp <= -cfg.adjudicate_cp) { ++consec_adj_loss; consec_adj_win  = 0; }
                    else { consec_adj_win = 0; consec_adj_loss = 0; }
                }
                b.do_move(r.best_move);
                game_hist.push_back(r.best_move);
            } else {
                int wd_ms = 60000;
                const std::string go_s = build_sparring_go(/*is_us_turn=*/false, ply, rem_clock_ms, stm, wd_ms);
                const auto mv_t0       = std::chrono::steady_clock::now();
                const UsiEvalResult r  = opp_eng_ptr->run_search(build_position_cmd(game_hist), go_s, {}, wd_ms);
                const int mv_ms        = static_cast<int>(
                    std::chrono::duration_cast<std::chrono::milliseconds>(
                        std::chrono::steady_clock::now() - mv_t0).count());
                if (cfg.use_byoyomi_clock_sim) {
                    rem_clock_ms[stm] = std::max(0, rem_clock_ms[stm] - mv_ms);
                }

                if (r.is_declare_win) {
                    outcome    = StreakGameOutcome::US_LOSS;
                    end_reason = "opp-nyugyoku-declare";
                    if (!left_book) book_exit_ply = ply;
                    break;
                }
                if (!r.ok || r.is_resign || r.best_move == MOVE_NONE ||
                    !is_move_legal(b, r.best_move, b.in_check())) {
                    outcome    = StreakGameOutcome::US_WIN;
                    end_reason = "opp-resign";
                    break;
                }
                if (ply < 32) {
                    opp_line_sig ^= static_cast<uint64_t>(r.best_move) + 0x9E3779B97F4A7C15ULL
                                  + (opp_line_sig << 6) + (opp_line_sig >> 2);
                }
                const int opp_cp = usi_result_to_stm_cp(r);
                const int us_cp  = -opp_cp;
                if (left_book && (ply - book_exit_ply) <= cfg.near_miss_window && us_cp < worst_post_book_us_cp) {
                    worst_post_book_us_cp = us_cp;
                    worst_post_book_ply   = ply;
                }
                if (left_book && cfg.adjudicate_cp > 0) {
                    if (us_cp >= cfg.adjudicate_cp)       { ++consec_adj_win;  consec_adj_loss = 0; }
                    else if (us_cp <= -cfg.adjudicate_cp) { ++consec_adj_loss; consec_adj_win  = 0; }
                    else { consec_adj_win = 0; consec_adj_loss = 0; }
                }
                b.do_move(r.best_move);
                game_hist.push_back(r.best_move);
            }

            if (left_book && cfg.adjudicate_cp > 0) {
                if (consec_adj_win >= 4) {
                    outcome    = StreakGameOutcome::US_WIN;
                    end_reason = "adjudicated-win";
                    break;
                }
                if (consec_adj_loss >= 4) {
                    outcome    = StreakGameOutcome::US_LOSS;
                    end_reason = "adjudicated-loss";
                    break;
                }
            }
        }

        if (g_stop_requested.load(std::memory_order_relaxed)) {
            std::cout << "\n[StreakGen] Ctrl+C interrupt during trial; saving book DB cleanly...\n";
            break;
        }

        unique_opp_line_hashes.insert(opp_line_sig);
        const double trial_sec = std::chrono::duration<double>(
            std::chrono::steady_clock::now() - trial_t0).count();
        const char* us_tag = (us_color == BLACK) ? "SENTE" : "GOTE ";
        int& side_streak   = (us_color == BLACK) ? sente_streak : gote_streak;
        int& side_best     = (us_color == BLACK) ? best_sente_streak : best_gote_streak;

        const bool is_near_miss_win =
            (outcome == StreakGameOutcome::US_WIN &&
             cfg.near_miss_cp > 0 &&
             left_book &&
             worst_post_book_us_cp <= -cfg.near_miss_cp);

        if (outcome == StreakGameOutcome::US_WIN) {
            ++total_wins;
            if (us_color == BLACK) ++sente_wins; else ++gote_wins;
            ++side_streak;
            side_best = std::max(side_best, side_streak);

            std::cout << "  [StreakGen #" << std::setw(3) << trial
                      << " | " << us_tag
                      << " | Streak " << std::setw(3) << side_streak << "/" << cfg.target_streak
                      << " (Best " << side_best << ")] WIN  (" << end_reason
                      << ", plies=" << game_hist.size()
                      << ", book_moves=" << book_moves_played
                      << ", book_eval=" << format_signed_cp(last_book_stm_cp) << " cp"
                      << ", " << std::fixed << std::setprecision(1) << trial_sec << " s)"
                      << " [W-D-L=" << total_wins << "-" << total_draws << "-" << total_losses
                      << ", DB=" << book.size() << "]";
            if (is_near_miss_win) {
                std::cout << " [NEAR-MISS worst=" << format_signed_cp(worst_post_book_us_cp)
                          << "cp@ply" << worst_post_book_ply << " -> MINING]";
            }
            std::cout << "\n";
            std::cout.flush();

            if (side_streak >= cfg.target_streak) {
                if (us_color == BLACK && !sente_locked) {
                    sente_locked = true;
                    std::cout << "  === [StreakGen SENTE LOCKED: " << sente_streak << "/" << cfg.target_streak
                              << " Consecutive Sente Wins Certified!] ===\n";
                    std::cout.flush();
                } else if (us_color == WHITE && !gote_locked) {
                    gote_locked = true;
                    std::cout << "  === [StreakGen GOTE LOCKED: " << gote_streak << "/" << cfg.target_streak
                              << " Consecutive Gote Wins Certified!] ===\n";
                    std::cout.flush();
                }
                if (sente_locked && gote_locked) {
                    achieved_target = true;
                    break;
                }
            }
            if (!is_near_miss_win) {
                continue;
            }
        } else {
            // Loss or Draw -> counterexample found! Reset ONLY this side's streak and mine ONLY this deviation!
            if (outcome == StreakGameOutcome::DRAW) {
                ++total_draws;
                if (us_color == BLACK) ++sente_draws; else ++gote_draws;
            } else {
                ++total_losses;
                if (us_color == BLACK) ++sente_losses; else ++gote_losses;
            }
            side_streak = 0;

            if (!left_book) {
                book_exit_ply = static_cast<int>(game_hist.size());
            }
            const std::string dev_move_str =
                (book_exit_ply > 0 && book_exit_ply <= static_cast<int>(game_hist.size()))
                    ? move_to_usi(game_hist[static_cast<size_t>(book_exit_ply - 1)])
                    : "startpos";

            std::cout << "\n  [StreakGen #" << std::setw(3) << trial
                      << " | " << us_tag
                      << " | Streak RESET -> 0/" << cfg.target_streak << "] "
                      << (outcome == StreakGameOutcome::DRAW ? "DRAW" : "LOSS")
                      << " (" << end_reason
                      << ", exit_ply=" << book_exit_ply
                      << " after " << dev_move_str
                      << ", total_plies=" << game_hist.size()
                      << ", " << std::fixed << std::setprecision(1) << trial_sec << " s)\n";
            std::cout.flush();
        }

        if (remaining_deep_budget() == 0u) {
            std::cout << "  [StreakGen Budget] Reached max_streak_evals=" << cfg.max_streak_evals
                      << " guardrail; stopping cleanly without compute explosion.\n";
            std::cout.flush();
            break;
        }

        const size_t db_before_mine    = book.size();
        const size_t evals_before_mine = sess.pv_sess.eval_calls;
        const StreakGameOutcome mine_outcome = is_near_miss_win ? StreakGameOutcome::US_LOSS : outcome;
        StreakMineReport mrep = book.mine_counterexample_line(
            sess, mcfg, us_color, game_hist, book_exit_ply, mine_outcome,
            remaining_deep_budget(), deep_eval_fn, on_record_fn, step_log_fn);

        std::vector<Move> rhist;
        if (us_color == WHITE && !game_hist.empty()) rhist.push_back(game_hist[0]);
        if (mrep.in_book_draw_cycle || mrep.root_minimax_stm_after <= -mcfg.draw_contempt_cp) {
            if (try_unlock_fighting_alternative(
                    us_color, rhist, mrep.in_book_draw_cycle ? &game_hist : nullptr)) {
                mrep.action_tag = mrep.in_book_draw_cycle
                    ? "escaped-in-book-sennichite"
                    : "escaped-losing-or-draw-line";
            }
        }

        int final_root_stm = mrep.root_minimax_stm_after;
        {
            Board rprobe = replay_from_startpos(rhist);
            const BookMinimaxResult after_r = book.search_minimax(rprobe, mcfg.minimax_depth, 0, 0, mcfg.draw_contempt_cp);
            if (after_r.in_book) final_root_stm = after_r.stm_eval;
        }
        const size_t net_added_entries = (book.size() >= db_before_mine) ? (book.size() - db_before_mine) : 0u;
        const size_t net_evals_used    = sess.pv_sess.eval_calls - evals_before_mine;

        {
            std::string serr;
            book.save_atomic(cfg.book_path, &serr);
            unsaved_mutations = 0;
        }

        std::cout << "  [StreakGen Mined] " << mrep.action_tag
                  << " ply " << mrep.anchor_ply << ".." << mrep.end_ply
                  << " | +" << net_added_entries << " entries (evals_used=" << net_evals_used
                  << ", total_evals=" << sess.pv_sess.eval_calls
                  << (cfg.max_streak_evals > 0 ? ("/" + std::to_string(cfg.max_streak_evals)) : "")
                  << ") | root_stm_eval: " << format_signed_cp(mrep.root_minimax_stm_before)
                  << " -> " << format_signed_cp(final_root_stm) << " cp"
                  << " [DB=" << book.size() << "]\n\n";
        std::cout.flush();
    }

    {
        std::string serr;
        if (!book.save_atomic(cfg.book_path, &serr)) {
            std::cerr << "[StreakGen] ERROR saving '" << cfg.book_path << "': " << serr << "\n";
            return 1;
        }
    }

    const int total_sec = static_cast<int>(
        std::chrono::duration_cast<std::chrono::seconds>(
            std::chrono::steady_clock::now() - t_start).count());
    const EloStats elo = compute_elo_stats(total_wins, total_draws, total_losses);

    if (achieved_target) {
        std::cout << "\n=== [StreakGen COMPLETE: Certified Win Streak Achieved! Saved to "
                  << cfg.book_path << "] ===\n";
    } else {
        std::cout << "\n=== [StreakGen STOPPED CLEANLY: Saved to " << cfg.book_path << "] ===\n";
    }

    print_book_diagnostics(book, "Streak-Hardened Evaluation Book (" + cfg.book_path + ")");
    std::cout << "[StreakGen] Summary: DB " << initial_db_size << " -> " << book.size()
              << " (+" << (book.size() >= initial_db_size ? (book.size() - initial_db_size) : 0u) << " positions)"
              << " | trials=" << elo.games << " (W-D-L=" << total_wins << "-" << total_draws << "-" << total_losses
              << ", winrate=" << std::fixed << std::setprecision(1) << (elo.winrate * 100.0) << "%"
              << "; Sente=" << sente_wins << "-" << sente_draws << "-" << sente_losses
              << " [best_streak=" << best_sente_streak << "/" << cfg.target_streak << "]"
              << ", Gote=" << gote_wins << "-" << gote_draws << "-" << gote_losses
              << " [best_streak=" << best_gote_streak << "/" << cfg.target_streak << "])"
              << " | deep_evals=" << sess.pv_sess.eval_calls
              << ", opp_pv1_pinned=" << sess.opp_pv1_pinned
              << " (" << total_sec << " s).\n";
    return 0;
}

void print_usage(const char* prog) {
    std::cout
        << "Usage: " << prog << " [options]\n"
        << "Asymmetric 12.8M-Node Repertoire Book Generator & Targeted Minimax PV Hole-Fixer:\n"
        << "  Self turns play pure best moves (0 cp margin, MultiPV=1) while Opponent turns\n"
        << "  diversify within (--diversity-cp, --midgame-margin) + novelty bonus.\n\n"
        << "  --engine <path>         Path to USI Shogi AI executable (default: shogi_engine.exe; TsuyouraOu / Suisho 5 supported)\n"
        << "  --book <path>           Output evaluation book DB file (default: winrate_book.db)\n"
        << "  --auto-99               1-command 99%-winrate builder for 1-min main + 2-sec byoyomi (NO Fischer; alias: --1m2s):\n"
        << "                          builds BOTH Sente & Gote repertoires via 30:1 saved-clock sparring + 12.8M-node\n"
        << "                          counterexample mining (50 Sente + 50 Gote consecutive wins, capped at 1500 deep evals)\n"
        << "  --main-time-ms <ms>     Initial main clock in ms for Japanese clock sparring (default: 60000 = 1 min, 0 Fischer)\n"
        << "  --clock-scale <ratio>   Fast clock compression ratio in --auto-99/--1m2s (default: 0.25 = 4x faster; --real-clock = 1.0)\n"
        << "  --target-streak <N>     Suisho-style Counterexample Win-Streak mode (alias: --streak-gen):\n"
        << "                          plays fast self-play games vs live opponent and ONLY mines 12.8M-node\n"
        << "                          0-margin trunks on actual losses/draws until N consecutive wins (default: 100)\n"
        << "  --match-nodes <N>       Sparring search nodes/move in --target-streak mode (default: 400000)\n"
        << "  --match-ms <ms>         Optional sparring byoyomi ms/move instead of --match-nodes (default: 0)\n"
        << "  --extend-plies <N>      Max 12.8M-node plies mined per loss/draw before re-testing (default: 28)\n"
        << "  --max-streak-evals <N>  Hard cap on 12.8M-node searches in --target-streak mode (default: 1500; 0 = unlimited)\n"
        << "  --max-trials <N>        Hard cap on sparring games in --target-streak mode (default: max(500, 5*N))\n"
        << "  --adjudicate-cp <cp>    4-ply mutual out-of-book sparring adjudication cp (default: 1200; 0 = disabled)\n"
        << "  --near-miss-cp <cp>     Mine winning games if post-book eval dips <= -cp (default: 100; 0 = disabled)\n"
        << "  --near-miss-window <N>  Plies after book exit monitored for near-miss dips (default: 16)\n"
        << "  --opp-strength <mult>   Sparring opponent time/node multiplier (default: 2.0; 1.0 = equal)\n"
        << "  --fix-holes             Targeted Minimax PV Hole-Fixer mode (aliases: --verify-pv, --repair-pv):\n"
        << "                          re-verifies suspicious 0-cp leaves, breaks avoidable repetition cycles, and\n"
        << "                          plugs missing opponent PV1 replies along active minimax main lines\n"
        << "  --repair-zeros          Re-evaluate ALL reachable stored 0-cp entries in an existing DB with PvInterval=0\n"
        << "                          and then run --fix-holes main-line certification\n"
        << "  --fix-branch-plies <N>  In --fix-holes, also certify reachable in-DB opponent side-deviations up to\n"
        << "                          ply N in shallowest-first BFS order (default: 30; 0 = primary root PVs only)\n"
        << "  --max-fix-evals <N>     Max 12.8M-node evaluations during --fix-holes (default: 2000; 0 = unlimited)\n"
        << "  --reset                 Start fresh from scratch (overwrite any existing DB file)\n"
        << "  --side <both|sente|gote|symmetric>\n"
        << "                          both (default): odd lines build Sente (Black=0cp, White=diverse),\n"
        << "                                          even lines build Gote (White=0cp, Black=diverse)\n"
        << "                          sente: all lines build Sente repertoire (Black=0cp, White=diverse)\n"
        << "                          gote:  all lines build Gote repertoire  (White=0cp, Black=diverse)\n"
        << "                          symmetric: legacy mode applying diversity margins to both sides\n"
        << "  --global-lines <L>      Number of 12.8M-node self-play lines to run (alias: --lines, default: 20)\n"
        << "  --target-nodes <N>      Keep running lines until DB reaches N total positions (0 = use --lines)\n"
        << "  --max-ply <N>           Max plies from startpos per line (default: 50, or 200 in --fix-holes)\n"
        << "  --global-nodes <N>      Global evaluation search nodes per ply (alias: --nodes, default: 12800000)\n"
        << "  --threshold <cp>        Decisive cutoff cp: > +cp records +30000 & ends line; < -cp records -30000 & ends line (default: 600; 0 = disabled)\n"
        << "  --self-margin <cp>      Eval drop margin cp on OUR OWN repertoire turns (default: 0 = pure best move only!)\n"
        << "  --diversity-cp <cp>     Max eval drop cp on OPPONENT opening turns (default: 35)\n"
        << "  --midgame-margin <cp>   Max eval drop cp on OPPONENT turns after --opening-plies (default: 20)\n"
        << "  --opening-plies <N>     Ply threshold for --diversity-cp vs --midgame-margin (default: 20)\n"
        << "  --candidates <K>        Max opponent candidate moves evaluated per opponent ply (default: 5)\n"
        << "  --novelty-cp <cp>       Exploration bonus in cp for unvisited opponent branches (default: 24)\n"
        << "  --temp-cp <cp>          Softmax temperature in cp among near-best opponent moves (default: 12; 0 = strict best-first)\n"
        << "  --re-eval               Overwrite existing DB hashes with new global evaluation when revisited\n"
        << "  --workers <W>           Parallel child engine processes for non-MultiPV engines (default: auto)\n"
        << "  --threads <T>           Threads per engine process (default: CPU cores for MultiPV, 1 per worker otherwise)\n"
        << "  --hash-mb <MB>          USI_Hash / Hash MB per engine process (default: 256)\n"
        << "  --seed <S>              RNG seed for opponent move diversity (default: 0 = random seed)\n"
        << "  --eval-dir <dir>        Optional EvalDir override passed to child engine\n"
        << "  --eval-file <path>      Optional EvalFile override passed to child engine\n"
        << "  --progress-file <path>  Optional ProgressFile override passed to child engine\n"
        << "  --fv-scale <N>          Optional FV_SCALE override passed to child engine\n"
        << "  --stats                 Print 200-ply minimax coverage & repertoire diagnostics of --book and exit\n";
}

} // namespace

int main(int argc, char** argv) {
    Zobrist::init();
    install_ctrl_c_handler();
    GenConfig cfg;
    bool global_nodes_explicit   = false;
    bool midgame_margin_explicit = false;
    bool max_ply_explicit        = false;
    bool side_explicit           = false;
    bool target_streak_explicit  = false;
    bool main_time_explicit      = false;
    bool byoyomi_explicit        = false;
    bool adjudicate_explicit     = false;

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        auto next_str = [&]() -> std::string {
            return (i + 1 < argc) ? std::string(argv[++i]) : "";
        };
        if (arg == "--help" || arg == "-h") {
            print_usage(argv[0]);
            return 0;
        } else if (arg == "--engine")                               cfg.engine_path = next_str();
        else if (arg == "--book" || arg == "--out")                 cfg.book_path = next_str();
        else if (arg == "--auto-99" || arg == "--1m2s" || arg == "--byoyomi-1m2s") {
            cfg.auto_99_1m2s_preset   = true;
            cfg.streak_gen            = true;
            cfg.use_byoyomi_clock_sim = true;
        } else if (arg == "--main-time-ms" || arg == "--btime-ms") {
            cfg.match_main_time_ms    = std::max(0, std::stoi(next_str()));
            cfg.use_byoyomi_clock_sim = true;
            main_time_explicit        = true;
        } else if (arg == "--clock-scale") {
            cfg.clock_scale           = std::clamp(std::stod(next_str()), 0.05, 1.0);
        } else if (arg == "--real-clock") {
            cfg.clock_scale           = 1.0;
            cfg.use_byoyomi_clock_sim = true;
        } else if (arg == "--streak-gen" || arg == "--suisho-streak" || arg == "--win-streak") cfg.streak_gen = true;
        else if (arg == "--target-streak" || arg == "--streak") {
            cfg.streak_gen         = true;
            cfg.target_streak      = std::max(1, std::stoi(next_str()));
            target_streak_explicit = true;
        } else if (arg == "--match-nodes")                          cfg.match_nodes = std::max<uint64_t>(100ULL, std::stoull(next_str()));
        else if (arg == "--match-ms" || arg == "--byoyomi-ms")      { cfg.match_byoyomi_ms = std::max(0, std::stoi(next_str())); byoyomi_explicit = true; }
        else if (arg == "--match-jitter-pct")                       cfg.match_jitter_pct = std::clamp(std::stoi(next_str()), 0, 50);
        else if (arg == "--match-max-ply")                          cfg.match_max_ply = std::clamp(std::stoi(next_str()), 20, 1000);
        else if (arg == "--adjudicate-cp")                          { cfg.adjudicate_cp = std::max(0, std::stoi(next_str())); adjudicate_explicit = true; }
        else if (arg == "--extend-plies")                           cfg.streak_extend_plies = std::clamp(std::stoi(next_str()), 4, 200);
        else if (arg == "--max-streak-evals")                       cfg.max_streak_evals = std::max(0, std::stoi(next_str()));
        else if (arg == "--max-trials")                             cfg.max_streak_trials = std::max(0, std::stoi(next_str()));
        else if (arg == "--near-miss-cp")                           cfg.near_miss_cp = std::max(0, std::stoi(next_str()));
        else if (arg == "--near-miss-window")                       cfg.near_miss_window = std::clamp(std::stoi(next_str()), 1, 100);
        else if (arg == "--opp-strength")                           cfg.opp_strength_mult = std::clamp(std::stod(next_str()), 0.5, 10.0);
        else if (arg == "--fix-holes" || arg == "--verify-pv" ||
                 arg == "--repair-pv" || arg == "--plug-holes")     cfg.fix_holes = true;
        else if (arg == "--repair-zeros" || arg == "--fix-zeros")   { cfg.fix_holes = true; cfg.repair_zeros = true; }
        else if (arg == "--fix-branch-plies")                       cfg.fix_branch_plies = std::clamp(std::stoi(next_str()), 0, 500);
        else if (arg == "--max-fix-evals")                          cfg.max_fix_evals = std::max(0, std::stoi(next_str()));
        else if (arg == "--reset" || arg == "--from-scratch" || arg == "--no-resume") cfg.reset_book = true;
        else if (arg == "--side" || arg == "--repertoire") {
            side_explicit = true;
            const std::string sm = to_lower_ascii(next_str());
            if (sm == "both" || sm == "dual" || sm == "all")        cfg.side_mode = RepertoireSideMode::BOTH;
            else if (sm == "sente" || sm == "black" || sm == "b")   cfg.side_mode = RepertoireSideMode::SENTE;
            else if (sm == "gote"  || sm == "white" || sm == "w")   cfg.side_mode = RepertoireSideMode::GOTE;
            else if (sm == "symmetric" || sm == "sym")              cfg.side_mode = RepertoireSideMode::SYMMETRIC;
            else {
                std::cerr << "[BookGen] Unknown --side '" << sm << "' (use both, sente, gote, or symmetric)\n";
                return 1;
            }
        } else if (arg == "--global-lines" || arg == "--lines" || arg == "--runs") cfg.num_lines = std::max(1, std::stoi(next_str()));
        else if (arg == "--target-nodes" || arg == "--add-nodes")   cfg.target_total_nodes = std::max(0, std::stoi(next_str()));
        else if (arg == "--max-ply" || arg == "--max-plies")        { cfg.max_ply = std::clamp(std::stoi(next_str()), 1, 500); max_ply_explicit = true; }
        else if (arg == "--global-nodes" || arg == "--nodes" || arg == "--greedy-nodes" || arg == "--branch-nodes") {
            cfg.global_nodes = std::max<uint64_t>(100ULL, std::stoull(next_str()));
            global_nodes_explicit = true;
        } else if (arg == "--eval-nodes" || arg == "--point-nodes") {
            const uint64_t v = std::max<uint64_t>(100ULL, std::stoull(next_str()));
            if (!global_nodes_explicit) cfg.global_nodes = v;
            std::cout << "[BookGen] Notice: separate 1-point evaluation pass is eliminated; recording (hash, black_eval) directly from global self-play ("
                      << cfg.global_nodes << " nodes/ply).\n";
        } else if (arg == "--local-games" || arg == "--games" ||
                   arg == "--local-nodes" || arg == "--rollout-nodes" || arg == "--game-nodes" ||
                   arg == "--game-limit-ms") {
            (void)next_str();
            std::cout << "[BookGen] Notice: ignored legacy option '" << arg
                      << "' (recording (hash, black_eval) directly from global self-play at "
                      << cfg.global_nodes << " nodes/ply).\n";
        } else if (arg == "--self-margin" || arg == "--self-diversity-cp") cfg.self_margin_cp = std::max(0, std::stoi(next_str()));
        else if (arg == "--diversity-cp")                           cfg.opening_margin_cp = std::max(0, std::stoi(next_str()));
        else if (arg == "--midgame-margin")                         { cfg.midgame_margin_cp = std::max(0, std::stoi(next_str())); midgame_margin_explicit = true; }
        else if (arg == "--opening-plies")                          cfg.opening_plies = std::max(0, std::stoi(next_str()));
        else if (arg == "--candidates")                             cfg.diversity_candidates = std::clamp(std::stoi(next_str()), 1, 20);
        else if (arg == "--novelty-cp")                             cfg.novelty_bonus_cp = std::max(0.0, std::stod(next_str()));
        else if (arg == "--temp-cp")                                cfg.softmax_temp_cp = std::max(0.0, std::stod(next_str()));
        else if (arg == "--threshold" || arg == "--prune-cp")       cfg.eval_threshold_cp = std::max(0, std::stoi(next_str()));
        else if (arg == "--re-eval")                                cfg.re_eval_existing = true;
        else if (arg == "--workers")                                cfg.workers = std::max(1, std::stoi(next_str()));
        else if (arg == "--threads")                                cfg.threads_per_worker = std::max(1, std::stoi(next_str()));
        else if (arg == "--hash-mb")                                cfg.hash_mb_per_worker = std::max(4, std::stoi(next_str()));
        else if (arg == "--seed")                                   cfg.rng_seed = std::stoull(next_str());
        else if (arg == "--eval-dir")                               cfg.eval_dir = next_str();
        else if (arg == "--eval-file")                              cfg.eval_file = next_str();
        else if (arg == "--progress-file")                          cfg.progress_file = next_str();
        else if (arg == "--fv-scale")                               cfg.fv_scale = std::max(0, std::stoi(next_str()));
        else if (arg == "--stats")                                  cfg.stats_only = true;
        else {
            std::cerr << "[BookGen] Unknown option: " << arg << "\n";
            print_usage(argv[0]);
            return 1;
        }
    }

    if (cfg.opening_margin_cp == 0 && !midgame_margin_explicit) {
        cfg.midgame_margin_cp = 0;
    }
    if (cfg.auto_99_1m2s_preset) {
        if (!main_time_explicit)     cfg.match_main_time_ms = 60'000; // 1 minute main time (NO Fischer)
        if (!byoyomi_explicit)       cfg.match_byoyomi_ms   = 2'000;  // 2 seconds byoyomi after main time
        if (!side_explicit)          cfg.side_mode          = RepertoireSideMode::BOTH;
        if (!target_streak_explicit) cfg.target_streak      = (cfg.side_mode == RepertoireSideMode::BOTH) ? 50 : 100;
        if (!adjudicate_explicit)    cfg.adjudicate_cp      = 1000;
    }
    if (cfg.streak_gen) {
        if (cfg.use_byoyomi_clock_sim && cfg.match_byoyomi_ms <= 0) {
            cfg.match_byoyomi_ms = 2'000;
        }
        if (!cfg.auto_99_1m2s_preset && !side_explicit) {
            cfg.side_mode = RepertoireSideMode::SENTE;
        }
        if (!max_ply_explicit) {
            cfg.max_ply = 160; // hard ceiling for chunked counterexample extensions
        }
    } else if (cfg.fix_holes) {
        if (!max_ply_explicit) {
            cfg.max_ply = DEFAULT_BOOK_MINIMAX_DEPTH; // match 200-ply minimax depth automatically
        }
        if (cfg.reset_book) {
            std::cout << "[FixHoles] Notice: ignoring --reset in --fix-holes mode to protect existing book DB '"
                      << cfg.book_path << "'.\n";
            cfg.reset_book = false;
        }
    }

    if (cfg.stats_only) {
        WinrateBook existing;
        std::string err;
        if (!existing.load(cfg.book_path, &err)) {
            std::cerr << "[BookGen] Failed to load '" << cfg.book_path << "': " << err << "\n";
            return 1;
        }
        print_book_diagnostics(existing, "Current Book Diagnostics (" + cfg.book_path + ")");
        return 0;
    }

    if (cfg.rng_seed == 0) {
        const uint64_t t_ns = static_cast<uint64_t>(
            std::chrono::high_resolution_clock::now().time_since_epoch().count());
        std::random_device rd;
        cfg.rng_seed = t_ns ^ ((static_cast<uint64_t>(rd()) << 32) ^ static_cast<uint64_t>(rd()));
        if (cfg.rng_seed == 0) cfg.rng_seed = 0x9E3779B97F4A7C15ULL;
    }

    WinrateBook book;
    std::unordered_map<uint64_t, uint32_t> visit_counts;
    Board start_ref;
    start_ref.set_startpos();
    const uint64_t startpos_hash = start_ref.hash();

    if (cfg.reset_book) {
        std::remove(cfg.book_path.c_str());
        std::string save_err;
        if (!book.save_atomic(cfg.book_path, &save_err)) {
            std::cerr << "[BookGen] ERROR initializing '" << cfg.book_path << "': " << save_err << "\n";
            return 1;
        }
        std::cout << "[BookGen] Initialized new empty book DB: " << cfg.book_path << "\n";
    } else if (file_exists_nonempty_path(cfg.book_path)) {
        std::string err;
        if (book.load(cfg.book_path, &err)) {
            size_t legacy_both_cnt = 0;
            std::vector<std::pair<uint64_t, int>> to_upgrade;
            for (const auto& kv : book.entries()) {
                visit_counts[kv.first] = 1u;
                if (kv.first != startpos_hash && book.get_rep_mask(kv.first) == BOOK_REP_BOTH) {
                    ++legacy_both_cnt;
                }
                if (cfg.eval_threshold_cp > 0) {
                    if (kv.second > cfg.eval_threshold_cp && kv.second != +BOOK_MATE_EVAL) {
                        to_upgrade.push_back({kv.first, +BOOK_MATE_EVAL});
                    } else if (kv.second < -cfg.eval_threshold_cp && kv.second != -BOOK_MATE_EVAL) {
                        to_upgrade.push_back({kv.first, -BOOK_MATE_EVAL});
                    }
                }
            }
            if (!to_upgrade.empty()) {
                for (const auto& up : to_upgrade) {
                    book.put(up.first, up.second, 1u, book.get_rep_mask(up.first));
                }
                std::string save_err;
                book.save_atomic(cfg.book_path, &save_err);
                std::cout << "[BookGen] Upgraded " << to_upgrade.size()
                          << " existing entry/entries exceeding +-" << cfg.eval_threshold_cp
                          << " cp to +-30000.\n";
            }
            if (!cfg.fix_holes && legacy_both_cnt > 10 && cfg.side_mode != RepertoireSideMode::SYMMETRIC) {
                std::cout << "[BookGen] Notice: Existing DB contains " << legacy_both_cnt
                          << " legacy symmetric entries. Pass --reset when starting a pure asymmetric repertoire from scratch.\n";
            }
            print_book_diagnostics(book, "Loaded Existing Book (" + cfg.book_path + ")");
        } else if (cfg.fix_holes) {
            std::cerr << "[FixHoles] ERROR loading '" << cfg.book_path << "': " << err << "\n";
            return 1;
        }
    } else {
        if (cfg.fix_holes) {
            std::cerr << "[FixHoles] ERROR: Book file '" << cfg.book_path
                      << "' does not exist or is empty.\n";
            return 1;
        }
        std::string save_err;
        book.save_atomic(cfg.book_path, &save_err);
    }

    const unsigned hw_raw = std::thread::hardware_concurrency();
    const int hw_threads = std::clamp(static_cast<int>(hw_raw > 0 ? hw_raw : 4), 1, 64);

    auto configure_worker_common = [&](ExternalUsiEngine& eng, int threads_to_use) -> bool {
        eng.configure_own_book(false);
        eng.configure_zero_overhead_local_pipe();
        eng.set_option_if_supported("NetworkDelay", "20");
        eng.set_option_if_supported("NetworkDelay2", "50");
        eng.set_option_if_supported("MinimumThinkingTime", "20");
        eng.configure_threads(threads_to_use);
        eng.configure_hash_mb(cfg.hash_mb_per_worker);
        eng.configure_node_limit(0);
        if (!cfg.eval_dir.empty())      eng.set_option_if_supported("EvalDir", cfg.eval_dir);
        if (!cfg.eval_file.empty())     eng.set_option_if_supported("EvalFile", cfg.eval_file);
        if (!cfg.progress_file.empty()) eng.set_option_if_supported("ProgressFile", cfg.progress_file);
        if (cfg.fv_scale > 0)           eng.set_option_if_supported("FV_SCALE", std::to_string(cfg.fv_scale));
        return eng.ensure_ready();
    };

    auto first_eng = std::make_unique<ExternalUsiEngine>();
    {
        std::string err;
        if (!first_eng->start(cfg.engine_path, {}, &err, /*defer_isready=*/true)) {
            std::cerr << "[BookGen] ERROR starting engine '" << cfg.engine_path
                      << "': " << err << "\n";
            return 1;
        }
    }

    const bool all_zero_margin =
        cfg.streak_gen || cfg.fix_holes ||
        (cfg.self_margin_cp == 0 && cfg.opening_margin_cp == 0 && cfg.midgame_margin_cp == 0);
    const bool single_process_mode = first_eng->has_option("MultiPV") || all_zero_margin;
    int actual_workers = 1;
    int actual_threads = 1;
    if (single_process_mode) {
        actual_workers = 1;
        if (cfg.workers > 0 && cfg.threads_per_worker > 0) {
            actual_threads = std::clamp(cfg.workers * cfg.threads_per_worker, 1, 256);
        } else if (cfg.threads_per_worker > 0) {
            actual_threads = std::clamp(cfg.threads_per_worker, 1, 256);
        } else if (cfg.workers > 0) {
            actual_threads = std::clamp(cfg.workers, 1, 256);
        } else {
            actual_threads = hw_threads;
        }
    } else {
        actual_workers = (cfg.workers > 0) ? std::clamp(cfg.workers, 1, 32) : std::clamp(hw_threads, 1, 16);
        actual_threads = (cfg.threads_per_worker > 0) ? std::clamp(cfg.threads_per_worker, 1, 256) : 1;
    }

    if (!configure_worker_common(*first_eng, actual_threads)) {
        std::cerr << "[BookGen] ERROR: Engine '" << first_eng->exe_path()
                  << "' failed 'isready' (check eval/nn.bin placement).\n";
        return 1;
    }

    if (cfg.streak_gen) {
        const std::string id_label = first_eng->engine_id_name().empty()
            ? first_eng->exe_path()
            : (first_eng->engine_id_name() + " [" + first_eng->exe_path() + "]");
        std::cout << "[StreakGen] Engine: " << id_label << " (" << actual_threads << " thread(s)/process)\n";
        auto configure_with_hash = [&](ExternalUsiEngine& eng, int th, int hmb) -> bool {
            eng.configure_own_book(false);
            eng.configure_zero_overhead_local_pipe();
            eng.set_option_if_supported("NetworkDelay", "20");
            eng.set_option_if_supported("NetworkDelay2", "50");
            eng.set_option_if_supported("MinimumThinkingTime", "20");
            eng.configure_threads(th);
            eng.configure_hash_mb(hmb);
            eng.configure_node_limit(0);
            if (!cfg.eval_dir.empty())      eng.set_option_if_supported("EvalDir", cfg.eval_dir);
            if (!cfg.eval_file.empty())     eng.set_option_if_supported("EvalFile", cfg.eval_file);
            if (!cfg.progress_file.empty()) eng.set_option_if_supported("ProgressFile", cfg.progress_file);
            if (cfg.fv_scale > 0)           eng.set_option_if_supported("FV_SCALE", std::to_string(cfg.fv_scale));
            return eng.ensure_ready();
        };
        return run_streak_book_mode(book, *first_eng, cfg, actual_threads, configure_with_hash);
    }

    if (cfg.fix_holes) {
        const std::string id_label = first_eng->engine_id_name().empty()
            ? first_eng->exe_path()
            : (first_eng->engine_id_name() + " [" + first_eng->exe_path() + "]");
        std::cout << "[FixHoles] Engine: " << id_label << " (1 process x " << actual_threads << " thread(s))\n";
        return run_fix_holes_mode(book, *first_eng, cfg);
    }

    std::vector<std::unique_ptr<ExternalUsiEngine>> pool;
    pool.reserve(static_cast<size_t>(actual_workers));
    pool.push_back(std::move(first_eng));

    for (int w = 1; w < actual_workers; ++w) {
        auto eng = std::make_unique<ExternalUsiEngine>();
        std::string err;
        if (!eng->start(cfg.engine_path, {}, &err, /*defer_isready=*/true) ||
            !configure_worker_common(*eng, actual_threads)) {
            std::cerr << "[BookGen] ERROR starting worker #" << (w + 1) << " '" << cfg.engine_path
                      << "': " << err << "\n";
            return 1;
        }
        pool.push_back(std::move(eng));
    }

    const std::string id_label = pool[0]->engine_id_name().empty()
        ? pool[0]->exe_path()
        : (pool[0]->engine_id_name() + " [" + pool[0]->exe_path() + "]");

    const char* side_label =
        (cfg.side_mode == RepertoireSideMode::BOTH)      ? "Asymmetric Dual (odd=Sente, even=Gote)"
      : (cfg.side_mode == RepertoireSideMode::SENTE)     ? "Asymmetric Sente-Only (Black=self, White=opponent)"
      : (cfg.side_mode == RepertoireSideMode::GOTE)      ? "Asymmetric Gote-Only (White=self, Black=opponent)"
                                                         : "Legacy Symmetric (both sides diverse)";

    std::cout << "[BookGen] Started " << actual_workers << " process(es) x " << actual_threads
              << " thread(s): " << id_label << "\n"
              << "[BookGen] Mode: " << side_label << " | Single-Pass 12.8M-Node -> (hash, black_eval) DB\n"
              << "  lines=" << (cfg.target_total_nodes > 0 ? "until_target" : std::to_string(cfg.num_lines))
              << (cfg.target_total_nodes > 0 ? (" (target_nodes=" + std::to_string(cfg.target_total_nodes) + ")") : "")
              << ", max_ply=" << cfg.max_ply
              << ", global_nodes=" << cfg.global_nodes
              << ", cutoff_cp=" << (cfg.eval_threshold_cp > 0 ? ("+-" + std::to_string(cfg.eval_threshold_cp) + " -> +-30000") : "disabled")
              << ", self_margin_cp=" << cfg.self_margin_cp
              << ", opp_diversity_cp=" << cfg.opening_margin_cp << "/" << cfg.midgame_margin_cp << "\n";
    std::cout.flush();

    GreedyDiversityConfig opp_div_cfg;
    opp_div_cfg.max_candidates    = cfg.diversity_candidates;
    opp_div_cfg.opening_margin_cp = cfg.opening_margin_cp;
    opp_div_cfg.midgame_margin_cp = cfg.midgame_margin_cp;
    opp_div_cfg.opening_plies     = cfg.opening_plies;
    opp_div_cfg.novelty_bonus_cp  = cfg.novelty_bonus_cp;
    opp_div_cfg.softmax_temp_cp   = cfg.softmax_temp_cp;

    GreedyDiversityConfig self_div_cfg;
    self_div_cfg.max_candidates    = (cfg.self_margin_cp > 0) ? cfg.diversity_candidates : 1;
    self_div_cfg.opening_margin_cp = cfg.self_margin_cp;
    self_div_cfg.midgame_margin_cp = cfg.self_margin_cp;
    self_div_cfg.opening_plies     = cfg.opening_plies;
    self_div_cfg.novelty_bonus_cp  = (cfg.self_margin_cp > 0) ? cfg.novelty_bonus_cp : 0.0;
    self_div_cfg.softmax_temp_cp   = (cfg.self_margin_cp > 0) ? cfg.softmax_temp_cp  : 0.0;

    // Session caches eliminating redundant 12.8M-node trunk re-searches across lines 1..N
    struct CachedSelfMove {
        Move move                 = MOVE_NONE;
        int  raw_child_black_eval = 0;
        int  depth                = 0;
    };
    std::unordered_map<uint64_t, CachedSelfMove>                  self_move_cache;
    std::unordered_map<uint64_t, std::vector<GreedyCandidateMove>> opp_cand_cache;

    size_t total_recorded_positions    = 0;
    int    consecutive_saturated_lines = 0;

    for (int line_no = 1; ; ++line_no) {
        if (g_stop_requested.load(std::memory_order_relaxed)) {
            std::cout << "\n[BookGen] Ctrl+C interrupt received; saving book DB cleanly...\n";
            break;
        }
        if (cfg.target_total_nodes > 0) {
            if (book.size() >= static_cast<size_t>(cfg.target_total_nodes)) break;
        } else {
            if (line_no > cfg.num_lines) break;
        }

        const bool is_sym_line = (cfg.side_mode == RepertoireSideMode::SYMMETRIC);
        const Color self_color =
            (cfg.side_mode == RepertoireSideMode::SENTE) ? BLACK
          : (cfg.side_mode == RepertoireSideMode::GOTE)  ? WHITE
          : ((line_no % 2) == 1 ? BLACK : WHITE);

        const char* line_rep_tag = is_sym_line ? "Symmetric"
                                 : (self_color == BLACK ? "Sente-Rep [B=0cp best, W=diverse]"
                                                        : "Gote-Rep  [W=0cp best, B=diverse]");

        const auto line_t0 = std::chrono::steady_clock::now();
        for (auto& w : pool) {
            w->send_usinewgame();
            w->ensure_ready();
        }

        std::cout << "\n[Line " << line_no << " | " << line_rep_tag << "] Starting "
                  << cfg.global_nodes << "-node self-play (max_ply=" << cfg.max_ply << ")\n";
        std::cout.flush();

        Board b;
        std::vector<Move> hist;
        std::unordered_set<uint64_t> episode_seen;
        size_t line_new_records = 0;
        size_t line_skipped     = 0;
        const int max_zero_record_retries = all_zero_margin ? 0 : 24;

        auto ensure_rep_blessing = [&](uint64_t pos_hash, uint8_t req_mask) {
            if (req_mask == BOOK_REP_NONE || !book.contains(pos_hash)) return;
            const uint8_t cur_m = book.get_rep_mask(pos_hash);
            if ((cur_m & req_mask) != req_mask) {
                book.add_rep_mask(pos_hash, req_mask);
                WinrateBook::append_record(
                    cfg.book_path, pos_hash, book.get_black_eval(pos_hash), book.get_rep_mask(pos_hash));
            }
        };

        auto record_position_live = [&](int ply_idx, Move move_into_pos, uint64_t pos_hash,
                                        int black_eval, uint8_t rep_mask,
                                        int depth, uint64_t nodes, int elapsed_ms,
                                        bool force_decisive_update = false, int raw_before_cutoff = 0) -> bool {
            const bool already_in_db = book.contains(pos_hash);
            if (already_in_db && !cfg.re_eval_existing) {
                ensure_rep_blessing(pos_hash, rep_mask);
                if (!(force_decisive_update && book.get_black_eval(pos_hash) != black_eval)) {
                    ++line_skipped;
                    return true;
                }
            }
            if (!already_in_db && cfg.target_total_nodes > 0 &&
                book.size() >= static_cast<size_t>(cfg.target_total_nodes)) {
                return false;
            }

            book.put(pos_hash, black_eval, 1u, rep_mask);
            WinrateBook::append_record(cfg.book_path, pos_hash, black_eval, book.get_rep_mask(pos_hash));
            ++line_new_records;
            ++total_recorded_positions;

            const uint8_t stored_m = book.get_rep_mask(pos_hash);
            const char* m_tag = (stored_m == BOOK_REP_SENTE) ? "S"
                              : (stored_m == BOOK_REP_GOTE)  ? "G"
                              : (stored_m == BOOK_REP_NONE)  ? "O" : "B";

            const std::string mv_label = (ply_idx == 0) ? "startpos" : move_to_usi(move_into_pos);
            std::cout << "  [Line " << std::setw(2) << line_no
                      << " | Ply " << std::setw(2) << ply_idx << "/" << cfg.max_ply << "] "
                      << std::setw(8) << mv_label
                      << " [" << m_tag << "]"
                      << " | hash=0x" << std::hex << std::setw(16) << std::setfill('0') << pos_hash
                      << std::dec << std::setfill(' ')
                      << " | black_eval=" << std::setw(6) << format_signed_cp(black_eval);
            if (force_decisive_update) {
                std::cout << " [cutoff raw=" << format_signed_cp(raw_before_cutoff)
                          << " -> end Line " << line_no << "]";
            }
            std::cout << " (depth=" << depth
                      << ", nodes=" << nodes
                      << ", " << elapsed_ms << " ms) [DB=" << book.size() << "]\n";
            std::cout.flush();
            return true;
        };

        auto lookup_visits = [&](uint64_t ch) -> uint32_t {
            const auto it = visit_counts.find(ch);
            return (it != visit_counts.end()) ? it->second : 0u;
        };

        bool target_reached = false;

        for (int retry_attempt = 0; retry_attempt <= max_zero_record_retries; ++retry_attempt) {
        b.set_startpos();
        hist.clear();
        episode_seen.clear();
        episode_seen.insert(b.hash());
        if (retry_attempt == 0) {
            visit_counts[b.hash()] += 1u;
        }
        line_new_records = 0;
        line_skipped     = 0;

        Move    prev_move        = MOVE_NONE;
        uint8_t incoming_rep_bit = BOOK_REP_BOTH; // `startpos` is shared root
        target_reached           = false;

        for (int ply = 0; ply < cfg.max_ply; ++ply) {
            if (g_stop_requested.load(std::memory_order_relaxed)) {
                target_reached = true;
                break;
            }
            const auto ply_t0 = std::chrono::steady_clock::now();
            const uint64_t cur_hash = b.hash();
            const Color stm = b.side_to_move();

            const bool is_self_turn = !is_sym_line && (stm == self_color);
            const GreedyDiversityConfig& active_div_cfg = is_self_turn ? self_div_cfg : opp_div_cfg;
            const int active_margin_cp = (ply < active_div_cfg.opening_plies)
                ? active_div_cfg.opening_margin_cp
                : active_div_cfg.midgame_margin_cp;
            const uint8_t child_rep_bit = (is_sym_line || is_self_turn)
                ? (stm == BLACK ? BOOK_REP_SENTE : BOOK_REP_GOTE)
                : BOOK_REP_NONE;

            // 1. Check rule-terminal status of current position
            const RepetitionResult rep = b.repetition_result();
            if (rep != RepetitionResult::NONE) {
                int term_beval = 0;
                if (rep == RepetitionResult::SIDE_TO_MOVE_WINS) {
                    term_beval = (stm == BLACK) ? +BOOK_MATE_EVAL : -BOOK_MATE_EVAL;
                } else if (rep == RepetitionResult::SIDE_TO_MOVE_LOSES) {
                    term_beval = (stm == BLACK) ? -BOOK_MATE_EVAL : +BOOK_MATE_EVAL;
                }
                record_position_live(ply, prev_move, cur_hash, term_beval, incoming_rep_bit, 0, 0, 0);
                break;
            }

            MoveList legal;
            generate_legal_moves(b, legal);
            if (legal.empty()) {
                const int mate_beval = (stm == BLACK) ? -BOOK_MATE_EVAL : +BOOK_MATE_EVAL;
                record_position_live(ply, prev_move, cur_hash, mate_beval, incoming_rep_bit, 0, 0, 0);
                break;
            }

            // If transposing into a hash already marked as a +-30000 cutoff leaf in DB, end this line immediately
            if (!cfg.re_eval_existing && cfg.eval_threshold_cp > 0 && book.contains(cur_hash)) {
                ensure_rep_blessing(cur_hash, incoming_rep_bit);
                const int cached_ev = book.get_black_eval(cur_hash);
                if (cached_ev >= BOOK_MATE_EVAL || cached_ev <= -BOOK_MATE_EVAL) {
                    ++line_skipped;
                    if (line_new_records > 0 || retry_attempt == max_zero_record_retries) {
                        std::cout << "  [Line " << std::setw(2) << line_no
                                  << " | Ply " << std::setw(2) << ply << "/" << cfg.max_ply << "] "
                                  << "reached cached cutoff hash=0x"
                                  << std::hex << std::setw(16) << std::setfill('0') << cur_hash
                                  << std::dec << std::setfill(' ')
                                  << " (" << format_signed_cp(cached_ev) << ") -> ending Line "
                                  << line_no << "\n";
                        std::cout.flush();
                    }
                    break;
                }
            }

            const uint64_t step_seed = cfg.rng_seed
                ^ (static_cast<uint64_t>(line_no) * 0x9E3779B97F4A7C15ULL)
                ^ (static_cast<uint64_t>(retry_attempt) * 0x94D049BB133111EBULL)
                ^ (static_cast<uint64_t>(ply + 1) * 0xBF58476D1CE4E5B9ULL)
                ^ cur_hash;

            // 2A. Fast Trunk Cache Hit (eliminates redundant 12.8M-node searches on already-evaluated trunk nodes)
            if (!cfg.re_eval_existing && book.contains(cur_hash)) {
                ensure_rep_blessing(cur_hash, incoming_rep_bit);

                Move cached_chosen = MOVE_NONE;
                int  cached_child_raw_beval = 0;
                int  cached_depth = 0;
                bool trunk_hit = false;

                if (active_margin_cp == 0) {
                    const auto sit = self_move_cache.find(cur_hash);
                    if (sit != self_move_cache.end() &&
                        is_move_legal(b, sit->second.move, b.in_check())) {
                        cached_chosen          = sit->second.move;
                        cached_child_raw_beval = sit->second.raw_child_black_eval;
                        cached_depth           = sit->second.depth;
                        trunk_hit              = true;
                    } else if (is_self_turn) {
                        // Also check if resumed asymmetric DB already has a unique S/G-blessed child here
                        Move sole_m = MOVE_NONE;
                        int  sole_beval = 0;
                        int  blessed_cnt = 0;
                        for (int i = 0; i < legal.size(); ++i) {
                            const Move m = legal[i];
                            b.do_move(m, false);
                            const uint64_t ch = b.hash();
                            if (book.contains(ch)) {
                                const uint8_t cm = book.get_rep_mask(ch);
                                if ((cm & child_rep_bit) != 0 && cm != BOOK_REP_BOTH) {
                                    sole_m     = m;
                                    sole_beval = book.get_black_eval(ch);
                                    ++blessed_cnt;
                                }
                            }
                            b.undo_move(m);
                        }
                        if (blessed_cnt == 1 && sole_m != MOVE_NONE) {
                            cached_chosen          = sole_m;
                            cached_child_raw_beval = sole_beval;
                            trunk_hit              = true;
                        }
                    }
                } else {
                    const auto oit = opp_cand_cache.find(cur_hash);
                    if (oit != opp_cand_cache.end() && !oit->second.empty()) {
                        std::vector<GreedyCandidateMove> cands;
                        cands.reserve(oit->second.size());
                        for (auto c : oit->second) {
                            if (!is_move_legal(b, c.move, b.in_check())) continue;
                            c.visits = lookup_visits(c.child_hash);
                            cands.push_back(c);
                        }
                        if (cands.size() > 1) {
                            std::vector<GreedyCandidateMove> non_cycle;
                            for (const auto& c : cands) {
                                if (episode_seen.find(c.child_hash) == episode_seen.end()) {
                                    non_cycle.push_back(c);
                                }
                            }
                            if (!non_cycle.empty()) cands = std::move(non_cycle);
                        }
                        if (!cands.empty()) {
                            const Move pick = select_diverse_greedy_move(cands, ply, active_div_cfg, step_seed);
                            if (pick != MOVE_NONE && is_move_legal(b, pick, b.in_check())) {
                                int pick_mover_cp = cands.front().mover_cp;
                                for (const auto& c : cands) {
                                    if (c.move == pick) { pick_mover_cp = c.mover_cp; break; }
                                }
                                cached_chosen          = pick;
                                cached_child_raw_beval = (stm == BLACK) ? pick_mover_cp : -pick_mover_cp;
                                trunk_hit              = true;
                            }
                        }
                    }
                }

                if (trunk_hit) {
                    ++line_skipped;
                    b.do_move(cached_chosen);
                    hist.push_back(cached_chosen);
                    prev_move = cached_chosen;
                    const uint64_t next_h = b.hash();
                    episode_seen.insert(next_h);
                    visit_counts[next_h] += 1u;
                    ensure_rep_blessing(next_h, child_rep_bit);

                    bool child_cutoff = false;
                    const int stored_child_beval = apply_decisive_cutoff(
                        cached_child_raw_beval, cfg.eval_threshold_cp, child_cutoff);
                    const bool is_last_ply = (ply + 1 >= cfg.max_ply);

                    if (child_cutoff || is_last_ply) {
                        record_position_live(ply + 1, cached_chosen, next_h, stored_child_beval, child_rep_bit,
                                             cached_depth, 0, 0, child_cutoff, cached_child_raw_beval);
                        break;
                    }
                    incoming_rep_bit = child_rep_bit;
                    continue;
                }
            }

            // 2B. Live 12,800,000-node search at `b`
            const GlobalPlyEval geval = evaluate_global_ply(
                pool, hist, active_margin_cp, cfg, visit_counts, episode_seen);

            const int ply_ms = static_cast<int>(
                std::chrono::duration_cast<std::chrono::milliseconds>(
                    std::chrono::steady_clock::now() - ply_t0).count());

            if (geval.is_declare_win) {
                const int win_beval = (stm == BLACK) ? +BOOK_MATE_EVAL : -BOOK_MATE_EVAL;
                record_position_live(ply, prev_move, cur_hash, win_beval, incoming_rep_bit,
                                     geval.reached_depth, geval.searched_nodes, ply_ms);
                break;
            }
            if (geval.is_resign || geval.candidates.empty()) {
                const int loss_beval = (stm == BLACK) ? -BOOK_MATE_EVAL : +BOOK_MATE_EVAL;
                record_position_live(ply, prev_move, cur_hash, loss_beval, incoming_rep_bit,
                                     geval.reached_depth, geval.searched_nodes, ply_ms);
                break;
            }

            const int raw_cur_black_eval = (stm == BLACK) ? geval.root_stm_cp : -geval.root_stm_cp;
            bool cur_cutoff = false;
            const int stored_cur_black_eval = apply_decisive_cutoff(
                raw_cur_black_eval, cfg.eval_threshold_cp, cur_cutoff);

            if (!record_position_live(ply, prev_move, cur_hash, stored_cur_black_eval, incoming_rep_bit,
                                      geval.reached_depth, geval.searched_nodes, ply_ms,
                                      cur_cutoff, raw_cur_black_eval)) {
                target_reached = true;
                break;
            }
            if (cur_cutoff) {
                break;
            }
            if (cfg.target_total_nodes > 0 &&
                book.size() >= static_cast<size_t>(cfg.target_total_nodes)) {
                target_reached = true;
                break;
            }

            // Cache live evaluation for instant trunk traversal on subsequent lines
            if (!cfg.re_eval_existing) {
                if (active_margin_cp == 0 && !geval.raw_candidates.empty()) {
                    const Move bm = geval.raw_candidates.front().move;
                    const int  bm_cp = geval.raw_candidates.front().mover_cp;
                    self_move_cache[cur_hash] = CachedSelfMove{
                        bm, (stm == BLACK) ? bm_cp : -bm_cp, std::max(0, geval.reached_depth - 1)
                    };
                } else if (active_margin_cp > 0 && !geval.raw_candidates.empty()) {
                    opp_cand_cache[cur_hash] = geval.raw_candidates;
                }
            }

            // 3. Select move (pure best move on self turns; diverse near-best move on opponent turns)
            const Move chosen = (active_margin_cp == 0)
                ? geval.candidates.front().move
                : select_diverse_greedy_move(geval.candidates, ply, active_div_cfg, step_seed);
            if (chosen == MOVE_NONE || !is_move_legal(b, chosen, b.in_check())) break;

            int chosen_mover_cp = geval.candidates.front().mover_cp;
            for (const auto& cm : geval.candidates) {
                if (cm.move == chosen) { chosen_mover_cp = cm.mover_cp; break; }
            }
            const int raw_child_black_eval = (stm == BLACK) ? chosen_mover_cp : -chosen_mover_cp;

            b.do_move(chosen);
            hist.push_back(chosen);
            prev_move = chosen;
            const uint64_t next_h = b.hash();
            episode_seen.insert(next_h);
            visit_counts[next_h] += 1u;
            ensure_rep_blessing(next_h, child_rep_bit);

            bool child_cutoff = false;
            const int stored_child_black_eval = apply_decisive_cutoff(
                raw_child_black_eval, cfg.eval_threshold_cp, child_cutoff);
            const bool is_last_ply = (ply + 1 >= cfg.max_ply);

            // 4. Immediate +-600 -> +-30000 cutoff or max_ply leaf recording
            if (child_cutoff || is_last_ply) {
                int leaf_beval = stored_child_black_eval;
                int leaf_depth = std::max(0, geval.reached_depth - 1);
                uint64_t leaf_nodes = geval.searched_nodes;
                bool is_rule_term = false;

                const RepetitionResult next_rep = b.repetition_result();
                if (next_rep == RepetitionResult::DRAW) {
                    leaf_beval = 0; leaf_depth = 0; leaf_nodes = 0; is_rule_term = true;
                } else if (next_rep == RepetitionResult::SIDE_TO_MOVE_WINS) {
                    leaf_beval = (b.side_to_move() == BLACK) ? +BOOK_MATE_EVAL : -BOOK_MATE_EVAL;
                    leaf_depth = 0; leaf_nodes = 0; is_rule_term = true;
                } else if (next_rep == RepetitionResult::SIDE_TO_MOVE_LOSES) {
                    leaf_beval = (b.side_to_move() == BLACK) ? -BOOK_MATE_EVAL : +BOOK_MATE_EVAL;
                    leaf_depth = 0; leaf_nodes = 0; is_rule_term = true;
                } else {
                    MoveList next_legal;
                    generate_legal_moves(b, next_legal);
                    if (next_legal.empty()) {
                        leaf_beval = (b.side_to_move() == BLACK) ? -BOOK_MATE_EVAL : +BOOK_MATE_EVAL;
                        leaf_depth = 0; leaf_nodes = 0; is_rule_term = true;
                    }
                }

                record_position_live(ply + 1, chosen, next_h, leaf_beval, child_rep_bit,
                                     leaf_depth, leaf_nodes, 0,
                                     child_cutoff && !is_rule_term, raw_child_black_eval);
                break;
            }

            incoming_rep_bit = child_rep_bit;
        }

        if (line_new_records > 0 || target_reached) {
            break;
        }
        } // end retry_attempt loop

        std::string save_err;
        if (!book.save_atomic(cfg.book_path, &save_err)) {
            std::cerr << "[BookGen] ERROR saving '" << cfg.book_path << "': " << save_err << "\n";
            return 1;
        }

        const int total_line_ms = static_cast<int>(
            std::chrono::duration_cast<std::chrono::milliseconds>(
                std::chrono::steady_clock::now() - line_t0).count());

        std::cout << "[Line " << line_no << " Saved] moves=" << hist.size()
                  << ", recorded=" << line_new_records
                  << ", cached_skipped=" << line_skipped
                  << ", total_DB=" << book.size()
                  << " (" << total_line_ms << " ms):";
        for (Move m : hist) std::cout << ' ' << move_to_usi(m);
        std::cout << "\n";
        std::cout.flush();

        if (target_reached) break;
        if (line_new_records == 0) {
            ++consecutive_saturated_lines;
            if (cfg.target_total_nodes > 0 && consecutive_saturated_lines >= 12) {
                std::cout << "[BookGen] Notice: Tree saturated at current margin settings ("
                          << consecutive_saturated_lines << " consecutive lines with 0 new records). Stopping cleanly.\n";
                break;
            }
        } else {
            consecutive_saturated_lines = 0;
        }
    }

    print_book_diagnostics(book, "Completed Evaluation Book (" + cfg.book_path + ")");
    std::cout << "[BookGen] Summary: total_DB=" << book.size()
              << " positions (recorded_positions=" << total_recorded_positions
              << ", global_nodes=" << cfg.global_nodes << ").\n";
    return 0;
}
