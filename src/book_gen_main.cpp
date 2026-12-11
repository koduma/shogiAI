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
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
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
#include <vector>

namespace {

constexpr uint64_t DEFAULT_12M8_NODES     = 12'800'000ULL;
constexpr int      DEFAULT_CUTOFF_EVAL_CP = 600;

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

    // Diverse greedy self-play line generation controls:
    //   1 self-play game at 12,800,000 nodes/ply directly yields `(hash, black_eval)`.
    //   If `black_eval > +600` -> record `(hash, 30000)` and finish current line immediately.
    //   If `black_eval < -600` -> record `(hash, -30000)` and finish current line immediately.
    int         num_lines            = 20;                     // number of diverse greedy self-play games per run
    int         target_total_nodes   = 0;                      // optional target DB size (0 = run num_lines greedy games)
    int         max_ply              = 50;                     // max plies from startpos recorded per greedy self-play game
    uint64_t    global_nodes         = DEFAULT_12M8_NODES;     // 12,800,000 nodes per ply in the 1 greedy self-play game
    int         eval_threshold_cp    = DEFAULT_CUTOFF_EVAL_CP; // > +600 -> +30000 & stop line; < -600 -> -30000 & stop line

    // Greedy move diversity controls ("ensure move diversity even if slightly weaker")
    int         diversity_candidates = 5;                      // top K moves considered at each ply
    int         opening_margin_cp    = 35;                     // max eval drop (cp) allowed in opening (ply < opening_plies)
    int         midgame_margin_cp    = 20;                     // max eval drop (cp) allowed after opening_plies
    int         opening_plies        = 20;                     // ply boundary between opening and midgame margin
    double      novelty_bonus_cp     = 24.0;                   // exploration bonus (cp) for unvisited/less-visited hashes
    double      softmax_temp_cp      = 12.0;                   // softmax temperature (cp) among eligible moves

    // Worker / thread & persistence controls
    int         workers              = 0;                      // 0 -> auto (1 process for MultiPV, CPU cores for non-MultiPV)
    int         threads_per_worker   = 0;                      // 0 -> auto (CPU cores for MultiPV, 1 per worker for non-MultiPV)
    int         hash_mb_per_worker   = 256;
    uint64_t    rng_seed             = 0;                      // 0 -> random hardware/clock seed
    bool        reset_book           = false;                  // start fresh from 0 entries (overwrite existing book)
    bool        re_eval_existing     = false;                  // overwrite existing hashes in DB when revisited
    bool        stats_only           = false;                  // print book diagnostics and exit
};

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

// Convert USI search result to unified side-to-move centipawn scale `[-BOOK_MATE_EVAL, +BOOK_MATE_EVAL]`
int usi_result_to_stm_cp(const UsiEvalResult& r) {
    if (r.is_declare_win) return +BOOK_MATE_EVAL;
    if (!r.ok || r.is_resign) return -BOOK_MATE_EVAL;
    if (r.is_mate) {
        const int dist = std::min(999, std::abs(r.mate_plies));
        return (r.mate_plies >= 0) ? +(BOOK_MATE_EVAL - dist) : -(BOOK_MATE_EVAL - dist);
    }
    return std::clamp(r.score_stm_cp, -(BOOK_MATE_EVAL - 1000), +(BOOK_MATE_EVAL - 1000));
}

// Convert 1-ply child search result (from opponent's STM POV) to parent mover's POV centipawns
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

// Apply decisive cutoff rule:
//   - If `raw_black_eval > +threshold_cp` (e.g. > +600): map to `+30000` and signal line stop.
//   - If `raw_black_eval < -threshold_cp` (e.g. < -600): map to `-30000` and signal line stop.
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

std::string format_signed_cp(int cp) {
    return (cp >= 0) ? ("+" + std::to_string(cp)) : std::to_string(cp);
}

struct GlobalPlyEval {
    std::vector<GreedyCandidateMove> candidates;
    int      root_stm_cp     = 0;     // best evaluation of current position from STM's POV
    int      reached_depth   = 0;
    uint64_t searched_nodes  = 0;
    bool     is_declare_win  = false;
    bool     is_resign       = false;
};

// ============================================================================
// Evaluate Top Candidate Moves AND Obtain Current Position's Global Evaluation
// in a Single 12,800,000-Node Search Step:
//   - Path A: Native `MultiPV` single search (`go nodes <global_nodes>`, Suisho 5 / YaneuraOu / TsuyouraOu)
//   - Path B: Parallel 2-stage USI evaluation across worker pool (`shogi_engine`)
// ============================================================================
GlobalPlyEval evaluate_global_ply(
    std::vector<std::unique_ptr<ExternalUsiEngine>>& pool,
    const std::vector<Move>& hist,
    int ply,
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
    const int margin_cp = (ply < cfg.opening_plies) ? cfg.opening_margin_cp : cfg.midgame_margin_cp;
    const int want_k = (margin_cp <= 0)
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
        // Preserve true unfiltered best evaluation of the root position before cycle filtering
        res.root_stm_cp = out.front().mover_cp;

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

    // Path A: Native MultiPV search when supported by child engine (YaneuraOu / Suisho 5 / TsuyouraOu)
    if (want_k >= 2 && total_legal > 1 && main_eng.has_option("MultiPV")) {
        const int mpv = std::min<int>(static_cast<int>(total_legal), want_k);
        if (main_eng.set_option_if_supported("MultiPV", std::to_string(mpv))) {
            main_eng.set_option_if_supported("PvInterval", "0");
            main_eng.ensure_ready();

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
            main_eng.ensure_ready();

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

    // Path B: Universal USI Engine Search (`shogi_engine` & any non-MultiPV USI engine)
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
        const int sc = usi_result_to_stm_cp(root_r);
        res.root_stm_cp = sc;
        res.candidates.push_back(GreedyCandidateMove{root_r.best_move, ch, sc, lookup_visits(ch)});
        return res;
    }

    // Distribute `cfg.global_nodes` (12,800,000 nodes) across:
    //   1) Root anchor search (`1/8` budget) so true PV1 is always anchored
    //   2) Fast parallel pre-screen of top 14 moves across worker pool (`1/8` budget)
    //   3) Deep parallel finalist evaluation of top `want_k` moves at exact 1-ply parity (`3/4` budget)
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

void print_usage(const char* prog) {
    std::cout
        << "Usage: " << prog << " [options]\n"
        << "  --engine <path>         Path to USI Shogi AI executable (default: shogi_engine.exe; Suisho 5 / YaneuraOu supported)\n"
        << "  --book <path>           Output evaluation book DB file (default: winrate_book.db)\n"
        << "  --reset                 Start fresh from scratch (overwrite any existing DB file)\n"
        << "  --global-lines <L>      Number of 12.8M-node diverse greedy self-play games to run (alias: --lines, default: 20)\n"
        << "  --target-nodes <N>      Keep running greedy self-play games until DB reaches N total positions (0 = use --lines)\n"
        << "  --max-ply <N>           Max plies from startpos per greedy self-play game (default: 50)\n"
        << "  --global-nodes <N>      Global evaluation search nodes per ply in self-play (alias: --nodes, default: 12800000)\n"
        << "  --threshold <cp>        Decisive cutoff cp: > +cp records +30000 & ends line; < -cp records -30000 & ends line (default: 600; 0 = disabled)\n"
        << "  --diversity-cp <cp>     Max eval drop (cp) allowed for opening move diversity (default: 35; 0 = pure best)\n"
        << "  --midgame-margin <cp>   Max eval drop (cp) allowed after --opening-plies (default: 20)\n"
        << "  --opening-plies <N>     Ply threshold for --diversity-cp vs --midgame-margin (default: 20)\n"
        << "  --candidates <K>        Max candidate moves evaluated per greedy ply (default: 5)\n"
        << "  --novelty-cp <cp>       Exploration bonus in cp for unvisited branches within margin (default: 24)\n"
        << "  --temp-cp <cp>          Softmax temperature in cp among near-best moves (default: 12)\n"
        << "  --re-eval               Overwrite existing DB hashes with the new global evaluation when revisited\n"
        << "  --workers <W>           Parallel child engine processes for non-MultiPV engines (default: auto)\n"
        << "  --threads <T>           Threads per engine process (default: CPU cores for MultiPV, 1 per worker otherwise)\n"
        << "  --hash-mb <MB>          USI_Hash / Hash MB per engine process (default: 256)\n"
        << "  --seed <S>              RNG seed for greedy move diversity (default: 0 = random seed)\n"
        << "  --eval-dir <dir>        Optional EvalDir override passed to child engine\n"
        << "  --eval-file <path>      Optional EvalFile override passed to child engine\n"
        << "  --progress-file <path>  Optional ProgressFile override passed to child engine\n"
        << "  --fv-scale <N>          Optional FV_SCALE override passed to child engine\n"
        << "  --stats                 Print minimax coverage & hit diagnostics of --book and exit\n";
}

} // namespace

int main(int argc, char** argv) {
    Zobrist::init();
    GenConfig cfg;
    bool global_nodes_explicit   = false;
    bool midgame_margin_explicit = false;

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
        else if (arg == "--reset" || arg == "--from-scratch" || arg == "--no-resume") cfg.reset_book = true;
        else if (arg == "--global-lines" || arg == "--lines" || arg == "--runs") cfg.num_lines = std::max(1, std::stoi(next_str()));
        else if (arg == "--target-nodes" || arg == "--add-nodes")   cfg.target_total_nodes = std::max(0, std::stoi(next_str()));
        else if (arg == "--max-ply" || arg == "--max-plies")        cfg.max_ply = std::clamp(std::stoi(next_str()), 1, 500);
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
        } else if (arg == "--diversity-cp")                         cfg.opening_margin_cp = std::max(0, std::stoi(next_str()));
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
            std::vector<std::pair<uint64_t, int>> to_upgrade;
            for (const auto& kv : book.entries()) {
                visit_counts[kv.first] = 1u;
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
                    book.put(up.first, up.second, 1u);
                }
                std::string save_err;
                book.save_atomic(cfg.book_path, &save_err);
                std::cout << "[BookGen] Upgraded " << to_upgrade.size()
                          << " existing entry/entries exceeding +-" << cfg.eval_threshold_cp
                          << " cp to +-30000.\n";
            }
            print_book_diagnostics(book, "Loaded Existing Book (" + cfg.book_path + ")");
        }
    } else {
        std::string save_err;
        book.save_atomic(cfg.book_path, &save_err);
    }

    const unsigned hw_raw = std::thread::hardware_concurrency();
    const int hw_threads = std::clamp(static_cast<int>(hw_raw > 0 ? hw_raw : 4), 1, 64);

    auto configure_worker_common = [&](ExternalUsiEngine& eng, int threads_to_use) -> bool {
        eng.configure_own_book(false);
        eng.configure_zero_overhead_local_pipe();
        eng.configure_threads(threads_to_use);
        eng.configure_hash_mb(cfg.hash_mb_per_worker);
        eng.configure_node_limit(0);
        if (!cfg.eval_dir.empty())      eng.set_option_if_supported("EvalDir", cfg.eval_dir);
        if (!cfg.eval_file.empty())     eng.set_option_if_supported("EvalFile", cfg.eval_file);
        if (!cfg.progress_file.empty()) eng.set_option_if_supported("ProgressFile", cfg.progress_file);
        if (cfg.fv_scale > 0)           eng.set_option_if_supported("FV_SCALE", std::to_string(cfg.fv_scale));
        return eng.ensure_ready();
    };

    // Start primary engine first to inspect `MultiPV` capability and size pool/threads optimally
    auto first_eng = std::make_unique<ExternalUsiEngine>();
    {
        std::string err;
        if (!first_eng->start(cfg.engine_path, {}, &err, /*defer_isready=*/true)) {
            std::cerr << "[BookGen] ERROR starting engine '" << cfg.engine_path
                      << "': " << err << "\n";
            return 1;
        }
    }

    const bool single_process_mode = first_eng->has_option("MultiPV") || (cfg.opening_margin_cp == 0 && cfg.midgame_margin_cp == 0);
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

    std::cout << "[BookGen] Started " << actual_workers << " process(es) x " << actual_threads
              << " thread(s): " << id_label << "\n"
              << "[BookGen] Mode: Single-Pass 12.8M-Node Diverse Greedy Self-Play -> Direct (hash, black_eval) DB\n"
              << "  lines=" << (cfg.target_total_nodes > 0 ? "until_target" : std::to_string(cfg.num_lines))
              << (cfg.target_total_nodes > 0 ? (" (target_nodes=" + std::to_string(cfg.target_total_nodes) + ")") : "")
              << ", max_ply=" << cfg.max_ply
              << ", global_nodes=" << cfg.global_nodes
              << ", cutoff_cp=" << (cfg.eval_threshold_cp > 0 ? ("+-" + std::to_string(cfg.eval_threshold_cp) + " -> +-30000") : "disabled")
              << ", diversity_cp=" << cfg.opening_margin_cp << "/" << cfg.midgame_margin_cp << "\n";
    std::cout.flush();

    GreedyDiversityConfig div_cfg;
    div_cfg.max_candidates    = cfg.diversity_candidates;
    div_cfg.opening_margin_cp = cfg.opening_margin_cp;
    div_cfg.midgame_margin_cp = cfg.midgame_margin_cp;
    div_cfg.opening_plies     = cfg.opening_plies;
    div_cfg.novelty_bonus_cp  = cfg.novelty_bonus_cp;
    div_cfg.softmax_temp_cp   = cfg.softmax_temp_cp;

    size_t total_recorded_positions = 0;

    for (int line_no = 1; ; ++line_no) {
        if (cfg.target_total_nodes > 0) {
            if (book.size() >= static_cast<size_t>(cfg.target_total_nodes)) break;
        } else {
            if (line_no > cfg.num_lines) break;
        }

        const auto line_t0 = std::chrono::steady_clock::now();
        for (auto& w : pool) {
            w->send_usinewgame();
            w->ensure_ready();
        }

        std::cout << "\n[Line " << line_no << "] Starting global " << cfg.global_nodes
                  << "-node diverse greedy self-play (max_ply=" << cfg.max_ply << ")\n";
        std::cout.flush();

        Board b;
        b.set_startpos();
        std::vector<Move> hist;
        std::unordered_set<uint64_t> episode_seen;
        episode_seen.insert(b.hash());
        visit_counts[b.hash()] += 1u;

        size_t line_new_records = 0;
        size_t line_skipped     = 0;

        auto record_position_live = [&](int ply_idx, Move move_into_pos, uint64_t pos_hash,
                                        int black_eval, int depth, uint64_t nodes, int elapsed_ms,
                                        bool force_decisive_update = false, int raw_before_cutoff = 0) -> bool {
            const bool already_in_db = book.contains(pos_hash);
            if (already_in_db && !cfg.re_eval_existing) {
                if (!(force_decisive_update && book.get_black_eval(pos_hash) != black_eval)) {
                    ++line_skipped;
                    return true;
                }
            }
            if (!already_in_db && cfg.target_total_nodes > 0 &&
                book.size() >= static_cast<size_t>(cfg.target_total_nodes)) {
                return false;
            }

            book.put(pos_hash, black_eval, 1u);
            WinrateBook::append_record(cfg.book_path, pos_hash, black_eval);
            ++line_new_records;
            ++total_recorded_positions;

            const std::string mv_label = (ply_idx == 0) ? "startpos" : move_to_usi(move_into_pos);
            std::cout << "  [Line " << std::setw(2) << line_no
                      << " | Ply " << std::setw(2) << ply_idx << "/" << cfg.max_ply << "] "
                      << std::setw(8) << mv_label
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

        Move prev_move = MOVE_NONE;
        bool target_reached = false;

        for (int ply = 0; ply < cfg.max_ply; ++ply) {
            const auto ply_t0 = std::chrono::steady_clock::now();
            const uint64_t cur_hash = b.hash();
            const Color stm = b.side_to_move();

            // 1. Check rule-terminal status of current position
            const RepetitionResult rep = b.repetition_result();
            if (rep != RepetitionResult::NONE) {
                int term_beval = 0;
                if (rep == RepetitionResult::SIDE_TO_MOVE_WINS) {
                    term_beval = (stm == BLACK) ? +BOOK_MATE_EVAL : -BOOK_MATE_EVAL;
                } else if (rep == RepetitionResult::SIDE_TO_MOVE_LOSES) {
                    term_beval = (stm == BLACK) ? -BOOK_MATE_EVAL : +BOOK_MATE_EVAL;
                }
                record_position_live(ply, prev_move, cur_hash, term_beval, 0, 0, 0);
                break;
            }

            MoveList legal;
            generate_legal_moves(b, legal);
            if (legal.empty()) {
                const int mate_beval = (stm == BLACK) ? -BOOK_MATE_EVAL : +BOOK_MATE_EVAL;
                record_position_live(ply, prev_move, cur_hash, mate_beval, 0, 0, 0);
                break;
            }

            // If transposing into a hash already marked as a +-30000 cutoff leaf in DB, end this line immediately
            if (!cfg.re_eval_existing && cfg.eval_threshold_cp > 0 && book.contains(cur_hash)) {
                const int cached_ev = book.get_black_eval(cur_hash);
                if (cached_ev >= BOOK_MATE_EVAL || cached_ev <= -BOOK_MATE_EVAL) {
                    ++line_skipped;
                    std::cout << "  [Line " << std::setw(2) << line_no
                              << " | Ply " << std::setw(2) << ply << "/" << cfg.max_ply << "] "
                              << "reached cached cutoff hash=0x"
                              << std::hex << std::setw(16) << std::setfill('0') << cur_hash
                              << std::dec << std::setfill(' ')
                              << " (" << format_signed_cp(cached_ev) << ") -> ending Line "
                              << line_no << "\n";
                    std::cout.flush();
                    break;
                }
            }

            // 2. Run 12,800,000-node global search at `b` -> yields BOTH `cur_hash`'s evaluation
            //    AND diverse greedy candidate evaluations for the next move!
            const GlobalPlyEval geval = evaluate_global_ply(
                pool, hist, ply, cfg, visit_counts, episode_seen);

            const int ply_ms = static_cast<int>(
                std::chrono::duration_cast<std::chrono::milliseconds>(
                    std::chrono::steady_clock::now() - ply_t0).count());

            if (geval.is_declare_win) {
                const int win_beval = (stm == BLACK) ? +BOOK_MATE_EVAL : -BOOK_MATE_EVAL;
                record_position_live(ply, prev_move, cur_hash, win_beval, geval.reached_depth, geval.searched_nodes, ply_ms);
                break;
            }
            if (geval.is_resign || geval.candidates.empty()) {
                const int loss_beval = (stm == BLACK) ? -BOOK_MATE_EVAL : +BOOK_MATE_EVAL;
                record_position_live(ply, prev_move, cur_hash, loss_beval, geval.reached_depth, geval.searched_nodes, ply_ms);
                break;
            }

            const int raw_cur_black_eval = (stm == BLACK) ? geval.root_stm_cp : -geval.root_stm_cp;
            bool cur_cutoff = false;
            const int stored_cur_black_eval = apply_decisive_cutoff(
                raw_cur_black_eval, cfg.eval_threshold_cp, cur_cutoff);

            if (!record_position_live(ply, prev_move, cur_hash, stored_cur_black_eval,
                                      geval.reached_depth, geval.searched_nodes, ply_ms,
                                      cur_cutoff, raw_cur_black_eval)) {
                target_reached = true;
                break;
            }
            // If `raw_cur_black_eval > +600` (recorded +30000) or `< -600` (recorded -30000),
            // terminate `line x` right here and move on to `line x + 1`!
            if (cur_cutoff) {
                break;
            }
            if (cfg.target_total_nodes > 0 &&
                book.size() >= static_cast<size_t>(cfg.target_total_nodes)) {
                target_reached = true;
                break;
            }

            // 3. Select diverse greedy move within quality margin
            const uint64_t step_seed = cfg.rng_seed
                ^ (static_cast<uint64_t>(line_no) * 0x9E3779B97F4A7C15ULL)
                ^ (static_cast<uint64_t>(ply + 1) * 0xBF58476D1CE4E5B9ULL)
                ^ cur_hash;

            const Move chosen = select_diverse_greedy_move(geval.candidates, ply, div_cfg, step_seed);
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

            bool child_cutoff = false;
            const int stored_child_black_eval = apply_decisive_cutoff(
                raw_child_black_eval, cfg.eval_threshold_cp, child_cutoff);
            const bool is_last_ply = (ply + 1 >= cfg.max_ply);

            // 4. If the chosen move's Black evaluation exceeds +600 / falls below -600
            //    (or `max_ply` is reached), record `next_h` (with +-30000 on cutoff)
            //    and immediately finish `line x` to start the next line!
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

                record_position_live(ply + 1, chosen, next_h, leaf_beval, leaf_depth, leaf_nodes, 0,
                                     child_cutoff && !is_rule_term, raw_child_black_eval);
                break;
            }
        }

        // Deduplicate & sort `winrate_book.db` atomically after each completed greedy line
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
    }

    print_book_diagnostics(book, "Completed Evaluation Book (" + cfg.book_path + ")");
    std::cout << "[BookGen] Summary: total_DB=" << book.size()
              << " positions (recorded_positions=" << total_recorded_positions
              << ", global_nodes=" << cfg.global_nodes << ").\n";
    return 0;
}
