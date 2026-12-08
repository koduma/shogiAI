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
#include <mutex>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace {

struct GenConfig {
#if defined(_WIN32)
    std::string engine_path = "shogi_engine.exe";
#else
    std::string engine_path = "./shogi_engine";
#endif
    std::string book_path            = "winrate_book.db";
    std::string eval_dir             = "";
    std::string eval_file            = "";

    // Greedy line generation controls
    int         num_lines            = 20;     // number of greedy self-play lines to generate per run
    int         target_total_nodes   = 0;      // optional target DB size (0 = run num_lines greedy games)
    int         max_ply              = 50;     // max plies from startpos recorded per greedy self-play game
    uint64_t    greedy_nodes         = 15000;  // search nodes per candidate move during the 1 greedy game

    // Greedy move diversity controls ("ensure move diversity even if slightly weaker")
    int         diversity_candidates = 5;      // top K moves considered at each ply
    int         opening_margin_cp    = 35;     // max eval loss (cp) allowed in opening (ply < opening_plies)
    int         midgame_margin_cp    = 20;     // max eval loss (cp) allowed after opening_plies
    int         opening_plies        = 20;     // ply boundary between opening and midgame margin
    double      novelty_bonus_cp     = 24.0;   // exploration bonus (cp) for unvisited/less-visited hashes
    double      softmax_temp_cp      = 12.0;   // softmax temperature (cp) among eligible moves

    // 50-game self-play rollout controls per position along the greedy sequence
    int         selfplay_games       = 50;     // self-play games per position from startpos 1 move at a time
    uint64_t    rollout_nodes        = 1200;   // per-move search node cap inside the 50 self-play games
    int         game_limit_ms        = 0;      // optional wall-clock limit (ms) per local game (0 = pure node limit)
    int         max_rollout_plies    = 180;    // max plies per self-play rollout before eval adjudication
    int         eval_threshold_cp    = 0;      // optional early prune cp -> 1.0/0.0 (0 = run 50 games on all plies)

    // Worker pool & persistence controls
    int         workers              = 0;      // 0 -> hardware_concurrency()
    int         threads_per_worker   = 1;
    int         hash_mb_per_worker   = 64;
    uint64_t    rng_seed             = 0;      // 0 -> random hardware/clock seed
    bool        reset_book           = false;  // start fresh from 0 entries (overwrite existing book)
    bool        re_eval_existing     = false;  // also run 50 games & merge average on hashes already in DB
    bool        stats_only           = false;  // print book diagnostics and exit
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

int eval_result_to_mover_cp(const UsiEvalResult& r) {
    if (r.is_declare_win) return -29999;
    if (r.is_resign)      return +29999;
    return r.ok ? -r.score_stm_cp : -29999;
}

int watchdog_ms_for_nodes(uint64_t nodes) {
    // Generous hang-protection timeout (assumes >= 5,000 nps worst-case under heavy multi-worker load)
    const uint64_t est_ms = (nodes / 5ULL) + 30000ULL;
    return static_cast<int>(std::min<uint64_t>(est_ms, 600000ULL));
}

// ============================================================================
// Evaluate Top Candidate Moves at `hist` for Greedy Diverse Selection
//   - Path A: Native `MultiPV` single search (Suisho 5 / YaneuraOu)
//   - Path B: Parallel 2-stage USI evaluation across worker pool (`shogi_engine`)
// ============================================================================
std::vector<GreedyCandidateMove> evaluate_greedy_candidates(
    std::vector<std::unique_ptr<ExternalUsiEngine>>& pool,
    const std::vector<Move>& hist,
    int ply,
    const GenConfig& cfg,
    const std::unordered_map<uint64_t, uint32_t>& visit_counts,
    const std::unordered_set<uint64_t>& episode_seen_hashes,
    bool& out_declare_win,
    bool& out_resign) {

    out_declare_win = false;
    out_resign      = false;

    Board b = replay_from_startpos(hist);
    MoveList legal;
    generate_legal_moves(b, legal);
    if (legal.empty()) return {};

    const size_t total_legal = static_cast<size_t>(legal.size());
    const int margin_cp = (ply < cfg.opening_plies) ? cfg.opening_margin_cp : cfg.midgame_margin_cp;
    const int want_k = (margin_cp <= 0)
        ? 1
        : std::clamp(cfg.diversity_candidates + 1, 2, static_cast<int>(total_legal));

    auto lookup_visits = [&](uint64_t ch) -> uint32_t {
        const auto it = visit_counts.find(ch);
        return (it != visit_counts.end()) ? it->second : 0u;
    };

    auto filter_episode_cycles = [&](std::vector<GreedyCandidateMove>& cands) {
        if (cands.size() <= 1) return;
        std::vector<GreedyCandidateMove> non_cycle;
        non_cycle.reserve(cands.size());
        for (const auto& c : cands) {
            if (episode_seen_hashes.find(c.child_hash) == episode_seen_hashes.end()) {
                non_cycle.push_back(c);
            }
        }
        if (!non_cycle.empty()) {
            cands = std::move(non_cycle);
        }
    };

    ExternalUsiEngine& main_eng = *pool[0];

    // Path A: Native MultiPV search when supported by child engine
    if (want_k >= 2 && total_legal > 1 && main_eng.has_option("MultiPV")) {
        const int mpv = std::min<int>(static_cast<int>(total_legal), want_k);
        if (main_eng.set_option_if_supported("MultiPV", std::to_string(mpv))) {
            main_eng.ensure_ready();

            struct MpvSlot {
                int  depth    = -1;
                Move move     = MOVE_NONE;
                int  mover_cp = -30000;
            };
            std::unordered_map<int, MpvSlot> mpv_map;

            // Use `cfg.greedy_nodes` as the total per-move node budget in global self-play
            // (with a minimum floor of 3000 nodes per PV when small defaults are used).
            const uint64_t mpv_nodes = std::max<uint64_t>(
                cfg.greedy_nodes, static_cast<uint64_t>(mpv) * 3000ULL);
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
                                    if (iss >> sc_cp) has_sc = true;
                                } else if (kind == "mate") {
                                    std::string ms;
                                    if (iss >> ms) {
                                        has_sc = true;
                                        if (ms == "+") sc_cp = 29999;
                                        else if (ms == "-") sc_cp = -29999;
                                        else {
                                            try {
                                                int m = std::stoi(ms);
                                                sc_cp = (m >= 0) ? (30000 - std::min(1000, std::abs(m)))
                                                                 : -(30000 - std::min(1000, std::abs(m)));
                                            } catch (...) {}
                                        }
                                    }
                                }
                            }
                        } else if (tok == "pv") {
                            iss >> first_pv;
                            break;
                        }
                    }
                    if (has_sc && !first_pv.empty()) {
                        const Move pm = usi_to_move(first_pv);
                        if (pm != MOVE_NONE && is_move_legal(b, pm, b.in_check())) {
                            auto& slot = mpv_map[cur_mpv];
                            if (cur_depth >= slot.depth) {
                                slot = MpvSlot{cur_depth, pm, sc_cp};
                            }
                        }
                    }
                }, watchdog_ms_for_nodes(mpv_nodes));

            main_eng.set_option_if_supported("MultiPV", "1");
            main_eng.ensure_ready();

            if (root_r.is_declare_win) { out_declare_win = true; return {}; }
            if (!root_r.ok || root_r.is_resign) { out_resign = true; return {}; }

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
                out.push_back(GreedyCandidateMove{root_r.best_move, ch, root_r.score_stm_cp, lookup_visits(ch)});
            }
            if (!out.empty()) {
                filter_episode_cycles(out);
                std::sort(out.begin(), out.end(), [](const GreedyCandidateMove& a, const GreedyCandidateMove& b2) {
                    return a.mover_cp > b2.mover_cp;
                });
                return out;
            }
        }
    }

    // Path B: Universal USI Engine Search (`shogi_engine.exe` & any USI engine)
    std::ostringstream root_go;
    root_go << "go nodes " << cfg.greedy_nodes;
    const UsiEvalResult root_r = main_eng.run_search(build_position_cmd(hist), root_go.str(), {}, watchdog_ms_for_nodes(cfg.greedy_nodes));
    if (root_r.is_declare_win) { out_declare_win = true; return {}; }
    if (!root_r.ok || root_r.is_resign || root_r.best_move == MOVE_NONE ||
        !is_move_legal(b, root_r.best_move, b.in_check())) {
        out_resign = true;
        return {};
    }

    if (want_k <= 1 || total_legal == 1) {
        b.do_move(root_r.best_move, false);
        const uint64_t ch = b.hash();
        b.undo_move(root_r.best_move);
        return {GreedyCandidateMove{root_r.best_move, ch, root_r.score_stm_cp, lookup_visits(ch)}};
    }

    // Pre-screen remaining moves quickly across the worker pool, then evaluate top `want_k` at full `greedy_nodes`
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
        pre.push_back(PreMove{m, ch, hp, -30000});
    }
    std::sort(pre.begin(), pre.end(), [](const PreMove& a, const PreMove& b2) {
        return a.heur > b2.heur;
    });
    if (pre.size() > 14) {
        pre.resize(14); // top 14 plausible moves are more than enough to find top 5 within 35cp
    }

    const uint64_t pre_nodes = std::clamp<uint64_t>(cfg.greedy_nodes / 16ULL, 400ULL, 25000ULL);
    std::ostringstream pre_go;
    pre_go << "go nodes " << pre_nodes;
    const std::string pre_go_str = pre_go.str();

    {
        std::atomic<size_t> next_p{0};
        const int use_w = std::min<int>(static_cast<int>(pool.size()), static_cast<int>(pre.size()));
        std::vector<std::thread> ths;
        for (int w = 0; w < use_w; ++w) {
            ths.emplace_back([&, w]() {
                ExternalUsiEngine& eng = *pool[static_cast<size_t>(w)];
                std::vector<Move> ch_hist = hist;
                while (true) {
                    const size_t idx = next_p.fetch_add(1);
                    if (idx >= pre.size()) break;
                    if (pre[idx].m == root_r.best_move) {
                        pre[idx].pre_cp = root_r.score_stm_cp;
                        continue;
                    }
                    ch_hist.push_back(pre[idx].m);
                    const UsiEvalResult r = eng.run_search(build_position_cmd(ch_hist), pre_go_str, {}, watchdog_ms_for_nodes(pre_nodes));
                    ch_hist.pop_back();
                    pre[idx].pre_cp = eval_result_to_mover_cp(r);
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

    // Score all `pre` finalists at exact same 1-ply-after parity (`greedy_nodes`) across worker pool
    std::vector<GreedyCandidateMove> out(pre.size());
    {
        std::atomic<size_t> next_f{0};
        const int use_w = std::min<int>(static_cast<int>(pool.size()), static_cast<int>(pre.size()));
        const uint64_t cand_nodes = (cfg.greedy_nodes >= 100000ULL)
            ? std::max<uint64_t>(25000ULL, cfg.greedy_nodes / static_cast<uint64_t>(std::max<size_t>(2, pre.size())))
            : cfg.greedy_nodes;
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
                    out[idx] = GreedyCandidateMove{
                        pre[idx].m, pre[idx].ch, eval_result_to_mover_cp(r), lookup_visits(pre[idx].ch)
                    };
                }
            });
        }
        for (auto& th : ths) th.join();
    }

    filter_episode_cycles(out);
    std::sort(out.begin(), out.end(), [](const GreedyCandidateMove& a, const GreedyCandidateMove& b2) {
        return a.mover_cp > b2.mover_cp;
    });
    return out;
}

// ============================================================================
// Single Stochastic Self-Play Rollout (1 of 50 games from a line position)
// ============================================================================
double run_single_selfplay_game(ExternalUsiEngine& eng,
                                const std::vector<Move>& start_history,
                                const GenConfig& cfg,
                                uint64_t seed) {
    const auto game_t0 = std::chrono::steady_clock::now();
    std::mt19937_64 rng(seed);

    eng.send_usinewgame();
    std::vector<Move> hist = start_history;
    Board b = replay_from_startpos(hist);

    int last_black_cp = 0;

    for (int step = 0; step < cfg.max_rollout_plies; ++step) {
        const RepetitionResult rep = b.repetition_result();
        if (rep == RepetitionResult::DRAW) return 0.5;
        if (rep == RepetitionResult::SIDE_TO_MOVE_WINS) {
            return (b.side_to_move() == BLACK) ? 1.0 : 0.0;
        }
        if (rep == RepetitionResult::SIDE_TO_MOVE_LOSES) {
            return (b.side_to_move() == BLACK) ? 0.0 : 1.0;
        }

        MoveList legal;
        generate_legal_moves(b, legal);
        if (legal.empty()) {
            return (b.side_to_move() == BLACK) ? 0.0 : 1.0;
        }

        const bool has_time_cap = (cfg.game_limit_ms > 0);
        const int elapsed_game_ms = static_cast<int>(
            std::chrono::duration_cast<std::chrono::milliseconds>(
                std::chrono::steady_clock::now() - game_t0).count());
        const int remaining_ms = has_time_cap ? (cfg.game_limit_ms - elapsed_game_ms) : 600000;
        if (has_time_cap && remaining_ms <= 25) {
            return cp_to_black_winrate(last_black_cp);
        }

        Move chosen = MOVE_NONE;
        const Color stm = b.side_to_move();

        // Diversify first 3 rollout plies among near-best moves so 50 games explore distinct paths
        if (step < 3 && legal.size() > 1 && (!has_time_cap || remaining_ms > 300)) {
            const uint64_t probe_nodes = std::max<uint64_t>(180ULL, cfg.rollout_nodes / 4ULL);
            std::ostringstream root_go;
            root_go << "go nodes " << probe_nodes;
            const int probe_wd = has_time_cap
                ? std::max(30, std::min(remaining_ms / 2, watchdog_ms_for_nodes(probe_nodes)))
                : watchdog_ms_for_nodes(probe_nodes);
            const UsiEvalResult root_r = eng.run_search(build_position_cmd(hist), root_go.str(), {}, probe_wd);

            if (root_r.is_declare_win) return (stm == BLACK) ? 1.0 : 0.0;
            if (!root_r.ok || root_r.is_resign) return (stm == BLACK) ? 0.0 : 1.0;

            std::vector<Move> cands;
            if (root_r.best_move != MOVE_NONE && is_move_legal(b, root_r.best_move, b.in_check())) {
                cands.push_back(root_r.best_move);
            }

            struct JitteredMove {
                Move m;
                int  score;
            };
            std::vector<JitteredMove> others;
            others.reserve(static_cast<size_t>(legal.size()));
            for (int i = 0; i < legal.size(); ++i) {
                if (legal[i] != root_r.best_move) {
                    const int h_prio = move_opening_heuristic_priority(b, legal[i])
                                     + static_cast<int>(rng() % 400ULL);
                    others.push_back({legal[i], h_prio});
                }
            }
            std::sort(others.begin(), others.end(), [](const JitteredMove& a, const JitteredMove& b2) {
                return a.score > b2.score;
            });
            for (const auto& om : others) {
                if (cands.size() >= 4) break;
                cands.push_back(om.m);
            }

            const size_t sample_k = cands.size();
            std::vector<double> scores(sample_k, 0.0);
            double best_s = -1e18;
            for (size_t k = 0; k < sample_k; ++k) {
                if (has_time_cap) {
                    const int now_elapsed = static_cast<int>(
                        std::chrono::duration_cast<std::chrono::milliseconds>(
                            std::chrono::steady_clock::now() - game_t0).count());
                    const int rem_k = cfg.game_limit_ms - now_elapsed;
                    if (rem_k <= 40 && k > 0) {
                        scores[k] = best_s - 1000.0;
                        continue;
                    }
                }
                hist.push_back(cands[k]);
                const UsiEvalResult r = eng.run_search(
                    build_position_cmd(hist), root_go.str(), {}, probe_wd);
                hist.pop_back();

                const double mover_cp = static_cast<double>(eval_result_to_mover_cp(r));
                scores[k] = mover_cp;
                if (mover_cp > best_s) best_s = mover_cp;
            }

            std::vector<double> weights(sample_k, 0.0);
            for (size_t k = 0; k < sample_k; ++k) {
                const double drop = best_s - scores[k];
                weights[k] = (drop <= 45.0 || k == 0)
                    ? std::exp(std::max(-20.0, -drop / 20.0))
                    : 0.0;
            }
            std::discrete_distribution<size_t> dist(weights.begin(), weights.end());
            const size_t pick = dist(rng);
            chosen = cands[pick];
            last_black_cp = (stm == BLACK) ? static_cast<int>(scores[pick])
                                           : -static_cast<int>(scores[pick]);
        } else {
            uint64_t move_nodes = cfg.rollout_nodes;
            if (has_time_cap && remaining_ms < 800) {
                move_nodes = std::min<uint64_t>(move_nodes, 250ULL);
            } else {
                const uint64_t jitter = (cfg.rollout_nodes / 5ULL) + 1ULL;
                move_nodes = (cfg.rollout_nodes * 9ULL / 10ULL) + (rng() % jitter);
            }
            std::ostringstream go_oss;
            go_oss << "go nodes " << move_nodes;
            const int step_timeout_ms = has_time_cap
                ? std::max(25, std::min(remaining_ms - 5, watchdog_ms_for_nodes(move_nodes)))
                : watchdog_ms_for_nodes(move_nodes);

            const UsiEvalResult r = eng.run_search(build_position_cmd(hist), go_oss.str(), {}, step_timeout_ms);
            if (r.is_declare_win) return (stm == BLACK) ? 1.0 : 0.0;
            if (!r.ok || r.is_resign || r.best_move == MOVE_NONE || !is_move_legal(b, r.best_move, b.in_check())) {
                return (stm == BLACK) ? 0.0 : 1.0;
            }
            chosen = r.best_move;
            last_black_cp = (stm == BLACK) ? r.score_stm_cp : -r.score_stm_cp;

            if (step >= 8 && std::abs(last_black_cp) >= 2200) {
                return (last_black_cp > 0) ? 1.0 : 0.0;
            }
        }

        hist.push_back(chosen);
        b.do_move(chosen);
    }

    return cp_to_black_winrate(last_black_cp);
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
    const BookMinimaxResult root_mm = book.search_minimax(root, 32);
    if (root_mm.in_book && root_mm.best_move != MOVE_NONE) {
        std::cout << "  [Sente Root Minimax Best] " << move_to_usi(root_mm.best_move)
                  << " (black_wr=" << std::fixed << std::setprecision(1) << (root_mm.black_winrate * 100.0)
                  << "%, score_cp=" << root_mm.score_cp_stm
                  << ", pv_len=" << root_mm.reached_depth << " ply:";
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
        const BookMinimaxResult gr = book.search_minimax(b, 32);
        if (gr.in_book && gr.best_move != MOVE_NONE) {
            ++gote_covered;
            std::cout << "    vs B:" << m_usi << " -> W:" << move_to_usi(gr.best_move)
                      << " (gote_wr=" << std::fixed << std::setprecision(1) << (gr.stm_winrate * 100.0)
                      << "%, black_wr=" << (gr.black_winrate * 100.0)
                      << "%, pv_len=" << gr.reached_depth << " ply)\n";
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
        << "  --book <path>           Output winrate book DB file (default: winrate_book.db)\n"
        << "  --reset                 Start fresh from scratch (overwrite any existing winrate_book.db)\n"
        << "  --global-lines <L>      Number of global greedy self-play games to generate (alias: --lines, default: 20)\n"
        << "  --target-nodes <N>      Keep running greedy lines until DB reaches N total positions (0 = use --lines)\n"
        << "  --max-ply <N>           Max plies from startpos recorded per global greedy game (default: 50)\n"
        << "  --global-nodes <N>      Per-move node budget in global 1-game self-play (alias: --greedy-nodes, default: 15000)\n"
        << "  --local-games <N>       Local self-play games per position along the line (alias: --games, default: 50)\n"
        << "  --local-nodes <N>       Per-move node budget in local 50-game self-play (alias: --rollout-nodes, default: 1200)\n"
        << "  --game-limit-ms <ms>    Optional wall-clock cap per local game in ms (default: 0 = pure node limit)\n"
        << "  --diversity-cp <cp>     Max eval drop (cp) allowed for opening move diversity (default: 35; 0 = pure best)\n"
        << "  --midgame-margin <cp>   Max eval drop (cp) allowed after --opening-plies (default: 20)\n"
        << "  --opening-plies <N>     Ply threshold for --diversity-cp vs --midgame-margin (default: 20)\n"
        << "  --candidates <K>        Max candidate moves evaluated per greedy ply (default: 5)\n"
        << "  --novelty-cp <cp>       Exploration bonus in cp for unvisited branches within margin (default: 24)\n"
        << "  --temp-cp <cp>          Softmax temperature in cp among near-best moves (default: 12)\n"
        << "  --threshold <cp>        Optional early decisive cutoff cp -> 1.0 / 0.0 (default: 0 = disabled)\n"
        << "  --re-eval               Re-run 50 self-play games and merge average even on hashes already in DB\n"
        << "  --workers <W>           Parallel child engine processes (default: CPU cores)\n"
        << "  --threads <T>           Threads per worker process (default: 1)\n"
        << "  --hash-mb <MB>          USI_Hash / Hash MB per worker process (default: 64)\n"
        << "  --seed <S>              RNG seed for greedy move diversity (default: 0 = random seed)\n"
        << "  --eval-dir <dir>        Optional EvalDir override passed to child engine\n"
        << "  --eval-file <path>      Optional EvalFile override passed to child engine\n"
        << "  --stats                 Print minimax coverage & hit diagnostics of --book and exit\n";
}

} // namespace

int main(int argc, char** argv) {
    Zobrist::init();
    GenConfig cfg;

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
        else if (arg == "--global-nodes" || arg == "--greedy-nodes" || arg == "--branch-nodes" || arg == "--eval-nodes") {
            cfg.greedy_nodes = std::max<uint64_t>(100ULL, std::stoull(next_str()));
        } else if (arg == "--local-games" || arg == "--games")      cfg.selfplay_games = std::max(1, std::stoi(next_str()));
        else if (arg == "--local-nodes" || arg == "--rollout-nodes" || arg == "--game-nodes") cfg.rollout_nodes = std::max<uint64_t>(50ULL, std::stoull(next_str()));
        else if (arg == "--game-limit-ms")                          cfg.game_limit_ms = std::max(0, std::stoi(next_str()));
        else if (arg == "--diversity-cp")                           cfg.opening_margin_cp = std::max(0, std::stoi(next_str()));
        else if (arg == "--midgame-margin")                         cfg.midgame_margin_cp = std::max(0, std::stoi(next_str()));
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
        else if (arg == "--stats")                                  cfg.stats_only = true;
        else {
            std::cerr << "[WinrateBookGen] Unknown option: " << arg << "\n";
            print_usage(argv[0]);
            return 1;
        }
    }

    if (cfg.opening_margin_cp == 0) {
        cfg.midgame_margin_cp = 0;
    }

    if (cfg.stats_only) {
        WinrateBook existing;
        std::string err;
        if (!existing.load(cfg.book_path, &err)) {
            std::cerr << "[WinrateBookGen] Failed to load '" << cfg.book_path << "': " << err << "\n";
            return 1;
        }
        print_book_diagnostics(existing, "Current Book Diagnostics (" + cfg.book_path + ")");
        return 0;
    }

    if (cfg.workers <= 0) {
        const unsigned hw = std::thread::hardware_concurrency();
        cfg.workers = std::clamp(static_cast<int>(hw > 0 ? hw : 4), 1, 32);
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
            std::cerr << "[WinrateBookGen] ERROR initializing '" << cfg.book_path << "': " << save_err << "\n";
            return 1;
        }
        std::cout << "[WinrateBookGen] Initialized new empty book DB: " << cfg.book_path << "\n";
    } else if (file_exists_nonempty_path(cfg.book_path)) {
        std::string err;
        if (book.load(cfg.book_path, &err)) {
            for (const auto& kv : book.entries()) {
                visit_counts[kv.first] = 1u;
            }
            print_book_diagnostics(book, "Loaded Existing Book (" + cfg.book_path + ")");
        }
    } else {
        std::string save_err;
        book.save_atomic(cfg.book_path, &save_err);
    }

    // Spawn persistent USI worker pool sequentially (safe for Suisho 5 / YaneuraOu `EvalShare`)
    std::vector<std::unique_ptr<ExternalUsiEngine>> pool;
    pool.reserve(static_cast<size_t>(cfg.workers));
    for (int w = 0; w < cfg.workers; ++w) {
        auto eng = std::make_unique<ExternalUsiEngine>();
        std::string err;
        if (!eng->start(cfg.engine_path, {}, &err, /*defer_isready=*/true)) {
            std::cerr << "[WinrateBookGen] ERROR starting engine '" << cfg.engine_path
                      << "': " << err << "\n";
            return 1;
        }
        eng->configure_own_book(false);
        eng->configure_zero_overhead_local_pipe();
        eng->configure_threads(cfg.threads_per_worker);
        eng->configure_hash_mb(cfg.hash_mb_per_worker);
        eng->configure_node_limit(0);
        if (!cfg.eval_dir.empty())  eng->set_option_if_supported("EvalDir", cfg.eval_dir);
        if (!cfg.eval_file.empty()) eng->set_option_if_supported("EvalFile", cfg.eval_file);

        if (!eng->ensure_ready()) {
            std::cerr << "[WinrateBookGen] ERROR: Engine '" << eng->exe_path()
                      << "' failed 'isready' (check eval/nn.bin placement).\n";
            return 1;
        }
        pool.push_back(std::move(eng));
    }

    const std::string id_label = pool[0]->engine_id_name().empty()
        ? pool[0]->exe_path()
        : (pool[0]->engine_id_name() + " [" + pool[0]->exe_path() + "]");

    std::cout << "[WinrateBookGen] Started " << cfg.workers << " worker(s): " << id_label << "\n"
              << "[WinrateBookGen] Mode: Diverse Greedy Self-Play (1 game -> 50 self-play rollouts per ply)\n"
              << "  lines=" << (cfg.target_total_nodes > 0 ? "until_target" : std::to_string(cfg.num_lines))
              << (cfg.target_total_nodes > 0 ? (" (target_nodes=" + std::to_string(cfg.target_total_nodes) + ")") : "")
              << ", max_ply=" << cfg.max_ply
              << ", global_nodes=" << cfg.greedy_nodes
              << ", diversity_cp=" << cfg.opening_margin_cp << "/" << cfg.midgame_margin_cp
              << ", local_games=" << cfg.selfplay_games
              << ", local_nodes=" << cfg.rollout_nodes << "\n";
    std::cout.flush();

    GreedyDiversityConfig div_cfg;
    div_cfg.max_candidates    = cfg.diversity_candidates;
    div_cfg.opening_margin_cp = cfg.opening_margin_cp;
    div_cfg.midgame_margin_cp = cfg.midgame_margin_cp;
    div_cfg.opening_plies     = cfg.opening_plies;
    div_cfg.novelty_bonus_cp  = cfg.novelty_bonus_cp;
    div_cfg.softmax_temp_cp   = cfg.softmax_temp_cp;

    struct LinePosition {
        int               ply              = 0;
        uint64_t          hash             = 0;
        Move              move_played      = MOVE_NONE; // MOVE_NONE at ply 0 (startpos)
        std::vector<Move> history{};
        bool              terminal_decided = false;
        double            terminal_bwr     = 0.5;
    };

    size_t total_evaluated_positions = 0;
    size_t total_rollout_games       = 0;

    for (int line_no = 1; ; ++line_no) {
        if (cfg.target_total_nodes > 0) {
            if (book.size() >= static_cast<size_t>(cfg.target_total_nodes)) break;
        } else {
            if (line_no > cfg.num_lines) break;
        }

        const auto line_t0 = std::chrono::steady_clock::now();
        for (auto& w : pool) w->send_usinewgame();

        // ====================================================================
        // Step 1: Play 1 Greedy Self-Play Game with Near-Optimal Move Diversity
        // ====================================================================
        Board b;
        b.set_startpos();
        std::vector<Move> hist;
        std::unordered_set<uint64_t> episode_seen;
        episode_seen.insert(b.hash());
        visit_counts[b.hash()] += 1u;

        std::vector<LinePosition> seq;
        seq.reserve(static_cast<size_t>(cfg.max_ply + 1));
        seq.push_back(LinePosition{0, b.hash(), MOVE_NONE, {}, false, 0.5});

        for (int ply = 0; ply < cfg.max_ply; ++ply) {
            const RepetitionResult rep = b.repetition_result();
            if (rep == RepetitionResult::DRAW) {
                seq.back().terminal_decided = true;
                seq.back().terminal_bwr     = 0.5;
                break;
            }
            if (rep == RepetitionResult::SIDE_TO_MOVE_WINS) {
                seq.back().terminal_decided = true;
                seq.back().terminal_bwr     = (b.side_to_move() == BLACK) ? 1.0 : 0.0;
                break;
            }
            if (rep == RepetitionResult::SIDE_TO_MOVE_LOSES) {
                seq.back().terminal_decided = true;
                seq.back().terminal_bwr     = (b.side_to_move() == BLACK) ? 0.0 : 1.0;
                break;
            }

            MoveList legal;
            generate_legal_moves(b, legal);
            if (legal.empty()) {
                seq.back().terminal_decided = true;
                seq.back().terminal_bwr     = (b.side_to_move() == BLACK) ? 0.0 : 1.0;
                break;
            }

            bool is_decl_win = false;
            bool is_resign   = false;
            const std::vector<GreedyCandidateMove> cands = evaluate_greedy_candidates(
                pool, hist, ply, cfg, visit_counts, episode_seen, is_decl_win, is_resign);

            if (is_decl_win) {
                seq.back().terminal_decided = true;
                seq.back().terminal_bwr     = (b.side_to_move() == BLACK) ? 1.0 : 0.0;
                break;
            }
            if (is_resign || cands.empty()) {
                seq.back().terminal_decided = true;
                seq.back().terminal_bwr     = (b.side_to_move() == BLACK) ? 0.0 : 1.0;
                break;
            }

            const uint64_t step_seed = cfg.rng_seed
                ^ (static_cast<uint64_t>(line_no) * 0x9E3779B97F4A7C15ULL)
                ^ (static_cast<uint64_t>(ply + 1) * 0xBF58476D1CE4E5B9ULL)
                ^ b.hash();

            const Move chosen = select_diverse_greedy_move(cands, ply, div_cfg, step_seed);
            if (chosen == MOVE_NONE || !is_move_legal(b, chosen, b.in_check())) break;

            int chosen_mover_cp = cands.front().mover_cp;
            for (const auto& cm : cands) {
                if (cm.move == chosen) { chosen_mover_cp = cm.mover_cp; break; }
            }
            const int black_cp_est = (b.side_to_move() == BLACK) ? chosen_mover_cp : -chosen_mover_cp;

            b.do_move(chosen);
            hist.push_back(chosen);
            const uint64_t next_h = b.hash();
            episode_seen.insert(next_h);
            visit_counts[next_h] += 1u;

            bool prune_here = false;
            double prune_bwr = 0.5;
            if (cfg.eval_threshold_cp > 0 && std::abs(black_cp_est) >= cfg.eval_threshold_cp) {
                prune_here = true;
                prune_bwr  = (black_cp_est > 0) ? 1.0 : 0.0;
            } else if (std::abs(black_cp_est) >= 2500) {
                prune_here = true;
                prune_bwr  = (black_cp_est > 0) ? 1.0 : 0.0;
            }

            seq.push_back(LinePosition{ply + 1, next_h, chosen, hist, prune_here, prune_bwr});
            if (prune_here) break;
        }

        const int greedy_ms = static_cast<int>(
            std::chrono::duration_cast<std::chrono::milliseconds>(
                std::chrono::steady_clock::now() - line_t0).count());

        std::cout << "\n[Line " << line_no << "] Greedy self-play sequence ("
                  << (seq.size() > 0 ? seq.size() - 1 : 0) << " moves, " << greedy_ms << " ms):";
        for (size_t k = 1; k < seq.size(); ++k) {
            std::cout << ' ' << move_to_usi(seq[k].move_played);
        }
        std::cout << "\n";
        std::cout.flush();

        // ====================================================================
        // Step 2: Step Through Sequence from Startpos 1 Move at a Time,
        //         Run 50 Self-Play Games per Position, Write (hash, black_winrate)
        // ====================================================================
        size_t line_new_evals = 0;
        size_t line_skipped   = 0;

        for (size_t k = 0; k < seq.size(); ++k) {
            if (cfg.target_total_nodes > 0 &&
                book.size() >= static_cast<size_t>(cfg.target_total_nodes)) {
                break;
            }

            const LinePosition& pos = seq[k];
            const bool already_in_db = book.contains(pos.hash);
            if (already_in_db && !cfg.re_eval_existing) {
                ++line_skipped;
                continue;
            }

            const auto pos_t0 = std::chrono::steady_clock::now();
            double measured_bwr = 0.5;

            if (pos.terminal_decided) {
                measured_bwr = pos.terminal_bwr;
            } else {
                std::atomic<int> game_counter{0};
                std::mutex score_mtx;
                double total_black_pts = 0.0;

                const int use_w = std::min<int>(cfg.workers, cfg.selfplay_games);
                std::vector<std::thread> sp_threads;
                for (int w = 0; w < use_w; ++w) {
                    sp_threads.emplace_back([&, w]() {
                        ExternalUsiEngine& eng = *pool[static_cast<size_t>(w)];
                        double local_pts = 0.0;
                        while (true) {
                            const int g = game_counter.fetch_add(1);
                            if (g >= cfg.selfplay_games) break;
                            const uint64_t g_seed = cfg.rng_seed
                                ^ pos.hash
                                ^ (static_cast<uint64_t>(line_no) * 0x94D049BB133111EBULL)
                                ^ (static_cast<uint64_t>(g + 1) * 0x9E3779B97F4A7C15ULL);
                            local_pts += run_single_selfplay_game(eng, pos.history, cfg, g_seed);
                        }
                        std::lock_guard<std::mutex> lk(score_mtx);
                        total_black_pts += local_pts;
                    });
                }
                for (auto& th : sp_threads) th.join();

                measured_bwr = std::clamp(
                    total_black_pts / static_cast<double>(cfg.selfplay_games), 0.0, 1.0);
                total_rollout_games += static_cast<size_t>(cfg.selfplay_games);
            }

            const double stored_bwr = (already_in_db && cfg.re_eval_existing)
                ? book.merge_selfplay_result(pos.hash, measured_bwr, static_cast<uint32_t>(cfg.selfplay_games))
                : (book.put(pos.hash, measured_bwr, static_cast<uint32_t>(cfg.selfplay_games)), measured_bwr);

            WinrateBook::append_record(cfg.book_path, pos.hash, stored_bwr);
            ++line_new_evals;
            ++total_evaluated_positions;

            const int pos_ms = static_cast<int>(
                std::chrono::duration_cast<std::chrono::milliseconds>(
                    std::chrono::steady_clock::now() - pos_t0).count());

            const std::string mv_label = (pos.ply == 0) ? "startpos" : move_to_usi(pos.move_played);
            std::cout << "  [Line " << std::setw(2) << line_no
                      << " | Ply " << std::setw(2) << pos.ply << "/" << (seq.size() - 1) << "] "
                      << std::setw(8) << mv_label
                      << " | hash=0x" << std::hex << std::setw(16) << std::setfill('0') << pos.hash
                      << std::dec << std::setfill(' ')
                      << " | black_wr=" << std::fixed << std::setprecision(4) << stored_bwr
                      << " (" << (pos.terminal_decided ? 0 : cfg.selfplay_games) << " games, "
                      << pos_ms << " ms) [DB=" << book.size() << "]\n";
            std::cout.flush();
        }

        // Deduplicate & sort `winrate_book.db` atomically after each completed greedy line
        std::string save_err;
        if (!book.save_atomic(cfg.book_path, &save_err)) {
            std::cerr << "[WinrateBookGen] ERROR saving '" << cfg.book_path << "': " << save_err << "\n";
            return 1;
        }

        const int total_line_ms = static_cast<int>(
            std::chrono::duration_cast<std::chrono::milliseconds>(
                std::chrono::steady_clock::now() - line_t0).count());
        std::cout << "[Line " << line_no << " Saved] evaluated=" << line_new_evals
                  << ", cached_prefix_skipped=" << line_skipped
                  << ", total_DB=" << book.size()
                  << " (" << total_line_ms << " ms)\n";
        std::cout.flush();
    }

    print_book_diagnostics(book, "Completed Diverse Greedy Book (" + cfg.book_path + ")");
    std::cout << "[WinrateBookGen] Summary: total_DB=" << book.size()
              << " positions (evaluated_positions=" << total_evaluated_positions
              << ", total_selfplay_games=" << total_rollout_games << ").\n";
    return 0;
}
