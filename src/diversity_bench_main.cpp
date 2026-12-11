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
#include <utility>
#include <vector>

namespace {

enum class BudgetMode {
    PURE_MARGIN, // Isolates pure `(x, y)` diversity Elo loss at full N-node root depth parity (0.0 Elo bias at 0/0)
    BOOKGEN      // Exact total-N node split used inside `winrate_book_gen` (`MultiPV` or Path B worker split)
};

struct BenchConfig {
#if defined(_WIN32)
    std::string engine_path      = "shogi_engine.exe";
#else
    std::string engine_path      = "./shogi_engine";
#endif
    std::string base_engine_path = ""; // empty -> same as `engine_path`
    std::string eval_dir         = "";
    std::string eval_file        = "";
    std::string progress_file    = "";
    std::string sfen_out_path    = "";
    int         fv_scale         = 0;

    // Diversity parameters under test (`--diversity-cp x --midgame-margin y`)
    int         opening_margin_cp    = 35;
    int         midgame_margin_cp    = 20;
    int         opening_plies        = 20;
    int         diversity_candidates = 5;
    double      novelty_bonus_cp     = 24.0;
    double      softmax_temp_cp      = 12.0;
    std::vector<std::pair<int, int>> sweep_xy{};
    std::vector<std::pair<std::string, std::string>> custom_usi_opts{};

    // Match & search parameters
    int         num_games            = 100;
    uint64_t    nodes_per_move       = 1'000'000ULL;
    int         max_ply              = 256;
    int         adjudicate_cp        = 2000; // 0 = disabled; >0 adjudicates when both sides agree for adjudicate_plies
    int         adjudicate_plies     = 6;
    BudgetMode  budget_mode          = BudgetMode::PURE_MARGIN;
    bool        accumulate_visits    = true; // accumulate Diverse visit_counts across games like `winrate_book_gen`
    int         workers              = 0;    // 0 -> auto helper worker count for non-MultiPV candidate scoring
    int         threads_per_engine   = 1;    // 1 thread per process by default for deterministic fixed-node parity
    int         hash_mb              = 64;
    uint64_t    rng_seed             = 0;
    bool        quiet                = false;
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

int watchdog_ms_for_nodes(uint64_t nodes) {
    const uint64_t est_ms = (nodes / 2ULL) + 60000ULL;
    return static_cast<int>(std::min<uint64_t>(est_ms, 3600000ULL));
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

std::string format_signed_double(double v, int prec = 1) {
    if (!std::isfinite(v)) {
        return (v > 0.0) ? "+inf" : "-inf";
    }
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(prec);
    if (v >= 0.0) oss << "+";
    oss << v;
    return oss.str();
}

std::string format_elo_inline(const EloStats& st) {
    std::ostringstream oss;
    oss << format_signed_double(st.elo_diff, 1) << " Elo (95% CI: ["
        << format_signed_double(st.elo_ci95_lo, 1) << ", "
        << format_signed_double(st.elo_ci95_hi, 1) << "]";
    if (st.ci_lo_finite && st.ci_hi_finite) {
        oss << ", +-" << std::fixed << std::setprecision(1) << st.elo_half_span;
    }
    oss << ")";
    return oss.str();
}

bool parse_sweep_spec(const std::string& spec, std::vector<std::pair<int, int>>& out_pairs) {
    out_pairs.clear();
    std::string norm = spec;
    for (char& c : norm) {
        if (c == ';') c = ',';
    }
    std::istringstream iss(norm);
    std::string item;
    while (std::getline(iss, item, ',')) {
        size_t s = 0;
        while (s < item.size() && std::isspace(static_cast<unsigned char>(item[s]))) ++s;
        size_t e = item.size();
        while (e > s && std::isspace(static_cast<unsigned char>(item[e - 1]))) --e;
        if (e <= s) continue;
        std::string tok = item.substr(s, e - s);
        size_t sep = tok.find_first_of(":/");
        if (sep == std::string::npos) return false;
        try {
            const int x = std::max(0, std::stoi(tok.substr(0, sep)));
            const int y = std::max(0, std::stoi(tok.substr(sep + 1)));
            out_pairs.emplace_back(x, y);
        } catch (...) {
            return false;
        }
    }
    return !out_pairs.empty();
}

struct DiverseTurnChoice {
    Move     chosen_move   = MOVE_NONE;
    Move     pv1_move      = MOVE_NONE;
    int      chosen_stm_cp = 0;
    int      pv1_stm_cp    = 0;
    int      cp_drop       = 0;
    bool     is_declare_win = false;
    bool     is_resign      = false;
    bool     non_pv1        = false;
};

// Run MultiPV search on `eng` and collect `(move, mover_cp)` per MultiPV line
UsiEvalResult run_multipv_candidates(
    ExternalUsiEngine& eng,
    Board& b,
    const std::vector<Move>& hist,
    int mpv,
    uint64_t nodes,
    std::vector<std::pair<Move, int>>& out_cands) {

    out_cands.clear();
    eng.set_option_if_supported("PvInterval", "0");
    eng.set_option_if_supported("MultiPV", std::to_string(mpv));
    eng.ensure_ready();

    struct MpvSlot {
        int  depth     = -1;
        Move move      = MOVE_NONE;
        int  mover_cp  = -BOOK_MATE_EVAL;
        bool is_exact  = false;
    };
    std::unordered_map<int, MpvSlot> mpv_map;

    std::ostringstream go_oss;
    go_oss << "go nodes " << nodes;

    const UsiEvalResult root_r = eng.run_search(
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
                                        const int m = std::stoi(ms);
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
        }, watchdog_ms_for_nodes(nodes));

    eng.set_option_if_supported("MultiPV", "1");
    eng.ensure_ready();

    if (root_r.is_declare_win || !root_r.ok || root_r.is_resign) {
        return root_r;
    }

    std::unordered_set<uint32_t> seen_m;
    for (int idx = 1; idx <= mpv; ++idx) {
        auto it = mpv_map.find(idx);
        if (it == mpv_map.end() || it->second.move == MOVE_NONE) continue;
        if (!seen_m.insert(static_cast<uint32_t>(it->second.move)).second) continue;
        out_cands.push_back({it->second.move, it->second.mover_cp});
    }
    if (root_r.best_move != MOVE_NONE &&
        is_move_legal(b, root_r.best_move, b.in_check()) &&
        seen_m.insert(static_cast<uint32_t>(root_r.best_move)).second) {
        out_cands.push_back({root_r.best_move, usi_result_to_stm_cp(root_r)});
    }
    return root_r;
}

// Choose move for the Diverse (`--diversity-cp x --midgame-margin y`) player
DiverseTurnChoice choose_diverse_move(
    ExternalUsiEngine& div_main,
    std::vector<std::unique_ptr<ExternalUsiEngine>>& div_helpers,
    Board& b,
    const std::vector<Move>& hist,
    int ply,
    const BenchConfig& cfg,
    const GreedyDiversityConfig& div_cfg,
    const std::unordered_map<uint64_t, uint32_t>& visit_counts,
    const std::unordered_set<uint64_t>& episode_seen_hashes,
    uint64_t step_seed) {

    DiverseTurnChoice res{};
    MoveList legal;
    generate_legal_moves(b, legal);
    if (legal.empty()) {
        res.is_resign = true;
        return res;
    }

    const size_t total_legal = static_cast<size_t>(legal.size());
    const int margin_cp = std::max(0, (ply < div_cfg.opening_plies)
        ? div_cfg.opening_margin_cp : div_cfg.midgame_margin_cp);
    const int want_k = (margin_cp <= 0)
        ? 1
        : std::clamp(div_cfg.max_candidates + 1, 2, static_cast<int>(total_legal));

    auto lookup_visits = [&](uint64_t ch) -> uint32_t {
        const auto it = visit_counts.find(ch);
        return (it != visit_counts.end()) ? it->second : 0u;
    };

    auto pick_from_candidates = [&](std::vector<GreedyCandidateMove>& cands,
                                    Move anchor_pv1, int anchor_pv1_cp) {
        if (cands.empty()) {
            res.is_resign = true;
            return;
        }
        std::sort(cands.begin(), cands.end(), [](const GreedyCandidateMove& a, const GreedyCandidateMove& b2) {
            return a.mover_cp > b2.mover_cp;
        });
        res.pv1_move   = (anchor_pv1 != MOVE_NONE) ? anchor_pv1 : cands.front().move;
        res.pv1_stm_cp = (anchor_pv1 != MOVE_NONE) ? anchor_pv1_cp : cands.front().mover_cp;

        if (cands.size() > 1) {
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
        }

        const Move chosen = select_diverse_greedy_move(cands, ply, div_cfg, step_seed);
        if (chosen == MOVE_NONE || !is_move_legal(b, chosen, b.in_check())) {
            res.is_resign = true;
            return;
        }
        int chosen_cp = res.pv1_stm_cp;
        for (const auto& c : cands) {
            if (c.move == chosen) {
                chosen_cp = c.mover_cp;
                break;
            }
        }
        res.chosen_move   = chosen;
        res.chosen_stm_cp = chosen_cp;
        res.non_pv1       = (chosen != res.pv1_move);
        res.cp_drop       = std::max(0, res.pv1_stm_cp - chosen_cp);
    };

    // Fast path when `margin_cp <= 0` or forced 1 legal move: pure `go nodes N` on `div_main`
    // (100% identical USI command sequence and TT behavior to `base_eng`)
    if (want_k <= 1 || total_legal <= 1) {
        std::ostringstream go_oss;
        go_oss << "go nodes " << cfg.nodes_per_move;
        const UsiEvalResult root_r = div_main.run_search(
            build_position_cmd(hist), go_oss.str(), {}, watchdog_ms_for_nodes(cfg.nodes_per_move));
        if (root_r.is_declare_win) { res.is_declare_win = true; return res; }
        if (!root_r.ok || root_r.is_resign || root_r.best_move == MOVE_NONE ||
            !is_move_legal(b, root_r.best_move, b.in_check())) {
            res.is_resign = true;
            return res;
        }
        const int sc = usi_result_to_stm_cp(root_r);
        res.chosen_move   = root_r.best_move;
        res.pv1_move      = root_r.best_move;
        res.chosen_stm_cp = sc;
        res.pv1_stm_cp    = sc;
        res.non_pv1       = false;
        res.cp_drop       = 0;
        return res;
    }

    // ------------------------------------------------------------------------
    // Mode B: `--mode bookgen` (exact fixed-total-budget `N` split of `winrate_book_gen`)
    // ------------------------------------------------------------------------
    if (cfg.budget_mode == BudgetMode::BOOKGEN) {
        if (div_main.has_option("MultiPV")) {
            std::vector<std::pair<Move, int>> raw_cands;
            const UsiEvalResult root_r = run_multipv_candidates(
                div_main, b, hist, want_k, cfg.nodes_per_move, raw_cands);
            if (root_r.is_declare_win) { res.is_declare_win = true; return res; }
            if (!root_r.ok || root_r.is_resign || raw_cands.empty()) {
                res.is_resign = true;
                return res;
            }
            std::vector<GreedyCandidateMove> out;
            out.reserve(raw_cands.size());
            for (const auto& kv : raw_cands) {
                b.do_move(kv.first, false);
                const uint64_t ch = b.hash();
                b.undo_move(kv.first);
                out.push_back(GreedyCandidateMove{kv.first, ch, kv.second, lookup_visits(ch)});
            }
            pick_from_candidates(out, MOVE_NONE, 0);
            return res;
        }

        // Non-MultiPV bookgen total-N split (`1/8` root + `1/8` pre + `3/4` across `want_k` finalists)
        const uint64_t root_probe_nodes = std::max<uint64_t>(200ULL, cfg.nodes_per_move / 8ULL);
        std::ostringstream probe_go;
        probe_go << "go nodes " << root_probe_nodes;
        const UsiEvalResult root_r = div_main.run_search(
            build_position_cmd(hist), probe_go.str(), {}, watchdog_ms_for_nodes(root_probe_nodes));
        if (root_r.is_declare_win) { res.is_declare_win = true; return res; }
        if (!root_r.ok || root_r.is_resign || root_r.best_move == MOVE_NONE ||
            !is_move_legal(b, root_r.best_move, b.in_check())) {
            res.is_resign = true;
            return res;
        }

        struct PreMove { Move m; uint64_t ch; int heur; int pre_cp; };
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
        if (pre.size() > 14) pre.resize(14);

        const size_t other_cnt = (pre.size() > 1) ? (pre.size() - 1) : 1;
        const uint64_t pre_nodes = std::clamp<uint64_t>(
            (cfg.nodes_per_move / 8ULL) / static_cast<uint64_t>(other_cnt), 100ULL, 200000ULL);
        std::ostringstream pre_go;
        pre_go << "go nodes " << pre_nodes;
        const std::string pre_go_str = pre_go.str();

        {
            std::atomic<size_t> next_p{0};
            const int use_w = std::min<int>(static_cast<int>(div_helpers.size()), static_cast<int>(pre.size()));
            const int pre_wd_ms = watchdog_ms_for_nodes(pre_nodes);
            std::vector<std::thread> ths;
            for (int w = 0; w < use_w; ++w) {
                ths.emplace_back([&, w]() {
                    ExternalUsiEngine& eng = *div_helpers[static_cast<size_t>(w)];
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
        if (pre.size() > static_cast<size_t>(want_k)) pre.resize(static_cast<size_t>(want_k));

        const uint64_t spent_nodes = root_probe_nodes + pre_nodes * static_cast<uint64_t>(other_cnt);
        const uint64_t rem_budget  = (cfg.nodes_per_move > spent_nodes)
            ? (cfg.nodes_per_move - spent_nodes)
            : (cfg.nodes_per_move / 2ULL);
        const uint64_t cand_nodes  = std::max<uint64_t>(
            250ULL, rem_budget / static_cast<uint64_t>(std::max<size_t>(1, pre.size())));

        std::vector<GreedyCandidateMove> out(pre.size());
        {
            std::atomic<size_t> next_f{0};
            const int use_w = std::min<int>(static_cast<int>(div_helpers.size()), static_cast<int>(pre.size()));
            std::ostringstream cand_go;
            cand_go << "go nodes " << cand_nodes;
            const std::string full_go_str = cand_go.str();
            const int cand_wd_ms = watchdog_ms_for_nodes(cand_nodes);
            std::vector<std::thread> ths;
            for (int w = 0; w < use_w; ++w) {
                ths.emplace_back([&, w]() {
                    ExternalUsiEngine& eng = *div_helpers[static_cast<size_t>(w)];
                    std::vector<Move> ch_hist = hist;
                    while (true) {
                        const size_t idx = next_f.fetch_add(1);
                        if (idx >= pre.size()) break;
                        ch_hist.push_back(pre[idx].m);
                        const UsiEvalResult r = eng.run_search(build_position_cmd(ch_hist), full_go_str, {}, cand_wd_ms);
                        ch_hist.pop_back();
                        out[idx] = GreedyCandidateMove{
                            pre[idx].m, pre[idx].ch, child_eval_result_to_mover_cp(r), lookup_visits(pre[idx].ch)
                        };
                    }
                });
            }
            for (auto& th : ths) th.join();
        }
        pick_from_candidates(out, MOVE_NONE, 0);
        return res;
    }

    // ------------------------------------------------------------------------
    // Mode A (Default): `--mode pure-margin`
    //   1. `div_main` runs full `go nodes N` (`MultiPV=1`) identically to `base_eng`,
    //      preserving unpolluted TT/History and yielding exact N-node `(pv1_move, pv1_cp)`.
    //   2. `div_helpers` scores top candidate moves at matched depth parity to measure
    //      relative cp drop `delta_i >= 0` below `pv1_move`, so `(x=0, y=0)` has exact
    //      `0.0 Elo` bias and `(x, y)` isolates pure move-diversity Elo degradation.
    // ------------------------------------------------------------------------
    const bool use_mpv_helper = (!div_helpers.empty() && div_helpers[0]->has_option("MultiPV"));
    std::vector<std::pair<Move, int>> raw_cands;
    std::thread mpv_helper_th;
    Board helper_board = b;
    if (use_mpv_helper) {
        const uint64_t mpv_nodes = std::max<uint64_t>(
            cfg.nodes_per_move, (cfg.nodes_per_move * static_cast<uint64_t>(2 + want_k)) / 3ULL);
        mpv_helper_th = std::thread([&, mpv_nodes]() {
            run_multipv_candidates(*div_helpers[0], helper_board, hist, want_k, mpv_nodes, raw_cands);
        });
    }

    std::ostringstream main_go;
    main_go << "go nodes " << cfg.nodes_per_move;
    const UsiEvalResult main_r = div_main.run_search(
        build_position_cmd(hist), main_go.str(), {}, watchdog_ms_for_nodes(cfg.nodes_per_move));
    if (mpv_helper_th.joinable()) {
        mpv_helper_th.join();
    }
    if (main_r.is_declare_win) { res.is_declare_win = true; return res; }
    if (!main_r.ok || main_r.is_resign || main_r.best_move == MOVE_NONE ||
        !is_move_legal(b, main_r.best_move, b.in_check())) {
        res.is_resign = true;
        return res;
    }

    const Move pv1_move = main_r.best_move;
    const int  pv1_cp   = usi_result_to_stm_cp(main_r);
    b.do_move(pv1_move, false);
    const uint64_t pv1_ch = b.hash();
    b.undo_move(pv1_move);

    // MultiPV helper path (TsuyouraOu mini / Suisho 5 / YaneuraOu external .exe)
    if (use_mpv_helper) {

        int ref_best_cp = pv1_cp;
        if (!raw_cands.empty()) {
            ref_best_cp = raw_cands.front().second;
            for (const auto& kv : raw_cands) {
                if (kv.first == pv1_move) {
                    ref_best_cp = kv.second;
                    break;
                }
            }
        }

        std::vector<GreedyCandidateMove> out;
        out.push_back(GreedyCandidateMove{pv1_move, pv1_ch, pv1_cp, lookup_visits(pv1_ch)});
        for (const auto& kv : raw_cands) {
            if (kv.first == pv1_move) continue;
            const int drop = std::max(0, ref_best_cp - kv.second);
            b.do_move(kv.first, false);
            const uint64_t ch = b.hash();
            b.undo_move(kv.first);
            out.push_back(GreedyCandidateMove{kv.first, ch, pv1_cp - drop, lookup_visits(ch)});
        }
        pick_from_candidates(out, pv1_move, pv1_cp);
        return res;
    }

    // Universal USI helper path (`shogi_engine.exe` & any non-MultiPV engine):
    //   1) Fast parallel pre-screen of top 14 moves
    //   2) Matched 1-ply parity evaluation (`N / 2` nodes per candidate) of `pv1_move` + top `K` runner-ups
    struct PreMove { Move m; uint64_t ch; int heur; int pre_cp; };
    std::vector<PreMove> pre;
    pre.reserve(total_legal);
    for (int i = 0; i < legal.size(); ++i) {
        const Move m = legal[i];
        const int hp = (m == pv1_move) ? 1000000 : move_opening_heuristic_priority(b, m);
        b.do_move(m, false);
        const uint64_t ch = b.hash();
        b.undo_move(m);
        pre.push_back(PreMove{m, ch, hp, -BOOK_MATE_EVAL});
    }
    std::sort(pre.begin(), pre.end(), [](const PreMove& a, const PreMove& b2) {
        return a.heur > b2.heur;
    });
    if (pre.size() > 14) pre.resize(14);

    const uint64_t pre_nodes = std::clamp<uint64_t>(cfg.nodes_per_move / 24ULL, 150ULL, 100000ULL);
    std::ostringstream pre_go;
    pre_go << "go nodes " << pre_nodes;
    const std::string pre_go_str = pre_go.str();

    {
        std::atomic<size_t> next_p{0};
        const int use_w = std::min<int>(static_cast<int>(div_helpers.size()), static_cast<int>(pre.size()));
        const int pre_wd_ms = watchdog_ms_for_nodes(pre_nodes);
        std::vector<std::thread> ths;
        for (int w = 0; w < use_w; ++w) {
            ths.emplace_back([&, w]() {
                ExternalUsiEngine& eng = *div_helpers[static_cast<size_t>(w)];
                std::vector<Move> ch_hist = hist;
                while (true) {
                    const size_t idx = next_p.fetch_add(1);
                    if (idx >= pre.size()) break;
                    if (pre[idx].m == pv1_move) {
                        pre[idx].pre_cp = pv1_cp;
                        continue;
                    }
                    ch_hist.push_back(pre[idx].m);
                    const UsiEvalResult r = eng.run_search(build_position_cmd(ch_hist), pre_go_str, {}, pre_wd_ms);
                    ch_hist.pop_back();
                    pre[idx].pre_cp = child_eval_result_to_mover_cp(r);
                }
            });
        }
        for (auto& th : ths) th.join();
    }

    std::sort(pre.begin(), pre.end(), [&](const PreMove& a, const PreMove& b2) {
        if ((a.m == pv1_move) != (b2.m == pv1_move)) return a.m == pv1_move;
        return a.pre_cp > b2.pre_cp;
    });
    if (pre.size() > static_cast<size_t>(want_k)) pre.resize(static_cast<size_t>(want_k));

    const uint64_t parity_nodes = std::max<uint64_t>(200ULL, cfg.nodes_per_move / 2ULL);
    std::vector<int> parity_scores(pre.size(), -BOOK_MATE_EVAL);
    {
        std::atomic<size_t> next_f{0};
        const int use_w = std::min<int>(static_cast<int>(div_helpers.size()), static_cast<int>(pre.size()));
        std::ostringstream cand_go;
        cand_go << "go nodes " << parity_nodes;
        const std::string full_go_str = cand_go.str();
        const int cand_wd_ms = watchdog_ms_for_nodes(parity_nodes);
        std::vector<std::thread> ths;
        for (int w = 0; w < use_w; ++w) {
            ths.emplace_back([&, w]() {
                ExternalUsiEngine& eng = *div_helpers[static_cast<size_t>(w)];
                std::vector<Move> ch_hist = hist;
                while (true) {
                    const size_t idx = next_f.fetch_add(1);
                    if (idx >= pre.size()) break;
                    ch_hist.push_back(pre[idx].m);
                    const UsiEvalResult r = eng.run_search(build_position_cmd(ch_hist), full_go_str, {}, cand_wd_ms);
                    ch_hist.pop_back();
                    parity_scores[idx] = child_eval_result_to_mover_cp(r);
                }
            });
        }
        for (auto& th : ths) th.join();
    }

    const int pv1_1ply_cp = parity_scores.front(); // `pre[0].m == pv1_move` guaranteed by sort
    std::vector<GreedyCandidateMove> out;
    out.reserve(pre.size());
    out.push_back(GreedyCandidateMove{pv1_move, pv1_ch, pv1_cp, lookup_visits(pv1_ch)});
    for (size_t i = 1; i < pre.size(); ++i) {
        const int drop = std::max(0, pv1_1ply_cp - parity_scores[i]);
        out.push_back(GreedyCandidateMove{
            pre[i].m, pre[i].ch, pv1_cp - drop, lookup_visits(pre[i].ch)
        });
    }
    pick_from_candidates(out, pv1_move, pv1_cp);
    return res;
}

struct SweepRowSummary {
    int      x_cp              = 0;
    int      y_cp              = 0;
    EloStats elo{};
    int      sente_w = 0, sente_d = 0, sente_l = 0;
    int      gote_w  = 0, gote_d  = 0, gote_l  = 0;
    uint64_t open_turns        = 0;
    uint64_t open_non_pv1      = 0;
    uint64_t open_cp_drop_sum  = 0;
    uint64_t mid_turns         = 0;
    uint64_t mid_non_pv1       = 0;
    uint64_t mid_cp_drop_sum   = 0;
    uint64_t total_plies       = 0;
    double   elapsed_sec       = 0.0;
};

void print_usage(const char* prog) {
    std::cout
        << "Usage: " << prog << " [options]\n"
        << "Measures Elo difference, winrate, and 95% confidence interval of diverse greedy\n"
        << "move selection (--diversity-cp X --midgame-margin Y) vs the pure base engine (0/0).\n\n"
        << "Options:\n"
        << "  --engine <path>          Path to USI Shogi AI executable (default: shogi_engine.exe)\n"
        << "  --base-engine <path>     Optional separate base USI executable (default: same as --engine)\n"
        << "  --diversity-cp <X>       Opening diversity eval margin cp (alias: -x, default: 35)\n"
        << "  --midgame-margin <Y>     Midgame diversity eval margin cp (alias: -y, default: 20)\n"
        << "  --opening-plies <N>      Ply boundary switching from X to Y (default: 20)\n"
        << "  --candidates <K>         Max top candidates considered per ply (default: 5)\n"
        << "  --novelty-cp <cp>        Exploration bonus cp for unvisited hashes (default: 24)\n"
        << "  --temp-cp <cp>           Softmax temperature cp among eligible moves (default: 12)\n"
        << "  --sweep <x1:y1,x2:y2>    Benchmark multiple (X,Y) pairs in one run (e.g. 35:20,15:5,20:0)\n"
        << "  --games <G>              Number of alternating Sente/Gote games per (X,Y) pair (default: 100)\n"
        << "  --nodes <N>              Search nodes per move for base & diverse anchor (default: 1000000)\n"
        << "  --max-ply <P>            Max plies per game before draw adjudication (default: 256)\n"
        << "  --adjudicate-cp <cp>     Win/loss adjudication threshold cp when both engines agree (default: 2000; 0=off)\n"
        << "  --adjudicate-plies <M>   Consecutive plies required for eval adjudication (default: 6)\n"
        << "  --mode <pure-margin|bookgen>\n"
        << "                           pure-margin (default): full N-node root parity (0.0 Elo bias at 0/0)\n"
        << "                           bookgen: exact total-N node split used inside winrate_book_gen\n"
        << "  --stateless-visits       Do not accumulate visit_counts across games (default: accumulate like book_gen)\n"
        << "  --workers <W>            Parallel candidate worker processes for non-MultiPV engines (default: auto)\n"
        << "  --threads <T>            Threads per engine process (default: 1)\n"
        << "  --hash-mb <MB>           USI_Hash / Hash MB per engine process (default: 64)\n"
        << "  --seed <S>               RNG seed (default: 0 = random hardware/clock seed)\n"
        << "  --eval-dir <dir>         Optional EvalDir override passed to child engines\n"
        << "  --eval-file <path>       Optional EvalFile override passed to child engines\n"
        << "  --progress-file <path>   Optional ProgressFile override passed to child engines\n"
        << "  --fv-scale <N>           Optional FV_SCALE override passed to child engines\n"
        << "  --option <Name=Value>    Forward arbitrary USI option to child engines (repeatable)\n"
        << "  --sfen-out <path>        Append completed game USI records (`startpos moves ...`) to file\n"
        << "  --quiet                  Print only summary blocks instead of per-game progress lines\n";
}

void print_detailed_summary(const SweepRowSummary& s, const BenchConfig& cfg) {
    const double open_rate = (s.open_turns > 0)
        ? (100.0 * static_cast<double>(s.open_non_pv1) / static_cast<double>(s.open_turns)) : 0.0;
    const double open_drop = (s.open_turns > 0)
        ? (static_cast<double>(s.open_cp_drop_sum) / static_cast<double>(s.open_turns)) : 0.0;
    const double mid_rate  = (s.mid_turns > 0)
        ? (100.0 * static_cast<double>(s.mid_non_pv1) / static_cast<double>(s.mid_turns)) : 0.0;
    const double mid_drop  = (s.mid_turns > 0)
        ? (static_cast<double>(s.mid_cp_drop_sum) / static_cast<double>(s.mid_turns)) : 0.0;
    const double avg_plies = (s.elo.games > 0)
        ? (static_cast<double>(s.total_plies) / static_cast<double>(s.elo.games)) : 0.0;

    std::cout << "\n========================================================================\n"
              << "[DiversityBench Result] --diversity-cp " << s.x_cp
              << " --midgame-margin " << s.y_cp
              << " (opening_plies=" << cfg.opening_plies
              << ", nodes/move=" << cfg.nodes_per_move << ")\n"
              << "------------------------------------------------------------------------\n"
              << "  Games Played         : " << s.elo.games << " ("
              << s.elo.wins << "W - " << s.elo.draws << "D - " << s.elo.losses << "L)\n"
              << "    As Sente (Black)   : " << s.sente_w << "W - " << s.sente_d << "D - " << s.sente_l << "L\n"
              << "    As Gote  (White)   : " << s.gote_w  << "W - " << s.gote_d  << "D - " << s.gote_l  << "L\n"
              << std::fixed << std::setprecision(2)
              << "  Winrate (Mean Score) : " << (s.elo.winrate * 100.0) << "% (95% CI: ["
              << (s.elo.wr_ci95_lo * 100.0) << "%, " << (s.elo.wr_ci95_hi * 100.0) << "%])\n"
              << "  Elo vs Base Engine   : " << format_elo_inline(s.elo) << "\n"
              << std::fixed << std::setprecision(1)
              << "  Base Superiority LOS : " << (s.elo.los_base * 100.0)
              << "% (Diverse LOS: " << (s.elo.los_diverse * 100.0) << "%)\n"
              << "  Opening Fidelity     : non-PV1 chosen " << open_rate
              << "% (" << s.open_non_pv1 << "/" << s.open_turns
              << "), avg drop = " << std::setprecision(2) << open_drop << " cp/move\n"
              << std::setprecision(1)
              << "  Midgame Fidelity     : non-PV1 chosen " << mid_rate
              << "% (" << s.mid_non_pv1 << "/" << s.mid_turns
              << "), avg drop = " << std::setprecision(2) << mid_drop << " cp/move\n"
              << std::setprecision(1)
              << "  Avg Game Length      : " << avg_plies << " plies ("
              << s.elapsed_sec << " sec total)\n"
              << "========================================================================\n";
    std::cout.flush();
}

} // namespace

int main(int argc, char** argv) {
    Zobrist::init();
    BenchConfig cfg;

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        auto next_str = [&]() -> std::string {
            return (i + 1 < argc) ? std::string(argv[++i]) : "";
        };
        if (arg == "--help" || arg == "-h") {
            print_usage(argv[0]);
            return 0;
        } else if (arg == "--engine")                          cfg.engine_path = next_str();
        else if (arg == "--base-engine")                       cfg.base_engine_path = next_str();
        else if (arg == "--diversity-cp" || arg == "-x")       cfg.opening_margin_cp = std::max(0, std::stoi(next_str()));
        else if (arg == "--midgame-margin" || arg == "-y")     cfg.midgame_margin_cp = std::max(0, std::stoi(next_str()));
        else if (arg == "--opening-plies")                     cfg.opening_plies = std::max(0, std::stoi(next_str()));
        else if (arg == "--candidates")                        cfg.diversity_candidates = std::clamp(std::stoi(next_str()), 1, 20);
        else if (arg == "--novelty-cp")                        cfg.novelty_bonus_cp = std::max(0.0, std::stod(next_str()));
        else if (arg == "--temp-cp")                           cfg.softmax_temp_cp = std::max(0.0, std::stod(next_str()));
        else if (arg == "--sweep") {
            const std::string sp = next_str();
            if (!parse_sweep_spec(sp, cfg.sweep_xy)) {
                std::cerr << "[DiversityBench] Invalid --sweep specification: '" << sp
                          << "' (expected e.g. 35:20,15:5,20:0)\n";
                return 1;
            }
        } else if (arg == "--games" || arg == "-g")            cfg.num_games = std::max(1, std::stoi(next_str()));
        else if (arg == "--nodes" || arg == "--global-nodes")  cfg.nodes_per_move = std::max<uint64_t>(100ULL, std::stoull(next_str()));
        else if (arg == "--max-ply" || arg == "--max-plies")   cfg.max_ply = std::clamp(std::stoi(next_str()), 10, 1000);
        else if (arg == "--adjudicate-cp")                     cfg.adjudicate_cp = std::max(0, std::stoi(next_str()));
        else if (arg == "--adjudicate-plies")                  cfg.adjudicate_plies = std::clamp(std::stoi(next_str()), 2, 40);
        else if (arg == "--mode" || arg == "--budget-mode") {
            const std::string m = to_lower_ascii(next_str());
            if (m == "pure-margin" || m == "pure" || m == "matched") {
                cfg.budget_mode = BudgetMode::PURE_MARGIN;
            } else if (m == "bookgen" || m == "total") {
                cfg.budget_mode = BudgetMode::BOOKGEN;
            } else {
                std::cerr << "[DiversityBench] Unknown --mode '" << m << "' (use pure-margin or bookgen)\n";
                return 1;
            }
        } else if (arg == "--stateless-visits")                cfg.accumulate_visits = false;
        else if (arg == "--workers")                           cfg.workers = std::max(1, std::stoi(next_str()));
        else if (arg == "--threads")                           cfg.threads_per_engine = std::clamp(std::stoi(next_str()), 1, 256);
        else if (arg == "--hash-mb")                           cfg.hash_mb = std::clamp(std::stoi(next_str()), 4, 16384);
        else if (arg == "--seed")                              cfg.rng_seed = std::stoull(next_str());
        else if (arg == "--eval-dir")                          cfg.eval_dir = next_str();
        else if (arg == "--eval-file")                         cfg.eval_file = next_str();
        else if (arg == "--progress-file")                     cfg.progress_file = next_str();
        else if (arg == "--fv-scale")                          cfg.fv_scale = std::max(0, std::stoi(next_str()));
        else if (arg == "--option" || arg == "--setoption") {
            const std::string kv = next_str();
            const size_t eq = kv.find('=');
            if (eq == std::string::npos || eq == 0) {
                std::cerr << "[DiversityBench] Invalid --option '" << kv << "' (expected Name=Value)\n";
                return 1;
            }
            cfg.custom_usi_opts.emplace_back(kv.substr(0, eq), kv.substr(eq + 1));
        }
        else if (arg == "--sfen-out" || arg == "--pgn")        cfg.sfen_out_path = next_str();
        else if (arg == "--quiet")                             cfg.quiet = true;
        else {
            std::cerr << "[DiversityBench] Unknown option: " << arg << "\n";
            print_usage(argv[0]);
            return 1;
        }
    }

    if (cfg.base_engine_path.empty()) {
        cfg.base_engine_path = cfg.engine_path;
    }
    if (cfg.sweep_xy.empty()) {
        cfg.sweep_xy.emplace_back(cfg.opening_margin_cp, cfg.midgame_margin_cp);
    }

    if (cfg.rng_seed == 0) {
        const uint64_t t_ns = static_cast<uint64_t>(
            std::chrono::high_resolution_clock::now().time_since_epoch().count());
        std::random_device rd;
        cfg.rng_seed = t_ns ^ ((static_cast<uint64_t>(rd()) << 32) ^ static_cast<uint64_t>(rd()));
        if (cfg.rng_seed == 0) cfg.rng_seed = 0xD1B54A32D192ED03ULL;
    }

    bool any_nonzero_margin = false;
    for (const auto& xy : cfg.sweep_xy) {
        if (xy.first > 0 || xy.second > 0) any_nonzero_margin = true;
    }

    auto configure_engine = [&](ExternalUsiEngine& eng) -> bool {
        eng.configure_own_book(false);
        eng.configure_zero_overhead_local_pipe();
        eng.configure_threads(cfg.threads_per_engine);
        eng.configure_hash_mb(cfg.hash_mb);
        eng.configure_node_limit(0);
        if (!cfg.eval_dir.empty())      eng.set_option_if_supported("EvalDir", cfg.eval_dir);
        if (!cfg.eval_file.empty())     eng.set_option_if_supported("EvalFile", cfg.eval_file);
        if (!cfg.progress_file.empty()) eng.set_option_if_supported("ProgressFile", cfg.progress_file);
        if (cfg.fv_scale > 0)           eng.set_option_if_supported("FV_SCALE", std::to_string(cfg.fv_scale));
        for (const auto& kv : cfg.custom_usi_opts) {
            eng.set_option_if_supported(kv.first, kv.second);
        }
        return eng.ensure_ready();
    };

    ExternalUsiEngine base_eng;
    ExternalUsiEngine div_main;
    {
        std::string err;
        if (!base_eng.start(cfg.base_engine_path, {}, &err, /*defer_isready=*/true) ||
            !configure_engine(base_eng)) {
            std::cerr << "[DiversityBench] ERROR starting base engine '" << cfg.base_engine_path
                      << "': " << err << "\n";
            return 1;
        }
        if (!div_main.start(cfg.engine_path, {}, &err, /*defer_isready=*/true) ||
            !configure_engine(div_main)) {
            std::cerr << "[DiversityBench] ERROR starting diverse engine '" << cfg.engine_path
                      << "': " << err << "\n";
            return 1;
        }
    }

    const unsigned hw_raw = std::thread::hardware_concurrency();
    const int hw_threads = std::clamp(static_cast<int>(hw_raw > 0 ? hw_raw : 4), 1, 64);
    int helper_count = 0;
    if (any_nonzero_margin) {
        if (div_main.has_option("MultiPV")) {
            helper_count = (cfg.budget_mode == BudgetMode::PURE_MARGIN) ? 1 : 0;
        } else {
            const int default_w = std::clamp(std::min(hw_threads, cfg.diversity_candidates + 1), 1, 16);
            helper_count = (cfg.workers > 0) ? std::clamp(cfg.workers, 1, 32) : default_w;
        }
    }

    std::vector<std::unique_ptr<ExternalUsiEngine>> div_helpers;
    div_helpers.reserve(static_cast<size_t>(helper_count));
    for (int w = 0; w < helper_count; ++w) {
        auto h = std::make_unique<ExternalUsiEngine>();
        std::string err;
        if (!h->start(cfg.engine_path, {}, &err, /*defer_isready=*/true) ||
            !configure_engine(*h)) {
            std::cerr << "[DiversityBench] ERROR starting helper #" << (w + 1)
                      << " '" << cfg.engine_path << "': " << err << "\n";
            return 1;
        }
        div_helpers.push_back(std::move(h));
    }

    const std::string div_label = div_main.engine_id_name().empty()
        ? div_main.exe_path()
        : (div_main.engine_id_name() + " [" + div_main.exe_path() + "]");
    const std::string base_label = base_eng.engine_id_name().empty()
        ? base_eng.exe_path()
        : (base_eng.engine_id_name() + " [" + base_eng.exe_path() + "]");

    std::cout << "[DiversityBench] Diverse Engine : " << div_label
              << " (helpers=" << helper_count << ", threads=" << cfg.threads_per_engine << ")\n"
              << "[DiversityBench] Base Engine    : " << base_label
              << " (pure best move 0/0, threads=" << cfg.threads_per_engine << ")\n"
              << "[DiversityBench] Match Config   : games=" << cfg.num_games
              << ", nodes/move=" << cfg.nodes_per_move
              << ", max_ply=" << cfg.max_ply
              << ", mode=" << (cfg.budget_mode == BudgetMode::PURE_MARGIN ? "pure-margin" : "bookgen")
              << ", adjudicate=" << (cfg.adjudicate_cp > 0
                  ? (std::to_string(cfg.adjudicate_cp) + "cp x " + std::to_string(cfg.adjudicate_plies) + " plies")
                  : "off")
              << "\n";
    std::cout.flush();

    std::vector<SweepRowSummary> all_summaries;
    all_summaries.reserve(cfg.sweep_xy.size());

    for (size_t s_idx = 0; s_idx < cfg.sweep_xy.size(); ++s_idx) {
        const int x_cp = cfg.sweep_xy[s_idx].first;
        const int y_cp = cfg.sweep_xy[s_idx].second;

        GreedyDiversityConfig div_cfg;
        div_cfg.max_candidates    = cfg.diversity_candidates;
        div_cfg.opening_margin_cp = x_cp;
        div_cfg.midgame_margin_cp = y_cp;
        div_cfg.opening_plies     = cfg.opening_plies;
        div_cfg.novelty_bonus_cp  = cfg.novelty_bonus_cp;
        div_cfg.softmax_temp_cp   = cfg.softmax_temp_cp;

        SweepRowSummary sum{};
        sum.x_cp = x_cp;
        sum.y_cp = y_cp;

        std::unordered_map<uint64_t, uint32_t> visit_counts;
        const auto sweep_t0 = std::chrono::steady_clock::now();

        if (cfg.sweep_xy.size() > 1) {
            std::cout << "\n>>> Running Sweep [" << (s_idx + 1) << "/" << cfg.sweep_xy.size()
                      << "]: --diversity-cp " << x_cp << " --midgame-margin " << y_cp << " <<<\n";
            std::cout.flush();
        }

        int wins = 0, draws = 0, losses = 0;

        for (int g = 1; g <= cfg.num_games; ++g) {
            const bool div_is_black = ((g % 2) == 1); // Strict Sente/Gote alternation

            base_eng.send_usinewgame();
            base_eng.ensure_ready();
            div_main.send_usinewgame();
            div_main.ensure_ready();
            for (auto& h : div_helpers) {
                h->send_usinewgame();
                h->ensure_ready();
            }

            if (!cfg.accumulate_visits) {
                visit_counts.clear();
            }

            Board b;
            b.set_startpos();
            std::vector<Move> hist;
            std::unordered_set<uint64_t> episode_seen;
            episode_seen.insert(b.hash());
            if (div_is_black) {
                visit_counts[b.hash()] += 1u;
            }

            int outcome_for_div = 0; // +1 = Diverse win, 0 = Draw, -1 = Diverse loss
            bool decided = false;
            std::string reason = "max_ply_draw";
            int consec_black_win = 0;
            int consec_white_win = 0;

            for (int ply = 0; ply < cfg.max_ply; ++ply) {
                const Color stm = b.side_to_move();
                const bool div_turn = ((stm == BLACK) == div_is_black);

                const RepetitionResult rep = b.repetition_result();
                if (rep != RepetitionResult::NONE) {
                    decided = true;
                    if (rep == RepetitionResult::DRAW) {
                        outcome_for_div = 0;
                        reason = "sennichite";
                    } else if (rep == RepetitionResult::SIDE_TO_MOVE_WINS) {
                        outcome_for_div = div_turn ? +1 : -1;
                        reason = "perpetual_check";
                    } else {
                        outcome_for_div = div_turn ? -1 : +1;
                        reason = "perpetual_check";
                    }
                    break;
                }

                MoveList legal;
                generate_legal_moves(b, legal);
                if (legal.empty()) {
                    decided = true;
                    outcome_for_div = div_turn ? -1 : +1;
                    reason = "checkmate";
                    break;
                }

                Move chosen_move = MOVE_NONE;
                int  mover_cp    = 0;

                if (div_turn) {
                    const uint64_t step_seed = cfg.rng_seed
                        ^ (static_cast<uint64_t>(s_idx + 1) * 0x94D049BB133111EBULL)
                        ^ (static_cast<uint64_t>(g) * 0x9E3779B97F4A7C15ULL)
                        ^ (static_cast<uint64_t>(ply + 1) * 0xBF58476D1CE4E5B9ULL)
                        ^ b.hash();

                    const DiverseTurnChoice dc = choose_diverse_move(
                        div_main, div_helpers, b, hist, ply, cfg, div_cfg,
                        visit_counts, episode_seen, step_seed);

                    if (dc.is_declare_win) {
                        decided = true;
                        outcome_for_div = +1;
                        reason = "nyugyoku_win";
                        break;
                    }
                    if (dc.is_resign || dc.chosen_move == MOVE_NONE ||
                        !is_move_legal(b, dc.chosen_move, b.in_check())) {
                        decided = true;
                        outcome_for_div = -1;
                        reason = "resign";
                        break;
                    }

                    chosen_move = dc.chosen_move;
                    mover_cp    = dc.chosen_stm_cp;

                    if (ply < div_cfg.opening_plies) {
                        ++sum.open_turns;
                        if (dc.non_pv1) ++sum.open_non_pv1;
                        sum.open_cp_drop_sum += static_cast<uint64_t>(std::max(0, dc.cp_drop));
                    } else {
                        ++sum.mid_turns;
                        if (dc.non_pv1) ++sum.mid_non_pv1;
                        sum.mid_cp_drop_sum += static_cast<uint64_t>(std::max(0, dc.cp_drop));
                    }
                } else {
                    std::ostringstream go_oss;
                    go_oss << "go nodes " << cfg.nodes_per_move;
                    const UsiEvalResult br = base_eng.run_search(
                        build_position_cmd(hist), go_oss.str(), {}, watchdog_ms_for_nodes(cfg.nodes_per_move));
                    if (br.is_declare_win) {
                        decided = true;
                        outcome_for_div = -1;
                        reason = "nyugyoku_win";
                        break;
                    }
                    if (!br.ok || br.is_resign || br.best_move == MOVE_NONE ||
                        !is_move_legal(b, br.best_move, b.in_check())) {
                        decided = true;
                        outcome_for_div = +1;
                        reason = "resign";
                        break;
                    }
                    chosen_move = br.best_move;
                    mover_cp    = usi_result_to_stm_cp(br);
                }

                b.do_move(chosen_move);
                hist.push_back(chosen_move);
                const uint64_t nh = b.hash();
                episode_seen.insert(nh);
                if (div_turn) {
                    visit_counts[nh] += 1u;
                }

                if (cfg.adjudicate_cp > 0) {
                    const int black_cp = (stm == BLACK) ? mover_cp : -mover_cp;
                    if (black_cp >= cfg.adjudicate_cp) {
                        ++consec_black_win;
                        consec_white_win = 0;
                    } else if (black_cp <= -cfg.adjudicate_cp) {
                        ++consec_white_win;
                        consec_black_win = 0;
                    } else {
                        consec_black_win = 0;
                        consec_white_win = 0;
                    }

                    if (consec_black_win >= cfg.adjudicate_plies) {
                        decided = true;
                        outcome_for_div = div_is_black ? +1 : -1;
                        reason = "adjudicated";
                        break;
                    }
                    if (consec_white_win >= cfg.adjudicate_plies) {
                        decided = true;
                        outcome_for_div = div_is_black ? -1 : +1;
                        reason = "adjudicated";
                        break;
                    }
                }
            }

            if (!decided) {
                outcome_for_div = 0;
                reason = "max_ply_draw";
            }

            if (outcome_for_div > 0) {
                ++wins;
                if (div_is_black) ++sum.sente_w; else ++sum.gote_w;
            } else if (outcome_for_div < 0) {
                ++losses;
                if (div_is_black) ++sum.sente_l; else ++sum.gote_l;
            } else {
                ++draws;
                if (div_is_black) ++sum.sente_d; else ++sum.gote_d;
            }
            sum.total_plies += static_cast<uint64_t>(hist.size());

            if (!cfg.sfen_out_path.empty()) {
                std::ofstream sfen_ofs(cfg.sfen_out_path, std::ios::binary | std::ios::app);
                if (sfen_ofs.is_open()) {
                    const char* res_tag = (outcome_for_div > 0) ? "DIV_WIN"
                                        : (outcome_for_div < 0) ? "BASE_WIN" : "DRAW";
                    sfen_ofs << "# game=" << g << " x=" << x_cp << " y=" << y_cp
                             << " div_color=" << (div_is_black ? "B" : "W")
                             << " result=" << res_tag << " reason=" << reason
                             << " plies=" << hist.size() << "\nstartpos";
                    if (!hist.empty()) {
                        sfen_ofs << " moves";
                        for (Move m : hist) sfen_ofs << ' ' << move_to_usi(m);
                    }
                    sfen_ofs << "\n";
                }
            }

            const EloStats running = compute_elo_stats(wins, draws, losses);
            if (!cfg.quiet) {
                const char* res_lbl = (outcome_for_div > 0) ? "Div WIN "
                                    : (outcome_for_div < 0) ? "Base WIN" : "DRAW    ";
                std::cout << "  [Game " << std::setw(3) << g << "/" << cfg.num_games << "] "
                          << (div_is_black ? "Div(B) vs Base(W)" : "Base(B) vs Div(W)")
                          << " -> " << res_lbl
                          << " (" << std::setw(3) << hist.size() << " plies, " << reason << ")"
                          << " | " << wins << "W-" << draws << "D-" << losses << "L ("
                          << std::fixed << std::setprecision(1) << (running.winrate * 100.0) << "%, "
                          << format_elo_inline(running) << ")\n";
                std::cout.flush();
            }
        }

        sum.elo = compute_elo_stats(wins, draws, losses);
        sum.elapsed_sec = std::chrono::duration<double>(
            std::chrono::steady_clock::now() - sweep_t0).count();
        print_detailed_summary(sum, cfg);
        all_summaries.push_back(sum);
    }

    if (all_summaries.size() > 1) {
        std::cout << "\n================ [Sweep Comparison Table (Diverse vs Base)] ================\n"
                  << "  (X, Y) cp   | Games (W-D-L)   | Winrate  | Elo Diff         | 95% Elo CI\n"
                  << "--------------+-----------------+----------+------------------+-----------------\n";
        for (const auto& s : all_summaries) {
            std::ostringstream xy_s, wdl_s, ci_s;
            xy_s << "(" << s.x_cp << ", " << s.y_cp << ")";
            wdl_s << s.elo.wins << "-" << s.elo.draws << "-" << s.elo.losses;
            ci_s << "[" << format_signed_double(s.elo.elo_ci95_lo, 1) << ", "
                 << format_signed_double(s.elo.elo_ci95_hi, 1) << "]";
            std::cout << "  " << std::left << std::setw(12) << xy_s.str()
                      << "| " << std::setw(16) << wdl_s.str()
                      << "| " << std::right << std::setw(6) << std::fixed << std::setprecision(2)
                      << (s.elo.winrate * 100.0) << "%  "
                      << "| " << std::setw(11) << format_signed_double(s.elo.elo_diff, 1) << " Elo  "
                      << "| " << std::left << ci_s.str() << "\n";
        }
        std::cout << "============================================================================\n";
        std::cout.flush();
    }

    return 0;
}
