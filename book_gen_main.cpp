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
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <memory>
#include <mutex>
#include <queue>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

namespace {

constexpr double INF_COST = 1e18;

struct GenConfig {
#if defined(_WIN32)
    std::string engine_path = "shogi_engine.exe";
#else
    std::string engine_path = "./shogi_engine";
#endif
    std::string book_path             = "winrate_book.db";
    std::string eval_dir              = "";
    std::string eval_file             = "";

    // Tree shape & hit-rate controls (Dual-Repertoire Best-First Opening DAG)
    int         beam_width            = 8;      // batch parallelism / base width hint
    int         my_width              = 2;      // top 1..2 best moves kept on our own turn
    int         opp_width             = 6;      // top 6..8 realistic joseki replies covered on opponent's turn
    int         my_margin_cp          = 25;     // max eval drop (cp) on secondary own repertoire moves
    int         opp_margin_cp         = 85;     // max eval drop (cp) on covered opponent replies
    int         max_ply               = 40;     // opening max ply (avoids wasting 90% of nodes on ply 50..200)
    int         add_nodes_per_run     = 2000;   // new tree positions to build per run
    int         target_total_nodes    = 0;      // optional absolute target DB size (0 = use add_nodes_per_run * num_runs)
    int         num_runs              = 1;      // consecutive expansion runs

    // Evaluation & self-play controls
    int         eval_threshold_cp     = 600;    // +-600 cp -> 1.0 / 0.0 & prune
    int         deep_eval_ms          = 150;    // deep search time per node (0 = use deep_eval_nodes)
    uint64_t    deep_eval_nodes       = 0;      // optional fixed node cap for deep node eval
    int         selfplay_games        = 100;    // self-play games per (-600, +600) node
    int         game_limit_ms         = 10000;  // <= 10s wall-clock limit per self-play game
    uint64_t    rollout_nodes         = 1200;   // per-move node cap inside self-play rollout
    int         max_rollout_plies     = 200;    // max additional plies per self-play game
    uint64_t    branch_eval_nodes     = 2500;   // node cap to score candidate moves at parent
    int         max_children_per_node = 0;      // optional hard cap on screened moves per parent (0 = smart adaptive)
    double      eval_prior_weight     = 0.35;   // Empirical-Bayes blend with deep-eval logistic winrate
    double      off_rep_leaf_penalty  = 0.035;  // prevents shallow off-repertoire leaf noise from hijacking mainlines

    // Runtime & persistence controls
    int         workers               = 0;      // 0 -> hardware_concurrency()
    int         threads_per_worker    = 1;
    int         hash_mb_per_worker    = 32;
    bool        resume                = true;   // reuse cached winrates & parent edges
    bool        stats_only            = false;  // inspect & print coverage/hit stats of existing DB and exit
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
        const Square tsq = to_sq(m);
        const PieceType pt = type_of(b.piece_at(fsq));
        if (pt == PAWN) {
            const int file = file_of(fsq); // 0='9' .. 8='1' in internal coords or check move_to_usi
            (void)file;
            p += 450;
        } else if (pt == SILVER || pt == GOLD) {
            p += 380;
        } else if (pt == KING) {
            p += 260;
        } else if (pt == ROOK || pt == BISHOP) {
            p += 240;
        } else if (pt == LANCE || pt == KNIGHT) {
            p -= 350; // discourage early edge-lance / knight blunders during pre-screen
        }
        (void)tsq;
    }
    return p;
}

// Variance-reduced self-play rollout:
// - Uses plausible opening-ordered diversification on the first 2 plies
// - Uses smooth Ponanza-logistic expectation on time/ply cutoff instead of coarse {0, 0.5, 1} step noise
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

        const int elapsed_game_ms = static_cast<int>(
            std::chrono::duration_cast<std::chrono::milliseconds>(
                std::chrono::steady_clock::now() - game_t0).count());
        const int remaining_ms = cfg.game_limit_ms - elapsed_game_ms;
        if (remaining_ms <= 25) {
            if (last_black_cp >= cfg.eval_threshold_cp)  return 1.0;
            if (last_black_cp <= -cfg.eval_threshold_cp) return 0.0;
            return cp_to_black_winrate(last_black_cp);
        }

        Move chosen = MOVE_NONE;
        const Color stm = b.side_to_move();

        if (step < 2 && legal.size() > 1 && remaining_ms > 300) {
            const uint64_t probe_nodes = std::max<uint64_t>(150, cfg.rollout_nodes / 4);
            std::ostringstream root_go;
            root_go << "go nodes " << probe_nodes;
            const int probe_timeout = std::max(30, std::min(remaining_ms / 4, 500));
            const UsiEvalResult root_r = eng.run_search(build_position_cmd(hist), root_go.str(), {}, probe_timeout);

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
                const int now_elapsed = static_cast<int>(
                    std::chrono::duration_cast<std::chrono::milliseconds>(
                        std::chrono::steady_clock::now() - game_t0).count());
                const int rem_k = cfg.game_limit_ms - now_elapsed;
                if (rem_k <= 40 && k > 0) {
                    scores[k] = best_s - 1000.0;
                    continue;
                }
                hist.push_back(cands[k]);
                const UsiEvalResult r = eng.run_search(
                    build_position_cmd(hist), root_go.str(), {}, std::max(25, std::min(rem_k - 10, 400)));
                hist.pop_back();

                double mover_cp = 0.0;
                if (r.is_declare_win)      mover_cp = -30000.0;
                else if (r.is_resign)      mover_cp = +30000.0;
                else if (r.ok)             mover_cp = static_cast<double>(-r.score_stm_cp);
                scores[k] = mover_cp;
                if (mover_cp > best_s) best_s = mover_cp;
            }

            std::vector<double> weights(sample_k, 0.0);
            for (size_t k = 0; k < sample_k; ++k) {
                weights[k] = std::exp(std::max(-20.0, (scores[k] - best_s) / 30.0));
            }
            std::discrete_distribution<size_t> dist(weights.begin(), weights.end());
            const size_t pick = dist(rng);
            chosen = cands[pick];
            last_black_cp = (stm == BLACK) ? static_cast<int>(scores[pick])
                                           : -static_cast<int>(scores[pick]);
        } else {
            uint64_t move_nodes = cfg.rollout_nodes;
            if (remaining_ms < 800) {
                move_nodes = std::min<uint64_t>(move_nodes, 250);
            } else {
                const uint64_t jitter = (cfg.rollout_nodes / 3) + 1;
                move_nodes = (cfg.rollout_nodes * 5 / 6) + (rng() % jitter);
            }
            std::ostringstream go_oss;
            go_oss << "go nodes " << move_nodes;
            const int step_timeout_ms = std::max(20, std::min(remaining_ms - 5, 600));

            const UsiEvalResult r = eng.run_search(build_position_cmd(hist), go_oss.str(), {}, step_timeout_ms);
            if (r.is_declare_win) return (stm == BLACK) ? 1.0 : 0.0;
            if (!r.ok || r.is_resign || r.best_move == MOVE_NONE || !is_move_legal(b, r.best_move, b.in_check())) {
                return (stm == BLACK) ? 0.0 : 1.0;
            }
            chosen = r.best_move;
            last_black_cp = (stm == BLACK) ? r.score_stm_cp : -r.score_stm_cp;

            if (step >= 8 && std::abs(last_black_cp) >= 2500) {
                return (last_black_cp > 0) ? 1.0 : 0.0;
            }
        }

        hist.push_back(chosen);
        b.do_move(chosen);
    }

    if (last_black_cp >= cfg.eval_threshold_cp)  return 1.0;
    if (last_black_cp <= -cfg.eval_threshold_cp) return 0.0;
    return cp_to_black_winrate(last_black_cp);
}

// ============================================================================
// Persistent Sidecar Cache (`<book_path>.cache`)
//   Preserves 100% of previously computed self-play winrates (including legacy
//   `winrate_book.db` entries!) AND parent candidate evaluations so `--resume`
//   reconstructs existing trees in milliseconds with zero wasted searches.
// ============================================================================
struct CachedNodeEval {
    double raw_selfplay_bwr = 0.5;
    int    black_cp         = 0;
    bool   has_cp           = false;
    bool   terminal         = false;
};

struct ScoredMoveEdge {
    Move     move       = MOVE_NONE;
    uint64_t child_hash = 0;
    int      mover_cp   = 0; // higher = better for side-to-move at parent
};

class BookExpansionCache {
public:
    std::unordered_map<uint64_t, CachedNodeEval>               nodes;
    std::unordered_map<uint64_t, std::vector<ScoredMoveEdge>>  edges;

    bool load(const std::string& cache_path) {
        std::ifstream ifs(cache_path);
        if (!ifs.is_open()) return false;
        std::string line;
        while (std::getline(ifs, line)) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            if (line.empty() || line[0] == '#') continue;
            std::istringstream iss(line);
            char tag = 0;
            std::string h_str;
            if (!(iss >> tag >> h_str)) continue;
            uint64_t h = 0;
            try {
                h = (h_str.size() > 2 && h_str[0] == '0' && (h_str[1] == 'x' || h_str[1] == 'X'))
                    ? std::stoull(h_str.substr(2), nullptr, 16)
                    : std::stoull(h_str, nullptr, 0);
            } catch (...) { continue; }

            if (tag == 'N') {
                double wr = 0.5;
                int cp = 0, has_cp = 0, term = 0;
                if (iss >> wr >> cp >> has_cp >> term) {
                    nodes[h] = CachedNodeEval{std::clamp(wr, 0.0, 1.0), cp, has_cp != 0, term != 0};
                }
            } else if (tag == 'E') {
                std::vector<ScoredMoveEdge> vec;
                std::string tok;
                while (iss >> tok) {
                    const size_t c1 = tok.find(':');
                    const size_t c2 = (c1 != std::string::npos) ? tok.find(':', c1 + 1) : std::string::npos;
                    if (c1 == std::string::npos || c2 == std::string::npos) continue;
                    const std::string mv_s = tok.substr(0, c1);
                    const std::string ch_s = tok.substr(c1 + 1, c2 - c1 - 1);
                    const std::string cp_s = tok.substr(c2 + 1);
                    try {
                        const Move m = usi_to_move(mv_s);
                        if (m == MOVE_NONE) continue;
                        const uint64_t ch = std::stoull(ch_s, nullptr, 16);
                        const int mcp = std::stoi(cp_s);
                        vec.push_back(ScoredMoveEdge{m, ch, mcp});
                    } catch (...) {}
                }
                if (!vec.empty()) edges[h] = std::move(vec);
            }
        }
        return true;
    }

    bool save_atomic(const std::string& cache_path) const {
        const std::string tmp = cache_path + ".tmp";
        {
            std::ofstream ofs(tmp, std::ios::binary | std::ios::trunc);
            if (!ofs.is_open()) return false;
            ofs << "# ShogiAI Winrate Book Expansion Cache v2\n";
            ofs << std::fixed << std::setprecision(6);

            std::vector<uint64_t> nkeys;
            nkeys.reserve(nodes.size());
            for (const auto& kv : nodes) nkeys.push_back(kv.first);
            std::sort(nkeys.begin(), nkeys.end());
            for (uint64_t h : nkeys) {
                const auto& nd = nodes.at(h);
                ofs << "N 0x" << std::hex << std::setw(16) << std::setfill('0') << h << std::dec
                    << ' ' << nd.raw_selfplay_bwr
                    << ' ' << nd.black_cp
                    << ' ' << (nd.has_cp ? 1 : 0)
                    << ' ' << (nd.terminal ? 1 : 0) << '\n';
            }

            std::vector<uint64_t> ekeys;
            ekeys.reserve(edges.size());
            for (const auto& kv : edges) ekeys.push_back(kv.first);
            std::sort(ekeys.begin(), ekeys.end());
            for (uint64_t h : ekeys) {
                const auto& vec = edges.at(h);
                if (vec.empty()) continue;
                ofs << "E 0x" << std::hex << std::setw(16) << std::setfill('0') << h << std::dec;
                for (const auto& ed : vec) {
                    ofs << ' ' << move_to_usi(ed.move)
                        << ':' << std::hex << std::setw(16) << std::setfill('0') << ed.child_hash << std::dec
                        << ':' << ed.mover_cp;
                }
                ofs << '\n';
            }
            ofs.flush();
            if (!ofs.good()) return false;
        }
#if defined(_WIN32)
        return MoveFileExA(tmp.c_str(), cache_path.c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH) != 0;
#else
        return std::rename(tmp.c_str(), cache_path.c_str()) == 0;
#endif
    }

    size_t import_existing_book(const WinrateBook& legacy_book) {
        size_t imported = 0;
        for (const auto& kv : legacy_book.entries()) {
            if (nodes.find(kv.first) == nodes.end()) {
                const bool extreme = (kv.second <= 0.000001 || kv.second >= 0.999999);
                const int approx_cp = extreme
                    ? (kv.second >= 0.5 ? 800 : -800)
                    : WinrateBook::winrate_to_cp(kv.second);
                nodes[kv.first] = CachedNodeEval{kv.second, approx_cp, false, extreme};
                ++imported;
            }
        }
        return imported;
    }
};

// ============================================================================
// Candidate Move Scoring at Parent Node `hist`
//   - Fast Path A: Single-search `MultiPV` if child engine supports `MultiPV`
//                  (Suisho 5 / YaneuraOu -> 15x-30x faster!)
//   - Fast Path B: Reuses `known_best_move` from Step A + lightweight shallow
//                  pre-screen + exact `branch_eval_nodes` only on top contenders!
// ============================================================================
std::vector<ScoredMoveEdge> evaluate_parent_candidates(
    ExternalUsiEngine& eng,
    const std::vector<Move>& hist,
    Move known_best_move,
    int known_best_mover_cp,
    int need_width,
    int max_margin_cp,
    const GenConfig& cfg) {

    Board b = replay_from_startpos(hist);
    MoveList legal;
    generate_legal_moves(b, legal);
    if (legal.empty()) return {};

    const size_t total_legal = static_cast<size_t>(legal.size());
    const int target_k = std::clamp(need_width + 2, 2, static_cast<int>(total_legal));

    // Path A: Native MultiPV support (Suisho 5 / YaneuraOu)
    if (total_legal > 2 && eng.has_option("MultiPV")) {
        const int mpv = std::min<int>(static_cast<int>(total_legal), std::max(2, target_k));
        if (eng.set_option_if_supported("MultiPV", std::to_string(mpv))) {
            eng.ensure_ready();

            struct MpvSlot {
                int  depth    = -1;
                Move move     = MOVE_NONE;
                int  mover_cp = -30000;
            };
            std::unordered_map<int, MpvSlot> mpv_map;

            std::ostringstream go_oss;
            go_oss << "go nodes " << cfg.branch_eval_nodes;
            const std::string pos_cmd = build_position_cmd(hist);
            eng.run_search(pos_cmd, go_oss.str(), [&](const std::string& info_line) {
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
                                    if (ms == "+") sc_cp = 30000 - 1;
                                    else if (ms == "-") sc_cp = -(30000 - 1);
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
            }, 15000);

            eng.set_option_if_supported("MultiPV", "1");
            eng.ensure_ready();

            if (!mpv_map.empty()) {
                std::vector<ScoredMoveEdge> out;
                std::unordered_set<uint32_t> seen_m;
                for (int idx = 1; idx <= mpv; ++idx) {
                    auto it = mpv_map.find(idx);
                    if (it == mpv_map.end() || it->second.move == MOVE_NONE) continue;
                    const Move m = it->second.move;
                    if (!seen_m.insert(static_cast<uint32_t>(m)).second) continue;
                    b.do_move(m, false);
                    const uint64_t ch = b.hash();
                    b.undo_move(m);
                    out.push_back(ScoredMoveEdge{m, ch, it->second.mover_cp});
                }
                if (!out.empty()) {
                    std::sort(out.begin(), out.end(), [](const ScoredMoveEdge& a, const ScoredMoveEdge& b2) {
                        return a.mover_cp > b2.mover_cp;
                    });
                    return out;
                }
            }
        }
    }

    // Path B: Universal USI Engine Two-Stage Screening (`shogi_engine.exe` & any USI engine)
    // Stage 1: Order moves by opening/SEE heuristic; if `branch_eval_nodes` is large (> 4000),
    //          run a lightweight pre-screen first so full `branch_eval_nodes` only runs on top contenders!
    struct CandMove {
        Move     m;
        uint64_t ch;
        int      heur;
        int      prescreen_cp;
    };
    std::vector<CandMove> cands;
    cands.reserve(total_legal);
    for (int i = 0; i < legal.size(); ++i) {
        const Move m = legal[i];
        const int h_p = (m == known_best_move) ? 1000000 : move_opening_heuristic_priority(b, m);
        b.do_move(m, false);
        const uint64_t ch = b.hash();
        b.undo_move(m);
        cands.push_back(CandMove{m, ch, h_p, -30000});
    }
    std::sort(cands.begin(), cands.end(), [](const CandMove& a, const CandMove& b2) {
        return a.heur > b2.heur;
    });

    if (cfg.max_children_per_node > 0 && cands.size() > static_cast<size_t>(cfg.max_children_per_node)) {
        cands.resize(static_cast<size_t>(std::max(target_k, cfg.max_children_per_node)));
    }

    std::vector<Move> child_hist = hist;
    const bool use_two_stage = (cfg.branch_eval_nodes > 5000 && cands.size() > static_cast<size_t>(target_k + 2));

    if (use_two_stage) {
        const uint64_t pre_nodes = std::clamp<uint64_t>(cfg.branch_eval_nodes / 20, 600, 25000);
        std::ostringstream pre_go;
        pre_go << "go nodes " << pre_nodes;
        const std::string pre_go_str = pre_go.str();

        int best_pre_cp = -30000;
        for (auto& cm : cands) {
            if (cm.m == known_best_move && known_best_move != MOVE_NONE) {
                cm.prescreen_cp = known_best_mover_cp;
            } else {
                child_hist.push_back(cm.m);
                const UsiEvalResult r = eng.run_search(build_position_cmd(child_hist), pre_go_str, {}, 5000);
                child_hist.pop_back();
                if (r.is_declare_win)      cm.prescreen_cp = -29999;
                else if (r.is_resign)      cm.prescreen_cp = +29999;
                else if (r.ok)             cm.prescreen_cp = -r.score_stm_cp;
                else                       cm.prescreen_cp = -29999;
            }
            if (cm.prescreen_cp > best_pre_cp) best_pre_cp = cm.prescreen_cp;
        }

        std::sort(cands.begin(), cands.end(), [](const CandMove& a, const CandMove& b2) {
            return a.prescreen_cp > b2.prescreen_cp;
        });

        // Keep top `target_k + 3` moves within generous pre-screen margin `max_margin_cp + 90 cp`
        const size_t keep_n = std::min<size_t>(cands.size(), static_cast<size_t>(target_k + 3));
        size_t cut_idx = 1;
        for (; cut_idx < keep_n; ++cut_idx) {
            if (best_pre_cp - cands[cut_idx].prescreen_cp > max_margin_cp + 90 && cut_idx >= 2) {
                break;
            }
        }
        cands.resize(std::max<size_t>(std::min<size_t>(2, cands.size()), cut_idx));
    }

    std::ostringstream full_go;
    full_go << "go nodes " << cfg.branch_eval_nodes;
    const std::string full_go_str = full_go.str();

    std::vector<ScoredMoveEdge> scored;
    scored.reserve(cands.size());
    for (const auto& cm : cands) {
        int mover_cp = -29999;
        child_hist.push_back(cm.m);
        const UsiEvalResult r = eng.run_search(build_position_cmd(child_hist), full_go_str, {}, 15000);
        child_hist.pop_back();
        if (r.is_declare_win)      mover_cp = -29999;
        else if (r.is_resign)      mover_cp = +29999;
        else if (r.ok)             mover_cp = -r.score_stm_cp;
        scored.push_back(ScoredMoveEdge{cm.m, cm.ch, mover_cp});
    }

    auto joseki_tiebreak = [&](Move mv) -> int {
        if (mv == known_best_move && known_best_move != MOVE_NONE) return 95;
        const std::string u = move_to_usi(mv);
        if (u == "7g7f" || u == "2g2f" || u == "8c8d" || u == "3c3d") return 100;
        if (u == "2f2e" || u == "8d8e" || u == "5g5f" || u == "6i7h" || u == "4a3b") return 85;
        if (u == "7i6h" || u == "3i4h" || u == "3a4b" || u == "7a6b" || u == "6a5b") return 75;
        if (u == "3g3f" || u == "6g6f" || u == "5c5d" || u == "4c4d" || u == "7i7h") return 65;
        if (u == "8h7g" || u == "2b3c" || u == "6i5h" || u == "4i5h" || u == "5a4b" || u == "5i6h") return 55;
        return 0;
    };
    std::sort(scored.begin(), scored.end(), [&](const ScoredMoveEdge& a, const ScoredMoveEdge& b2) {
        if (a.mover_cp != b2.mover_cp) return a.mover_cp > b2.mover_cp;
        const int ja = joseki_tiebreak(a.move);
        const int jb = joseki_tiebreak(b2.move);
        if (ja != jb) return ja > jb;
        if ((a.move == known_best_move) != (b2.move == known_best_move)) return a.move == known_best_move;
        return a.child_hash < b2.child_hash;
    });
    // Guarantee the engine's own root `known_best_move` is always within the top `need_width` opponent replies!
    if (known_best_move != MOVE_NONE && need_width >= 2 && scored.size() > static_cast<size_t>(need_width)) {
        bool in_top = false;
        for (int idx = 0; idx < need_width; ++idx) {
            if (scored[static_cast<size_t>(idx)].move == known_best_move) { in_top = true; break; }
        }
        if (!in_top) {
            for (size_t idx = static_cast<size_t>(need_width); idx < scored.size(); ++idx) {
                if (scored[idx].move == known_best_move) {
                    std::swap(scored[static_cast<size_t>(need_width - 1)], scored[idx]);
                    break;
                }
            }
        }
    }
    return scored;
}

// ============================================================================
// Diagnostic Coverage & Simulated Hit-Rate Reporter
//   Prints Sente & Gote Ply-1..N coverage and simulated opening hit lengths
//   so the user can immediately verify book hit performance!
// ============================================================================
void print_book_hit_diagnostics(const WinrateBook& book, const std::string& label) {
    std::cout << "\n=== [" << label << " | Total Entries: " << book.size() << "] ===\n";
    if (book.empty()) {
        std::cout << "  (Book is empty)\n";
        return;
    }

    Board root;
    root.set_startpos();
    const BookMinimaxResult root_mm = book.search_minimax(root, 32);
    if (root_mm.in_book && root_mm.best_move != MOVE_NONE) {
        std::cout << "  [先手番 初手最善] " << move_to_usi(root_mm.best_move)
                  << " (先手勝率=" << std::fixed << std::setprecision(1) << (root_mm.black_winrate * 100.0)
                  << "%, 最善PV長=" << root_mm.reached_depth << " ply:";
        for (size_t i = 0; i < std::min<size_t>(10, root_mm.pv.size()); ++i) {
            std::cout << ' ' << move_to_usi(root_mm.pv[i]);
        }
        if (root_mm.pv.size() > 10) std::cout << " ...";
        std::cout << ")\n";
    } else {
        std::cout << "  [先手番 初手最善] 定跡ヒットなし (0手)\n";
    }

    // Check Gote's Move-1 response coverage against major Sente first moves!
    const char* major_first_moves[] = {"7g7f", "2g2f", "5g5f", "6i7h", "7i6h", "3g3f", "3i4h", "6g6f"};
    std::cout << "  [後手番 対主要初手ヒット状況]\n";
    int gote_covered = 0;
    for (const char* m_usi : major_first_moves) {
        Board b;
        b.set_startpos();
        const Move m = usi_to_move(m_usi);
        b.do_move(m);
        const BookMinimaxResult gr = book.search_minimax(b, 32);
        if (gr.in_book && gr.best_move != MOVE_NONE) {
            ++gote_covered;
            std::cout << "    vs ▲" << m_usi << " -> △" << move_to_usi(gr.best_move)
                      << " (後手勝率=" << std::fixed << std::setprecision(1) << (gr.stm_winrate * 100.0)
                      << "%, PV長=" << gr.reached_depth << " ply)\n";
        } else {
            std::cout << "    vs ▲" << m_usi << " -> [未収録 / 0手ヒット]\n";
        }
    }
    std::cout << "  => 主要初手8通りへの後手番定跡カバー率: " << gote_covered << " / 8 ("
              << (gote_covered * 100 / 8) << "%)\n";
    std::cout.flush();
}

void print_usage(const char* prog) {
    std::cout
        << "Usage: " << prog << " [options]\n"
        << "  --engine <path>         Path to USI Shogi AI executable (default: shogi_engine.exe; Suisho 5 / YaneuraOu supported)\n"
        << "  --book <path>           Output winrate book DB file (default: winrate_book.db)\n"
        << "  --add-nodes <N>         Positions to build per run in Dual-Repertoire Opening Tree (default: 2000)\n"
        << "  --target-nodes <N>      Stop once clean opening tree reaches N total positions (0 = use --add-nodes * --runs)\n"
        << "  --runs <R>              Number of consecutive expansion runs (default: 1)\n"
        << "  --my-width <K>          Max own best moves kept per turn (default: 2)\n"
        << "  --opp-width <K>         Max opponent joseki replies covered per turn (default: 6; 8 at ply 0-2)\n"
        << "  --my-margin <cp>        Eval margin in cp for secondary own moves (default: 25)\n"
        << "  --opp-margin <cp>       Eval margin in cp for opponent replies (default: 85; 110 at ply 0-2)\n"
        << "  --beam-width <N>        Parallel frontier batch width hint (default: 8)\n"
        << "  --max-ply <N>           Maximum opening plies from startpos (default: 40)\n"
        << "  --threshold <cp>        Prune threshold in Black-POV cp -> 1.0 / 0.0 (default: 600)\n"
        << "  --eval-ms <ms>          Deep evaluation movetime per node in ms (default: 150)\n"
        << "  --eval-nodes <N>        Deep evaluation node cap per node (0 = use --eval-ms)\n"
        << "  --games <N>             Self-play games per (-600, +600) node (default: 100)\n"
        << "  --game-limit-ms <ms>    Max wall-clock ms per self-play game (default: 10000 = 10s)\n"
        << "  --rollout-nodes <N>     Per-move node cap inside self-play games (default: 1200)\n"
        << "  --branch-nodes <N>      Node cap for scoring candidate moves (default: 2500)\n"
        << "  --eval-prior <0..1>     Empirical-Bayes deep-eval blend weight to suppress 100-game outliers (default: 0.35)\n"
        << "  --workers <W>           Parallel child engine processes (default: CPU cores)\n"
        << "  --threads <T>           Threads per worker process (default: 1)\n"
        << "  --hash-mb <MB>          USI_Hash / Hash MB per worker process (default: 32)\n"
        << "  --eval-dir <dir>        Optional EvalDir override passed to child engine\n"
        << "  --eval-file <path>      Optional EvalFile override passed to child engine\n"
        << "  --no-resume             Ignore existing DB/cache and build completely from scratch\n"
        << "  --stats                 Print Sente/Gote book coverage & hit diagnostics of --book and exit\n";
}

} // namespace

int main(int argc, char** argv) {
    Zobrist::init();
    GenConfig cfg;
    bool explicit_max_ply = false;
    bool explicit_opp_w   = false;

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        auto next_str = [&]() -> std::string {
            return (i + 1 < argc) ? std::string(argv[++i]) : "";
        };
        if (arg == "--help" || arg == "-h") {
            print_usage(argv[0]);
            return 0;
        } else if (arg == "--engine")                              cfg.engine_path   = next_str();
        else if (arg == "--book" || arg == "--out")                cfg.book_path     = next_str();
        else if (arg == "--add-nodes")                             cfg.add_nodes_per_run = std::max(10, std::stoi(next_str()));
        else if (arg == "--target-nodes")                          cfg.target_total_nodes = std::max(0, std::stoi(next_str()));
        else if (arg == "--runs")                                  cfg.num_runs      = std::max(1, std::stoi(next_str()));
        else if (arg == "--my-width")                              cfg.my_width      = std::clamp(std::stoi(next_str()), 1, 16);
        else if (arg == "--opp-width") {                           cfg.opp_width     = std::clamp(std::stoi(next_str()), 2, 30); explicit_opp_w = true; }
        else if (arg == "--my-margin")                             cfg.my_margin_cp  = std::max(0, std::stoi(next_str()));
        else if (arg == "--opp-margin")                            cfg.opp_margin_cp = std::max(10, std::stoi(next_str()));
        else if (arg == "--eval-dir")                              cfg.eval_dir      = next_str();
        else if (arg == "--eval-file")                             cfg.eval_file     = next_str();
        else if (arg == "--beam-width")                            cfg.beam_width    = std::max(1, std::stoi(next_str()));
        else if (arg == "--max-ply" || arg == "--max-plies") {     cfg.max_ply       = std::clamp(std::stoi(next_str()), 2, 1000); explicit_max_ply = true; }
        else if (arg == "--threshold" || arg == "--prune-cp")      cfg.eval_threshold_cp = std::max(50, std::stoi(next_str()));
        else if (arg == "--eval-ms")                               cfg.deep_eval_ms  = std::max(1, std::stoi(next_str()));
        else if (arg == "--eval-nodes")                            cfg.deep_eval_nodes = std::stoull(next_str());
        else if (arg == "--games")                                 cfg.selfplay_games = std::max(1, std::stoi(next_str()));
        else if (arg == "--game-limit-ms")                         cfg.game_limit_ms = std::max(50, std::stoi(next_str()));
        else if (arg == "--rollout-nodes" || arg == "--game-nodes") cfg.rollout_nodes = std::max<uint64_t>(50, std::stoull(next_str()));
        else if (arg == "--branch-nodes")                          cfg.branch_eval_nodes = std::max<uint64_t>(50, std::stoull(next_str()));
        else if (arg == "--max-children")                          cfg.max_children_per_node = std::max(0, std::stoi(next_str()));
        else if (arg == "--eval-prior")                            cfg.eval_prior_weight = std::clamp(std::stod(next_str()), 0.0, 1.0);
        else if (arg == "--workers")                               cfg.workers       = std::max(1, std::stoi(next_str()));
        else if (arg == "--threads")                               cfg.threads_per_worker = std::max(1, std::stoi(next_str()));
        else if (arg == "--hash-mb")                               cfg.hash_mb_per_worker = std::max(4, std::stoi(next_str()));
        else if (arg == "--no-resume")                             cfg.resume        = false;
        else if (arg == "--stats")                                 cfg.stats_only    = true;
        else {
            std::cerr << "[WinrateBookGen] Unknown option: " << arg << "\n";
            print_usage(argv[0]);
            return 1;
        }
    }
    (void)explicit_max_ply;
    if (!explicit_opp_w && cfg.beam_width >= 4) {
        cfg.opp_width = std::clamp(cfg.beam_width, 5, 10);
    }

    if (cfg.stats_only) {
        WinrateBook existing;
        std::string err;
        if (!existing.load(cfg.book_path, &err)) {
            std::cerr << "[WinrateBookGen] Failed to load '" << cfg.book_path << "': " << err << "\n";
            return 1;
        }
        print_book_hit_diagnostics(existing, "Current Book Diagnostics (" + cfg.book_path + ")");
        return 0;
    }

    if (cfg.workers <= 0) {
        const unsigned hw = std::thread::hardware_concurrency();
        cfg.workers = std::clamp(static_cast<int>(hw > 0 ? hw : 4), 1, 32);
    }

    const std::string cache_path  = cfg.book_path + ".cache";
    const std::string backup_path = cfg.book_path + ".legacy_backup";

    BookExpansionCache cache;
    size_t existing_tree_size_at_start = 0;

    if (cfg.resume) {
        const bool had_cache = cache.load(cache_path);
        if (file_exists_nonempty_path(cfg.book_path)) {
            WinrateBook prev_book;
            std::string err;
            if (prev_book.load(cfg.book_path, &err)) {
                print_book_hit_diagnostics(prev_book, "Loaded Existing Book (" + cfg.book_path + ")");
                // If no `.cache` existed yet, this is a legacy beam-search DB -> back it up once and salvage all 100-game winrates!
                if (!had_cache && !file_exists_nonempty_path(backup_path)) {
                    prev_book.save_atomic(backup_path);
                    std::cout << "[WinrateBookGen] Backed up legacy book to '" << backup_path << "'\n";
                } else if (had_cache) {
                    existing_tree_size_at_start = prev_book.size();
                }
                const size_t imp = cache.import_existing_book(prev_book);
                if (imp > 0) {
                    std::cout << "[WinrateBookGen] Imported " << imp
                              << " pre-computed winrate entries into cache (total cached positions="
                              << cache.nodes.size() << " — zero self-play wasted!)\n";
                }
            }
        }
    }

    // Spawn worker pool sequentially so Suisho 5 / YaneuraOu `EvalShare` initializes cleanly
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
                      << "' did not respond with 'readyok' (check eval/nn.bin placement).\n";
            return 1;
        }
        pool.push_back(std::move(eng));
    }

    const std::string id_label = pool[0]->engine_id_name().empty()
        ? pool[0]->exe_path()
        : (pool[0]->engine_id_name() + " [" + pool[0]->exe_path() + "]");

    const size_t goal_active_nodes = (cfg.target_total_nodes > 0)
        ? static_cast<size_t>(cfg.target_total_nodes)
        : (existing_tree_size_at_start + static_cast<size_t>(cfg.add_nodes_per_run) * static_cast<size_t>(cfg.num_runs));

    std::cout << "[WinrateBookGen] Started " << cfg.workers << " worker(s): " << id_label
              << (pool[0]->has_option("MultiPV") ? " [Native MultiPV Enabled]" : " [Two-Stage Screening]") << "\n"
              << "[WinrateBookGen] Mode: Dual-Repertoire Realization-Probability Best-First DAG\n"
              << "  my_width=" << cfg.my_width << " (margin=" << cfg.my_margin_cp << "cp)"
              << ", opp_width=" << cfg.opp_width << " (margin=" << cfg.opp_margin_cp << "cp)"
              << ", max_ply=" << cfg.max_ply
              << ", target_active_nodes=" << goal_active_nodes
              << ", games=" << cfg.selfplay_games << "\n";
    std::cout.flush();

    DualRepertoireConfig rep_cfg;
    rep_cfg.my_width             = cfg.my_width;
    rep_cfg.opp_width            = cfg.opp_width;
    rep_cfg.my_margin_cp         = cfg.my_margin_cp;
    rep_cfg.opp_margin_cp        = cfg.opp_margin_cp;
    rep_cfg.eval_prior_weight    = cfg.eval_prior_weight;
    rep_cfg.off_rep_leaf_penalty = cfg.off_rep_leaf_penalty;

    // ========================================================================
    // Dual-Repertoire Opening DAG State & Priority Queue
    // ========================================================================
    struct DagNode {
        uint64_t              hash              = 0;
        std::vector<Move>     rep_path{};
        int                   ply               = 0;
        double                cost_sente        = INF_COST;
        double                cost_gote         = INF_COST;
        bool                  deep_evaluated    = false;
        bool                  terminal_pruned   = false;
        bool                  children_expanded = false;
        double                blended_bwr       = 0.5;
        Move                  known_best_move   = MOVE_NONE;
        int                   known_best_mcp    = 0;
        std::vector<uint64_t> active_children{};

        double priority() const noexcept { return std::min(cost_sente, cost_gote); }
        bool   in_sente() const noexcept { return cost_sente < 1e15; }
        bool   in_gote()  const noexcept { return cost_gote < 1e15; }
    };

    struct PqEntry {
        double   prio;
        uint64_t hash;
        bool operator>(const PqEntry& o) const noexcept {
            if (prio != o.prio) return prio > o.prio;
            return hash > o.hash;
        }
    };

    std::unordered_map<uint64_t, DagNode> dag;
    std::priority_queue<PqEntry, std::vector<PqEntry>, std::greater<PqEntry>> pq;

    Board start_board;
    start_board.set_startpos();
    const uint64_t root_hash = start_board.hash();

    {
        DagNode root_nd;
        root_nd.hash       = root_hash;
        root_nd.ply        = 0;
        root_nd.cost_sente = 0.0;
        root_nd.cost_gote  = 0.0;
        dag[root_hash]     = root_nd;
        pq.push(PqEntry{0.0, root_hash});
    }

    size_t evaluated_active_cnt = 0;
    size_t total_new_selfplays  = 0;
    size_t total_cache_reuses   = 0;

    auto relax_children_of = [&](uint64_t parent_hash, const std::vector<ScoredMoveEdge>& scored_edges) {
        auto pit = dag.find(parent_hash);
        if (pit == dag.end()) return;
        const int    p_ply   = pit->second.ply;
        const double p_cs    = pit->second.cost_sente;
        const double p_cg    = pit->second.cost_gote;
        const auto   p_path  = pit->second.rep_path;
        const Color  mover   = (p_ply % 2 == 0) ? BLACK : WHITE;

        pit->second.children_expanded = true;
        pit->second.active_children.clear();

        if (scored_edges.empty() || p_ply >= cfg.max_ply) return;
        const int best_mcp = scored_edges.front().mover_cp;

        for (size_t r = 0; r < scored_edges.size(); ++r) {
            const ScoredMoveEdge& ed = scored_edges[r];
            const int delta_cp = std::max(0, best_mcp - ed.mover_cp);
            const DualCostStep step = compute_dual_repertoire_step(
                p_ply, mover, p_cs, p_cg, static_cast<int>(r), delta_cp, rep_cfg);

            if (!step.accept_sente && !step.accept_gote) continue;

            pit = dag.find(parent_hash);
            pit->second.active_children.push_back(ed.child_hash);

            auto cit = dag.find(ed.child_hash);
            if (cit == dag.end()) {
                DagNode cnd;
                cnd.hash       = ed.child_hash;
                cnd.rep_path   = p_path;
                cnd.rep_path.push_back(ed.move);
                cnd.ply        = p_ply + 1;
                if (step.accept_sente) cnd.cost_sente = step.next_cost_sente;
                if (step.accept_gote)  cnd.cost_gote  = step.next_cost_gote;
                dag.emplace(ed.child_hash, std::move(cnd));
                pq.push(PqEntry{dag[ed.child_hash].priority(), ed.child_hash});
            } else {
                DagNode& cnd = cit->second;
                bool improved = false;
                const bool prev_s = cnd.in_sente();
                const bool prev_g = cnd.in_gote();
                if (step.accept_sente && step.next_cost_sente + 1e-9 < cnd.cost_sente) {
                    cnd.cost_sente = step.next_cost_sente;
                    improved = true;
                }
                if (step.accept_gote && step.next_cost_gote + 1e-9 < cnd.cost_gote) {
                    cnd.cost_gote = step.next_cost_gote;
                    improved = true;
                }
                if (p_ply + 1 < cnd.ply) {
                    cnd.ply      = p_ply + 1;
                    cnd.rep_path = p_path;
                    cnd.rep_path.push_back(ed.move);
                }
                if (improved) {
                    // If a previously expanded node just gained entry into the OTHER repertoire
                    // (e.g. via transposition!), re-run `relax_children_of` from cached edges!
                    if (cnd.children_expanded && (!prev_s != !cnd.in_sente() || !prev_g != !cnd.in_gote())) {
                        auto eit = cache.edges.find(ed.child_hash);
                        if (eit != cache.edges.end()) {
                            cnd.children_expanded = false;
                        }
                    }
                    if (!cnd.deep_evaluated || !cnd.children_expanded) {
                        pq.push(PqEntry{cnd.priority(), ed.child_hash});
                    }
                }
            }
        }
    };

    auto export_clean_book_atomic = [&]() -> bool {
        // Iteratively determine which evaluated DAG nodes are valid exported book nodes:
        // An unpruned 0-child frontier node whose side-to-move is the ONLY repertoire owner
        // (e.g. `!in_sente && in_gote && stm == WHITE`, or `in_sente && !in_gote && stm == BLACK`)
        // gives its owner 0 book moves yet while acting as an unchallenged minimax trap for the other side.
        std::unordered_set<uint64_t> exported;
        for (const auto& kv : dag) {
            if (kv.second.deep_evaluated) exported.insert(kv.first);
        }
        bool changed = true;
        while (changed) {
            changed = false;
            for (auto it = exported.begin(); it != exported.end(); ) {
                const DagNode& nd = dag.at(*it);
                if (nd.ply == 0 || nd.terminal_pruned) { ++it; continue; }
                bool has_exp_child = false;
                for (uint64_t ch : nd.active_children) {
                    if (exported.find(ch) != exported.end()) { has_exp_child = true; break; }
                }
                if (!has_exp_child) {
                    const Color stm = (nd.ply % 2 == 0) ? BLACK : WHITE;
                    const bool unanswered_gote_prep  = (!nd.in_sente() && nd.in_gote() && stm == WHITE);
                    const bool unanswered_sente_prep = (nd.in_sente() && !nd.in_gote() && stm == BLACK);
                    if (unanswered_gote_prep || unanswered_sente_prep) {
                        it = exported.erase(it);
                        changed = true;
                        continue;
                    }
                }
                ++it;
            }
        }

        WinrateBook out_book;
        for (uint64_t h : exported) {
            const DagNode& nd = dag.at(h);
            bool has_eval_child = false;
            for (uint64_t ch : nd.active_children) {
                if (exported.find(ch) != exported.end()) {
                    has_eval_child = true;
                    break;
                }
            }
            // On 0-child unpruned frontier leaves, weight deep-eval prior at >=0.80 so finite-sample
            // rollout variance at the unexpanded horizon never creates false minimax traps!
            double base_bwr = nd.blended_bwr;
            if (!has_eval_child && !nd.terminal_pruned) {
                auto cit = cache.nodes.find(h);
                if (cit != cache.nodes.end() && cit->second.has_cp) {
                    base_bwr = blend_selfplay_and_eval_winrate(
                        cit->second.raw_selfplay_bwr,
                        cit->second.black_cp,
                        std::max(0.80, rep_cfg.eval_prior_weight));
                }
            }
            const double calibrated = calibrate_book_leaf_winrate(
                base_bwr,
                has_eval_child,
                nd.terminal_pruned,
                nd.in_sente(),
                nd.in_gote(),
                rep_cfg.off_rep_leaf_penalty);
            uint8_t rmask = 0;
            if (nd.in_sente()) rmask |= BOOK_REP_SENTE;
            if (nd.in_gote())  rmask |= BOOK_REP_GOTE;
            out_book.put(h, calibrated, rmask);
        }
        std::string save_err;
        if (!out_book.save_atomic(cfg.book_path, &save_err)) {
            std::cerr << "[WinrateBookGen] ERROR saving '" << cfg.book_path << "': " << save_err << "\n";
            return false;
        }
        cache.save_atomic(cache_path);
        return true;
    };

    const int max_batch = std::clamp(std::max(cfg.workers * 2, cfg.beam_width), 4, 24);
    size_t batch_no = 0;

    while (!pq.empty() && evaluated_active_cnt < goal_active_nodes) {
        // 1. Instant RAM Fast-Forward for fully cached nodes (`nodes` + `edges` both in `.cache`!)
        bool fast_forwarded = false;
        while (!pq.empty() && evaluated_active_cnt < goal_active_nodes) {
            const PqEntry top = pq.top();
            auto it = dag.find(top.hash);
            if (it == dag.end()) { pq.pop(); continue; }
            DagNode& nd = it->second;
            if (top.prio > nd.priority() + 1e-9 || (nd.deep_evaluated && nd.children_expanded)) {
                pq.pop();
                continue;
            }
            auto nit = cache.nodes.find(nd.hash);
            auto eit = cache.edges.find(nd.hash);
            const bool can_fast_eval = (!nd.deep_evaluated && nit != cache.nodes.end() && nit->second.has_cp);
            if (can_fast_eval) {
                const CachedNodeEval& cn = nit->second;
                nd.deep_evaluated  = true;
                nd.terminal_pruned = cn.terminal || (std::abs(cn.black_cp) >= cfg.eval_threshold_cp);
                nd.blended_bwr     = nd.terminal_pruned
                    ? cn.raw_selfplay_bwr
                    : blend_selfplay_and_eval_winrate(cn.raw_selfplay_bwr, cn.black_cp, rep_cfg.eval_prior_weight);
                ++evaluated_active_cnt;
                ++total_cache_reuses;
                fast_forwarded = true;
            }
            if (nd.deep_evaluated && !nd.children_expanded) {
                if (nd.terminal_pruned || nd.ply >= cfg.max_ply) {
                    nd.children_expanded = true;
                    pq.pop();
                    fast_forwarded = true;
                    continue;
                }
                if (eit != cache.edges.end()) {
                    pq.pop();
                    relax_children_of(top.hash, eit->second);
                    fast_forwarded = true;
                    continue;
                }
            }
            break;
        }
        if (evaluated_active_cnt >= goal_active_nodes) {
            export_clean_book_atomic();
            break;
        }
        if (pq.empty()) {
            if (fast_forwarded) export_clean_book_atomic();
            break;
        }

        // 2. Pop a priority-coherent frontier batch for parallel multi-worker execution
        std::vector<uint64_t> batch_hashes;
        std::unordered_set<uint64_t> in_batch;
        double base_prio = -1.0;

        while (!pq.empty() && static_cast<int>(batch_hashes.size()) < max_batch) {
            const PqEntry top = pq.top();
            auto it = dag.find(top.hash);
            if (it == dag.end()) { pq.pop(); continue; }
            const DagNode& nd = it->second;
            if (top.prio > nd.priority() + 1e-9 || (nd.deep_evaluated && nd.children_expanded)) {
                pq.pop();
                continue;
            }
            if (base_prio < 0.0) base_prio = nd.priority();
            else if (nd.priority() > base_prio + 0.60) break;

            pq.pop();
            if (in_batch.insert(nd.hash).second) {
                batch_hashes.push_back(nd.hash);
            }
        }
        if (batch_hashes.empty()) break;

        ++batch_no;
        const auto batch_t0 = std::chrono::steady_clock::now();

        // 3. Parallel Step A: Deep-evaluate un-evaluated nodes in `batch_hashes`
        std::vector<uint64_t> need_eval_hashes;
        for (uint64_t h : batch_hashes) {
            if (!dag[h].deep_evaluated) need_eval_hashes.push_back(h);
        }

        struct DeepEvalOut {
            int    black_cp     = 0;
            bool   terminal     = false;
            double terminal_bwr = 0.5;
            Move   best_move    = MOVE_NONE;
            int    best_mcp     = 0;
        };
        std::vector<DeepEvalOut> deep_outs(need_eval_hashes.size());

        if (!need_eval_hashes.empty()) {
            std::atomic<size_t> next_i{0};
            std::vector<std::thread> threads;
            const int use_w = std::min<int>(cfg.workers, static_cast<int>(need_eval_hashes.size()));
            for (int w = 0; w < use_w; ++w) {
                threads.emplace_back([&, w]() {
                    ExternalUsiEngine& eng = *pool[static_cast<size_t>(w)];
                    while (true) {
                        const size_t i = next_i.fetch_add(1);
                        if (i >= need_eval_hashes.size()) break;
                        const auto& hist = dag[need_eval_hashes[i]].rep_path;
                        Board b = replay_from_startpos(hist);

                        const RepetitionResult rep = b.repetition_result();
                        if (rep == RepetitionResult::DRAW) {
                            deep_outs[i] = {0, true, 0.5, MOVE_NONE, 0};
                            continue;
                        }
                        if (rep == RepetitionResult::SIDE_TO_MOVE_WINS) {
                            deep_outs[i] = {0, true, (b.side_to_move() == BLACK) ? 1.0 : 0.0, MOVE_NONE, 0};
                            continue;
                        }
                        if (rep == RepetitionResult::SIDE_TO_MOVE_LOSES) {
                            deep_outs[i] = {0, true, (b.side_to_move() == BLACK) ? 0.0 : 1.0, MOVE_NONE, 0};
                            continue;
                        }
                        MoveList legal;
                        generate_legal_moves(b, legal);
                        if (legal.empty()) {
                            deep_outs[i] = {0, true, (b.side_to_move() == BLACK) ? 0.0 : 1.0, MOVE_NONE, 0};
                            continue;
                        }

                        std::ostringstream go_oss;
                        int watchdog_ms = 0;
                        if (cfg.deep_eval_nodes > 0) {
                            go_oss << "go nodes " << cfg.deep_eval_nodes;
                            watchdog_ms = 20000;
                        } else {
                            go_oss << "go movetime " << cfg.deep_eval_ms;
                            watchdog_ms = std::max(500, cfg.deep_eval_ms * 4 + 300);
                        }
                        eng.send_usinewgame();
                        const UsiEvalResult r = eng.run_search(build_position_cmd(hist), go_oss.str(), {}, watchdog_ms);
                        if (r.is_declare_win) {
                            deep_outs[i] = {0, true, (b.side_to_move() == BLACK) ? 1.0 : 0.0, MOVE_NONE, 0};
                            continue;
                        }
                        if (r.is_resign) {
                            deep_outs[i] = {0, true, (b.side_to_move() == BLACK) ? 0.0 : 1.0, MOVE_NONE, 0};
                            continue;
                        }
                        const int b_cp = (b.side_to_move() == BLACK) ? r.score_stm_cp : -r.score_stm_cp;
                        deep_outs[i] = {b_cp, false, 0.5, r.best_move, r.score_stm_cp};
                    }
                });
            }
            for (auto& th : threads) th.join();
        }

        size_t batch_sp     = 0;
        size_t batch_pruned = 0;
        size_t batch_reused = 0;

        for (size_t i = 0; i < need_eval_hashes.size(); ++i) {
            const uint64_t h = need_eval_hashes[i];
            DagNode& nd = dag[h];
            const DeepEvalOut& deo = deep_outs[i];
            nd.known_best_move = deo.best_move;
            nd.known_best_mcp  = deo.best_mcp;
            nd.deep_evaluated  = true;
            ++evaluated_active_cnt;

            if (deo.terminal) {
                nd.terminal_pruned = true;
                nd.blended_bwr     = deo.terminal_bwr;
                cache.nodes[h]     = CachedNodeEval{deo.terminal_bwr, 0, true, true};
                ++batch_pruned;
                continue;
            }
            if (deo.black_cp >= cfg.eval_threshold_cp) {
                nd.terminal_pruned = true;
                nd.blended_bwr     = 1.0;
                cache.nodes[h]     = CachedNodeEval{1.0, deo.black_cp, true, true};
                ++batch_pruned;
                continue;
            }
            if (deo.black_cp <= -cfg.eval_threshold_cp) {
                nd.terminal_pruned = true;
                nd.blended_bwr     = 0.0;
                cache.nodes[h]     = CachedNodeEval{0.0, deo.black_cp, true, true};
                ++batch_pruned;
                continue;
            }

            // Reuse existing 100-game rollout winrate from `cache.nodes` if present (including salvaged legacy DB!)
            auto cit = cache.nodes.find(h);
            double raw_sp_bwr = 0.5;
            if (cit != cache.nodes.end()) {
                raw_sp_bwr     = cit->second.raw_selfplay_bwr;
                cit->second.black_cp = deo.black_cp;
                cit->second.has_cp   = true;
                cit->second.terminal = false;
                ++batch_reused;
                ++total_cache_reuses;
            } else {
                std::atomic<int> game_counter{0};
                std::mutex score_mtx;
                double total_black_pts = 0.0;

                std::vector<std::thread> sp_threads;
                const int use_w = std::min<int>(cfg.workers, cfg.selfplay_games);
                for (int w = 0; w < use_w; ++w) {
                    sp_threads.emplace_back([&, w]() {
                        ExternalUsiEngine& eng = *pool[static_cast<size_t>(w)];
                        double local_pts = 0.0;
                        while (true) {
                            const int g = game_counter.fetch_add(1);
                            if (g >= cfg.selfplay_games) break;
                            const uint64_t seed = h ^
                                (static_cast<uint64_t>(g + 1) * 0x9E3779B97F4A7C15ULL) ^
                                (static_cast<uint64_t>(nd.ply) << 32);
                            local_pts += run_single_selfplay_game(eng, nd.rep_path, cfg, seed);
                        }
                        std::lock_guard<std::mutex> lk(score_mtx);
                        total_black_pts += local_pts;
                    });
                }
                for (auto& th : sp_threads) th.join();

                raw_sp_bwr = std::clamp(total_black_pts / static_cast<double>(cfg.selfplay_games), 0.0, 1.0);
                cache.nodes[h] = CachedNodeEval{raw_sp_bwr, deo.black_cp, true, false};
                ++batch_sp;
                ++total_new_selfplays;
            }

            nd.blended_bwr = blend_selfplay_and_eval_winrate(raw_sp_bwr, deo.black_cp, rep_cfg.eval_prior_weight);
        }

        // 4. Parallel Step B: Expand candidate moves for non-pruned nodes in `batch_hashes`
        struct ExpandJob {
            uint64_t          hash;
            std::vector<Move> hist;
            Move              best_m;
            int               best_mcp;
            int               need_w;
            int               max_m_cp;
        };
        std::vector<ExpandJob> exp_jobs;

        if (evaluated_active_cnt < goal_active_nodes) {
            for (uint64_t h : batch_hashes) {
                DagNode& nd = dag[h];
                if (nd.children_expanded) continue;
                if (nd.terminal_pruned || nd.ply >= cfg.max_ply) {
                    nd.children_expanded = true;
                    continue;
                }
                auto eit = cache.edges.find(h);
                if (eit != cache.edges.end()) {
                    relax_children_of(h, eit->second);
                    continue;
                }
                const Color stm = (nd.ply % 2 == 0) ? BLACK : WHITE;
                const bool opp_turn_active = (nd.in_sente() && stm == WHITE) || (nd.in_gote() && stm == BLACK);
                const int need_w = opp_turn_active
                    ? ((nd.ply == 0) ? std::max(10, cfg.opp_width) : ((nd.ply <= 2) ? std::max(8, cfg.opp_width) : cfg.opp_width))
                    : ((nd.ply <= 2) ? std::max(2, cfg.my_width) : cfg.my_width);
                const int max_m = opp_turn_active
                    ? ((nd.ply == 0) ? std::max(150, cfg.opp_margin_cp) : ((nd.ply <= 2) ? std::max(110, cfg.opp_margin_cp) : cfg.opp_margin_cp))
                    : ((nd.ply <= 2) ? std::max(35, cfg.my_margin_cp) : cfg.my_margin_cp);
                exp_jobs.push_back(ExpandJob{h, nd.rep_path, nd.known_best_move, nd.known_best_mcp, need_w, max_m});
            }
        }

        if (!exp_jobs.empty()) {
            std::vector<std::vector<ScoredMoveEdge>> job_edges(exp_jobs.size());
            std::atomic<size_t> next_j{0};
            std::vector<std::thread> e_threads;
            const int use_w = std::min<int>(cfg.workers, static_cast<int>(exp_jobs.size()));
            for (int w = 0; w < use_w; ++w) {
                e_threads.emplace_back([&, w]() {
                    ExternalUsiEngine& eng = *pool[static_cast<size_t>(w)];
                    while (true) {
                        const size_t j = next_j.fetch_add(1);
                        if (j >= exp_jobs.size()) break;
                        const ExpandJob& jb = exp_jobs[j];
                        job_edges[j] = evaluate_parent_candidates(
                            eng, jb.hist, jb.best_m, jb.best_mcp, jb.need_w, jb.max_m_cp, cfg);
                    }
                });
            }
            for (auto& th : e_threads) th.join();

            for (size_t j = 0; j < exp_jobs.size(); ++j) {
                cache.edges[exp_jobs[j].hash] = job_edges[j];
                relax_children_of(exp_jobs[j].hash, job_edges[j]);
            }
        }

        // 5. Atomic checkpoint save of `winrate_book.db` + `.cache` at every batch!
        if (!export_clean_book_atomic()) {
            return 1;
        }

        int min_p = 999, max_p = 0;
        for (uint64_t h : batch_hashes) {
            min_p = std::min(min_p, dag[h].ply);
            max_p = std::max(max_p, dag[h].ply);
        }
        const int batch_ms = static_cast<int>(
            std::chrono::duration_cast<std::chrono::milliseconds>(
                std::chrono::steady_clock::now() - batch_t0).count());

        std::cout << "[Batch " << std::setw(4) << batch_no
                  << " | ply " << std::setw(2) << min_p << ".." << std::setw(2) << max_p
                  << " | cost=" << std::fixed << std::setprecision(2) << base_prio << "] "
                  << "popped=" << batch_hashes.size()
                  << " (selfplay=" << batch_sp
                  << ", cache_reused=" << batch_reused
                  << ", pruned=" << batch_pruned
                  << ") -> active_DB=" << evaluated_active_cnt << "/" << goal_active_nodes
                  << " (" << batch_ms << " ms)\n";
        std::cout.flush();
    }

    // Final export & diagnostic hit-rate verification summary
    export_clean_book_atomic();
    WinrateBook final_book;
    final_book.load(cfg.book_path);
    print_book_hit_diagnostics(final_book, "Completed Dual-Repertoire Book (" + cfg.book_path + ")");
    std::cout << "[WinrateBookGen] Summary: active_DB=" << final_book.size()
              << " positions (new_selfplay=" << total_new_selfplays
              << ", cache_reused=" << total_cache_reuses << ").\n";
    return 0;
}
