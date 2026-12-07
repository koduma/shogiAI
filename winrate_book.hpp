#pragma once
#include "board.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

struct BookMinimaxResult {
    bool              in_book       = false; // true iff current hash is in DB AND has >=1 book move
    bool              hash_present  = false; // true iff current hash itself exists in DB
    Move              best_move     = MOVE_NONE;
    double            black_winrate = 0.5;   // backed-up minimax Black winrate in [0.0, 1.0]
    double            stm_winrate   = 0.5;   // backed-up minimax side-to-move winrate in [0.0, 1.0]
    double            node_black_wr = 0.5;   // raw recorded Black winrate of current node
    int               score_cp_stm  = 0;     // Ponanza-logit centipawn conversion for GUI graph
    int               reached_depth = 0;
    uint64_t          visited_nodes = 0;
    std::vector<Move> pv;
};

// Legacy Beam Search selection comparator (`mover` = side to move at current beam ply):
inline bool beam_candidate_better(Color mover,
                                  bool a_unregistered, int a_black_eval, uint64_t a_hash,
                                  bool b_unregistered, int b_black_eval, uint64_t b_hash) noexcept {
    if (a_unregistered != b_unregistered) {
        return a_unregistered > b_unregistered;
    }
    if (a_black_eval != b_black_eval) {
        return (mover == BLACK) ? (a_black_eval > b_black_eval)
                                : (a_black_eval < b_black_eval);
    }
    return a_hash < b_hash;
}

// ============================================================================
// Dual-Repertoire Log-Realization-Probability (`-ln P`) Opening DAG Parameters
//   Models true game-occurrence probability separately for Sente & Gote repertoires:
//   - On OUR turn (`mover == our_color`):
//       `winrate_book_player` chooses deterministically, so rank 0 (`best_move`)
//       incurs only a small depth cost (+0.22), while a near-tied #2 backup at
//       ply <= 2 incurs +1.85 (`my_width` default = 1 after ply 2, 2 at ply <= 2).
//       Because +0.22 << opponent step, EVERY chosen move of ours immediately
//       gets its opponent replies expanded in the very next batch!
//   - On OPPONENT'S turn (`mover != our_color`):
//       Uses negative log-likelihood `-ln P(opp plays rank r with drop delta_cp)`:
//         rank 0: +0.65, rank 1: +1.15, rank 2: +2.10, rank 3+: +2.75 + 0.45*(r-3)
//         plus `delta_cp / 35.0`.
//       Mainlines reach Ply 16-28+, single-deviation sidelines reach Ply 10-16+,
//       and all 8+ realistic first moves are covered for Gote right from Ply 1!
// ============================================================================
struct DualRepertoireConfig {
    int    my_width             = 2;     // own moves per node after ply 2 (ply <= 2 automatically keeps top 2)
    int    opp_width            = 6;     // opponent replies covered per node (ply <= 1 automatically covers top 8)
    int    my_margin_cp         = 20;    // max eval drop (cp) allowed for secondary own move
    int    opp_margin_cp        = 85;    // max eval drop (cp) covered for opponent replies (ply <= 1 uses >=110)
    double eval_prior_weight    = 0.35;  // shrinkage weight of deep-eval logistic winrate vs self-play
    double off_rep_leaf_penalty = 0.035; // conservatism margin on single-side frontier leaves
};

struct DualCostStep {
    bool   accept_sente    = false;
    double next_cost_sente = 1e18;
    bool   accept_gote     = false;
    double next_cost_gote  = 1e18;
};

inline double opponent_rank_nll_cost(int rank, int delta_cp) noexcept {
    double base = 0.65;
    if (rank == 1)      base = 1.15;
    else if (rank == 2) base = 2.05;
    else if (rank >= 3) base = 2.65 + 0.45 * static_cast<double>(rank - 3);
    return base + (static_cast<double>(std::max(0, delta_cp)) / 35.0);
}

inline DualCostStep compute_dual_repertoire_step(
    int ply,
    Color mover,
    double parent_cost_sente,
    double parent_cost_gote,
    int rank,
    int delta_cp,
    const DualRepertoireConfig& cfg) noexcept {

    constexpr double INF_COST = 1e15;
    DualCostStep out{};
    const int d_cp = std::max(0, delta_cp);

    // 1. Sente Repertoire (`BLACK` = us, `WHITE` = external opponent)
    if (parent_cost_sente < INF_COST) {
        if (mover == BLACK) {
            const int eff_w = (ply == 0) ? std::max(2, cfg.my_width) : cfg.my_width;
            const int eff_m = (ply == 0) ? std::max(25, cfg.my_margin_cp) : cfg.my_margin_cp;
            if (rank == 0 || (rank < eff_w && d_cp <= eff_m)) {
                out.accept_sente = true;
                const double own_step = (rank == 0)
                    ? 0.22
                    : (1.35 + static_cast<double>(d_cp) / 20.0 + 0.65 * static_cast<double>(rank - 1));
                out.next_cost_sente = parent_cost_sente + own_step;
            }
        } else {
            const int eff_w = (ply == 0) ? std::max(10, cfg.opp_width) : ((ply == 1) ? std::max(8, cfg.opp_width)
                : ((ply <= 8) ? cfg.opp_width : std::max(4, cfg.opp_width - 1)));
            const int eff_m = (ply <= 1) ? std::max(110, cfg.opp_margin_cp) : cfg.opp_margin_cp;
            if (rank == 0 || (rank < eff_w && d_cp <= eff_m)) {
                out.accept_sente    = true;
                out.next_cost_sente = parent_cost_sente + opponent_rank_nll_cost(rank, d_cp);
            }
        }
    }

    // 2. Gote Repertoire (`WHITE` = us, `BLACK` = external opponent — including Ply 0 startpos!)
    if (parent_cost_gote < INF_COST) {
        if (mover == WHITE) {
            const int eff_w = (ply <= 1) ? std::max(2, cfg.my_width) : cfg.my_width;
            const int eff_m = (ply <= 1) ? std::max(25, cfg.my_margin_cp) : cfg.my_margin_cp;
            if (rank == 0 || (rank < eff_w && d_cp <= eff_m)) {
                out.accept_gote = true;
                const double own_step = (rank == 0)
                    ? 0.22
                    : (1.35 + static_cast<double>(d_cp) / 20.0 + 0.65 * static_cast<double>(rank - 1));
                out.next_cost_gote = parent_cost_gote + own_step;
            }
        } else {
            const int eff_w = (ply == 0) ? std::max(10, cfg.opp_width) : ((ply == 1) ? std::max(8, cfg.opp_width)
                : ((ply <= 8) ? cfg.opp_width : std::max(4, cfg.opp_width - 1)));
            const int eff_m = (ply <= 1) ? std::max(110, cfg.opp_margin_cp) : cfg.opp_margin_cp;
            if (rank == 0 || (rank < eff_w && d_cp <= eff_m)) {
                out.accept_gote    = true;
                out.next_cost_gote = parent_cost_gote + opponent_rank_nll_cost(rank, d_cp);
            }
        }
    }

    return out;
}

inline double cp_to_black_winrate(int black_cp) noexcept {
    return 1.0 / (1.0 + std::exp(-static_cast<double>(black_cp) / 600.0));
}

inline double blend_selfplay_and_eval_winrate(double selfplay_bwr,
                                              int black_cp,
                                              double eval_prior_weight) noexcept {
    const double w = std::clamp(eval_prior_weight, 0.0, 1.0);
    const double p_eval = cp_to_black_winrate(black_cp);
    return std::clamp((1.0 - w) * selfplay_bwr + w * p_eval, 0.0, 1.0);
}

inline double calibrate_book_leaf_winrate(double blended_bwr,
                                          bool has_book_children,
                                          bool terminal_or_pruned,
                                          bool in_sente_rep,
                                          bool in_gote_rep,
                                          double off_rep_penalty) noexcept {
    if (has_book_children || terminal_or_pruned || off_rep_penalty <= 0.0) {
        return std::clamp(blended_bwr, 0.0, 1.0);
    }
    if (in_sente_rep && !in_gote_rep) {
        return std::clamp(blended_bwr + off_rep_penalty, 0.02, 0.98);
    }
    if (!in_sente_rep && in_gote_rep) {
        return std::clamp(blended_bwr - off_rep_penalty, 0.02, 0.98);
    }
    return std::clamp(blended_bwr, 0.0, 1.0);
}

enum BookRepertoireMask : uint8_t {
    BOOK_REP_NONE  = 0,
    BOOK_REP_SENTE = 1,
    BOOK_REP_GOTE  = 2,
    BOOK_REP_BOTH  = 3
};

class WinrateBook {
public:
    void   clear() { table_.clear(); mask_table_.clear(); }
    size_t size() const { return table_.size(); }
    bool   empty() const { return table_.empty(); }

    bool    contains(uint64_t hash) const;
    bool    contains_for_mask(uint64_t hash, uint8_t req_mask) const;
    uint8_t get_repertoire_mask(uint64_t hash) const;
    double  get_black_winrate(uint64_t hash, double fallback = 0.5) const;
    void    put(uint64_t hash, double black_winrate, uint8_t rep_mask = BOOK_REP_BOTH);

    // Load `(hash, black_winrate)` entries from `winrate_book.db`
    bool load(const std::string& path, std::string* err_out = nullptr);

    // Atomically write the entire `(hash, black_winrate)` table to `path`
    bool save_atomic(const std::string& path, std::string* err_out = nullptr) const;

    // Append a single `(hash, black_winrate)` record immediately for live durability
    static bool append_record(const std::string& path, uint64_t hash, double black_winrate);

    // Convert side-to-move winrate [0.0, 1.0] -> centipawns (`600 * ln(p / (1 - p))`)
    static int winrate_to_cp(double stm_winrate);

    // Minimax (alpha-beta) search over positions present in `table_`:
    //   - BLACK maximizes `black_winrate`
    //   - WHITE minimizes `black_winrate` (maximizes `1.0 - black_winrate`)
    // If `board.hash()` is not in `table_`, or has 0 legal continuations in `table_`,
    // returns `in_book = false` so the caller hands off to the regular Shogi AI `.exe`.
    BookMinimaxResult search_minimax(Board& board,
                                     int max_depth = 24,
                                     double max_transposition_drop = 0.35) const;

    const std::unordered_map<uint64_t, double>& entries() const { return table_; }

private:
    std::unordered_map<uint64_t, double>  table_;
    std::unordered_map<uint64_t, uint8_t> mask_table_;
};
