#pragma once
#include "board.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <random>
#include <string>
#include <unordered_map>
#include <vector>

constexpr int BOOK_MATE_EVAL             = 30000; // DB decisive leaf value (+30000 when > +600, -30000 when < -600)
constexpr int BOOK_RULE_MATE_EVAL        = 32000; // On-board checkmate / perpetual-check rule outcome in minimax
constexpr int DEFAULT_BOOK_MINIMAX_DEPTH = 200;   // 200-ply default minimax depth across opening/midgame/endgame DB

// Repertoire ownership bitmask for each child position `ch` in `winrate_book.db`:
//   - `BOOK_REP_SENTE` (1): move into `ch` was selected as Black's `margin=0` best move
//   - `BOOK_REP_GOTE`  (2): move into `ch` was selected as White's `margin=0` best move
//   - `BOOK_REP_NONE`  (0): move into `ch` was explored ONLY as an opponent-diversity branch
//   - `BOOK_REP_BOTH`  (3): root / blessed for both / legacy 2-column `(hash, eval)` DB entry
constexpr uint8_t BOOK_REP_NONE  = 0x00;
constexpr uint8_t BOOK_REP_SENTE = 0x01;
constexpr uint8_t BOOK_REP_GOTE  = 0x02;
constexpr uint8_t BOOK_REP_BOTH  = 0x03;

struct BookMinimaxResult {
    bool              in_book         = false; // true iff current hash is in DB AND has >=1 blessed continuation
    bool              hash_present    = false; // true iff current hash itself exists in DB
    Move              best_move       = MOVE_NONE;
    int               black_eval      = 0;     // backed-up minimax Black-perspective evaluation (cp)
    int               stm_eval        = 0;     // backed-up minimax side-to-move evaluation (cp)
    int               node_black_eval = 0;     // raw recorded Black-perspective evaluation of current node (cp)
    int               score_cp_stm    = 0;     // side-to-move centipawn score for USI GUI graph
    int               reached_depth   = 0;
    uint64_t          visited_nodes   = 0;
    std::vector<Move> pv;
};

// ============================================================================
// Elo Rating & 95% Trinomial-Wilson Confidence Interval Calculator
//   Used by `diversity_bench` to measure exact Elo difference, winrate,
//   95% confidence interval, and Likelihood of Superiority (LOS) of a
//   `(--diversity-cp x, --midgame-margin y)` policy against the base engine.
// ============================================================================
struct EloStats {
    int    wins          = 0;
    int    draws         = 0;
    int    losses        = 0;
    int    games         = 0;
    double winrate       = 0.5;   // empirical mean score (W + 0.5*D) / N in [0.0, 1.0]
    double wr_se         = 0.0;   // trinomial standard error of mean score
    double wr_ci95_lo    = 0.0;   // 95% CI lower bound on winrate
    double wr_ci95_hi    = 1.0;   // 95% CI upper bound on winrate
    double elo_diff      = 0.0;   // point Elo estimate (+inf / -inf on 100% / 0% shutout)
    double elo_ci95_lo   = 0.0;   // 95% CI lower Elo bound (-inf if wr_ci95_lo <= 0)
    double elo_ci95_hi   = 0.0;   // 95% CI upper Elo bound (+inf if wr_ci95_hi >= 1)
    double elo_half_span = 0.0;   // +-Elo half-width when both bounds are finite
    bool   elo_finite    = false; // true iff 0 < winrate < 1
    bool   ci_lo_finite  = false; // true iff wr_ci95_lo > 0
    bool   ci_hi_finite  = false; // true iff wr_ci95_hi < 1
    double los_base      = 0.5;   // P(Base engine > Diverse policy) in [0.0, 1.0]
    double los_diverse   = 0.5;   // P(Diverse policy > Base engine) in [0.0, 1.0]
};

inline double winrate_to_elo_diff(double p) noexcept {
    if (p <= 0.0) return -std::numeric_limits<double>::infinity();
    if (p >= 1.0) return +std::numeric_limits<double>::infinity();
    return 400.0 * std::log10(p / (1.0 - p));
}

inline EloStats compute_elo_stats(int wins, int draws, int losses) noexcept {
    EloStats st{};
    st.wins   = std::max(0, wins);
    st.draws  = std::max(0, draws);
    st.losses = std::max(0, losses);
    st.games  = st.wins + st.draws + st.losses;
    if (st.games <= 0) {
        return st;
    }

    const double n  = static_cast<double>(st.games);
    const double w  = static_cast<double>(st.wins);
    const double d  = static_cast<double>(st.draws);
    const double l  = static_cast<double>(st.losses);
    const double mu = (w + 0.5 * d) / n;
    st.winrate      = std::clamp(mu, 0.0, 1.0);

    const double s2_pop = (w * (1.0 - mu) * (1.0 - mu)
                         + d * (0.5 - mu) * (0.5 - mu)
                         + l * (0.0 - mu) * (0.0 - mu)) / n;
    if (st.games >= 2) {
        const double s2_unbiased = s2_pop * (n / (n - 1.0));
        st.wr_se = std::sqrt(std::max(0.0, s2_unbiased) / n);
    } else {
        st.wr_se = std::sqrt(std::max(0.0, mu * (1.0 - mu)));
    }

    // 95% Trinomial-Wilson score confidence interval (z_{0.975} = 1.959963984540054)
    constexpr double Z95   = 1.959963984540054;
    constexpr double Z95_2 = Z95 * Z95;
    const double center = n * mu + 0.5 * Z95_2;
    const double half   = Z95 * std::sqrt(std::max(0.0, n * s2_pop + 0.25 * Z95_2));
    const double denom  = n + Z95_2;

    st.wr_ci95_lo = std::clamp((center - half) / denom, 0.0, 1.0);
    st.wr_ci95_hi = std::clamp((center + half) / denom, 0.0, 1.0);
    if (st.wins == 0 && st.draws == 0)   st.wr_ci95_lo = 0.0;
    if (st.losses == 0 && st.draws == 0) st.wr_ci95_hi = 1.0;

    st.elo_diff     = winrate_to_elo_diff(st.winrate);
    st.elo_ci95_lo  = winrate_to_elo_diff(st.wr_ci95_lo);
    st.elo_ci95_hi  = winrate_to_elo_diff(st.wr_ci95_hi);
    st.elo_finite   = std::isfinite(st.elo_diff);
    st.ci_lo_finite = std::isfinite(st.elo_ci95_lo);
    st.ci_hi_finite = std::isfinite(st.elo_ci95_hi);
    if (st.ci_lo_finite && st.ci_hi_finite) {
        st.elo_half_span = 0.5 * (st.elo_ci95_hi - st.elo_ci95_lo);
    }

    if (st.wins + st.losses > 0) {
        const double z_los = (l - w) / std::sqrt(w + l);
        st.los_base    = std::clamp(0.5 * (1.0 + std::erf(z_los / 1.4142135623730951)), 0.0, 1.0);
        st.los_diverse = 1.0 - st.los_base;
    }
    return st;
}

// ============================================================================
// Greedy Self-Play Diversity Selector
//   Ensures opponent move diversity during asymmetric self-play book generation
//   while strictly bounding deviation within `opening_margin_cp` / `midgame_margin_cp`.
// ============================================================================
struct GreedyCandidateMove {
    Move     move       = MOVE_NONE;
    uint64_t child_hash = 0;
    int      mover_cp   = 0; // side-to-move POV evaluation in centipawns (higher = better for mover)
    uint32_t visits     = 0; // number of times child_hash was already visited in book / prior lines
};

struct GreedyDiversityConfig {
    int    max_candidates    = 5;    // max top candidate moves considered per ply
    int    opening_margin_cp = 35;   // max allowed eval drop (cp) in opening (ply < opening_plies)
    int    midgame_margin_cp = 20;   // max allowed eval drop (cp) after opening_plies
    int    opening_plies     = 20;   // ply threshold switching from opening_margin_cp to midgame_margin_cp
    double novelty_bonus_cp  = 24.0; // exploration bonus (cp) preferring unvisited/rare branches
    double softmax_temp_cp   = 12.0; // softmax temperature in cp (<= 0 picks deterministic argmax)
};

inline Move select_diverse_greedy_move(
    const std::vector<GreedyCandidateMove>& candidates,
    int ply,
    const GreedyDiversityConfig& cfg,
    uint64_t rng_seed) {

    if (candidates.empty()) return MOVE_NONE;

    int best_cp = candidates.front().mover_cp;
    for (const auto& c : candidates) {
        if (c.mover_cp > best_cp) best_cp = c.mover_cp;
    }

    const int margin_cp = std::max(0, (ply < cfg.opening_plies) ? cfg.opening_margin_cp : cfg.midgame_margin_cp);

    // 1. Hard quality gate: keep ONLY moves within `margin_cp` of `best_cp`
    std::vector<GreedyCandidateMove> eligible;
    eligible.reserve(candidates.size());
    for (const auto& c : candidates) {
        if (c.move != MOVE_NONE && best_cp - c.mover_cp <= margin_cp) {
            eligible.push_back(c);
        }
    }
    if (eligible.empty()) {
        return candidates.front().move;
    }

    std::sort(eligible.begin(), eligible.end(), [](const GreedyCandidateMove& a, const GreedyCandidateMove& b) {
        if (a.mover_cp != b.mover_cp) return a.mover_cp > b.mover_cp;
        return a.child_hash < b.child_hash;
    });
    if (cfg.max_candidates > 0 && eligible.size() > static_cast<size_t>(cfg.max_candidates)) {
        eligible.resize(static_cast<size_t>(cfg.max_candidates));
    }
    if (eligible.size() == 1) {
        return eligible.front().move;
    }

    // 2. Compute novelty-adjusted score for each near-best candidate
    std::vector<double> adj_scores(eligible.size(), 0.0);
    double max_adj = -1e18;
    for (size_t i = 0; i < eligible.size(); ++i) {
        const double novelty = cfg.novelty_bonus_cp / std::sqrt(1.0 + static_cast<double>(eligible[i].visits));
        const double s = static_cast<double>(eligible[i].mover_cp - best_cp) + novelty;
        adj_scores[i] = s;
        if (s > max_adj) max_adj = s;
    }

    if (cfg.softmax_temp_cp <= 0.0) {
        size_t best_idx = 0;
        for (size_t i = 1; i < eligible.size(); ++i) {
            if (adj_scores[i] > adj_scores[best_idx] + 1e-9) best_idx = i;
        }
        return eligible[best_idx].move;
    }

    // 3. Softmax sampling over near-best candidates
    std::vector<double> weights(eligible.size(), 0.0);
    for (size_t i = 0; i < eligible.size(); ++i) {
        const double scaled = std::clamp((adj_scores[i] - max_adj) / cfg.softmax_temp_cp, -30.0, 0.0);
        weights[i] = std::exp(scaled);
    }

    std::mt19937_64 rng(rng_seed);
    std::discrete_distribution<size_t> dist(weights.begin(), weights.end());
    return eligible[dist(rng)].move;
}

// ============================================================================
// WinrateBook: `(Zobrist hash, black_eval[, rep_mask])` Opening Book DB & Minimax
//   Stores Black-perspective centipawn evaluations, +-30000 decisive cutoffs,
//   and asymmetric Sente/Gote repertoire ownership masks so `search_minimax`
//   strictly plays `margin=0` best moves on our turns while defending against
//   all recorded opponent branches.
// ============================================================================
class WinrateBook {
public:
    void   clear() { table_.clear(); sample_counts_.clear(); rep_masks_.clear(); }
    size_t size() const { return table_.size(); }
    bool   empty() const { return table_.empty(); }

    bool     contains(uint64_t hash) const;
    int      get_black_eval(uint64_t hash, int fallback = 0) const;
    uint32_t get_sample_count(uint64_t hash) const;
    uint8_t  get_rep_mask(uint64_t hash) const;
    void     add_rep_mask(uint64_t hash, uint8_t mask);

    // Set `(hash, black_eval)` directly (OR-ing `rep_mask` with any existing repertoire bits)
    void put(uint64_t hash, int black_eval, uint32_t samples = 1, uint8_t rep_mask = BOOK_REP_BOTH);

    // Weighted average merge when combining multiple evaluations of the same hash
    int merge_eval_result(uint64_t hash, int new_black_eval, uint32_t weight = 1, uint8_t rep_mask = BOOK_REP_BOTH);

    // Load `(hash, black_eval[, S|G|B|O])` entries from DB file
    bool load(const std::string& path, std::string* err_out = nullptr);

    // Atomically write the entire `(hash, black_eval[, rep])` table to `path`
    bool save_atomic(const std::string& path, std::string* err_out = nullptr) const;

    // Append a single `(hash, black_eval[, rep])` record immediately for live crash durability
    static bool append_record(const std::string& path, uint64_t hash, int black_eval,
                              uint8_t rep_mask = BOOK_REP_BOTH);

    // Repertoire-aware minimax search strictly within recorded entries in `table_`:
    //   - On root player's turns (`stm == root_stm`), only moves blessed for root player's
    //     repertoire (`BOOK_REP_SENTE` for Black, `BOOK_REP_GOTE` for White) are eligible.
    //   - On opponent's turns (`stm != root_stm`), ALL recorded DB moves are searched so
    //     minimax evaluates against the opponent's strongest reply.
    //   - If `board.hash()` is not in `table_`, or has 0 blessed continuations for `root_stm`,
    //     returns `in_book = false` so `winrate_book_player` hands off to the external engine.
    BookMinimaxResult search_minimax(Board& board,
                                     int max_depth = DEFAULT_BOOK_MINIMAX_DEPTH,
                                     int random_margin_cp = 0,
                                     uint64_t rng_seed = 0) const;

    const std::unordered_map<uint64_t, int>&     entries()   const { return table_; }
    const std::unordered_map<uint64_t, uint8_t>& rep_masks() const { return rep_masks_; }

private:
    std::unordered_map<uint64_t, int>      table_;
    std::unordered_map<uint64_t, uint32_t> sample_counts_;
    std::unordered_map<uint64_t, uint8_t>  rep_masks_;
};
