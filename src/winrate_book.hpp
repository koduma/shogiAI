#pragma once
#include "board.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <random>
#include <string>
#include <unordered_map>
#include <vector>

struct BookMinimaxResult {
    bool              in_book       = false; // true iff current hash is in DB AND has >=1 book continuation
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

// ============================================================================
// Greedy Self-Play Diversity Selector
//   Ensures move diversity during greedy self-play line generation while
//   strictly bounding strength loss within `opening_margin_cp` / `midgame_margin_cp`.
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
    //    ("even if slightly weaker, ensure move diversity" -- never allow large blunders!)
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

inline double cp_to_black_winrate(int black_cp) noexcept {
    return 1.0 / (1.0 + std::exp(-static_cast<double>(black_cp) / 600.0));
}

// ============================================================================
// WinrateBook: `(Zobrist hash, black_winrate)` Opening Book DB & Minimax Search
// ============================================================================
class WinrateBook {
public:
    void   clear() { table_.clear(); sample_counts_.clear(); }
    size_t size() const { return table_.size(); }
    bool   empty() const { return table_.empty(); }

    bool     contains(uint64_t hash) const;
    double   get_black_winrate(uint64_t hash, double fallback = 0.5) const;
    uint32_t get_sample_count(uint64_t hash) const;

    // Set `(hash, black_winrate)` directly
    void put(uint64_t hash, double black_winrate, uint32_t samples = 1);

    // Running weighted average merge when re-evaluating an existing hash with new self-play games
    double merge_selfplay_result(uint64_t hash, double new_black_winrate, uint32_t new_games);

    // Load `(hash, black_winrate)` entries from `winrate_book.db`
    bool load(const std::string& path, std::string* err_out = nullptr);

    // Atomically write the entire `(hash, black_winrate)` table to `path`
    bool save_atomic(const std::string& path, std::string* err_out = nullptr) const;

    // Append a single `(hash, black_winrate)` record immediately for live crash durability
    static bool append_record(const std::string& path, uint64_t hash, double black_winrate);

    // Convert side-to-move winrate [0.0, 1.0] -> centipawns (`600 * ln(p / (1 - p))`)
    static int winrate_to_cp(double stm_winrate);

    // Minimax search over recorded `(hash, black_winrate)` entries in `table_`:
    //   - BLACK maximizes `black_winrate`
    //   - WHITE minimizes `black_winrate` (maximizes `1.0 - black_winrate`)
    // If `board.hash()` is not in `table_`, or has 0 legal continuations in `table_`,
    // returns `in_book = false` so `winrate_book_player` hands off to the external Shogi engine.
    BookMinimaxResult search_minimax(Board& board,
                                     int max_depth = 32,
                                     int random_margin_cp = 0,
                                     uint64_t rng_seed = 0) const;

    const std::unordered_map<uint64_t, double>& entries() const { return table_; }

private:
    std::unordered_map<uint64_t, double>   table_;
    std::unordered_map<uint64_t, uint32_t> sample_counts_;
};
