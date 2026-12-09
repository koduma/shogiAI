// Workaround for MinGW-w64 GCC Bug 65782 / 54412:
// `-march=native` on AVX-512 CPUs emits `.seh_savexmm %xmm16..31` (rejected by GNU as on Win64 SEH)
// and 64-byte ZMM stack spills. Disable AVX-512 on MinGW GCC while keeping full AVX2/FMA/BMI2 active.
#if (defined(_WIN32) && defined(__GNUC__) && !defined(__clang__)) || defined(SHOGIAI_FORCE_NO_AVX512_TEST)
#pragma GCC target("no-avx512f,no-avx512vl,no-avx512bw,no-avx512dq,no-avx512cd")
#ifndef SHOGIAI_NO_AVX512
#define SHOGIAI_NO_AVX512 1
#endif
#endif
#include "winrate_book.hpp"
#include "movegen.hpp"
#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <random>
#include <sstream>
#include <utility>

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

int clamp_book_eval(long long v) noexcept {
    if (v > BOOK_RULE_MATE_EVAL)  return BOOK_RULE_MATE_EVAL;
    if (v < -BOOK_RULE_MATE_EVAL) return -BOOK_RULE_MATE_EVAL;
    return static_cast<int>(v);
}

} // namespace

bool WinrateBook::contains(uint64_t hash) const {
    return table_.find(hash) != table_.end();
}

int WinrateBook::get_black_eval(uint64_t hash, int fallback) const {
    const auto it = table_.find(hash);
    return (it != table_.end()) ? it->second : fallback;
}

uint32_t WinrateBook::get_sample_count(uint64_t hash) const {
    const auto it = sample_counts_.find(hash);
    return (it != sample_counts_.end()) ? it->second : 0u;
}

void WinrateBook::put(uint64_t hash, int black_eval, uint32_t samples) {
    table_[hash]         = clamp_book_eval(black_eval);
    sample_counts_[hash] = std::max<uint32_t>(1u, samples);
}

int WinrateBook::merge_eval_result(uint64_t hash, int new_black_eval, uint32_t weight) {
    const int clamped_new = clamp_book_eval(new_black_eval);
    const uint32_t add_n = std::max<uint32_t>(1u, weight);
    const auto it = table_.find(hash);
    if (it == table_.end()) {
        table_[hash]         = clamped_new;
        sample_counts_[hash] = add_n;
        return clamped_new;
    }
    const uint32_t prev_n = std::max<uint32_t>(1u, get_sample_count(hash));
    const uint64_t tot_n  = static_cast<uint64_t>(prev_n) + static_cast<uint64_t>(add_n);
    const double numer    = static_cast<double>(it->second) * static_cast<double>(prev_n)
                          + static_cast<double>(clamped_new) * static_cast<double>(add_n);
    const int merged      = clamp_book_eval(std::llround(numer / static_cast<double>(tot_n)));
    it->second            = merged;
    sample_counts_[hash]  = static_cast<uint32_t>(std::min<uint64_t>(tot_n, UINT32_MAX));
    return merged;
}

bool WinrateBook::load(const std::string& path, std::string* err_out) {
    std::ifstream ifs(path);
    if (!ifs.is_open()) {
        if (err_out) *err_out = "Cannot open book file: " + path;
        return false;
    }

    table_.clear();
    sample_counts_.clear();
    std::string line;
    size_t line_no = 0;
    while (std::getline(ifs, line)) {
        ++line_no;
        if (!line.empty() && line.back() == '\r') line.pop_back();

        size_t s = 0;
        while (s < line.size() && std::isspace(static_cast<unsigned char>(line[s]))) ++s;
        if (s >= line.size() || line[s] == '#') continue;
        if (line[s] == '(') ++s;

        size_t e = line.size();
        while (e > s && std::isspace(static_cast<unsigned char>(line[e - 1]))) --e;
        if (e > s && line[e - 1] == ')') --e;
        if (e <= s) continue;

        std::string body = line.substr(s, e - s);
        for (char& c : body) {
            if (c == ',' || c == '\t') c = ' ';
        }

        std::istringstream iss(body);
        std::string h_tok, eval_tok;
        if (!(iss >> h_tok >> eval_tok)) continue;

        try {
            uint64_t h = 0;
            size_t h_idx = 0;
            if (h_tok.size() > 2 && h_tok[0] == '0' && (h_tok[1] == 'x' || h_tok[1] == 'X')) {
                h = std::stoull(h_tok.substr(2), &h_idx, 16);
                if (h_idx != h_tok.size() - 2) throw std::invalid_argument("bad hex hash");
            } else {
                h = std::stoull(h_tok, &h_idx, 0);
                if (h_idx != h_tok.size()) throw std::invalid_argument("bad hash");
            }

            size_t v_idx = 0;
            int eval_cp = 0;
            if (eval_tok.find('.') == std::string::npos &&
                eval_tok.find('e') == std::string::npos &&
                eval_tok.find('E') == std::string::npos) {
                const long long parsed = std::stoll(eval_tok, &v_idx, 10);
                if (v_idx != eval_tok.size()) throw std::invalid_argument("bad int eval");
                eval_cp = clamp_book_eval(parsed);
            } else {
                const double d = std::stod(eval_tok, &v_idx);
                if (v_idx != eval_tok.size() || !std::isfinite(d)) throw std::invalid_argument("bad float eval");
                eval_cp = clamp_book_eval(std::llround(d));
            }

            table_[h]         = eval_cp;
            sample_counts_[h] = 1u;
        } catch (...) {
            if (err_out) {
                std::ostringstream oss;
                oss << "Parse error in " << path << " at line " << line_no;
                *err_out = oss.str();
            }
            return false;
        }
    }
    return true;
}

bool WinrateBook::save_atomic(const std::string& path, std::string* err_out) const {
    const std::string tmp_path = path + ".tmp";
    {
        std::ofstream ofs(tmp_path, std::ios::binary | std::ios::trunc);
        if (!ofs.is_open()) {
            if (err_out) *err_out = "Cannot write temporary book file: " + tmp_path;
            return false;
        }
        ofs << "# ShogiAI Evaluation Book DB (hash,black_eval)\n";
        std::vector<std::pair<uint64_t, int>> sorted_rows(table_.begin(), table_.end());
        std::sort(sorted_rows.begin(), sorted_rows.end(),
                  [](const auto& a, const auto& b) { return a.first < b.first; });

        for (const auto& kv : sorted_rows) {
            ofs << "0x" << std::hex << std::setw(16) << std::setfill('0') << kv.first
                << std::dec << "," << kv.second << "\n";
        }
        ofs.flush();
        if (!ofs.good()) {
            if (err_out) *err_out = "Flush failed on: " + tmp_path;
            return false;
        }
    }

#if defined(_WIN32)
    if (!MoveFileExA(tmp_path.c_str(), path.c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) {
        if (err_out) *err_out = "MoveFileExA failed replacing: " + path;
        return false;
    }
#else
    if (std::rename(tmp_path.c_str(), path.c_str()) != 0) {
        if (err_out) *err_out = "rename() failed replacing: " + path;
        return false;
    }
#endif
    return true;
}

bool WinrateBook::append_record(const std::string& path, uint64_t hash, int black_eval) {
    std::ofstream ofs(path, std::ios::binary | std::ios::app);
    if (!ofs.is_open()) return false;
    std::ostringstream oss;
    oss << "0x" << std::hex << std::setw(16) << std::setfill('0') << hash
        << std::dec << "," << clamp_book_eval(black_eval) << "\n";
    ofs << oss.str();
    ofs.flush();
    return ofs.good();
}

namespace {

struct MemoKey {
    uint64_t hash;
    int      rem_depth;
    bool operator==(const MemoKey& o) const {
        return hash == o.hash && rem_depth == o.rem_depth;
    }
};

struct MemoKeyHash {
    size_t operator()(const MemoKey& k) const {
        return static_cast<size_t>(k.hash ^ (static_cast<uint64_t>(k.rem_depth) * 0x9E3779B97F4A7C15ULL));
    }
};

struct MemoVal {
    int               black_eval    = 0;
    std::vector<Move> pv{};
    bool              cycle_tainted = false;
};

struct MinimaxCtx {
    const WinrateBook& book;
    uint64_t           visited_nodes = 0;
    std::vector<uint64_t> path_stack{};
    std::unordered_map<MemoKey, MemoVal, MemoKeyHash> exact_memo{};
    explicit MinimaxCtx(const WinrateBook& b) : book(b) {}
};

bool is_better_minimax_move(bool is_black,
                            int cand_beval, int cand_imm, size_t cand_pv_len,
                            int best_beval, int best_imm, size_t best_pv_len,
                            bool has_best) {
    if (!has_best) return true;
    if (is_black) {
        if (cand_beval != best_beval) return cand_beval > best_beval;
        if (cand_imm != best_imm)     return cand_imm > best_imm;
        if (best_pv_len > 0 && cand_pv_len != best_pv_len) {
            if (cand_beval >= BOOK_MATE_EVAL - 1000) return cand_pv_len < best_pv_len;
            return cand_pv_len > best_pv_len;
        }
    } else {
        if (cand_beval != best_beval) return cand_beval < best_beval;
        if (cand_imm != best_imm)     return cand_imm < best_imm;
        if (best_pv_len > 0 && cand_pv_len != best_pv_len) {
            if (cand_beval <= -(BOOK_MATE_EVAL - 1000)) return cand_pv_len < best_pv_len;
            return cand_pv_len > best_pv_len;
        }
    }
    return false;
}

// Minimax over `book` with GHI-safe DAG memoization and repetition/cycle safety
MemoVal book_minimax_rec(MinimaxCtx& ctx, Board& board, int rem_depth, int ply_from_root) {
    ++ctx.visited_nodes;
    const uint64_t h = board.hash();
    const int rule_mate_here = BOOK_RULE_MATE_EVAL - std::min(999, ply_from_root);

    const RepetitionResult rep = board.repetition_result();
    if (rep == RepetitionResult::DRAW) {
        return {0, {}, true};
    } else if (rep == RepetitionResult::SIDE_TO_MOVE_WINS) {
        return {board.side_to_move() == BLACK ? +rule_mate_here : -rule_mate_here, {}, true};
    } else if (rep == RepetitionResult::SIDE_TO_MOVE_LOSES) {
        return {board.side_to_move() == BLACK ? -rule_mate_here : +rule_mate_here, {}, true};
    }
    if (std::find(ctx.path_stack.begin(), ctx.path_stack.end(), h) != ctx.path_stack.end()) {
        return {0, {}, true};
    }

    const MemoKey mk{h, rem_depth};
    const auto mit = ctx.exact_memo.find(mk);
    if (mit != ctx.exact_memo.end()) {
        return mit->second;
    }

    const int self_beval = ctx.book.get_black_eval(h, 0);
    if (rem_depth <= 0) {
        return {self_beval, {}, false};
    }

    MoveList legal;
    generate_legal_moves(board, legal);
    if (legal.empty()) {
        const int mate_beval = (board.side_to_move() == BLACK) ? -rule_mate_here : +rule_mate_here;
        return {mate_beval, {}, false};
    }

    std::vector<std::pair<Move, int>> book_children;
    book_children.reserve(static_cast<size_t>(legal.size()));
    for (int i = 0; i < legal.size(); ++i) {
        const Move m = legal[i];
        board.do_move(m, false);
        const uint64_t ch = board.hash();
        if (ctx.book.contains(ch)) {
            book_children.push_back({m, ctx.book.get_black_eval(ch, 0)});
        }
        board.undo_move(m);
    }

    if (book_children.empty()) {
        return {self_beval, {}, false};
    }

    const bool is_black = (board.side_to_move() == BLACK);
    std::sort(book_children.begin(), book_children.end(),
              [is_black](const auto& a, const auto& b) {
                  return is_black ? (a.second > b.second) : (a.second < b.second);
              });

    ctx.path_stack.push_back(h);

    int  best_beval  = is_black ? -(BOOK_RULE_MATE_EVAL + 1) : +(BOOK_RULE_MATE_EVAL + 1);
    int  best_imm    = best_beval;
    bool has_best    = false;
    bool any_tainted = false;
    std::vector<Move> best_pv;

    for (const auto& cand : book_children) {
        const Move m        = cand.first;
        const int  imm_eval = cand.second;

        board.do_move(m);
        MemoVal child_val = book_minimax_rec(ctx, board, rem_depth - 1, ply_from_root + 1);
        board.undo_move(m);

        if (child_val.cycle_tainted) any_tainted = true;

        if (is_better_minimax_move(is_black,
                                   child_val.black_eval, imm_eval, child_val.pv.size() + 1,
                                   best_beval, best_imm, best_pv.size(),
                                   has_best)) {
            has_best   = true;
            best_beval = child_val.black_eval;
            best_imm   = imm_eval;
            best_pv.clear();
            best_pv.push_back(m);
            for (Move pm : child_val.pv) best_pv.push_back(pm);
        }
    }

    ctx.path_stack.pop_back();

    MemoVal out{best_beval, std::move(best_pv), any_tainted};
    if (!any_tainted && (ctx.path_stack.empty() || ctx.exact_memo.size() < 200'000)) {
        ctx.exact_memo.emplace(mk, out);
    }
    return out;
}

} // namespace

BookMinimaxResult WinrateBook::search_minimax(Board& board,
                                              int max_depth,
                                              int random_margin_cp,
                                              uint64_t rng_seed) const {
    BookMinimaxResult res{};
    const uint64_t root_hash = board.hash();
    if (!contains(root_hash)) {
        return res;
    }

    res.hash_present    = true;
    res.node_black_eval = get_black_eval(root_hash, 0);

    MoveList legal;
    generate_legal_moves(board, legal);
    if (legal.empty()) {
        return res;
    }

    std::vector<std::pair<Move, int>> root_children;
    root_children.reserve(static_cast<size_t>(legal.size()));
    for (int i = 0; i < legal.size(); ++i) {
        const Move m = legal[i];
        board.do_move(m, false);
        const uint64_t ch = board.hash();
        if (contains(ch)) {
            root_children.push_back({m, get_black_eval(ch, 0)});
        }
        board.undo_move(m);
    }

    if (root_children.empty()) {
        // Current hash is a leaf in the DB with 0 recorded continuations -> hand off to external engine
        return res;
    }

    const int clamped_depth = std::clamp(max_depth, 1, 256);
    const Color stm = board.side_to_move();
    const bool is_black = (stm == BLACK);

    MinimaxCtx ctx(*this);
    ++ctx.visited_nodes; // count root
    ctx.path_stack.push_back(root_hash);

    struct RootCand {
        Move              move;
        int               black_eval;
        int               stm_eval;
        int               imm_black_eval;
        std::vector<Move> pv;
    };
    std::vector<RootCand> scored;
    scored.reserve(root_children.size());

    for (const auto& rc : root_children) {
        const Move m = rc.first;
        board.do_move(m);
        MemoVal cv = book_minimax_rec(ctx, board, clamped_depth - 1, 1);
        board.undo_move(m);

        std::vector<Move> full_pv;
        full_pv.reserve(cv.pv.size() + 1);
        full_pv.push_back(m);
        for (Move pm : cv.pv) full_pv.push_back(pm);

        const int stm_cp = is_black ? cv.black_eval : -cv.black_eval;
        scored.push_back(RootCand{
            m, cv.black_eval, stm_cp, rc.second, std::move(full_pv)
        });
    }
    ctx.path_stack.pop_back();
    res.visited_nodes = ctx.visited_nodes;

    if (scored.empty()) {
        return res;
    }

    std::sort(scored.begin(), scored.end(), [&](const RootCand& a, const RootCand& b) {
        return is_better_minimax_move(is_black,
                                      a.black_eval, a.imm_black_eval, a.pv.size(),
                                      b.black_eval, b.imm_black_eval, b.pv.size(),
                                      true);
    });

    size_t pick_idx = 0;
    if (random_margin_cp > 0 && rng_seed != 0 && scored.size() > 1) {
        const int best_cp = scored.front().stm_eval;
        std::vector<double> weights;
        for (const auto& sc : scored) {
            const int drop = best_cp - sc.stm_eval;
            if (drop <= random_margin_cp) {
                weights.push_back(std::exp(-static_cast<double>(std::max(0, drop)) / 8.0));
            } else {
                break;
            }
        }
        if (weights.size() > 1) {
            std::mt19937_64 rng(rng_seed ^ root_hash);
            std::discrete_distribution<size_t> dist(weights.begin(), weights.end());
            pick_idx = dist(rng);
        }
    }

    RootCand& chosen  = scored[pick_idx];
    res.in_book       = true;
    res.best_move     = chosen.move;
    res.black_eval    = chosen.black_eval;
    res.stm_eval      = chosen.stm_eval;
    res.score_cp_stm  = chosen.stm_eval;
    res.reached_depth = static_cast<int>(chosen.pv.size());
    res.pv            = std::move(chosen.pv);
    return res;
}
