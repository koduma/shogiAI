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
#include <climits>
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

int apply_book_cutoff(int raw_black_eval, int threshold_cp) noexcept {
    if (threshold_cp > 0) {
        if (raw_black_eval > threshold_cp)  return +BOOK_MATE_EVAL;
        if (raw_black_eval < -threshold_cp) return -BOOK_MATE_EVAL;
    }
    return clamp_book_eval(raw_black_eval);
}

int compute_child_stored_black_eval(Board& child_b, int raw_black_eval, int threshold_cp) {
    const RepetitionResult crep = child_b.repetition_result();
    if (crep == RepetitionResult::DRAW) {
        return 0;
    }
    if (crep == RepetitionResult::SIDE_TO_MOVE_WINS) {
        return (child_b.side_to_move() == BLACK) ? +BOOK_MATE_EVAL : -BOOK_MATE_EVAL;
    }
    if (crep == RepetitionResult::SIDE_TO_MOVE_LOSES) {
        return (child_b.side_to_move() == BLACK) ? -BOOK_MATE_EVAL : +BOOK_MATE_EVAL;
    }
    MoveList clegal;
    generate_legal_moves(child_b, clegal);
    if (clegal.empty()) {
        return (child_b.side_to_move() == BLACK) ? -BOOK_MATE_EVAL : +BOOK_MATE_EVAL;
    }
    return apply_book_cutoff(raw_black_eval, threshold_cp);
}

int compute_direct_node_black_eval(const Board& node_b,
                                   const PvBestEvalQueryResult& vr,
                                   int threshold_cp) noexcept {
    if (vr.is_declare_win) {
        return (node_b.side_to_move() == BLACK) ? +BOOK_MATE_EVAL : -BOOK_MATE_EVAL;
    }
    if (vr.is_resign || vr.best_move == MOVE_NONE) {
        return (node_b.side_to_move() == BLACK) ? -BOOK_MATE_EVAL : +BOOK_MATE_EVAL;
    }
    return apply_book_cutoff(vr.raw_black_eval, threshold_cp);
}

const char* rep_mask_suffix(uint8_t mask) noexcept {
    const uint8_t m = static_cast<uint8_t>(mask & BOOK_REP_BOTH);
    if (m == BOOK_REP_SENTE) return ",S";
    if (m == BOOK_REP_GOTE)  return ",G";
    if (m == BOOK_REP_NONE)  return ",O";
    return ""; // BOOK_REP_BOTH -> clean 2-column `(hash,black_eval)`
}

bool parse_rep_mask_token(const std::string& tok, uint8_t& out_mask) noexcept {
    if (tok.empty()) {
        out_mask = BOOK_REP_BOTH;
        return true;
    }
    if (tok == "S" || tok == "s" || tok == "1") { out_mask = BOOK_REP_SENTE; return true; }
    if (tok == "G" || tok == "g" || tok == "2") { out_mask = BOOK_REP_GOTE;  return true; }
    if (tok == "B" || tok == "b" || tok == "3" || tok == "SG" || tok == "GS") {
        out_mask = BOOK_REP_BOTH;
        return true;
    }
    if (tok == "O" || tok == "o" || tok == "0") { out_mask = BOOK_REP_NONE;  return true; }
    return false;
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

uint8_t WinrateBook::get_rep_mask(uint64_t hash) const {
    const auto it = rep_masks_.find(hash);
    return (it != rep_masks_.end()) ? it->second : BOOK_REP_BOTH;
}

void WinrateBook::add_rep_mask(uint64_t hash, uint8_t mask) {
    const uint8_t clean = static_cast<uint8_t>(mask & BOOK_REP_BOTH);
    const auto it = rep_masks_.find(hash);
    if (it != rep_masks_.end()) {
        if ((it->second & clean) != clean) {
            it->second = static_cast<uint8_t>(it->second | clean);
            invalidate_runtime_cache();
        }
    } else if (contains(hash)) {
        rep_masks_[hash] = clean;
        invalidate_runtime_cache();
    }
}

void WinrateBook::put(uint64_t hash, int black_eval, uint32_t samples, uint8_t rep_mask) {
    const uint8_t clean_mask = static_cast<uint8_t>(rep_mask & BOOK_REP_BOTH);
    const auto rit = rep_masks_.find(hash);
    const uint8_t merged_mask = (rit != rep_masks_.end())
        ? static_cast<uint8_t>(rit->second | clean_mask)
        : clean_mask;

    table_[hash]         = clamp_book_eval(black_eval);
    sample_counts_[hash] = std::max<uint32_t>(1u, samples);
    rep_masks_[hash]     = merged_mask;
    invalidate_runtime_cache();
}

int WinrateBook::merge_eval_result(uint64_t hash, int new_black_eval, uint32_t weight, uint8_t rep_mask) {
    const int clamped_new = clamp_book_eval(new_black_eval);
    const uint32_t add_n = std::max<uint32_t>(1u, weight);
    const uint8_t clean_mask = static_cast<uint8_t>(rep_mask & BOOK_REP_BOTH);
    const auto it = table_.find(hash);
    invalidate_runtime_cache();
    if (it == table_.end()) {
        table_[hash]         = clamped_new;
        sample_counts_[hash] = add_n;
        rep_masks_[hash]     = clean_mask;
        return clamped_new;
    }
    const uint32_t prev_n = std::max<uint32_t>(1u, get_sample_count(hash));
    const uint64_t tot_n  = static_cast<uint64_t>(prev_n) + static_cast<uint64_t>(add_n);
    const double numer    = static_cast<double>(it->second) * static_cast<double>(prev_n)
                          + static_cast<double>(clamped_new) * static_cast<double>(add_n);
    const int merged      = clamp_book_eval(std::llround(numer / static_cast<double>(tot_n)));
    it->second            = merged;
    sample_counts_[hash]  = static_cast<uint32_t>(std::min<uint64_t>(tot_n, UINT32_MAX));
    rep_masks_[hash]      = static_cast<uint8_t>(get_rep_mask(hash) | clean_mask);
    return merged;
}

const WinrateBook::CachedNodeMeta&
WinrateBook::get_cached_node_meta(Board& board, uint64_t h) const {
    const auto it = node_meta_cache_.find(h);
    if (it != node_meta_cache_.end()) {
        return it->second;
    }
    CachedNodeMeta meta{};
    meta.stm = board.side_to_move();
    MoveList legal;
    generate_legal_moves(board, legal);
    if (legal.empty()) {
        meta.is_checkmate = true;
    } else {
        for (int i = 0; i < legal.size(); ++i) {
            const Move m = legal[i];
            board.do_move(m, false);
            const uint64_t ch = board.hash();
            if (table_.find(ch) != table_.end()) {
                meta.edges.push_back(CachedBookEdge{m, ch});
            }
            board.undo_move(m);
        }
    }
    return node_meta_cache_.emplace(h, std::move(meta)).first->second;
}

bool WinrateBook::load(const std::string& path, std::string* err_out) {
    std::ifstream ifs(path);
    if (!ifs.is_open()) {
        if (err_out) *err_out = "Cannot open book file: " + path;
        return false;
    }

    table_.clear();
    sample_counts_.clear();
    rep_masks_.clear();
    invalidate_runtime_cache();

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
        std::string h_tok, eval_tok, rep_tok;
        if (!(iss >> h_tok >> eval_tok)) continue;
        iss >> rep_tok;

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

            uint8_t rmask = BOOK_REP_BOTH;
            if (!parse_rep_mask_token(rep_tok, rmask)) {
                throw std::invalid_argument("bad rep token");
            }

            const auto rit = rep_masks_.find(h);
            const uint8_t final_mask = (rit != rep_masks_.end())
                ? static_cast<uint8_t>(rit->second | rmask)
                : rmask;

            table_[h]         = eval_cp;
            sample_counts_[h] = 1u;
            rep_masks_[h]     = final_mask;
        } catch (...) {
            if (err_out) {
                std::ostringstream oss;
                oss << "Parse error in " << path << " at line " << line_no;
                *err_out = oss.str();
            }
            return false;
        }
    }
    node_meta_cache_.reserve(table_.size());
    solved_cache_.reserve(table_.size());
    return true;
}

bool WinrateBook::save_atomic(const std::string& path, std::string* err_out) const {
    const std::string tmp_path = path + ".tmp";
    {
        std::ofstream ofs(tmp_path, std::ios::binary | std::ios::trunc);
        if (!ofs.is_open()) {
            if (err_out) *err_out = "Cannot open temporary book file for write: " + tmp_path;
            return false;
        }

        std::vector<std::pair<uint64_t, int>> sorted(table_.begin(), table_.end());
        std::sort(sorted.begin(), sorted.end(), [](const auto& a, const auto& b) {
            return a.first < b.first;
        });

        for (const auto& kv : sorted) {
            ofs << "0x" << std::hex << std::setw(16) << std::setfill('0') << kv.first
                << std::dec << "," << kv.second
                << rep_mask_suffix(get_rep_mask(kv.first)) << "\n";
        }
        ofs.flush();
        if (!ofs.good()) {
            if (err_out) *err_out = "I/O flush failed while writing: " + tmp_path;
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

bool WinrateBook::append_record(const std::string& path, uint64_t hash, int black_eval, uint8_t rep_mask) {
    std::ofstream ofs(path, std::ios::binary | std::ios::app);
    if (!ofs.is_open()) return false;
    std::ostringstream oss;
    oss << "0x" << std::hex << std::setw(16) << std::setfill('0') << hash
        << std::dec << "," << clamp_book_eval(black_eval) << rep_mask_suffix(rep_mask) << "\n";
    ofs << oss.str();
    ofs.flush();
    return ofs.good();
}

namespace {

int compute_selection_rank_beval(bool is_black, bool is_our_turn,
                                 int black_eval, size_t pv_len,
                                 bool ends_in_cycle, int depth_bonus_cp) {
    if (!is_our_turn || depth_bonus_cp <= 0 || ends_in_cycle) return black_eval;
    const int stm_cp = is_black ? black_eval : -black_eval;
    if (stm_cp < -90 || std::abs(stm_cp) >= BOOK_MATE_EVAL - 1000) return black_eval;
    const int bonus = depth_bonus_cp * std::min<int>(static_cast<int>(pv_len), 56);
    return is_black ? (black_eval + bonus) : (black_eval - bonus);
}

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

struct SccSolverCtx {
    const WinrateBook& book;
    Color              us_color;
    uint8_t            our_rep_bit;
    int                draw_black_eval;
    int                depth_bonus_cp;
    int                max_depth;
    uint64_t           visited_nodes = 0;

    std::unordered_map<uint64_t, WinrateBook::SolvedNodeVal>&        solved;
    std::unordered_map<uint64_t, int>                                disc;
    std::unordered_map<uint64_t, int>                                low;
    std::unordered_set<uint64_t>                                     on_stack;
    std::vector<uint64_t>                                            tarjan_stack;
    std::unordered_map<uint64_t, const WinrateBook::CachedNodeMeta*> meta_ptr;
    int                                                              timer = 0;

    SccSolverCtx(const WinrateBook& b, Color us, uint8_t rep_bit, int draw_beval,
                 int dbonus_cp, int max_d,
                 std::unordered_map<uint64_t, WinrateBook::SolvedNodeVal>& sol)
        : book(b), us_color(us), our_rep_bit(rep_bit),
          draw_black_eval(draw_beval), depth_bonus_cp(dbonus_cp),
          max_depth(max_d), solved(sol) {
        tarjan_stack.reserve(256);
    }
};

void solve_scc_component(SccSolverCtx& ctx, const std::vector<uint64_t>& comp) {
    if (comp.size() == 1) {
        const uint64_t u = comp[0];
        const auto* mp = ctx.meta_ptr[u];
        const Color stm = mp->stm;
        const bool is_black    = (stm == BLACK);
        const bool is_our_turn = (stm == ctx.us_color);

        if (mp->is_checkmate) {
            const int mate_beval = is_black ? -BOOK_RULE_MATE_EVAL : +BOOK_RULE_MATE_EVAL;
            ctx.solved[u] = {mate_beval, mate_beval, mate_beval, MOVE_NONE, 0, 0, false};
            return;
        }

        WinrateBook::SolvedNodeVal best{};
        bool has_best = false;
        for (const auto& ed : mp->edges) {
            if (is_our_turn && (ctx.book.get_rep_mask(ed.child_hash) & ctx.our_rep_bit) == 0) {
                continue;
            }
            const int imm_eval = ctx.book.get_black_eval(ed.child_hash, 0);
            int child_beval = ctx.draw_black_eval;
            uint16_t child_pv_len = 0;
            bool child_cyc = true;
            if (ed.child_hash != u) {
                const auto sit = ctx.solved.find(ed.child_hash);
                if (sit != ctx.solved.end()) {
                    child_beval  = sit->second.black_eval;
                    child_pv_len = sit->second.pv_len;
                    child_cyc    = sit->second.pv_ends_in_cycle;
                } else {
                    child_beval  = imm_eval;
                    child_pv_len = 0;
                    child_cyc    = false;
                }
            }
            const size_t cand_len = static_cast<size_t>(child_pv_len) + 1;
            const int cand_rank = compute_selection_rank_beval(
                is_black, is_our_turn, child_beval, cand_len, child_cyc, ctx.depth_bonus_cp);

            if (is_better_minimax_move(is_black,
                                       cand_rank, imm_eval, cand_len,
                                       best.rank_beval, best.imm_eval, best.pv_len,
                                       has_best)) {
                has_best              = true;
                best.black_eval       = child_beval;
                best.rank_beval       = cand_rank;
                best.imm_eval         = imm_eval;
                best.best_move        = ed.move;
                best.best_child_hash  = ed.child_hash;
                best.pv_len           = static_cast<uint16_t>(std::min<size_t>(cand_len, 65534));
                best.pv_ends_in_cycle = child_cyc;
            }
        }
        if (!has_best) {
            const int self_ev = ctx.book.get_black_eval(u, 0);
            ctx.solved[u] = {self_ev, self_ev, self_ev, MOVE_NONE, 0, 0, false};
        } else {
            ctx.solved[u] = best;
        }
        return;
    }

    const size_t n = comp.size();
    std::unordered_map<uint64_t, int> comp_index;
    comp_index.reserve(n * 2);
    for (size_t idx = 0; idx < n; ++idx) {
        comp_index[comp[idx]] = static_cast<int>(idx);
    }

    struct SccEdge {
        Move     move;
        uint64_t child_hash;
        int      child_idx; // >= 0 if inside this SCC, -1 if external
        int      imm_eval;
        int      ext_beval;
        uint16_t ext_pv_len;
        bool     ext_cyc;
    };

    struct SccNodeInfo {
        bool     is_black;
        bool     is_our_turn;
        int      self_eval;
        uint32_t edge_begin;
        uint32_t edge_end;
    };

    std::vector<SccNodeInfo> nodes(n);
    std::vector<SccEdge>     flat_edges;
    flat_edges.reserve(n * 4);
    std::vector<WinrateBook::SolvedNodeVal> cur_vals(n);
    std::vector<WinrateBook::SolvedNodeVal> next_vals(n);

    for (size_t idx = 0; idx < n; ++idx) {
        const uint64_t u = comp[idx];
        const auto* mp = ctx.meta_ptr[u];
        const bool is_black    = (mp->stm == BLACK);
        const bool is_our_turn = (mp->stm == ctx.us_color);
        const int rank_draw = compute_selection_rank_beval(
            is_black, is_our_turn, ctx.draw_black_eval, 0, true, ctx.depth_bonus_cp);
        cur_vals[idx] = {ctx.draw_black_eval, rank_draw, ctx.draw_black_eval, MOVE_NONE, 0, 0, true};

        const uint32_t eb = static_cast<uint32_t>(flat_edges.size());
        for (const auto& ed : mp->edges) {
            if (is_our_turn && (ctx.book.get_rep_mask(ed.child_hash) & ctx.our_rep_bit) == 0) {
                continue;
            }
            const int imm_eval = ctx.book.get_black_eval(ed.child_hash, 0);
            const auto cit = comp_index.find(ed.child_hash);
            if (cit != comp_index.end()) {
                flat_edges.push_back(SccEdge{ed.move, ed.child_hash, cit->second, imm_eval, 0, 0, true});
            } else {
                const auto sit = ctx.solved.find(ed.child_hash);
                int      ext_beval  = imm_eval;
                uint16_t ext_pv_len = 0;
                bool     ext_cyc    = false;
                if (sit != ctx.solved.end()) {
                    ext_beval  = sit->second.black_eval;
                    ext_pv_len = sit->second.pv_len;
                    ext_cyc    = sit->second.pv_ends_in_cycle;
                }
                flat_edges.push_back(SccEdge{ed.move, ed.child_hash, -1, imm_eval, ext_beval, ext_pv_len, ext_cyc});
            }
        }
        const uint32_t ee = static_cast<uint32_t>(flat_edges.size());
        nodes[idx] = {is_black, is_our_turn, ctx.book.get_black_eval(u, 0), eb, ee};
    }

    // Cap iterations and avoid incrementing pv_len along internal SCC edges so cycles
    // cannot pump pv_len infinitely (which caused O(|SCC|^2) non-convergence & false depth_bonus).
    const size_t max_iters = std::min<size_t>(n + 8, 64);
    for (size_t iter = 0; iter < max_iters; ++iter) {
        bool changed = false;
        for (size_t idx = 0; idx < n; ++idx) {
            const auto& ni = nodes[idx];
            WinrateBook::SolvedNodeVal best{};
            bool has_best = false;

            for (uint32_t ei = ni.edge_begin; ei < ni.edge_end; ++ei) {
                const auto& e = flat_edges[ei];
                int      child_beval  = e.ext_beval;
                uint16_t child_pv_len = e.ext_pv_len;
                bool     child_cyc    = e.ext_cyc;
                if (e.child_idx >= 0) {
                    const auto& cv = cur_vals[static_cast<size_t>(e.child_idx)];
                    child_beval  = cv.black_eval;
                    child_pv_len = cv.pv_len;
                    child_cyc    = cv.pv_ends_in_cycle;
                }

                // Do not inflate pv_len on internal SCC edges to prevent cycle-pumping.
                const size_t cand_len = (e.child_idx >= 0)
                    ? static_cast<size_t>(child_pv_len)
                    : (static_cast<size_t>(child_pv_len) + 1);
                const int cand_rank = compute_selection_rank_beval(
                    ni.is_black, ni.is_our_turn, child_beval, cand_len, child_cyc, ctx.depth_bonus_cp);

                if (is_better_minimax_move(ni.is_black,
                                           cand_rank, e.imm_eval, cand_len,
                                           best.rank_beval, best.imm_eval, best.pv_len,
                                           has_best)) {
                    has_best              = true;
                    best.black_eval       = child_beval;
                    best.rank_beval       = cand_rank;
                    best.imm_eval         = e.imm_eval;
                    best.best_move        = e.move;
                    best.best_child_hash  = e.child_hash;
                    best.pv_len           = static_cast<uint16_t>(std::min<size_t>(cand_len, 65534));
                    best.pv_ends_in_cycle = child_cyc;
                }
            }
            if (!has_best) {
                best = {ni.self_eval, ni.self_eval, ni.self_eval, MOVE_NONE, 0, 0, false};
            }
            next_vals[idx] = best;
        }
        for (size_t idx = 0; idx < n; ++idx) {
            const auto& prev = cur_vals[idx];
            const auto& cur  = next_vals[idx];
            if (prev.black_eval != cur.black_eval ||
                prev.rank_beval != cur.rank_beval ||
                prev.best_move != cur.best_move ||
                prev.pv_ends_in_cycle != cur.pv_ends_in_cycle) {
                cur_vals[idx] = cur;
                changed = true;
            }
        }
        if (!changed) break;
    }

    for (size_t idx = 0; idx < n; ++idx) {
        ctx.solved[comp[idx]] = cur_vals[idx];
    }
}

void tarjan_solve_dfs(SccSolverCtx& ctx, Board& board, int depth_from_root) {
    const uint64_t u = board.hash();
    if (ctx.solved.find(u) != ctx.solved.end()) {
        return;
    }
    ++ctx.visited_nodes;

    const int d = ++ctx.timer;
    ctx.disc[u] = d;
    ctx.low[u]  = d;
    ctx.tarjan_stack.push_back(u);
    ctx.on_stack.insert(u);

    const auto& meta = ctx.book.get_cached_node_meta(board, u);
    ctx.meta_ptr[u] = &meta;

    const bool is_our_turn = (meta.stm == ctx.us_color);
    if (!meta.is_checkmate && depth_from_root < ctx.max_depth) {
        for (const auto& ed : meta.edges) {
            if (is_our_turn && (ctx.book.get_rep_mask(ed.child_hash) & ctx.our_rep_bit) == 0) {
                continue;
            }
            const uint64_t v = ed.child_hash;
            if (ctx.solved.find(v) != ctx.solved.end()) {
                continue;
            }
            const auto dit = ctx.disc.find(v);
            if (dit == ctx.disc.end()) {
                board.do_move(ed.move, false);
                tarjan_solve_dfs(ctx, board, depth_from_root + 1);
                board.undo_move(ed.move);
                ctx.low[u] = std::min(ctx.low[u], ctx.low[v]);
            } else if (ctx.on_stack.find(v) != ctx.on_stack.end()) {
                ctx.low[u] = std::min(ctx.low[u], dit->second);
            }
        }
    }

    if (ctx.low[u] == ctx.disc[u]) {
        std::vector<uint64_t> comp;
        while (true) {
            const uint64_t w = ctx.tarjan_stack.back();
            ctx.tarjan_stack.pop_back();
            ctx.on_stack.erase(w);
            comp.push_back(w);
            if (w == u) break;
        }
        solve_scc_component(ctx, comp);
    }
}

std::vector<Move> reconstruct_solved_pv(const std::unordered_map<uint64_t, WinrateBook::SolvedNodeVal>& solved,
                                        Board& board, Move first_move, int max_depth) {
    std::vector<Move> pv;
    pv.reserve(64);
    std::unordered_set<uint64_t> seen;
    seen.reserve(128);
    seen.insert(board.hash());

    board.do_move(first_move);
    pv.push_back(first_move);

    for (int d = 1; d < max_depth; ++d) {
        const uint64_t h = board.hash();
        if (!seen.insert(h).second) break;
        if (board.repetition_result() != RepetitionResult::NONE) break;
        const auto sit = solved.find(h);
        if (sit == solved.end() || sit->second.best_move == MOVE_NONE) break;
        const Move next_m = sit->second.best_move;
        if (!is_move_legal(board, next_m, board.in_check())) break;
        board.do_move(next_m);
        pv.push_back(next_m);
    }

    for (int i = static_cast<int>(pv.size()) - 1; i >= 0; --i) {
        board.undo_move(pv[static_cast<size_t>(i)]);
    }
    return pv;
}

} // namespace

BookMinimaxResult WinrateBook::search_minimax(Board& board,
                                              int max_depth,
                                              int random_margin_cp,
                                              uint64_t rng_seed,
                                              int draw_contempt_cp,
                                              int depth_bonus_cp) const {
    BookMinimaxResult res{};
    const uint64_t root_hash = board.hash();
    if (!contains(root_hash)) {
        return res;
    }

    res.hash_present    = true;
    res.node_black_eval = get_black_eval(root_hash, 0);

    const Color stm = board.side_to_move();
    const bool is_black = (stm == BLACK);
    const uint8_t our_rep_bit = is_black ? BOOK_REP_SENTE : BOOK_REP_GOTE;

    const auto& root_meta = get_cached_node_meta(board, root_hash);
    if (root_meta.is_checkmate) {
        return res;
    }

    std::vector<std::pair<Move, uint64_t>> root_children;
    root_children.reserve(root_meta.edges.size());
    for (const auto& ed : root_meta.edges) {
        if ((get_rep_mask(ed.child_hash) & our_rep_bit) != 0) {
            root_children.push_back({ed.move, ed.child_hash});
        }
    }

    if (root_children.empty()) {
        return res;
    }

    const int clamped_depth  = std::clamp(max_depth, 1, 512);
    const int clean_contempt = std::max(0, draw_contempt_cp);
    const int clean_dbonus   = std::max(0, depth_bonus_cp);
    const int draw_beval     = is_black ? -clean_contempt : +clean_contempt;

    const uint64_t cfg_key = (static_cast<uint64_t>(stm) << 48)
                           ^ (static_cast<uint64_t>(clean_contempt) << 24)
                           ^ (static_cast<uint64_t>(clean_dbonus) << 12)
                           ^ (static_cast<uint64_t>(clamped_depth) << 1)
                           ^ 0xA5A5F0F012345678ULL;
    if (solved_cfg_key_ != cfg_key) {
        solved_cache_.clear();
        solved_cfg_key_ = cfg_key;
    }

    SccSolverCtx ctx(*this, stm, our_rep_bit, draw_beval, clean_dbonus, clamped_depth, solved_cache_);
    ++ctx.visited_nodes;

    struct RootCand {
        Move     move;
        int      black_eval;
        int      stm_eval;
        int      imm_black_eval;
        uint16_t pv_len;
        bool     ends_in_cycle;
    };
    std::vector<RootCand> scored;
    scored.reserve(root_children.size());

    for (const auto& rc : root_children) {
        const Move     m  = rc.first;
        const uint64_t ch = rc.second;
        const int      imm_ev = get_black_eval(ch, 0);

        board.do_move(m);
        const RepetitionResult crep = board.repetition_result();
        int      child_beval  = 0;
        uint16_t child_pv_len = 0;
        bool     child_cyc    = false;

        if (crep == RepetitionResult::DRAW) {
            child_beval  = draw_beval;
            child_pv_len = 0;
            child_cyc    = true;
        } else if (crep == RepetitionResult::SIDE_TO_MOVE_WINS) {
            child_beval  = (board.side_to_move() == BLACK) ? +(BOOK_RULE_MATE_EVAL - 1) : -(BOOK_RULE_MATE_EVAL - 1);
            child_pv_len = 0;
            child_cyc    = false;
        } else if (crep == RepetitionResult::SIDE_TO_MOVE_LOSES) {
            child_beval  = (board.side_to_move() == BLACK) ? -(BOOK_RULE_MATE_EVAL - 1) : +(BOOK_RULE_MATE_EVAL - 1);
            child_pv_len = 0;
            child_cyc    = false;
        } else if (clamped_depth <= 1) {
            child_beval  = imm_ev;
            child_pv_len = 0;
            child_cyc    = false;
        } else {
            if (solved_cache_.find(ch) == solved_cache_.end()) {
                tarjan_solve_dfs(ctx, board, 1);
            }
            const auto sit = solved_cache_.find(ch);
            if (sit != solved_cache_.end()) {
                child_beval  = sit->second.black_eval;
                child_pv_len = sit->second.pv_len;
                child_cyc    = sit->second.pv_ends_in_cycle;
            } else {
                child_beval  = imm_ev;
            }
        }
        board.undo_move(m);

        const uint16_t full_len = static_cast<uint16_t>(std::min<int>(65534, static_cast<int>(child_pv_len) + 1));
        const int stm_cp = is_black ? child_beval : -child_beval;
        scored.push_back(RootCand{
            m, child_beval, stm_cp, imm_ev, full_len, child_cyc
        });
    }

    res.visited_nodes = ctx.visited_nodes;
    if (scored.empty()) {
        return res;
    }

    std::sort(scored.begin(), scored.end(), [&](const RootCand& a, const RootCand& b) {
        const int ar = compute_selection_rank_beval(is_black, true, a.black_eval, a.pv_len, a.ends_in_cycle, clean_dbonus);
        const int br = compute_selection_rank_beval(is_black, true, b.black_eval, b.pv_len, b.ends_in_cycle, clean_dbonus);
        return is_better_minimax_move(is_black,
                                      ar, a.imm_black_eval, a.pv_len,
                                      br, b.imm_black_eval, b.pv_len,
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
    res.ends_in_cycle = chosen.ends_in_cycle;
    res.pv            = reconstruct_solved_pv(solved_cache_, board, chosen.move, clamped_depth);
    res.reached_depth = static_cast<int>(res.pv.size());
    return res;
}

PvRepairStepReport WinrateBook::step_certify_root_pv(
    PvHoleFixSession& sess,
    const std::vector<Move>& root_hist,
    const std::function<PvBestEvalQueryResult(const Board&, const std::vector<Move>&)>& eval_fn,
    const std::function<void(uint64_t, int, uint8_t)>& on_record_fn) {

    Board root_board;
    root_board.set_startpos();
    for (Move m : root_hist) root_board.do_move(m);

    const uint64_t root_hash = root_board.hash();
    const Color    us_color  = root_board.side_to_move();
    const int      root_ply  = static_cast<int>(root_hist.size());

    auto get_or_eval = [&](const Board& b,
                           const std::vector<Move>& hist,
                           bool& out_ran_live) -> PvBestEvalQueryResult {
        const uint64_t h = b.hash();
        const auto it = sess.verified_pv1_cache.find(h);
        if (it != sess.verified_pv1_cache.end()) {
            out_ran_live = false;
            return it->second;
        }
        out_ran_live = true;
        ++sess.eval_calls;
        PvBestEvalQueryResult r = eval_fn(b, hist);
        sess.verified_pv1_cache.emplace(h, r);
        return r;
    };

    auto recompute_root_minimax_beval = [&]() -> int {
        Board p = root_board;
        const BookMinimaxResult ar = search_minimax(p, sess.minimax_depth, 0, 0, sess.draw_contempt_cp);
        return ar.in_book ? ar.black_eval : get_black_eval(root_hash, 0);
    };

    // 0. If root position itself is not yet in the DB, evaluate and seed it
    if (!contains(root_hash)) {
        const RepetitionResult rrep = root_board.repetition_result();
        MoveList rlegal;
        generate_legal_moves(root_board, rlegal);
        if (rrep != RepetitionResult::NONE || rlegal.empty()) {
            int term_beval = 0;
            if (rrep == RepetitionResult::SIDE_TO_MOVE_WINS) {
                term_beval = (us_color == BLACK) ? +BOOK_MATE_EVAL : -BOOK_MATE_EVAL;
            } else if (rrep == RepetitionResult::SIDE_TO_MOVE_LOSES || rlegal.empty()) {
                term_beval = (us_color == BLACK) ? -BOOK_MATE_EVAL : +BOOK_MATE_EVAL;
            }
            put(root_hash, term_beval, 1u, BOOK_REP_BOTH);
            if (on_record_fn) on_record_fn(root_hash, term_beval, get_rep_mask(root_hash));
            ++sess.leaves_extended;
            PvRepairStepReport rep{};
            rep.action                 = PvStepAction::EXTENDED_LEAF;
            rep.ply_from_startpos      = root_ply;
            rep.mover_color            = us_color;
            rep.node_hash              = root_hash;
            rep.stored_black_eval      = term_beval;
            rep.new_minimax_black_eval = term_beval;
            return rep;
        }

        bool ran_live = false;
        const PvBestEvalQueryResult vr = get_or_eval(root_board, root_hist, ran_live);
        if (!vr.ok) {
            return PvRepairStepReport{};
        }
        const int root_beval = compute_direct_node_black_eval(root_board, vr, sess.cutoff_threshold_cp);
        put(root_hash, root_beval, 1u, BOOK_REP_BOTH);
        if (on_record_fn) on_record_fn(root_hash, root_beval, get_rep_mask(root_hash));

        uint64_t ch_hash = 0;
        if (std::abs(root_beval) < BOOK_MATE_EVAL &&
            vr.best_move != MOVE_NONE &&
            is_move_legal(root_board, vr.best_move, root_board.in_check())) {
            Board cb = root_board;
            cb.do_move(vr.best_move);
            ch_hash = cb.hash();
            const int ch_beval = compute_child_stored_black_eval(cb, vr.raw_black_eval, sess.cutoff_threshold_cp);
            const uint8_t ch_rep = sess.symmetric_rep_tags
                ? BOOK_REP_BOTH
                : ((us_color == BLACK) ? BOOK_REP_SENTE : BOOK_REP_GOTE);
            put(ch_hash, ch_beval, 1u, ch_rep);
            if (on_record_fn) on_record_fn(ch_hash, ch_beval, get_rep_mask(ch_hash));
        }
        ++sess.leaves_extended;

        PvRepairStepReport rep{};
        rep.action                 = PvStepAction::EXTENDED_LEAF;
        rep.ply_from_startpos      = root_ply;
        rep.mover_color            = us_color;
        rep.move                   = vr.best_move;
        rep.node_hash              = root_hash;
        rep.child_hash             = ch_hash;
        rep.stored_black_eval      = root_beval;
        rep.new_minimax_black_eval = recompute_root_minimax_beval();
        rep.depth                  = vr.depth;
        rep.nodes                  = vr.nodes;
        rep.elapsed_ms             = vr.elapsed_ms;
        return rep;
    }

    Board probe = root_board;
    const BookMinimaxResult bres = search_minimax(probe, sess.minimax_depth, 0, 0, sess.draw_contempt_cp);
    const int old_mm_beval = bres.in_book ? bres.black_eval : get_black_eval(root_hash, 0);
    const int total_pv_end_ply = root_ply + static_cast<int>(bres.pv.size());

    auto make_certified_report = [&]() -> PvRepairStepReport {
        PvRepairStepReport r{};
        r.action                 = PvStepAction::CERTIFIED;
        r.ply_from_startpos      = root_ply;
        r.pv_total_plies         = total_pv_end_ply;
        r.mover_color            = us_color;
        r.move                   = bres.best_move;
        r.node_hash              = root_hash;
        r.old_minimax_black_eval = old_mm_beval;
        r.new_minimax_black_eval = old_mm_beval;
        return r;
    };

    // 1. Walk the active minimax PV and verify every OPPONENT turn's 1st-best reply (`PV1`)
    Board cur_b = root_board;
    std::vector<Move> cur_hist = root_hist;
    std::unordered_set<uint64_t> pv_seen;
    pv_seen.insert(cur_b.hash());
    bool repeated_on_pv = false;

    bool              has_last_us_node = false;
    Board             last_us_b        = root_board;
    std::vector<Move> last_us_hist;
    Move              last_us_pv_move  = MOVE_NONE;

    for (size_t idx = 0; idx < bres.pv.size(); ++idx) {
        const uint64_t cur_hash = cur_b.hash();
        const Color    stm      = cur_b.side_to_move();
        const int      cur_ply  = static_cast<int>(cur_hist.size());

        if (stm == us_color && idx < bres.pv.size()) {
            has_last_us_node = true;
            last_us_b        = cur_b;
            last_us_hist     = cur_hist;
            last_us_pv_move  = bres.pv[idx];
        }

        if (stm != us_color) {
            bool ran_live = false;
            const PvBestEvalQueryResult vr = get_or_eval(cur_b, cur_hist, ran_live);
            if (vr.ok && !vr.is_declare_win && !vr.is_resign &&
                vr.best_move != MOVE_NONE &&
                is_move_legal(cur_b, vr.best_move, cur_b.in_check())) {

                Board child_b = cur_b;
                child_b.do_move(vr.best_move);
                const uint64_t next_h = child_b.hash();
                const int stored_child_beval = compute_child_stored_black_eval(
                    child_b, vr.raw_black_eval, sess.cutoff_threshold_cp);
                const uint8_t child_rep_bit = sess.symmetric_rep_tags
                    ? BOOK_REP_BOTH
                    : ((stm == BLACK) ? BOOK_REP_SENTE : BOOK_REP_GOTE);

                if (!contains(next_h)) {
                    put(next_h, stored_child_beval, 1u, child_rep_bit);
                    if (on_record_fn) on_record_fn(next_h, stored_child_beval, get_rep_mask(next_h));
                    ++sess.holes_plugged;

                    PvRepairStepReport rep{};
                    rep.action                 = PvStepAction::PLUGGED_OPPONENT_PV1;
                    rep.ply_from_startpos      = cur_ply;
                    rep.pv_total_plies         = total_pv_end_ply;
                    rep.mover_color            = stm;
                    rep.move                   = vr.best_move;
                    rep.node_hash              = cur_hash;
                    rep.child_hash             = next_h;
                    rep.stored_black_eval      = stored_child_beval;
                    rep.old_minimax_black_eval = old_mm_beval;
                    rep.new_minimax_black_eval = recompute_root_minimax_beval();
                    rep.depth                  = vr.depth;
                    rep.nodes                  = vr.nodes;
                    rep.elapsed_ms             = vr.elapsed_ms;
                    return rep;
                }
            }

            if (ran_live) {
                ++sess.verified_ok;
                PvRepairStepReport rep{};
                rep.action                 = PvStepAction::VERIFIED_EXISTING_PV1;
                rep.ply_from_startpos      = cur_ply;
                rep.pv_total_plies         = total_pv_end_ply;
                rep.mover_color            = stm;
                rep.move                   = vr.best_move;
                rep.node_hash              = cur_hash;
                rep.stored_black_eval      = vr.raw_black_eval;
                rep.old_minimax_black_eval = old_mm_beval;
                rep.new_minimax_black_eval = old_mm_beval;
                rep.depth                  = vr.depth;
                rep.nodes                  = vr.nodes;
                rep.elapsed_ms             = vr.elapsed_ms;
                return rep;
            }
        }

        const Move pv_m = bres.pv[idx];
        if (pv_m == MOVE_NONE || !is_move_legal(cur_b, pv_m, cur_b.in_check())) {
            break;
        }
        cur_b.do_move(pv_m);
        cur_hist.push_back(pv_m);
        if (!pv_seen.insert(cur_b.hash()).second) {
            repeated_on_pv = true;
            break;
        }
    }

    // 2. Inspect the reached PV leaf `cur_b` for breakable cycle, truncation, or unverified cutoff
    if (repeated_on_pv) {
        if (has_last_us_node &&
            sess.cycle_checked_nodes.insert(last_us_b.hash()).second) {
            ++sess.eval_calls;
            const PvBestEvalQueryResult cvr = eval_fn(last_us_b, last_us_hist);
            if (cvr.ok && !cvr.is_declare_win && !cvr.is_resign &&
                cvr.best_move != MOVE_NONE && cvr.best_move != last_us_pv_move &&
                is_move_legal(last_us_b, cvr.best_move, last_us_b.in_check())) {
                Board alt_b = last_us_b;
                alt_b.do_move(cvr.best_move);
                const uint64_t alt_h = alt_b.hash();
                if (pv_seen.find(alt_h) == pv_seen.end()) {
                    const int alt_beval = compute_child_stored_black_eval(
                        alt_b, cvr.raw_black_eval, sess.cutoff_threshold_cp);
                    const uint8_t our_bit = sess.symmetric_rep_tags
                        ? BOOK_REP_BOTH
                        : ((us_color == BLACK) ? BOOK_REP_SENTE : BOOK_REP_GOTE);
                    put(alt_h, alt_beval, 1u, our_bit);
                    if (on_record_fn) on_record_fn(alt_h, alt_beval, get_rep_mask(alt_h));
                    ++sess.leaves_extended;

                    PvRepairStepReport rep{};
                    rep.action                 = PvStepAction::EXTENDED_LEAF;
                    rep.ply_from_startpos      = static_cast<int>(last_us_hist.size());
                    rep.pv_total_plies         = total_pv_end_ply;
                    rep.mover_color            = us_color;
                    rep.move                   = cvr.best_move;
                    rep.node_hash              = last_us_b.hash();
                    rep.child_hash             = alt_h;
                    rep.stored_black_eval      = alt_beval;
                    rep.old_minimax_black_eval = old_mm_beval;
                    rep.new_minimax_black_eval = recompute_root_minimax_beval();
                    rep.depth                  = cvr.depth;
                    rep.nodes                  = cvr.nodes;
                    rep.elapsed_ms             = cvr.elapsed_ms;
                    return rep;
                }
            }
        }
        return make_certified_report();
    }
    if (cur_b.repetition_result() != RepetitionResult::NONE) {
        return make_certified_report();
    }
    MoveList leaf_legal;
    generate_legal_moves(cur_b, leaf_legal);
    if (leaf_legal.empty()) {
        return make_certified_report();
    }

    const int      leaf_ply  = static_cast<int>(cur_hist.size());
    const uint64_t leaf_hash = cur_b.hash();
    const Color    leaf_stm  = cur_b.side_to_move();

    if (leaf_ply >= sess.max_ply) {
        return make_certified_report();
    }
    if (sess.extended_leaves.find(leaf_hash) != sess.extended_leaves.end()) {
        return make_certified_report();
    }

    const int  leaf_beval      = get_black_eval(leaf_hash, 0);
    const bool us_loses_cutoff = (us_color == BLACK) ? (leaf_beval <= -BOOK_MATE_EVAL)
                                                     : (leaf_beval >= +BOOK_MATE_EVAL);
    if (us_loses_cutoff) {
        return make_certified_report();
    }

    const bool us_wins_cutoff = (us_color == BLACK) ? (leaf_beval >= +BOOK_MATE_EVAL)
                                                    : (leaf_beval <= -BOOK_MATE_EVAL);
    sess.extended_leaves.insert(leaf_hash);

    bool ran_live = false;
    const PvBestEvalQueryResult vr = get_or_eval(cur_b, cur_hist, ran_live);
    if (!vr.ok) {
        return make_certified_report();
    }

    const int direct_leaf_beval = compute_direct_node_black_eval(cur_b, vr, sess.cutoff_threshold_cp);

    if (us_wins_cutoff) {
        const bool still_us_wins = (us_color == BLACK) ? (direct_leaf_beval >= +BOOK_MATE_EVAL)
                                                       : (direct_leaf_beval <= -BOOK_MATE_EVAL);
        if (still_us_wins) {
            if (ran_live) {
                ++sess.verified_ok;
                PvRepairStepReport rep{};
                rep.action                 = PvStepAction::VERIFIED_EXISTING_PV1;
                rep.ply_from_startpos      = leaf_ply;
                rep.pv_total_plies         = total_pv_end_ply;
                rep.mover_color            = leaf_stm;
                rep.move                   = vr.best_move;
                rep.node_hash              = leaf_hash;
                rep.stored_black_eval      = direct_leaf_beval;
                rep.old_minimax_black_eval = old_mm_beval;
                rep.new_minimax_black_eval = old_mm_beval;
                rep.depth                  = vr.depth;
                rep.nodes                  = vr.nodes;
                rep.elapsed_ms             = vr.elapsed_ms;
                return rep;
            }
            return make_certified_report();
        }

        // Borderline / noisy winning `+-30000` leaf did not hold on direct verification -> correct & extend!
        put(leaf_hash, direct_leaf_beval, 1u, get_rep_mask(leaf_hash));
        if (on_record_fn) on_record_fn(leaf_hash, direct_leaf_beval, get_rep_mask(leaf_hash));

        uint64_t next_h = 0;
        if (std::abs(direct_leaf_beval) < BOOK_MATE_EVAL &&
            vr.best_move != MOVE_NONE &&
            is_move_legal(cur_b, vr.best_move, cur_b.in_check())) {
            Board child_b = cur_b;
            child_b.do_move(vr.best_move);
            next_h = child_b.hash();
            const int stored_child_beval = compute_child_stored_black_eval(
                child_b, vr.raw_black_eval, sess.cutoff_threshold_cp);
            const uint8_t child_rep_bit = sess.symmetric_rep_tags
                ? BOOK_REP_BOTH
                : ((leaf_stm == BLACK) ? BOOK_REP_SENTE : BOOK_REP_GOTE);
            if (!contains(next_h)) {
                put(next_h, stored_child_beval, 1u, child_rep_bit);
                if (on_record_fn) on_record_fn(next_h, stored_child_beval, get_rep_mask(next_h));
            } else if ((get_rep_mask(next_h) & child_rep_bit) != child_rep_bit) {
                add_rep_mask(next_h, child_rep_bit);
                if (on_record_fn) on_record_fn(next_h, get_black_eval(next_h), get_rep_mask(next_h));
            }
        }
        ++sess.leaves_extended;

        PvRepairStepReport rep{};
        rep.action                 = PvStepAction::CORRECTED_CUTOFF_LEAF;
        rep.ply_from_startpos      = leaf_ply;
        rep.pv_total_plies         = total_pv_end_ply;
        rep.mover_color            = leaf_stm;
        rep.move                   = vr.best_move;
        rep.node_hash              = leaf_hash;
        rep.child_hash             = next_h;
        rep.stored_black_eval      = direct_leaf_beval;
        rep.old_minimax_black_eval = old_mm_beval;
        rep.new_minimax_black_eval = recompute_root_minimax_beval();
        rep.depth                  = vr.depth;
        rep.nodes                  = vr.nodes;
        rep.elapsed_ms             = vr.elapsed_ms;
        return rep;
    }

    // 3. Non-cutoff mid-game leaf (`|leaf_beval| < 30000` and `leaf_ply < max_ply`): update & extend 1 ply
    if (direct_leaf_beval != leaf_beval) {
        put(leaf_hash, direct_leaf_beval, 1u, get_rep_mask(leaf_hash));
        if (on_record_fn) on_record_fn(leaf_hash, direct_leaf_beval, get_rep_mask(leaf_hash));
    }

    if (std::abs(direct_leaf_beval) >= BOOK_MATE_EVAL ||
        vr.best_move == MOVE_NONE ||
        !is_move_legal(cur_b, vr.best_move, cur_b.in_check())) {
        ++sess.leaves_extended;
        PvRepairStepReport rep{};
        rep.action                 = PvStepAction::EXTENDED_LEAF;
        rep.ply_from_startpos      = leaf_ply;
        rep.pv_total_plies         = total_pv_end_ply;
        rep.mover_color            = leaf_stm;
        rep.move                   = vr.best_move;
        rep.node_hash              = leaf_hash;
        rep.stored_black_eval      = direct_leaf_beval;
        rep.old_minimax_black_eval = old_mm_beval;
        rep.new_minimax_black_eval = recompute_root_minimax_beval();
        rep.depth                  = vr.depth;
        rep.nodes                  = vr.nodes;
        rep.elapsed_ms             = vr.elapsed_ms;
        return rep;
    }

    Board child_b = cur_b;
    child_b.do_move(vr.best_move);
    const uint64_t next_h = child_b.hash();
    const int stored_child_beval = compute_child_stored_black_eval(
        child_b, vr.raw_black_eval, sess.cutoff_threshold_cp);
    const uint8_t child_rep_bit = sess.symmetric_rep_tags
        ? BOOK_REP_BOTH
        : ((leaf_stm == BLACK) ? BOOK_REP_SENTE : BOOK_REP_GOTE);

    if (!contains(next_h)) {
        put(next_h, stored_child_beval, 1u, child_rep_bit);
        if (on_record_fn) on_record_fn(next_h, stored_child_beval, get_rep_mask(next_h));
        ++sess.leaves_extended;

        PvRepairStepReport rep{};
        rep.action                 = PvStepAction::EXTENDED_LEAF;
        rep.ply_from_startpos      = leaf_ply;
        rep.pv_total_plies         = total_pv_end_ply;
        rep.mover_color            = leaf_stm;
        rep.move                   = vr.best_move;
        rep.node_hash              = leaf_hash;
        rep.child_hash             = next_h;
        rep.stored_black_eval      = stored_child_beval;
        rep.old_minimax_black_eval = old_mm_beval;
        rep.new_minimax_black_eval = recompute_root_minimax_beval();
        rep.depth                  = vr.depth;
        rep.nodes                  = vr.nodes;
        rep.elapsed_ms             = vr.elapsed_ms;
        return rep;
    }

    if ((get_rep_mask(next_h) & child_rep_bit) != child_rep_bit) {
        add_rep_mask(next_h, child_rep_bit);
        if (on_record_fn) on_record_fn(next_h, get_black_eval(next_h), get_rep_mask(next_h));
        ++sess.leaves_extended;

        PvRepairStepReport rep{};
        rep.action                 = PvStepAction::UPGRADED_LEAF_REP;
        rep.ply_from_startpos      = leaf_ply;
        rep.pv_total_plies         = total_pv_end_ply;
        rep.mover_color            = leaf_stm;
        rep.move                   = vr.best_move;
        rep.node_hash              = leaf_hash;
        rep.child_hash             = next_h;
        rep.stored_black_eval      = get_black_eval(next_h);
        rep.old_minimax_black_eval = old_mm_beval;
        rep.new_minimax_black_eval = recompute_root_minimax_beval();
        rep.depth                  = vr.depth;
        rep.nodes                  = vr.nodes;
        rep.elapsed_ms             = vr.elapsed_ms;
        return rep;
    }

    if (ran_live) {
        ++sess.verified_ok;
        PvRepairStepReport rep{};
        rep.action                 = PvStepAction::VERIFIED_EXISTING_PV1;
        rep.ply_from_startpos      = leaf_ply;
        rep.pv_total_plies         = total_pv_end_ply;
        rep.mover_color            = leaf_stm;
        rep.move                   = vr.best_move;
        rep.node_hash              = leaf_hash;
        rep.child_hash             = next_h;
        rep.stored_black_eval      = direct_leaf_beval;
        rep.old_minimax_black_eval = old_mm_beval;
        rep.new_minimax_black_eval = recompute_root_minimax_beval();
        rep.depth                  = vr.depth;
        rep.nodes                  = vr.nodes;
        rep.elapsed_ms             = vr.elapsed_ms;
        return rep;
    }

    return make_certified_report();
}

StreakMineReport WinrateBook::mine_counterexample_line(
    StreakMineSession& sess,
    const StreakCounterexampleConfig& cfg,
    Color us_color,
    const std::vector<Move>& game_hist,
    int book_exit_ply,
    StreakGameOutcome outcome,
    size_t remaining_eval_budget,
    const std::function<PvBestEvalQueryResult(const Board&, const std::vector<Move>&)>& eval_fn,
    const std::function<void(uint64_t, int, uint8_t)>& on_record_fn,
    const std::function<void(const StreakMineStepLog&)>& on_step_log_fn) {

    StreakMineReport rep{};
    sess.pv_sess.cutoff_threshold_cp = cfg.cutoff_threshold_cp;
    sess.pv_sess.max_ply             = cfg.hard_max_book_ply;
    sess.pv_sess.minimax_depth       = cfg.minimax_depth;
    sess.pv_sess.draw_contempt_cp    = cfg.draw_contempt_cp;
    sess.pv_sess.symmetric_rep_tags  = cfg.symmetric_rep_tags;

    const size_t initial_calls   = sess.pv_sess.eval_calls;
    const size_t initial_db_size = size();

    auto evals_used_now = [&]() -> size_t {
        return sess.pv_sess.eval_calls - initial_calls;
    };
    auto can_spend_eval = [&]() -> bool {
        return evals_used_now() < remaining_eval_budget;
    };

    auto get_or_eval = [&](const Board& b,
                           const std::vector<Move>& hist,
                           bool& out_ok,
                           bool* out_ran_live = nullptr) -> PvBestEvalQueryResult {
        const uint64_t h = b.hash();
        const auto it = sess.pv_sess.verified_pv1_cache.find(h);
        if (it != sess.pv_sess.verified_pv1_cache.end()) {
            if (out_ran_live) *out_ran_live = false;
            out_ok = it->second.ok;
            return it->second;
        }
        if (!can_spend_eval()) {
            if (out_ran_live) *out_ran_live = false;
            out_ok = false;
            return PvBestEvalQueryResult{};
        }
        if (out_ran_live) *out_ran_live = true;
        ++sess.pv_sess.eval_calls;
        PvBestEvalQueryResult r = eval_fn(b, hist);
        if (r.ok) {
            sess.pv_sess.verified_pv1_cache.emplace(h, r);
        }
        out_ok = r.ok;
        return r;
    };

    auto rep_bit_for_mover = [&](Color mover) -> uint8_t {
        if (cfg.symmetric_rep_tags) return BOOK_REP_BOTH;
        if (mover == us_color) {
            return (us_color == BLACK) ? BOOK_REP_SENTE : BOOK_REP_GOTE;
        }
        return BOOK_REP_NONE;
    };

    auto upsert_entry = [&](uint64_t h, int beval, uint8_t rmask, bool overwrite_eval) {
        if (!contains(h)) {
            put(h, beval, 1u, rmask);
            ++sess.positions_added;
            rep.did_work = true;
            if (on_record_fn) on_record_fn(h, get_black_eval(h), get_rep_mask(h));
            return;
        }
        const int     prev_ev = get_black_eval(h);
        const uint8_t prev_m  = get_rep_mask(h);
        const int     next_ev = overwrite_eval ? beval : prev_ev;
        put(h, next_ev, 1u, rmask);
        if (get_black_eval(h) != prev_ev || get_rep_mask(h) != prev_m) {
            rep.did_work = true;
            if (on_record_fn) on_record_fn(h, get_black_eval(h), get_rep_mask(h));
        }
    };

    std::vector<Move> root_hist;
    if (us_color == WHITE && !game_hist.empty()) {
        root_hist.push_back(game_hist[0]);
    }
    Board root_board;
    root_board.set_startpos();
    for (Move m : root_hist) {
        if (m != MOVE_NONE && is_move_legal(root_board, m, root_board.in_check())) {
            root_board.do_move(m);
        }
    }

    auto compute_root_stm_eval = [&]() -> int {
        Board pb = root_board;
        const BookMinimaxResult mr = search_minimax(pb, cfg.minimax_depth, 0, 0, cfg.draw_contempt_cp);
        if (mr.in_book) return mr.stm_eval;
        const int raw = get_black_eval(pb.hash(), 0);
        return (pb.side_to_move() == BLACK) ? raw : -raw;
    };

    rep.root_minimax_stm_before = compute_root_stm_eval();

    // Ensure root position's true 12.8M-node PV1 move is always blessed in `book`
    // (at most 1 evaluation per root hash across the entire session via `verified_pv1_cache`).
    {
        bool rok = false;
        const PvBestEvalQueryResult rvr = get_or_eval(root_board, root_hist, rok);
        if (rok) {
            const uint64_t rh = root_board.hash();
            const int r_beval = compute_direct_node_black_eval(root_board, rvr, cfg.cutoff_threshold_cp);
            upsert_entry(rh, r_beval, (root_hist.empty() ? BOOK_REP_BOTH : get_rep_mask(rh)), !contains(rh));
            if (!rvr.is_declare_win && !rvr.is_resign && rvr.best_move != MOVE_NONE) {
                Board rleg = root_board;
                if (is_move_legal(rleg, rvr.best_move, rleg.in_check())) {
                    Board rcb = root_board;
                    rcb.do_move(rvr.best_move);
                    const uint64_t rch = rcb.hash();
                    const uint8_t our_bit = rep_bit_for_mover(us_color);
                    if (!contains(rch) || (get_rep_mask(rch) & our_bit) == 0) {
                        const int rcev = compute_child_stored_black_eval(
                            rcb, rvr.raw_black_eval, cfg.cutoff_threshold_cp);
                        upsert_entry(rch, rcev, our_bit, !contains(rch));
                    }
                }
            }
        }
    }

    int anchor_ply = std::clamp(book_exit_ply, 0, static_cast<int>(game_hist.size()));
    Board pref_b;
    pref_b.set_startpos();
    std::vector<Move> pref_hist;
    uint8_t incoming_mask = BOOK_REP_BOTH;
    bool prefix_aborted = false;

    // 1. Walk game prefix `0 .. anchor_ply - 1`, seeding any missing prefix nodes
    //    and pinning the deviating opponent parent's true 12.8M-node PV1 reply!
    for (int p = 0; p < anchor_ply; ++p) {
        const uint64_t ph    = pref_b.hash();
        const Color    mover = pref_b.side_to_move();
        const bool     is_deviating_opp_parent = (mover != us_color && p == anchor_ply - 1);

        if (!contains(ph) || is_deviating_opp_parent) {
            bool ok = false;
            const PvBestEvalQueryResult vr = get_or_eval(pref_b, pref_hist, ok);
            if (ok) {
                const int p_beval = compute_direct_node_black_eval(pref_b, vr, cfg.cutoff_threshold_cp);
                upsert_entry(ph, p_beval, incoming_mask, !contains(ph));

                if (mover != us_color && !vr.is_declare_win && !vr.is_resign && vr.best_move != MOVE_NONE) {
                    Board b_leg = pref_b;
                    if (is_move_legal(b_leg, vr.best_move, b_leg.in_check())) {
                        Board pv1_b = pref_b;
                        pv1_b.do_move(vr.best_move);
                        const uint64_t pv1_h = pv1_b.hash();
                        if (!contains(pv1_h)) {
                            const int pv1_ev = compute_child_stored_black_eval(
                                pv1_b, vr.raw_black_eval, cfg.cutoff_threshold_cp);
                            const uint8_t pv1_m = rep_bit_for_mover(mover);
                            upsert_entry(pv1_h, pv1_ev, pv1_m, true);
                            ++sess.opp_pv1_pinned;
                            if (on_step_log_fn) {
                                StreakMineStepLog slog{};
                                slog.ply_from_startpos = p;
                                slog.mover_color       = mover;
                                slog.best_move         = vr.best_move;
                                slog.node_hash         = pv1_h;
                                slog.stored_black_eval = pv1_ev;
                                slog.stored_rep_mask   = get_rep_mask(pv1_h);
                                slog.depth             = vr.depth;
                                slog.nodes             = vr.nodes;
                                slog.elapsed_ms        = vr.elapsed_ms;
                                slog.cutoff_reached    = (std::abs(pv1_ev) >= BOOK_MATE_EVAL);
                                slog.pinned_opp_pv1    = true;
                                on_step_log_fn(slog);
                            }
                        }
                    }
                }
            } else if (!contains(ph)) {
                anchor_ply     = p;
                prefix_aborted = true;
                break;
            }
        } else {
            upsert_entry(ph, get_black_eval(ph), incoming_mask, false);
        }

        const Move gm = game_hist[static_cast<size_t>(p)];
        Board b_leg = pref_b;
        if (gm == MOVE_NONE || !is_move_legal(b_leg, gm, b_leg.in_check())) {
            anchor_ply = p;
            break;
        }
        incoming_mask = rep_bit_for_mover(mover);
        pref_b.do_move(gm);
        pref_hist.push_back(gm);
    }

    rep.anchor_ply = anchor_ply;
    rep.end_ply    = anchor_ply;

    const int draw_bias_beval = (us_color == BLACK)
        ? -std::abs(cfg.draw_contempt_cp)
        : +std::abs(cfg.draw_contempt_cp);

    Board cur_b = pref_b;
    std::vector<Move> cur_hist = pref_hist;
    const uint64_t anchor_hash = cur_b.hash();
    const uint32_t mine_visit  = ++sess.exit_mine_counts[anchor_hash];

    const bool ended_in_book =
        (!prefix_aborted && anchor_ply == static_cast<int>(game_hist.size()) && !game_hist.empty());

    if (ended_in_book && outcome == StreakGameOutcome::DRAW) {
        const bool was_more_optimistic = (us_color == BLACK)
            ? (!contains(anchor_hash) || get_black_eval(anchor_hash) > draw_bias_beval)
            : (!contains(anchor_hash) || get_black_eval(anchor_hash) < draw_bias_beval);
        if (was_more_optimistic) {
            upsert_entry(anchor_hash, draw_bias_beval, incoming_mask, true);
        }
        rep.leaf_black_eval    = get_black_eval(anchor_hash, draw_bias_beval);
        rep.in_book_draw_cycle = true;
        rep.action_tag         = "penalized-draw-leaf";
    } else if (!prefix_aborted) {
        // 2. Extend a 0-margin 12.8M-node pure-best trunk from `anchor_ply` up to `+-cutoff` or chunk limit
        const int base_chunk   = std::max(2, cfg.extend_plies);
        const int chunk_plies  = (mine_visit >= 2u)
            ? std::min(cfg.hard_max_book_ply, base_chunk * 2)
            : base_chunk;
        const int target_end   = std::min(cfg.hard_max_book_ply, anchor_ply + chunk_plies);

        std::unordered_set<uint64_t> trunk_seen;
        {
            Board replay_b;
            replay_b.set_startpos();
            trunk_seen.insert(replay_b.hash());
            for (Move m : cur_hist) {
                replay_b.do_move(m);
                trunk_seen.insert(replay_b.hash());
            }
        }

        rep.action_tag = (anchor_ply == 0 || (us_color == WHITE && anchor_ply <= 1))
            ? "seeded-root-trunk"
            : "mined-counterexample-trunk";
        ++sess.trunks_mined;

        for (int ply = anchor_ply; ply < target_end; ++ply) {
            const uint64_t h   = cur_b.hash();
            const Color    stm = cur_b.side_to_move();

            const RepetitionResult rrep = cur_b.repetition_result();
            if (rrep != RepetitionResult::NONE) {
                int term_ev = draw_bias_beval;
                if (rrep == RepetitionResult::SIDE_TO_MOVE_WINS) {
                    term_ev = (stm == BLACK) ? +BOOK_MATE_EVAL : -BOOK_MATE_EVAL;
                    rep.reached_decisive_cutoff = true;
                } else if (rrep == RepetitionResult::SIDE_TO_MOVE_LOSES) {
                    term_ev = (stm == BLACK) ? -BOOK_MATE_EVAL : +BOOK_MATE_EVAL;
                    rep.reached_decisive_cutoff = true;
                }
                upsert_entry(h, term_ev, incoming_mask, true);
                rep.leaf_black_eval = term_ev;
                rep.end_ply         = ply;
                break;
            }

            MoveList legal;
            generate_legal_moves(cur_b, legal);
            if (legal.empty()) {
                const int mate_ev = (stm == BLACK) ? -BOOK_MATE_EVAL : +BOOK_MATE_EVAL;
                upsert_entry(h, mate_ev, incoming_mask, true);
                rep.leaf_black_eval         = mate_ev;
                rep.reached_decisive_cutoff = true;
                rep.end_ply                 = ply;
                break;
            }

            if (ply > anchor_ply && contains(h)) {
                const int cached_ev = get_black_eval(h);
                if (std::abs(cached_ev) >= BOOK_MATE_EVAL) {
                    upsert_entry(h, cached_ev, incoming_mask, false);
                    rep.leaf_black_eval         = cached_ev;
                    rep.reached_decisive_cutoff = true;
                    rep.end_ply                 = ply;
                    break;
                }
            }

            bool ok = false;
            bool ran_live = false;
            const PvBestEvalQueryResult vr = get_or_eval(cur_b, cur_hist, ok, &ran_live);
            if (!ok) {
                break;
            }

            const int cur_beval = compute_direct_node_black_eval(cur_b, vr, cfg.cutoff_threshold_cp);
            upsert_entry(h, cur_beval, incoming_mask, true);
            rep.leaf_black_eval = cur_beval;
            rep.end_ply         = ply;

            const bool hit_cutoff   = (std::abs(cur_beval) >= BOOK_MATE_EVAL);
            const uint8_t next_mask = rep_bit_for_mover(stm);

            if (on_step_log_fn && ran_live) {
                StreakMineStepLog slog{};
                slog.ply_from_startpos = ply;
                slog.mover_color       = stm;
                slog.best_move         = vr.best_move;
                slog.node_hash         = h;
                slog.stored_black_eval = cur_beval;
                slog.stored_rep_mask   = next_mask;
                slog.depth             = vr.depth;
                slog.nodes             = vr.nodes;
                slog.elapsed_ms        = vr.elapsed_ms;
                slog.cutoff_reached    = hit_cutoff;
                slog.pinned_opp_pv1    = false;
                on_step_log_fn(slog);
            }

            Board b_leg = cur_b;
            if (vr.best_move == MOVE_NONE || !is_move_legal(b_leg, vr.best_move, b_leg.in_check())) {
                if (hit_cutoff) rep.reached_decisive_cutoff = true;
                break;
            }

            // Always record `vr.best_move`'s child even when `hit_cutoff` fires so our side
            // actually plays the decisive `+-600 cp` killer move in-book before handing off!
            cur_b.do_move(vr.best_move);
            cur_hist.push_back(vr.best_move);
            incoming_mask = next_mask;
            rep.end_ply   = ply + 1;

            const uint64_t next_h = cur_b.hash();
            int ch_beval = compute_child_stored_black_eval(cur_b, vr.raw_black_eval, cfg.cutoff_threshold_cp);
            const bool cycle_hit = !trunk_seen.insert(next_h).second;
            if (cur_b.repetition_result() == RepetitionResult::DRAW || cycle_hit) {
                ch_beval = draw_bias_beval;
            }
            const bool child_cutoff = (std::abs(ch_beval) >= BOOK_MATE_EVAL);
            upsert_entry(next_h, ch_beval, next_mask,
                         !contains(next_h) || child_cutoff || cycle_hit || (ply + 1 >= target_end));
            rep.leaf_black_eval = get_black_eval(next_h, ch_beval);

            // If this exact `anchor_ply` leaf was already a `+-600` cutoff and the fast engine
            // STILL lost from it (`mine_visit >= 2u`), escort further instead of stopping at ply 0 of extension!
            const bool escort_past_cutoff = (ply <= anchor_ply + 1 && mine_visit >= 2u);
            if (cycle_hit || ((hit_cutoff || child_cutoff) && !escort_past_cutoff)) {
                if (hit_cutoff || child_cutoff) rep.reached_decisive_cutoff = true;
                break;
            }
        }
    }

    // 3. If backed-up root minimax is still unfavorable (< 0 cp) -- e.g. on an inherited dirty DB
    //    where our own true 12.8M-node best move was missing or another fake hole remains on the
    //    root PV -- rescue missing self-PV1 moves along the prefix and run up to 6 PV hole-fix steps.
    if (can_spend_eval() && compute_root_stm_eval() < 0) {
        const uint8_t our_bit = cfg.symmetric_rep_tags
            ? BOOK_REP_BOTH
            : ((us_color == BLACK) ? BOOK_REP_SENTE : BOOK_REP_GOTE);

        Board ub;
        ub.set_startpos();
        std::vector<Move> uhist;
        const int check_lim = std::min<int>(anchor_ply, 24);
        for (int p = 0; p <= check_lim && can_spend_eval(); ++p) {
            if (ub.side_to_move() == us_color) {
                bool ok = false;
                const PvBestEvalQueryResult vr = get_or_eval(ub, uhist, ok);
                if (ok && !vr.is_declare_win && !vr.is_resign && vr.best_move != MOVE_NONE) {
                    Board b_leg = ub;
                    if (is_move_legal(b_leg, vr.best_move, b_leg.in_check())) {
                        const int u_ev = compute_direct_node_black_eval(ub, vr, cfg.cutoff_threshold_cp);
                        upsert_entry(ub.hash(), u_ev, (p == 0 ? BOOK_REP_BOTH : get_rep_mask(ub.hash())), !contains(ub.hash()));

                        Board cb = ub;
                        cb.do_move(vr.best_move);
                        const uint64_t ch = cb.hash();
                        if (!contains(ch) || (get_rep_mask(ch) & our_bit) == 0) {
                            const int cev = compute_child_stored_black_eval(
                                cb, vr.raw_black_eval, cfg.cutoff_threshold_cp);
                            upsert_entry(ch, cev, our_bit, !contains(ch));
                        }
                    }
                }
            }
            if (p >= static_cast<int>(game_hist.size())) break;
            const Move gm = game_hist[static_cast<size_t>(p)];
            Board b_leg = ub;
            if (gm == MOVE_NONE || !is_move_legal(b_leg, gm, b_leg.in_check())) break;
            ub.do_move(gm);
            uhist.push_back(gm);
        }

        int cert_guard = 0;
        while (can_spend_eval() && cert_guard++ < 6) {
            const PvRepairStepReport crep = step_certify_root_pv(
                sess.pv_sess, root_hist, eval_fn,
                [&](uint64_t h, int ev, uint8_t rm) {
                    rep.did_work = true;
                    if (on_record_fn) on_record_fn(h, ev, rm);
                });
            if (crep.action == PvStepAction::CERTIFIED) break;
            if (crep.action == PvStepAction::PLUGGED_OPPONENT_PV1) {
                rep.action_tag = "collapsed-pv-hole";
            }
        }
    }

    rep.evals_used             = evals_used_now();
    rep.new_db_entries         = (size() >= initial_db_size) ? (size() - initial_db_size) : 0u;
    rep.root_minimax_stm_after = compute_root_stm_eval();
    return rep;
}
