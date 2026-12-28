#include "md_tokenizer.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstring>
#include <limits>

namespace mdock {

namespace {

std::string cp_to_utf8(uint32_t cp) {
  std::string s;
  if (cp < 0x80) {
    s.push_back(static_cast<char>(cp));
  } else if (cp < 0x800) {
    s.push_back(static_cast<char>(0xC0 | (cp >> 6)));
    s.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
  } else if (cp < 0x10000) {
    s.push_back(static_cast<char>(0xE0 | (cp >> 12)));
    s.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
    s.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
  } else {
    s.push_back(static_cast<char>(0xF0 | (cp >> 18)));
    s.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
    s.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
    s.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
  }
  return s;
}

bool next_utf8_cp(const std::string& s, size_t& pos, uint32_t& cp) {
  if (pos >= s.size()) return false;
  uint8_t c0 = static_cast<uint8_t>(s[pos]);
  if (c0 < 0x80) {
    cp = c0;
    pos += 1;
    return true;
  }
  if ((c0 & 0xE0) == 0xC0 && pos + 1 < s.size()) {
    cp = ((c0 & 0x1Fu) << 6) | (static_cast<uint8_t>(s[pos + 1]) & 0x3Fu);
    pos += 2;
    return true;
  }
  if ((c0 & 0xF0) == 0xE0 && pos + 2 < s.size()) {
    cp = ((c0 & 0x0Fu) << 12) |
         ((static_cast<uint8_t>(s[pos + 1]) & 0x3Fu) << 6) |
         (static_cast<uint8_t>(s[pos + 2]) & 0x3Fu);
    pos += 3;
    return true;
  }
  if ((c0 & 0xF8) == 0xF0 && pos + 3 < s.size()) {
    cp = ((c0 & 0x07u) << 18) |
         ((static_cast<uint8_t>(s[pos + 1]) & 0x3Fu) << 12) |
         ((static_cast<uint8_t>(s[pos + 2]) & 0x3Fu) << 6) |
         (static_cast<uint8_t>(s[pos + 3]) & 0x3Fu);
    pos += 4;
    return true;
  }
  cp = c0;
  pos += 1;
  return true;
}

bool is_ascii_letter(uint8_t c) { return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z'); }
bool is_ascii_digit(uint8_t c) { return c >= '0' && c <= '9'; }

// Lightweight Qwen/GPT-2-style pre-tokenizer in pure C++ (UTF-8 safe, zero regex deps)
std::vector<std::string> pretokenize_gpt2(const std::string& text) {
  std::vector<std::string> chunks;
  size_t i = 0;
  const size_t n = text.size();
  while (i < n) {
    uint8_t c = static_cast<uint8_t>(text[i]);
    // 1. Newlines
    if (c == '\r' || c == '\n') {
      size_t start = i;
      while (i < n && (text[i] == '\r' || text[i] == '\n')) ++i;
      chunks.push_back(text.substr(start, i - start));
      continue;
    }
    // 2. Leading single space attached to ASCII word (GPT-2 / Qwen pattern: " ?\p{L}+")
    if (c == ' ' && i + 1 < n && is_ascii_letter(static_cast<uint8_t>(text[i + 1]))) {
      size_t start = i;
      i += 2;
      while (i < n && is_ascii_letter(static_cast<uint8_t>(text[i]))) ++i;
      chunks.push_back(text.substr(start, i - start));
      continue;
    }
    // 3. ASCII word
    if (is_ascii_letter(c)) {
      size_t start = i++;
      while (i < n && is_ascii_letter(static_cast<uint8_t>(text[i]))) ++i;
      chunks.push_back(text.substr(start, i - start));
      continue;
    }
    // 4. Digits (Qwen splits digits 1-by-1; grouping <=1 digit preserves Qwen accuracy)
    if (is_ascii_digit(c)) {
      chunks.push_back(text.substr(i, 1));
      ++i;
      continue;
    }
    // 5. Spaces/tabs run
    if (c == ' ' || c == '\t') {
      size_t start = i++;
      while (i < n && (text[i] == ' ' || text[i] == '\t')) ++i;
      // If followed by ASCII letter and run > 1, leave last space to attach to next word
      if (i - start > 1 && i < n && is_ascii_letter(static_cast<uint8_t>(text[i]))) {
        --i;
      }
      chunks.push_back(text.substr(start, i - start));
      continue;
    }
    // 6. Multi-byte UTF-8: group contiguous non-ASCII letters (e.g. CJK words/phrases)
    //    so BPE merges multi-character Chinese/Japanese/Korean words just like Qwen's \p{L}+ regex!
    //    Keep CJK punctuation (U+3000..U+303F, U+FF00..U+FFEF) as single tokens.
    if (c >= 0x80) {
      auto is_cjk_punct = [](uint32_t cp) {
        return (cp >= 0x3000u && cp <= 0x303Fu) || (cp >= 0xFF00u && cp <= 0xFFEFu) ||
               (cp >= 0x2000u && cp <= 0x206Fu);
      };
      size_t start = i;
      uint32_t cp = 0;
      next_utf8_cp(text, i, cp);
      if (!is_cjk_punct(cp)) {
        while (i < n && static_cast<uint8_t>(text[i]) >= 0x80) {
          size_t saved = i;
          uint32_t next_cp = 0;
          next_utf8_cp(text, i, next_cp);
          if (is_cjk_punct(next_cp)) {
            i = saved;
            break;
          }
        }
      }
      chunks.push_back(text.substr(start, i - start));
      continue;
    }
    // 7. Single punctuation / symbol (or leading space + punct handled separately)
    chunks.push_back(text.substr(i, 1));
    ++i;
  }
  return chunks;
}

}  // namespace

void Tokenizer::init_gpt2_byte_tables() {
  bool printable[256] = {};
  for (int b = 33; b <= 126; ++b) printable[b] = true;
  for (int b = 161; b <= 172; ++b) printable[b] = true;
  for (int b = 174; b <= 255; ++b) printable[b] = true;

  uint32_t extra = 256;
  cp_to_byte_.clear();
  for (int b = 0; b < 256; ++b) {
    uint32_t cp = printable[b] ? static_cast<uint32_t>(b) : extra++;
    byte_to_u8_[b] = cp_to_utf8(cp);
    cp_to_byte_[cp] = static_cast<uint8_t>(b);
  }
}

bool Tokenizer::load_from_gguf(const GgufFile& g, std::string& err) {
  init_gpt2_byte_tables();
  model_type_ = g.get_string("tokenizer.ggml.model", "gpt2");
  is_gpt2_byte_bpe_ = (model_type_ == "gpt2" || model_type_ == "bpe");
  is_spm_unigram_ = false;

  if (!g.get_string_array("tokenizer.ggml.tokens", id_to_token_) || id_to_token_.empty()) {
    err = "GGUF missing tokenizer.ggml.tokens";
    return false;
  }
  token_types_.clear();
  g.get_i32_array("tokenizer.ggml.token_type", token_types_);

  token_scores_.clear();
  min_score_ = -10.0f;
  {
    const auto& md = g.metadata();
    auto it = md.find("tokenizer.ggml.scores");
    if (it != md.end() && it->second.kind == GgufValue::ARRAY_SUMMARY &&
        it->second.array_elem_type == 6u && g.mapped_base() != nullptr) {
      const uint64_t cnt = it->second.array_len;
      const uint64_t off = it->second.array_data_offset;
      if (cnt <= (1ULL << 24) && off <= g.mapped_size() &&
          cnt * sizeof(float) <= g.mapped_size() - off) {
        token_scores_.resize(static_cast<size_t>(cnt));
        std::memcpy(token_scores_.data(), g.mapped_base() + off,
                    static_cast<size_t>(cnt * sizeof(float)));
      }
    }
  }

  token_to_id_.clear();
  token_to_id_.reserve(id_to_token_.size());
  special_tokens_.clear();
  std::fill_n(spm_byte_tokens_, 256, -1);
  has_spm_byte_tokens_ = false;
  for (size_t i = 0; i < id_to_token_.size(); ++i) {
    int32_t id = static_cast<int32_t>(i);
    token_to_id_[id_to_token_[i]] = id;
    int32_t tt = (i < token_types_.size()) ? token_types_[i] : 1;
    if ((tt == 3 || tt == 4) && !id_to_token_[i].empty()) {
      special_tokens_.emplace_back(id_to_token_[i], id);
    }
    if (tt == 6 && id_to_token_[i].size() == 6 &&
        id_to_token_[i][0] == '<' && id_to_token_[i][1] == '0' &&
        id_to_token_[i][2] == 'x' && id_to_token_[i][5] == '>') {
      auto hex = [](char c) -> int {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'A' && c <= 'F') return c - 'A' + 10;
        if (c >= 'a' && c <= 'f') return c - 'a' + 10;
        return -1;
      };
      int hi = hex(id_to_token_[i][3]);
      int lo = hex(id_to_token_[i][4]);
      if (hi >= 0 && lo >= 0) {
        spm_byte_tokens_[(hi << 4) | lo] = id;
        has_spm_byte_tokens_ = true;
      }
    }
  }
  // Longest special token first for greedy match
  std::sort(special_tokens_.begin(), special_tokens_.end(),
            [](const auto& a, const auto& b) { return a.first.size() > b.first.size(); });

  bpe_ranks_.clear();
  std::vector<std::string> merges;
  if (g.get_string_array("tokenizer.ggml.merges", merges)) {
    bpe_ranks_.reserve(merges.size());
    for (size_t i = 0; i < merges.size(); ++i) {
      size_t sp = merges[i].find(' ');
      if (sp == std::string::npos) continue;
      std::string key;
      key.reserve(merges[i].size());
      key.append(merges[i], 0, sp);
      key.push_back('\x01');
      key.append(merges[i], sp + 1, std::string::npos);
      bpe_ranks_[std::move(key)] = static_cast<uint32_t>(i);
    }
  }

  auto get_opt_id = [&](const char* key) -> int32_t {
    const auto& md = g.metadata();
    auto it = md.find(key);
    if (it == md.end()) return -1;
    if (it->second.kind == GgufValue::UINT) return static_cast<int32_t>(it->second.u64);
    if (it->second.kind == GgufValue::INT) return static_cast<int32_t>(it->second.i64);
    return -1;
  };
  bos_id_ = get_opt_id("tokenizer.ggml.bos_token_id");
  eos_id_ = get_opt_id("tokenizer.ggml.eos_token_id");
  unk_id_ = get_opt_id("tokenizer.ggml.unknown_token_id");
  cls_id_ = get_opt_id("tokenizer.ggml.cls_token_id");
  sep_id_ = get_opt_id("tokenizer.ggml.seperator_token_id");
  if (sep_id_ < 0) sep_id_ = get_opt_id("tokenizer.ggml.separator_token_id");

  add_bos_ = g.get_bool("tokenizer.ggml.add_bos_token", false);
  add_eos_ = g.get_bool("tokenizer.ggml.add_eos_token", false);
  add_space_prefix_ = g.get_bool("tokenizer.ggml.add_space_prefix", true);
  remove_extra_whitespaces_ = g.get_bool("tokenizer.ggml.remove_extra_whitespaces", true);

  if ((model_type_ == "t5") || (model_type_ == "llama" && bpe_ranks_.empty())) {
    is_spm_unigram_ = true;
    is_gpt2_byte_bpe_ = false;
    if (unk_id_ < 0) {
      auto it = token_to_id_.find("<unk>");
      if (it != token_to_id_.end()) unk_id_ = it->second;
    }
    build_spm_trie();
  }

  extra_eos_ids_.clear();
  if (eos_id_ >= 0) extra_eos_ids_.push_back(eos_id_);
  int32_t eot = get_opt_id("tokenizer.ggml.eot_token_id");
  if (eot >= 0) extra_eos_ids_.push_back(eot);
  for (const char* stop_tok : {"<|im_end|>", "<|endoftext|>", "<|eot_id|>"}) {
    auto it = token_to_id_.find(stop_tok);
    if (it != token_to_id_.end()) extra_eos_ids_.push_back(it->second);
  }
  std::sort(extra_eos_ids_.begin(), extra_eos_ids_.end());
  extra_eos_ids_.erase(std::unique(extra_eos_ids_.begin(), extra_eos_ids_.end()), extra_eos_ids_.end());
  return true;
}

void Tokenizer::build_spm_trie() {
  spm_trie_nodes_.clear();
  spm_trie_edges_.clear();
  std::fill_n(spm_root_child_, 256, -1);

  spm_trie_nodes_.reserve(id_to_token_.size() * 2u);
  spm_trie_edges_.reserve(id_to_token_.size() * 2u);
  spm_trie_nodes_.push_back(TrieNode{-1, -1});  // root = 0

  bool have_min = false;
  float min_s = -10.0f;

  for (size_t i = 0; i < id_to_token_.size(); ++i) {
    const std::string& piece = id_to_token_[i];
    if (piece.empty()) continue;
    int32_t id = static_cast<int32_t>(i);
    int32_t tt = (i < token_types_.size()) ? token_types_[i] : 1;
    // Include NORMAL (1) and USER_DEFINED (4) pieces in the Unigram trie; skip CONTROL (3), UNKNOWN (2), UNUSED (5), BYTE (6)
    if (tt != 1 && tt != 4) continue;
    if (id == bos_id_ || id == eos_id_ || id == unk_id_) continue;

    if (i < token_scores_.size() && std::isfinite(token_scores_[i]) && tt == 1) {
      if (!have_min || token_scores_[i] < min_s) {
        min_s = token_scores_[i];
        have_min = true;
      }
    }

    int32_t cur = 0;
    const uint8_t b0 = static_cast<uint8_t>(piece[0]);
    if (spm_root_child_[b0] < 0) {
      int32_t nid = static_cast<int32_t>(spm_trie_nodes_.size());
      spm_trie_nodes_.push_back(TrieNode{-1, -1});
      spm_root_child_[b0] = nid;
    }
    cur = spm_root_child_[b0];

    for (size_t k = 1; k < piece.size(); ++k) {
      const uint8_t ch = static_cast<uint8_t>(piece[k]);
      int32_t edge = spm_trie_nodes_[static_cast<size_t>(cur)].first_edge;
      int32_t next_node = -1;
      while (edge >= 0) {
        if (spm_trie_edges_[static_cast<size_t>(edge)].ch == ch) {
          next_node = spm_trie_edges_[static_cast<size_t>(edge)].child;
          break;
        }
        edge = spm_trie_edges_[static_cast<size_t>(edge)].next_edge;
      }
      if (next_node < 0) {
        next_node = static_cast<int32_t>(spm_trie_nodes_.size());
        spm_trie_nodes_.push_back(TrieNode{-1, -1});
        int32_t eid = static_cast<int32_t>(spm_trie_edges_.size());
        spm_trie_edges_.push_back(TrieEdge{ch, spm_trie_nodes_[static_cast<size_t>(cur)].first_edge, next_node});
        spm_trie_nodes_[static_cast<size_t>(cur)].first_edge = eid;
      }
      cur = next_node;
    }
    if (spm_trie_nodes_[static_cast<size_t>(cur)].token_id < 0) {
      spm_trie_nodes_[static_cast<size_t>(cur)].token_id = id;
    }
  }
  min_score_ = have_min ? min_s : -10.0f;
}

void Tokenizer::encode_spm_unigram(const std::string& text, std::vector<int32_t>& out) const {
  if (text.empty()) return;

  auto is_ws_cp = [](uint32_t cp) -> bool {
    return cp == ' ' || cp == '\t' || cp == '\n' || cp == '\r' || cp == '\f' || cp == '\v' ||
           cp == 0x00A0u || cp == 0x1680u || (cp >= 0x2000u && cp <= 0x200Au) ||
           cp == 0x2028u || cp == 0x2029u || cp == 0x202Fu || cp == 0x205Fu ||
           cp == 0x3000u || cp == 0xFEFFu;
  };

  // Step 1: Normalize whitespace and replace spaces with U+2581 ('▁')
  std::string cleaned;
  cleaned.reserve(text.size() + 8u);
  if (remove_extra_whitespaces_) {
    size_t pos = 0;
    bool in_ws = true;  // trims leading whitespace
    bool pending_space = false;
    while (pos < text.size()) {
      size_t prev = pos;
      uint32_t cp = 0;
      next_utf8_cp(text, pos, cp);
      if (is_ws_cp(cp)) {
        if (!in_ws) pending_space = true;
        in_ws = true;
      } else {
        if (pending_space) {
          cleaned.push_back(' ');
          pending_space = false;
        }
        cleaned.append(text, prev, pos - prev);
        in_ws = false;
      }
    }
  } else {
    cleaned = text;
  }

  if (cleaned.empty()) return;

  std::string norm;
  norm.reserve(cleaned.size() * 2u + 4u);
  if (add_space_prefix_) {
    // Only prepend U+2581 if not already starting with U+2581
    bool starts_with_sp = (cleaned.size() >= 3u &&
                           static_cast<uint8_t>(cleaned[0]) == 0xE2 &&
                           static_cast<uint8_t>(cleaned[1]) == 0x96 &&
                           static_cast<uint8_t>(cleaned[2]) == 0x81);
    if (!starts_with_sp && cleaned[0] != ' ') {
      norm.append("\xE2\x96\x81");
    }
  }
  for (size_t i = 0; i < cleaned.size(); ++i) {
    if (cleaned[i] == ' ') {
      norm.append("\xE2\x96\x81");
    } else {
      norm.push_back(cleaned[i]);
    }
  }

  // Step 2: Build UTF-8 codepoint boundary map
  const size_t nbytes = norm.size();
  std::vector<size_t> cp_off;
  cp_off.reserve(nbytes + 1u);
  std::vector<int32_t> byte_to_cp(nbytes + 1u, -1);
  {
    size_t pos = 0;
    while (pos < nbytes) {
      byte_to_cp[pos] = static_cast<int32_t>(cp_off.size());
      cp_off.push_back(pos);
      uint32_t cp = 0;
      next_utf8_cp(norm, pos, cp);
    }
    byte_to_cp[nbytes] = static_cast<int32_t>(cp_off.size());
    cp_off.push_back(nbytes);
  }
  const size_t M = cp_off.size() - 1u;
  if (M == 0) return;

  // Step 3: Viterbi DP maximizing sum of piece log-prob scores
  const double kNegInf = -std::numeric_limits<double>::infinity();
  const double unk_penalty = static_cast<double>(min_score_) - 10.0;
  std::vector<double> dp_score(M + 1u, kNegInf);
  std::vector<int32_t> dp_prev(M + 1u, -1);
  std::vector<int32_t> dp_tok(M + 1u, -1);  // -1 indicates unknown single-codepoint fallback
  dp_score[0] = 0.0;

  for (size_t i = 0; i < M; ++i) {
    const double base_score = dp_score[i];
    if (base_score == kNegInf) continue;

    const size_t start = cp_off[i];
    bool matched_single_cp = false;
    const size_t single_end = cp_off[i + 1u];

    if (!spm_trie_nodes_.empty()) {
      const uint8_t b0 = static_cast<uint8_t>(norm[start]);
      int32_t node = spm_root_child_[b0];
      size_t p = start + 1u;
      while (node >= 0) {
        const int32_t tid = spm_trie_nodes_[static_cast<size_t>(node)].token_id;
        if (tid >= 0) {
          const int32_t j = byte_to_cp[p];
          if (j > static_cast<int32_t>(i)) {
            if (p == single_end) matched_single_cp = true;
            float sc = 0.0f;
            int32_t tt = (static_cast<size_t>(tid) < token_types_.size()) ? token_types_[static_cast<size_t>(tid)] : 1;
            if (tt == 4) {
              sc = 0.0f;  // USER_DEFINED tokens match with score 0.0 in SPM
            } else if (static_cast<size_t>(tid) < token_scores_.size()) {
              sc = token_scores_[static_cast<size_t>(tid)];
            }
            const double cand = base_score + static_cast<double>(sc);
            if (cand > dp_score[static_cast<size_t>(j)]) {
              dp_score[static_cast<size_t>(j)] = cand;
              dp_prev[static_cast<size_t>(j)] = static_cast<int32_t>(i);
              dp_tok[static_cast<size_t>(j)] = tid;
            }
          }
        }
        if (p >= nbytes) break;
        const uint8_t ch = static_cast<uint8_t>(norm[p]);
        int32_t edge = spm_trie_nodes_[static_cast<size_t>(node)].first_edge;
        int32_t next_node = -1;
        while (edge >= 0) {
          if (spm_trie_edges_[static_cast<size_t>(edge)].ch == ch) {
            next_node = spm_trie_edges_[static_cast<size_t>(edge)].child;
            break;
          }
          edge = spm_trie_edges_[static_cast<size_t>(edge)].next_edge;
        }
        node = next_node;
        ++p;
      }
    }

    // Fallback: single codepoint -> <unk> (or byte tokens) if not matched or as low-score path
    if (!matched_single_cp) {
      const double cand = base_score + unk_penalty;
      if (cand > dp_score[i + 1u]) {
        dp_score[i + 1u] = cand;
        dp_prev[i + 1u] = static_cast<int32_t>(i);
        dp_tok[i + 1u] = -1;
      }
    }
  }

  // Step 4: Backtrack best path
  std::vector<std::pair<int32_t, size_t>> rev;  // (tok_id or -1, cp_index)
  for (int32_t cur = static_cast<int32_t>(M); cur > 0;) {
    int32_t prev = dp_prev[static_cast<size_t>(cur)];
    if (prev < 0) break;
    rev.emplace_back(dp_tok[static_cast<size_t>(cur)], static_cast<size_t>(prev));
    cur = prev;
  }
  std::reverse(rev.begin(), rev.end());

  bool last_was_unk = false;
  for (const auto& [tid, cpi] : rev) {
    if (tid >= 0) {
      out.push_back(tid);
      last_was_unk = false;
    } else if (has_spm_byte_tokens_) {
      const size_t b_start = cp_off[cpi];
      const size_t b_end = cp_off[cpi + 1u];
      for (size_t b = b_start; b < b_end; ++b) {
        int32_t btid = spm_byte_tokens_[static_cast<uint8_t>(norm[b])];
        if (btid >= 0) out.push_back(btid);
        else if (unk_id_ >= 0) out.push_back(unk_id_);
      }
      last_was_unk = false;
    } else if (unk_id_ >= 0) {
      if (!last_was_unk) {
        out.push_back(unk_id_);
        last_was_unk = true;
      }
    }
  }
}

bool Tokenizer::is_eos(int32_t id) const {
  return std::find(extra_eos_ids_.begin(), extra_eos_ids_.end(), id) != extra_eos_ids_.end();
}

bool Tokenizer::is_special(int32_t id) const {
  if (id < 0 || static_cast<size_t>(id) >= id_to_token_.size()) return true;
  if (static_cast<size_t>(id) < token_types_.size()) {
    int32_t tt = token_types_[static_cast<size_t>(id)];
    return (tt == 3 || tt == 4);
  }
  return false;
}

void Tokenizer::encode_chunk_bpe(const std::string& chunk, std::vector<int32_t>& out) const {
  if (chunk.empty()) return;
  std::vector<std::string> syms;
  if (is_gpt2_byte_bpe_) {
    syms.reserve(chunk.size());
    for (unsigned char b : chunk) syms.push_back(byte_to_u8_[b]);
  } else {
    // SentencePiece fallback: split by UTF-8 codepoints (replacing ' ' with U+2581)
    size_t pos = 0;
    while (pos < chunk.size()) {
      size_t start = pos;
      uint32_t cp = 0;
      next_utf8_cp(chunk, pos, cp);
      if (cp == ' ') syms.push_back("\xE2\x96\x81");
      else syms.push_back(chunk.substr(start, pos - start));
    }
  }

  // Fast direct hit when whole mapped string is a single vocab token
  if (syms.size() > 1) {
    std::string whole;
    for (const auto& s : syms) whole += s;
    auto it = token_to_id_.find(whole);
    if (it != token_to_id_.end()) {
      out.push_back(it->second);
      return;
    }
  }

  // Greedy lowest-rank BPE merges
  while (syms.size() > 1) {
    uint32_t best_rank = std::numeric_limits<uint32_t>::max();
    size_t best_idx = std::string::npos;
    std::string key;
    for (size_t i = 0; i + 1 < syms.size(); ++i) {
      key.clear();
      key.reserve(syms[i].size() + 1 + syms[i + 1].size());
      key.append(syms[i]);
      key.push_back('\x01');
      key.append(syms[i + 1]);
      auto it = bpe_ranks_.find(key);
      if (it != bpe_ranks_.end() && it->second < best_rank) {
        best_rank = it->second;
        best_idx = i;
      }
    }
    if (best_idx == std::string::npos) break;
    syms[best_idx] += syms[best_idx + 1];
    syms.erase(syms.begin() + static_cast<ptrdiff_t>(best_idx + 1));
  }

  for (const auto& s : syms) {
    auto it = token_to_id_.find(s);
    if (it != token_to_id_.end()) {
      out.push_back(it->second);
    } else if (is_gpt2_byte_bpe_) {
      // Fallback byte-by-byte
      for (unsigned char b : s) {
        auto bit = token_to_id_.find(byte_to_u8_[b]);
        if (bit != token_to_id_.end()) out.push_back(bit->second);
      }
    }
  }
}

std::vector<int32_t> Tokenizer::encode(const std::string& text, bool add_bos_token, bool parse_special) const {
  std::vector<int32_t> out;
  if (add_bos_token && bos_id_ >= 0) out.push_back(bos_id_);

  auto encode_plain = [&](const std::string& seg) {
    if (seg.empty()) return;
    if (is_spm_unigram_) {
      encode_spm_unigram(seg, out);
    } else if (is_gpt2_byte_bpe_) {
      for (const auto& chunk : pretokenize_gpt2(seg)) {
        encode_chunk_bpe(chunk, out);
      }
    } else {
      encode_chunk_bpe(seg, out);
    }
  };

  if (!parse_special || special_tokens_.empty()) {
    encode_plain(text);
    return out;
  }

  size_t pos = 0;
  size_t plain_start = 0;
  while (pos < text.size()) {
    // Quick pre-filter: special tokens almost always start with '<' or '['
    bool matched = false;
    if (text[pos] == '<' || text[pos] == '[') {
      for (const auto& sp : special_tokens_) {
        if (pos + sp.first.size() <= text.size() &&
            text.compare(pos, sp.first.size(), sp.first) == 0) {
          if (pos > plain_start) encode_plain(text.substr(plain_start, pos - plain_start));
          out.push_back(sp.second);
          pos += sp.first.size();
          plain_start = pos;
          matched = true;
          break;
        }
      }
    }
    if (!matched) ++pos;
  }
  if (plain_start < text.size()) encode_plain(text.substr(plain_start));
  return out;
}

std::vector<int32_t> Tokenizer::encode_for_embedding(const std::string& text) const {
  std::vector<int32_t> out;
  const int32_t start_id = (bos_id_ >= 0) ? bos_id_ : cls_id_;
  const int32_t end_id = (eos_id_ >= 0) ? eos_id_ : sep_id_;
  if (add_bos_ && start_id >= 0) {
    out.push_back(start_id);
  }
  auto body = encode(text, false, false);
  out.insert(out.end(), body.begin(), body.end());
  if (add_eos_ && end_id >= 0) {
    out.push_back(end_id);
  }
  return out;
}

std::string Tokenizer::decode_token(int32_t id, bool skip_special) const {
  if (id < 0 || static_cast<size_t>(id) >= id_to_token_.size()) return "";
  const std::string& tok = id_to_token_[static_cast<size_t>(id)];
  if (is_special(id)) {
    if (skip_special && tok != "<think>" && tok != "</think>" &&
        tok != "<tool_call>" && tok != "</tool_call>") {
      return "";
    }
    return tok;
  }
  if (!is_gpt2_byte_bpe_) {
    // SentencePiece: replace U+2581 with space
    std::string out;
    size_t pos = 0;
    while (pos < tok.size()) {
      if (pos + 2 < tok.size() &&
          static_cast<uint8_t>(tok[pos]) == 0xE2 &&
          static_cast<uint8_t>(tok[pos + 1]) == 0x96 &&
          static_cast<uint8_t>(tok[pos + 2]) == 0x81) {
        out.push_back(' ');
        pos += 3;
      } else {
        out.push_back(tok[pos++]);
      }
    }
    return out;
  }

  std::string out;
  out.reserve(tok.size());
  size_t pos = 0;
  while (pos < tok.size()) {
    size_t prev = pos;
    uint32_t cp = 0;
    next_utf8_cp(tok, pos, cp);
    auto it = cp_to_byte_.find(cp);
    if (it != cp_to_byte_.end()) {
      out.push_back(static_cast<char>(it->second));
    } else {
      out.append(tok, prev, pos - prev);
    }
  }
  return out;
}

std::string Tokenizer::decode(const std::vector<int32_t>& ids, bool skip_special) const {
  std::string out;
  for (int32_t id : ids) out += decode_token(id, skip_special);
  return out;
}

std::string Tokenizer::format_chat_prompt(const std::string& user_msg, const std::string& system_msg) const {
  // ChatML (Qwen2 / Qwen2.5 / Qwen3 / Qwen4)
  if (token_to_id_.count("<|im_start|>") && token_to_id_.count("<|im_end|>")) {
    std::string s;
    if (!system_msg.empty()) {
      s += "<|im_start|>system\n" + system_msg + "<|im_end|>\n";
    }
    s += "<|im_start|>user\n" + user_msg + "<|im_end|>\n<|im_start|>assistant\n";
    return s;
  }
  // Llama-3 chat template
  if (token_to_id_.count("<|start_header_id|>") && token_to_id_.count("<|eot_id|>")) {
    std::string s = "<|begin_of_text|>";
    if (!system_msg.empty()) {
      s += "<|start_header_id|>system<|end_header_id|>\n\n" + system_msg + "<|eot_id|>";
    }
    s += "<|start_header_id|>user<|end_header_id|>\n\n" + user_msg + "<|eot_id|>";
    s += "<|start_header_id|>assistant<|end_header_id|>\n\n";
    return s;
  }
  return user_msg;
}

FormattedChatPrompt Tokenizer::encode_chat_messages(const std::vector<ChatTurn>& messages,
                                                    const ChatFormatOptions& opts) const {
  FormattedChatPrompt out;
  auto trim_ws = [](const std::string& s) -> std::string {
    size_t b = 0;
    while (b < s.size() && std::isspace(static_cast<unsigned char>(s[b]))) ++b;
    size_t e = s.size();
    while (e > b && std::isspace(static_cast<unsigned char>(s[e - 1]))) --e;
    return s.substr(b, e - b);
  };
  auto escape_json_str = [](const std::string& s) -> std::string {
    static constexpr char kHex[] = "0123456789abcdef";
    std::string res;
    res.reserve(s.size());
    for (unsigned char c : s) {
      switch (c) {
        case '"':  res.append("\\\""); break;
        case '\\': res.append("\\\\"); break;
        case '\b': res.append("\\b"); break;
        case '\f': res.append("\\f"); break;
        case '\n': res.append("\\n"); break;
        case '\r': res.append("\\r"); break;
        case '\t': res.append("\\t"); break;
        default:
          if (c < 0x20u) {
            res.append("\\u00");
            res.push_back(kHex[(c >> 4) & 0xFu]);
            res.push_back(kHex[c & 0xFu]);
          } else {
            res.push_back(static_cast<char>(c));
          }
          break;
      }
    }
    return res;
  };
  auto append_vec = [&](const std::vector<int32_t>& ids) {
    out.token_ids.insert(out.token_ids.end(), ids.begin(), ids.end());
  };
  auto append_special = [&](const std::string& s) {
    if (!s.empty()) append_vec(encode(s, false, true));
  };
  auto append_text = [&](const std::string& s) {
    if (!s.empty()) append_vec(encode(s, false, false));
  };
  auto append_tag = [&](const std::string& tag) {
    if (token_to_id_.count(tag)) {
      append_special(tag);
    } else {
      append_text(tag);
    }
  };

  auto append_turn_content = [&](const ChatTurn& msg) {
    if (msg.parts.empty()) {
      append_text(msg.content);
      return;
    }
    for (const auto& part : msg.parts) {
      if (part.kind == ChatContentPart::Kind::Text) {
        append_text(part.text);
        continue;
      }
      const auto idx = part.image_index;
      const uint32_t count = idx < opts.image_token_counts.size() ? opts.image_token_counts[idx] : 0u;
      auto marker = [&](const char* name) {
        auto it = token_to_id_.find(name);
        if (it != token_to_id_.end()) out.token_ids.push_back(it->second);
        else append_text(name);
      };
      marker("<|vision_start|>");
      out.image_spans.push_back({idx, static_cast<uint32_t>(out.token_ids.size()), count});
      auto pad = token_to_id_.find("<|image_pad|>");
      out.token_ids.insert(out.token_ids.end(), count, pad == token_to_id_.end() ? 248056 : pad->second);
      marker("<|vision_end|>");
    }
  };

  const bool has_media = std::any_of(messages.begin(), messages.end(), [](const ChatTurn& turn) {
    return std::any_of(turn.parts.begin(), turn.parts.end(), [](const ChatContentPart& part) {
      return part.kind == ChatContentPart::Kind::Image;
    });
  });

  // Reorder contiguous role == "tool" runs to match the preceding assistant message's
  // tool_calls[].id order whenever every tool_call_id in the run resolves.
  std::vector<size_t> order(messages.size());
  for (size_t i = 0; i < messages.size(); ++i) order[i] = i;
  for (size_t i = 0; !has_media && i < messages.size();) {
    if (messages[i].role != "tool") {
      ++i;
      continue;
    }
    size_t run_end = i;
    while (run_end < messages.size() && messages[run_end].role == "tool") {
      ++run_end;
    }
    if (run_end - i > 1 && i > 0 && messages[i - 1].role == "assistant" &&
        !messages[i - 1].tool_calls.empty()) {
      std::unordered_map<std::string, size_t> id_to_pos;
      const auto& prev_tcs = messages[i - 1].tool_calls;
      id_to_pos.reserve(prev_tcs.size());
      for (size_t k = 0; k < prev_tcs.size(); ++k) {
        if (!prev_tcs[k].id.empty() && id_to_pos.find(prev_tcs[k].id) == id_to_pos.end()) {
          id_to_pos[prev_tcs[k].id] = k;
        }
      }
      bool all_resolved = true;
      for (size_t j = i; j < run_end; ++j) {
        if (messages[j].tool_call_id.empty() ||
            id_to_pos.find(messages[j].tool_call_id) == id_to_pos.end()) {
          all_resolved = false;
          break;
        }
      }
      if (all_resolved) {
        std::stable_sort(order.begin() + static_cast<ptrdiff_t>(i),
                         order.begin() + static_cast<ptrdiff_t>(run_end),
                         [&](size_t a, size_t b) {
                           return id_to_pos.at(messages[a].tool_call_id) <
                                  id_to_pos.at(messages[b].tool_call_id);
                         });
      }
    }
    i = run_end;
  }

  const bool has_tools = !opts.tools_json.empty() && opts.tool_choice != "none";
  auto tool_choice_instruction = [&]() -> std::string {
    if (opts.tool_choice == "required") {
      return "\n\nYou must call at least one tool.";
    }
    constexpr const char* kFnPrefix = "function:";
    constexpr size_t kFnPrefixLen = 9;
    if (opts.tool_choice.size() > kFnPrefixLen &&
        opts.tool_choice.compare(0, kFnPrefixLen, kFnPrefix) == 0) {
      return "\n\nYou must call the function " + opts.tool_choice.substr(kFnPrefixLen) + ".";
    }
    return {};
  };

  auto append_json_tools_block = [&](bool leading_sep) {
    if (leading_sep) append_text("\n\n");
    append_text(
        "# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
        "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n");
    for (const auto& tj : opts.tools_json) {
      append_text(tj);
      append_text("\n");
    }
    append_text(
        "</tools>\n\nFor each function call, return a json object with function name and "
        "arguments within <tool_call></tool_call> XML tags:\n");
    append_tag("<tool_call>");
    append_text("\n{\"name\": <function-name>, \"arguments\": <args-json-object>}\n");
    append_tag("</tool_call>");
    std::string tc_instr = tool_choice_instruction();
    if (!tc_instr.empty()) {
      append_text(tc_instr);
    }
  };

  ptrdiff_t last_turn_idx = -1;
  for (size_t i = 0; i < order.size(); ++i) {
    const std::string& r = messages[order[i]].role;
    if (r == "user" || r == "tool") last_turn_idx = static_cast<ptrdiff_t>(i);
  }

  // 1. Exact qwen4exp GGUF chat_template logic (with anti-injection parse_special=false on bodies)
  if (opts.arch == "qwen4exp") {
    std::string effort;
    if (!opts.enable_thinking || opts.reasoning_effort == "off") {
      effort = "off";
    } else if (!opts.reasoning_effort.empty()) {
      effort = opts.reasoning_effort;
    } else {
      effort = "high";
    }

    append_special("<|im_start|>system\n");
    append_text("Reasoning effort is set to " + effort + ".");
    if (has_tools) {
      append_text(
          "\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
          "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n");
      for (const auto& tj : opts.tools_json) {
        append_text(tj);
        append_text("\n");
      }
      append_text("</tools>\n\nIf you choose to call a function, use exactly this format:\n");
      append_special("<tool_call>");
      append_text(
          "\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n"
          "</parameter>\n</function>\n");
      append_special("</tool_call>");
      std::string tc_instr = tool_choice_instruction();
      if (!tc_instr.empty()) {
        append_text(tc_instr);
      }
    }
    append_special("<|im_end|>\n");

    for (size_t i = 0; i < order.size(); ++i) {
      if (static_cast<ptrdiff_t>(i) == last_turn_idx && (order.size() > 1 || has_tools)) {
        out.prefix_checkpoint_pos = static_cast<uint32_t>(out.token_ids.size());
      }
      const auto& msg = messages[order[i]];
      std::string role = (msg.role == "developer") ? "system" : msg.role;
      if (role == "system" || role == "user") {
        append_special("<|im_start|>" + role + "\n");
        append_turn_content(msg);
        append_special("<|im_end|>\n");
      } else if (role == "assistant") {
        std::string trimmed_reasoning = trim_ws(msg.reasoning_content);
        append_special("<|im_start|>assistant\n<think>");
        append_text(trimmed_reasoning);
        append_special("</think>");
        if (msg.parts.empty()) append_text(trim_ws(msg.content));
        else append_turn_content(msg);
        for (const auto& tc : msg.tool_calls) {
          append_special("<tool_call>");
          append_text("\n<function=" + tc.name + ">\n");
          for (const auto& p : tc.params) {
            append_text("<parameter=" + p.name + ">\n" + p.value + "\n</parameter>\n");
          }
          append_text("</function>\n");
          append_special("</tool_call>");
        }
        append_special("<|im_end|>\n");
      } else if (role == "tool") {
        append_special("<|im_start|>tool\n");
        append_turn_content(msg);
        append_special("\n<|im_end|>\n");
      } else {
        append_special("<|im_start|>");
        append_text(role);
        append_special("\n");
        append_turn_content(msg);
        append_special("<|im_end|>\n");
      }
    }

    if (opts.add_generation_prompt) {
      if (effort == "off") {
        append_special("<|im_start|>assistant\n<think></think>");
        out.prompt_starts_in_think = false;
      } else {
        append_special("<|im_start|>assistant\n<think>");
        out.prompt_starts_in_think = true;
      }
    }
    return out;
  }

  auto emit_json_tool_calls = [&](const ChatTurn& msg) {
    bool need_nl = (!msg.parts.empty() || !msg.content.empty());
    for (const auto& tc : msg.tool_calls) {
      if (need_nl) append_text("\n");
      need_nl = true;
      append_tag("<tool_call>");
      const std::string args = tc.arguments_json.empty() ? std::string("{}") : tc.arguments_json;
      append_text("\n{\"name\": \"" + escape_json_str(tc.name) + "\", \"arguments\": " + args + "}\n");
      append_tag("</tool_call>");
    }
  };

  // 2. ChatML (Qwen2 / Qwen2.5 / Qwen3)
  if (token_to_id_.count("<|im_start|>") && token_to_id_.count("<|im_end|>")) {
    const bool first_is_system =
        !order.empty() &&
        (messages[order[0]].role == "system" || messages[order[0]].role == "developer");
    if (has_tools && !first_is_system) {
      append_special("<|im_start|>system\n");
      append_json_tools_block(false);
      append_special("<|im_end|>\n");
    }
    for (size_t i = 0; i < order.size(); ++i) {
      if (static_cast<ptrdiff_t>(i) == last_turn_idx && (order.size() > 1 || has_tools)) {
        out.prefix_checkpoint_pos = static_cast<uint32_t>(out.token_ids.size());
      }
      const auto& msg = messages[order[i]];
      std::string role = (msg.role == "developer") ? "system" : msg.role;
      if (role == "tool") {
        append_special("<|im_start|>user\n");
        append_tag("<tool_response>");
        append_text("\n");
        append_turn_content(msg);
        append_text("\n");
        append_tag("</tool_response>");
        append_special("<|im_end|>\n");
      } else if (role == "assistant") {
        append_special("<|im_start|>assistant\n");
        append_turn_content(msg);
        if (!msg.tool_calls.empty()) {
          emit_json_tool_calls(msg);
        }
        append_special("<|im_end|>\n");
      } else {
        append_special("<|im_start|>");
        append_text(role);
        append_special("\n");
        append_turn_content(msg);
        if (has_tools && i == 0 && first_is_system) {
          append_json_tools_block((!msg.parts.empty() || !msg.content.empty()));
        }
        append_special("<|im_end|>\n");
      }
    }
    if (opts.add_generation_prompt) {
      append_special("<|im_start|>assistant\n");
      if ((opts.arch == "qwen3" || opts.arch == "qwen3moe") && !opts.enable_thinking) {
        append_special("<think>\n\n</think>\n\n");
      }
      out.prompt_starts_in_think = false;
    }
    return out;
  }

  // 3. Llama-3 chat template
  if (token_to_id_.count("<|start_header_id|>") && token_to_id_.count("<|eot_id|>")) {
    if (token_to_id_.count("<|begin_of_text|>")) {
      append_special("<|begin_of_text|>");
    } else if (bos_id_ >= 0) {
      out.token_ids.push_back(bos_id_);
    }
    const bool first_is_system =
        !order.empty() &&
        (messages[order[0]].role == "system" || messages[order[0]].role == "developer");
    if (has_tools && !first_is_system) {
      append_special("<|start_header_id|>system<|end_header_id|>\n\n");
      append_json_tools_block(false);
      append_special("<|eot_id|>");
    }
    for (size_t i = 0; i < order.size(); ++i) {
      if (static_cast<ptrdiff_t>(i) == last_turn_idx && (order.size() > 1 || has_tools)) {
        out.prefix_checkpoint_pos = static_cast<uint32_t>(out.token_ids.size());
      }
      const auto& msg = messages[order[i]];
      std::string role = (msg.role == "developer") ? "system" : msg.role;
      if (role == "tool") {
        append_special("<|start_header_id|>tool<|end_header_id|>\n\n");
        append_tag("<tool_response>");
        append_text("\n");
        append_turn_content(msg);
        append_text("\n");
        append_tag("</tool_response>");
        append_special("<|eot_id|>");
      } else if (role == "assistant") {
        append_special("<|start_header_id|>assistant<|end_header_id|>\n\n");
        append_turn_content(msg);
        if (!msg.tool_calls.empty()) {
          emit_json_tool_calls(msg);
        }
        append_special("<|eot_id|>");
      } else {
        append_special("<|start_header_id|>");
        append_text(role);
        append_special("<|end_header_id|>\n\n");
        append_turn_content(msg);
        if (has_tools && i == 0 && first_is_system) {
          append_json_tools_block((!msg.parts.empty() || !msg.content.empty()));
        }
        append_special("<|eot_id|>");
      }
    }
    if (opts.add_generation_prompt) {
      append_special("<|start_header_id|>assistant<|end_header_id|>\n\n");
    }
    out.prompt_starts_in_think = false;
    return out;
  }

  // 4. Plain fallback
  if (add_bos_ && bos_id_ >= 0) {
    out.token_ids.push_back(bos_id_);
  }
  for (size_t i = 0; i < order.size(); ++i) {
    if (static_cast<ptrdiff_t>(i) == last_turn_idx && order.size() > 1) {
      out.prefix_checkpoint_pos = static_cast<uint32_t>(out.token_ids.size());
    }
    append_turn_content(messages[order[i]]);
    if (i + 1 < order.size()) append_text("\n");
  }
  out.prompt_starts_in_think = false;
  return out;
}

}  // namespace mdock
