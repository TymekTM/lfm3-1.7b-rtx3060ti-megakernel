#pragma once

#include <string>
#include <vector>
#include <unordered_map>
#include <cstdint>
#include <algorithm>
#include <queue>
#include <cstdio>

struct ChatMessage {
    std::string role;
    std::string content;
};

class LFM3Tokenizer {
public:
    std::vector<std::string> id_to_token;
    std::vector<std::string> id_to_bytes; // decoded raw bytes per token (special tokens -> empty or text)
    std::vector<int32_t>     token_types;
    std::unordered_map<std::string, int> token_to_id;
    std::unordered_map<uint64_t, int>    merge_rank; // (tok_a << 32) | tok_b -> rank
    std::vector<std::pair<std::string, int>> special_tokens; // sorted longest-first

    int bos_id      = 124894; // <|startoftext|>
    int eos_id      = 124900; // <|im_end|>
    int eot_id      = 124895; // <|endoftext|>
    int im_start_id = 124899; // <|im_start|>

    std::string byte_to_utf8[256];
    std::unordered_map<uint32_t, uint8_t> cp_to_byte;

    static void append_utf8(std::string& s, uint32_t cp) {
        if (cp < 0x80) { s.push_back((char)cp); }
        else if (cp < 0x800) {
            s.push_back((char)(0xC0 | (cp >> 6)));
            s.push_back((char)(0x80 | (cp & 0x3F)));
        } else if (cp < 0x10000) {
            s.push_back((char)(0xE0 | (cp >> 12)));
            s.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
            s.push_back((char)(0x80 | (cp & 0x3F)));
        } else {
            s.push_back((char)(0xF0 | (cp >> 18)));
            s.push_back((char)(0x80 | ((cp >> 12) & 0x3F)));
            s.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
            s.push_back((char)(0x80 | (cp & 0x3F)));
        }
    }

    static uint32_t next_utf8_cp(const std::string& s, size_t& i) {
        unsigned char c = (unsigned char)s[i];
        if (c < 0x80) { i += 1; return c; }
        if ((c & 0xE0) == 0xC0 && i + 1 < s.size()) {
            uint32_t cp = ((c & 0x1F) << 6) | ((unsigned char)s[i+1] & 0x3F);
            i += 2; return cp;
        }
        if ((c & 0xF0) == 0xE0 && i + 2 < s.size()) {
            uint32_t cp = ((c & 0x0F) << 12) | (((unsigned char)s[i+1] & 0x3F) << 6) | ((unsigned char)s[i+2] & 0x3F);
            i += 3; return cp;
        }
        if ((c & 0xF8) == 0xF0 && i + 3 < s.size()) {
            uint32_t cp = ((c & 0x07) << 18) | (((unsigned char)s[i+1] & 0x3F) << 12)
                        | (((unsigned char)s[i+2] & 0x3F) << 6) | ((unsigned char)s[i+3] & 0x3F);
            i += 4; return cp;
        }
        i += 1;
        return c;
    }

    void init_gpt2_byte_map() {
        bool direct[256] = {};
        for (int b = 33;  b <= 126; ++b) direct[b] = true;
        for (int b = 161; b <= 172; ++b) direct[b] = true;
        for (int b = 174; b <= 255; ++b) direct[b] = true;
        int extra = 0;
        for (int b = 0; b < 256; ++b) {
            uint32_t cp = direct[b] ? (uint32_t)b : (uint32_t)(256 + extra++);
            byte_to_utf8[b].clear();
            append_utf8(byte_to_utf8[b], cp);
            cp_to_byte[cp] = (uint8_t)b;
        }
    }

    void init(const std::vector<std::string>& vocab,
              const std::vector<std::string>& merges,
              const std::vector<int32_t>& ttypes,
              int bos, int eos)
    {
        init_gpt2_byte_map();
        id_to_token = vocab;
        token_types = ttypes;
        bos_id = bos;
        eos_id = eos;

        token_to_id.reserve(vocab.size() * 2);
        id_to_bytes.resize(vocab.size());
        special_tokens.clear();

        for (int i = 0; i < (int)vocab.size(); ++i) {
            token_to_id[vocab[i]] = i;
            int tt = (i < (int)ttypes.size()) ? ttypes[i] : 1;
            if (tt == 3 || tt == 4) {
                // Control / user-defined special token
                if (!vocab[i].empty()) special_tokens.push_back({vocab[i], i});
                id_to_bytes[i] = (tt == 4) ? vocab[i] : ""; // keep <think></think> visible if requested, hide control tokens
            } else {
                // Decode GPT-2 byte-level unicode string to raw bytes
                std::string raw;
                size_t p = 0;
                while (p < vocab[i].size()) {
                    uint32_t cp = next_utf8_cp(vocab[i], p);
                    auto it = cp_to_byte.find(cp);
                    if (it != cp_to_byte.end()) raw.push_back((char)it->second);
                    else append_utf8(raw, cp);
                }
                id_to_bytes[i] = std::move(raw);
            }
        }
        // Keep only high-priority text special tokens (skip 3000+ <|img_row_...|> vision tokens unless needed)
        std::vector<std::pair<std::string, int>> filtered;
        for (auto& kv : special_tokens) {
            if (kv.first.rfind("<|img_row_", 0) == 0) continue;
            filtered.push_back(kv);
        }
        special_tokens = std::move(filtered);
        std::sort(special_tokens.begin(), special_tokens.end(),
                  [](const auto& a, const auto& b) { return a.first.size() > b.first.size(); });

        merge_rank.reserve(merges.size() * 2);
        for (int r = 0; r < (int)merges.size(); ++r) {
            const std::string& m = merges[r];
            size_t sp = m.find(' ');
            if (sp == std::string::npos) continue;
            auto it1 = token_to_id.find(m.substr(0, sp));
            auto it2 = token_to_id.find(m.substr(sp + 1));
            if (it1 != token_to_id.end() && it2 != token_to_id.end()) {
                uint64_t key = ((uint64_t)(uint32_t)it1->second << 32) | (uint32_t)it2->second;
                if (merge_rank.find(key) == merge_rank.end()) merge_rank[key] = r;
            }
        }
    }

    static bool is_ascii_letter(uint32_t cp) {
        return (cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z') || cp >= 0xC0; // letters + non-ASCII UTF-8 (Polish etc.)
    }
    static bool is_ascii_digit(uint32_t cp) { return cp >= '0' && cp <= '9'; }
    static bool is_ws(uint32_t cp) { return cp == ' ' || cp == '\t' || cp == '\r' || cp == '\n'; }

    // Fast pre-tokenizer matching GPT-4 / LFM2/3 word-splitting rules
    void pretokenize_chunk(const std::string& text, std::vector<std::string>& pieces) const {
        size_t n = text.size();
        size_t i = 0;
        while (i < n) {
            // 1. English contractions: 's, 't, 're, 've, 'm, 'll, 'd (case-insensitive)
            if (text[i] == '\'' && i + 1 < n) {
                char c1 = (char)tolower((unsigned char)text[i + 1]);
                if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') {
                    pieces.push_back(text.substr(i, 2)); i += 2; continue;
                }
                if (i + 2 < n) {
                    char c2 = (char)tolower((unsigned char)text[i + 2]);
                    if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) {
                        pieces.push_back(text.substr(i, 3)); i += 3; continue;
                    }
                }
            }
            size_t start = i;
            size_t tmp = i;
            uint32_t cp = next_utf8_cp(text, tmp);

            // 2. Newline runs (with optional leading spaces)
            if (cp == '\r' || cp == '\n') {
                i = tmp;
                while (i < n && (text[i] == '\r' || text[i] == '\n')) ++i;
                pieces.push_back(text.substr(start, i - start));
                continue;
            }
            // 3. Whitespace
            if (cp == ' ' || cp == '\t') {
                // Check if single space followed by letter or punctuation -> attach space to word!
                if (cp == ' ' && tmp < n) {
                    size_t t2 = tmp;
                    uint32_t cp2 = next_utf8_cp(text, t2);
                    if (is_ascii_letter(cp2)) {
                        i = t2;
                        while (i < n) {
                            size_t t3 = i;
                            uint32_t cp3 = next_utf8_cp(text, t3);
                            if (is_ascii_letter(cp3)) i = t3; else break;
                        }
                        pieces.push_back(text.substr(start, i - start));
                        continue;
                    }
                    if (!is_ws(cp2) && !is_ascii_digit(cp2)) {
                        // Space + punctuation run
                        i = t2;
                        while (i < n) {
                            size_t t3 = i;
                            uint32_t cp3 = next_utf8_cp(text, t3);
                            if (!is_ws(cp3) && !is_ascii_letter(cp3) && !is_ascii_digit(cp3)) i = t3; else break;
                        }
                        pieces.push_back(text.substr(start, i - start));
                        continue;
                    }
                }
                // Run of spaces (keep last space for next word if followed by non-ws)
                i = tmp;
                while (i < n && (text[i] == ' ' || text[i] == '\t')) ++i;
                if (i - start > 1 && i < n && !is_ws((unsigned char)text[i])) --i;
                pieces.push_back(text.substr(start, i - start));
                continue;
            }
            // 4. Letter word
            if (is_ascii_letter(cp)) {
                i = tmp;
                while (i < n) {
                    size_t t2 = i;
                    uint32_t cp2 = next_utf8_cp(text, t2);
                    if (is_ascii_letter(cp2)) i = t2; else break;
                }
                pieces.push_back(text.substr(start, i - start));
                continue;
            }
            // 5. Digits (up to 3 digits per chunk, standard GPT-4/LFM2 rule)
            if (is_ascii_digit(cp)) {
                i = tmp;
                int cnt = 1;
                while (i < n && cnt < 3 && is_ascii_digit((unsigned char)text[i])) { ++i; ++cnt; }
                pieces.push_back(text.substr(start, i - start));
                continue;
            }
            // 6. Punctuation / symbols
            i = tmp;
            while (i < n) {
                size_t t2 = i;
                uint32_t cp2 = next_utf8_cp(text, t2);
                if (!is_ws(cp2) && !is_ascii_letter(cp2) && !is_ascii_digit(cp2)) i = t2; else break;
            }
            pieces.push_back(text.substr(start, i - start));
        }
    }

    // Fast BPE encode of one pre-tokenized byte piece
    void bpe_encode_piece(const std::string& piece, std::vector<int>& out) const {
        if (piece.empty()) return;
        // Fast path: whole piece already in vocab!
        std::string mapped;
        mapped.reserve(piece.size() * 2);
        for (unsigned char b : piece) mapped += byte_to_utf8[b];
        auto whole_it = token_to_id.find(mapped);
        if (whole_it != token_to_id.end()) {
            out.push_back(whole_it->second);
            return;
        }

        struct Node { int id; int prev; int next; bool alive; };
        std::vector<Node> nodes;
        nodes.reserve(piece.size());
        for (size_t k = 0; k < piece.size(); ++k) {
            unsigned char b = (unsigned char)piece[k];
            auto it = token_to_id.find(byte_to_utf8[b]);
            int id = (it != token_to_id.end()) ? it->second : 0;
            nodes.push_back({id, (int)k - 1, (k + 1 < piece.size()) ? (int)k + 1 : -1, true});
        }

        struct Cand { int rank; int left; int right; int id_a; int id_b; };
        auto cmp = [](const Cand& a, const Cand& b) {
            return (a.rank != b.rank) ? (a.rank > b.rank) : (a.left > b.left);
        };
        std::priority_queue<Cand, std::vector<Cand>, decltype(cmp)> pq(cmp);

        auto try_push = [&](int l, int r) {
            if (l < 0 || r < 0) return;
            uint64_t key = ((uint64_t)(uint32_t)nodes[l].id << 32) | (uint32_t)nodes[r].id;
            auto it = merge_rank.find(key);
            if (it != merge_rank.end()) pq.push({it->second, l, r, nodes[l].id, nodes[r].id});
        };
        for (int k = 0; k + 1 < (int)nodes.size(); ++k) try_push(k, k + 1);

        while (!pq.empty()) {
            Cand c = pq.top(); pq.pop();
            if (!nodes[c.left].alive || !nodes[c.right].alive) continue;
            if (nodes[c.left].next != c.right) continue;
            if (nodes[c.left].id != c.id_a || nodes[c.right].id != c.id_b) continue;

            std::string merged = id_to_token[c.id_a] + id_to_token[c.id_b];
            auto it = token_to_id.find(merged);
            if (it == token_to_id.end()) continue;

            nodes[c.left].id = it->second;
            int rn = nodes[c.right].next;
            nodes[c.left].next = rn;
            if (rn >= 0) nodes[rn].prev = c.left;
            nodes[c.right].alive = false;

            try_push(nodes[c.left].prev, c.left);
            try_push(c.left, nodes[c.left].next);
        }

        for (int cur = 0; cur >= 0; cur = nodes[cur].next) {
            if (nodes[cur].alive) out.push_back(nodes[cur].id);
        }
    }

    std::vector<int> encode(const std::string& text, bool add_bos = false) const {
        std::vector<int> out;
        if (add_bos) out.push_back(bos_id);
        if (text.empty()) return out;

        // Split around special tokens first
        size_t pos = 0;
        std::vector<std::string> pieces;
        while (pos < text.size()) {
            size_t best_pos = std::string::npos;
            int best_id = -1;
            size_t best_len = 0;
            for (const auto& sp : special_tokens) {
                size_t f = text.find(sp.first, pos);
                if (f != std::string::npos && (f < best_pos || (f == best_pos && sp.first.size() > best_len))) {
                    best_pos = f;
                    best_id  = sp.second;
                    best_len = sp.first.size();
                }
            }
            if (best_pos == std::string::npos) {
                pieces.clear();
                pretokenize_chunk(text.substr(pos), pieces);
                for (const auto& pc : pieces) bpe_encode_piece(pc, out);
                break;
            }
            if (best_pos > pos) {
                pieces.clear();
                pretokenize_chunk(text.substr(pos, best_pos - pos), pieces);
                for (const auto& pc : pieces) bpe_encode_piece(pc, out);
            }
            out.push_back(best_id);
            pos = best_pos + best_len;
        }
        return out;
    }

    std::string decode_token(int id) const {
        if (id < 0 || id >= (int)id_to_bytes.size()) return "";
        return id_to_bytes[id];
    }

    std::string decode(const std::vector<int>& ids) const {
        std::string s;
        for (int id : ids) s += decode_token(id);
        return s;
    }

    // LFM3 ChatML formatter (exact match with tokenizer.chat_template!)
    std::string format_chat(const std::vector<ChatMessage>& msgs, bool enable_thinking = false) const {
        std::string s = "<|startoftext|>";
        for (const auto& m : msgs) {
            s += "<|im_start|>" + m.role + "\n" + m.content + "<|im_end|>\n";
        }
        s += "<|im_start|>assistant\n";
        if (enable_thinking) s += "<think>";
        else s += "<think></think>";
        return s;
    }

    bool is_stop_token(int id) const {
        return id == eos_id || id == eot_id;
    }
};
