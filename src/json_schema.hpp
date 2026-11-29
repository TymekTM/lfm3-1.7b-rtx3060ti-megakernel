#pragma once

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <string>
#include <unordered_map>
#include <vector>

#include "tokenizer.hpp"

// ============================================================================
// High-Speed Byte-Level JSON Schema Constrained Decoder (PDA + Vocab Index)
// Supports:
//   - type: object, array, string, integer, number, boolean, null
//   - properties (exact order preserved, no additional properties)
//   - required (required vs optional properties in schema order)
//   - enum (strings & integers, including prefix-overlapping ints)
//   - maxLength / minLength (exact Unicode code points, Polish multi-token UTF-8!)
//   - maxItems / minItems
//   - $defs / definitions / $ref, nullable type arrays & anyOf T|null
//   - json_object (unconstrained valid JSON object)
//   - Seamless enable_thinking: inactive inside <think>...</think>, active after </think>
// ============================================================================

namespace json_schema {

static inline std::string json_quote_str(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 2);
    out.push_back('"');
    for (unsigned char c : s) {
        if (c == '"') out += "\\\"";
        else if (c == '\\') out += "\\\\";
        else if (c == '\n') out += "\\n";
        else if (c == '\r') out += "\\r";
        else if (c == '\t') out += "\\t";
        else if (c == '\b') out += "\\b";
        else if (c == '\f') out += "\\f";
        else if (c < 0x20) {
            char buf[8]; snprintf(buf, sizeof(buf), "\\u%04x", c); out += buf;
        } else {
            out.push_back((char)c);
        }
    }
    out.push_back('"');
    return out;
}

enum class SchemaKind : uint8_t {
    OBJECT,
    ARRAY,
    STRING,
    INTEGER,
    NUMBER,
    BOOLEAN,
    NULL_TYPE,
    ANY_OBJECT,
    ANY_JSON
};

struct SchemaProp {
    std::string name;
    std::string quoted_name; // precomputed "\"name\""
    int node_id = -1;
    bool required = false;
};

struct SchemaNode {
    SchemaKind kind = SchemaKind::ANY_JSON;
    bool nullable = false;

    // OBJECT
    std::vector<SchemaProp> props; // exact schema order

    // ARRAY
    int item_node_id = -1;
    int min_items = 0;
    int max_items = -1; // -1 = unlimited

    // STRING
    int min_length = 0;
    int max_length = -1; // -1 = unlimited

    // ENUM (exact JSON-encoded literals: e.g. "\"foo\"" or "42")
    bool has_enum = false;
    std::vector<std::string> enum_literals;
};

struct JsonSchema {
    std::vector<SchemaNode> nodes;
    bool valid = false;
    std::string error;

    static JsonSchema make_any_object() {
        JsonSchema s;
        SchemaNode root;
        root.kind = SchemaKind::ANY_OBJECT;
        s.nodes.push_back(std::move(root));
        s.valid = true;
        return s;
    }

    // Templated on minijson::Value so json_schema.hpp stays cleanly decoupled
    template <typename JsonVal>
    static JsonSchema compile(const JsonVal& root_schema) {
        JsonSchema s;
        if (root_schema.type != JsonVal::OBJ) {
            s.error = "Schema root must be a JSON object";
            return s;
        }
        std::unordered_map<std::string, int> ref_cache;
        int root_id = compile_node(s, root_schema, root_schema, ref_cache);
        if (root_id < 0 || !s.error.empty()) {
            s.valid = false;
            if (s.error.empty()) s.error = "Failed to compile JSON schema";
            return s;
        }
        s.valid = true;
        return s;
    }

private:
    template <typename JsonVal>
    static const JsonVal* resolve_ref(const JsonVal& root, const std::string& ref) {
        // Supports "#/$defs/Name" and "#/definitions/Name"
        if (ref.size() < 2 || ref[0] != '#' || ref[1] != '/') return nullptr;
        const JsonVal* cur = &root;
        size_t pos = 2;
        while (pos < ref.size()) {
            size_t slash = ref.find('/', pos);
            std::string seg = (slash == std::string::npos) ? ref.substr(pos) : ref.substr(pos, slash - pos);
            if (!cur->has(seg)) return nullptr;
            cur = &cur->at(seg);
            if (slash == std::string::npos) break;
            pos = slash + 1;
        }
        return cur;
    }

    template <typename JsonVal>
    static int compile_node(JsonSchema& s, const JsonVal& v, const JsonVal& root,
                            std::unordered_map<std::string, int>& ref_cache)
    {
        if (v.type != JsonVal::OBJ) {
            int id = (int)s.nodes.size();
            s.nodes.push_back(SchemaNode{SchemaKind::ANY_JSON});
            return id;
        }

        // Handle $ref
        if (v.has("$ref")) {
            std::string ref = v.at("$ref").as_str();
            auto it = ref_cache.find(ref);
            if (it != ref_cache.end()) return it->second;
            const JsonVal* target = resolve_ref(root, ref);
            if (!target) {
                s.error = "Unresolved $ref: " + ref;
                return -1;
            }
            int id = (int)s.nodes.size();
            s.nodes.push_back(SchemaNode{});
            ref_cache[ref] = id;
            int compiled = compile_node_into(s, id, *target, root, ref_cache);
            return compiled;
        }

        int id = (int)s.nodes.size();
        s.nodes.push_back(SchemaNode{});
        return compile_node_into(s, id, v, root, ref_cache);
    }

    template <typename JsonVal>
    static int compile_node_into(JsonSchema& s, int id, const JsonVal& v, const JsonVal& root,
                                 std::unordered_map<std::string, int>& ref_cache)
    {
        // Handle simple anyOf / oneOf with null (e.g. Pydantic Optional[T])
        if (v.has("anyOf") || v.has("oneOf")) {
            const auto& arr = v.has("anyOf") ? v.at("anyOf").arr : v.at("oneOf").arr;
            const JsonVal* main_branch = nullptr;
            bool has_null = false;
            for (const auto& br : arr) {
                if (br.has("type") && br.at("type").as_str() == "null") has_null = true;
                else if (!main_branch) main_branch = &br;
            }
            if (main_branch) {
                int r = compile_node_into(s, id, *main_branch, root, ref_cache);
                if (r >= 0 && has_null) s.nodes[id].nullable = true;
                return r;
            }
        }

        SchemaNode node;

        // Parse "type" (string or ["type", "null"])
        std::string type_str;
        if (v.has("type")) {
            const auto& tv = v.at("type");
            if (tv.type == JsonVal::STR) {
                type_str = tv.str;
            } else if (tv.type == JsonVal::ARR) {
                for (const auto& elem : tv.arr) {
                    if (elem.as_str() == "null") node.nullable = true;
                    else if (type_str.empty()) type_str = elem.as_str();
                }
            }
        } else if (v.has("properties")) {
            type_str = "object";
        } else if (v.has("items")) {
            type_str = "array";
        }

        // Parse "enum" (or "const")
        if (v.has("enum") && v.at("enum").type == JsonVal::ARR && !v.at("enum").arr.empty()) {
            node.has_enum = true;
            for (const auto& ev : v.at("enum").arr) {
                if (ev.type == JsonVal::STR) {
                    node.enum_literals.push_back(json_quote_str(ev.str));
                } else if (ev.type == JsonVal::NUM) {
                    long long iv = (long long)llround(ev.num);
                    if (fabs(ev.num - (double)iv) < 1e-9) {
                        node.enum_literals.push_back(std::to_string(iv));
                    } else {
                        char buf[64]; snprintf(buf, sizeof(buf), "%.15g", ev.num);
                        node.enum_literals.push_back(buf);
                    }
                } else if (ev.type == JsonVal::BOOL) {
                    node.enum_literals.push_back(ev.b ? "true" : "false");
                } else if (ev.type == JsonVal::NUL) {
                    node.enum_literals.push_back("null");
                }
            }
            if (node.enum_literals.size() > 128) node.enum_literals.resize(128);
        } else if (v.has("const")) {
            const auto& cv = v.at("const");
            node.has_enum = true;
            if (cv.type == JsonVal::STR) node.enum_literals.push_back(json_quote_str(cv.str));
            else if (cv.type == JsonVal::NUM) node.enum_literals.push_back(std::to_string((long long)llround(cv.num)));
            else if (cv.type == JsonVal::BOOL) node.enum_literals.push_back(cv.b ? "true" : "false");
            else if (cv.type == JsonVal::NUL) node.enum_literals.push_back("null");
        }

        if (type_str == "object") {
            if (!v.has("properties") || v.at("properties").type != JsonVal::OBJ) {
                node.kind = SchemaKind::ANY_OBJECT;
            } else {
                node.kind = SchemaKind::OBJECT;
                std::unordered_map<std::string, bool> req_set;
                if (v.has("required") && v.at("required").type == JsonVal::ARR) {
                    for (const auto& r : v.at("required").arr) req_set[r.as_str()] = true;
                }
                const auto& props_v = v.at("properties");
                // Iterate props_v.keys to preserve exact schema property order!
                std::vector<SchemaProp> compiled_props;
                for (const auto& k : props_v.keys) {
                    if (compiled_props.size() >= 128) break;
                    int child_id = compile_node(s, props_v.at(k), root, ref_cache);
                    if (child_id < 0) return -1;
                    SchemaProp sp;
                    sp.name = k;
                    sp.quoted_name = json_quote_str(k);
                    sp.node_id = child_id;
                    sp.required = (req_set.count(k) > 0);
                    compiled_props.push_back(std::move(sp));
                }
                node.props = std::move(compiled_props);
            }
        } else if (type_str == "array") {
            node.kind = SchemaKind::ARRAY;
            if (v.has("minItems")) node.min_items = std::max(0, v.at("minItems").as_int(0));
            if (v.has("maxItems")) node.max_items = std::max(0, v.at("maxItems").as_int(-1));
            if (v.has("items")) {
                int item_id = compile_node(s, v.at("items"), root, ref_cache);
                if (item_id < 0) return -1;
                node.item_node_id = item_id;
            } else {
                int item_id = (int)s.nodes.size();
                s.nodes.push_back(SchemaNode{SchemaKind::ANY_JSON});
                node.item_node_id = item_id;
            }
        } else if (type_str == "string") {
            node.kind = SchemaKind::STRING;
            if (v.has("minLength")) node.min_length = std::max(0, v.at("minLength").as_int(0));
            if (v.has("maxLength")) node.max_length = std::max(0, v.at("maxLength").as_int(-1));
        } else if (type_str == "integer") {
            node.kind = SchemaKind::INTEGER;
        } else if (type_str == "number") {
            node.kind = SchemaKind::NUMBER;
        } else if (type_str == "boolean") {
            node.kind = SchemaKind::BOOLEAN;
        } else if (type_str == "null") {
            node.kind = SchemaKind::NULL_TYPE;
        } else {
            node.kind = SchemaKind::ANY_JSON;
        }

        s.nodes[id] = std::move(node);
        return id;
    }
};

// ============================================================================
// Precomputed Vocabulary Token Index (built ONCE at server startup)
// ============================================================================
struct SchemaTokenIndex {
    int vocab_size = 0;
    int eos_id = -1;
    int eot_id = -1;
    int think_end_id = -1;

    std::vector<std::string> bytes;
    std::vector<uint8_t> is_normal;        // non-special, non-empty bytes
    std::vector<uint8_t> is_plain_str_tok; // valid UTF-8, no ", \, or < 0x20
    std::vector<uint16_t> utf8_chars;      // exact code point count for plain_str_tok
    std::vector<int> by_first_byte[256];

    void init(const LFM3Tokenizer& tok) {
        vocab_size = (int)tok.id_to_bytes.size();
        eos_id = tok.eos_id;
        eot_id = tok.eot_id;
        auto it_te = tok.token_to_id.find("</think>");
        think_end_id = (it_te != tok.token_to_id.end()) ? it_te->second : -1;

        bytes = tok.id_to_bytes;
        is_normal.assign(vocab_size, 0);
        is_plain_str_tok.assign(vocab_size, 0);
        utf8_chars.assign(vocab_size, 0);
        for (int b = 0; b < 256; ++b) by_first_byte[b].clear();

        for (int id = 0; id < vocab_size; ++id) {
            int tt = (id < (int)tok.token_types.size()) ? tok.token_types[id] : 1;
            if (tt == 3 || tt == 4) continue;
            const std::string& s = bytes[id];
            if (s.empty()) continue;

            is_normal[id] = 1;
            by_first_byte[(uint8_t)s[0]].push_back(id);

            // Check if token is a pure, complete, unescaped UTF-8 JSON string fragment
            bool plain = true;
            uint16_t cp_cnt = 0;
            size_t i = 0;
            while (i < s.size()) {
                uint8_t c = (uint8_t)s[i];
                if (c < 0x20 || c == '"' || c == '\\') { plain = false; break; }
                if (c < 0x80) {
                    i += 1; cp_cnt++;
                } else if (c >= 0xC2 && c <= 0xDF && i + 1 < s.size() && ((uint8_t)s[i+1] & 0xC0) == 0x80) {
                    i += 2; cp_cnt++;
                } else if (c >= 0xE0 && c <= 0xEF && i + 2 < s.size() &&
                           ((uint8_t)s[i+1] & 0xC0) == 0x80 && ((uint8_t)s[i+2] & 0xC0) == 0x80) {
                    i += 3; cp_cnt++;
                } else if (c >= 0xF0 && c <= 0xF4 && i + 3 < s.size() &&
                           ((uint8_t)s[i+1] & 0xC0) == 0x80 && ((uint8_t)s[i+2] & 0xC0) == 0x80 &&
                           ((uint8_t)s[i+3] & 0xC0) == 0x80) {
                    i += 4; cp_cnt++;
                } else {
                    plain = false; break;
                }
            }
            if (plain) {
                is_plain_str_tok[id] = 1;
                utf8_chars[id] = cp_cnt;
            }
        }
    }

    inline bool is_stop(int id) const { return id == eos_id || id == eot_id; }
};

// ============================================================================
// Lightweight Stack-Based Byte PDA (~512 bytes, zero heap allocs per copy!)
// ============================================================================
enum FrameMode : uint8_t {
    FM_VALUE_START = 0,
    FM_OBJ_AFTER_OPEN,
    FM_OBJ_KEY_MATCH,
    FM_OBJ_AFTER_KEY,
    FM_OBJ_EXPECT_VAL,
    FM_OBJ_AFTER_VAL,
    FM_OBJ_AFTER_COMMA,

    FM_ARR_AFTER_OPEN,
    FM_ARR_EXPECT_ITEM,
    FM_ARR_AFTER_ITEM,
    FM_ARR_AFTER_COMMA,

    FM_STRING_BODY,

    FM_INT_START,
    FM_INT_AFTER_MINUS,
    FM_INT_ZERO,
    FM_INT_DIGITS,

    FM_NUM_START,
    FM_NUM_AFTER_MINUS,
    FM_NUM_ZERO,
    FM_NUM_DIGITS,
    FM_NUM_FRAC_START,
    FM_NUM_FRAC_DIGITS,
    FM_NUM_EXP_SIGN,
    FM_NUM_EXP_FIRST,
    FM_NUM_EXP_DIGITS,

    FM_ENUM_MATCH,
    FM_LITERAL,

    // Generic unconstrained JSON object / array (for json_object / ANY_JSON)
    FM_ANY_OBJ_AFTER_OPEN,
    FM_ANY_OBJ_EXPECT_KEY,
    FM_ANY_OBJ_AFTER_KEY,
    FM_ANY_OBJ_EXPECT_VAL,
    FM_ANY_OBJ_AFTER_VAL,
    FM_ANY_OBJ_AFTER_COMMA,
    FM_ANY_ARR_AFTER_OPEN,
    FM_ANY_ARR_EXPECT_ITEM,
    FM_ANY_ARR_AFTER_ITEM,
    FM_ANY_ARR_AFTER_COMMA
};

struct PDAFrame {
    FrameMode mode = FM_VALUE_START;
    uint8_t lit_kind = 0; // literal id (0=true,1=false,2=null) OR string esc state
    int16_t node_id = 0;
    int16_t idx = 0;      // next prop idx / array count / string char_count / int digits
    int16_t sub = 0;      // byte offset / utf8_rem
    uint64_t mask_lo = 0; // active candidates [0..63]
    uint64_t mask_hi = 0; // active candidates [64..127]
};

struct JsonPDAState {
    static constexpr int MAX_DEPTH = 20;
    static constexpr uint8_t MAX_WS_RUN = 8;

    PDAFrame frames[MAX_DEPTH];
    int depth = 0;
    bool done = false;
    uint8_t ws_run = 0;

    void reset() {
        depth = 1;
        done = false;
        ws_run = 0;
        frames[0] = PDAFrame{};
        frames[0].mode = FM_VALUE_START;
        frames[0].node_id = 0;
    }

    static inline bool is_ws(uint8_t c) {
        return c == ' ' || c == '\n' || c == '\r' || c == '\t';
    }
    static inline bool is_hex(uint8_t c) {
        return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F');
    }

    static inline bool has_remaining_required(const SchemaNode& node, int start_idx) {
        for (int j = start_idx; j < (int)node.props.size(); ++j) {
            if (node.props[j].required) return true;
        }
        return false;
    }

    static inline void build_allowed_prop_mask(const SchemaNode& node, int start_idx, uint64_t& lo, uint64_t& hi) {
        lo = 0; hi = 0;
        for (int j = start_idx; j < (int)node.props.size() && j < 128; ++j) {
            if (j < 64) lo |= (1ULL << j);
            else        hi |= (1ULL << (j - 64));
            if (node.props[j].required) break; // cannot skip past a required property!
        }
    }

    inline bool push_frame(FrameMode m, int16_t nid) {
        if (depth >= MAX_DEPTH) return false;
        frames[depth] = PDAFrame{};
        frames[depth].mode = m;
        frames[depth].node_id = nid;
        depth++;
        ws_run = 0;
        return true;
    }

    inline void pop_value() {
        depth--;
        ws_run = 0;
        if (depth <= 0) {
            depth = 0;
            done = true;
            return;
        }
        PDAFrame& p = frames[depth - 1];
        if (p.mode == FM_OBJ_EXPECT_VAL)           p.mode = FM_OBJ_AFTER_VAL;
        else if (p.mode == FM_ARR_EXPECT_ITEM)   { p.idx++; p.mode = FM_ARR_AFTER_ITEM; }
        else if (p.mode == FM_ANY_OBJ_EXPECT_KEY)  p.mode = FM_ANY_OBJ_AFTER_KEY;
        else if (p.mode == FM_ANY_OBJ_EXPECT_VAL)  p.mode = FM_ANY_OBJ_AFTER_VAL;
        else if (p.mode == FM_ANY_ARR_EXPECT_ITEM) p.mode = FM_ANY_ARR_AFTER_ITEM;
    }

    inline bool can_finish_eos(const JsonSchema& schema) const {
        if (done) return true;
        if (depth == 1) {
            const PDAFrame& f = frames[0];
            if (f.mode == FM_INT_ZERO || f.mode == FM_INT_DIGITS ||
                f.mode == FM_NUM_ZERO || f.mode == FM_NUM_DIGITS ||
                f.mode == FM_NUM_FRAC_DIGITS || f.mode == FM_NUM_EXP_DIGITS) {
                return true;
            }
            if (f.mode == FM_ENUM_MATCH && f.node_id >= 0) {
                const auto& lits = schema.nodes[f.node_id].enum_literals;
                for (int j = 0; j < (int)lits.size() && j < 128; ++j) {
                    bool active = (j < 64) ? ((f.mask_lo >> j) & 1ULL) : ((f.mask_hi >> (j - 64)) & 1ULL);
                    if (active && (int)lits[j].size() == f.sub) return true;
                }
            }
        }
        return false;
    }

    bool step_byte(const JsonSchema& schema, uint8_t c) {
        // Loop avoids recursion when popping a self-delimited number/enum or pushing an array item
        for (int iter = 0; iter < 16; ++iter) {
            if (done) {
                return false; // Root JSON complete -> force immediate EOS (no wasted trailing whitespace!)
            }
            if (depth <= 0) return false;
            PDAFrame& f = frames[depth - 1];

            switch (f.mode) {
            case FM_VALUE_START: {
                if (is_ws(c)) { if (ws_run < MAX_WS_RUN) { ws_run++; return true; } return false; }
                ws_run = 0;
                static const SchemaNode ANY_JSON_NODE{};
                const SchemaNode& node = (f.node_id >= 0) ? schema.nodes[f.node_id] : ANY_JSON_NODE;
                if (node.nullable && c == 'n') {
                    f.mode = FM_LITERAL; f.lit_kind = 2; f.sub = 1; return true;
                }
                if (node.has_enum && !node.enum_literals.empty()) {
                    f.mode = FM_ENUM_MATCH;
                    f.sub = 0;
                    f.mask_lo = 0; f.mask_hi = 0;
                    int n = std::min((int)node.enum_literals.size(), 128);
                    for (int j = 0; j < n; ++j) {
                        if (j < 64) f.mask_lo |= (1ULL << j);
                        else        f.mask_hi |= (1ULL << (j - 64));
                    }
                    continue; // re-evaluate c in FM_ENUM_MATCH
                }
                switch (node.kind) {
                case SchemaKind::OBJECT:
                    if (c == '{') { f.mode = FM_OBJ_AFTER_OPEN; f.idx = 0; return true; }
                    return false;
                case SchemaKind::ARRAY:
                    if (c == '[') { f.mode = FM_ARR_AFTER_OPEN; f.idx = 0; return true; }
                    return false;
                case SchemaKind::STRING:
                    if (c == '"') { f.mode = FM_STRING_BODY; f.idx = 0; f.sub = 0; f.lit_kind = 0; return true; }
                    return false;
                case SchemaKind::INTEGER:
                    f.mode = FM_INT_START; f.idx = 0; continue;
                case SchemaKind::NUMBER:
                    f.mode = FM_NUM_START; f.idx = 0; continue;
                case SchemaKind::BOOLEAN:
                    if (c == 't') { f.mode = FM_LITERAL; f.lit_kind = 0; f.sub = 1; return true; }
                    if (c == 'f') { f.mode = FM_LITERAL; f.lit_kind = 1; f.sub = 1; return true; }
                    return false;
                case SchemaKind::NULL_TYPE:
                    if (c == 'n') { f.mode = FM_LITERAL; f.lit_kind = 2; f.sub = 1; return true; }
                    return false;
                case SchemaKind::ANY_OBJECT:
                    if (c == '{') { f.mode = FM_ANY_OBJ_AFTER_OPEN; return true; }
                    return false;
                case SchemaKind::ANY_JSON:
                    if (c == '{') { f.mode = FM_ANY_OBJ_AFTER_OPEN; return true; }
                    if (c == '[') { f.mode = FM_ANY_ARR_AFTER_OPEN; return true; }
                    if (c == '"') { f.mode = FM_STRING_BODY; f.node_id = -1; f.idx = 0; f.sub = 0; f.lit_kind = 0; return true; }
                    if (c == 't') { f.mode = FM_LITERAL; f.lit_kind = 0; f.sub = 1; return true; }
                    if (c == 'f') { f.mode = FM_LITERAL; f.lit_kind = 1; f.sub = 1; return true; }
                    if (c == 'n') { f.mode = FM_LITERAL; f.lit_kind = 2; f.sub = 1; return true; }
                    if (c == '-' || (c >= '0' && c <= '9')) { f.mode = FM_NUM_START; f.idx = 0; continue; }
                    return false;
                }
                return false;
            }

            // -------- SCHEMA OBJECT --------
            case FM_OBJ_AFTER_OPEN:
            case FM_OBJ_AFTER_COMMA: {
                if (is_ws(c)) { if (ws_run < MAX_WS_RUN) { ws_run++; return true; } return false; }
                ws_run = 0;
                const SchemaNode& node = schema.nodes[f.node_id];
                if (c == '}' && f.mode == FM_OBJ_AFTER_OPEN) {
                    if (!has_remaining_required(node, f.idx)) { pop_value(); return true; }
                    return false;
                }
                if (c == '"') {
                    uint64_t lo = 0, hi = 0;
                    build_allowed_prop_mask(node, f.idx, lo, hi);
                    if (lo == 0 && hi == 0) return false;
                    f.mode = FM_OBJ_KEY_MATCH;
                    f.sub = 1; // byte 0 ('"') already matched!
                    f.mask_lo = lo;
                    f.mask_hi = hi;
                    return true;
                }
                return false;
            }

            case FM_OBJ_KEY_MATCH: {
                const SchemaNode& node = schema.nodes[f.node_id];
                uint64_t nlo = 0, nhi = 0;
                int finished_prop = -1;
                int n = std::min((int)node.props.size(), 128);
                for (int j = f.idx; j < n; ++j) {
                    bool active = (j < 64) ? ((f.mask_lo >> j) & 1ULL) : ((f.mask_hi >> (j - 64)) & 1ULL);
                    if (!active) continue;
                    const std::string& qn = node.props[j].quoted_name;
                    if (f.sub < (int)qn.size() && (uint8_t)qn[f.sub] == c) {
                        if (f.sub + 1 == (int)qn.size()) {
                            finished_prop = j;
                        } else {
                            if (j < 64) nlo |= (1ULL << j);
                            else        nhi |= (1ULL << (j - 64));
                        }
                    }
                }
                if (finished_prop >= 0) {
                    // Since keys are JSON-quoted and unique, a closing '"' uniquely finishes this key!
                    f.idx = (int16_t)finished_prop;
                    f.mode = FM_OBJ_AFTER_KEY;
                    ws_run = 0;
                    return true;
                }
                if (nlo == 0 && nhi == 0) return false;
                f.mask_lo = nlo;
                f.mask_hi = nhi;
                f.sub++;
                return true;
            }

            case FM_OBJ_AFTER_KEY: {
                if (is_ws(c)) { if (ws_run < MAX_WS_RUN) { ws_run++; return true; } return false; }
                ws_run = 0;
                if (c != ':') return false;
                const SchemaNode& node = schema.nodes[f.node_id];
                int chosen = f.idx;
                f.idx = (int16_t)(chosen + 1);
                f.mode = FM_OBJ_EXPECT_VAL;
                return push_frame(FM_VALUE_START, (int16_t)node.props[chosen].node_id);
            }

            case FM_OBJ_AFTER_VAL: {
                if (is_ws(c)) { if (ws_run < MAX_WS_RUN) { ws_run++; return true; } return false; }
                ws_run = 0;
                const SchemaNode& node = schema.nodes[f.node_id];
                if (c == '}') {
                    if (!has_remaining_required(node, f.idx)) { pop_value(); return true; }
                    return false;
                }
                if (c == ',') {
                    if (f.idx < (int)node.props.size()) {
                        f.mode = FM_OBJ_AFTER_COMMA;
                        return true;
                    }
                    return false;
                }
                return false;
            }

            // -------- SCHEMA ARRAY --------
            case FM_ARR_AFTER_OPEN: {
                if (is_ws(c)) { if (ws_run < MAX_WS_RUN) { ws_run++; return true; } return false; }
                ws_run = 0;
                const SchemaNode& node = schema.nodes[f.node_id];
                if (c == ']') {
                    if (node.min_items <= 0) { pop_value(); return true; }
                    return false;
                }
                if (node.max_items == 0) return false;
                f.mode = FM_ARR_EXPECT_ITEM;
                if (!push_frame(FM_VALUE_START, (int16_t)node.item_node_id)) return false;
                continue; // re-evaluate c on pushed item frame!
            }

            case FM_ARR_AFTER_ITEM: {
                if (is_ws(c)) { if (ws_run < MAX_WS_RUN) { ws_run++; return true; } return false; }
                ws_run = 0;
                const SchemaNode& node = schema.nodes[f.node_id];
                if (c == ']') {
                    if (f.idx >= node.min_items) { pop_value(); return true; }
                    return false;
                }
                if (c == ',') {
                    if (node.max_items < 0 || f.idx < node.max_items) {
                        f.mode = FM_ARR_AFTER_COMMA;
                        return true;
                    }
                    return false;
                }
                return false;
            }

            case FM_ARR_AFTER_COMMA: {
                if (is_ws(c)) { if (ws_run < MAX_WS_RUN) { ws_run++; return true; } return false; }
                ws_run = 0;
                const SchemaNode& node = schema.nodes[f.node_id];
                f.mode = FM_ARR_EXPECT_ITEM;
                if (!push_frame(FM_VALUE_START, (int16_t)node.item_node_id)) return false;
                continue;
            }

            // -------- JSON STRING (exact Unicode maxLength + Polish multi-token UTF-8!) --------
            case FM_STRING_BODY: {
                int min_len = (f.node_id >= 0 && schema.nodes[f.node_id].kind == SchemaKind::STRING)
                              ? schema.nodes[f.node_id].min_length : 0;
                int max_len = (f.node_id >= 0 && schema.nodes[f.node_id].kind == SchemaKind::STRING)
                              ? schema.nodes[f.node_id].max_length : -1;

                if (f.lit_kind == 1) { // after '\'
                    if (c == '"' || c == '\\' || c == '/' || c == 'b' || c == 'f' || c == 'n' || c == 'r' || c == 't') {
                        f.lit_kind = 0;
                        f.idx++;
                        return true;
                    }
                    if (c == 'u') { f.lit_kind = 5; return true; }
                    return false;
                }
                if (f.lit_kind >= 2) { // \uXXXX hex digits (5->4->3->2->done)
                    if (!is_hex(c)) return false;
                    f.lit_kind--;
                    if (f.lit_kind == 1) { f.lit_kind = 0; f.idx++; }
                    return true;
                }
                if (f.sub > 0) { // continuation byte of multi-byte UTF-8 char
                    if ((c & 0xC0) != 0x80) return false;
                    f.sub--;
                    return true;
                }
                if (c == '"') {
                    if (f.idx >= min_len) { pop_value(); return true; }
                    return false;
                }
                if (c < 0x20) return false; // control chars must be escaped
                if (max_len >= 0 && f.idx >= max_len) return false; // only '"' allowed!
                if (c == '\\') { f.lit_kind = 1; return true; }
                if (c < 0x80) { f.idx++; return true; }
                if (c >= 0xC2 && c <= 0xDF) { f.idx++; f.sub = 1; return true; }
                if (c >= 0xE0 && c <= 0xEF) { f.idx++; f.sub = 2; return true; }
                if (c >= 0xF0 && c <= 0xF4) { f.idx++; f.sub = 3; return true; }
                return false;
            }

            // -------- INTEGER --------
            case FM_INT_START:
                if (c == '-') { f.mode = FM_INT_AFTER_MINUS; return true; }
                if (c == '0') { f.mode = FM_INT_ZERO; return true; }
                if (c >= '1' && c <= '9') { f.mode = FM_INT_DIGITS; f.idx = 1; return true; }
                return false;
            case FM_INT_AFTER_MINUS:
                if (c == '0') { f.mode = FM_INT_ZERO; return true; }
                if (c >= '1' && c <= '9') { f.mode = FM_INT_DIGITS; f.idx = 1; return true; }
                return false;
            case FM_INT_ZERO:
                if (c >= '0' && c <= '9') return false; // no leading zeros in JSON!
                pop_value();
                continue; // re-feed delimiter c to parent!
            case FM_INT_DIGITS:
                if (c >= '0' && c <= '9') { if (f.idx < 18) { f.idx++; return true; } return false; }
                pop_value();
                continue;

            // -------- NUMBER --------
            case FM_NUM_START:
                if (c == '-') { f.mode = FM_NUM_AFTER_MINUS; return true; }
                if (c == '0') { f.mode = FM_NUM_ZERO; return true; }
                if (c >= '1' && c <= '9') { f.mode = FM_NUM_DIGITS; f.idx = 1; return true; }
                return false;
            case FM_NUM_AFTER_MINUS:
                if (c == '0') { f.mode = FM_NUM_ZERO; return true; }
                if (c >= '1' && c <= '9') { f.mode = FM_NUM_DIGITS; f.idx = 1; return true; }
                return false;
            case FM_NUM_ZERO:
                if (c >= '0' && c <= '9') return false;
                if (c == '.') { f.mode = FM_NUM_FRAC_START; f.idx = 0; return true; }
                if (c == 'e' || c == 'E') { f.mode = FM_NUM_EXP_SIGN; f.idx = 0; return true; }
                pop_value();
                continue;
            case FM_NUM_DIGITS:
                if (c >= '0' && c <= '9') { if (f.idx < 18) { f.idx++; return true; } return false; }
                if (c == '.') { f.mode = FM_NUM_FRAC_START; f.idx = 0; return true; }
                if (c == 'e' || c == 'E') { f.mode = FM_NUM_EXP_SIGN; f.idx = 0; return true; }
                pop_value();
                continue;
            case FM_NUM_FRAC_START:
                if (c >= '0' && c <= '9') { f.mode = FM_NUM_FRAC_DIGITS; f.idx = 1; return true; }
                return false;
            case FM_NUM_FRAC_DIGITS:
                if (c >= '0' && c <= '9') { if (f.idx < 18) { f.idx++; return true; } return false; }
                if (c == 'e' || c == 'E') { f.mode = FM_NUM_EXP_SIGN; f.idx = 0; return true; }
                pop_value();
                continue;
            case FM_NUM_EXP_SIGN:
                if (c == '+' || c == '-') { f.mode = FM_NUM_EXP_FIRST; return true; }
                if (c >= '0' && c <= '9') { f.mode = FM_NUM_EXP_DIGITS; f.idx = 1; return true; }
                return false;
            case FM_NUM_EXP_FIRST:
                if (c >= '0' && c <= '9') { f.mode = FM_NUM_EXP_DIGITS; f.idx = 1; return true; }
                return false;
            case FM_NUM_EXP_DIGITS:
                if (c >= '0' && c <= '9') { if (f.idx < 6) { f.idx++; return true; } return false; }
                pop_value();
                continue;

            // -------- ENUM --------
            case FM_ENUM_MATCH: {
                const auto& lits = schema.nodes[f.node_id].enum_literals;
                uint64_t nlo = 0, nhi = 0;
                bool any_can_extend_more = false;
                bool had_complete_before = false;
                int n = std::min((int)lits.size(), 128);
                for (int j = 0; j < n; ++j) {
                    bool active = (j < 64) ? ((f.mask_lo >> j) & 1ULL) : ((f.mask_hi >> (j - 64)) & 1ULL);
                    if (!active) continue;
                    if ((int)lits[j].size() == f.sub) had_complete_before = true;
                    if (f.sub < (int)lits[j].size() && (uint8_t)lits[j][f.sub] == c) {
                        if (j < 64) nlo |= (1ULL << j);
                        else        nhi |= (1ULL << (j - 64));
                        if (f.sub + 1 < (int)lits[j].size()) any_can_extend_more = true;
                    }
                }
                if (nlo != 0 || nhi != 0) {
                    f.mask_lo = nlo;
                    f.mask_hi = nhi;
                    f.sub++;
                    if (!any_can_extend_more) pop_value(); // exact match & no longer prefix exists!
                    return true;
                }
                // Byte didn't extend any enum; if an enum was already complete (e.g. int '1' vs '10'), pop & re-feed!
                if (had_complete_before) {
                    pop_value();
                    continue;
                }
                return false;
            }

            // -------- LITERAL (true / false / null) --------
            case FM_LITERAL: {
                static const char* LITS[3] = {"true", "false", "null"};
                static const int   LENS[3] = {4, 5, 4};
                const char* lit = LITS[f.lit_kind];
                int len = LENS[f.lit_kind];
                if (f.sub < len && (uint8_t)lit[f.sub] == c) {
                    f.sub++;
                    if (f.sub == len) pop_value();
                    return true;
                }
                return false;
            }

            // -------- GENERIC ANY_OBJECT / ANY_JSON --------
            case FM_ANY_OBJ_AFTER_OPEN:
            case FM_ANY_OBJ_AFTER_COMMA:
                if (is_ws(c)) { if (ws_run < MAX_WS_RUN) { ws_run++; return true; } return false; }
                ws_run = 0;
                if (c == '}' && f.mode == FM_ANY_OBJ_AFTER_OPEN) { pop_value(); return true; }
                if (c == '"') {
                    f.mode = FM_ANY_OBJ_EXPECT_KEY;
                    if (!push_frame(FM_STRING_BODY, -1)) return false;
                    return true;
                }
                return false;
            case FM_ANY_OBJ_AFTER_KEY:
                if (is_ws(c)) { if (ws_run < MAX_WS_RUN) { ws_run++; return true; } return false; }
                ws_run = 0;
                if (c != ':') return false;
                f.mode = FM_ANY_OBJ_EXPECT_VAL;
                return push_frame(FM_VALUE_START, -1); // -1 handled carefully below
            case FM_ANY_OBJ_AFTER_VAL:
                if (is_ws(c)) { if (ws_run < MAX_WS_RUN) { ws_run++; return true; } return false; }
                ws_run = 0;
                if (c == '}') { pop_value(); return true; }
                if (c == ',') { f.mode = FM_ANY_OBJ_AFTER_COMMA; return true; }
                return false;
            case FM_ANY_ARR_AFTER_OPEN:
                if (is_ws(c)) { if (ws_run < MAX_WS_RUN) { ws_run++; return true; } return false; }
                ws_run = 0;
                if (c == ']') { pop_value(); return true; }
                f.mode = FM_ANY_ARR_EXPECT_ITEM;
                if (!push_frame(FM_VALUE_START, -1)) return false;
                continue;
            case FM_ANY_ARR_AFTER_ITEM:
                if (is_ws(c)) { if (ws_run < MAX_WS_RUN) { ws_run++; return true; } return false; }
                ws_run = 0;
                if (c == ']') { pop_value(); return true; }
                if (c == ',') { f.mode = FM_ANY_ARR_AFTER_COMMA; return true; }
                return false;
            case FM_ANY_ARR_AFTER_COMMA:
                if (is_ws(c)) { if (ws_run < MAX_WS_RUN) { ws_run++; return true; } return false; }
                ws_run = 0;
                f.mode = FM_ANY_ARR_EXPECT_ITEM;
                if (!push_frame(FM_VALUE_START, -1)) return false;
                continue;

            default:
                return false;
            }
        }
        return false;
    }
};

// ============================================================================
// Per-Request Constraint Controller (handles <think>...</think> handoff!)
// ============================================================================
struct SchemaConstraint {
    JsonSchema schema;
    JsonPDAState state;
    bool active = false;
    bool waiting_for_think_end = false;
    std::string think_tail; // rolling tail to catch text "</think>" if split across tokens

    void init_schema(JsonSchema&& s, bool wait_think) {
        schema = std::move(s);
        // Ensure node_id == -1 in ANY_OBJECT/ANY_JSON uses a dedicated ANY_JSON node
        // (we handle node_id < 0 directly via a static ANY_JSON fallback below!)
        state.reset();
        active = schema.valid;
        waiting_for_think_end = active && wait_think;
        think_tail.clear();
    }

    inline bool is_constraining_now() const {
        return active && !waiting_for_think_end;
    }

    // Ultra-fast token acceptance check (O(1) inside plain strings!)
    bool accepts_token(const SchemaTokenIndex& idx, int tid) const {
        if (!is_constraining_now()) return true;
        if (tid < 0 || tid >= idx.vocab_size) return false;
        if (idx.is_stop(tid)) return state.can_finish_eos(schema);
        if (!idx.is_normal[tid]) return false;

        // O(1) fast path for plain UTF-8 tokens inside a JSON string
        if (!state.done && state.depth > 0) {
            const PDAFrame& f = state.frames[state.depth - 1];
            if (f.mode == FM_STRING_BODY && f.sub == 0 && f.lit_kind == 0 && idx.is_plain_str_tok[tid]) {
                int max_len = (f.node_id >= 0 && schema.nodes[f.node_id].kind == SchemaKind::STRING)
                              ? schema.nodes[f.node_id].max_length : -1;
                return (max_len < 0) || (f.idx + (int)idx.utf8_chars[tid] <= max_len);
            }
        }

        // General byte-level PDA simulation (~30 ns per token)
        JsonPDAState tmp = state;
        const std::string& b = idx.bytes[tid];
        for (size_t i = 0; i < b.size(); ++i) {
            if (!tmp.step_byte(schema, (uint8_t)b[i])) return false;
        }
        return true;
    }

    // Advance state after token `tid` is committed!
    void commit_token(const SchemaTokenIndex& idx, int tid) {
        if (!active) return;

        if (waiting_for_think_end) {
            if (tid == idx.think_end_id) {
                waiting_for_think_end = false;
                think_tail.clear();
                return;
            }
            if (tid >= 0 && tid < idx.vocab_size && !idx.bytes[tid].empty()) {
                think_tail += idx.bytes[tid];
                size_t p = think_tail.find("</think>");
                if (p != std::string::npos) {
                    waiting_for_think_end = false;
                    std::string after = think_tail.substr(p + 8);
                    think_tail.clear();
                    for (uint8_t c : after) state.step_byte(schema, c);
                } else if (think_tail.size() > 16) {
                    think_tail.erase(0, think_tail.size() - 16);
                }
            }
            return;
        }

        if (tid < 0 || tid >= idx.vocab_size || idx.is_stop(tid)) return;
        const std::string& b = idx.bytes[tid];
        for (size_t i = 0; i < b.size(); ++i) {
            state.step_byte(schema, (uint8_t)b[i]);
        }
    }

    // Compute which first bytes are legally accepted from current state (for super-fast fallback scan!)
    void compute_allowed_first_bytes(bool allowed[256]) const {
        for (int b = 0; b < 256; ++b) {
            JsonPDAState tmp = state;
            allowed[b] = tmp.step_byte(schema, (uint8_t)b);
        }
    }
};

} // namespace json_schema
