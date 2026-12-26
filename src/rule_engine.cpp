#include "ppr/rule_engine.hpp"
#include "ppr/action_contracts.hpp"
#include "ppr/pass_planner.hpp"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <locale>
#include <map>
#include <set>
#include <sstream>
#include <thread>
#include <utility>

namespace ppr {
namespace {

void push_rule_diag(std::vector<ParseDiagnostic> & diags,
                    const std::string & file,
                    std::uint32_t line,
                    std::uint32_t col,
                    std::string code,
                    std::string msg,
                    bool is_warning = false) {
    ParseDiagnostic d{};
    d.file = file;
    d.line = line;
    d.col = col;
    d.code = std::move(code);
    d.message = std::move(msg);
    d.is_warning = is_warning;
    diags.push_back(std::move(d));
}

bool is_ascii_alpha_local(char c) noexcept {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z');
}

bool is_ascii_digit_local(char c) noexcept {
    return (c >= '0' && c <= '9');
}

bool is_ident_start(char c) noexcept {
    return is_ascii_alpha_local(c) || c == '_';
}

bool is_ident_char(char c) noexcept {
    return is_ascii_alpha_local(c) || is_ascii_digit_local(c) || c == '_';
}

bool is_valid_facts_os_enum(std::string_view v) noexcept {
    return v == "linux" || v == "macos" || v == "android" || v == "windows" || v == "other";
}

bool is_valid_facts_uma_platform_enum(std::string_view v) noexcept {
    return v == "apple_silicon_uma" || v == "linux_desktop_uma" ||
           v == "windows_desktop_uma" || v == "android_mobile_uma" ||
           v == "other_uma" || v == "discrete_gpu";
}

bool validate_rule_enum_field_literal(RuleFieldKind kind,
                                      std::string_view literal,
                                      std::string & out_error) {
    if (kind == RuleFieldKind::FactsOs) {
        if (!is_valid_facts_os_enum(literal)) {
            out_error = "invalid enum literal '" + std::string(literal) +
                        "' for facts.os (expected one of: linux, macos, android, windows, other)";
            return false;
        }
    } else if (kind == RuleFieldKind::FactsUmaPlatform) {
        if (!is_valid_facts_uma_platform_enum(literal)) {
            out_error = "invalid enum literal '" + std::string(literal) +
                        "' for facts.uma_platform (expected one of: apple_silicon_uma, "
                        "linux_desktop_uma, windows_desktop_uma, android_mobile_uma, other_uma, discrete_gpu)";
            return false;
        }
    }
    return true;
}

bool is_disallowed_ctrl(unsigned char uc) noexcept {
    return uc < 0x20u || uc == 0x7Fu;
}

bool is_disallowed_str_ctrl(unsigned char uc) noexcept {
    return (uc < 0x20u && uc != '\t') || uc == 0x7Fu;
}

bool parse_f64_classic_local(std::string_view text, double & out_val) noexcept {
    std::string s(text);
    std::istringstream iss(s);
    iss.imbue(std::locale::classic());
    double v = 0.0;
    iss >> v;
    if (!iss || !iss.eof() || !std::isfinite(v)) {
        return false;
    }
    out_val = v;
    return true;
}

// Exact mathematical comparison between signed 64-bit integer and IEEE-754 double.
// Returns -1 if i < d, 0 if i == d, +1 if i > d. Caller must ensure std::isfinite(d).
int compare_i64_f64(std::int64_t i, double d) noexcept {
    // -2^63 and +2^63 are both exact IEEE-754 doubles.
    constexpr double kMinI64 = -9223372036854775808.0;
    constexpr double kMaxI64Plus1 = 9223372036854775808.0;
    if (d < kMinI64) {
        return 1;
    }
    if (d >= kMaxI64Plus1) {
        return -1;
    }
    const double fl = std::floor(d);
    const auto fi = static_cast<std::int64_t>(fl);
    if (i < fi) {
        return -1;
    }
    if (i > fi) {
        return 1;
    }
    return (d > fl) ? -1 : 0;
}

enum class ExprTokKind : std::uint8_t {
    End = 0,
    OrOr,
    AndAnd,
    Bang,
    EqEq,
    BangEq,
    Lt,
    LtEq,
    Gt,
    GtEq,
    LParen,
    RParen,
    LBracket,
    RBracket,
    Comma,
    KwIn,
    KwTrue,
    KwFalse,
    StringLit,
    IntLit,
    FloatLit,
    FieldRef,
};

struct ExprToken {
    ExprTokKind                 kind       = ExprTokKind::End;
    std::uint32_t               offset     = 0u;
    std::string                 str_val;
    std::int64_t                int_val    = 0;
    double                      float_val  = 0.0;
    const RuleFieldDescriptor * field_desc = nullptr;
};

bool lex_rule_expression(std::string_view expr_text,
                         RuleStage stage,
                         const std::string & file,
                         std::uint32_t line,
                         std::uint32_t col,
                         std::vector<ExprToken> & out_tokens,
                         std::vector<ParseDiagnostic> & out_diags) {
    out_tokens.clear();
    if (expr_text.empty()) {
        push_rule_diag(out_diags, file, line, col, "invalid_rule_expression",
                       "rule 'when' expression must not be empty");
        return false;
    }
    if (expr_text.size() > kMaxRuleExprBytes) {
        push_rule_diag(out_diags, file, line, col, "invalid_rule_expression",
                       "rule 'when' expression exceeds maximum length of " +
                       std::to_string(kMaxRuleExprBytes) + " bytes");
        return false;
    }

    constexpr std::size_t kMaxTokens = 512u;
    std::size_t pos = 0u;
    const std::size_t n = expr_text.size();

    while (pos < n) {
        const unsigned char uc = static_cast<unsigned char>(expr_text[pos]);
        if (uc == ' ' || uc == '\t' || uc == '\r' || uc == '\n') {
            ++pos;
            continue;
        }
        if (is_disallowed_ctrl(uc)) {
            push_rule_diag(out_diags, file, line, col, "invalid_rule_expression",
                           "control character is forbidden in rule expression");
            return false;
        }
        if (out_tokens.size() >= kMaxTokens) {
            push_rule_diag(out_diags, file, line, col, "invalid_rule_expression",
                           "rule expression exceeds maximum token limit");
            return false;
        }

        const std::uint32_t tok_off = static_cast<std::uint32_t>(pos);
        const char c = expr_text[pos];
        const char c1 = (pos + 1u < n) ? expr_text[pos + 1u] : '\0';

        // Two-character operators
        if (c == '|' && c1 == '|') {
            out_tokens.push_back(ExprToken{ExprTokKind::OrOr, tok_off, {}, 0, 0.0, nullptr});
            pos += 2u;
            continue;
        }
        if (c == '&' && c1 == '&') {
            out_tokens.push_back(ExprToken{ExprTokKind::AndAnd, tok_off, {}, 0, 0.0, nullptr});
            pos += 2u;
            continue;
        }
        if (c == '=' && c1 == '=') {
            out_tokens.push_back(ExprToken{ExprTokKind::EqEq, tok_off, {}, 0, 0.0, nullptr});
            pos += 2u;
            continue;
        }
        if (c == '!' && c1 == '=') {
            out_tokens.push_back(ExprToken{ExprTokKind::BangEq, tok_off, {}, 0, 0.0, nullptr});
            pos += 2u;
            continue;
        }
        if (c == '<' && c1 == '=') {
            out_tokens.push_back(ExprToken{ExprTokKind::LtEq, tok_off, {}, 0, 0.0, nullptr});
            pos += 2u;
            continue;
        }
        if (c == '>' && c1 == '=') {
            out_tokens.push_back(ExprToken{ExprTokKind::GtEq, tok_off, {}, 0, 0.0, nullptr});
            pos += 2u;
            continue;
        }

        // Single-character punctuation/operators
        if (c == '!') {
            out_tokens.push_back(ExprToken{ExprTokKind::Bang, tok_off, {}, 0, 0.0, nullptr});
            ++pos;
            continue;
        }
        if (c == '<') {
            out_tokens.push_back(ExprToken{ExprTokKind::Lt, tok_off, {}, 0, 0.0, nullptr});
            ++pos;
            continue;
        }
        if (c == '>') {
            out_tokens.push_back(ExprToken{ExprTokKind::Gt, tok_off, {}, 0, 0.0, nullptr});
            ++pos;
            continue;
        }
        if (c == '(') {
            out_tokens.push_back(ExprToken{ExprTokKind::LParen, tok_off, {}, 0, 0.0, nullptr});
            ++pos;
            continue;
        }
        if (c == ')') {
            out_tokens.push_back(ExprToken{ExprTokKind::RParen, tok_off, {}, 0, 0.0, nullptr});
            ++pos;
            continue;
        }
        if (c == '[') {
            out_tokens.push_back(ExprToken{ExprTokKind::LBracket, tok_off, {}, 0, 0.0, nullptr});
            ++pos;
            continue;
        }
        if (c == ']') {
            out_tokens.push_back(ExprToken{ExprTokKind::RBracket, tok_off, {}, 0, 0.0, nullptr});
            ++pos;
            continue;
        }
        if (c == ',') {
            out_tokens.push_back(ExprToken{ExprTokKind::Comma, tok_off, {}, 0, 0.0, nullptr});
            ++pos;
            continue;
        }

        // Single-quoted string literal '...'
        if (c == '\'') {
            ++pos;
            std::string val;
            bool closed = false;
            while (pos < n) {
                const char sc = expr_text[pos];
                if (sc == '\'') {
                    ++pos;
                    closed = true;
                    break;
                }
                if (is_disallowed_str_ctrl(static_cast<unsigned char>(sc))) {
                    push_rule_diag(out_diags, file, line, col, "invalid_rule_expression",
                                   "control character is forbidden inside single-quoted string literal");
                    return false;
                }
                val.push_back(sc);
                ++pos;
            }
            if (!closed) {
                push_rule_diag(out_diags, file, line, col, "invalid_rule_expression",
                               "unterminated single-quoted string literal in rule expression");
                return false;
            }
            ExprToken t{};
            t.kind = ExprTokKind::StringLit;
            t.offset = tok_off;
            t.str_val = std::move(val);
            out_tokens.push_back(std::move(t));
            continue;
        }

        // Double-quoted string literal "..."
        if (c == '"') {
            ++pos;
            std::string val;
            bool closed = false;
            while (pos < n) {
                const char sc = expr_text[pos];
                if (sc == '"') {
                    ++pos;
                    closed = true;
                    break;
                }
                if (sc == '\\') {
                    ++pos;
                    if (pos >= n) {
                        push_rule_diag(out_diags, file, line, col, "invalid_rule_expression",
                                       "unterminated escape sequence in string literal");
                        return false;
                    }
                    const char esc = expr_text[pos++];
                    if (esc == '"' || esc == '\\') {
                        val.push_back(esc);
                    } else if (esc == 'n') {
                        val.push_back('\n');
                    } else if (esc == 't') {
                        val.push_back('\t');
                    } else {
                        push_rule_diag(out_diags, file, line, col, "invalid_rule_expression",
                                       std::string("unsupported escape sequence '\\") + esc + "' in rule string");
                        return false;
                    }
                    continue;
                }
                if (is_disallowed_str_ctrl(static_cast<unsigned char>(sc))) {
                    push_rule_diag(out_diags, file, line, col, "invalid_rule_expression",
                                   "control character is forbidden inside double-quoted string literal");
                    return false;
                }
                val.push_back(sc);
                ++pos;
            }
            if (!closed) {
                push_rule_diag(out_diags, file, line, col, "invalid_rule_expression",
                               "unterminated double-quoted string literal in rule expression");
                return false;
            }
            ExprToken t{};
            t.kind = ExprTokKind::StringLit;
            t.offset = tok_off;
            t.str_val = std::move(val);
            out_tokens.push_back(std::move(t));
            continue;
        }

        // Signed numeric literal (rejects arithmetic unary/binary '-' unless immediately preceding digits)
        if (is_ascii_digit_local(c) || (c == '-' && is_ascii_digit_local(c1))) {
            const std::size_t num_start = pos;
            if (c == '-') {
                ++pos;
            }
            const std::size_t int_start = pos;
            while (pos < n && is_ascii_digit_local(expr_text[pos])) {
                ++pos;
            }
            const std::size_t int_len = pos - int_start;
            if (int_len == 0u) {
                push_rule_diag(out_diags, file, line, col, "invalid_rule_expression",
                               "malformed numeric literal in rule expression");
                return false;
            }
            if (int_len > 1u && expr_text[int_start] == '0') {
                push_rule_diag(out_diags, file, line, col, "invalid_rule_expression",
                               "leading zeros are forbidden in numeric literals");
                return false;
            }
            bool is_float = false;
            if (pos < n && expr_text[pos] == '.') {
                is_float = true;
                ++pos;
                const std::size_t frac_start = pos;
                while (pos < n && is_ascii_digit_local(expr_text[pos])) {
                    ++pos;
                }
                if (pos == frac_start) {
                    push_rule_diag(out_diags, file, line, col, "invalid_rule_expression",
                                   "floating-point literal requires digits after decimal point");
                    return false;
                }
            }
            // Reject trailing letters/underscores/dots (e.g. 1e2, 0x10, 12abc, 1.2.3)
            if (pos < n && (is_ident_char(expr_text[pos]) || expr_text[pos] == '.')) {
                push_rule_diag(out_diags, file, line, col, "invalid_rule_expression",
                               "invalid suffix on numeric literal in rule expression");
                return false;
            }
            const std::string_view raw_num = expr_text.substr(num_start, pos - num_start);
            if (is_float) {
                double dv = 0.0;
                if (!parse_f64_classic_local(raw_num, dv)) {
                    push_rule_diag(out_diags, file, line, col, "invalid_rule_expression",
                                   "floating-point literal overflow or non-finite value: '" +
                                   std::string(raw_num) + "'");
                    return false;
                }
                ExprToken t{};
                t.kind = ExprTokKind::FloatLit;
                t.offset = tok_off;
                t.float_val = dv;
                out_tokens.push_back(std::move(t));
            } else {
                std::int64_t iv = 0;
                const auto res = std::from_chars(raw_num.data(), raw_num.data() + raw_num.size(), iv);
                if (res.ec != std::errc{} || res.ptr != raw_num.data() + raw_num.size()) {
                    push_rule_diag(out_diags, file, line, col, "invalid_rule_expression",
                                   "64-bit integer overflow in rule expression literal: '" +
                                   std::string(raw_num) + "'");
                    return false;
                }
                ExprToken t{};
                t.kind = ExprTokKind::IntLit;
                t.offset = tok_off;
                t.int_val = iv;
                out_tokens.push_back(std::move(t));
            }
            continue;
        }

        // Keywords and dotted whitelisted field references
        if (is_ident_start(c)) {
            const std::size_t id_start = pos;
            while (pos < n && (is_ident_char(expr_text[pos]) || expr_text[pos] == '.')) {
                ++pos;
            }
            const std::string_view ident = expr_text.substr(id_start, pos - id_start);
            if (ident == "true") {
                out_tokens.push_back(ExprToken{ExprTokKind::KwTrue, tok_off, {}, 0, 0.0, nullptr});
                continue;
            }
            if (ident == "false") {
                out_tokens.push_back(ExprToken{ExprTokKind::KwFalse, tok_off, {}, 0, 0.0, nullptr});
                continue;
            }
            if (ident == "in") {
                out_tokens.push_back(ExprToken{ExprTokKind::KwIn, tok_off, {}, 0, 0.0, nullptr});
                continue;
            }
            const RuleFieldDescriptor * desc = find_rule_field(ident);
            if (desc == nullptr) {
                push_rule_diag(out_diags, file, line, col, "invalid_rule_expression",
                               "unknown or forbidden identifier '" + std::string(ident) +
                               "' in rule expression");
                return false;
            }
            if (desc->runtime_only && stage == RuleStage::Load) {
                push_rule_diag(out_diags, file, line, col, "rule_stage_field_forbidden",
                               "telemetry field '" + std::string(ident) +
                               "' is forbidden in stage=\"load\" rules (allowed only in stage=\"runtime\")");
                return false;
            }
            ExprToken t{};
            t.kind = ExprTokKind::FieldRef;
            t.offset = tok_off;
            t.field_desc = desc;
            out_tokens.push_back(std::move(t));
            continue;
        }

        push_rule_diag(out_diags, file, line, col, "invalid_rule_expression",
                       std::string("forbidden character or operator '") + c + "' in rule expression");
        return false;
    }

    out_tokens.push_back(ExprToken{ExprTokKind::End, static_cast<std::uint32_t>(n), {}, 0, 0.0, nullptr});
    return true;
}

class RuleExprParser {
public:
    RuleExprParser(const std::vector<ExprToken> & tokens,
                   const std::string & file,
                   std::uint32_t line,
                   std::uint32_t col,
                   CompiledRuleExpr & out,
                   std::vector<ParseDiagnostic> & diags)
        : tokens_(tokens), file_(file), line_(line), col_(col), out_(out), diags_(diags) {}

    bool parse() {
        const std::int32_t root = parse_or(1u);
        if (root < 0) {
            return false;
        }
        if (peek().kind != ExprTokKind::End) {
            push_rule_diag(diags_, file_, line_, col_, "invalid_rule_expression",
                           "unexpected trailing token in rule expression");
            return false;
        }
        if (out_.nodes[static_cast<std::size_t>(root)].result_type != RuleExprType::Bool) {
            push_rule_diag(diags_, file_, line_, col_, "invalid_rule_expression",
                           "top-level rule expression must evaluate to Bool, got " +
                           std::string(rule_expr_type_name(out_.nodes[static_cast<std::size_t>(root)].result_type)));
            return false;
        }
        const std::size_t height = compute_ast_height(root);
        if (height > kMaxRuleAstDepth) {
            push_rule_diag(diags_, file_, line_, col_, "invalid_rule_expression",
                           "rule expression AST depth (" + std::to_string(height) +
                           ") exceeds maximum limit of " + std::to_string(kMaxRuleAstDepth));
            return false;
        }
        out_.root_index = root;
        out_.ast_depth = height;
        return true;
    }

private:
    const ExprToken & peek() const noexcept {
        return tokens_[std::min(idx_, tokens_.size() - 1u)];
    }

    const ExprToken & advance() noexcept {
        const auto & t = peek();
        if (idx_ + 1u < tokens_.size()) {
            ++idx_;
        }
        return t;
    }

    std::int32_t add_node(RuleAstNode node) {
        if (out_.nodes.size() >= kMaxRuleAstNodes) {
            push_rule_diag(diags_, file_, line_, col_, "invalid_rule_expression",
                           "rule expression exceeds maximum AST node limit of " +
                           std::to_string(kMaxRuleAstNodes));
            return -1;
        }
        out_.nodes.push_back(std::move(node));
        return static_cast<std::int32_t>(out_.nodes.size() - 1u);
    }

    bool check_depth(std::size_t depth) {
        if (depth > kMaxRuleAstDepth) {
            push_rule_diag(diags_, file_, line_, col_, "invalid_rule_expression",
                           "rule expression nesting depth exceeds maximum limit of " +
                           std::to_string(kMaxRuleAstDepth));
            return false;
        }
        return true;
    }

    static bool is_numeric(RuleExprType t) noexcept {
        return t == RuleExprType::Int64 || t == RuleExprType::Float64;
    }

    std::size_t compute_ast_height(std::int32_t node_idx) const noexcept {
        if (node_idx < 0 || static_cast<std::size_t>(node_idx) >= out_.nodes.size()) {
            return 0u;
        }
        const auto & nd = out_.nodes[static_cast<std::size_t>(node_idx)];
        const std::size_t lh = (nd.lhs >= 0) ? compute_ast_height(nd.lhs) : 0u;
        const std::size_t rh = (nd.rhs >= 0) ? compute_ast_height(nd.rhs) : 0u;
        return 1u + std::max(lh, rh);
    }

    std::int32_t parse_or(std::size_t depth) {
        if (!check_depth(depth)) return -1;
        std::int32_t lhs = parse_and(depth);
        if (lhs < 0) return -1;
        while (peek().kind == ExprTokKind::OrOr) {
            advance();
            const std::int32_t rhs = parse_and(depth + 1u);
            if (rhs < 0) return -1;
            const auto lt = out_.nodes[static_cast<std::size_t>(lhs)].result_type;
            const auto rt = out_.nodes[static_cast<std::size_t>(rhs)].result_type;
            if (lt != RuleExprType::Bool || rt != RuleExprType::Bool) {
                push_rule_diag(diags_, file_, line_, col_, "invalid_rule_expression",
                               "operator '||' requires Bool operands");
                return -1;
            }
            RuleAstNode nd{};
            nd.op = RuleAstOp::Or;
            nd.result_type = RuleExprType::Bool;
            nd.lhs = lhs;
            nd.rhs = rhs;
            lhs = add_node(std::move(nd));
            if (lhs < 0) return -1;
        }
        return lhs;
    }

    std::int32_t parse_and(std::size_t depth) {
        if (!check_depth(depth)) return -1;
        std::int32_t lhs = parse_cmp(depth);
        if (lhs < 0) return -1;
        while (peek().kind == ExprTokKind::AndAnd) {
            advance();
            const std::int32_t rhs = parse_cmp(depth + 1u);
            if (rhs < 0) return -1;
            const auto lt = out_.nodes[static_cast<std::size_t>(lhs)].result_type;
            const auto rt = out_.nodes[static_cast<std::size_t>(rhs)].result_type;
            if (lt != RuleExprType::Bool || rt != RuleExprType::Bool) {
                push_rule_diag(diags_, file_, line_, col_, "invalid_rule_expression",
                               "operator '&&' requires Bool operands");
                return -1;
            }
            RuleAstNode nd{};
            nd.op = RuleAstOp::And;
            nd.result_type = RuleExprType::Bool;
            nd.lhs = lhs;
            nd.rhs = rhs;
            lhs = add_node(std::move(nd));
            if (lhs < 0) return -1;
        }
        return lhs;
    }

    std::int32_t parse_cmp(std::size_t depth) {
        if (!check_depth(depth)) return -1;
        const std::int32_t lhs = parse_unary(depth);
        if (lhs < 0) return -1;

        const ExprTokKind tk = peek().kind;
        if (tk == ExprTokKind::KwIn) {
            advance();
            return parse_in_list(lhs, depth + 1u);
        }

        RuleAstOp op = RuleAstOp::Eq;
        bool is_ordered = false;
        switch (tk) {
            case ExprTokKind::EqEq:   op = RuleAstOp::Eq;  is_ordered = false; break;
            case ExprTokKind::BangEq: op = RuleAstOp::Neq; is_ordered = false; break;
            case ExprTokKind::Lt:     op = RuleAstOp::Lt;  is_ordered = true;  break;
            case ExprTokKind::LtEq:   op = RuleAstOp::Le;  is_ordered = true;  break;
            case ExprTokKind::Gt:     op = RuleAstOp::Gt;  is_ordered = true;  break;
            case ExprTokKind::GtEq:   op = RuleAstOp::Ge;  is_ordered = true;  break;
            default:
                return lhs;
        }
        advance();

        const std::int32_t rhs = parse_unary(depth + 1u);
        if (rhs < 0) return -1;

        const auto lt = out_.nodes[static_cast<std::size_t>(lhs)].result_type;
        const auto rt = out_.nodes[static_cast<std::size_t>(rhs)].result_type;
        if (is_ordered) {
            if (!is_numeric(lt) || !is_numeric(rt)) {
                push_rule_diag(diags_, file_, line_, col_, "invalid_rule_expression",
                               "ordered comparison requires numeric operands (Int64 or Float64)");
                return -1;
            }
        } else {
            const bool compat = (lt == rt) || (is_numeric(lt) && is_numeric(rt));
            if (!compat) {
                push_rule_diag(diags_, file_, line_, col_, "invalid_rule_expression",
                               "incompatible operand types for equality comparison: " +
                               std::string(rule_expr_type_name(lt)) + " vs " +
                               std::string(rule_expr_type_name(rt)));
                return -1;
            }
            const auto & lhs_nd = out_.nodes[static_cast<std::size_t>(lhs)];
            const auto & rhs_nd = out_.nodes[static_cast<std::size_t>(rhs)];
            std::string enum_err;
            if (lhs_nd.op == RuleAstOp::FieldRef && rhs_nd.op == RuleAstOp::LiteralString &&
                !validate_rule_enum_field_literal(lhs_nd.field_kind, rhs_nd.str_val, enum_err)) {
                push_rule_diag(diags_, file_, line_, col_, "invalid_rule_expression", std::move(enum_err));
                return -1;
            }
            if (rhs_nd.op == RuleAstOp::FieldRef && lhs_nd.op == RuleAstOp::LiteralString &&
                !validate_rule_enum_field_literal(rhs_nd.field_kind, lhs_nd.str_val, enum_err)) {
                push_rule_diag(diags_, file_, line_, col_, "invalid_rule_expression", std::move(enum_err));
                return -1;
            }
        }

        RuleAstNode nd{};
        nd.op = op;
        nd.result_type = RuleExprType::Bool;
        nd.lhs = lhs;
        nd.rhs = rhs;
        return add_node(std::move(nd));
    }

    std::int32_t parse_unary(std::size_t depth) {
        if (!check_depth(depth)) return -1;
        if (peek().kind == ExprTokKind::Bang) {
            advance();
            const std::int32_t sub = parse_unary(depth + 1u);
            if (sub < 0) return -1;
            if (out_.nodes[static_cast<std::size_t>(sub)].result_type != RuleExprType::Bool) {
                push_rule_diag(diags_, file_, line_, col_, "invalid_rule_expression",
                               "unary '!' requires a Bool operand");
                return -1;
            }
            RuleAstNode nd{};
            nd.op = RuleAstOp::Not;
            nd.result_type = RuleExprType::Bool;
            nd.lhs = sub;
            return add_node(std::move(nd));
        }
        return parse_atom(depth);
    }

    std::int32_t parse_in_list(std::int32_t lhs, std::size_t depth) {
        if (!check_depth(depth)) return -1;
        if (peek().kind != ExprTokKind::LBracket) {
            push_rule_diag(diags_, file_, line_, col_, "invalid_rule_expression",
                           "operator 'in' requires a literal list '[...]' on the right-hand side");
            return -1;
        }
        advance(); // '['

        const RuleExprType lhs_type = out_.nodes[static_cast<std::size_t>(lhs)].result_type;
        RuleAstNode nd{};
        nd.op = RuleAstOp::InList;
        nd.result_type = RuleExprType::Bool;
        nd.lhs = lhs;
        nd.list_elem_type = lhs_type;

        if (peek().kind == ExprTokKind::RBracket) {
            advance(); // empty list [] is vacuously homogeneous and always evaluates false
            return add_node(std::move(nd));
        }

        std::optional<RuleExprType> elem_type;
        std::size_t count = 0u;
        while (true) {
            if (count >= kMaxRuleInListElements) {
                push_rule_diag(diags_, file_, line_, col_, "invalid_rule_expression",
                               "'in [...]' list exceeds maximum of " +
                               std::to_string(kMaxRuleInListElements) + " elements");
                return -1;
            }
            const auto & t = peek();
            RuleExprType cur_t = RuleExprType::String;
            if (t.kind == ExprTokKind::StringLit) {
                cur_t = RuleExprType::String;
                nd.list_strings.push_back(t.str_val);
                advance();
            } else if (t.kind == ExprTokKind::IntLit) {
                cur_t = RuleExprType::Int64;
                nd.list_ints.push_back(t.int_val);
                advance();
            } else if (t.kind == ExprTokKind::FloatLit) {
                cur_t = RuleExprType::Float64;
                nd.list_floats.push_back(t.float_val);
                advance();
            } else if (t.kind == ExprTokKind::KwTrue || t.kind == ExprTokKind::KwFalse) {
                cur_t = RuleExprType::Bool;
                nd.list_bools.push_back(t.kind == ExprTokKind::KwTrue);
                advance();
            } else {
                push_rule_diag(diags_, file_, line_, col_, "invalid_rule_expression",
                               "'in [...]' list elements must be scalar literals (no nested lists or field references)");
                return -1;
            }

            if (!elem_type.has_value()) {
                elem_type = cur_t;
                nd.list_elem_type = cur_t;
            } else if (*elem_type != cur_t) {
                push_rule_diag(diags_, file_, line_, col_, "invalid_rule_expression",
                               "'in [...]' list must be homogeneous");
                return -1;
            }
            ++count;

            if (peek().kind == ExprTokKind::Comma) {
                advance();
                continue;
            }
            if (peek().kind == ExprTokKind::RBracket) {
                advance();
                break;
            }
            push_rule_diag(diags_, file_, line_, col_, "invalid_rule_expression",
                           "expected ',' or ']' in 'in [...]' list");
            return -1;
        }

        if (elem_type.has_value() && *elem_type != lhs_type) {
            push_rule_diag(diags_, file_, line_, col_, "invalid_rule_expression",
                           "'in [...]' type mismatch: LHS is " + std::string(rule_expr_type_name(lhs_type)) +
                           " but list element type is " + std::string(rule_expr_type_name(*elem_type)));
            return -1;
        }
        const auto & lhs_nd = out_.nodes[static_cast<std::size_t>(lhs)];
        if (lhs_nd.op == RuleAstOp::FieldRef && elem_type.has_value() && *elem_type == RuleExprType::String) {
            std::string enum_err;
            for (const auto & item : nd.list_strings) {
                if (!validate_rule_enum_field_literal(lhs_nd.field_kind, item, enum_err)) {
                    push_rule_diag(diags_, file_, line_, col_, "invalid_rule_expression", std::move(enum_err));
                    return -1;
                }
            }
        }

        return add_node(std::move(nd));
    }

    std::int32_t parse_atom(std::size_t depth) {
        if (!check_depth(depth)) return -1;
        const auto & t = peek();
        if (t.kind == ExprTokKind::LParen) {
            advance();
            const std::int32_t inner = parse_or(depth + 1u);
            if (inner < 0) return -1;
            if (peek().kind != ExprTokKind::RParen) {
                push_rule_diag(diags_, file_, line_, col_, "invalid_rule_expression",
                               "missing closing ')' in rule expression");
                return -1;
            }
            advance();
            return inner;
        }
        if (t.kind == ExprTokKind::FieldRef) {
            RuleAstNode nd{};
            nd.op = RuleAstOp::FieldRef;
            nd.result_type = t.field_desc->type;
            nd.field_kind = t.field_desc->kind;
            advance();
            return add_node(std::move(nd));
        }
        if (t.kind == ExprTokKind::StringLit) {
            RuleAstNode nd{};
            nd.op = RuleAstOp::LiteralString;
            nd.result_type = RuleExprType::String;
            nd.str_val = t.str_val;
            advance();
            return add_node(std::move(nd));
        }
        if (t.kind == ExprTokKind::IntLit) {
            RuleAstNode nd{};
            nd.op = RuleAstOp::LiteralInt64;
            nd.result_type = RuleExprType::Int64;
            nd.int_val = t.int_val;
            advance();
            return add_node(std::move(nd));
        }
        if (t.kind == ExprTokKind::FloatLit) {
            RuleAstNode nd{};
            nd.op = RuleAstOp::LiteralFloat64;
            nd.result_type = RuleExprType::Float64;
            nd.float_val = t.float_val;
            advance();
            return add_node(std::move(nd));
        }
        if (t.kind == ExprTokKind::KwTrue || t.kind == ExprTokKind::KwFalse) {
            RuleAstNode nd{};
            nd.op = RuleAstOp::LiteralBool;
            nd.result_type = RuleExprType::Bool;
            nd.bool_val = (t.kind == ExprTokKind::KwTrue);
            advance();
            return add_node(std::move(nd));
        }
        push_rule_diag(diags_, file_, line_, col_, "invalid_rule_expression",
                       "expected field reference, literal, or '(' in rule expression");
        return -1;
    }

    const std::vector<ExprToken> & tokens_;
    const std::string & file_;
    std::uint32_t line_ = 0u;
    std::uint32_t col_  = 0u;
    CompiledRuleExpr & out_;
    std::vector<ParseDiagnostic> & diags_;
    std::size_t idx_ = 0u;
};

struct EvalScalar {
    RuleExprType     type = RuleExprType::Bool;
    bool             b    = false;
    std::int64_t     i    = 0;
    double           d    = 0.0;
    std::string_view s;
};

std::int64_t compute_unique_vram_mib(const ExecutionFacts & facts, bool want_free) noexcept {
    // Accumulate VRAM per distinct mem_pool_id without heap allocation or pool-count cap.
    const auto & devs = facts.topology.devices;
    const std::size_t n = devs.size();
    std::uint64_t total_bytes = 0ULL;

    for (std::size_t i = 0u; i < n; ++i) {
        const std::uint32_t pool_id = devs[i].mem_pool_id;
        bool seen_earlier = false;
        for (std::size_t j = 0u; j < i; ++j) {
            if (devs[j].mem_pool_id == pool_id) {
                seen_earlier = true;
                break;
            }
        }
        if (seen_earlier) {
            continue;
        }
        std::uint64_t pool_val = want_free ? devs[i].vram_free_bytes : devs[i].vram_total_bytes;
        for (std::size_t k = i + 1u; k < n; ++k) {
            if (devs[k].mem_pool_id == pool_id) {
                const std::uint64_t v = want_free ? devs[k].vram_free_bytes : devs[k].vram_total_bytes;
                pool_val = want_free ? std::min(pool_val, v) : std::max(pool_val, v);
            }
        }
        if (std::numeric_limits<std::uint64_t>::max() - total_bytes < pool_val) {
            total_bytes = std::numeric_limits<std::uint64_t>::max();
            break;
        }
        total_bytes += pool_val;
    }

    const std::uint64_t mib = total_bytes >> 20u;
    return static_cast<std::int64_t>(
        std::min<std::uint64_t>(mib, static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max())));
}

EvalScalar read_field_value(RuleFieldKind kind,
                            const RuleFactsContext & fctx,
                            const RuntimeTelemetrySnapshot * telem) noexcept {
    static const ExecutionFacts kEmptyFacts{};
    static const RuntimeTelemetrySnapshot kEmptyTelem{};
    const ExecutionFacts & facts = (fctx.facts != nullptr) ? *fctx.facts : kEmptyFacts;
    const RuntimeTelemetrySnapshot & t = (telem != nullptr) ? *telem : kEmptyTelem;

    EvalScalar v{};
    switch (kind) {
        case RuleFieldKind::FactsBackend:
            v.type = RuleExprType::String;
            v.s = backend_kind_name(facts.topology.backend);
            return v;
        case RuleFieldKind::FactsTopology:
            v.type = RuleExprType::String;
            v.s = physical_topology_name(facts.topology.physical_topology);
            return v;
        case RuleFieldKind::FactsEnvClass:
            v.type = RuleExprType::String;
            v.s = policy_env_class_name(fctx.env_class);
            return v;
        case RuleFieldKind::FactsIsUma: {
            v.type = RuleExprType::Bool;
            bool uma = (facts.topology.physical_topology == PhysicalTopology::StrongUmaGpu ||
                        facts.topology.physical_topology == PhysicalTopology::WeakIgpu);
            if (!uma) {
                for (const auto & d : facts.topology.devices) {
                    if (d.is_unified_memory) {
                        uma = true;
                        break;
                    }
                }
            }
            v.b = uma;
            return v;
        }
        case RuleFieldKind::FactsIsAdreno: {
            v.type = RuleExprType::Bool;
            bool adreno = false;
            for (const auto & d : facts.topology.devices) {
                if (d.is_adreno) {
                    adreno = true;
                    break;
                }
            }
            v.b = adreno;
            return v;
        }
        case RuleFieldKind::FactsGpuCount:
            v.type = RuleExprType::Int64;
            v.i = static_cast<std::int64_t>(facts.topology.devices.size());
            return v;
        case RuleFieldKind::FactsPprExpertsEnabled:
            v.type = RuleExprType::Bool;
            v.b = facts.topology.ppr_experts_enabled;
            return v;
        case RuleFieldKind::FactsModelArch:
            v.type = RuleExprType::String;
            v.s = facts.gguf_arch_tag;
            return v;
        case RuleFieldKind::FactsIsMoe:
            v.type = RuleExprType::Bool;
            v.b = facts.model.is_moe;
            return v;
        case RuleFieldKind::FactsSparsityClass:
            v.type = RuleExprType::String;
            v.s = sparsity_class_name(facts.model.sparsity_class);
            return v;
        case RuleFieldKind::FactsNLayerLogical:
            v.type = RuleExprType::Int64;
            v.i = static_cast<std::int64_t>(facts.model.n_layer_logical);
            return v;
        case RuleFieldKind::FactsNExpert:
            v.type = RuleExprType::Int64;
            v.i = static_cast<std::int64_t>(facts.model.n_expert);
            return v;
        case RuleFieldKind::FactsNExpertUsed:
            v.type = RuleExprType::Int64;
            v.i = static_cast<std::int64_t>(facts.model.n_expert_used);
            return v;
        case RuleFieldKind::FactsNLayerNextn:
            v.type = RuleExprType::Int64;
            v.i = static_cast<std::int64_t>(facts.model.n_layer_nextn);
            return v;
        case RuleFieldKind::FactsHasNativeSparseQsa:
            v.type = RuleExprType::Bool;
            v.b = (facts.model.attn_topology == AttnTopology::NativeSparseQsa &&
                   facts.model.has_kv_rows_native);
            return v;
        case RuleFieldKind::FactsNParallel:
            v.type = RuleExprType::Int64;
            v.i = static_cast<std::int64_t>(facts.workload.n_parallel);
            return v;
        case RuleFieldKind::FactsNCtxTotal:
            v.type = RuleExprType::Int64;
            v.i = static_cast<std::int64_t>(facts.workload.n_ctx_total);
            return v;
        case RuleFieldKind::FactsNBatch:
            v.type = RuleExprType::Int64;
            v.i = static_cast<std::int64_t>(facts.workload.n_batch);
            return v;
        case RuleFieldKind::FactsNUbatch:
            v.type = RuleExprType::Int64;
            v.i = static_cast<std::int64_t>(facts.workload.n_ubatch);
            return v;
        case RuleFieldKind::FactsHasMultimodal:
            v.type = RuleExprType::Bool;
            v.b = facts.workload.has_multimodal;
            return v;
        case RuleFieldKind::FactsVramTotalMib:
            v.type = RuleExprType::Int64;
            v.i = compute_unique_vram_mib(facts, /*want_free=*/false);
            return v;
        case RuleFieldKind::FactsVramFreeMib:
            v.type = RuleExprType::Int64;
            v.i = compute_unique_vram_mib(facts, /*want_free=*/true);
            return v;
        case RuleFieldKind::FactsHostRamTotalMib: {
            v.type = RuleExprType::Int64;
            std::uint64_t eff_total = facts.host.host_ram_total_bytes;
            if (facts.host.cgroup_v2_limit_active && facts.host.cgroup_v2_mem_limit_bytes > 0ULL) {
                eff_total = (eff_total > 0ULL)
                    ? std::min(eff_total, facts.host.cgroup_v2_mem_limit_bytes)
                    : facts.host.cgroup_v2_mem_limit_bytes;
            }
            v.i = static_cast<std::int64_t>(eff_total >> 20u);
            return v;
        }
        case RuleFieldKind::FactsHostRamAvailMib:
            v.type = RuleExprType::Int64;
            v.i = static_cast<std::int64_t>(facts.host.host_ram_avail_bytes >> 20u);
            return v;
        case RuleFieldKind::FactsOs:
            v.type = RuleExprType::String;
            v.s = classify_host_os_name(facts.host);
            return v;
        case RuleFieldKind::FactsUmaPlatform:
            v.type = RuleExprType::String;
            v.s = uma_budget_platform_name(classify_primary_uma_budget_platform(facts));
            return v;
        case RuleFieldKind::FactsStrictExact:
            v.type = RuleExprType::Bool;
            v.b = fctx.strict_exact;
            return v;
        case RuleFieldKind::TelemetryActiveGeneratingSlots:
            v.type = RuleExprType::Int64;
            v.i = t.active_generating_slots;
            return v;
        case RuleFieldKind::TelemetryActivePrefillSlots:
            v.type = RuleExprType::Int64;
            v.i = t.active_prefill_slots;
            return v;
        case RuleFieldKind::TelemetryActiveTotalSlots:
            v.type = RuleExprType::Int64;
            v.i = t.active_total_slots;
            return v;
        case RuleFieldKind::TelemetryQueuedTasks:
            v.type = RuleExprType::Int64;
            v.i = t.queued_tasks;
            return v;
        case RuleFieldKind::TelemetryKvCacheUsagePct:
            v.type = RuleExprType::Float64;
            v.d = std::isfinite(t.kv_cache_usage_pct) ? t.kv_cache_usage_pct : 0.0;
            return v;
        case RuleFieldKind::TelemetrySpecAcceptRate:
            v.type = RuleExprType::Float64;
            v.d = std::isfinite(t.spec_accept_rate) ? t.spec_accept_rate : 0.0;
            return v;
        case RuleFieldKind::TelemetrySpecDraftSteps:
            v.type = RuleExprType::Int64;
            v.i = t.spec_draft_steps;
            return v;
        case RuleFieldKind::TelemetryMixedPrefillCappedIters:
            v.type = RuleExprType::Int64;
            v.i = t.mixed_prefill_capped_iters;
            return v;
        case RuleFieldKind::TelemetryMaxSlotWaitAge:
            v.type = RuleExprType::Int64;
            v.i = t.max_slot_wait_age;
            return v;
        case RuleFieldKind::TelemetrySafeEpochStep:
            v.type = RuleExprType::Int64;
            v.i = t.safe_epoch_step;
            return v;
    }
    return v;
}

int compare_numeric_scalars(const EvalScalar & a, const EvalScalar & b) noexcept {
    if (a.type == RuleExprType::Int64 && b.type == RuleExprType::Int64) {
        if (a.i < b.i) return -1;
        if (a.i > b.i) return 1;
        return 0;
    }
    if (a.type == RuleExprType::Float64 && b.type == RuleExprType::Float64) {
        if (a.d < b.d) return -1;
        if (a.d > b.d) return 1;
        return 0;
    }
    if (a.type == RuleExprType::Int64 && b.type == RuleExprType::Float64) {
        return compare_i64_f64(a.i, b.d);
    }
    if (a.type == RuleExprType::Float64 && b.type == RuleExprType::Int64) {
        return -compare_i64_f64(b.i, a.d);
    }
    return 0;
}

EvalScalar eval_node_bounded(const CompiledRuleExpr & expr,
                             std::int32_t idx,
                             std::size_t depth,
                             const RuleFactsContext & fctx,
                             const RuntimeTelemetrySnapshot * telem) noexcept {
    EvalScalar out{};
    if (depth > kMaxRuleAstDepth + 1u ||
        idx < 0 ||
        static_cast<std::size_t>(idx) >= expr.nodes.size()) {
        out.type = RuleExprType::Bool;
        out.b = false;
        return out;
    }
    const auto & nd = expr.nodes[static_cast<std::size_t>(idx)];
    switch (nd.op) {
        case RuleAstOp::LiteralBool:
            out.type = RuleExprType::Bool;
            out.b = nd.bool_val;
            return out;
        case RuleAstOp::LiteralInt64:
            out.type = RuleExprType::Int64;
            out.i = nd.int_val;
            return out;
        case RuleAstOp::LiteralFloat64:
            out.type = RuleExprType::Float64;
            out.d = nd.float_val;
            return out;
        case RuleAstOp::LiteralString:
            out.type = RuleExprType::String;
            out.s = nd.str_val;
            return out;
        case RuleAstOp::FieldRef:
            return read_field_value(nd.field_kind, fctx, telem);
        case RuleAstOp::Not: {
            const EvalScalar sub = eval_node_bounded(expr, nd.lhs, depth + 1u, fctx, telem);
            out.type = RuleExprType::Bool;
            out.b = !sub.b;
            return out;
        }
        case RuleAstOp::And: {
            const EvalScalar lv = eval_node_bounded(expr, nd.lhs, depth + 1u, fctx, telem);
            out.type = RuleExprType::Bool;
            if (!lv.b) {
                out.b = false; // short-circuit
                return out;
            }
            const EvalScalar rv = eval_node_bounded(expr, nd.rhs, depth + 1u, fctx, telem);
            out.b = rv.b;
            return out;
        }
        case RuleAstOp::Or: {
            const EvalScalar lv = eval_node_bounded(expr, nd.lhs, depth + 1u, fctx, telem);
            out.type = RuleExprType::Bool;
            if (lv.b) {
                out.b = true; // short-circuit
                return out;
            }
            const EvalScalar rv = eval_node_bounded(expr, nd.rhs, depth + 1u, fctx, telem);
            out.b = rv.b;
            return out;
        }
        case RuleAstOp::Eq:
        case RuleAstOp::Neq: {
            const EvalScalar lv = eval_node_bounded(expr, nd.lhs, depth + 1u, fctx, telem);
            const EvalScalar rv = eval_node_bounded(expr, nd.rhs, depth + 1u, fctx, telem);
            bool eq = false;
            if (lv.type == RuleExprType::String && rv.type == RuleExprType::String) {
                eq = (lv.s == rv.s);
            } else if (lv.type == RuleExprType::Bool && rv.type == RuleExprType::Bool) {
                eq = (lv.b == rv.b);
            } else {
                eq = (compare_numeric_scalars(lv, rv) == 0);
            }
            out.type = RuleExprType::Bool;
            out.b = (nd.op == RuleAstOp::Eq) ? eq : !eq;
            return out;
        }
        case RuleAstOp::Lt:
        case RuleAstOp::Le:
        case RuleAstOp::Gt:
        case RuleAstOp::Ge: {
            const EvalScalar lv = eval_node_bounded(expr, nd.lhs, depth + 1u, fctx, telem);
            const EvalScalar rv = eval_node_bounded(expr, nd.rhs, depth + 1u, fctx, telem);
            const int cmp = compare_numeric_scalars(lv, rv);
            out.type = RuleExprType::Bool;
            if (nd.op == RuleAstOp::Lt) out.b = (cmp < 0);
            else if (nd.op == RuleAstOp::Le) out.b = (cmp <= 0);
            else if (nd.op == RuleAstOp::Gt) out.b = (cmp > 0);
            else out.b = (cmp >= 0);
            return out;
        }
        case RuleAstOp::InList: {
            const EvalScalar lv = eval_node_bounded(expr, nd.lhs, depth + 1u, fctx, telem);
            bool hit = false;
            switch (nd.list_elem_type) {
                case RuleExprType::String:
                    for (const auto & item : nd.list_strings) {
                        if (lv.s == item) { hit = true; break; }
                    }
                    break;
                case RuleExprType::Int64:
                    for (const auto item : nd.list_ints) {
                        if (lv.i == item) { hit = true; break; }
                    }
                    break;
                case RuleExprType::Float64:
                    for (const auto item : nd.list_floats) {
                        if (lv.d == item) { hit = true; break; }
                    }
                    break;
                case RuleExprType::Bool:
                    for (const auto item : nd.list_bools) {
                        if (lv.b == item) { hit = true; break; }
                    }
                    break;
            }
            out.type = RuleExprType::Bool;
            out.b = hit;
            return out;
        }
    }
    return out;
}

bool is_explicit_lock_source(ValueSource src) noexcept {
    return src == ValueSource::Cli ||
           src == ValueSource::ConfigFile ||
           src == ValueSource::ConfigDir;
}

bool is_exact_kv_cache_type_str(std::string_view s) noexcept {
    if (s.empty()) {
        return true;
    }
    return s == "f16" || s == "F16" || s == "bf16" || s == "BF16" || s == "f32" || s == "F32";
}

// Control field explicitly configured to a benign OFF/disabled value (does NOT represent active pass usage).
bool is_benign_off_field_val(PassId pid,
                             std::string_view key,
                             std::string_view lit) noexcept {
    if ((pid == PassId::MoeColdCpu || pid == PassId::KvStreamingQsa || pid == PassId::SpecAutoSelect) &&
        key == "mode" && lit == "off") {
        return true;
    }
    if (pid == PassId::MoePagedPool && key == "slot_pool" && lit == "off") {
        return true;
    }
    if (pid == PassId::MoeAsyncPipeline &&
        (key == "overlap" || key == "h2d" || key == "dual_branch") && lit == "off") {
        return true;
    }
    if (pid == PassId::KvTieredM3 &&
        ((key == "cold_dtype" && lit == "off") || (key == "sparse" && lit == "false"))) {
        return true;
    }
    if (pid == PassId::KvWarmCache && key == "pages" && (lit == "0" || lit == "off")) {
        return true;
    }
    if (pid == PassId::KvDiskSpill && key == "dir" && lit.empty()) {
        return true;
    }
    if (pid == PassId::KvElasticTail && key == "borrow" && lit == "off") {
        return true;
    }
    if (pid == PassId::SpecRuntimeControl &&
        (key == "concurrency_gate" || key == "adaptive_d") && lit == "off") {
        return true;
    }
    if (pid == PassId::SchedSlotBatching &&
        ((key == "expert_aware" && lit == "off") ||
         (key == "mixed_prefill_cap" && (lit == "off" || lit == "0")))) {
        return true;
    }
    if (pid == PassId::CapJointSolver &&
        ((key == "kv_offload_mode" && (lit == "tier_a" || lit == "off" || lit == "b1_hybrid")) ||
         (key == "kv_auto_exact" && lit == "false"))) {
        return true;
    }
    if (pid == PassId::GuardDesktopVram && key == "guard" && lit == "off") {
        return true;
    }
    return false;
}

// True when a [rule.set.*] assignment disables the entire target pass (contradicts enable=[pass]).
bool is_rule_param_contradicting_enable(PassId pid,
                                        std::string_view key,
                                        std::string_view lit) noexcept {
    if ((pid == PassId::MoeColdCpu || pid == PassId::KvStreamingQsa || pid == PassId::SpecAutoSelect) &&
        key == "mode" && lit == "off") {
        return true;
    }
    if (pid == PassId::MoePagedPool && key == "slot_pool" && lit == "off") {
        return true;
    }
    if (pid == PassId::MoeAsyncPipeline && key == "overlap" && lit == "off") {
        return true;
    }
    if (pid == PassId::KvElasticTail && key == "borrow" && lit == "off") {
        return true;
    }
    if (pid == PassId::KvWarmCache && key == "pages" && (lit == "0" || lit == "off")) {
        return true;
    }
    if (pid == PassId::KvDiskSpill && key == "dir" && lit.empty()) {
        return true;
    }
    if (pid == PassId::CapJointSolver && key == "kv_offload_mode" &&
        (lit == "tier_a" || lit == "off" || lit == "b1_hybrid")) {
        return true;
    }
    if (pid == PassId::GuardDesktopVram && key == "guard" && lit == "off") {
        return true;
    }
    return false;
}

// Lower-precedence (<= RuleLoad, including Env) control fields cleared when a load rule enables `pid`,
// aligned 1-to-1 with runtime projection in apply_pass_directive_to_options() so planner and runtime agree.
bool is_lower_field_cleared_by_pass_enable(PassId pid,
                                           std::string_view key,
                                           std::string_view lit) noexcept {
    if (is_rule_param_contradicting_enable(pid, key, lit)) {
        return true;
    }
    if (pid == PassId::SchedSlotBatching && key == "expert_aware" && lit == "off") {
        return true;
    }
    if (pid == PassId::SpecRuntimeControl && key == "concurrency_gate" && lit == "off") {
        return true;
    }
    if (pid == PassId::KvTieredM3 && key == "cold_dtype" && lit == "off") {
        return true;
    }
    return false;
}

bool has_untracked_explicit_pass_directive(const RequestedConfig & base, PassId pid, bool want_enable) noexcept {
    if (base.pass_directive_provenance.find(pid) != base.pass_directive_provenance.end()) {
        return false;
    }
    const auto & vec = want_enable ? base.explicit_enable_passes : base.explicit_disable_passes;
    return std::find(vec.begin(), vec.end(), pid) != vec.end();
}

bool has_explicit_draft_lock(const RequestedConfig & base, const ExecutionFacts & facts) noexcept {
    if (base.has_explicit_draft_model || !base.explicit_draft_model_path.empty()) {
        return true;
    }
    for (const auto & dc : facts.draft_candidates) {
        if (dc.source_kind == DraftSourceKind::ExplicitExternalPath) {
            return true;
        }
    }
    return false;
}

bool has_locked_field(const RequestedConfig & base,
                      std::string_view qk,
                      std::string * out_lit = nullptr) noexcept {
    const auto it = base.field_intents.find(std::string(qk));
    if (it == base.field_intents.end()) {
        return false;
    }
    if (it->second.intent_state == ValueIntentState::Unset ||
        !is_explicit_lock_source(it->second.source)) {
        return false;
    }
    if (out_lit != nullptr) {
        *out_lit = it->second.resolved_literal;
    }
    return true;
}

bool has_locked_active_field(const RequestedConfig & base,
                             std::string_view qk,
                             std::string_view off_lit = "off") noexcept {
    std::string lit;
    if (!has_locked_field(base, qk, &lit)) {
        return false;
    }
    return lit != off_lit;
}

bool has_locked_field_prefix(const RequestedConfig & base, std::string_view prefix) noexcept {
    for (const auto & kv : base.field_intents) {
        if (kv.second.intent_state != ValueIntentState::Unset &&
            is_explicit_lock_source(kv.second.source) &&
            kv.first.size() > prefix.size() &&
            kv.first.compare(0u, prefix.size(), prefix) == 0) {
            return true;
        }
    }
    return false;
}

bool has_locked_pass_directive(const RequestedConfig & base, PassId pid, bool want_enable) noexcept {
    if (const auto pit = base.pass_directive_provenance.find(pid);
        pit != base.pass_directive_provenance.end() && is_explicit_lock_source(pit->second.source)) {
        return pit->second.is_enable == want_enable;
    }
    return has_untracked_explicit_pass_directive(base, pid, want_enable);
}

// True when `pid` has an explicit CLI/config-file/config-dir lock that represents ACTIVE usage
// (explicitly ignoring benign OFF control settings such as mode="off", pages=0, dir="").
bool has_any_locked_pass_usage(const RequestedConfig & base, PassId pid) noexcept {
    if (has_locked_pass_directive(base, pid, /*want_enable=*/true)) {
        return true;
    }
    if (const auto * desc = find_pass_descriptor(pid); desc != nullptr) {
        const std::string prefix = "pass." + std::string(desc->canonical_name) + ".";
        for (const auto & kv : base.field_intents) {
            if (kv.second.intent_state == ValueIntentState::Unset ||
                !is_explicit_lock_source(kv.second.source)) {
                continue;
            }
            if (kv.first.size() <= prefix.size() ||
                kv.first.compare(0u, prefix.size(), prefix) != 0) {
                continue;
            }
            const std::string_view key_sv(kv.first.data() + prefix.size(),
                                          kv.first.size() - prefix.size());
            if (is_benign_off_field_val(pid, key_sv, kv.second.resolved_literal)) {
                continue;
            }
            return true;
        }
    }
    return false;
}

bool has_locked_other_active_field_in_pass(const RequestedConfig & base,
                                           PassId pid,
                                           std::string_view exclude_key) noexcept {
    const auto * desc = find_pass_descriptor(pid);
    if (!desc) {
        return false;
    }
    const std::string prefix = "pass." + std::string(desc->canonical_name) + ".";
    for (const auto & kv : base.field_intents) {
        if (kv.second.intent_state == ValueIntentState::Unset ||
            !is_explicit_lock_source(kv.second.source)) {
            continue;
        }
        if (kv.first.size() <= prefix.size() ||
            kv.first.compare(0u, prefix.size(), prefix) != 0) {
            continue;
        }
        const std::string_view key_sv(kv.first.data() + prefix.size(),
                                      kv.first.size() - prefix.size());
        if (key_sv == exclude_key || is_benign_off_field_val(pid, key_sv, kv.second.resolved_literal)) {
            continue;
        }
        return true;
    }
    return false;
}

// Unified correlated control-field impact map: checks whether applying a load-stage
// [rule.set.*] action would invalidate or override any higher-precedence explicit lock
// on a correlated child/parent field, pass directive, or upstream CLI flag.
bool has_correlated_explicit_lock(const RequestedConfig & base,
                                  const ExecutionFacts & facts,
                                  const std::string & qualified_key,
                                  std::string_view canonical_literal) noexcept {
    const bool has_explicit_spec = !base.explicit_spec_type.empty() || !base.explicit_spec_types.empty();
    const bool explicit_spec_none =
        (base.explicit_spec_type == "none" || base.explicit_spec_type == "off");
    const bool has_explicit_draft = has_explicit_draft_lock(base, facts);
    const bool has_explicit_kv_type =
        !base.explicit_cache_type_k.empty() || !base.explicit_cache_type_v.empty();
    const bool has_quantized_kv_type =
        (!base.explicit_cache_type_k.empty() && !is_exact_kv_cache_type_str(base.explicit_cache_type_k)) ||
        (!base.explicit_cache_type_v.empty() && !is_exact_kv_cache_type_str(base.explicit_cache_type_v));

    std::string lit;

    // 1. Upstream CLI -md / --spec-type lock spec.auto_select.mode & spec.runtime_control symmetrically.
    if (qualified_key == "pass.spec.auto_select.mode") {
        if (has_explicit_spec || has_explicit_draft) {
            return true;
        }
        if (canonical_literal == "off" && has_any_locked_pass_usage(base, PassId::SpecRuntimeControl)) {
            return true;
        }
    }
    if (explicit_spec_none && qualified_key.rfind("pass.spec.runtime_control.", 0u) == 0u &&
        canonical_literal != "off") {
        return true;
    }

    // 2. Upstream CLI -ctk / -ctv protect kv.tiered_m3 and incompatible KV mode transitions symmetrically.
    if (has_explicit_kv_type) {
        if (qualified_key.rfind("pass.kv.tiered_m3.", 0u) == 0u) {
            return true;
        }
        if (qualified_key == "pass.cap.joint_solver.kv_offload_mode" && canonical_literal == "b2_paged") {
            return true;
        }
        if (qualified_key == "pass.cap.joint_solver.kv_auto_exact" &&
            canonical_literal == "true" && has_quantized_kv_type) {
            return true;
        }
    }

    // 3. moe.async_pipeline: overlap="off" forces h2d/dual_branch/siblings off; reverse lock when overlap="off" is locked.
    if (qualified_key == "pass.moe.async_pipeline.overlap" && canonical_literal == "off") {
        if (has_locked_active_field(base, "pass.moe.async_pipeline.h2d") ||
            has_locked_active_field(base, "pass.moe.async_pipeline.dual_branch") ||
            has_locked_other_active_field_in_pass(base, PassId::MoeAsyncPipeline, "overlap") ||
            has_locked_pass_directive(base, PassId::MoeAsyncPipeline, /*want_enable=*/true)) {
            return true;
        }
    }
    if ((qualified_key == "pass.moe.async_pipeline.h2d" ||
         qualified_key == "pass.moe.async_pipeline.dual_branch") &&
        canonical_literal != "off") {
        if (has_locked_field(base, "pass.moe.async_pipeline.overlap", &lit) && lit == "off") {
            return true;
        }
    }

    // 4. moe.paged_pool: slot_pool="off" disables slot_class_weights & slot_pool_stats_out.
    if (qualified_key == "pass.moe.paged_pool.slot_pool" && canonical_literal == "off") {
        if (has_locked_field(base, "pass.moe.paged_pool.slot_class_weights") ||
            has_locked_field(base, "obs.telemetry.slot_pool_stats_out") ||
            has_locked_pass_directive(base, PassId::MoePagedPool, /*want_enable=*/true)) {
            return true;
        }
    }

    // 5. io.storage_engine: parent-off disables child locks.
    if (qualified_key == "pass.io.storage_engine.io_engine" && canonical_literal == "pread") {
        if (has_locked_field(base, "pass.io.storage_engine.io_uring_qd") ||
            has_locked_active_field(base, "pass.io.storage_engine.io_uring_direct_slots", "0")) {
            return true;
        }
    }
    if (qualified_key == "pass.io.storage_engine.direct_io" && canonical_literal == "off") {
        if (has_locked_active_field(base, "pass.io.storage_engine.io_uring_direct_slots", "0") ||
            has_locked_active_field(base, "pass.io.storage_engine.prefetch_direct", "off")) {
            return true;
        }
    }
    if (qualified_key == "pass.io.storage_engine.aos_cache" && canonical_literal == "off") {
        if (has_locked_active_field(base, "pass.io.storage_engine.aos_verify", "off")) {
            return true;
        }
    }
    if (qualified_key == "pass.io.storage_engine.nonexpert_pack" && canonical_literal == "off") {
        if (has_locked_active_field(base, "pass.io.storage_engine.nonexpert_pack_madv_seq", "false")) {
            return true;
        }
    }

    // 6. cap.joint_solver.kv_offload_mode <-> kv.tiered_m3 / kv.warm_cache / kv.disk_spill / kv.streaming_qsa.
    if (qualified_key == "pass.cap.joint_solver.kv_offload_mode") {
        if (canonical_literal == "tier_a" || canonical_literal == "off" || canonical_literal == "b1_hybrid") {
            if (has_any_locked_pass_usage(base, PassId::KvTieredM3) ||
                has_any_locked_pass_usage(base, PassId::KvWarmCache) ||
                has_any_locked_pass_usage(base, PassId::KvDiskSpill) ||
                has_any_locked_pass_usage(base, PassId::KvStreamingQsa)) {
                return true;
            }
        } else if (canonical_literal == "b2_paged") {
            if (has_any_locked_pass_usage(base, PassId::KvStreamingQsa) ||
                has_locked_pass_directive(base, PassId::KvTieredM3, /*want_enable=*/false) ||
                (has_locked_field(base, "pass.kv.tiered_m3.cold_dtype", &lit) && lit == "off") ||
                (has_locked_field(base, "pass.cap.joint_solver.kv_auto_exact", &lit) && lit == "true")) {
                return true;
            }
        }
    }

    // 7. kv.tiered_m3 / kv.warm_cache / kv.disk_spill / kv.streaming_qsa / kv.elastic_tail mutual locks.
    if (qualified_key == "pass.kv.tiered_m3.cold_dtype" && canonical_literal == "off") {
        if (has_any_locked_pass_usage(base, PassId::KvWarmCache) ||
            has_any_locked_pass_usage(base, PassId::KvDiskSpill)) {
            return true;
        }
    }
    if ((qualified_key == "pass.kv.tiered_m3.cold_dtype" && canonical_literal != "off") ||
        (qualified_key == "pass.kv.tiered_m3.sparse" && canonical_literal == "true")) {
        if ((has_locked_field(base, "pass.cap.joint_solver.kv_offload_mode", &lit) &&
             (lit == "tier_a" || lit == "off" || lit == "b1_hybrid")) ||
            (has_locked_field(base, "pass.cap.joint_solver.kv_auto_exact", &lit) && lit == "true") ||
            has_any_locked_pass_usage(base, PassId::KvStreamingQsa) ||
            has_any_locked_pass_usage(base, PassId::KvElasticTail)) {
            return true;
        }
    }
    if (qualified_key.rfind("pass.kv.warm_cache.", 0u) == 0u &&
        !(qualified_key == "pass.kv.warm_cache.pages" &&
          (canonical_literal == "0" || canonical_literal == "off"))) {
        if (has_locked_pass_directive(base, PassId::KvTieredM3, /*want_enable=*/false) ||
            (has_locked_field(base, "pass.kv.tiered_m3.cold_dtype", &lit) && lit == "off") ||
            (has_locked_field(base, "pass.cap.joint_solver.kv_offload_mode", &lit) &&
             (lit == "tier_a" || lit == "off" || lit == "b1_hybrid")) ||
            (has_locked_field(base, "pass.cap.joint_solver.kv_auto_exact", &lit) && lit == "true") ||
            has_any_locked_pass_usage(base, PassId::KvStreamingQsa)) {
            return true;
        }
    }
    if (qualified_key == "pass.kv.streaming_qsa.mode" && canonical_literal != "off") {
        if ((has_locked_field(base, "pass.cap.joint_solver.kv_offload_mode", &lit) && lit != "auto") ||
            has_any_locked_pass_usage(base, PassId::KvTieredM3) ||
            has_any_locked_pass_usage(base, PassId::KvWarmCache) ||
            has_any_locked_pass_usage(base, PassId::KvElasticTail)) {
            return true;
        }
    }
    if (qualified_key == "pass.kv.elastic_tail.borrow" && canonical_literal != "off") {
        if (has_any_locked_pass_usage(base, PassId::KvTieredM3) ||
            has_any_locked_pass_usage(base, PassId::KvStreamingQsa)) {
            return true;
        }
    }

    // 8. cap.joint_solver.kv_auto_exact=true <-> explicit lossy KV or explicit Cold-CPU (both directions!).
    if (qualified_key == "pass.cap.joint_solver.kv_auto_exact" && canonical_literal == "true") {
        if ((has_locked_field(base, "pass.kv.tiered_m3.cold_dtype", &lit) && lit != "off") ||
            (has_locked_field(base, "pass.kv.tiered_m3.sparse", &lit) && lit == "true") ||
            has_any_locked_pass_usage(base, PassId::KvWarmCache) ||
            has_locked_pass_directive(base, PassId::KvTieredM3, /*want_enable=*/true) ||
            (has_locked_field(base, "pass.moe.cold_cpu.mode", &lit) && lit == "on") ||
            has_locked_pass_directive(base, PassId::MoeColdCpu, /*want_enable=*/true)) {
            return true;
        }
    }
    if (qualified_key == "pass.moe.cold_cpu.mode" && canonical_literal == "on") {
        if (has_locked_field(base, "pass.cap.joint_solver.kv_auto_exact", &lit) && lit == "true") {
            return true;
        }
    }

    // 9. Whole-pass primary control OFF must not invalidate explicitly locked sibling parameters of the same pass.
    if (qualified_key == "pass.moe.cold_cpu.mode" && canonical_literal == "off" &&
        has_locked_other_active_field_in_pass(base, PassId::MoeColdCpu, "mode")) {
        return true;
    }
    if (qualified_key == "pass.kv.warm_cache.pages" &&
        (canonical_literal == "0" || canonical_literal == "off") &&
        has_locked_other_active_field_in_pass(base, PassId::KvWarmCache, "pages")) {
        return true;
    }
    if (qualified_key == "pass.kv.disk_spill.dir" && canonical_literal.empty() &&
        has_locked_other_active_field_in_pass(base, PassId::KvDiskSpill, "dir")) {
        return true;
    }
    if (qualified_key == "pass.kv.streaming_qsa.mode" && canonical_literal == "off" &&
        has_locked_other_active_field_in_pass(base, PassId::KvStreamingQsa, "mode")) {
        return true;
    }
    if (qualified_key == "pass.kv.elastic_tail.borrow" && canonical_literal == "off" &&
        has_locked_other_active_field_in_pass(base, PassId::KvElasticTail, "borrow")) {
        return true;
    }
    if (qualified_key == "pass.guard.desktop_vram.guard" && canonical_literal == "off" &&
        has_locked_field(base, "pass.guard.desktop_vram.max_pct")) {
        return true;
    }
    if (qualified_key == "pass.spec.runtime_control.adaptive_d" && canonical_literal == "off" &&
        (has_locked_field(base, "pass.spec.runtime_control.adaptive_policy") ||
         has_locked_field(base, "pass.spec.runtime_control.adaptive_cap_d"))) {
        return true;
    }
    if (qualified_key == "pass.sched.slot_batching.expert_aware" && canonical_literal == "off" &&
        (has_locked_field(base, "pass.sched.slot_batching.max_decode_batch") ||
         has_locked_field(base, "pass.sched.slot_batching.cluster_quantum") ||
         has_locked_field(base, "pass.sched.slot_batching.max_wait") ||
         has_locked_field(base, "pass.sched.slot_batching.max_prefill_wait"))) {
        return true;
    }

    return false;
}

// Checks whether a pass already carries an explicit CLI/config-file lock (pass directive or control field).
bool is_pass_explicitly_locked(const RequestedConfig & base,
                               const ExecutionFacts & facts,
                               PassId pid,
                               bool want_enable) noexcept {
    if (const auto pit = base.pass_directive_provenance.find(pid);
        pit != base.pass_directive_provenance.end() && is_explicit_lock_source(pit->second.source)) {
        return true;
    }
    if (has_untracked_explicit_pass_directive(base, pid, /*want_enable=*/true) ||
        has_untracked_explicit_pass_directive(base, pid, /*want_enable=*/false)) {
        return true;
    }

    // Upstream CLI --spec-type or explicit -md/--spec-draft-model locks spec.auto_select.
    const bool has_explicit_spec = !base.explicit_spec_type.empty() || !base.explicit_spec_types.empty();
    const bool explicit_spec_none =
        (base.explicit_spec_type == "none" || base.explicit_spec_type == "off");
    const bool has_explicit_draft = has_explicit_draft_lock(base, facts);
    if ((has_explicit_spec || has_explicit_draft) && pid == PassId::SpecAutoSelect) {
        return true;
    }
    if (want_enable && explicit_spec_none && pid == PassId::SpecRuntimeControl) {
        return true;
    }

    // Upstream CLI -ctk / -ctv locks kv.tiered_m3 against rule override.
    if (pid == PassId::KvTieredM3 &&
        (!base.explicit_cache_type_k.empty() || !base.explicit_cache_type_v.empty())) {
        return true;
    }

    // When a rule tries to DISABLE a pass, ANY explicit CLI/config-file parameter under that pass
    // or any dependent pass pruned by disabling it locks it.
    if (!want_enable) {
        if (const auto * desc = find_pass_descriptor(pid); desc != nullptr) {
            const std::string prefix = "pass." + std::string(desc->canonical_name) + ".";
            if (has_locked_field_prefix(base, prefix)) {
                return true;
            }
        }
        if (pid == PassId::MoePagedPool) {
            if (has_any_locked_pass_usage(base, PassId::MoeVramPolicy) ||
                has_any_locked_pass_usage(base, PassId::MoeColdCpu) ||
                has_any_locked_pass_usage(base, PassId::MoeAsyncPipeline) ||
                has_any_locked_pass_usage(base, PassId::KvElasticTail)) {
                return true;
            }
        } else if (pid == PassId::KvTieredM3) {
            if (has_any_locked_pass_usage(base, PassId::KvWarmCache) ||
                has_any_locked_pass_usage(base, PassId::KvDiskSpill)) {
                return true;
            }
        } else if (pid == PassId::SpecAutoSelect) {
            if (has_any_locked_pass_usage(base, PassId::SpecRuntimeControl)) {
                return true;
            }
        }
    }

    std::string lit;
    switch (pid) {
        case PassId::MoeColdCpu:
            if (has_locked_field(base, "pass.moe.cold_cpu.mode", &lit)) {
                return true;
            }
            if (want_enable &&
                has_locked_field(base, "pass.cap.joint_solver.kv_auto_exact", &lit) && lit == "true") {
                return true;
            }
            break;
        case PassId::MoePagedPool:
            if (has_locked_field(base, "pass.moe.paged_pool.slot_pool", &lit)) {
                return true;
            }
            break;
        case PassId::MoeVramPolicy:
            if (has_locked_field(base, "pass.moe.vram_policy.policy", &lit)) {
                return true;
            }
            break;
        case PassId::MoeAsyncPipeline:
            if (has_locked_field(base, "pass.moe.async_pipeline.overlap", &lit) ||
                has_locked_field(base, "pass.moe.async_pipeline.h2d", &lit) ||
                has_locked_field(base, "pass.moe.async_pipeline.dual_branch", &lit)) {
                return true;
            }
            break;
        case PassId::IoStorageEngine:
            if (has_locked_field(base, "pass.io.storage_engine.io_engine", &lit) ||
                has_locked_field(base, "pass.io.storage_engine.direct_io", &lit)) {
                return true;
            }
            break;
        case PassId::KvTieredM3:
            if (has_locked_field(base, "pass.kv.tiered_m3.cold_dtype", &lit) ||
                has_locked_field(base, "pass.kv.tiered_m3.sparse", &lit) ||
                has_locked_field(base, "pass.kv.tiered_m3.exec", &lit) ||
                has_locked_field(base, "pass.kv.tiered_m3.hot_pages", &lit)) {
                return true;
            }
            if (has_locked_field(base, "pass.cap.joint_solver.kv_offload_mode", &lit) && lit != "auto") {
                return true;
            }
            if (want_enable &&
                ((has_locked_field(base, "pass.cap.joint_solver.kv_auto_exact", &lit) && lit == "true") ||
                 has_any_locked_pass_usage(base, PassId::KvStreamingQsa))) {
                return true;
            }
            break;
        case PassId::KvWarmCache:
            if (has_locked_field(base, "pass.kv.warm_cache.pages", &lit) ||
                has_locked_field(base, "pass.kv.warm_cache.lag1", &lit) ||
                has_locked_field(base, "pass.kv.warm_cache.dtype", &lit)) {
                return true;
            }
            if (want_enable &&
                ((has_locked_field(base, "pass.cap.joint_solver.kv_auto_exact", &lit) && lit == "true") ||
                 (has_locked_field(base, "pass.cap.joint_solver.kv_offload_mode", &lit) &&
                  (lit == "tier_a" || lit == "off" || lit == "b1_hybrid")) ||
                 has_any_locked_pass_usage(base, PassId::KvStreamingQsa))) {
                return true;
            }
            break;
        case PassId::KvDiskSpill:
            if (has_locked_field(base, "pass.kv.disk_spill.dir", &lit) ||
                has_locked_field(base, "pass.kv.disk_spill.budget", &lit)) {
                return true;
            }
            break;
        case PassId::KvStreamingQsa:
            if (has_locked_field(base, "pass.kv.streaming_qsa.mode", &lit)) {
                return true;
            }
            if (want_enable &&
                ((has_locked_field(base, "pass.cap.joint_solver.kv_offload_mode", &lit) && lit != "auto") ||
                 has_any_locked_pass_usage(base, PassId::KvTieredM3) ||
                 has_any_locked_pass_usage(base, PassId::KvWarmCache) ||
                 has_any_locked_pass_usage(base, PassId::KvElasticTail))) {
                return true;
            }
            break;
        case PassId::KvElasticTail:
            if (has_locked_field(base, "pass.kv.elastic_tail.borrow", &lit)) {
                return true;
            }
            if (want_enable &&
                (has_any_locked_pass_usage(base, PassId::KvTieredM3) ||
                 has_any_locked_pass_usage(base, PassId::KvStreamingQsa))) {
                return true;
            }
            break;
        case PassId::SpecAutoSelect:
            if (has_locked_field(base, "pass.spec.auto_select.mode", &lit)) {
                return true;
            }
            break;
        case PassId::SpecRuntimeControl:
            if (has_locked_field(base, "pass.spec.runtime_control.concurrency_gate", &lit) ||
                has_locked_field(base, "pass.spec.runtime_control.adaptive_d", &lit)) {
                return true;
            }
            break;
        case PassId::SchedSlotBatching:
            if (has_locked_field(base, "pass.sched.slot_batching.mixed_prefill_cap", &lit) ||
                has_locked_field(base, "pass.sched.slot_batching.expert_aware", &lit)) {
                return true;
            }
            break;
        case PassId::BackendKernelTuning:
            if (has_locked_field(base, "pass.backend.kernel_tuning.hip_rdna3_mmvq_mode", &lit) ||
                has_locked_field(base, "pass.backend.kernel_tuning.vk_inkling2_fusion", &lit) ||
                has_locked_field(base, "pass.backend.kernel_tuning.vk_mmid_small_batch", &lit)) {
                return true;
            }
            break;
        default:
            break;
    }
    return false;
}

bool is_field_explicitly_locked(const RequestedConfig & base,
                                const ExecutionFacts & facts,
                                PassId pid,
                                std::string_view key,
                                const TomlValue & value,
                                std::string_view canonical_literal,
                                const std::string & qualified_key) noexcept {
    // 1. Direct field lock strictly inspects real provenance when present (so Env never acts as CLI lock).
    if (const auto it = base.field_intents.find(qualified_key); it != base.field_intents.end()) {
        if (it->second.intent_state != ValueIntentState::Unset &&
            is_explicit_lock_source(it->second.source)) {
            return true;
        }
    } else {
        // Fallback ONLY for programmatic callers that populated upstream CLI fields without field_intents.
        if (qualified_key == "pass.guard.device_placement.ngl" && base.explicit_ngl.has_value()) {
            return true;
        }
        if (qualified_key == "pass.guard.device_placement.flash_attn" &&
            base.explicit_flash_attn.has_value() && !base.explicit_flash_attn->empty()) {
            return true;
        }
        if (qualified_key == "pass.guard.device_placement.tensor_split" &&
            !base.explicit_tensor_split.empty()) {
            return true;
        }
    }

    // 2. Correlated control-field / parent-child / upstream CLI locks.
    if (has_correlated_explicit_lock(base, facts, qualified_key, canonical_literal)) {
        return true;
    }

    // 3. Explicit CLI/config-file pass directive lock (-pass locks all its fields;
    //    +pass locks control fields against disabling values).
    ControlFieldIntent ctrl_intent = ControlFieldIntent::None;
    const auto * desc = find_pass_descriptor(pid);
    const std::string tname = desc ? ("pass." + std::string(desc->canonical_name)) : std::string{};
    const auto ctrl_pid = classify_pass_control_field(tname, key, value, ctrl_intent);
    const bool disables_target =
        (ctrl_intent == ControlFieldIntent::Disable) ||
        is_rule_param_contradicting_enable(pid, key, canonical_literal);

    if (const auto pit = base.pass_directive_provenance.find(pid);
        pit != base.pass_directive_provenance.end() &&
        is_explicit_lock_source(pit->second.source)) {
        if (!pit->second.is_enable) {
            return true;
        }
        if (pit->second.is_enable && disables_target) {
            return true;
        }
    }
    if (has_untracked_explicit_pass_directive(base, pid, /*want_enable=*/false)) {
        return true;
    }
    if (has_untracked_explicit_pass_directive(base, pid, /*want_enable=*/true) && disables_target) {
        return true;
    }
    if (ctrl_pid.has_value() && *ctrl_pid != pid) {
        if (has_locked_pass_directive(base, *ctrl_pid, /*want_enable=*/true) &&
            ctrl_intent == ControlFieldIntent::Disable) {
            return true;
        }
        if (has_locked_pass_directive(base, *ctrl_pid, /*want_enable=*/false) &&
            (ctrl_intent == ControlFieldIntent::Enable || ctrl_intent == ControlFieldIntent::Auto)) {
            return true;
        }
    }
    return false;
}

bool compiled_expr_ast_equals(const CompiledRuleExpr & a, const CompiledRuleExpr & b) noexcept {
    if (a.stage != b.stage || a.root_index != b.root_index ||
        a.ast_depth != b.ast_depth || a.nodes.size() != b.nodes.size()) {
        return false;
    }
    for (std::size_t i = 0u; i < a.nodes.size(); ++i) {
        const auto & na = a.nodes[i];
        const auto & nb = b.nodes[i];
        if (na.op != nb.op || na.result_type != nb.result_type ||
            na.lhs != nb.lhs || na.rhs != nb.rhs ||
            na.bool_val != nb.bool_val || na.int_val != nb.int_val ||
            na.float_val != nb.float_val || na.str_val != nb.str_val ||
            na.field_kind != nb.field_kind || na.list_elem_type != nb.list_elem_type ||
            na.list_bools != nb.list_bools || na.list_ints != nb.list_ints ||
            na.list_floats != nb.list_floats || na.list_strings != nb.list_strings) {
            return false;
        }
    }
    return true;
}

const char * runtime_outcome_name(RuntimeRuleOutcomeCode code) noexcept {
    switch (code) {
        case RuntimeRuleOutcomeCode::Committed:                  return "committed";
        case RuntimeRuleOutcomeCode::SuppressedByLock:           return "suppressed_by_lock";
        case RuntimeRuleOutcomeCode::SuppressedByCooldown:       return "suppressed_by_cooldown";
        case RuntimeRuleOutcomeCode::RejectedReloadRequired:     return "rejected_reload_required";
        case RuntimeRuleOutcomeCode::RejectedConflict:           return "rejected_conflict";
        case RuntimeRuleOutcomeCode::RejectedWriteInProgress:    return "rejected_write_in_progress";
        case RuntimeRuleOutcomeCode::RejectedMixedSafepoint:     return "rejected_mixed_safepoint";
        case RuntimeRuleOutcomeCode::RejectedSyntaxError:        return "rejected_syntax_error";
        case RuntimeRuleOutcomeCode::AbortedInstanceUnavailable: return "aborted_instance_unavailable";
    }
    return "unknown";
}

const char * telemetry_reject_detail(RuntimeRuleOutcomeCode outcome, TelemetryRejectReason reason) noexcept {
    switch (reason) {
        case TelemetryRejectReason::None:
            return (outcome == RuntimeRuleOutcomeCode::Committed) ? "applied" : "";
        case TelemetryRejectReason::InstanceUnavailable:   return "target instance is unavailable";
        case TelemetryRejectReason::WriteInProgress:       return "pending_operator_write";
        case TelemetryRejectReason::SafepointNotReady:     return "compute graph or async I/O not idle at safe epoch";
        case TelemetryRejectReason::PassInactive:          return "target_not_whitelisted_or_inactive";
        case TelemetryRejectReason::FieldNotWhitelisted:   return "field is not enabled in the live runtime hot-switch whitelist";
        case TelemetryRejectReason::RequiresReload:        return "parameter requires context or model reload";
        case TelemetryRejectReason::MixedSafepoint:        return "runtime rule patch cannot mix different safepoint granularities";
        case TelemetryRejectReason::InvalidValue:          return "invalid parameter value in runtime rule";
        case TelemetryRejectReason::UnknownKey:            return "unknown parameter in runtime rule";
        case TelemetryRejectReason::HardwareClampConflict: return "runtime rule cannot raise mixed_prefill_cap above hardware effective_max_ubatch";
        case TelemetryRejectReason::LockedByOperator:      return "operator_lock_active";
        case TelemetryRejectReason::CooldownActive:        return "cooldown_active";
        case TelemetryRejectReason::EqualPriorityConflict: return "equal_priority_runtime_rule_conflict";
        case TelemetryRejectReason::UnknownEvent:               return "unknown_runtime_control_event";
        case TelemetryRejectReason::NonFiniteTelemetry:         return "non_finite_runtime_telemetry";
        case TelemetryRejectReason::RuntimePassToggleForbidden: return "runtime_pass_toggle_forbidden";
    }
    return "";
}

bool is_non_bypassable_pass_token(std::string_view tok) noexcept {
    std::string_view clean = tok;
    if (!clean.empty() && (clean.front() == '-' || clean.front() == '+')) {
        clean.remove_prefix(1u);
    }
    if (const auto * desc = find_pass_descriptor(clean); desc != nullptr) {
        return desc->is_non_bypassable_core;
    }
    return clean.rfind("guard.", 0u) == 0u || clean == "cap.joint_solver";
}

} // namespace

const char * rule_stage_name(RuleStage stage) noexcept {
    switch (stage) {
        case RuleStage::Load:    return "load";
        case RuleStage::Runtime: return "runtime";
    }
    return "unknown";
}

const char * rule_expr_type_name(RuleExprType type) noexcept {
    switch (type) {
        case RuleExprType::Bool:    return "bool";
        case RuleExprType::Int64:   return "int64";
        case RuleExprType::Float64: return "float64";
        case RuleExprType::String:  return "string";
    }
    return "unknown";
}

const std::vector<RuleFieldDescriptor> & rule_field_registry() {
    static const std::vector<RuleFieldDescriptor> kFields = {
        // Static pre-load facts (load + runtime)
        {"facts.backend",                    RuleFieldKind::FactsBackend,                    RuleExprType::String,  false},
        {"facts.topology",                   RuleFieldKind::FactsTopology,                   RuleExprType::String,  false},
        {"facts.env_class",                  RuleFieldKind::FactsEnvClass,                   RuleExprType::String,  false},
        {"facts.is_uma",                     RuleFieldKind::FactsIsUma,                      RuleExprType::Bool,    false},
        {"facts.is_adreno",                  RuleFieldKind::FactsIsAdreno,                   RuleExprType::Bool,    false},
        {"facts.gpu_count",                  RuleFieldKind::FactsGpuCount,                   RuleExprType::Int64,   false},
        {"facts.ppr_experts_enabled",        RuleFieldKind::FactsPprExpertsEnabled,          RuleExprType::Bool,    false},
        {"facts.model_arch",                 RuleFieldKind::FactsModelArch,                  RuleExprType::String,  false},
        {"facts.is_moe",                     RuleFieldKind::FactsIsMoe,                      RuleExprType::Bool,    false},
        {"facts.sparsity_class",             RuleFieldKind::FactsSparsityClass,              RuleExprType::String,  false},
        {"facts.n_layer_logical",            RuleFieldKind::FactsNLayerLogical,              RuleExprType::Int64,   false},
        {"facts.n_expert",                   RuleFieldKind::FactsNExpert,                    RuleExprType::Int64,   false},
        {"facts.n_expert_used",              RuleFieldKind::FactsNExpertUsed,                RuleExprType::Int64,   false},
        {"facts.n_layer_nextn",              RuleFieldKind::FactsNLayerNextn,                RuleExprType::Int64,   false},
        {"facts.has_native_sparse_qsa",      RuleFieldKind::FactsHasNativeSparseQsa,         RuleExprType::Bool,    false},
        {"facts.n_parallel",                 RuleFieldKind::FactsNParallel,                  RuleExprType::Int64,   false},
        {"facts.n_ctx_total",                RuleFieldKind::FactsNCtxTotal,                  RuleExprType::Int64,   false},
        {"facts.n_batch",                    RuleFieldKind::FactsNBatch,                     RuleExprType::Int64,   false},
        {"facts.n_ubatch",                   RuleFieldKind::FactsNUbatch,                    RuleExprType::Int64,   false},
        {"facts.has_multimodal",             RuleFieldKind::FactsHasMultimodal,              RuleExprType::Bool,    false},
        {"facts.vram_total_mib",             RuleFieldKind::FactsVramTotalMib,               RuleExprType::Int64,   false},
        {"facts.vram_free_mib",              RuleFieldKind::FactsVramFreeMib,                RuleExprType::Int64,   false},
        {"facts.host_ram_total_mib",         RuleFieldKind::FactsHostRamTotalMib,            RuleExprType::Int64,   false},
        {"facts.host_ram_avail_mib",         RuleFieldKind::FactsHostRamAvailMib,            RuleExprType::Int64,   false},
        {"facts.os",                         RuleFieldKind::FactsOs,                         RuleExprType::String,  false},
        {"facts.uma_platform",               RuleFieldKind::FactsUmaPlatform,                RuleExprType::String,  false},
        {"facts.strict_exact",               RuleFieldKind::FactsStrictExact,                RuleExprType::Bool,    false},
        // Runtime telemetry (runtime only)
        {"telemetry.active_generating_slots",    RuleFieldKind::TelemetryActiveGeneratingSlots,    RuleExprType::Int64,   true},
        {"telemetry.active_prefill_slots",       RuleFieldKind::TelemetryActivePrefillSlots,       RuleExprType::Int64,   true},
        {"telemetry.active_total_slots",         RuleFieldKind::TelemetryActiveTotalSlots,         RuleExprType::Int64,   true},
        {"telemetry.queued_tasks",               RuleFieldKind::TelemetryQueuedTasks,              RuleExprType::Int64,   true},
        {"telemetry.kv_cache_usage_pct",         RuleFieldKind::TelemetryKvCacheUsagePct,          RuleExprType::Float64, true},
        {"telemetry.spec_accept_rate",           RuleFieldKind::TelemetrySpecAcceptRate,           RuleExprType::Float64, true},
        {"telemetry.spec_draft_steps",           RuleFieldKind::TelemetrySpecDraftSteps,           RuleExprType::Int64,   true},
        {"telemetry.mixed_prefill_capped_iters", RuleFieldKind::TelemetryMixedPrefillCappedIters,  RuleExprType::Int64,   true},
        {"telemetry.max_slot_wait_age",          RuleFieldKind::TelemetryMaxSlotWaitAge,           RuleExprType::Int64,   true},
        {"telemetry.safe_epoch_step",            RuleFieldKind::TelemetrySafeEpochStep,            RuleExprType::Int64,   true},
    };
    return kFields;
}

const RuleFieldDescriptor * find_rule_field(std::string_view field_name) noexcept {
    for (const auto & desc : rule_field_registry()) {
        if (desc.name == field_name) {
            return &desc;
        }
    }
    return nullptr;
}

bool compile_rule_expression(std::string_view expr_text,
                             RuleStage stage,
                             const std::string & source_file,
                             std::uint32_t line,
                             std::uint32_t col,
                             CompiledRuleExpr & out_compiled,
                             std::vector<ParseDiagnostic> & out_diags) {
    out_compiled = CompiledRuleExpr{};
    out_compiled.source_expr = std::string(expr_text);
    out_compiled.stage = stage;

    std::vector<ExprToken> tokens;
    if (!lex_rule_expression(expr_text, stage, source_file, line, col, tokens, out_diags)) {
        return false;
    }

    RuleExprParser parser(tokens, source_file, line, col, out_compiled, out_diags);
    if (!parser.parse()) {
        out_compiled = CompiledRuleExpr{};
        return false;
    }
    return true;
}

bool compile_toml_rule_block(const TomlRuleBlock & block,
                             const std::string & source_file,
                             CompiledRule & out_rule,
                             std::vector<ParseDiagnostic> & out_diags) {
    out_rule = CompiledRule{};
    out_rule.source_file = source_file;
    out_rule.line = block.line;
    out_rule.col = block.col;

    // 1. Validate required 'name'
    const auto name_it = block.entries.find("name");
    if (name_it == block.entries.end()) {
        push_rule_diag(out_diags, source_file, block.line, block.col, "invalid_rule",
                       "[[rule]] requires a non-empty 'name' string");
        return false;
    }
    if (!std::holds_alternative<std::string>(name_it->second.value) ||
        name_it->second.quote_kind == StringQuoteKind::UnquotedLegacy) {
        push_rule_diag(out_diags, source_file, name_it->second.line, name_it->second.col, "invalid_value_type",
                       "[[rule]].name must be a quoted string");
        return false;
    }
    const std::string & rname = std::get<std::string>(name_it->second.value);
    if (rname.empty() || rname.size() > kMaxRuleNameBytes) {
        push_rule_diag(out_diags, source_file, name_it->second.line, name_it->second.col, "invalid_rule",
                       "[[rule]].name must be 1.." + std::to_string(kMaxRuleNameBytes) + " bytes");
        return false;
    }
    out_rule.name = rname;

    // 2. Validate required 'stage' ("load" | "runtime")
    const auto stage_it = block.entries.find("stage");
    if (stage_it == block.entries.end()) {
        push_rule_diag(out_diags, source_file, block.line, block.col, "invalid_rule",
                       "[[rule]] '" + rname + "' requires 'stage' (\"load\" or \"runtime\")");
        return false;
    }
    if (!std::holds_alternative<std::string>(stage_it->second.value) ||
        stage_it->second.quote_kind == StringQuoteKind::UnquotedLegacy) {
        push_rule_diag(out_diags, source_file, stage_it->second.line, stage_it->second.col, "invalid_value_type",
                       "[[rule]].stage must be a quoted string (\"load\" or \"runtime\")");
        return false;
    }
    const std::string & stage_str = std::get<std::string>(stage_it->second.value);
    if (stage_str == "load") {
        out_rule.stage = RuleStage::Load;
    } else if (stage_str == "runtime") {
        out_rule.stage = RuleStage::Runtime;
    } else {
        push_rule_diag(out_diags, source_file, stage_it->second.line, stage_it->second.col, "invalid_rule",
                       "[[rule]].stage must be \"load\" or \"runtime\", got '" + stage_str + "'");
        return false;
    }

    // 3. Validate required 'when' expression
    const auto when_it = block.entries.find("when");
    if (when_it == block.entries.end()) {
        push_rule_diag(out_diags, source_file, block.line, block.col, "invalid_rule",
                       "[[rule]] '" + rname + "' requires a non-empty 'when' expression");
        return false;
    }
    if (!std::holds_alternative<std::string>(when_it->second.value) ||
        when_it->second.quote_kind == StringQuoteKind::UnquotedLegacy) {
        push_rule_diag(out_diags, source_file, when_it->second.line, when_it->second.col, "invalid_value_type",
                       "[[rule]].when must be a quoted string expression");
        return false;
    }
    const std::string & when_str = std::get<std::string>(when_it->second.value);
    if (when_str.empty()) {
        push_rule_diag(out_diags, source_file, when_it->second.line, when_it->second.col, "invalid_rule_expression",
                       "[[rule]].when expression must not be empty");
        return false;
    }
    out_rule.when_expr = when_str;
    if (!compile_rule_expression(when_str, out_rule.stage, source_file,
                                 when_it->second.line, when_it->second.col,
                                 out_rule.compiled_expr, out_diags)) {
        return false;
    }

    // 4. Optional cooldown_steps and hold_ms
    if (const auto cd_it = block.entries.find("cooldown_steps"); cd_it != block.entries.end()) {
        if (!std::holds_alternative<std::int64_t>(cd_it->second.value)) {
            push_rule_diag(out_diags, source_file, cd_it->second.line, cd_it->second.col, "invalid_value_type",
                           "[[rule]].cooldown_steps must be an integer");
            return false;
        }
        const std::int64_t v = std::get<std::int64_t>(cd_it->second.value);
        if (v < 0 || v > kMaxRuleCooldownSteps) {
            push_rule_diag(out_diags, source_file, cd_it->second.line, cd_it->second.col, "invalid_value_type",
                           "[[rule]].cooldown_steps must be within 0.." + std::to_string(kMaxRuleCooldownSteps));
            return false;
        }
        out_rule.cooldown_steps = v;
    }
    if (const auto hm_it = block.entries.find("hold_ms"); hm_it != block.entries.end()) {
        if (!std::holds_alternative<std::int64_t>(hm_it->second.value)) {
            push_rule_diag(out_diags, source_file, hm_it->second.line, hm_it->second.col, "invalid_value_type",
                           "[[rule]].hold_ms must be an integer");
            return false;
        }
        const std::int64_t v = std::get<std::int64_t>(hm_it->second.value);
        if (v < 0 || v > kMaxRuleHoldMs) {
            push_rule_diag(out_diags, source_file, hm_it->second.line, hm_it->second.col, "invalid_value_type",
                           "[[rule]].hold_ms must be within 0.." + std::to_string(kMaxRuleHoldMs));
            return false;
        }
        out_rule.hold_ms = v;
    }

    // 5. Parse enable / disable pass lists
    auto parse_pass_list = [&](const std::string & field_key,
                               bool is_disable,
                               std::vector<PassId> & out_list) -> bool {
        const auto it = block.entries.find(field_key);
        if (it == block.entries.end()) {
            return true;
        }
        const auto & ent = it->second;
        if (ent.is_empty_array) {
            if (out_rule.stage == RuleStage::Runtime) {
                push_rule_diag(out_diags, source_file, ent.line, ent.col, "rule_runtime_pass_toggle_forbidden",
                               "stage=\"runtime\" rule '" + rname + "' forbids pass-level '" + field_key +
                               "'; pass membership is immutable after load (use explicit whitelisted [rule.set.<pass>] parameters)");
                return false;
            }
            return true;
        }
        if (!std::holds_alternative<std::vector<std::string>>(ent.value)) {
            push_rule_diag(out_diags, source_file, ent.line, ent.col, "invalid_value_type",
                           "[[rule]]." + field_key + " must be an array of pass ID strings");
            return false;
        }
        std::set<PassId> seen;
        const auto & vec = std::get<std::vector<std::string>>(ent.value);
        for (const auto & item : vec) {
            if (is_disable && is_non_bypassable_pass_token(item)) {
                push_rule_diag(out_diags, source_file, ent.line, ent.col, "guard_cannot_disable",
                               "[[rule]] '" + rname + "' cannot disable non-bypassable core pass '" + item + "'");
                return false;
            }
            const auto * desc = find_pass_descriptor(item);
            if (!desc || desc->is_meta_pass) {
                push_rule_diag(out_diags, source_file, ent.line, ent.col, "invalid_rule",
                               "[[rule]]." + field_key + " contains unknown or non-atomic pass '" + item + "'");
                return false;
            }
            if (!seen.insert(desc->id).second) {
                push_rule_diag(out_diags, source_file, ent.line, ent.col, "invalid_rule",
                               "[[rule]]." + field_key + " contains duplicate pass '" + item + "'");
                return false;
            }
            out_list.push_back(desc->id);
        }
        return true;
    };

    if (!parse_pass_list("enable", /*is_disable=*/false, out_rule.enable_passes)) {
        return false;
    }
    if (!parse_pass_list("disable", /*is_disable=*/true, out_rule.disable_passes)) {
        return false;
    }

    // 6. Convert validated [rule.set.<pass_id>] tables into RuleParamSetting entries
    for (const auto & tkv : block.set_tables) {
        const std::string & pname = tkv.first;
        const auto * desc = find_pass_descriptor(pname);
        std::uint32_t tline = block.line;
        std::uint32_t tcol = block.col;
        if (const auto lit = block.set_table_locs.find(pname); lit != block.set_table_locs.end()) {
            tline = lit->second.first;
            tcol = lit->second.second;
        }
        if (!desc || desc->is_meta_pass) {
            push_rule_diag(out_diags, source_file, tline, tcol, "unknown_section",
                           "unknown pass '" + pname + "' in [rule.set." + pname + "]");
            return false;
        }
        if (tkv.second.empty()) {
            push_rule_diag(out_diags, source_file, tline, tcol, "invalid_rule",
                           "empty [rule.set." + pname + "] sub-table in [[rule]] '" + rname + "'");
            return false;
        }
        for (const auto & kv : tkv.second) {
            const auto * pschema = find_pass_param_schema(desc->id, kv.first);
            if (!pschema || pschema->internal_only) {
                push_rule_diag(out_diags, source_file, kv.second.line, kv.second.col, "unknown_key",
                               "unknown parameter '" + kv.first + "' in [rule.set." + pname + "]");
                return false;
            }
            RuleParamSetting ps{};
            ps.pass_id = desc->id;
            ps.pass_name = pname;
            ps.key = kv.first;
            ps.value = kv.second.value;
            ps.canonical_literal = format_toml_value_literal(kv.second.value);
            ps.line = kv.second.line;
            ps.col = kv.second.col;
            out_rule.set_params.push_back(std::move(ps));
        }
    }

    // 7. Complete static validation (cooldown, G0-G3 gate, action count, contradictions)
    return validate_compiled_rule_static(out_rule, out_diags);
}

bool validate_compiled_rule_static(const CompiledRule & rule,
                                   std::vector<ParseDiagnostic> & out_diags) {
    const std::string & file = rule.source_file;
    if (rule.name.empty() || rule.name.size() > kMaxRuleNameBytes) {
        push_rule_diag(out_diags, file, rule.line, rule.col, "invalid_rule",
                       "declarative rule requires non-empty name (<= " +
                       std::to_string(kMaxRuleNameBytes) + " bytes)");
        return false;
    }

    // Always re-validate when_expr against stage and verify any pre-populated compiled AST matches exactly.
    CompiledRuleExpr recompiled{};
    if (!compile_rule_expression(rule.when_expr, rule.stage, file, rule.line, rule.col,
                                 recompiled, out_diags)) {
        return false;
    }
    if (rule.compiled_expr.valid()) {
        if (rule.compiled_expr.stage != rule.stage ||
            rule.compiled_expr.source_expr != rule.when_expr ||
            !compiled_expr_ast_equals(rule.compiled_expr, recompiled)) {
            push_rule_diag(out_diags, file, rule.line, rule.col, "invalid_rule_expression",
                           "compiled expression AST does not match rule 'when' expression or stage for rule '" +
                           rule.name + "'");
            return false;
        }
    }

    if (rule.cooldown_steps < 0 || rule.cooldown_steps > kMaxRuleCooldownSteps) {
        push_rule_diag(out_diags, file, rule.line, rule.col, "invalid_value_type",
                       "rule '" + rule.name + "' cooldown_steps out of bounds");
        return false;
    }
    if (rule.hold_ms < 0 || rule.hold_ms > kMaxRuleHoldMs) {
        push_rule_diag(out_diags, file, rule.line, rule.col, "invalid_value_type",
                       "rule '" + rule.name + "' hold_ms out of bounds");
        return false;
    }

    if (rule.stage == RuleStage::Runtime) {
        if (rule.cooldown_steps == 0 && rule.hold_ms == 0) {
            push_rule_diag(out_diags, file, rule.line, rule.col, "rule_missing_cooldown",
                           "stage=\"runtime\" rule '" + rule.name +
                           "' must specify cooldown_steps > 0 or hold_ms > 0");
            return false;
        }
    } else if (rule.cooldown_steps > 0 || rule.hold_ms > 0) {
        push_rule_diag(out_diags, file, rule.line, rule.col, "rule_unused_cooldown",
                       "cooldown_steps/hold_ms on stage=\"load\" rule '" + rule.name +
                       "' have no effect during load-stage evaluation",
                       /*is_warning=*/true);
    }

    if (rule.enable_passes.empty() && rule.disable_passes.empty() && rule.set_params.empty()) {
        push_rule_diag(out_diags, file, rule.line, rule.col, "invalid_rule",
                       "[[rule]] '" + rule.name +
                       "' must specify at least one action (enable, disable, or [rule.set.<pass>])");
        return false;
    }

    // Check pass validity, guard protection, cross-list contradictions, and runtime G0-G3 gate.
    std::set<PassId> en_set;
    std::set<PassId> dis_set;
    for (PassId pid : rule.enable_passes) {
        const auto * desc = find_pass_descriptor(pid);
        if (!desc || desc->is_meta_pass) {
            push_rule_diag(out_diags, file, rule.line, rule.col, "invalid_rule",
                           "rule '" + rule.name + "' enable references invalid or meta pass");
            return false;
        }
        if (!en_set.insert(pid).second) {
            push_rule_diag(out_diags, file, rule.line, rule.col, "invalid_rule",
                           "rule '" + rule.name + "' enable lists pass '" +
                           std::string(desc->canonical_name) + "' more than once");
            return false;
        }
        if (rule.stage == RuleStage::Runtime &&
            desc->max_mutability > MutabilityGranularity::G3_SlotIdle) {
            push_rule_diag(out_diags, file, rule.line, rule.col, "rule_target_requires_reload",
                           "stage=\"runtime\" rule '" + rule.name + "' cannot target pass '" +
                           std::string(desc->canonical_name) + "' (" +
                           mutability_granularity_name(desc->max_mutability) + " requires reload)");
            return false;
        }
        if (rule.stage == RuleStage::Runtime) {
            const auto toggle = lookup_legacy_runtime_toggle_mapping(pid, /*enable=*/true);
            if (toggle.has_value() && toggle->runtime_whitelisted) {
                push_rule_diag(out_diags, file, rule.line, rule.col, "rule_runtime_pass_toggle_forbidden",
                               "stage=\"runtime\" rule '" + rule.name + "' forbids pass-level enable for '" +
                               std::string(desc->canonical_name) +
                               "'; pass membership is immutable after load — use [rule.set." +
                               std::string(desc->canonical_name) + "] " + std::string(toggle->key_name) +
                               " = \"" + std::string(toggle->literal) + "\" instead");
            } else {
                push_rule_diag(out_diags, file, rule.line, rule.col, "rule_runtime_pass_toggle_forbidden",
                               "stage=\"runtime\" rule '" + rule.name + "' forbids pass-level enable for '" +
                               std::string(desc->canonical_name) +
                               "'; pass membership is immutable after load and this pass has no runtime-whitelisted parameters (use stage=\"load\" or reload)");
            }
            return false;
        }
    }
    for (PassId pid : rule.disable_passes) {
        const auto * desc = find_pass_descriptor(pid);
        if (!desc || desc->is_meta_pass) {
            push_rule_diag(out_diags, file, rule.line, rule.col, "invalid_rule",
                           "rule '" + rule.name + "' disable references invalid or meta pass");
            return false;
        }
        if (desc->is_non_bypassable_core) {
            push_rule_diag(out_diags, file, rule.line, rule.col, "guard_cannot_disable",
                           "rule '" + rule.name + "' cannot disable non-bypassable core pass '" +
                           std::string(desc->canonical_name) + "'");
            return false;
        }
        if (!dis_set.insert(pid).second) {
            push_rule_diag(out_diags, file, rule.line, rule.col, "invalid_rule",
                           "rule '" + rule.name + "' disable lists pass '" +
                           std::string(desc->canonical_name) + "' more than once");
            return false;
        }
        if (en_set.count(pid) > 0u) {
            push_rule_diag(out_diags, file, rule.line, rule.col, "invalid_rule",
                           "rule '" + rule.name + "' both enables and disables pass '" +
                           std::string(desc->canonical_name) + "'");
            return false;
        }
        if (rule.stage == RuleStage::Runtime &&
            desc->max_mutability > MutabilityGranularity::G3_SlotIdle) {
            push_rule_diag(out_diags, file, rule.line, rule.col, "rule_target_requires_reload",
                           "stage=\"runtime\" rule '" + rule.name + "' cannot target pass '" +
                           std::string(desc->canonical_name) + "' (" +
                           mutability_granularity_name(desc->max_mutability) + " requires reload)");
            return false;
        }
        if (rule.stage == RuleStage::Runtime) {
            const auto toggle = lookup_legacy_runtime_toggle_mapping(pid, /*enable=*/false);
            if (toggle.has_value() && toggle->runtime_whitelisted) {
                push_rule_diag(out_diags, file, rule.line, rule.col, "rule_runtime_pass_toggle_forbidden",
                               "stage=\"runtime\" rule '" + rule.name + "' forbids pass-level disable for '" +
                               std::string(desc->canonical_name) +
                               "'; pass membership is immutable after load — use [rule.set." +
                               std::string(desc->canonical_name) + "] " + std::string(toggle->key_name) +
                               " = \"" + std::string(toggle->literal) + "\" instead");
            } else {
                push_rule_diag(out_diags, file, rule.line, rule.col, "rule_runtime_pass_toggle_forbidden",
                               "stage=\"runtime\" rule '" + rule.name + "' forbids pass-level disable for '" +
                               std::string(desc->canonical_name) +
                               "'; pass membership is immutable after load and this pass has no runtime-whitelisted parameters (use stage=\"load\" or reload)");
            }
            return false;
        }
    }

    std::set<std::pair<PassId, std::string>> seen_set_keys;
    std::map<std::string, std::string> same_rule_set_lits;
    for (const auto & sp : rule.set_params) {
        const auto * desc = find_pass_descriptor(sp.pass_id);
        if (!desc || desc->is_meta_pass) {
            push_rule_diag(out_diags, file, sp.line, sp.col, "invalid_rule",
                           "rule '" + rule.name + "' targets invalid or meta pass in [rule.set.*]");
            return false;
        }
        if (!sp.pass_name.empty() && sp.pass_name != desc->canonical_name) {
            push_rule_diag(out_diags, file, sp.line, sp.col, "invalid_rule",
                           "rule '" + rule.name + "' pass_name '" + sp.pass_name +
                           "' does not match canonical pass '" + std::string(desc->canonical_name) + "'");
            return false;
        }
        const auto * pschema = find_pass_param_schema(sp.pass_id, sp.key);
        if (!pschema || pschema->internal_only) {
            push_rule_diag(out_diags, file, sp.line, sp.col, "unknown_key",
                           "rule '" + rule.name + "' targets unknown parameter '" +
                           std::string(desc->canonical_name) + "." + sp.key + "'");
            return false;
        }
        if (!seen_set_keys.emplace(sp.pass_id, sp.key).second) {
            push_rule_diag(out_diags, file, sp.line, sp.col, "duplicate_key",
                           "rule '" + rule.name + "' sets duplicate parameter 'pass." +
                           std::string(desc->canonical_name) + "." + sp.key + "'");
            return false;
        }
        // Secondary schema type & bounds validation for programmatic rules.
        const std::string tname = "pass." + std::string(desc->canonical_name);
        TomlValue validated_val = sp.value;
        if (!validate_toml_param_value(tname, sp.key, validated_val, file, sp.line, sp.col, out_diags)) {
            return false;
        }
        const std::string expected_lit = format_toml_value_literal(validated_val);
        if (!sp.canonical_literal.empty() && sp.canonical_literal != expected_lit) {
            push_rule_diag(out_diags, file, sp.line, sp.col, "invalid_rule",
                           "rule '" + rule.name + "' canonical_literal '" + sp.canonical_literal +
                           "' does not match typed value '" + expected_lit + "' for '" +
                           std::string(desc->canonical_name) + "." + sp.key + "'");
            return false;
        }
        same_rule_set_lits[tname + "." + sp.key] = expected_lit;
        if (sp.pass_id == PassId::GuardDesktopVram &&
            (sp.key == "allow_headless_override" || sp.key == "allow_uma_relax") &&
            expected_lit == "true") {
            push_rule_diag(out_diags, file, sp.line, sp.col, "policy_self_grant_denied",
                           "declarative [[rule]] '" + rule.name + "' is strictly tighten-only and cannot grant " +
                           sp.key + "=true (only trusted system policy may grant true)",
                           /*is_warning=*/true);
        }
        if (rule.stage == RuleStage::Runtime &&
            pschema->max_mutability > MutabilityGranularity::G3_SlotIdle) {
            push_rule_diag(out_diags, file, sp.line, sp.col, "rule_target_requires_reload",
                           "stage=\"runtime\" rule '" + rule.name + "' cannot target parameter 'pass." +
                           std::string(desc->canonical_name) + "." + sp.key + "' (" +
                           mutability_granularity_name(pschema->max_mutability) + " requires reload)");
            return false;
        }
        if (rule.stage == RuleStage::Runtime && !is_runtime_whitelisted_field(tname + "." + sp.key)) {
            push_rule_diag(out_diags, file, sp.line, sp.col, "rule_target_not_runtime_whitelisted",
                           "stage=\"runtime\" rule '" + rule.name + "' targets non-whitelisted parameter '" +
                           tname + "." + sp.key +
                           "' (runtime rules may only write runtime-whitelisted parameters; use stage=\"load\" or reload)");
            return false;
        }

        // Static rejection of same-rule self-contradictions using canonical control-field classification.
        ControlFieldIntent ctrl_intent = ControlFieldIntent::None;
        const auto ctrl_pid = classify_pass_control_field(tname, sp.key, validated_val, ctrl_intent);
        if (ctrl_pid.has_value()) {
            if (dis_set.count(*ctrl_pid) > 0u &&
                (ctrl_intent == ControlFieldIntent::Enable || ctrl_intent == ControlFieldIntent::Auto)) {
                push_rule_diag(out_diags, file, sp.line, sp.col, "invalid_rule",
                               "rule '" + rule.name + "' disables '" + std::string(pass_id_name(*ctrl_pid)) +
                               "' while setting activating parameter '" + sp.key + "=" + expected_lit + "'");
                return false;
            }
            if (en_set.count(*ctrl_pid) > 0u &&
                (ctrl_intent == ControlFieldIntent::Disable ||
                 is_rule_param_contradicting_enable(sp.pass_id, sp.key, expected_lit))) {
                push_rule_diag(out_diags, file, sp.line, sp.col, "invalid_rule",
                               "rule '" + rule.name + "' enables '" + std::string(pass_id_name(*ctrl_pid)) +
                               "' while setting disabling parameter '" + sp.key + "=" + expected_lit + "'");
                return false;
            }
        } else if (en_set.count(sp.pass_id) > 0u &&
                   is_rule_param_contradicting_enable(sp.pass_id, sp.key, expected_lit)) {
            push_rule_diag(out_diags, file, sp.line, sp.col, "invalid_rule",
                           "rule '" + rule.name + "' enables '" + std::string(desc->canonical_name) +
                           "' while setting disabling parameter '" + sp.key + "=" + expected_lit + "'");
            return false;
        }
    }

    // Reject intra-rule correlated control contradictions (e.g. overlap="off" with h2d="on" in the same [[rule]]).
    if (const auto ov_it = same_rule_set_lits.find("pass.moe.async_pipeline.overlap");
        ov_it != same_rule_set_lits.end() && ov_it->second == "off") {
        for (const char * child_k : {"pass.moe.async_pipeline.h2d", "pass.moe.async_pipeline.dual_branch"}) {
            if (const auto cit = same_rule_set_lits.find(child_k);
                cit != same_rule_set_lits.end() && cit->second != "off") {
                push_rule_diag(out_diags, file, rule.line, rule.col, "invalid_rule",
                               "rule '" + rule.name + "' sets moe.async_pipeline.overlap=\"off\" alongside '" +
                               std::string(child_k) + "=" + cit->second + "'");
                return false;
            }
        }
    }

    return true;
}

bool evaluate_rule_expression(const CompiledRuleExpr & expr,
                              const RuleFactsContext & facts_ctx,
                              const RuntimeTelemetrySnapshot * telemetry) noexcept {
    if (!expr.valid()) {
        return false;
    }
    const EvalScalar res = eval_node_bounded(expr, expr.root_index, 0u, facts_ctx, telemetry);
    return (res.type == RuleExprType::Bool) ? res.b : false;
}

TomlDocument build_runtime_rule_patch(const CompiledRule & rule) {
    TomlDocument patch{};
    patch.source_path = rule.source_file.empty() ? ("<rule:" + rule.name + ">") : rule.source_file;
    patch.detected_format = ConfigFormat::StrictToml;
    patch.schema_version = 1;

    // Runtime rules forbid pass-level enable/disable toggles; never lower them into parameter writes.
    if (!rule.enable_passes.empty() || !rule.disable_passes.empty()) {
        return patch;
    }

    for (const auto & sp : rule.set_params) {
        const auto * desc = find_pass_descriptor(sp.pass_id);
        const std::string canon_pass = desc ? std::string(desc->canonical_name) : sp.pass_name;
        TomlEntry e{};
        e.value = sp.value;
        e.quote_kind = std::holds_alternative<std::string>(sp.value)
            ? StringQuoteKind::BasicDouble
            : StringQuoteKind::None;
        e.line = sp.line;
        e.col = sp.col;
        patch.tables["pass." + canon_pass][sp.key] = std::move(e);
    }

    return patch;
}

CompiledRuntimePatch compile_runtime_rule_patch(const CompiledRule & rule) {
    CompiledRuntimePatch out{};
    if (!rule.enable_passes.empty() || !rule.disable_passes.empty()) {
        out.static_rejection = CompiledRuntimePatchRejection::RuntimePassToggleForbidden;
        return out;
    }
    const TomlDocument doc = build_runtime_rule_patch(rule);
    if (doc.tables.empty()) {
        out.static_rejection = CompiledRuntimePatchRejection::EmptyPatch;
        return out;
    }

    std::vector<std::string> sorted_tables;
    sorted_tables.reserve(doc.tables.size());
    for (const auto & tkv : doc.tables) {
        sorted_tables.push_back(tkv.first);
    }
    std::sort(sorted_tables.begin(), sorted_tables.end());

    struct ResolvedField {
        std::string table;
        std::string key;
        const PassParamSchema * schema = nullptr;
        const TomlEntry * entry = nullptr;
    };
    std::vector<ResolvedField> fields;

    for (const auto & tname : sorted_tables) {
        if (tname == "match" || tname == "plan") {
            out.static_rejection = CompiledRuntimePatchRejection::DisallowedSection;
            return out;
        }
        const auto & tbl = doc.tables.at(tname);
        std::vector<std::string> sorted_keys;
        sorted_keys.reserve(tbl.size());
        for (const auto & kv : tbl) {
            sorted_keys.push_back(kv.first);
        }
        std::sort(sorted_keys.begin(), sorted_keys.end());
        for (const auto & k : sorted_keys) {
            const auto & ent = tbl.at(k);
            const PassParamSchema * schema = nullptr;
            constexpr std::string_view kPassPrefix = "pass.";
            if (tname.size() > kPassPrefix.size() &&
                tname.compare(0u, kPassPrefix.size(), kPassPrefix) == 0) {
                if (const auto pid = parse_pass_id(tname.substr(kPassPrefix.size()))) {
                    schema = find_pass_param_schema(*pid, k);
                }
            }
            if (!schema || schema->internal_only) {
                out.static_rejection = CompiledRuntimePatchRejection::UnknownKey;
                return out;
            }
            fields.push_back(ResolvedField{tname, k, schema, &ent});
        }
    }

    if (fields.empty()) {
        out.static_rejection = CompiledRuntimePatchRejection::EmptyPatch;
        return out;
    }

    std::vector<const FieldContractBinding *> field_bindings;
    field_bindings.reserve(fields.size());
    for (const auto & f : fields) {
        const auto * fb = find_field_contract(f.table, f.key);
        if (!fb) {
            out.static_rejection = CompiledRuntimePatchRejection::UnknownKey;
            return out;
        }
        field_bindings.push_back(fb);
    }

    const TransactionSafepointVerdict sp_verdict =
        check_transaction_common_safepoint(field_bindings, ActionSource::RuntimeRule);
    switch (sp_verdict.status) {
        case TransactionSafepointStatus::Ok:
            break;
        case TransactionSafepointStatus::EmptyTransaction:
            out.static_rejection = CompiledRuntimePatchRejection::EmptyPatch;
            return out;
        case TransactionSafepointStatus::ReloadRequired:
            out.static_rejection = CompiledRuntimePatchRejection::RequiresReloadG4ToG6;
            return out;
        case TransactionSafepointStatus::MixedSafepoint:
            out.static_rejection = CompiledRuntimePatchRejection::MixedSafepoint;
            return out;
        case TransactionSafepointStatus::FieldNotWhitelisted:
        case TransactionSafepointStatus::SourceNotAuthorized:
            out.static_rejection = CompiledRuntimePatchRejection::FieldNotWhitelisted;
            return out;
        case TransactionSafepointStatus::NonAtomicRollbackUnsupported:
            out.static_rejection = CompiledRuntimePatchRejection::InvalidValue;
            return out;
    }

    for (const auto & f : fields) {
        if (out.action_count >= CompiledRuntimePatch::kMaxActions) {
            out.static_rejection = CompiledRuntimePatchRejection::InvalidValue;
            return out;
        }
        const std::string qk = f.table + "." + f.key;
        const auto & val = f.entry->value;
        CompiledRuntimeAction act{};
        if (qk == "pass.spec.runtime_control.concurrency_gate") {
            if (!std::holds_alternative<std::string>(val)) {
                out.static_rejection = CompiledRuntimePatchRejection::InvalidValue;
                return out;
            }
            const auto & s = std::get<std::string>(val);
            act.field = CompiledRuntimeFieldKind::SpecConcurrencyGate;
            act.pass_id = PassId::SpecRuntimeControl;
            if (s == "off") act.mode_code = 0u;
            else if (s == "auto") act.mode_code = 1u;
            else if (s == "on") act.mode_code = 2u;
            else {
                out.static_rejection = CompiledRuntimePatchRejection::InvalidValue;
                return out;
            }
        } else {
            act.field = CompiledRuntimeFieldKind::SchedMixedPrefillCap;
            act.pass_id = PassId::SchedSlotBatching;
            if (std::holds_alternative<std::int64_t>(val)) {
                const std::int64_t cap = std::get<std::int64_t>(val);
                if (cap < 0 || cap > 1048576) {
                    out.static_rejection = CompiledRuntimePatchRejection::InvalidValue;
                    return out;
                }
                act.mode_code = (cap == 0) ? 0u : 2u;
                act.u32_val = static_cast<std::uint32_t>(cap);
            } else if (std::holds_alternative<std::string>(val)) {
                const auto & s = std::get<std::string>(val);
                if (s == "off") {
                    act.mode_code = 0u;
                    act.u32_val = 0u;
                } else if (s == "auto") {
                    act.mode_code = 1u;
                    act.u32_val = 0u;
                } else {
                    out.static_rejection = CompiledRuntimePatchRejection::InvalidValue;
                    return out;
                }
            } else {
                out.static_rejection = CompiledRuntimePatchRejection::InvalidValue;
                return out;
            }
        }
        const auto pidx = static_cast<std::size_t>(act.pass_id);
        if (pidx < 64u) {
            out.touched_pass_mask |= (std::uint64_t{1u} << pidx);
        }
        out.actions[out.action_count++] = act;
        out.touches_whitelist = true;
    }

    return out;
}

void evaluate_load_stage_rules(const RequestedConfig & base_request,
                               const ExecutionFacts & facts,
                               PolicyEnvClass derived_env,
                               RequestedConfig & out_effective_request,
                               std::vector<LoadRuleAuditRecord> & out_audit) {
    out_effective_request = base_request;
    out_audit.clear();

    const RuleFactsContext fctx{&facts, derived_env, base_request.strict_exact};

    auto remove_pass = [](std::vector<PassId> & vec, PassId pid) {
        vec.erase(std::remove(vec.begin(), vec.end(), pid), vec.end());
    };
    auto add_pass_unique = [](std::vector<PassId> & vec, PassId pid) {
        if (std::find(vec.begin(), vec.end(), pid) == vec.end()) {
            vec.push_back(pid);
        }
    };
    auto is_rule_or_lower = [](ValueSource src) noexcept -> bool {
        return static_cast<int>(src) <= static_cast<int>(ValueSource::RuleLoad);
    };

    for (const auto & rule : base_request.rules) {
        if (rule.stage != RuleStage::Load) {
            continue;
        }
        LoadRuleAuditRecord rec{};
        rec.rule_name = rule.name;
        rec.source_file = rule.source_file;
        rec.line = rule.line;
        rec.matched = evaluate_rule_expression(rule.compiled_expr, fctx, nullptr);
        if (!rec.matched) {
            rec.reason = "condition_false";
            out_audit.push_back(std::move(rec));
            continue;
        }

        // Clear lower-or-equal-precedence (Env / earlier RuleLoad / Preset) fields cleanly
        // matching standard config pass-directive reconciliation.
        auto reconcile_lower_fields_on_pass_enable = [&](PassId pid) {
            const auto * desc = find_pass_descriptor(pid);
            if (!desc) {
                return;
            }
            const std::string prefix = "pass." + std::string(desc->canonical_name) + ".";
            for (auto it = out_effective_request.field_intents.begin();
                 it != out_effective_request.field_intents.end(); ) {
                if (is_rule_or_lower(it->second.source)) {
                    bool clear_it = false;
                    if (it->first.size() > prefix.size() &&
                        it->first.compare(0u, prefix.size(), prefix) == 0) {
                        const std::string_view key_sv(it->first.data() + prefix.size(),
                                                      it->first.size() - prefix.size());
                        if (is_lower_field_cleared_by_pass_enable(pid, key_sv, it->second.resolved_literal)) {
                            clear_it = true;
                        }
                    } else if (pid == PassId::KvTieredM3 &&
                               it->first == "pass.cap.joint_solver.kv_offload_mode" &&
                               (it->second.resolved_literal == "tier_a" ||
                                it->second.resolved_literal == "off" ||
                                it->second.resolved_literal == "b1_hybrid")) {
                        clear_it = true;
                    }
                    if (clear_it) {
                        it = out_effective_request.field_intents.erase(it);
                        continue;
                    }
                }
                ++it;
            }
        };

        auto shadow_lower_fields_on_pass_disable = [&](PassId pid) {
            const auto * desc = find_pass_descriptor(pid);
            if (!desc) {
                return;
            }
            const std::string prefix = "pass." + std::string(desc->canonical_name) + ".";
            constexpr std::string_view kWarmPrefix = "pass.kv.warm_cache.";
            for (auto it = out_effective_request.field_intents.begin();
                 it != out_effective_request.field_intents.end(); ) {
                if (is_rule_or_lower(it->second.source)) {
                    const bool in_self = (it->first.size() > prefix.size() &&
                                          it->first.compare(0u, prefix.size(), prefix) == 0);
                    const bool in_warm_cascade =
                        (pid == PassId::KvTieredM3 &&
                         it->first.size() > kWarmPrefix.size() &&
                         it->first.compare(0u, kWarmPrefix.size(), kWarmPrefix) == 0);
                    const bool is_b2_mode =
                        (pid == PassId::KvTieredM3 &&
                         it->first == "pass.cap.joint_solver.kv_offload_mode" &&
                         it->second.resolved_literal == "b2_paged");
                    if (in_self || in_warm_cascade || is_b2_mode) {
                        it = out_effective_request.field_intents.erase(it);
                        continue;
                    }
                }
                ++it;
            }
            if (pid == PassId::KvTieredM3) {
                if (const auto pit = out_effective_request.pass_directive_provenance.find(PassId::KvWarmCache);
                    pit != out_effective_request.pass_directive_provenance.end() &&
                    pit->second.is_enable && is_rule_or_lower(pit->second.source)) {
                    remove_pass(out_effective_request.explicit_enable_passes, PassId::KvWarmCache);
                    out_effective_request.pass_directive_provenance.erase(pit);
                }
            }
        };

        // Apply enable actions (never overriding CLI / config-file ExplicitLocks).
        for (PassId pid : rule.enable_passes) {
            const std::string act = std::string("enable:") + pass_id_name(pid);
            if (is_pass_explicitly_locked(base_request, facts, pid, /*want_enable=*/true)) {
                rec.skipped_actions.push_back(RuleActionAudit{act, false, "skipped_due_to_explicit_lock"});
                continue;
            }
            remove_pass(out_effective_request.explicit_disable_passes, pid);
            add_pass_unique(out_effective_request.explicit_enable_passes, pid);
            out_effective_request.pass_directive_provenance[pid] = PassDirectiveProvenance{
                pid, true, ValueSource::RuleLoad, rule.source_file, rule.line};
            reconcile_lower_fields_on_pass_enable(pid);
            rec.applied_actions.push_back(RuleActionAudit{act, true, "applied"});
        }

        // Apply disable actions (never overriding ExplicitLocks or disabling guards).
        for (PassId pid : rule.disable_passes) {
            const std::string act = std::string("disable:") + pass_id_name(pid);
            const auto * desc = find_pass_descriptor(pid);
            if (!desc || desc->is_non_bypassable_core) {
                rec.skipped_actions.push_back(RuleActionAudit{act, false, "guard_cannot_disable"});
                continue;
            }
            if (is_pass_explicitly_locked(base_request, facts, pid, /*want_enable=*/false)) {
                rec.skipped_actions.push_back(RuleActionAudit{act, false, "skipped_due_to_explicit_lock"});
                continue;
            }
            remove_pass(out_effective_request.explicit_enable_passes, pid);
            add_pass_unique(out_effective_request.explicit_disable_passes, pid);
            out_effective_request.pass_directive_provenance[pid] = PassDirectiveProvenance{
                pid, false, ValueSource::RuleLoad, rule.source_file, rule.line};
            shadow_lower_fields_on_pass_disable(pid);
            rec.applied_actions.push_back(RuleActionAudit{act, true, "applied"});
        }

        // Apply [rule.set.<pass_id>] parameter assignments (never overriding ExplicitLocks).
        for (const auto & sp : rule.set_params) {
            const auto * desc = find_pass_descriptor(sp.pass_id);
            const std::string canon_pass = desc ? std::string(desc->canonical_name) : sp.pass_name;
            const std::string tname = "pass." + canon_pass;
            const std::string qk = tname + "." + sp.key;
            const std::string canon_lit = sp.canonical_literal.empty()
                ? format_toml_value_literal(sp.value)
                : sp.canonical_literal;
            const std::string act = "set:" + qk + "=" + canon_lit;
            // Declarative [[rule]] is strictly tighten-only for policy lock permissions.
            if (sp.pass_id == PassId::GuardDesktopVram &&
                (sp.key == "allow_headless_override" || sp.key == "allow_uma_relax")) {
                const bool req_grant = (canon_lit == "true");
                const std::size_t prev_cnt =
                    out_effective_request.desktop_policy_locks.self_grant_denied_diagnostics.size();
                if (sp.key == "allow_headless_override") {
                    out_effective_request.desktop_policy_locks.apply_policy_layer(
                        PolicySourceTrust::UntrustedUser, "rule:" + rule.name, req_grant, std::nullopt, {});
                } else {
                    out_effective_request.desktop_policy_locks.apply_policy_layer(
                        PolicySourceTrust::UntrustedUser, "rule:" + rule.name, std::nullopt, req_grant, {});
                }
                const auto & all_pdiags = out_effective_request.desktop_policy_locks.self_grant_denied_diagnostics;
                for (std::size_t pi = prev_cnt; pi < all_pdiags.size(); ++pi) {
                    out_effective_request.policy_diagnostics.push_back(all_pdiags[pi]);
                }
                if (req_grant) {
                    rec.skipped_actions.push_back(RuleActionAudit{act, false, "policy_self_grant_denied"});
                    continue;
                }
            }
            if (is_field_explicitly_locked(base_request, facts, sp.pass_id, sp.key, sp.value, canon_lit, qk)) {
                rec.skipped_actions.push_back(RuleActionAudit{act, false, "skipped_due_to_explicit_lock"});
                continue;
            }

            // Canonical control-field reconciliation across chained load rules:
            //   - Enable/Auto control field lifts an earlier RuleLoad disable (pure tuning does NOT!).
            //   - Disable control field symmetrically lifts an earlier RuleLoad enable AND shadows
            //     earlier <=RuleLoad tuning fields of the disabled pass so strict_tuning never flags orphans.
            ControlFieldIntent ctrl_intent = ControlFieldIntent::None;
            const auto ctrl_pid = classify_pass_control_field(tname, sp.key, sp.value, ctrl_intent);
            if (ctrl_pid.has_value()) {
                if (ctrl_intent == ControlFieldIntent::Enable || ctrl_intent == ControlFieldIntent::Auto) {
                    if (const auto pit = out_effective_request.pass_directive_provenance.find(*ctrl_pid);
                        pit != out_effective_request.pass_directive_provenance.end() &&
                        !pit->second.is_enable &&
                        is_rule_or_lower(pit->second.source)) {
                        remove_pass(out_effective_request.explicit_disable_passes, *ctrl_pid);
                        out_effective_request.pass_directive_provenance.erase(pit);
                    }
                } else if (ctrl_intent == ControlFieldIntent::Disable ||
                           is_rule_param_contradicting_enable(sp.pass_id, sp.key, canon_lit)) {
                    if (const auto pit = out_effective_request.pass_directive_provenance.find(*ctrl_pid);
                        pit != out_effective_request.pass_directive_provenance.end() &&
                        pit->second.is_enable &&
                        is_rule_or_lower(pit->second.source)) {
                        remove_pass(out_effective_request.explicit_enable_passes, *ctrl_pid);
                        out_effective_request.pass_directive_provenance.erase(pit);
                    }
                    shadow_lower_fields_on_pass_disable(*ctrl_pid);
                }
            } else if (is_rule_param_contradicting_enable(sp.pass_id, sp.key, canon_lit)) {
                if (const auto pit = out_effective_request.pass_directive_provenance.find(sp.pass_id);
                    pit != out_effective_request.pass_directive_provenance.end() &&
                    pit->second.is_enable &&
                    is_rule_or_lower(pit->second.source)) {
                    remove_pass(out_effective_request.explicit_enable_passes, sp.pass_id);
                    out_effective_request.pass_directive_provenance.erase(pit);
                }
                shadow_lower_fields_on_pass_disable(sp.pass_id);
            }

            FieldProvenance fp{};
            fp.qualified_key = qk;
            fp.intent_state = (canon_lit == "auto")
                ? ValueIntentState::ExplicitAuto
                : ValueIntentState::ExplicitValue;
            fp.source = ValueSource::RuleLoad;
            fp.source_file = rule.source_file;
            fp.line = sp.line;
            fp.resolved_literal = canon_lit;
            fp.reason = "rule:" + rule.name;
            out_effective_request.field_intents[qk] = std::move(fp);
            if (qk == "pass.guard.device_placement.tensor_split" &&
                std::holds_alternative<std::vector<double>>(sp.value)) {
                out_effective_request.explicit_tensor_split = std::get<std::vector<double>>(sp.value);
            }
            rec.applied_actions.push_back(RuleActionAudit{act, true, "applied"});
        }

        if (rec.applied_actions.empty() && !rec.skipped_actions.empty()) {
            rec.reason = "matched_all_locked";
        } else {
            rec.reason = "matched_applied";
        }
        out_audit.push_back(std::move(rec));
    }
}

RuntimeRuleEvaluator::RuntimeRuleEvaluator(std::vector<CompiledRule> all_rules,
                                           PolicyEnvClass derived_env,
                                           bool strict_exact)
    : total_rules_count_(all_rules.size()),
      derived_env_(derived_env),
      strict_exact_(strict_exact) {
    for (auto & r : all_rules) {
        if (r.stage == RuleStage::Load) {
            ++load_rules_count_;
            continue;
        }
        if (!r.compiled_expr.valid() && !r.when_expr.empty()) {
            std::vector<ParseDiagnostic> ignore_diags;
            (void) compile_rule_expression(r.when_expr, r.stage, r.source_file, r.line, r.col,
                                           r.compiled_expr, ignore_diags);
        }
        const CompiledRuntimePatch patch = compile_runtime_rule_patch(r);
        runtime_rules_.push_back(std::move(r));
        precompiled_patches_.push_back(patch);
    }
    rule_set_fingerprint_ = compute_rule_set_fingerprint(runtime_rules_);
}

void RuntimeRuleEvaluator::set_clock_fn(SteadyClockFn fn) {
    std::lock_guard<std::mutex> eval_lk(eval_mu_);
    clock_fn_ = std::move(fn);
}

void RuntimeRuleEvaluator::record_event_locked(std::uint64_t step,
                                               std::uint32_t rule_index,
                                               RuntimeRuleOutcomeCode outcome,
                                               std::uint64_t new_policy_version,
                                               TelemetryRejectReason reject_reason) noexcept {
    PodRuntimeRuleAuditEvent ev{};
    ev.step = step;
    ev.rule_index = rule_index;
    ev.new_policy_version = new_policy_version;
    ev.outcome = outcome;
    ev.reject_reason = reject_reason;
    event_ring_[event_head_] = ev;
    event_head_ = (event_head_ + 1u) % kMaxRuntimeRuleAuditEvents;
    if (event_count_ < kMaxRuntimeRuleAuditEvents) {
        ++event_count_;
    }
}

HotPathPlanSnapshot RuntimeRuleEvaluator::evaluate_at_safe_epoch(
    HotSwitchController & controller,
    const ExecutionFacts & facts,
    const RuntimeTelemetrySnapshot & telemetry,
    const std::function<SafeEpochReadiness()> & prepare_safepoint,
    std::optional<std::chrono::steady_clock::time_point> now_override) {
    std::lock_guard<std::mutex> eval_lk(eval_mu_);

    HotPathPlanSnapshot snap = controller.current_snapshot();
    if (runtime_rules_.empty()) {
        return snap;
    }

    const std::uint64_t cur_step = controller.safe_epoch_steps();
    RuntimeTelemetrySnapshot eff_telem = telemetry;
    if (eff_telem.safe_epoch_step == 0) {
        eff_telem.safe_epoch_step = static_cast<std::int64_t>(cur_step);
    }

    const RuleFactsContext fctx{&facts, derived_env_, strict_exact_};
    auto read_now = [&]() -> std::chrono::steady_clock::time_point {
        if (now_override.has_value()) {
            return *now_override;
        }
        if (clock_fn_) {
            return clock_fn_();
        }
        return std::chrono::steady_clock::now();
    };
    auto cur_now = read_now();

    {
        std::lock_guard<std::mutex> alk(audit_mu_);
        ++evaluations_;
    }

    if (has_non_finite_telemetry(eff_telem)) {
        std::lock_guard<std::mutex> alk(audit_mu_);
        ++rejected_other_;
        record_event_locked(cur_step, 0xFFFFFFFEu, RuntimeRuleOutcomeCode::RejectedSyntaxError,
                            snap.policy_version, TelemetryRejectReason::NonFiniteTelemetry);
        return snap;
    }

    struct ScopedCommitSeq {
        std::atomic<std::uint64_t> & seq;
        bool active = false;
        void begin() noexcept {
            if (!active) {
                seq.fetch_add(1u, std::memory_order_acq_rel);
                active = true;
            }
        }
        void end() noexcept {
            if (active) {
                seq.fetch_add(1u, std::memory_order_release);
                active = false;
            }
        }
        ~ScopedCommitSeq() noexcept {
            end();
        }
    };

    // Pre-evaluate all rule predicates against the frozen telemetry snapshot and detect
    // equal-priority same-epoch conflicts on identical target fields (zero heap allocation).
    std::array<bool, kMaxDeclarativeRules> matched_flags{};
    std::array<bool, kMaxDeclarativeRules> conflict_flags{};
    const std::size_t n_rules = runtime_rules_.size();
    const std::size_t n_bounded = std::min<std::size_t>(n_rules, kMaxDeclarativeRules);
    for (std::size_t i = 0u; i < n_bounded; ++i) {
        matched_flags[i] = evaluate_rule_expression(runtime_rules_[i].compiled_expr, fctx, &eff_telem);
    }
    for (std::size_t i = 0u; i < n_bounded; ++i) {
        if (!matched_flags[i]) continue;
        const auto & pi = precompiled_patches_[i];
        if (pi.static_rejection != CompiledRuntimePatchRejection::None || !pi.touches_whitelist) continue;
        for (std::size_t j = i + 1u; j < n_bounded; ++j) {
            if (!matched_flags[j]) continue;
            const auto & pj = precompiled_patches_[j];
            if (pj.static_rejection != CompiledRuntimePatchRejection::None || !pj.touches_whitelist) continue;
            bool conflicts = false;
            for (std::uint8_t ai = 0u; ai < pi.action_count && !conflicts; ++ai) {
                for (std::uint8_t aj = 0u; aj < pj.action_count; ++aj) {
                    if (pi.actions[ai].field == pj.actions[aj].field &&
                        (pi.actions[ai].mode_code != pj.actions[aj].mode_code ||
                         pi.actions[ai].u32_val != pj.actions[aj].u32_val)) {
                        conflicts = true;
                        break;
                    }
                }
            }
            if (conflicts) {
                conflict_flags[i] = true;
                conflict_flags[j] = true;
            }
        }
    }

    bool synced_this_epoch = false;
    SafeEpochReadiness readiness{true, true};

    for (std::size_t i = 0u; i < n_rules; ++i) {
        const auto & rule = runtime_rules_[i];
        const bool is_matched = (i < n_bounded)
            ? matched_flags[i]
            : evaluate_rule_expression(rule.compiled_expr, fctx, &eff_telem);
        if (!is_matched) {
            continue;
        }

        if (i < n_bounded && conflict_flags[i]) {
            ScopedCommitSeq seq_guard{commit_seq_};
            seq_guard.begin();
            {
                std::lock_guard<std::mutex> alk(audit_mu_);
                ++rejected_other_;
                record_event_locked(cur_step, static_cast<std::uint32_t>(i),
                                    RuntimeRuleOutcomeCode::RejectedConflict,
                                    snap.policy_version, TelemetryRejectReason::EqualPriorityConflict);
            }
            seq_guard.end();
            continue;
        }

        const CompiledRuntimePatch & patch = precompiled_patches_[i];
        // Zero-allocation idempotency check: skip immediately when target state already matches active snapshot.
        if (!controller.would_compiled_patch_change_snapshot(patch, facts)) {
            continue;
        }

        HotSwitchCooldownPolicy rule_cd{};
        rule_cd.cooldown_steps = static_cast<std::uint64_t>(std::max<std::int64_t>(0, rule.cooldown_steps));
        rule_cd.hold_ms = static_cast<std::uint64_t>(std::max<std::int64_t>(0, rule.hold_ms));
        rule_cd.reverse_hysteresis_steps = 0u;

        // Zero-allocation preflight BEFORE calling prepare_safepoint() so locked, cooled-down,
        // non-whitelisted, or idempotent steps incur ZERO GPU synchronization stalls and ZERO heap allocs.
        bool ready_to_commit = false;
        TelemetryRejectReason reject_reason = TelemetryRejectReason::None;
        HotSwitchStatus st = controller.preflight_compiled_telemetry_patch_at_safe_epoch(
            patch, facts, rule_cd, cur_now, ready_to_commit, snap, reject_reason);

        bool changed = false;
        if (st == HotSwitchStatus::Committed && !ready_to_commit) {
            continue;
        }

        ScopedCommitSeq seq_guard{commit_seq_};
        if (st == HotSwitchStatus::Committed && ready_to_commit) {
            if (patch.touches_whitelist && prepare_safepoint && !synced_this_epoch) {
                readiness = prepare_safepoint();
                synced_this_epoch = true;
            }
            // Capture commit timestamp AFTER safepoint barrier completes so hold_ms window
            // begins at actual commit time rather than being consumed by synchronization latency,
            // and advance cur_now so any subsequent rule in this epoch sees the post-barrier clock.
            const auto commit_now = read_now();
            cur_now = commit_now;
            reject_reason = TelemetryRejectReason::None;
            seq_guard.begin();
            st = controller.try_apply_compiled_telemetry_patch_at_safe_epoch(
                patch, facts, readiness, rule_cd, commit_now, changed, snap, reject_reason);
            if (st == HotSwitchStatus::Committed && !changed) {
                seq_guard.end();
                continue;
            }
        } else {
            // Protect non-committing audit updates (e.g. suppressed_by_lock observing a newer
            // operator policy_version) under commit_seq_ so readers never see an event from a
            // newer policy_version paired with an older HotSwitchPlanView.
            seq_guard.begin();
        }

        const std::uint32_t ridx = static_cast<std::uint32_t>(i);
        {
            std::lock_guard<std::mutex> alk(audit_mu_);
            if (snap.policy_version > last_observed_policy_version_) {
                last_observed_policy_version_ = snap.policy_version;
            }
            if (st == HotSwitchStatus::Committed && changed) {
                ++triggers_;
                if (snap.policy_version > last_committed_policy_version_) {
                    last_committed_policy_version_ = snap.policy_version;
                }
                record_event_locked(cur_step, ridx, RuntimeRuleOutcomeCode::Committed,
                                    snap.policy_version, TelemetryRejectReason::None);
            } else if (st == HotSwitchStatus::RejectedLockedByOperator) {
                ++suppressed_by_lock_;
                record_event_locked(cur_step, ridx, RuntimeRuleOutcomeCode::SuppressedByLock,
                                    snap.policy_version, reject_reason);
            } else if (st == HotSwitchStatus::RejectedCooldown) {
                ++suppressed_by_cooldown_;
                record_event_locked(cur_step, ridx, RuntimeRuleOutcomeCode::SuppressedByCooldown,
                                    snap.policy_version, reject_reason);
            } else if (st == HotSwitchStatus::RejectedReloadRequired) {
                ++rejected_other_;
                record_event_locked(cur_step, ridx, RuntimeRuleOutcomeCode::RejectedReloadRequired,
                                    snap.policy_version, reject_reason);
            } else if (st == HotSwitchStatus::RejectedConflict) {
                ++rejected_other_;
                record_event_locked(cur_step, ridx, RuntimeRuleOutcomeCode::RejectedConflict,
                                    snap.policy_version, reject_reason);
            } else if (st == HotSwitchStatus::RejectedWriteInProgress) {
                ++rejected_other_;
                record_event_locked(cur_step, ridx, RuntimeRuleOutcomeCode::RejectedWriteInProgress,
                                    snap.policy_version, reject_reason);
            } else if (st == HotSwitchStatus::RejectedMixedSafepoint) {
                ++rejected_other_;
                record_event_locked(cur_step, ridx, RuntimeRuleOutcomeCode::RejectedMixedSafepoint,
                                    snap.policy_version, reject_reason);
            } else if (st == HotSwitchStatus::RejectedSyntaxError) {
                ++rejected_other_;
                record_event_locked(cur_step, ridx, RuntimeRuleOutcomeCode::RejectedSyntaxError,
                                    snap.policy_version, reject_reason);
            } else {
                ++rejected_other_;
                record_event_locked(cur_step, ridx, RuntimeRuleOutcomeCode::AbortedInstanceUnavailable,
                                    snap.policy_version, reject_reason);
            }
        }
        seq_guard.end();
    }

    return snap;
}

HotPathPlanSnapshot RuntimeRuleEvaluator::evaluate_for_event(
    std::string_view event_name,
    HotSwitchController & controller,
    const ExecutionFacts & facts,
    const RuntimeTelemetrySnapshot & telemetry,
    const std::function<SafeEpochReadiness()> & prepare_safepoint,
    std::optional<std::chrono::steady_clock::time_point> now_override) {
    const RuntimeControlEventKind ev = classify_runtime_control_event(event_name);
    if (ev == RuntimeControlEventKind::Unknown) {
        std::lock_guard<std::mutex> eval_lk(eval_mu_);
        const HotPathPlanSnapshot snap = controller.current_snapshot();
        const std::uint64_t cur_step = controller.safe_epoch_steps();
        {
            std::lock_guard<std::mutex> alk(audit_mu_);
            ++evaluations_;
            ++rejected_other_;
            record_event_locked(cur_step, 0xFFFFFFFFu, RuntimeRuleOutcomeCode::RejectedConflict,
                                snap.policy_version, TelemetryRejectReason::UnknownEvent);
        }
        return snap;
    }
    return evaluate_at_safe_epoch(controller, facts, telemetry, prepare_safepoint, now_override);
}

RuntimeRuleAuditSummary RuntimeRuleEvaluator::snapshot_audit_impl(
    std::uint64_t * out_max_observed_ver) const {
    RuntimeRuleAuditSummary out{};
    out.rules_loaded_count = total_rules_count_;
    out.load_rules_count = load_rules_count_;
    out.runtime_rules_count = runtime_rules_.size();

    std::array<PodRuntimeRuleAuditEvent, kMaxRuntimeRuleAuditEvents> copied_events{};
    std::size_t n_events = 0u;
    std::uint64_t max_obs = 1u;
    {
        std::lock_guard<std::mutex> alk(audit_mu_);
        out.committed_policy_version = last_committed_policy_version_;
        max_obs = std::max(last_committed_policy_version_, last_observed_policy_version_);
        out.runtime_rule_evaluations = evaluations_;
        out.runtime_rule_triggers = triggers_;
        out.runtime_rule_suppressed_by_lock = suppressed_by_lock_;
        out.runtime_rule_suppressed_by_cooldown = suppressed_by_cooldown_;
        out.runtime_rule_rejected_other = rejected_other_;
        n_events = event_count_;
        if (n_events > 0u) {
            const std::size_t start = (event_head_ + kMaxRuntimeRuleAuditEvents - n_events) %
                                      kMaxRuntimeRuleAuditEvents;
            for (std::size_t k = 0u; k < n_events; ++k) {
                copied_events[k] = event_ring_[(start + k) % kMaxRuntimeRuleAuditEvents];
                if (copied_events[k].new_policy_version > max_obs) {
                    max_obs = copied_events[k].new_policy_version;
                }
            }
        }
    }
    if (out_max_observed_ver != nullptr) {
        *out_max_observed_ver = max_obs;
    }

    out.recent_events.reserve(n_events);
    for (std::size_t k = 0u; k < n_events; ++k) {
        const auto & pev = copied_events[k];
        RuntimeRuleAuditEvent ev{};
        ev.step = pev.step;
        if (pev.rule_index == 0xFFFFFFFFu) {
            ev.rule_name = "<unknown_event>";
        } else if (pev.rule_index == 0xFFFFFFFEu) {
            ev.rule_name = "<telemetry_invalid>";
        } else {
            ev.rule_name = (pev.rule_index < runtime_rules_.size())
                ? runtime_rules_[pev.rule_index].name
                : std::string("unknown");
        }
        ev.outcome = runtime_outcome_name(pev.outcome);
        ev.new_policy_version = pev.new_policy_version;
        ev.detail = telemetry_reject_detail(pev.outcome, pev.reject_reason);
        out.recent_events.push_back(std::move(ev));
    }
    return out;
}

RuntimeRuleAuditSummary RuntimeRuleEvaluator::snapshot_audit() const {
    return snapshot_audit_impl(nullptr);
}

void RuntimeRuleEvaluator::snapshot_consistent_plan_and_audit(
    const HotSwitchController & controller,
    const ExecutionFacts & current_facts,
    HotSwitchPlanView & out_view,
    RuntimeRuleAuditSummary & out_audit) const {
    for (int attempt = 0; attempt < 64; ++attempt) {
        const std::uint64_t s1 = commit_seq_.load(std::memory_order_acquire);
        if ((s1 & 1u) != 0u) {
            std::this_thread::yield();
            continue;
        }
        HotSwitchPlanView view = controller.build_plan_view(current_facts);
        std::uint64_t max_obs_ver = 1u;
        RuntimeRuleAuditSummary audit = snapshot_audit_impl(&max_obs_ver);
        const std::uint64_t s2 = commit_seq_.load(std::memory_order_acquire);
        if (s1 == s2 &&
            audit.committed_policy_version <= view.policy_version &&
            max_obs_ver <= view.policy_version) {
            out_view = std::move(view);
            out_audit = std::move(audit);
            return;
        }
        std::this_thread::yield();
    }
    // Bounded fallback under heavy commit contention: serialize with eval_mu_ (outer lock),
    // and ensure view.policy_version is at least as fresh as audit's max observed version.
    std::lock_guard<std::mutex> eval_lk(eval_mu_);
    std::uint64_t max_obs_ver = 1u;
    out_audit = snapshot_audit_impl(&max_obs_ver);
    out_view = controller.build_plan_view(current_facts);
}

} // namespace ppr
