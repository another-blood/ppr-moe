#pragma once

#include <sqlite3.h>

#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>

namespace ppr::training_db {

inline void check(sqlite3 * db, int code) {
    if (code != SQLITE_OK) {
        throw std::runtime_error(sqlite3_errmsg(db));
    }
}

inline void execute(sqlite3 * db, const char * sql) {
    check(db, sqlite3_exec(db, sql, nullptr, nullptr, nullptr));
}

class Statement {
public:
    Statement(sqlite3 * db, const char * sql) : db_(db) {
        sqlite3_stmt * value = nullptr;
        const auto code = sqlite3_prepare_v2(db, sql, -1, &value, nullptr);
        statement_.reset(value);
        check(db, code);
    }

    Statement & text(int index, std::string_view value) {
        check(db_, sqlite3_bind_text(statement_.get(), index, value.empty() ? "" : value.data(), value.size(), SQLITE_TRANSIENT));
        return *this;
    }

    Statement & integer(int index, std::int64_t value) {
        check(db_, sqlite3_bind_int64(statement_.get(), index, value));
        return *this;
    }

    Statement & real(int index, double value) {
        check(db_, sqlite3_bind_double(statement_.get(), index, value));
        return *this;
    }

    bool row() {
        const auto code = sqlite3_step(statement_.get());
        if (code != SQLITE_ROW && code != SQLITE_DONE) {
            check(db_, code);
        }
        return code == SQLITE_ROW;
    }

    void done() {
        if (row()) {
            throw std::logic_error("unexpected result from catalog write");
        }
    }

    void reset() {
        check(db_, sqlite3_reset(statement_.get()));
    }

    std::string text(int index) const {
        const auto * value = sqlite3_column_text(statement_.get(), index);
        return value ? std::string(reinterpret_cast<const char *>(value), sqlite3_column_bytes(statement_.get(), index)) : "";
    }

    std::int64_t integer(int index) const { return sqlite3_column_int64(statement_.get(), index); }
    double real(int index) const { return sqlite3_column_double(statement_.get(), index); }

private:
    sqlite3 * db_;
    std::unique_ptr<sqlite3_stmt, decltype(&sqlite3_finalize)> statement_{nullptr, sqlite3_finalize};
};

class Transaction {
public:
    explicit Transaction(sqlite3 * db) : db_(db) { execute(db_, "BEGIN IMMEDIATE"); }
    ~Transaction() {
        if (!committed_) {
            sqlite3_exec(db_, "ROLLBACK", nullptr, nullptr, nullptr);
        }
    }
    void commit() {
        execute(db_, "COMMIT");
        committed_ = true;
    }
private:
    sqlite3 * db_;
    bool committed_ = false;
};

} // namespace ppr::training_db
