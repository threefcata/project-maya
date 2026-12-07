#pragma once

#include <algorithm>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

namespace maya::ds4::prefill {

// An immutable span must identify both a conversation and its reset generation.
// Head workers may be at different spans; a process-global seq_bind is unsafe.
struct Span {
    int seq = -1;
    uint64_t epoch = 0;
    int64_t position = 0;
    int rows = 0;
    size_t token_offset = 0;
    int session_chunk = 0;
};

struct Input {
    int seq = -1;
    uint64_t epoch = 0;
    int64_t position = 0;
    int rows = 0;
    // Absolute positions of checkpoint boundaries. Never cross one in a span.
    std::vector<int64_t> cuts;
};

// Round-robin chunks, not alternating whole prompts. The global span index
// selects inter-head handoff buffers; session_chunk is only a session-local
// position. They must not be conflated when lengths/checkpoints differ.
inline bool plan(const Input (&input)[2], int chunk, std::vector<Span>& output, std::string& error) {
    if (chunk <= 0 || input[0].seq < 0 || input[1].seq < 0 || input[0].seq == input[1].seq) {
        error = "invalid concurrent prefill sessions or chunk size";
        return false;
    }
    for (const auto& request : input) {
        if (request.position < 0 || request.rows <= 0 ||
            request.position > std::numeric_limits<int64_t>::max() - request.rows) {
            error = "invalid concurrent prefill token range";
            return false;
        }
        int64_t previous = request.position;
        for (int64_t cut : request.cuts) {
            if (cut <= previous || cut > request.position + request.rows) {
                error = "concurrent prefill checkpoint boundaries must be ordered and inside the span";
                return false;
            }
            previous = cut;
        }
    }
    std::vector<Span> staged;
    int consumed[2] = {}, chunks[2] = {};
    size_t cut_index[2] = {};
    bool remaining = true;
    while (remaining) {
        remaining = false;
        for (int i = 0; i < 2; ++i) {
            const auto& request = input[i];
            if (consumed[i] == request.rows) continue;
            remaining = true;
            const int64_t position = request.position + consumed[i];
            while (cut_index[i] < request.cuts.size() && request.cuts[cut_index[i]] <= position) ++cut_index[i];
            int rows = std::min(chunk, request.rows - consumed[i]);
            if (cut_index[i] < request.cuts.size())
                rows = (int) std::min<int64_t>(rows, request.cuts[cut_index[i]] - position);
            staged.push_back({request.seq, request.epoch, position, rows,
                              (size_t) consumed[i], chunks[i]++});
            consumed[i] += rows;
        }
    }
    output = std::move(staged);
    return true;
}

// Per-session commit frontier. Out-of-order head completions must not make
// incomplete prefill state visible to DSpark or decode.
class Frontier {
public:
    Frontier(int seq, uint64_t epoch, int64_t position) : seq_(seq), epoch_(epoch), position_(position) {}
    bool commit(const Span& span) {
        if (span.seq != seq_ || span.epoch != epoch_ || span.position != position_ || span.rows <= 0 ||
            position_ > std::numeric_limits<int64_t>::max() - span.rows) return false;
        position_ += span.rows;
        return true;
    }
    int64_t position() const { return position_; }
private:
    int seq_;
    uint64_t epoch_;
    int64_t position_;
};
} // namespace maya::ds4::prefill
