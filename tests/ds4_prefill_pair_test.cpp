#include "../src/ds4/ds4_prefill_pair.hpp"
#include <cstdio>
#include <cstdlib>

using namespace maya::ds4::prefill;
static void require(bool value) { if (!value) std::abort(); }

int main() {
    const Input input[2] = {{0, 17, 900, 2500, {1200, 3000}},
                            {1, 21, 42, 1100, {1000}}};
    std::vector<Span> spans;
    std::string error;
    require(plan(input, 1024, spans, error));
    Frontier frontier[2] = {{0, 17, 900}, {1, 21, 42}};
    int tokens[2] = {};
    int chunk[2] = {};
    for (const auto& span : spans) {
        require(span.rows > 0 && span.rows <= 1024);
        require(span.token_offset == (size_t) tokens[span.seq]);
        require(span.session_chunk == chunk[span.seq]++);
        require(frontier[span.seq].commit(span));
        tokens[span.seq] += span.rows;
        for (auto cut : input[span.seq].cuts)
            require(!(span.position < cut && span.position + span.rows > cut));
    }
    require(tokens[0] == 2500 && tokens[1] == 1100);
    require(frontier[0].position() == 3400 && frontier[1].position() == 1142);
    require(spans[0].seq == 0 && spans[1].seq == 1);
    Frontier start(0, 17, 900);
    Span stale = spans[0];
    ++stale.epoch;
    require(!start.commit(stale));
    require(!start.commit(spans[1]));
    stale = spans[0];
    ++stale.position;
    require(!start.commit(stale));
    require(start.commit(spans[0]));
    require(!start.commit(spans[0]));
    const auto preserved = spans.size();
    Input invalid[2] = {input[0], input[1]};
    invalid[1].seq = invalid[0].seq;
    require(!plan(invalid, 1024, spans, error) && spans.size() == preserved);
    invalid[1] = input[1];
    invalid[0].cuts = {1200, 1100};
    require(!plan(invalid, 1024, spans, error) && spans.size() == preserved);
    require(!plan(input, 0, spans, error));
    std::puts("DS4 concurrent chunk plan/frontier tests passed");
}
