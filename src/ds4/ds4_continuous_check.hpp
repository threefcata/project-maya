#pragma once

#include "ds4_model.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace maya::ds4 {

// Same kernel shape and arithmetic, different physical conversation slots.
// This is a separate state/isolation test, not a replacement for native
// window-versus-chunk numerical comparisons below.
inline bool continuous_chunk_replay_check(Model& m, const std::vector<int>& ids, std::string& error) {
    if (m.seq_count() != 2 || ids.size() < 12) {
        error = "chunk replay needs two sessions and twelve input ids";
        return false;
    }
    const int rows = std::min(512, m.continuous_prompt_capacity(2));
    if (rows <= m.verify_max()) { error = "chunk replay requires chunk-sized mixed mode"; return false; }
    std::vector<int> prompt;
    for (int i = 0; i < rows; ++i) prompt.push_back(ids[((size_t) i + 5) % ids.size()]);
    for (int mode = 0; mode < 3; ++mode) {
        const bool spec = mode == 2;
        if (spec && !m.has_drafter()) continue;
        const float temperature = mode == 1 ? 0.8f : 0.0f;
        std::vector<float> reference_decode, reference_prompt;
        std::vector<int> reference_seed;
        int reference_next = -1, reference_accepted = -1;
        for (int swap = 0; swap < 2; ++swap) {
            const int decoder = swap, reader = 1 - swap;
            for (int role = 0; role < 2; ++role) {
                m.seq_bind(role == 0 ? decoder : reader);
                m.reset();
                if (!m.feed(ids.data(), role == 0 ? 12 : 7, 1, error)) return false;
            }
            m.seq_bind(decoder);
            std::vector<int> draft;
            std::vector<float> confidence;
            if (spec && !m.draft(ids[3], draft, confidence, error)) return false;
            const int window[2] = {ids[3], 1};
            if (!m.step_continuous(decoder, window, spec ? 2 : 1,
                                   reader, prompt.data(), rows, spec, error)) return false;
            int accepted = 0, next = -1;
            if (spec) {
                draft.assign(1, 1);
                if (!m.verify_multi(0, draft, temperature, 0.95f, 20, 0.0f, 42, 7,
                                    accepted, next, error)) return false;
                if (accepted != 0) { error = "chunk replay rejection fixture was accepted"; return false; }
            } else next = m.sample_multi(0, temperature, 0.95f, 20, 0.0f, 42, 7);
            if (next < 0 || m.seq_pos(decoder) != 13 + accepted || m.seq_pos(reader) != 7 + rows) {
                error = "chunk replay position/known-row commit mismatch";
                return false;
            }
            std::vector<float> decode_logits, prompt_logits;
            if (!m.step(next, true, error) || !m.logits(decode_logits)) return false;
            m.seq_bind(reader);
            if (!m.step(ids.back(), true, error) || !m.logits(prompt_logits)) return false;
            std::vector<int> seed;
            if (m.has_drafter() && !m.draft(ids.back(), seed, confidence, error)) return false;
            if (swap == 0) {
                reference_decode = std::move(decode_logits);
                reference_prompt = std::move(prompt_logits);
                reference_seed = std::move(seed);
                reference_next = next;
                reference_accepted = accepted;
            } else {
                float delta = 0;
                if (decode_logits.size() != reference_decode.size() || prompt_logits.size() != reference_prompt.size()) {
                    error = "chunk replay logits size mismatch";
                    return false;
                }
                for (size_t i = 0; i < decode_logits.size(); ++i) {
                    if (!std::isfinite(decode_logits[i]) || !std::isfinite(reference_decode[i])) return false;
                    delta = std::max(delta, std::fabs(decode_logits[i] - reference_decode[i]));
                }
                for (size_t i = 0; i < prompt_logits.size(); ++i) {
                    if (!std::isfinite(prompt_logits[i]) || !std::isfinite(reference_prompt[i])) return false;
                    delta = std::max(delta, std::fabs(prompt_logits[i] - reference_prompt[i]));
                }
                const bool ok = delta <= 1e-3f && next == reference_next &&
                                accepted == reference_accepted && seed == reference_seed;
                std::printf("continuous replay check: mode=%d prompt_rows=%d swapped_slot_delta=%.9g accepted=%d seed_same=%s %s\n",
                            mode, rows, delta, accepted, seed == reference_seed ? "yes" : "no", ok ? "PASS" : "FAIL");
                if (!ok) { error = "chunk replay session isolation mismatch"; return false; }
            }
        }
    }
    return true;
}

// GPU regression: mixed token rows, not alternating independent model calls.
inline bool continuous_check(Model& m, const std::vector<int>& ids, std::string& error) {
    if (m.seq_count() != 2 || ids.size() < 12 || m.verify_max() < 4) {
        error = "continuous check needs two sessions and twelve input ids";
        return false;
    }
    const auto initialize = [&]() {
        for (int seq = 0; seq < 2; ++seq) {
            m.seq_bind(seq);
            m.reset();
            if (!m.feed(ids.data(), seq == 0 ? 12 : 7, 1, error)) return false;
        }
        m.seq_bind(0);
        return true;
    };
    const auto difference = [&](const std::vector<float>& expected, const std::vector<float>& actual) {
        if (actual.size() < expected.size()) return INFINITY;
        float maximum = 0;
        for (size_t j = 0; j < expected.size(); ++j) {
            if (!std::isfinite(expected[j]) || !std::isfinite(actual[j])) return INFINITY;
            maximum = std::max(maximum, std::fabs(expected[j] - actual[j]));
        }
        return maximum;
    };
    const auto distribution = [&](const char* name, const std::vector<float>& expected,
                                  const std::vector<float>& actual) {
        if (actual.size() < expected.size() || expected.empty()) return;
        const auto eb = std::max_element(expected.begin(), expected.end());
        const auto ab = std::max_element(actual.begin(), actual.begin() + expected.size());
        double ez = 0, az = 0, kl = 0;
        for (size_t i = 0; i < expected.size(); ++i) {
            ez += std::exp((double) expected[i] - *eb);
            az += std::exp((double) actual[i] - *ab);
        }
        const double el = *eb + std::log(ez), al = *ab + std::log(az);
        for (size_t i = 0; i < expected.size(); ++i) {
            const double ep = expected[i] - el, ap = actual[i] - al;
            kl += std::exp(ep) * (ep - ap);
        }
        std::printf("continuous distribution: case=%s kl_native_to_candidate=%.9g top1_same=%s\n",
                    name, kl, eb - expected.begin() == ab - actual.begin() ? "yes" : "no");
    };
    // Warm the ordinary path before taking any numerical reference.
    if (!initialize() || !m.step(ids[3], true, error)) return false;
    for (int mode = 0; mode < 3; ++mode) {
        const bool speculative = mode == 2;
        if (speculative && !m.has_drafter()) continue;
        const float temperature = mode == 1 ? 0.8f : 0.0f;
        int prompt_rows = m.verify_max() - (speculative ? 2 : 1);
        if (const char* rows = std::getenv("MAYA_DS4_CONTINUOUS_CHECK_ROWS")) {
            prompt_rows = std::atoi(rows);
            if (prompt_rows < 1 || prompt_rows > m.continuous_prompt_capacity(speculative ? 2 : 1)) {
                error = "continuous check exceeds configured row capacity";
                return false;
            }
        }
        std::vector<int> prompt;
        for (int i = 0; i < prompt_rows; ++i) prompt.push_back(ids[((size_t) i + 5) % ids.size()]);
        const int y = ids[3], probe = ids.back();
        std::vector<float> reference_logits, reference_decode, reference_prompt, actual;
        std::vector<float> chunk_logits, chunk_decode;
        int chunk_next = -1;
        std::vector<int> drafts, reference_seed;
        std::vector<float> confidence;
        int reference_accepted = 0, reference_next = -1;
        if (!initialize()) return false;
        if (speculative) {
            if (!m.draft(y, drafts, confidence, error)) return false;
            // An intentionally bad proposal must not roll back known prompt
            // tokens in the other conversation.
            drafts.assign(1, 1);
            if (!m.verify(y, drafts, temperature, 0.95f, 20, 0.0f, 42, 7,
                          reference_accepted, reference_next, error)) return false;
            if (reference_accepted != 0) {
                error = "continuous rejection fixture did not reject its proposal";
                return false;
            }
        } else {
            if (!m.step(y, true, error) || !m.logits(reference_logits)) return false;
            reference_next = m.sample(temperature, 0.95f, 20, 0.0f, 42, 7);
        }
        if (!m.step(reference_next, true, error) || !m.logits(reference_decode)) return false;
        m.seq_bind(1);
        if (!m.feed(prompt.data(), prompt_rows, 0, error) ||
            !m.step(probe, true, error) || !m.logits(reference_prompt)) return false;
        if (m.has_drafter() && !m.draft(probe, reference_seed, confidence, error)) return false;

        if (prompt_rows > m.verify_max()) {
            // Causal shape control: no mixed sessions. Read the same prompt
            // with one extra row, restore the snapshot immediately before
            // that row, then take the identical native continuation step.
            // Keep this diagnostic separate from the strict mixed check.
            if (!initialize()) return false;
            m.seq_bind(1);
            std::vector<int> padded = prompt;
            padded.push_back(probe);
            if (!m.feed_mark(padded.data(), (int) padded.size(), 1, 1, error) ||
                !m.restore(7 + prompt_rows) || !m.step(probe, true, error) || !m.logits(actual)) {
                error = "ordinary chunk shape-control execution failed";
                return false;
            }
            std::printf("continuous shape control: prompt_rows=%d ordinary_plus_one_row_delta=%.9g\n",
                        prompt_rows, difference(reference_prompt, actual));
            distribution("ordinary_shape_control", reference_prompt, actual);
            if (!speculative) {
                if (!initialize()) return false;
                // Explicit one-part plan selects the isolated chunk kernel
                // even for a single token; ordinary feed() would use a window.
                FeedPlan plan;
                plan.at = m.seq_pos(0);
                plan.n = 1;
                plan.logits_rows = 1;
                plan.ends = {1};
                if (!m.feed_part(plan, &y, 0, 1, error) || !m.logits(chunk_logits)) return false;
                chunk_next = m.sample(temperature, 0.95f, 20, 0.0f, 42, 7);
                if (!m.step(reference_next, true, error) || !m.logits(chunk_decode)) return false;
                std::printf("continuous decoder arithmetic: native_vs_isolated_chunk_delta=%.9g\n",
                            difference(reference_logits, chunk_logits));
            }
        }
        if (!initialize()) return false;
        if (speculative && !m.draft(y, drafts, confidence, error)) return false;
        const int window[2] = {y, 1};
        if (!m.step_continuous(0, window, speculative ? 2 : 1,
                              1, prompt.data(), prompt_rows, speculative, error)) return false;
        float decode_delta = 0;
        float chunk_delta = 0;
        int accepted = 0, next = -1;
        if (speculative) {
            drafts.assign(1, 1);
            if (!m.verify_multi(0, drafts, temperature, 0.95f, 20, 0.0f, 42, 7,
                                accepted, next, error)) return false;
        } else {
            if (!m.logits(actual)) return false;
            decode_delta = difference(reference_logits, actual); // decoder is row zero
            if (prompt_rows > m.verify_max()) distribution("mixed_decode", reference_logits, actual);
            if (!chunk_logits.empty()) chunk_delta = difference(chunk_logits, actual);
            next = m.sample_multi(0, temperature, 0.95f, 20, 0.0f, 42, 7);
        }
        const bool sample_same = next == reference_next;
        if (accepted != reference_accepted ||
            m.seq_pos(0) != 13 + accepted || m.seq_pos(1) != 7 + prompt_rows) {
            error = "continuous batch rollback or known-token commit mismatch";
            return false;
        }
        // Capture the prompt even if decoder sampling differs. Teacher-force
        // the reference continuation so its logits compare identical tokens.
        // A different sampled token still fails the final strict verdict.
        if (!sample_same)
            std::printf("continuous sampling mismatch: reference=%d candidate=%d\n", reference_next, next);
        m.seq_bind(0);
        if (!m.step(reference_next, true, error) || !m.logits(actual)) return false;
        if (prompt_rows > m.verify_max()) distribution("mixed_decode_continuation", reference_decode, actual);
        if (!chunk_decode.empty()) chunk_delta = std::max(chunk_delta, difference(chunk_decode, actual));
        decode_delta = std::max(decode_delta, difference(reference_decode, actual));
        m.seq_bind(1);
        if (!m.step(probe, true, error) || !m.logits(actual)) return false;
        const float prompt_delta = difference(reference_prompt, actual);
        if (prompt_rows > m.verify_max()) distribution("mixed_prompt", reference_prompt, actual);
        std::vector<int> seed;
        if (m.has_drafter() && !m.draft(probe, seed, confidence, error)) return false;
        if (!chunk_logits.empty()) {
            const bool chunk_ok = chunk_delta <= 1e-3f && prompt_delta <= 1e-3f &&
                                  next == chunk_next && seed == reference_seed;
            std::printf("continuous chunk arithmetic check: decode_delta=%.9g prompt_delta=%.9g seed_same=%s %s\n",
                        chunk_delta, prompt_delta, seed == reference_seed ? "yes" : "no",
                        chunk_ok ? "PASS" : "FAIL");
        }
        const bool ok = sample_same && decode_delta <= 1e-3f && prompt_delta <= 1e-3f && seed == reference_seed;
        std::printf("continuous check: mode=%s decode_rows=%d prompt_rows=%d decode_delta=%.9g prompt_delta=%.9g accepted=%d seed_same=%s %s\n",
                    speculative ? "rejection" : mode == 1 ? "sampled" : "greedy",
                    speculative ? 2 : 1, prompt_rows, decode_delta, prompt_delta, accepted,
                    seed == reference_seed ? "yes" : "no", ok ? "PASS" : "FAIL");
        if (!ok) { error = "continuous numerical/DSpark seed mismatch"; return false; }
    }
    return true;
}
} // namespace maya::ds4
