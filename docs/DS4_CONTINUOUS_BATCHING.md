# Continuous batching

Branch: `mixed-prefill-decode-pipeline`, based on `4aa57355`.

## Current status

- Small/window mixed mode has passed native numerical, DSpark and live tests.
- Experimental 512-row chunk mode has passed same-shaped session replay,
  rollback and live API isolation/cancellation tests.
- With diagnostic arithmetic controls, mixed decoder and prompt execution
  match independent isolated chunk execution exactly on the greedy fixture.
- Default fast chunk mode does **not** pass strict native numerical parity;
  broad quality and performance validation are still outstanding.
- Experimental changes are uncommitted and undeployed. Production is stopped.

## Scope

This first implementation targets a genuine mixed model pass containing one
decoder's next token and another session's known prompt tokens. Without
draft verification the split can be one decode row plus fifteen prompt rows.
DSpark verification consumes additional rows, leaving fewer prompt rows.
The default path's capacity is `verify_max()` (16 token positions).
Wider mixed batches are available only via the experimental chunk path
described below.

Enable with `--continuous-batching --parallel 2` in the expert-pool launcher.
It implies the shared prefill chunk queue for periods without a ready
decoder. Engine switch: `MAYA_DS4_CONTINUOUS_BATCH=1`.

## Execution

`Model::step_continuous` invokes the existing per-session multi-row kernels:
dense and expert computation batches both sessions, while attention, rotary
positions, compressor state, KV and index keys use each row's conversation.
There is no independent prefill pass followed by a decode pass.

When verifying drafts, only the decoder's window remains speculative. Every
known prompt row commits and seeds that session's drafter rings. The decoder
then uses its own `verify_multi(0)` decision and rollback. A rejected draft
must not undo the other session's prompt or drafter state.

The server prioritizes these mixed passes while a text prompt and an answer
are both active. Decode retains penalties, logit biases, random seed/counter,
thinking-budget handling, logprobs and DSpark proposal/verification. Prompt
checkpoints/final rows retain ordinary handling, with a small fallback piece
while decoding. Image prompts retain the existing path.

## Limits and validation

This is a latency-oriented small-batch path. Mixed prompt rows currently go
through the window kernels' full layers, rather than a per-row YOCO skip.
Ordinary large-chunk prefill, including YOCO, resumes without a ready decoder.
No large-chunk throughput improvement is claimed.

`MAYA_DS4_CONTINUOUS_CHECK=1` extends `--multi-check` with:

- Greedy and seeded sampled one-decode-plus-fifteen-prompt comparisons.
- Decoder continuation state and known-prompt continuation logits.
- Intentional draft rejection, checking that only the decoder rolls back.
- The prompt session's subsequent DSpark proposals, to check tap seeding.

The API test starts streaming decode first, then a separate long prefill.
It requires actual mixed-pass engine evidence and decode output events before
the prefilling request's first token. Existing overlap, slot-reuse and
cancellation tests follow.

HIP and CUDA builds passed. Numerical artifacts:
`/tmp/opencode/concurrent-prefill-dspark-20261207-123740`.
Greedy and seeded sampled 1+15 batches passed with zero decoder and prompt
continuation logit deltas. The deliberate-rejection 2+14 case also passed
with zero deltas, correct rollback/known-token positions, and identical
subsequent prompt-session DSpark proposals. Existing prefill and
multi-session/DSpark regressions passed too.

Live streaming/API validation passed:
`/tmp/opencode/concurrent-prefill-dspark-20261207-124007`.
The decoder emitted while the other request was still awaiting its first
token, and engine logs confirmed actual mixed model passes. The decoder
completed its requested 128 generated tokens. Existing tagged-response
isolation, subsequent DSpark decoding, slot reuse and disconnect-survivor
tests passed. Test processes were stopped.

Production has been stopped with
the user's authorization and must not be restored until explicitly requested.
Its deployed binaries still correspond to the preceding shared-queue commit.

## Experimental chunk-sized mixed passes (in progress)

`--continuous-batching --continuous-prefill-rows 512` requests a larger
prompt segment in each mixed pass. The total is bounded by the configured
prefill chunk capacity; decoder verification still fits `verify_max()`.
The default remains the validated small-row mode.

Chunk attention is now segmented by conversation inside one combined batch.
Input projections, routing, shared-expert work and routed-expert work operate
on the combined decoder/prompt rows. Attention selects each segment's own
window, compressor, compressed KV, index keys and positions. Cross-head
compressed-cache transfers use separate segment staging slots, so one
session cannot overwrite another's publication.

Only decoder logits go through the output head. Decoder taps retain their
ordinary verify-window layout; prompt tail taps use a separate pinned buffer.
Speculative decoder ring/compressor backups are captured before its updates,
so `verify_multi(0)` can reject drafts without restoring prompt state.

This refactors ordinary chunk attention too, so the first validation sequence
rebuilds HIP/CUDA, reruns the known small-row regressions, then tests the
512-prompt-row path. Chunk arithmetic uses the chunk kernels and may differ
numerically from window decoding; numerical and sampling parity must be
measured, not assumed. No chunk-runtime or performance pass is claimed yet.
Mixed chunk rows currently compute full layers; per-row YOCO skipping within
these mixed passes is not implemented.

Both initial chunk builds passed, and the small-row regressions still passed
(`/tmp/opencode/concurrent-prefill-dspark-20261207-131732`).
The first 512-row numerical test failed
(`/tmp/opencode/concurrent-prefill-dspark-20261207-131949`): decoder logit
delta `0.739129722`, prompt delta `17.2732086`, and mismatched prompt DSpark
proposals. A concrete segment-view error was found: HC pre/post and combine
rows use padded strides 8 and 64, not the logical HC widths. That error is
corrected, and the same strict test is being rerun. No tolerance was relaxed,
and chunk mode is not numerically validated yet.

The stride-corrected rerun
(`/tmp/opencode/concurrent-prefill-dspark-20261207-132544`) still failed:
decoder delta `0.936107635`, prompt delta `1.41073275`, prompt seed mismatch.
The next diagnostic captures per-session activation samples at each layer's
post-attention and post-expert boundaries and compares the prompt segment
with isolated chunk prefill. This is to distinguish an additional
state/layout bug from mixed-batch arithmetic/backend differences.

Capture artifacts:
`/tmp/opencode/concurrent-prefill-dspark-20261207-133050/continuous-layers.bin`.
The sampled prompt activations already differed slightly at layer zero
(post-attention maximum `0.00015936791896820068`), with larger divergence
after experts and later layers. There was no single late-layer discontinuity
like the earlier stride corruption. This suggests arithmetic/backend
selection is involved but does not establish the remaining cause or quality
impact. A head-only prefill diagnostic is running to isolate helper dispatch.

The head-only diagnostic
(`/tmp/opencode/concurrent-prefill-dspark-20261207-133659`) also failed:
decoder delta `1.05973911`, prompt delta `1.33090544`, seed mismatch.
Thus helper prefill dispatch alone does not explain the remaining drift.
A causal shape-control test now performs ordinary single-session chunk
prefill with one extra row, restores the checkpoint immediately before it,
and compares the identical continuation. Its result is reported separately;
the original strict mixed check is unchanged.

The ordinary-only causal shape control at
`/tmp/opencode/concurrent-prefill-dspark-20261207-134121` also exceeded the
strict tolerance: changing a 512-row ordinary chunk to 513 rows, then
restoring before the extra row and taking the same continuation, produced
delta `1.49953461`. The mixed prompt delta was `1.33090544`. Thus cross-shape
bit-level parity is already absent in the ordinary chunk path; this does
not establish that mixed chunk arithmetic has unchanged quality.

A separate `MAYA_DS4_CONTINUOUS_REPLAY_CHECK` compares identical mixed
shapes while exchanging the physical session slots. It checks greedy and
seeded sampling, forced draft rejection, final positions, continuation
logits and subsequent prompt drafter proposals. This is a state/isolation
test, not a replacement for the recorded failing native/window comparison.
The native comparison also reports distribution KL and top-one agreement,
separately from its original unchanged pass/fail threshold.

## Layout audit

The logical dense operation remains `Y[T,N] = X[T,K] * W[N,K]^T`.
Its column-major BLAS call uses `m=N, n=T, k=K`, transposed weights,
activation leading dimension `ldx` and output leading dimension `ldy`.
Token-segment offsets must use physical feature strides, not the token count.

Reviewed chunk view strides:

| Buffer | Elements per token row |
|---|---:|
| hidden state | `hc * dim` |
| pre, attention pre/post | 8 |
| attention combine | 64 |
| normalized input, accumulator | `dim` |
| query low-rank activation | `q_lora` |
| KV / compressor projections | `head_dim` |
| top-k / candidate indices | existing padded stride helpers |

The HC padding error described above was real and has been fixed.
`tests/ds4_chunk_gemm_layout_hip.cpp` is an independent HIP BLAS layout test
using rectangular FP16 matrices, padded activation/output rows, nonzero
token-row offsets, input/output feature-column offsets, and sentinel guards.
It compares GPU results to a CPU dot-product reference. This tests the
BLAS orientation/leading-dimension contract; it is not by itself proof of
all model-level indexing or quality.

Same-shape replay artifacts:
`/tmp/opencode/concurrent-prefill-dspark-20261207-134614`.
All three 512-prompt-row cases passed with zero swapped-slot continuation
logit delta: greedy, seeded sampled, and deliberately rejected decoder
draft. Final positions and known-row commits matched; the prompt session's
subsequent DSpark proposals matched too. The existing prefill and generic
multi-session/DSpark regressions also passed. These establish the tested
same-shaped session-isolation/rollback behavior, not native/window quality
parity.

Live 512-row mixed-batch validation passed at
`/tmp/opencode/concurrent-prefill-dspark-20261207-135307`: decoder output
continued during prompt prefill, overlapping prompt isolation and subsequent
DSpark decode passed, and prompt slot reuse and disconnected-client survivor
isolation passed. The preceding run stopped at an outdated test assertion
requiring a two-prefill queue log; the rerun instead requires actual
continuous mixed-pass and chunk-execution evidence.

The independent HIP BLAS layout test passed all tested rectangular,
offset and padded-stride cases, including nonzero feature-column offsets.
This does not rule out indexing bugs elsewhere in the model.

The next numerical control replaces only chunk HC mixing's BLAS reduction
with the existing per-token decode HC kernel, under the diagnostic-only
`MAYA_DS4_CHUNK_NATIVE_HC_CHECK=1`. Ordinary and mixed chunk paths both use
that control; the original numerical tolerance is unchanged. Comparing
layer captures with and without it isolates this reduction from the dense
projections, attention and experts. Default execution is unchanged.

HC-control results:

- Default `/tmp/opencode/concurrent-prefill-dspark-20261207-135925`:
  decoder delta `0.936107635`, prompt delta `1.41073275`, seed mismatch.
  Native-to-mixed KL was `0.0127554894` for the decoder and `0.0409442998`
  for the prompt continuation. Top-one agreed for both tested distributions.
- Per-token HC `/tmp/opencode/concurrent-prefill-dspark-20261207-140146`:
  the sampling comparison failed (decoder top-one changed); decoder KL was
  `0.0265638894`. The ordinary-only shape-control delta was `1.7055335`.
- In both controls, layer-zero prompt post-attention activation samples had
  maximum difference `0.00015936791896820068`. Therefore replacing HC mixing
  does not remove the first observed mismatch. These are single fixtures,
  not a model quality benchmark.

The next diagnostic, `MAYA_DS4_CHUNK_SPLIT_PROJECT_CHECK=1`, matches
per-session Q/KV/compressor projection GEMM shapes to isolated chunk execution.
It is explicitly diagnostic: default projections remain fused; segmented
attention and shared expert execution are unchanged. It is combined with
the per-token HC control to locate the first post-attention mismatch.

Projection-shape control artifact:
`/tmp/opencode/concurrent-prefill-dspark-20261207-140635`.
Matching the isolated projection shapes, combined with per-token HC,
eliminated the sampled layer-zero prompt post-attention difference exactly.
Post-expert samples then differed by at most `4.731118679046631e-06`,
growing in subsequent layers. The full native-parity test still failed:
decoder top-one differed, with KL `0.016039273`.
This localizes the first observed difference to the projection path but
does not yet distinguish library arithmetic from a batched-path bug.
The next control retains fused projections, uses per-token HC and sets
`DS4_LT=0` to isolate hipBLASLt kernel selection.

The fused projection / hipBLASLt-disabled control
(`/tmp/opencode/concurrent-prefill-dspark-20261207-140942`) likewise had
zero sampled layer-zero prompt post-attention delta. Its first sampled
post-expert delta was `4.544854164123535e-06`. Decoder top-one still differed
from native execution (KL `0.0151222532`). This implicates hipBLASLt in the
original first-layer projection difference, but does not resolve expert or
native-window-versus-chunk differences.

The next control also disables prefill helper dispatch and expert tensor-core
kernels. The strict checker now captures prompt diagnostics even if decoder
sampling differs: its continuation is teacher-forced to the reference token
to avoid comparing different token histories. Sampling disagreement still
fails the final verdict; position/rollback disagreement still stops the test.

Expert tensor-core / prefill-helper-disabled control:
`/tmp/opencode/concurrent-prefill-dspark-20261207-141302`.
Both sampled layer-zero boundaries matched exactly. Layer-one
post-attention samples first differed (maximum `0.00015118718147277832`).
Full parity still failed: decoder delta `1.18676543`, prompt delta
`1.31310833`, prompt seed mismatch. Tested top-one distributions agreed;
the prompt continuation KL was `0.021661726`, not a quality pass criterion.
The follow-up combines matched projection shapes with this control and
also disables the small-expert fast path, avoiding its row-count threshold.

Combined control artifact:
`/tmp/opencode/concurrent-prefill-dspark-20261207-141658`.
Full parity still failed (decoder delta `1.01392746`, prompt delta
`1.34894013`), although subsequent prompt drafter proposals matched.
Inspecting individual sampled rows showed that only prompt row 511
differed at layer-one post-attention; rows 0 through 510 matched exactly.
Layer zero's sampled boundaries were both exact. This points to the
Engram projection's physical 256-row slabs: the extra decoder row moves
the last prompt row into a one-row slab instead of the isolated prompt's
full slab. The projection-shape diagnostic now also aligns Engram slab
boundaries with session segments to test this specific hypothesis.

Engram-aligned control:
`/tmp/opencode/concurrent-prefill-dspark-20261207-142212`.
Sampled prompt activations matched exactly through layer 15, including both
post-attention and post-expert boundaries. Layer 16 post-attention matched;
its post-expert samples first differed, by `1.4901161193847656e-08`.
The layer-one boundary effect is therefore removed by matching Engram slabs.
Full parity still failed (decoder delta `0.92718792`, prompt delta
`1.37852502`, seed proposals matched). The shape diagnostic next also matches
the shared expert's gate/up/down GEMM shapes. None of these diagnostic
controls are enabled by default or constitute validation of the fast path.

Matching shared-expert projections did not change the prompt result:
`/tmp/opencode/concurrent-prefill-dspark-20261207-142654` still first differed
at sampled layer 16 post-expert, by `1.4901161193847656e-08`.
The next control enables existing `MAYA_DS4_LANE_PARITY=1`, which uses the
chunk expert exact-sum buffer (and parity-mode expert activation arithmetic).
This tests the remaining routed-expert contribution order hypothesis;
the strict native parity criterion remains unchanged.

Correction: the run at
`/tmp/opencode/concurrent-prefill-dspark-20261207-143005` did **not**
activate exact summation. `gg::lane_parity_on()` unconditionally returns
false under HIP, so `MAYA_DS4_LANE_PARITY=1` had no effect. Its unchanged
result is inconclusive for the sum-order hypothesis.
`MAYA_DS4_CHUNK_EXACT_SUM_CHECK=1` now selects only the existing integer
chunk accumulator on either backend, without enabling CPU/GPU lane parity
or changing the expert pick-order policy. Buffer allocation logs explicitly
confirm activation. Default execution remains unchanged.

Active exact-sum control:
`/tmp/opencode/concurrent-prefill-dspark-20261207-143612`.
Activation was logged on all three heads. The ordinary-only shape-control
delta and prompt continuation delta were both **zero**, prompt KL was zero,
and subsequent prompt drafter proposals matched. All 80 captured prompt
layer/phase boundaries matched exactly (16 activation samples per row).
The native decoder comparison still failed with delta `1.21747971`.

The next diagnostic adds an independent isolated one-token chunk reference,
using an explicit one-part `FeedPlan` (ordinary one-token `feed` selects the
window path). Its comparison is logged separately from the original strict
native/window check, which still fails when native logits differ. This
distinguishes isolated chunk arithmetic from mixed-session state handling;
the successful prompt result above applies only with all diagnostic controls.

Independent isolated chunk reference result:
`/tmp/opencode/concurrent-prefill-dspark-20261207-144038`.
Under the arithmetic controls, mixed decoder and prompt continuation logit
deltas were both **zero**, and prompt drafter proposals matched. The separate
original native/window comparison still failed: native versus isolated
one-token chunk delta was `1.21747971`, equal to native versus mixed decoder
delta. Thus the controlled mixed decoder result matches isolated chunk
arithmetic, not native window arithmetic. This is one greedy fixture and is
not a default-fast-path, quality, or broad speculative-parity validation.

Latest build/regression sweep:

- Current HIP and CUDA targets built successfully. Runtime tests below ran
  on HIP; a CUDA build is not a CUDA numerical runtime validation.
- `/tmp/opencode/concurrent-prefill-dspark-20261207-144608`: small-mode
  greedy, sampled and rejection checks passed; existing shared-prefill,
  multi-session and DSpark checks passed.
- `/tmp/opencode/concurrent-prefill-dspark-20261207-144838`: default fast
  chunk slot-swap replay passed greedy, sampled and rejection cases with
  zero continuation-logit difference; existing regressions also passed.
- `/tmp/opencode/concurrent-prefill-dspark-20261207-145109`: default fast
  chunk execution failed both reference comparisons. Against independent
  isolated chunk execution, decoder delta was `1.00457788`, prompt delta
  `1.41073275`, with mismatched prompt drafter proposals. Against native
  window execution, decoder delta was `0.936107635`.

Conclusion: the diagnostic controls explain and can eliminate the tested
mixed-versus-isolated chunk divergence, but the default fast path still has
shape-dependent numerical differences. Replay/isolation success must not be
reported as default independent-reference parity or quality validation.
