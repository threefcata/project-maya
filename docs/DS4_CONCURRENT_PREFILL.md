# Two-session prefill with DSpark

Branch: `concurrent-prefill-dspark`, based on
`multi-head-gpu-multi-worker-pool`.

## Current status

**Shared-queue rewrite:** the scheduler now offers work from any
ready text sessions, including one alone, to a single bounded chunk FIFO.
The ordinary per-session planner supplies each chunk's YOCO layer/row cuts;
the pipeline no longer forces every offered row through every layer.
HIP/CUDA builds, the long numerical/DSpark regression, and API
isolation/cancellation tests passed. Both sessions matched their
single-session reference logits exactly. Shared-queue throughput was
2560.32 aggregate tok/s versus 2515.77 for one synthetic request in a
single-sample comparison; per-session latency approximately doubled.
See the final shared-queue sections for artifacts and limitations.

### Earlier paired-executor validation (historical)

The paired **large-chunk executor is implemented**, opt-in via
`--concurrent-prefill-chunks --parallel 2`. Both HIP and CUDA builds passed.
With fixed helper placement, overlapping 129/98-row chunks matched the
single-session chunk reference exactly (continuation logits and all 160
captured layer/phase samples). Generic multi-session DSpark checks passed.
Final validation also passed for 512/481-row spans without diagnostic
captures: continuation logits matched exactly, and each session's immediate
DSpark draft plus verification result matched its single-session reference.

The final API run passed repeated 512-row pairs, isolation, slot reuse and
disconnect cancellation with the fixed-helper scheduling change.
No throughput speedup is established. Production remains
stopped; its binaries and persistent KV have not been replaced.

The sections below preserve the implementation/validation history, including
the earlier microbatch-only stage and failed intermediate chunk tests.

## Opt in

Add `--concurrent-prefill --parallel 2` to `tools/ds4/run-expert-pool.py`.
For the large-chunk pipeline use `--concurrent-prefill-chunks --parallel 2`
instead; it implies the scheduler option and fixed helper placement.
DSpark can remain enabled. The server setting is
`MAYA_DS4_CONCURRENT_PREFILL=1`; without it the existing scheduler is unchanged.
Do not run this against production binaries until rebuilding.

The scheduler can combine known prompt spans from two admitted text sessions
into a single mixed-session model pass. Attention uses each row's conversation
and absolute position, while matrix products and expert work batch the rows.
The existing multi-session state machinery keeps window rings, compressor
state, compressed KV, index state and DSpark rings separate.

`Model::prefill_multi` calls `step_runs(..., spec=false)`: these are known
prompt tokens, not draft proposals. All rows commit; each row seeds only its
own session's drafter state. There is no speculative verification/rollback of
prompt rows. Ordinary DSpark generation follows after prompt completion.

Progress and cancellation are checked between batches. The server leaves
checkpoint boundaries and final prompt tokens to the ordinary feed path,
which owns prefix snapshots, marks, first-answer sampling and request timing.
Image prompts use ordinary prefill. When only one prompt remains, the existing
chunked path remains available.

## Scope and performance limitation

This first version performs **mixed-session window microbatching**, not two
independent chunk-prefill threads. It batches at most `verify_max()` rows in
total, divided between the two sessions. Calling the existing single-model
prefill API from two threads would race shared scratch, global binding and
the drafter.

This is a genuine shared computation pass rather than alternating whole
prompt pieces, but it is **not a large-chunk concurrent prefill fast path**.
It can be substantially slower than FP16/MMQ chunk prefill for long prompts.
Do not claim improved throughput without measurement. Large prompt batches
require extending the chunk attention/routing machinery to carry conversation
boundaries and independent positions, plus correctly sized per-session state.

## Validation

An opt-in extension to the existing `--multi-check` regression is available
with `MAYA_DS4_PREFILL_CHECK=1`. It compares continuation logits from unequal
mixed-session prompt spans against individually fed reference spans, checks
per-session positions, rejects nonfinite logits and requires maximum absolute
logit error no greater than `1e-3`. Existing multi-check generation and DSpark
verification tests run afterward.

Required GPU validation before rollout:

- Run that regression with DSpark enabled and disabled.
- Two simultaneous distinct tagged prompts, different lengths and prefix cuts.
- Verify `concurrent-prefill batches=...` counters actually advance.
- Cancel one prompt; confirm the other continues without cross-session output.
- Finish both prompts and confirm actual DSpark drafting/verification afterward.
- Check image fallback and prompt slot reuse.

Local Python syntax and diff checks passed. Both isolated HIP and CUDA builds
passed. No production server changes or runtime GPU tests have been made.

The experiment notes carried into this branch were pre-existing uncommitted
documentation; they are not part of this implementation.

## Work toward a large-chunk pipeline

`ds4_prefill_pair.hpp` adds a CPU-testable planner for interleaving large
chunks from two sessions. Each immutable span carries its session, generation,
absolute position, token offset and per-session chunk index. Checkpoint cuts
are never crossed. The global span index is distinct from a session's chunk
index, so inter-head buffer flags cannot accidentally match the wrong prompt.
Generation-tagged commit frontiers reject stale, duplicate and out-of-order
completion. Invalid plans leave the prior plan untouched.

The model's cache-pointer selection is now factored into `seq_point_device`.
This repoints only the selected head's layer members and source-cache columns,
instead of moving global token/checkpoint state or repointing another head.
The existing `seq_point` delegates to it for all devices, preserving its
ordinary behavior.

The planner/frontier test passed locally with warnings treated as errors.
It covers unequal prompt lengths and positions, checkpoint splits, generation
mismatch, duplicate completion, invalid inputs and contiguous commit.

**These are prerequisites, not an enabled chunk-concurrent execution path.**
The remaining integration must supply immutable session token/Engram views
to each head worker, session-tagged inter-head activation/cache handoffs,
per-session checkpoint outputs and DSpark tap capture/seeding after the
appropriate session's final committed chunk. Process-global `sq_pt`, callbacks,
statistics and prefix state must not be mutated concurrently. The small-row
mode remains the only enabled mixed-session executor until that work is done.

The user subsequently authorized runtime validation and said production need
not be restored after subsequent work.

## Mixed-session window validation

Artifacts: `/tmp/opencode/concurrent-prefill-dspark-20261207-011122`.
The two overlapping tagged prompts completed with no cross-session tag leakage.
Logs confirmed actual `concurrent-prefill batches=...` execution and subsequent
DSpark acceptance. A later tagged request passed prompt-slot reuse.

This tested the small-row executor with three XTX heads, the NVIDIA helper
pool, parallel two, DSpark/YOCO/vision enabled, context 32768 and chunk 512
for ordinary-path fallback. It does not validate the planned large-chunk
executor, numerical logit parity, or cancellation during a mixed batch.

The validation driver had already been launched with restoration enabled
before the user waived restoration; it restored production at completion.
The subsequent state-isolation HIP build passed separately.

## Full-build validation follow-up

Both HIP and CUDA `maya-ds4` targets built successfully after the
device-local state-selection refactor. The standalone chunk planner/frontier
test also passed with warnings treated as errors.

The first strict numerical continuation test **failed**:
`/tmp/opencode/concurrent-prefill-dspark-20261207-013317/engine.log`.
The mixed-session continuation differed from a token-at-a-time reference by
up to approximately `0.279` in absolute logits for session zero, exceeding
the existing `1e-3` limit. No tolerance was relaxed. Additional diagnostics
compare repeated single-token execution and ordinary feed against that same
reference, to distinguish baseline kernel differences from mixed-session
state errors.

Consequently the implementation is **not numerically validated or ready for
rollout**, despite earlier tagged-output tests passing. The numerical failure
also prevented that invocation's subsequent multi-check/DSpark regressions
from running. Production was left stopped as requested.

Diagnostic follow-up:
`/tmp/opencode/concurrent-prefill-dspark-20261207-013850/engine.log`.
For session zero the identical token-at-a-time repeat and ordinary feed both
differed from the initial reference by `0.279454112`, while mixed-session
prefill matched ordinary feed exactly. For session one all recorded deltas
were zero. Thus the initial failure does not isolate a mixed-session
regression: the reference itself changed on repeat. Its cause remains
unresolved. The revised diagnostic retains the cold-reference differences and
requires agreement within the same `1e-3` tolerance between the subsequent
single-token repeat, ordinary feed, and mixed-session pass.

The independent API run at
`/tmp/opencode/concurrent-prefill-dspark-20261207-013608` failed with HTTP 400.
Only one prompt completed and no mixed-session batch counter was recorded,
so this run does not validate overlap, slot reuse or cancellation. Subsequent
test requests preserve HTTP error bodies for diagnosis.

The next stable-reference validation attempt
(`/tmp/opencode/concurrent-prefill-dspark-20261207-023147`) failed before
loading the model: the HIP engine reported `maya-ds4: no CUDA device`
(the shared backend wording). Independent `rocminfo` also failed with
`HSA_STATUS_ERROR_OUT_OF_RESOURCES`. All three AMD cards remained visible
in PCI enumeration, device nodes existed and the account had render access;
NVIDIA enumeration succeeded. RAM and shared-memory availability did not
appear exhausted. This is a ROCm initialization blocker, not a numerical
test result. No GPU reset, driver reload or reboot was attempted.

## Work resumed after ROCm recovery

At the next check ROCm enumerated all three XTXs. The numerical microbatch
test then completed successfully:
`/tmp/opencode/concurrent-prefill-dspark-20261207-095503`.
The stable-reference assertions passed. The original cold-reference delta
was still reported rather than hidden. Existing multi-check tests reported
identical tokens, bit-identical logits in all six compared continuation rows,
and successful sequential and batched DSpark verification.

### Experimental chunk executor (validation pending)

`--concurrent-prefill-chunks --parallel 2` enables a new paired chunk executor
(`MAYA_DS4_CONCURRENT_PREFILL_CHUNKS=1` together with the scheduler switch).
It submits one chunk per session to the existing multi-head chunk pipeline.
The first head can process session B while a later head processes session A.
Each chunk has a global handoff fence and a separate conversation identity.
This is chunk pipelining, not concatenating two sessions into one attention
sequence or running unsafe concurrent `feed()` calls.

Per-head pointer selection isolates each session's rings and compressed KV.
Embedding and Engram reads use parked, immutable session token histories.
Each session has its own pinned DSpark tap buffer; after the heads join,
its taps seed only its own drafter rings. No combined token count is applied
to the globally bound conversation. The executor synchronizes seeding before
reusing drafter scratch and freeing tap memory.

Initial support is restricted to two text sessions and straight whole-layer
splits (no TP members, backtracking splits, remote part server or per-session
abliteration). Unsupported placements retain microbatching. Checkpoints,
final prompt rows and images remain on the ordinary scheduler path. Paired
chunks compute all layers rather than applying a cross-session YOCO skip
plan; the production YOCO setting is not disabled globally.

Both HIP and CUDA builds of this executor passed. It has **not yet passed
chunk runtime validation**; the first numerical/DSpark check is running.
Cancellation is checked between paired batches, not independently within a
running pair. No throughput improvement is claimed.

The existing `serve/test_multi.py` suite passed all 17 CPU/fake-engine tests.
It emitted unclosed-pipe `ResourceWarning`s. These tests cover the service's
multi-request handling, not the new GPU chunk executor.

The first chunk numerical run
(`/tmp/opencode/concurrent-prefill-dspark-20261207-100202`) executed and
committed paired spans of 129 and 98 rows, but failed strict numerical checks.
Session zero's continuation differed from ordinary feed by `0.583511353`;
session one's matched ordinary feed exactly. Token-at-a-time repeats were
also unstable, and differed substantially from ordinary chunk prefill.
The next diagnostic uses repeated single-session chunk prefill as its
reference, retaining the same `1e-3` limit. This does not erase the failed
run or establish parity; the cause of session zero's difference is unresolved.

The API overlap attempt at
`/tmp/opencode/concurrent-prefill-dspark-20261207-100524` captured the HTTP 400
body: `AttributeError: 'Service' object has no attribute '_prompt_memo'`.
Concurrent first requests could observe `_lit_memo` before `_prompt_memo`
was initialized. `Service.render_ids` now publishes a complete memo pair
and keeps a local reference throughout each render. This fix was applied to
the isolated test server only; production service files were not changed.
The deterministic two-request constructor-race regression passed, as did
`test_prompt_memo.py` (28 tests reported, 11 optional-tokenizer skips).

Matched-kernel chunk references at
`/tmp/opencode/concurrent-prefill-dspark-20261207-100746` were stable across
all ordinary-feed repeats. Session zero still differed by `0.583511353`
after paired execution; session one matched exactly. This confirms a chunk
path parity failure independent of the single-token/FP16-GEMM comparison.
`MAYA_DS4_PAIR_SERIAL_CHECK` adds a diagnostic barrier between paired chunks
to distinguish session plumbing from cross-head overlap; it is not a
production optimization or a correctness workaround.

After the service race fix, the API chunk test passed:
`/tmp/opencode/concurrent-prefill-dspark-20261207-101105`.
Logs confirmed repeated paired 512-row chunks (including unequal tails),
two isolated tagged answers, actual subsequent DSpark acceptance, and slot
reuse. A disconnected streaming request was recorded as cancelled while
the other session completed correctly; paired execution occurred before
the cancellation. These functional successes do not override the outstanding
strict numerical failure. The serialized-pipeline numerical diagnostic is
running next.

The serialized diagnostic at
`/tmp/opencode/concurrent-prefill-dspark-20261207-101355` passed: both
sessions' continuation logits matched all single-session chunk references
exactly, and the subsequent multi-session/DSpark regressions passed.
Since the overlapping run failed with the same session plumbing, this narrows
the failure to overlap-dependent behavior rather than a general chunk
reference mismatch.

`MAYA_DS4_PAIR_LAYER_CHECK` optionally captures one activation row per layer
and chunk into separate pinned buffers, then hashes them after the heads
join. It avoids synchronizing the compute stream at each capture, to help
locate the first overlap-dependent divergence without serializing the run.
This diagnostic is disabled by default.

The layer-capture run at
`/tmp/opencode/concurrent-prefill-dspark-20261207-101923` reproduced the
numerical failure without serializing chunks. Session zero's captured row
first diverged at layer 22 and stayed divergent through layer 39; session
one matched at every layer. The follow-up capture also records the
post-attention/pre-expert row to narrow the first mismatch further.

The phase capture at
`/tmp/opencode/concurrent-prefill-dspark-20261207-102441` first differed
already in layer 22's attention output, before its expert computation.
Because that diagnostic captured only the final token row, the next version
samples 16 activation components from every token row. It remains an opt-in
nonblocking pinned-memory capture, not a change to model arithmetic.

Sampling every token row at
`/tmp/opencode/concurrent-prefill-dspark-20261207-102935` moved the first
observed divergence to layer 21's **post-expert** output; its attention
samples matched. The layer-22 attention mismatch is downstream of that.
Helper cold-swap placement is backlog-dependent, so an overlapping run can
change expert execution assignment even when session cache state is correct.
A no-cold-swap diagnostic is running to test that possibility; it is not a
confirmed cause yet.

The no-cold-swap test at
`/tmp/opencode/concurrent-prefill-dspark-20261207-103232` made session zero
match exactly, but session one diverged after layer 37's experts
(`0.153343201` continuation delta). Eliminating cold swaps alone is therefore
not a fix. Resident-helper queue pressure can still change the execution
assignment through fallback.

Chunk mode now requests fixed helper placement
(`MAYA_DS4_PREFILL_FIXED_HELPERS=1`, also the default when the chunk executor
environment switch is enabled). Resident ownership and cold-swap selection
do not depend on other heads' backlog. A selected helper's full queue or
mailbox applies bounded backpressure instead of silently choosing a different
arithmetic path. Unavailable helpers fail the request rather than changing
that assignment. Ordinary non-chunk mode retains its existing scheduling
policy. This policy is under validation; no numerical fix is claimed yet.

The numerical regression has also been extended to compare the first DSpark
draft and verification result immediately after each session's paired
prefill, not only generic DSpark tests on freshly reset short prompts.

Fixed-placement validation at
`/tmp/opencode/concurrent-prefill-dspark-20261207-103947` passed without
serializing the heads: both sessions' continuation logits matched exactly,
all 160 paired layer/phase sample hashes matched, and the generic
multi-session/DSpark checks passed. Both HIP and CUDA builds passed.
This isolates the prior mismatches to load-dependent expert execution
assignment for this fixture, rather than session KV corruption.

## Final validation on the current implementation

Both HIP and CUDA `maya-ds4` builds passed after the fixed-helper policy,
post-prefill DSpark checks and explicit text-only routing guard were included.
The routing guard prevents paired text chunks from consulting the globally
bound request's image state while their histories are parked.

Numerical artifacts:
`/tmp/opencode/concurrent-prefill-dspark-20261207-104629`.
No layer capture or serial diagnostic was enabled. Actual overlapping chunk
execution committed 512 rows for session zero and 481 for session one.
Both continuation logit comparisons had maximum absolute delta zero.
For each session, the next DSpark proposal contained five drafts, verification
accepted two, and the draft tokens, acceptance count and next token matched
the individually chunk-prefilled reference. The ordinary multi-session and
sequential/batched DSpark regression checks also passed.

API artifacts:
`/tmp/opencode/concurrent-prefill-dspark-20261207-104901`.
Overlapping tagged prompts, subsequent DSpark decoding, slot reuse and
disconnect-survivor isolation all passed. Logs recorded actual paired chunks
and cancellation during prompt reading. Each driver's cleanup stopped test
processes and left production stopped.

These are correctness/functional checks on this model and placement, not a
matched throughput benchmark or broad model-quality evaluation. Image
fallback, backtracking/TP placements, hardware-failure handling and long
production-context numerical comparisons were not validated here. The
earlier intermediate failure records remain above for reproducibility.

## Throughput benchmark procedure

The requested benchmark sequence uses the isolated current binaries and a
fresh experiment-only persistent KV directory:

1. One active uncached OpenCode session, using the existing session benchmark.
2. One synthetic request as a comparable synthetic baseline.
3. Two synthetic requests released together through a thread barrier.

The synthetic driver imports `synthetic_prompt` and the streaming measurement
routine from `/home/threefcata/code/api-prefill-benchmark/benchmark.py` on 116;
it does not modify that script. Each request targets 262144 tokens and adds
the original script's unique prefix. Actual token counts come from API
usage/timings, and any reported prefix reuse is rejected.

Settings: three XTX heads, seven NVIDIA helpers, parallel two (one active
request for the single tests), context 524288, 10/10/20 split, DSpark group
one, YOCO/vision enabled, chunk 3072, FP16 helper transport, eight cold-swap
slots, paired chunk prefill and fixed helper placement enabled, expert MMQ
override disabled. No serial or layer-capture diagnostic is enabled.

Per-session engine prefill rates and client TTFT are separate. Aggregate
synthetic throughput is the sum of actual uncached input tokens divided by
the interval from synchronized launch until **both** first tokens arrive.
It includes tokenization, HTTP and admission/queue delay; it is not the sum
of overlapping per-session engine rates. The sequential synthetic baseline
uses the same measurement. These are single samples in that order, not a
randomized multi-run performance study.

Drivers:
`/tmp/opencode/benchmark-chunk-prefill-throughput.py` and
`/tmp/opencode/run-synthetic-pair-benchmark.py`.
Test cleanup leaves production stopped and checks its original binary hashes.

## Shared session-tagged queue rewrite

`Model::prefill_queue` accepts a list of ready `PrefillInput` spans:
session, tokens, row count and rows remaining before the next checkpoint.
It invokes the existing chunk planner separately for each input, then places
the resulting tagged chunks in **one FIFO**. Ready sessions contribute their
next chunk round-robin; unequal lengths or a queue containing only one session
need no special paired launch. The same head workers consume the same FIFO
in order. KV buffers are the existing per-session allocations.

YOCO execution metadata is per chunk and layer, not one global cut for the
combined request. The expert flow planner uses those same row counts, so it
does not speculate work for skipped rows. Inter-head buffer reuse waits for
the actual prior publication in that slot, including gaps where a chunk's
downstream layers are skipped.

The server fills bounded windows of the FIFO, emits per-session progress as
chunks complete, and re-admits work between windows. It retains ordinary
checkpoint/final-row handling and image fallback. Completed windows commit
each session's own positions; only relevant tail taps seed that session's
DSpark rings. There is no global sum-of-token-positions commit.

The new numerical regression compares two multi-chunk spans with their
ordinary single-session YOCO-prefill references, with unequal remaining
suffix lengths. It then resumes each session through a single-session queue
submission at its nonzero position and checks continuation logits and the
first DSpark draft/verification. This is intended to cover the actual queue
and skip semantics missing from the earlier short paired test.

Both HIP/CUDA queue builds passed. The first long regression
(`/tmp/opencode/concurrent-prefill-dspark-20261207-114440`) failed strict
parity and immediate DSpark checks, despite stable ordinary references.
Fixed-helper mode now also disables profile/waste-adaptive speculative
expert pulls: their run-global waste threshold could alter virtual-slot
order and local-versus-helper selection when another session's chunks were
interleaved. Ordinary non-fixed scheduling is unchanged. The same long test
is being rerun; no tolerance has been relaxed.

The stable-expert rerun passed:
`/tmp/opencode/concurrent-prefill-dspark-20261207-115034`.
One shared six-chunk FIFO processed 8192 and 8161 rows from different
sessions with their own YOCO cuts and future-suffix lengths. The sessions
then resumed independently through one-session queue submissions of 1024
and 769 rows at nonzero positions. Both final continuation logit deltas
were zero, and each session's immediate DSpark draft and verification result
matched its ordinary-prefill reference. The generic multi-session/DSpark
checks passed too. No serial or activation-capture diagnostic was enabled.

The updated HIP and CUDA builds both passed. API validation of the shared
queue at `/tmp/opencode/concurrent-prefill-dspark-20261207-115356` passed
overlapping prompt isolation, actual subsequent DSpark decoding, slot reuse
and disconnected-client survivor isolation. Test processes were stopped and
production left stopped. The requested OpenCode/synthetic throughput sequence
is now being rerun with the shared queue and YOCO-aware chunks; old paired
executor throughput numbers must not be presented as its performance.

## Shared-queue throughput results

Artifacts: `/tmp/opencode/chunk-prefill-throughput-20261207-115655`.
The settings and measurement definitions are those in the throughput
procedure above. All requests had zero reused prompt tokens.

| Workload | Input tokens | Engine prefill tok/s | Client TTFT |
|---|---:|---:|---:|
| One OpenCode session | 157873 | 2326.9 | not measured here |
| One synthetic request | 261956 | 2534.4 | 104.13 s |
| Concurrent synthetic A | 261960 | 1329.7 | 204.62 s |
| Concurrent synthetic B | 261959 | 1342.5 | 196.13 s |

OpenCode decode: 575 generated tokens, 14781 ms, 38.90 tok/s.
Synthetic requests generated one token each to isolate input processing.

Aggregate client-measured input throughput was **2515.77 tok/s** for the
single synthetic request and **2560.32 tok/s** for the concurrent batch:
**1.77% higher** aggregate throughput, with approximately doubled individual
TTFT. This is one sample per case, not evidence of a statistically robust
speedup. The shared queue fixes the preceding paired executor's large
regression (1122.65 aggregate tok/s on its earlier run), but does not deliver
twice the throughput.

The OpenCode fork was deleted. Benchmark/test processes were stopped, and
production remained stopped with its original binaries unchanged.
