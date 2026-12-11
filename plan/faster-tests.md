# Make the enge test suite affordable

Aim for **100× less aggregate CPU** for the routine whole-project test run, with **three minutes elapsed or less** on the baseline machine. Set the CPU target to one hundredth of the measured baseline. Treat three CPU minutes as an intermediate milestone. Measure both the routine run and the cost of running every retained qualification case. Moving cases out of the default run saves developer time but earns no credit toward speeding up the complete workload.

## What the baseline tells us

The December 11 report, `sticky-range-latch-full.xml`, recorded 4,025 cases and 16m 16s elapsed. Its 124.6 summed testcase minutes include worker contention. They identify where to investigate but cannot establish a CPU speedup.

| Module group | Summed minutes | First investigation |
| --- | ---: | --- |
| Yamaha | 68.8 | Scoped controls alone cost 19.9 minutes across 18 cases. Two TX81Z shared-clock cases cost 5.2 minutes. |
| Effects and processing | 30.9 | Effect/enveLFO integration, waveshaper and persistent effects together cost 15.5 minutes. |
| Modulation, envelopes and Patch execution | 12.1 | LFO instruments, latch, slew and threshold repeatedly render control trajectories. |
| Sampler-named modules | 5.5 | Native sample generators lead this group. Audit repeated preparation and reference renders. |
| Runtime, routing, mixing and I/O | 4.8 | Measure runtime tests, imports and worker startup separately. |
| General synthesis | 2.5 | Inspect FM and noise after the larger groups. |

Even eliminating every Yamaha test would leave about 56 summed minutes. Re-rank the entire suite after each change.

## Implementation order

1. **Reuse the elapsed baseline and measure any missing CPU time.** Use the December 11 report to prioritize changes immediately. Look for an aggregate CPU measurement from the same run. If it is unavailable, measure the baseline suite from invocation through worker exit with an OS process-tree timer that includes child user and system CPU. Record revision, hardware, available cores, Python version, Rust build profile, allocation-audit setting and worker count. On macOS, validate the totals from `/usr/bin/time -l` against a serial run and a small parallel run before relying on worker accounting. Separate build time, collection, and execution. Compare warm runs with identical settings. Profile one slow scoped-control case and one effect/enveLFO case serially to distinguish synthesis, expected-output construction, state serialization and WAV I/O.

2. **Remove repeated calculations first.** Start in `test/test_yamaha_instrument.py`. The largest test builds expected audio for two voices, renders the restored instrument, and renders it uninterrupted for each of three models × three scopes × two filter positions. Test routing destinations, ramp boundaries and filter order directly where those behaviors are defined. Keep end-to-end WAV cases for each distinct renderer and a case where moving the filter changes the audible result. Compare uninterrupted and restored output using different block partitions. Where several cases genuinely need the same expected signal, compute it once per identical input or reuse the existing pinned reference. Share immutable data only. Construct fresh mutable renderers for each case.

3. **Reduce parameter density deliberately.** Inventory each expensive matrix by the defect each axis can reveal. Keep endpoints, a representative interior value, discontinuities, known failing combinations and interactions that change routing or arithmetic. Cover independent dimensions separately. For example, TX81Z and WT11 share a four-operator core. Exercise the core matrix once and keep WT11-specific pressure and pitch-envelope cases. Retain cheap exhaustive checks for discrete algorithm wiring. Run expensive full-note sweeps explicitly when qualifying renderer changes. Record the command and cases moved, and report their cost separately. Keep every genuine audio regression at 48 kHz and at least one second. Use direct assertions for control, decoding and state-machine rules that require no audio.

4. **Move measured DSP loops into Rust.** Profile again after slimming the tests. Start with the shared TX81Z/WT11 envelope and operator chip-tick loops if they still dominate, then the DX7 frame/operator loop. Reuse existing Rust kernels where available. Pass a block of frames or chip ticks per Python call and preserve integer arithmetic, feedback history and fractional clock remainders across calls. Replace the production hot loop, retaining independent pinned vectors as the oracle. Verify exact integer output and state at onset, release, feedback and a nonaligned snapshot split. Benchmark one voice and overlapping voices through normal offline playback before and after each port.

5. **Apply the same approach to effects and the remaining modules.** In `test_effect_envelfo.py`, compute an independent automation reference once for each distinct input and reuse it across NumPy, native offline and live checks. Exercise same-frame event order, snapshot continuation and callback allocation auditing on representative graphs. Keep effect-specific latency, feedback, tail and oversampling assertions in their own tests. In waveshaper and persistent-effects matrices, retain backend directions that exercise distinct state conversion and remove cases that repeat identical processing. Profile the remaining generators, sampler and runtime before choosing further Rust work. Keep independent reference calculations separate from the implementation under test.

6. **Tune the runner last.** Compare serial execution, a small fixed worker pool and the current automatic worker count. Choose using both CPU and elapsed time. Count collection, duplicated session fixtures, native-extension loading and WAV I/O. Only introduce fixture caching or change worker settings where measured savings exceed the overhead. Account for new Cargo tests in the same CPU budget so shifting assertions to Rust cannot hide their cost.

## Acceptance

For each implementation commit, report before/after CPU and elapsed time for the affected group, the number of cases retained or moved, and which remaining assertion catches each removed case's failure. For the largest reductions, deliberately perturb a routing scope, clock remainder or snapshot field locally and confirm a retained test fails. Preserve independent reference comparisons and the callback heap audit.

At the end, compare three warm runs of the baseline and candidate on the same machine and report medians, build settings, default suite contents and complete qualification cost. Publish the measured speedup and the largest remaining costs. A 100× result requires baseline aggregate CPU divided by candidate aggregate CPU to reach 100 for the stated workload.

## December 11 measurement checkpoint

At `83ad87d`, 1,010 cases from 40 changed test families passed on bolt.local using Python 3.13.12, the allocation-audit build and two pytest workers. With the build already installed, `/usr/bin/time -p` reported 69.57 seconds elapsed, 133.71 user CPU seconds and 3.17 system CPU seconds. The selected cases and per-case timings are in the local `target/faster-tests-combined.xml` report.

The same families accounted for 1,168 cases and 79.9 summed testcase minutes in the original report, or 64% of its reported test time. That figure includes worker contention. The combined run establishes current cost for the changed families. A matched full-suite CPU baseline, candidate measurement and speedup are still pending.

For the seven changed multitap tests, one process used 7.20 CPU seconds in 7.27 elapsed seconds. Two workers used 9.33 CPU seconds in 5.72 elapsed seconds. Measure the complete candidate before changing the runner default.

The TX81Z pinned note sweep retains 30 routine cases across all eight algorithms,
including feedback off, intermediate and maximum feedback, and all four LFO
waveforms. The other 162 cases are marked `renderer_qualification`. Run them
with `uv run --no-sync pytest -m renderer_qualification`. Release CI includes
both selections. With the allocation audit and one process, the 192-case sweep
used 8.92 CPU seconds and 9.07 seconds elapsed before selection. The routine
part used 2.31 CPU seconds and 2.36 seconds elapsed. The additional qualification
part used 7.63 CPU seconds and 7.71 seconds elapsed when invoked separately.

## Changed-test rerun at `6f20a0b`

Reused the same 40 test groups as the earlier combined run on bolt.local
(Darwin arm64). The warm, non-editable build used Python 3.13.12 and callback
allocation auditing. All cases passed in all three runs.

| Selection | Workers | Cases | Elapsed | Aggregate CPU |
| --- | ---: | ---: | ---: | ---: |
| Routine | 2 | 848 | 59.10 s | 115.03 s |
| Routine | 6 | 848 | 22.77 s | 123.89 s |
| Routine and qualification | 2 | 1,010 | 59.96 s | 117.55 s |

The 1,010-case run included the extra 162 pinned TX81Z note cases with
`-m ''`. On the same selection and worker count, aggregate CPU fell by 14%
from the earlier 136.88 seconds and elapsed time fell from 69.57 seconds.
For the routine selection, six workers saved 36.33 seconds elapsed and used
8.86 more CPU seconds than two. The whole-suite speedup and runner choice
remain pending.

The local reports are `target/faster-tests-combined-current.xml`,
`target/faster-tests-combined-six-workers.xml`, and
`target/faster-tests-combined-retained.xml`, with corresponding `.time` files.

## Broader timing at `e72a739`

The six-worker run passed 1,088 routine cases across 104 changed groups in
39.82 seconds elapsed and 225.41 aggregate CPU seconds. These groups account
for about 76% of the historical report's summed testcase time.

A separate seven-case serial comparison used the allocation-audit builds at
`12af5f6` and `e72a739`. It covered TX81Z release, effect automation, slew,
named envelopes, sampler Patch state, reflections, and instrument filters.
Both runs passed. Elapsed time fell from 39.57 to 3.61 seconds and aggregate
CPU fell from 39.11 to 3.57 seconds. This comparison measures the selected
cases, including their updated fixture durations and rate parameters.

The local reports are `target/faster-tests-broad-current.xml`,
`target/faster-tests-matched-sample-baseline.xml`, and
`target/faster-tests-matched-sample-current.xml`, with corresponding
`.time` files.

The first full routine run at this revision took 152.23 seconds elapsed and
847.53 aggregate CPU seconds with six workers and allocation auditing.
It recorded 3,621 passed, 29 skipped, and one failure. The multiband
callback recovery test still called a fixture without its required input-end
frame. Commit `126dd0b` corrected the call and the focused retest passed.

The full run took about one sixth of the historical 975.89 seconds elapsed.
The historical worker count and aggregate CPU are unverified. The seven-case
comparison underestimated the work still in the routine selection. Continue
with changed-case runs and use the full run's report to prioritize changes
before timing the entire suite again.

The largest remaining groups by summed testcase time were overlapping
microtuned Yamaha notes (19.8 s), the WT11 stored bias domain (19.8 s),
automated waveshaping (11.3 s), phaser after waveshaping (11.3 s), and
audio detector hold (10.6 s). The full timing and results are in
`target/faster-tests-routine-full-6w.time` and
`target/faster-tests-routine-full-6w.xml`.

## Changed-test rerun at `bf35d36`

After shortening the active audio and replay windows of 46 more test groups,
all 142 affected cases passed together with six workers and allocation
auditing. The run took 12.83 seconds elapsed and 65.53 aggregate CPU
seconds. Those same cases accounted for 325.97 summed testcase seconds in
the first full routine run and 56.61 summed testcase seconds in this
focused run. The two selections impose different loads on their workers,
so the case times do not establish whole-suite savings. The new report is
`target/faster-tests-late-changed-6w.xml` with its corresponding `.time` file.

The subsequent restoration and decimal LFO command changes passed all six
affected cases. In a separate serial comparison they went from 5.85 to
2.20 seconds elapsed and from 5.80 to 2.17 CPU seconds. The changed fixtures
still generate one-second WAVs at 48 kHz. Their reports are
`target/faster-tests-repair-lfo-before.xml` and
`target/faster-tests-repair-lfo-final.xml`.

## Broader changed-test rerun at `3242f72`

All 1,300 cases from 166 changed groups passed with six workers and callback
allocation auditing. The run took 52.78 seconds elapsed and 297.72
aggregate CPU seconds. The groups used 296.46 summed testcase seconds,
compared with 580.72 for the same groups in the first full routine report.
The historical report records 6,255.38 summed testcase seconds across the
165 groups it has in common with this selection. That is about 84% of its
reported test time.

The tests now share constant amplitude and Hilbert oracles, exercise fewer
redundant route-composition combinations, and use shorter active sections
for beat clocks, matrix delays and effect controls. The waveshaper and
frequency-shifter references also avoid creating tap index arrays per sample.

Replacing just the covered groups' case times in the first full report
estimates a new total of about 557 summed testcase seconds. At the first
run's ratio of summed case time to elapsed time, that indicated about
101 seconds elapsed, close to the threshold for a new full routine run.
This estimate assumes the remaining workload and worker utilization stay
similar. The focused evidence is in `target/faster-tests-all-changed-6w.xml`
and its `.time` report.

## Second full routine timing at `3242f72`

The allocation-audited run with six workers passed 3,612 cases and skipped
29. The process-tree timer recorded 193.70 seconds elapsed and 705.08
aggregate CPU seconds. That is 142.45 fewer CPU seconds than the first full
routine run, with ten fewer mapping cases and the corrected multiband test.
Concurrent build and test jobs shared the machine during this run. The
observed elapsed time was longer than both the 101-second estimate and the
first full routine run. Summed testcase time rose even though aggregate
CPU fell, so estimates based on those case times are sensitive to host load.

The largest groups in this report were effect generator automation
(21.1 summed seconds), native effect input-end handling (18.7), coloration
(18.0), latch event delivery (17.9), and common and slot sample generators
(17.6). Reports are `target/faster-tests-routine-second-6w.xml` and its
corresponding `.time` file. Matched historical CPU, repeat measurements on
an idle host, and full qualification timings remain pending.

## Worker comparison for the latest changed tests

At `03abf46`, all 85 affected cases passed in three runs with the same
allocation-audited build. The selection covers effect input end, effect
snapshot conversion, warm bypass, generator automation, latch, threshold,
and slew.

| Workers | Elapsed | Aggregate CPU |
| ---: | ---: | ---: |
| Serial | 21.14 s | 21.00 s |
| 4 | 9.86 s | 31.51 s |
| 6 | 6.42 s | 30.27 s |

Serial execution used the least CPU on this selection. Six workers took
about one third of the elapsed time and used 44% more CPU. The selection
does not establish the best default worker count for the whole suite.
Results are in `target/faster-tests-runner-probe-{serial,4w,6w}.xml` with
matching `.time` files.

The same selection at `cc68247` passed with automatic worker selection
in 7.04 seconds elapsed and 42.63 aggregate CPU seconds. These timings
were taken in a later session, so leave the runner default in place
pending a matched full comparison. The report is
`target/faster-tests-runner-probe-auto.xml` with its corresponding `.time` file.

## Broader changed-test rerun at `cc68247`

All 1,435 cases from 202 changed groups passed with six workers and callback
allocation auditing. The run took 47.44 seconds elapsed and 268.59
aggregate CPU seconds. The groups used 258.84 summed testcase seconds,
compared with 661.35 for those groups in the first full routine report.
The historical report records 6,411.55 summed testcase seconds for 201 of
these groups, about 86% of its reported test time. The current report is
`target/faster-tests-latest-changed-6w.xml` with its corresponding `.time`
file.

The earlier 166-group selection used 242.76 summed testcase seconds within
this run, down from 296.46 in its own run. These figures help prioritize
the remaining work. They include worker contention and do not measure CPU
for an identical invocation.

## Third full routine timing at `cc68247`

The warm allocation-audited build passed the full routine selection with
six workers. The run recorded 3,609 passed, 29 skipped, 81.89 seconds
elapsed, and 471.49 aggregate CPU seconds. That is about 12× faster than
the historical 975.89 seconds elapsed. It used 44% less CPU than the first
reduced full run at `e72a739`. The two revisions have different routine
selections. The original historical report still has no aggregate CPU
measurement, so it cannot establish a CPU speedup against the original
suite.

The 162 additional TX81Z qualification cases passed in a separate serial
invocation using 4.36 CPU seconds in 4.43 seconds elapsed. Together the
two invocations exercised 3,771 passed cases and 29 skipped cases, using
475.85 CPU seconds and 86.32 seconds elapsed. This is the cost of the
two reported invocations, including startup for both.

The largest remaining groups in the full routine report were coloration
(8.3 summed testcase seconds), common and slot sample generators (7.6),
native effect input-end handling (6.8), shared Yamaha generator timing
(6.6), and frequency translation (5.7). The reports are
`target/faster-tests-routine-third-6w.xml` and
`target/faster-tests-third-qualification.xml`, with corresponding
`.time` files.

## Worker cap

The same warm allocation-audited routine selection at `cc68247` also
passed with the default automatic setting, which started ten workers
on bolt.local.

| Worker setting | Elapsed | Aggregate CPU |
| --- | ---: | ---: |
| Automatic, ten workers | 65.01 s | 530.23 s |
| Six workers | 81.89 s | 471.49 s |

Cap the automatic selection at six to save about 59 CPU seconds per run
on this machine. Both settings meet the elapsed-time target. Machines
where pytest selects six or fewer workers keep that selection. To exceed
the default cap for an explicit experiment, pass both `-n N` and
`--maxprocesses=N`. The automatic run is recorded in
`target/faster-tests-routine-auto.xml` and its `.time` file.

The 85-case allocation-audited probe passed through the capped default
in 6.62 seconds elapsed and 29.53 aggregate CPU seconds. The report is
`target/faster-tests-runner-probe-cap.xml`.

## Focused changes after the last full run

The following comparisons ran only affected cases, serially with callback
allocation auditing. The tests still write one-second WAVs at 48 kHz where
they compare audio.

| Commit | Cases passed | CPU before | CPU after | Retained coverage |
| --- | ---: | ---: | ---: | --- |
| `ab9fbb2` | 16 | 13.60 s | 10.72 s | Independent oversampling transfers, FIR history across restore, and callback allocation checks |
| `29fd7bf` | 23 | 12.95 s | 6.75 s | Native sampler Patch events, fixed seed playback, shared Yamaha LFO clocks and continuation |
| `f0a1c5b` | 10 | 11.23 s | 7.19 s | Hilbert response, uninterrupted phase, and snapshot restore across ring wrap |
| `ea25221` | 6 | 7.38 s | 4.95 s | Voice coloration attenuation, upstream delay, and pending capture restore |
| `6d1720a` | 16 | 10.33 s | 4.00 s | Seconds and stopped beat clocks, sustain and release, and recovery after coefficient errors |
| `cef28ea` | 10 | 6.27 s | 4.72 s | Multitap ramp and natural tail, capped EQ at stop, and recovery from invalid controls |
| `9f3b6e2` | 9 | 5.45 s | 2.01 s | Fractional LFO delay and fade, one-frame partitions, and beat envelope release over a stopped clock |
| `01b4846` | 4 | 2.97 s | 1.75 s | All three envelope playback modes and LFO rate and reset, each across NumPy, native offline, and persistent playback |
| `d743c31` | 30 | 10.62 s | 7.53 s | Effect input endings, audible tails, ramps in flight, and portable snapshot conversion |
| `c251ffe` | 232 | 5.01 s | 3.95 s | Exact attenuation and release snapshots on both clock paths for all 116 pinned profiles |
| `56151fc` | 8 | 8.45 s | 2.77 s | Full tremolo cycles, fractional vibrato reads, tempo-driven gate edges, and backend restore |
| `ca762d4` | 63 | 11.68 s | 11.32 s | Scalar route mapping and validation, native input endings, and effect and Latch snapshots |
| `828e1ac` | 31 | 7.64 s | 6.61 s | Curved envelope attack and release at fractional boundaries, input endings, and cross-backend snapshot continuation |
| `5d88d39` | 94 | 15.32 s | 13.24 s | Latch, Slew, Threshold and division, including delivery order, restored state, and voice-slot reuse |
| `2d63ff1` | 1 | 4.15 s | 2.56 s | Independent highpass and notch transfer functions, passband, drain, and both snapshot directions |
| `173fc3b` | 2 | 3.19 s | 2.17 s | Independent telephone and radio transfer functions, radio oversampling, passband, and portable restore |
| `c7cc7b2` | 3 | 4.43 s | 2.66 s | Reverb and delay sidechain attack and release, portable retiming in both directions, callback replay, and invalid snapshot rejection |
| `a62abd6` | 6 | 4.89 s | 3.05 s | Independent sampler bus reference across both offline restore paths and native live, with the full-length identity scenario |
| `05a5c44` | 4 | 5.81 s | 3.83 s | Synth, FM, fractional Envelfo delivery, and sampler asset traversal from unit-authored scores across three backends |
| `16239ba` | 12 | 5.62 s | 2.79 s | Exact sampler output and final cursor state after pitch changes and JSON restore, including full-length mirror playback |
| `8790d14` | 39 | 5.57 s | 5.30 s | Integral and fractional releases, repeat and loop traversal, and end-fade state across pitch changes and restore |
| `f76e298` | 39 | 5.30 s | 5.24 s | The same release, traversal, and restore cases after direct interior lookahead |
| `56bec2c` | 198 | 5.59 s | 3.42 s | All 176 pinned DX7 cases, dynamic DX7 envelopes, and WT11 pitch transitions and final envelope state |
| `5c6a3db` | 198 | 3.42 s | 3.32 s | The same pinned and dynamic cases after reusing held DX7 operator attenuation |
| `aadae75` | 167 | 3.01 s | 2.91 s | Pinned OPZ output, both phase observation orders, large increments, and feedback after restore |
| `626b9e0` | 4 | 3.35 s | 2.35 s | Delayed and same-frame event capacity limits in all three renderers, plus both native clock range errors |
| `81add85` | 188 | 4.13 s | 3.80 s | Exact pinned and dynamic TX81Z output, controller attenuation and saturation, and WT11 restore |

The FM change folds eight parametrized cases into four scenarios. Each
scenario uses one uninterrupted NumPy reference and checks all three
renderers and their restore paths.

The sampler bus change combines twelve backend cases into six scenarios.
Both offline snapshot paths compare directly to the independent signal,
and native live still renders the same six scenarios. The unit-authored
score checks combine twelve cases into four scenarios with a canonical
reference shared across all three playback paths.

All 116 TX81Z envelope profiles still verify every attenuation and
compare release continuation after a JSON round trip. The eight original
profiles also verify the rendered carrier and write 48 kHz WAVs.

Temporary perturbations verified two of the retained Yamaha regressions.
Routing the instrument-wide control to a single part broke the independent
audio comparison at frame 2001. Clearing the fractional chip-clock
remainder in the paired TX81Z LFO snapshot caused restore to reject it.
Both cases passed again after removing the perturbations. The reports are
`target/faster-tests-mutation.xml` and
`target/faster-tests-mutation-restored.xml`.

## Repeated comparison on seven changed cases

The original checkout at `12af5f6` and the candidate at `9f3b6e2` each
passed three serial runs of the seven-case selection on bolt.local.
Both used warm allocation-audited builds, Python 3.13.12, and
`/usr/bin/time -p`. The current slew case has a different parameter ID
because its active window and rates changed. It still exercises the same
seconds-clock ramp and restore.

| Revision | Elapsed runs | Median elapsed | Aggregate CPU runs | Median CPU |
| --- | --- | ---: | --- | ---: |
| Original | 39.57, 39.67, 39.72 s | 39.67 s | 39.11, 39.23, 39.42 s | 39.23 s |
| Candidate | 3.09, 3.09, 3.12 s | 3.09 s | 3.04, 3.05, 3.06 s | 3.05 s |

This selection used 12.9× less CPU. The first original run is
`target/faster-tests-matched-sample-baseline.xml`. The remaining
original and all candidate reports are
`target/faster-tests-matched-original-{2,3}.xml` and
`target/faster-tests-matched-candidate-{1,2,3}.xml`, with corresponding
`.time` files.

The last complete routine measurement used 471.49 CPU seconds, plus
4.36 CPU seconds for the extra TX81Z qualification cases. The elapsed
goal has been reached. The intermediate goal of three CPU minutes and
the 100× whole-suite CPU goal remain open. The original XML establishes
elapsed time and identifies expensive cases. Establishing the original
aggregate CPU baseline still requires timing the original full invocation
with child-process accounting. The latest measurements ran changed
cases only.

## Worker comparison across 206 changed groups

At `d743c31`, both settings passed all 1,438 selected cases on the same
warm allocation-audited build. The selection includes four more test
groups than the earlier 1,435-case comparison.

| Workers | Elapsed | Aggregate CPU |
| ---: | ---: | ---: |
| Three | 73.37 s | 216.59 s |
| Six | 43.08 s | 243.12 s |

Three workers saved 26.53 CPU seconds (11%) and took 30.29 more seconds
elapsed. The six-worker result used 25.47 fewer CPU seconds than the
previous 202-group run, which exercised a slightly different selection.
Keep the six-worker default from the full-suite comparison. The wider
three-worker experiment measured changed test groups only, and the
whole-suite cost at that setting remains unknown. Reports are
`target/faster-tests-runner-changed-{3w,6w}.xml` with corresponding
`.time` files.

At `05a5c44` the same 206 groups passed again with six workers. The combined
scenarios reduced the case count from 1,438 to 1,428 while retaining the
backend comparisons. The run took 38.19 seconds elapsed and 215.43 CPU
seconds, down from 43.08 and 243.12 seconds, respectively. This is an 11%
CPU saving on the changed groups. The report is
`target/faster-tests-runner-changed-latest-6w.xml` with its `.time` file.

## Patch scheduling profile

The profile at `828e1ac` covered 17 changed cases involving effect envelope
release, grain drain, and retained Latch state. `advance_patch` accounted
for 5.69 of 12.72 profiled seconds. Inside those calls, enveLFO rebuilt
the graph's topological signal order 20,808 times, for 1.10 cumulative
seconds. Enge now caches that order on each renderer-owned prepared graph.
The same profiled cases rebuilt the order 12 times after the change,
and `advance_patch` fell to 4.48 cumulative seconds. Its 20,808
observations still run on the existing schedule. The profiles include
instrumentation overhead. Evidence is in
`target/faster-tests-envelope-after.prof`,
`target/faster-tests-patch-cached.prof`, and the corresponding
`target/faster-tests-{envelope,patch-cached}-profile.xml` reports.

The 28-case effects and LFO profile at `05a5c44` recorded 42,010 calls to
`lfo_samples`. Eight called the native LFO sampler, accounting for 0.008
profiled seconds. Native LFO definition caching is a low priority for this
selection. Reports are `target/faster-tests-native-generator-preparation.prof`
and `target/faster-tests-native-generator-preparation.xml`.

## Sampler lookahead profile

The 12 traversal cases made 267,153 shallow copy calls before direct
interior reads and 144,153 after. The profiled sampler interpolation time
fell from 1.83 to 1.26 seconds. The broader 39-case run saved 0.06 CPU
seconds, so the profile does not establish a material whole-suite saving.
The NumPy cursor still uses its existing lookahead for samples at loop
and end boundaries. Reports are `target/faster-tests-sampler-lookahead.prof`
and `target/faster-tests-sampler-lookahead-direct.prof`, with corresponding
XML reports.

## Held Yamaha envelope spans

DX7 and WT11 fill blocks from a single pitch-envelope value once the
envelope reaches sustain or completes release. Active stages still use
the same scalar arithmetic, including fractional tick carry. DX7 also
reuses the phase-step row when it is constant and the attenuation row
when all operators are held or complete without amplitude reduction.
The numerical comparison retains every frame of the pinned DX7 corpus.
The warm matched run is recorded in
`target/faster-tests-yamaha-pitch-{before,after}.xml` and
`target/faster-tests-yamaha-attenuation-after.xml`, with corresponding
`.time` files.

TX81Z operator rendering advances Q20 phase in the Rust loop and returns
the final phase with feedback. This removes the intermediate phase
matrix in Python. Native tick observations still read after the advance;
the fixed-rate core comparison still reads before it. The exact oracle
includes a step larger than a complete chip cycle, and the same 167 cases
passed in both runs. Elapsed time was 3.34 and 3.40 seconds, respectively.
The reports are `target/faster-tests-tx81z-phase-{before,after}.xml` with
corresponding `.time` files.

The queue-limit regression now prepares each score once and constructs a
fresh renderer per backend. Four scenarios retain the original eight
renderer checks. Elapsed time fell from 3.51 to 2.38 seconds. Evidence is
in `target/faster-tests-queue-preparation-{before,after}.xml` and the
matching `.time` reports.

## Prototype timings

A prototype evaluated constant tuning once per span and used NumPy
arrays for exact integer-phase spans. All 149 affected cases passed,
including square-wave transitions across snapshots. Aggregate CPU stayed
at 16.34 and 16.33 seconds before and after the change, respectively.
Elapsed time was 16.66 and 16.87 seconds. The prototype was discarded
because this selection showed no meaningful saving. Reports are
`target/faster-tests-constant-phase-{before,after}.xml` with
corresponding `.time` files.

Preparing the native waveshaper's nonzero FIR taps once and using flat
history indexing passed all 19 affected cases. The matched selection used
11.16 CPU seconds before and 11.17 after, so the prototype was discarded.
Reports are `target/faster-tests-native-wave-taps-{before,after}.xml`
with corresponding `.time` files.

## Closeout

The final slice keeps TX81Z note attenuation in integer units through
gain staging and into the Rust operator kernel. The generic gain-based
operator entry points retain their input conversion. The 188-case
comparison passed with callback allocation auditing on the same build
profile. Elapsed time fell from 4.49 to 4.29 seconds. Reports are
`target/faster-tests-tx81z-level-{before,after}.xml` with corresponding
`.time` files.

Work closed after this slice at the user's request. The last full routine
run passed 3,609 tests with 29 skips in 81.89 seconds elapsed and 471.49 CPU
seconds. The separate 162-case qualification run passed in 4.43 seconds
elapsed and 4.36 CPU seconds. The elapsed target was met, with about a 12×
speedup against the original full report. The later 206-group comparison
and subsequent focused checks cover changed tests. The original full
aggregate CPU baseline and a final matched whole-suite CPU speedup remain
unmeasured.

## Additional work beyond the prompt

None.
