# A modular instrument for enge

Let a musician wire an instrument together in a uFor score, play it from
MIDI and render the same performance offline. A cable carries a sample every
frame. An oscillator can drive a loudspeaker, sweep a filter or clock a
sample-and-hold circuit. The destination determines what the signal does.

Start with a patch per note. Once that works, use the same modules to process
incoming audio and to run a patch continuously, even with no keys down.
Model the signals at the jacks. Component tolerances, circuit loading and
physical control voltages are outside this proposal.

## The first playable patch

Build a sawtooth synth with a low-pass filter. Use a second oscillator to
sweep the cutoff. The following is a wiring list, with one row per cable.
The names illustrate the proposal and are not a score format.

| From | To |
| --- | --- |
| Note pitch in Hz | Saw frequency |
| Sine output, initially 5 Hz | Scale input |
| Scale output, (2,000 + 800 × input) Hz | Low-pass cutoff |
| Saw output | Low-pass input |
| Low-pass output | Voice output |

Use the ordinary synth amplitude envelope and stereo routing after the
voice output. Hold A4 and change the sine frequency from 5 to 440 Hz.
The caller should hear the sweep turn into audio-rate modulation without
rewiring the patch, stepping at block boundaries or resetting either phase.
This is the first acceptance test. A fixed chain with a slow LFO alone
would tell us little about the new capability.

## Divide the work

- **uFor** owns the portable module definitions, jack names, units, defaults,
  cable validation and evaluation order. Propose a source alongside the
  oscillator and FM alternatives in `SynthInstrumentScore`. Follow FM's
  precedent for prepared voice starts and reuse the existing tuning, trigger,
  sustain, release and voice allocation rules. Agree on shared Python and
  Rust fixtures before adding the source to enge.
- **enveLFO** owns envelopes, stages, LFOs and the timing of its existing
  transforms and event connections. Expose named generator outputs as
  sources. Where a transform needs an external sample, check its existing
  input support first. Put any missing reusable operation in enveLFO.
- **enge** prepares the score, runs the DSP and owns playback state. Keep
  the NumPy reference and share one Rust evaluator between native offline
  playback and [live playback](../doc/live.md). Keep ordinary instrument
  and [effect graphs](../doc/effects.md) working as they do now.

## Define what a cable means

1. Start with mono numeric jacks. Each input names its quantity and legal
   range. A disconnected input uses its declared default, if any. Allow one
   driver per input and any number of readers per output. Use an explicit
   sum for mixing. Evaluate a shared oscillator once, however many readers
   it has.
2. Connect like quantities directly. Use an explicit scale and offset for
   a dimensionless signal driving a frequency, or a pitch converter for
   cents relative to the played note. A negative scale inverts the signal.
   Keep gain multiplication separate so an envelope or an oscillator can
   drive the same amplifier. Do not silently clip, smooth or resample cables.
3. Check names, direction, required inputs, units and impossible ranges at
   preparation. Diagnose the offending module and jack. For dynamic values,
   specify each kernel's valid domain and failure behaviour in the shared
   fixtures. Reject unsupported modulation before playback. In particular,
   verify filter stability over the supported sweep before advertising
   audio-rate cutoff.
4. Keep topology fixed during playback. Expose selected values through
   existing instrument, part and trigger controls. A host can turn a knob
   without rebuilding the graph. Repatching requires a new preparation.

## Run one frame

Apply actions in the existing performance order. Read the previous samples
from all explicit delays. Evaluate each current-frame dependency in order,
then commit the new delay inputs together. Apply the existing voice envelope
and channel routing once. The envelope determines when the voice ends.
A hard stop discards its state immediately.

For feedback, add a one-sample delay module initialized to zero. Remove the
dependencies on its **current input** when sorting the graph. Reject any
remaining cycle and report the cable path. Never insert an implicit delay.
The output of a delay can feed its own input through a mixer. With a unit
impulse and a return gain of 0.5 the mixer must produce 1, 0.5, 0.25, 0.125
on consecutive frames, even if a block ends after the impulse.

A delay makes evaluation possible but does not guarantee a stable loop.
Keep existing output headroom checks. Before enabling live feedback, define
how to silence and report a nonfinite voice without poisoning the mix, and
test that an unrelated voice keeps playing. Do not add a hidden limiter.

For gates, distinguish a sustained level from a trigger. Use the existing
threshold hysteresis to turn a waveform into a gate. Preserve the difference
between reading the gate now and receiving an enveLFO command on the next
frame. A latch captures the input at delivery. Reuse event division, offset
and delay for clocks. Check edges at block boundaries, including an edge on
the last frame before a checkpoint.

Expose note gate and note-on separately so a repeated note can retrigger
while a gate stays high. Combine gates with AND, OR and NOT. Let a rising
edge start a pulse of a specified frame count. For clock multiplication,
subdivide a known transport interval. An external pulse train needs a
separate decision about tempo estimation and what happens when pulses stop.

## Build and verify in stages

Each stage needs a portable score, preparation checks, NumPy and native
offline rendering, and native live playback before it is complete.

1. **Play the filtered saw.** Compile names to indices once. Share the
   immutable schedule across notes and allocate separate phase, filter
   and scratch storage per voice slot before playback. Inspect the sample
   operations in [band_limited.rs](../src/band_limited.rs) and
   [filters.rs](../src/filters.rs) before extracting any missing kernel.
   Compare the fixed-cutoff case with the existing synth and check the
   modulation against a sample-by-sample reference.
2. **Patch a rhythm.** Add a sum, multiplier, seeded noise, threshold,
   latch, slew, quantizer and gate logic. Clock the latch from an oscillator, quantize
   the held noise to semitones and drive a second oscillator. Split one
   clock between two destinations and verify that neither consumes an extra
   sample. Check repeated keys, sustain, independent chords and reuse of a
   stolen voice slot.
3. **Close a loop.** Add the explicit delay and the impulse test above.
   Reject a bypass around the delay that creates an instantaneous cycle.
   Check two coupled delays in both declaration orders. Keep the existing
   acyclic effects graph unchanged.
4. **Process a continuous source.** Agree with uFor on a patch that runs
   once for the stream, independent of note count. Use named audio inputs
   and outputs. Try an external signal multiplied by a sine, then mix it
   with the dry input. Give free-running sources an explicit stop and
   offline end frame. Verify that releasing a note cannot reset a shared
   clock or cut off a return.

At each stage, render a one-second or longer 48 kHz WAV regression. Compare
one continuous render with blocks of 1, 127 and 512 frames. Restore into a
different block size midway through a release, a held value or a feedback
loop. Include phases, filter history, random state, pending events and delay
memory as applicable. Reject a mismatched patch or sample rate without
changing the running player.

Run the callback allocation audit at the prepared voice and block limits.
Measure worst block time against the block duration. If sample-by-sample
dispatch dominates, process independent feed-forward sections in blocks
and keep the frame loop around feedback only. Require the same audio and
event timing before accepting the optimization.

## Decisions before implementation

Confirm the uFor source placement and jack units first. Before the continuous
stage, decide whether a stream patch belongs in an effect graph or has its
own lifetime in an arrangement. An effect fits an incoming recording.
A self-running sequencer also needs a clock and a stop when no input exists.
