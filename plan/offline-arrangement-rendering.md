# Offline arrangement rendering

## First supported arrangement

Render a finite window of one stereo output from a resolved uFor arrangement.
Start with one arrangement containing embedded sequence-driven sampler or synth
parts and static track and bus routes. Require a shared integer audio sample
rate for rendered parts and the output. Sequence events may use a different
clock where uFor can place them exactly. Keep the first render independent of
MIDI file conversion. Reuse the existing offline renderers and atomic FLAC
writer.

## Preparation boundary

Resolve the arrangement and child scores through the uFor library and codec.
Use the existing host asset loaders to supply decoded samples and check reference
pins. Ask `ResolvedArrangement` for the output contract and extent, the required
instance evaluation windows, and the performance deliveries for the requested
output. Keep part instance paths, input names, exact rates, and event ordinals
from that result. Prepare a separate renderer per instance, including when two
instances reference the same instrument. Reuse decoded asset buffers as the
renderer APIs permit.

Inventory the route and placement fields exposed by the validated arrangement
body before defining the binding. Use those fields and the resolved bus order.
If the body omits a fact needed for rendering a validated route, expose that fact
from uFor. Enge should use the resolved placement and routing information
without implementing another arrangement resolver.

## Execution and tests

Prepare the leaf event traces with the existing sampler or synth preparation
path. Replay relevant event pre-roll at its authored time so an active note at
the requested start has the same state as in a full render. Mix each block in
the validated bus order, applying static route gains and clipping each
contribution to its placement and the requested half-open output window.
Reject unsupported graph features during preparation. For the first slice these
include nested arrangements, external event streams, dynamic automation, and
mixed audio rates. A sampler with random or shuffle selection also depends on
upstream support in the arrangement performance-trace API.

Compare a one-second stereo WAV at 48 kHz against an independent sum of the
existing leaf renderers. Use two instances of one score, a nonzero placement,
an event beginning before the requested window, and a quiet gap between clips.
Verify output and frame count with two block sizes. Test that an invalid route or
an unsupported feature fails before an existing destination is replaced.

## Additional work beyond the prompt

None.
