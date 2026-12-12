# Feature proposals for enge

The [analysis guide](../doc/analysis.md) covers the recording tools and
audio-derived controls available at 48 kHz. The remaining proposals follow.

## Recording tools

### 1. Check levels and delivery quality

[Delivery analysis](../enge/delivery.py) measures a take, a stream of
blocks or a folder of PCM WAVs. It supports track and album gain, optional
limiting, remeasured WAV export and level-matched auditions. Measurements
are digital. See the [meter and export tests](../test/test_delivery.py).

### 2. Measure a room, cabinet or signal chain and play through it

[Sweep analysis](../enge/response.py) recovers a mono impulse with or
without a recorded reference. The host still plays and records the sweep.
See the [synthetic path and convolution tests](../test/test_response.py).

### 3. Extract controls from recordings

[Audio features](../enge/features.py) provide frame-indexed tracks with
explicit gaps and export to uFor control changes. See the
[filter control example](../test/test_features.py).

## Automate effects and export processed stems

[Arrangement export](../doc/arrangements.md) follows pan, send and insert
automation. Export a cue with its original delay history or let the last
notes ring out. The manifest identifies which files sum to the pre-master.
See the [sidechain and stem tests](../test/test_arrangement_effects.py).

## Controls that connect engines

| Proposal | First useful application |
| --- | --- |
| Record and replay gestures | Capture a MIDI performance or host knob movements as editable, frame-timed lanes. Replay the take offline with the same ordering for simultaneous events. |
| Per-note expression across layers | Map pressure to sample brightness and FM index, slide to pan and bend to both pitches. Keep repeated notes distinct through sustain and release. Start with one MPE zone through middy. |
| Clocked pattern changes | Let arpeg drive several parts with shared accents, independent cycle lengths and a recorded random seed. Queue a variation for the next bar and reproduce it after a seek. |

Use uFor for portable declarations and enveLFO for shared modulation behavior.
Keep device timestamps and transport in the host. A useful first integration
test is to capture a phrase live, replay it in different block sizes and
restore halfway through a gesture.

## Analysis, research and exchange

- **Exchange edits with a DAW.** Start with aligned Broadcast WAV stems,
  time references and cue markers. Round-trip a session through REAPER and
  check the imported starts against the original frame positions. Add an
  OpenTimelineIO adapter for cut lists if users need editable clip placement.
- **Work with microphone arrays.** Extend pairwise delay measurement to a
  known mic geometry. Steer a delay-and-sum beam toward a chosen direction
  and compare it with each original channel. Use the same geometry to
  audition alternative arrays on synthetic sources.
- **Use measured spatial responses.** Import a SOFA dataset for headphone
  monitoring. Start with fixed source directions and paired convolution.
  Then interpolate moving positions and compare a virtual loudspeaker mix
  with the ordinary stereo fold-down.

## Compare takes

[Compare two transfers](../doc/analysis.md#compare-two-transfers) covers
delay, polarity and level matching and metering the aligned difference.
