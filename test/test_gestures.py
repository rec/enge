from pathlib import Path
from typing import cast

import numpy as np
import pytest
from middy import messages, midi
from test_live_midi import InputQueue
from test_morphing import pedal
from test_synth import check_audio
from ufor.envelfo import Slew
from ufor.events import ControlChange, KeyPressure, PerformanceEvent, Release, Trigger
from ufor.performance_binding import PerformanceBindingScore
from ufor.synth import SynthInstrumentScore

from enge import synth
from enge.features import Track
from enge.gestures import Lane, Recorder, Take, simplify
from enge.midi import LiveInput
from enge.morphing import print_lanes, record_positions
from enge.performance import MidiConverter
from enge.presets import Patch


def knob(
    frame: int, value: float, control: str = "expression", ordinal: int = 0
) -> ControlChange:
    return ControlChange(
        tick=frame,
        ordinal=ordinal,
        control=control,
        scope="part",
        part="main",
        value=value,
    )


def test_linear_reduction_preserves_jumps_and_bounds_error_between_points() -> None:
    points = [
        knob(0, 0),
        knob(3, 0.31),
        knob(6, 0.6),
        knob(6, 0, ordinal=1),
        knob(10, 0.4),
        knob(11, 0),
    ]
    reduced = simplify(points, 0.02)
    assert reduced == [points[0], *points[2:]]
    assert simplify(points, 0.005) == points
    with pytest.raises(ValueError, match="one ordered"):
        simplify([knob(0, 0), knob(2, 1, "hold")], 0.1)


def instrument() -> SynthInstrumentScore:
    score, _ = Patch(engine="synth").prepare_score(48000)
    raw = score.model_dump(mode="json")
    raw["body"]["controls"]["hold"] = {"default": 0}
    raw["body"]["sustain"] = {"control": "hold"}
    return SynthInstrumentScore.model_validate(raw)


def keyboard(queue: InputQueue) -> LiveInput:
    binding = PerformanceBindingScore.model_validate(
        {
            "name": "input",
            "title": "Keyboard",
            "body": {
                "instrument": {"selector": "test:instrument"},
                "midi": [
                    {
                        "channels": [1],
                        "part": "main",
                        "repeated_key_release": "oldest",
                        "controllers": [{"number": 64, "control": "hold"}],
                        "pitch_bend": {"control": "bend"},
                        "channel_pressure": "modulation",
                        "polyphonic_pressure": True,
                    }
                ],
            },
        }
    )
    converter = MidiConverter(source="keys", binding=binding, instrument=instrument())
    return LiveInput(cast(midi.Input, queue), converters=[converter])


def take(*events: PerformanceEvent, frames: int = 48000) -> Take:
    recorder = Recorder(48000)
    recorder.record(events)
    return recorder.finish(frames)


def test_recorded_midi_and_knobs_replay_through_sustain_and_restore(
    tmp_path: Path,
) -> None:
    queue = InputQueue([])
    source = keyboard(queue)
    origin = 96000
    recorder = Recorder(48000, origin=origin)
    accepted: list[PerformanceEvent] = []
    on = messages.NoteOn(channel=1, note=69, velocity=91)
    off = messages.NoteOff(channel=1, note=69, velocity=0)
    for frame, packets in [
        (0, [on, messages.ControlChange(channel=1, controller=64, value=127)]),
        (2048, [on, messages.ChannelPressure(channel=1, pressure=53)]),
        (3072, [off, messages.PitchBend(channel=1, value=2908)]),
        (4096, [messages.PitchBend(channel=1, value=1108)]),
        (8192, [off]),
        (12000, [messages.ControlChange(channel=1, controller=64, value=0)]),
    ]:
        queue.items.extend(packets)
        accepted.extend(recorder.drain(source, frame=origin + frame)["main"])
        if frame == 2048:
            host = knob(origin + frame, 0.5)
            recorder.record([host])
            accepted.append(host)
    original = recorder.finish(origin + 48000)
    saved = Take.model_validate_json(original.model_dump_json())
    assert saved == original
    reference = [
        e.model_copy(update={"tick": e.tick - origin, "ordinal": i})
        for i, e in enumerate(accepted)
    ]
    assert saved.events == reference
    assert [e.kind for e in saved.block(2048, 3072)] == [
        "trigger",
        "control_change",
        "control_change",
    ]
    score = instrument()
    definition = synth.prepare(score)
    actions = synth.prepare_trace(score, reference, seed=10).actions
    expected = synth.OfflineSynth(definition, "native").advance(list(actions), 0, 48000)
    assert np.any(expected[9000:11000])
    assert not np.any(expected[-4800:])
    for size in (127, 512):
        events = [
            e
            for i in range(0, saved.frames, size)
            for e in saved.block(i, min(i + size, saved.frames))
        ]
        assert events == reference
        trace = synth.prepare_trace(score, events, seed=10)
        engine = synth.OfflineSynth(definition, "native")
        actual = np.empty_like(expected)
        for start, end in [(0, 4096), (4096, 48000)]:
            if start:
                state = engine.snapshot()
                engine.advance(
                    [a for a in trace.actions if start <= a.tick < end], start, end
                )
                engine.restore(state)
            for first in range(start, end, size):
                last = min(first + size, end)
                actual[first:last] = engine.advance(
                    [a for a in trace.actions if first <= a.tick < last], first, last
                )
        check_audio(tmp_path / f"gesture-{size}.wav", actual, expected)


def test_quiet_loss_preserves_prefix_and_stops_capture() -> None:
    queue = InputQueue([messages.PolyPressure(channel=1, note=69, pressure=113)])
    source = keyboard(queue)
    recorder = Recorder(48000, origin=100)
    recorder.drain(source, frame=100)
    queue.dropped_packets = 1
    with pytest.raises(RuntimeError, match="loss"):
        recorder.drain(source, frame=130)
    recorder.report_loss(140)
    with pytest.raises(RuntimeError, match="loss"):
        recorder.record([knob(150, 0)])
    prefix = recorder.finish(160)
    assert prefix.loss_frame == 30
    assert prefix.events == [
        KeyPressure(tick=0, ordinal=0, key=69, part="main", value=113 / 127)
    ]
    with pytest.raises(ValueError, match="complete take"):
        prefix.passes(20)


def test_batch_order_and_exact_destination_ticks() -> None:
    recorder = Recorder(48000, origin=96000)
    recorder.record([knob(96048, 0)])
    with pytest.raises(ValueError, match="backward"):
        recorder.record([knob(96100, 0.4), knob(96052, 0.2)])
    assert recorder.finish(96100).at_rate(1000) == [knob(1, 0)]
    recorder.record([knob(96049, 0.2)])
    with pytest.raises(ValueError, match="frame 49.*expression"):
        recorder.finish(96100).at_rate(1000)
    with pytest.raises(ValueError, match="inside"):
        recorder.finish(96049)


def test_punch_restores_the_original_ramp_at_loop_boundary() -> None:
    lane = Lane(control="expression", part="main")
    original = take(knob(0, 0), knob(2, 1, "hold"), knob(10, 1), frames=12).curve(lane)
    replacement = take(knob(0, 1), knob(4, 0.25), frames=6)
    edited = original.edit(replacement, lanes=[lane], start=3, end=6)
    assert [(e.tick, e.value) for e in edited.lane(lane)] == [
        (0, 0),
        (1, 0.1),
        (2, 0.2),
        (3, 1),
        (4, 0.25),
        (6, 0.6),
        (7, 0.7),
        (8, 0.8),
        (9, 0.9),
        (10, 1),
    ]
    assert original.lane(lane)[3].value == 0.3
    first, second = edited.passes(6)
    assert second.origin == 6
    assert second.lane(Lane(control="hold", part="main"))[0].value == 1
    assert second.lane(lane)[-1].value == 1
    assert first.frames == second.frames == 6
    assert original.edit(take(knob(0, 0.8)), lanes=[lane]).lane(lane) == [knob(0, 0.8)]


def test_punch_out_restores_held_value_before_original_notes() -> None:
    lane = Lane(control="expression", part="main")
    original = take(knob(0, 0.1), knob(4, 0.3), knob(9, 1, "hold"))
    changed = original.edit(take(knob(0, 1)), lanes=[lane], start=2, end=9)
    assert changed.events == [
        knob(0, 0.1),
        knob(2, 1, ordinal=1),
        knob(9, 0.3, ordinal=2),
        knob(9, 1, "hold", 3),
    ]
    with pytest.raises(ValueError, match="starting"):
        take().edit(take(knob(0, 1)), lanes=[lane], end=9)


def test_note_edits_follow_trigger_ownership_and_keep_tie_order() -> None:
    on = Trigger(tick=3, ordinal=0, key=67, part="main", trigger_id="note")
    off = Release(tick=12, ordinal=0, part="main", trigger_id="note")
    pressure = ControlChange(
        tick=9,
        ordinal=0,
        scope="trigger",
        part="main",
        trigger_id="note",
        control="pressure",
        value=1,
    )
    original = take(on, pressure, off, frames=16)
    doubled = original.edit(original, note_parts=["main"], overdub=True, start=2, end=8)
    ids = [
        e.trigger_id
        for e in doubled.events
        if isinstance(e, (Trigger, ControlChange, Release))
    ]
    assert ids == ["note", "take-1"] * 3
    assert original.edit(take(), note_parts=["main"], start=2, end=8).events == []
    assert original.edit(take(), note_parts=["main"], start=4, end=13) == original
    first, second = original.passes(8)
    assert first.events == original.events and first.frames == 13
    assert second.events == []


def test_audio_features_and_host_controls_drive_the_same_scene() -> None:
    track = Track(frames=[0, 5, 10], values=[0, None, 1])
    with pytest.raises(ValueError, match="gaps"):
        track.controls("pedal", 0, 1)
    recorded = take(*track.controls("pedal", 0, 1, gap=0))
    lane = Lane(control="pedal")
    edited = recorded.curve(lane, slew=Slew(input="pedal", rise=4800, fall=4800))
    positions = record_positions(pedal(), edited.events)
    assert positions == edited.lane(lane)
    assert positions[10].value == pytest.approx(0.5)
    assert positions[-1].value == 1
    assert print_lanes(pedal(), positions)["level"][10] == pytest.approx((10, -6))
    assert recorded.lane(lane)[-1].value == 1


def test_loop_carries_pedal_state_and_keeps_late_note_release() -> None:
    on = Trigger(tick=2, ordinal=0, key=67, part="main", trigger_id="note")
    off = Release(tick=12, ordinal=0, part="main", trigger_id="note")
    first, second = take(
        on, knob(7, 1, "hold"), knob(9, 0, "hold"), off, frames=16
    ).passes(8)
    pedal_lane = Lane(part="main", control="hold")
    assert [(e.tick, e.value) for e in first.lane(pedal_lane)] == [(7, 1), (9, 0)]
    assert [(e.tick, e.value) for e in second.lane(pedal_lane)] == [(0, 1), (1, 0)]
    assert [e.kind for e in second.events] == ["control_change", "control_change"]
    with pytest.raises(ValueError, match="cut off"):
        second.edit(first, note_parts=["main"])
    with pytest.raises(ValueError, match="through its release"):
        second.edit(take(on), note_parts=["main"])


def test_same_frame_overdub_keeps_scope_and_new_value_wins() -> None:
    part = Lane(part="main", control="expression")
    other = ControlChange(
        scope="instrument", tick=0, ordinal=0, control="expression", value=0.1
    )
    original = take(other, knob(0, 0.2))
    result = original.edit(take(knob(0, 0.6)), lanes=[part], overdub=True)
    assert result.events == [other, knob(0, 0.2, ordinal=1), knob(0, 0.6, ordinal=2)]
    assert result.curve(part) == result
    assert original.events == result.events[:2]
