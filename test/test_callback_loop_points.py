from pathlib import Path
from typing import Literal

import numpy as np
import pytest
from test_dynamic_synth import onset
from test_sample_instrument import sample_score
from test_synth import check_audio
from ufor.events import ControlChange, PerformanceEvent
from ufor.samples.instrument import SampleInstrumentScore

from enge import live, sample_instrument


@pytest.mark.parametrize("backend", ["numpy", "native", "native_live"])
@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("point", [0, 160], ids=["before-offset", "inside-loop"])
def test_loop_points_replay_the_final_cc_through_snapshot_restore(
    backend: Literal["numpy", "native", "native_live"],
    reverse: bool,
    point: int,
    tmp_path: Path,
) -> None:
    rate = 48000
    frames = 1024
    raw = sample_score(frames=frames).model_dump(mode="json")
    slot = raw["body"]["slots"][0]
    selection = raw["body"]["slices"][0]
    if reverse:
        slot["playback"] = {"direction": "backward"}
        selection["end_frame"] = frames - 16
    else:
        selection["start_frame"] = 16
    selection["loop"] = {
        "start_frame": frames - 512 if reverse else 64,
        "end_frame": frames - 64 if reverse else 512,
        "mode": "through_release",
        "direction": "backward" if reverse else "forward",
    }
    raw["body"]["settings"]["controls"] = {"entry": {}, "end": {}}
    slot["loop_point_controls"] = {
        "start_depths": {"entry": point - 64},
        "end_depths": {"end": point + 1 - 512},
        "pre_entry_fade_frames": 2,
    }
    levels = (np.arange(frames, dtype=np.float64) + 1) / 2048
    decoded = np.column_stack((levels[::-1] if reverse else levels, np.zeros(frames)))
    prepared = sample_instrument.prepare(
        SampleInstrumentScore.model_validate(raw), {"asset": decoded}
    )
    events: list[PerformanceEvent] = [
        onset(pitch=440).model_copy(update={"controls": {}}),
        ControlChange(
            tick=190, ordinal=0, scope="part", part="main", control="entry", value=1
        ),
        ControlChange(
            tick=230, ordinal=0, scope="part", part="main", control="end", value=1
        ),
        ControlChange(
            tick=500, ordinal=0, scope="part", part="main", control="entry", value=0
        ),
        ControlChange(
            tick=500, ordinal=1, scope="part", part="main", control="end", value=0
        ),
    ]
    actions = sample_instrument.prepare_trace(prepared, events, seed=0).actions
    start = [a for a in actions if a.tick < 128]
    collapse = [a for a in actions if 128 <= a.tick < 256]
    reopen = [a for a in actions if a.tick >= 384]
    whole = sample_instrument.OfflineSampler(
        prepared, "native" if backend == "native_live" else backend
    )
    first = whole.advance(start, 0, 128, callback_end=128)
    second = whole.advance(collapse, 128, 256, callback_end=256)
    carried = whole.advance([], 256, 384, callback_end=384)
    tail = whole.advance(reopen, 384, rate, callback_end=rate)
    expected = np.concatenate((first, second, carried, tail))
    first_hold = max(128, point - 16)
    indices = np.concatenate(
        (
            np.arange(16, 16 + first_hold),
            np.full(384 - first_hold, point),
            np.arange(point + 1, point + 129),
        )
    )
    prefix_levels = levels[indices]
    if point:
        # A two-frame fade gives equal weight to the one-frame loop and
        # its preceding sample. The stream head clips the fade to zero.
        prefix_levels[first_hold:384] = (levels[point - 1] + levels[point]) / 2
    np.testing.assert_allclose(expected[:512, 0], prefix_levels, atol=1e-14, rtol=0)
    np.testing.assert_allclose(
        expected[:512, 1], prefix_levels * 0.25, atol=1e-14, rtol=0
    )
    if backend == "native_live":
        engine = live.NativeLiveEngine(
            {"sample": sample_instrument.PersistentSampler(prepared)}, rate
        )
        actual = np.zeros_like(expected)
        engine.advance_into({"sample": start}, [], 0, 128, actual[:128])
        engine.advance_into({"sample": collapse}, [], 128, 256, actual[128:256])
        snapshot = engine.snapshot()
        resumed_live = live.NativeLiveEngine(
            {"sample": sample_instrument.PersistentSampler(prepared)}, rate
        )
        resumed_live.restore(snapshot)
        engine.advance_into({"sample": []}, [], 256, 384, actual[256:384])
        engine.advance_into({"sample": reopen}, [], 384, rate, actual[384:])
        replay = np.zeros_like(expected[256:])
        resumed_live.advance_into({"sample": []}, [], 256, 384, replay[:128])
        resumed_live.advance_into({"sample": reopen}, [], 384, rate, replay[128:])
        np.testing.assert_array_equal(replay, actual[256:])
        np.testing.assert_allclose(actual, expected, atol=1e-14, rtol=0)
        check_audio(tmp_path / "callback-loop-points.wav", actual, expected)
        return
    split = sample_instrument.OfflineSampler(prepared, backend)
    prefix = split.advance(start, 0, 128, callback_end=128)
    middle = split.advance(collapse, 128, 202, callback_end=256)
    snapshot = sample_instrument.SamplerSnapshot.model_validate_json(
        split.snapshot().model_dump_json()
    )
    resumed = sample_instrument.OfflineSampler(prepared, backend)
    resumed.restore(snapshot)
    suffix = resumed.advance([], 202, 256)
    resumed_carried = resumed.advance([], 256, 384, callback_end=384)
    resumed_tail = resumed.advance(reopen, 384, rate, callback_end=rate)
    actual = np.concatenate((prefix, middle, suffix, resumed_carried, resumed_tail))
    np.testing.assert_array_equal(actual, expected)
    check_audio(tmp_path / "callback-loop-points.wav", actual, expected)


def test_native_live_note_uses_carried_and_late_ccs_for_its_own_part(
    tmp_path: Path,
) -> None:
    rate = 48000
    raw = sample_score(frames=128).model_dump(mode="json")
    raw["body"]["slices"][0]["loop"] = {
        "start_frame": 0,
        "end_frame": 64,
        "mode": "through_release",
        "direction": "forward",
    }
    raw["body"]["settings"]["controls"] = {"entry": {}, "end": {}}
    raw["body"]["slots"][0]["loop_point_controls"] = {
        "start_depths": {"entry": 3},
        "end_depths": {"end": -63},
    }
    levels = (np.arange(128, dtype=np.float64) + 1) / 512
    prepared = sample_instrument.prepare(
        SampleInstrumentScore.model_validate(raw),
        {"asset": np.column_stack((levels, np.zeros(128)))},
    )
    events: list[PerformanceEvent] = [
        ControlChange(
            tick=64, ordinal=0, scope="part", part="main", control="entry", value=1
        ),
        onset(frame=260, pitch=440).model_copy(update={"controls": {}}),
        onset(frame=260, trigger_id="other-note", part="other", pitch=440).model_copy(
            update={"controls": {}, "ordinal": 1}
        ),
        ControlChange(
            tick=320, ordinal=0, scope="part", part="main", control="end", value=1
        ),
    ]
    actions = sample_instrument.prepare_trace(prepared, events, seed=0).actions
    initial = [a for a in actions if a.tick < 256]
    later = [a for a in actions if a.tick >= 256]
    offline = sample_instrument.OfflineSampler(prepared, "native")
    expected = np.concatenate(
        (
            offline.advance(initial, 0, 256, callback_end=256),
            offline.advance(later, 256, rate, callback_end=rate),
        )
    )
    engine = live.NativeLiveEngine(
        {"sample": sample_instrument.PersistentSampler(prepared)}, rate
    )
    actual = np.zeros_like(expected)
    engine.advance_into({"sample": initial}, [], 0, 256, actual[:256])
    resumed = live.NativeLiveEngine(
        {"sample": sample_instrument.PersistentSampler(prepared)}, rate
    )
    resumed.restore(engine.snapshot())
    resumed.advance_into({"sample": later}, [], 256, rate, actual[256:])
    np.testing.assert_array_equal(actual[:260], 0)
    assert actual[270, 0] == levels[3] + levels[10]
    np.testing.assert_allclose(actual, expected, atol=1e-14, rtol=0)
    check_audio(tmp_path / "callback-loop-points-parts.wav", actual, expected)


def test_callback_loops_keep_separate_captured_onsets_for_held_voices(
    tmp_path: Path,
) -> None:
    rate = 48000
    raw = sample_score(frames=1024).model_dump(mode="json")
    raw["body"]["slices"][0]["loop"] = {
        "start_frame": 128,
        "end_frame": 512,
        "mode": "through_release",
        "direction": "forward",
    }
    raw["body"]["settings"]["controls"] = {"offset": {}, "loop": {}}
    slot = raw["body"]["slots"][0]
    slot["source_window"] = {
        "offset_frames": 16,
        "offset_depths": {"offset": 64},
        "loop_policy": "preserve_continuous",
    }
    slot["loop_point_controls"] = {
        "start_depths": {"loop": -124},
        "end_depths": {"loop": -256},
    }
    levels = (np.arange(1024, dtype=np.float64) + 1) / 2048
    prepared = sample_instrument.prepare(
        SampleInstrumentScore.model_validate(raw),
        {"asset": np.column_stack((levels, np.zeros(1024)))},
    )
    events: list[PerformanceEvent] = [
        onset(pitch=440).model_copy(update={"controls": {}}),
        ControlChange(
            tick=144, ordinal=0, scope="part", part="main", control="offset", value=1
        ),
        onset(frame=160, trigger_id="second", pitch=440).model_copy(
            update={"controls": {}}
        ),
        ControlChange(
            tick=200, ordinal=0, scope="part", part="main", control="loop", value=1
        ),
    ]
    actions = sample_instrument.prepare_trace(prepared, events, seed=0).actions
    initial = [a for a in actions if a.tick < 128]
    changed = [a for a in actions if a.tick >= 128]
    end = 242
    first = np.arange(rate) + 16
    second = np.arange(rate - 160) + 80
    mixed = levels[np.where(first < 256, first, 4 + (first - 256) % 252)]
    mixed[160:] += levels[np.where(second < 256, second, 4 + (second - 256) % 252)]
    expected = np.column_stack((mixed, mixed * 0.25))
    for backend in ("numpy", "native"):
        sampler = sample_instrument.OfflineSampler(prepared, backend)
        prefix = sampler.advance(initial, 0, 128, callback_end=128)
        moved = sampler.advance(changed, 128, end, callback_end=end)
        restored = sample_instrument.OfflineSampler(prepared, backend)
        restored.restore(sampler.snapshot())
        tail = restored.advance([], end, rate, callback_end=rate)
        actual = np.concatenate((prefix, moved, tail))
        np.testing.assert_allclose(actual, expected, atol=1e-14, rtol=0)
    engine = live.NativeLiveEngine(
        {"sample": sample_instrument.PersistentSampler(prepared)}, rate
    )
    actual = np.empty_like(expected)
    engine.advance_into({"sample": initial}, [], 0, 128, actual[:128])
    engine.advance_into({"sample": changed}, [], 128, end, actual[128:end])
    restored_live = live.NativeLiveEngine(
        {"sample": sample_instrument.PersistentSampler(prepared)}, rate
    )
    restored_live.restore(engine.snapshot())
    restored_live.advance_into({"sample": []}, [], end, rate, actual[end:])
    np.testing.assert_allclose(actual, expected, atol=1e-14, rtol=0)
    check_audio(tmp_path / "callback-loop-captured-onsets.wav", actual, expected)


def test_callback_loops_keep_separate_terminal_frames_for_held_voices(
    tmp_path: Path,
) -> None:
    rate = 48000
    raw = sample_score(frames=1024).model_dump(mode="json")
    raw["body"]["slices"][0]["loop"] = {
        "start_frame": 128,
        "end_frame": 512,
        "mode": "through_release",
        "direction": "forward",
        "repeat_count": 1,
    }
    raw["body"]["settings"]["controls"] = {"end": {"default": 1}, "loop": {}}
    raw["body"]["settings"]["envelope"] = {
        "segments": [{"duration": "0 s", "to": 1}],
        "release": [
            {
                "kind": "exponential_approach",
                "asymptote": 0,
                "time_constant": "1/20 s",
                "threshold": 0.001,
                "transition_to": 0,
                "transition_seconds": "0 s",
            }
        ],
    }
    slot = raw["body"]["slots"][0]
    slot["source_window"] = {
        "offset_frames": 16,
        "end_depths": {"end": -960},
        "loop_policy": "capture_containing_loop",
        "loop_exit_release_time_constant_seconds": 0.001,
    }
    slot["loop_point_controls"] = {
        "start_depths": {"loop": 64},
        "end_depths": {"loop": -256},
    }
    source = np.tile([0, 0.125], (1024, 1))
    source[63] = (0.25, 0)
    source[159] = (0, 0.5)
    prepared = sample_instrument.prepare(
        SampleInstrumentScore.model_validate(raw), {"asset": source}
    )
    events: list[PerformanceEvent] = [
        onset(pitch=440).model_copy(update={"controls": {}}),
        ControlChange(
            tick=144, ordinal=0, scope="part", part="main", control="end", value=0.9
        ),
        onset(frame=160, trigger_id="second", pitch=440).model_copy(
            update={"controls": {}}
        ),
        ControlChange(
            tick=200, ordinal=0, scope="part", part="main", control="loop", value=1
        ),
    ]
    actions = sample_instrument.prepare_trace(prepared, events, seed=0).actions
    initial = [a for a in actions if a.tick < 128]
    changed = [a for a in actions if a.tick >= 128]
    end = 256
    outputs = {}
    for backend in ("numpy", "native"):
        sampler = sample_instrument.OfflineSampler(prepared, backend)
        prefix = sampler.advance(initial, 0, 128, callback_end=128)
        moved = sampler.advance(changed, 128, end, callback_end=end)
        restored = sample_instrument.OfflineSampler(prepared, backend)
        restored.restore(sampler.snapshot())
        tail = restored.advance([], end, rate, callback_end=rate)
        outputs[backend] = np.concatenate((prefix, moved, tail))
    engine = live.NativeLiveEngine(
        {"sample": sample_instrument.PersistentSampler(prepared)}, rate
    )
    audio = np.empty((rate, 2))
    engine.advance_into({"sample": initial}, [], 0, 128, audio[:128])
    engine.advance_into({"sample": changed}, [], 128, end, audio[128:end])
    restored_live = live.NativeLiveEngine(
        {"sample": sample_instrument.PersistentSampler(prepared)}, rate
    )
    restored_live.restore(engine.snapshot())
    restored_live.advance_into({"sample": []}, [], end, rate, audio[end:])
    for actual in (*outputs.values(), audio):
        np.testing.assert_allclose(actual, outputs["numpy"], rtol=0, atol=1e-14)
        assert actual[239, 0] == 0
        assert actual[240, 0] == pytest.approx(0.25)
        assert actual[399, 1] - actual[399, 0] * 0.25 == pytest.approx(0.125)
        assert actual[400, 1] - actual[400, 0] * 0.25 == pytest.approx(0.5)
    check_audio(tmp_path / "callback-loop-terminal-frames.wav", audio, outputs["numpy"])
