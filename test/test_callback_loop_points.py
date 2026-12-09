from pathlib import Path
from typing import Literal

import numpy as np
import pytest
from test_dynamic_synth import onset
from test_sample_instrument import sample_score
from test_synth import check_audio
from ufor.events import ControlChange, PerformanceEvent
from ufor.samples.instrument import SampleInstrumentScore

from enge import sample_instrument


@pytest.mark.parametrize("backend", ["numpy", "native"])
@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("point", [0, 160], ids=["before-offset", "inside-loop"])
def test_offline_loop_points_replay_the_final_cc_across_a_split_callback(
    backend: Literal["numpy", "native"],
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
    whole = sample_instrument.OfflineSampler(prepared, backend)
    split = sample_instrument.OfflineSampler(prepared, backend)
    start = [a for a in actions if a.tick < 128]
    collapse = [a for a in actions if 128 <= a.tick < 256]
    reopen = [a for a in actions if a.tick >= 384]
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
