from itertools import pairwise
from pathlib import Path
from typing import Literal

import numpy as np
import pytest
from test_sample_instrument import sample_score
from test_synth import check_audio
from ufor.events import ControlChange, PerformanceEvent, Release, Trigger
from ufor.samples.instrument import SampleInstrumentScore

from enge import live, sample_instrument


@pytest.mark.parametrize(
    ("backend", "generated"),
    [
        ("numpy", False),
        ("native", False),
        ("live", False),
        ("numpy", True),
        ("native", True),
        ("live", True),
    ],
    ids=[
        "numpy-file",
        "native-file",
        "live-file",
        "numpy-sine",
        "native-sine",
        "live-sine",
    ],
)
def test_sampler_captures_part_controls_at_amplitude_boundaries_and_restores(
    backend: Literal["numpy", "native", "live"], generated: bool, tmp_path: Path
) -> None:
    rate = 48000
    raw = sample_score(frames=rate).model_dump(mode="json")
    body = raw["body"]
    body["settings"]["controls"] = {"accent": {}, "slow": {}, "tail": {}}
    slot = body["slots"][0]
    slot["mapping"]["pitch_tracking"] = False
    slot["channels"] = [{"input": "a", "output": "left", "gain": 1}]
    slot["playback"] = {"start_delay_seconds": "1/12000 s"}
    audio = {"asset": np.tile([0.25, 0], (rate, 1))}
    if generated:
        raw["assets"] = []
        body["slices"] = []
        del slot["slice"]
        slot["source"] = {"kind": "sine", "phase_cycles": 0.25}
        slot["channels"] = [{"input": "mono", "output": "left", "gain": 0.25}]
        audio = {}
    slot["envelope"] = {
        "segments": [
            {"duration": "1/24000 s", "to": 0.5, "progress_table": [0, 0.25, 1]},
            {"duration": 0, "to": 0.5},
            {"duration": "1/8000 s", "to": 1},
        ],
        "release": [{"duration": "1/12000 s", "to": 0}],
        "stage_controls": [
            {
                "phase": "on",
                "segment_index": 0,
                "duration_depths": {"slow": "1/24000 s"},
                "target_depths": {"accent": 0.25},
            },
            {"phase": "on", "segment_index": 1, "target_depths": {"accent": 0.25}},
            {
                "phase": "release",
                "segment_index": 0,
                "duration_depths": {"tail": "1/24000 s"},
            },
        ],
    }
    document = SampleInstrumentScore.model_validate(raw)
    prepared = sample_instrument.prepare(document, audio)
    events: list[PerformanceEvent] = [
        Trigger(tick=100, ordinal=0, part="main", trigger_id="a", key=60),
        Trigger(tick=100, ordinal=1, part="other", trigger_id="b", key=60),
        ControlChange(
            tick=104, ordinal=0, scope="part", part="main", control="accent", value=0.5
        ),
        ControlChange(
            tick=104, ordinal=1, scope="part", part="main", control="slow", value=0.5
        ),
        ControlChange(
            tick=105, ordinal=0, scope="part", part="main", control="slow", value=1
        ),
        Release(tick=106, ordinal=0, part="other", trigger_id="b"),
        ControlChange(
            tick=107, ordinal=0, scope="part", part="main", control="accent", value=1
        ),
        Release(tick=109, ordinal=0, part="main", trigger_id="a"),
        ControlChange(
            tick=109, ordinal=1, scope="part", part="main", control="tail", value=1
        ),
        ControlChange(
            tick=111, ordinal=0, scope="part", part="main", control="tail", value=0
        ),
    ]
    actions = sample_instrument.prepare_trace(prepared, events, seed=0).actions
    expected = np.zeros((rate, 2))
    expected[104:107, 0] += [0, 5 / 48, 5 / 16]
    expected[107:109, 0] += [0.75, 19 / 24]
    expected[109:115, 0] += (5 / 6) * (1 - np.arange(6) / 6)
    expected[104:106, 0] += [0, 0.125]
    expected[106:110, 0] += 0.5 * (1 - np.arange(4) / 4)
    expected *= 0.25
    if generated:
        expected[104:, 0] *= np.cos(2 * np.pi * 440 * np.arange(rate - 104) / rate)

    output = np.empty_like(expected)
    saved_live = None
    saved_offline = None
    for start, end in pairwise((0, 102, 106, 108, 110, rate)):
        selected = [a for a in actions if start <= a.tick < end]
        if backend == "live":
            engine = live.NativeLiveEngine(
                {"sample": sample_instrument.PersistentSampler(prepared, voices=2)},
                rate,
            )
            if saved_live is not None:
                engine.restore(saved_live)
            engine.advance_into({"sample": selected}, [], start, end, output[start:end])
            saved_live = engine.snapshot()
        else:
            sampler = sample_instrument.OfflineSampler(prepared, backend)
            if saved_offline is not None:
                sampler.restore(
                    sample_instrument.SamplerSnapshot.model_validate_json(saved_offline)
                )
            output[start:end] = sampler.advance(selected, start, end)
            saved_offline = sampler.snapshot().model_dump_json()
    check_audio(tmp_path / f"sampler-stage-controls-{backend}.wav", output, expected)
