from math import pi, sqrt
from pathlib import Path
from typing import Literal

import numpy as np
import pytest
from test_sample_instrument import sample_score
from test_synth import check_audio
from ufor import audio_effects
from ufor.events import PerformanceEvent, Release, Trigger
from ufor.samples.instrument import SampleInstrumentScore

from enge import effects, sample_instrument
from enge.synth import EngineError


@pytest.mark.parametrize(
    ("gain_db", "generated"),
    [(0.0, False), (-6.0, False), (-6.0, True)],
    ids=["identity", "gain", "generated-shaped"],
)
def test_sampler_mixes_post_pan_sends_and_restores_shared_tails(
    backend: Literal["numpy", "native"], tmp_path: Path, gain_db: float, generated: bool
) -> None:
    rate = 48000
    raw = sample_score(frames=rate).model_dump(mode="json")
    raw["outputs"][0]["stream"]["channels"] = ["left", "right", "aux-left", "aux-right"]
    raw["assets"][0]["audio"]["channels"] = ["mono"]
    raw["body"]["slices"][0]["end_frame"] = 8
    pan = [
        {"input": "mono", "output": output, "gain": sqrt(0.5)}
        for output in ("aux-left", "aux-right")
    ]
    raw["body"]["slots"] = [
        {
            "name": name,
            "slice": "slice",
            "mapping": {"lowest_key": key, "highest_key": key, "pitch_tracking": False},
            "channels": pan,
            "processing": {"pan": -1},
            "playback": {"mode": "one_shot"},
            "direct_gain": direct,
            "sends": [{"bus": "trim", "gain": trim}, {"bus": "echo", "gain": echo}],
        }
        for name, key, direct, trim, echo in [
            ("first", 60, 0.5, 0.5, 0.75),
            ("second", 61, 0.0, 0.25, 0.5),
        ]
    ]
    if generated:
        slot = raw["body"]["slots"][1]
        del slot["slice"], slot["playback"]
        slot["mapping"]["reference_pitch_hz"] = 440
        slot["source"] = {"kind": "sine", "phase_cycles": 0.25}
        slot["envelope"] = {
            "segments": [
                {"duration": "1/3000 s", "to": 1, "progress_table": [0, 0.25, 1]}
            ],
            "release": [{"duration": 0, "to": 0}],
        }
    tap = audio_effects.TapDelay(
        name="delay", delay_seconds=0.001, maximum_delay_seconds=0.003, feedback=0.5
    )
    raw["body"]["effect_buses"] = [
        {
            "name": name,
            "input_channels": ["aux-left", "aux-right"],
            "graph": effects.serial_graph(
                audio_effects.AttachmentScope.instrument,
                audio_effects.GraphInput(
                    name="send",
                    channels=["left", "right"],
                    source=audio_effects.MainStream(),
                ),
                [processor],
                block,
                owner=raw["name"],
            ),
            "returns": [
                {"input": "left", "output": left, "gain": gain},
                {"input": "right", "output": right, "gain": gain},
            ],
        }
        for name, processor, block, left, right, gain in [
            (
                "trim",
                audio_effects.Gain(name="gain", gain_db=gain_db),
                193,
                "aux-right",
                "aux-left",
                0.5,
            ),
            ("echo", tap, 127, "left", "right", 1.0),
        ]
    ]
    score = SampleInstrumentScore.model_validate(raw)
    audio = np.zeros((rate, 1))
    audio[:8] = 0.25
    prepared = sample_instrument.prepare(score, {"asset": audio})
    events: list[PerformanceEvent] = [
        Trigger(tick=0, ordinal=0, part="main", trigger_id="first", key=60),
        Trigger(tick=4, ordinal=0, part="main", trigger_id="second", key=61),
    ]
    if generated:
        events.append(Release(tick=68, ordinal=0, part="main", trigger_id="second"))
    trace = sample_instrument.prepare_trace(score.body, events, 0)

    whole = sample_instrument.OfflineSampler(prepared, backend).advance(
        trace.actions, 0, rate
    )
    expected = np.zeros_like(whole)
    expected[:8, 2] = 0.125
    second = np.full(8, 0.25)
    if generated:
        age = np.arange(64)
        level = np.interp(age, [0, 8, 16], [0, 0.25, 1])
        second = level * np.cos(2 * pi * age * 440 / rate)
    trim_level = 0.5 * 10 ** (gain_db / 20)
    expected[:8, 3] += 0.25 * trim_level * 0.5
    expected[4 : 4 + len(second), 3] += second * trim_level * 0.25
    for frame in range(48, rate, 48):
        decay = 0.5 ** (frame // 48 - 1)
        expected[frame : frame + 8, 0] += 0.25 * decay * 0.75
        length = min(len(second), rate - frame - 4)
        expected[frame + 4 : frame + 4 + length, 0] += second[:length] * decay * 0.5
    check_audio(tmp_path / "shared-sampler-bus.wav", whole, expected)

    sampler = sample_instrument.OfflineSampler(prepared, backend)
    first = sampler.advance([a for a in trace.actions if a.tick < 32], 0, 32)
    snapshot = sample_instrument.SamplerSnapshot.model_validate_json(
        sampler.snapshot().model_dump_json()
    )
    assert len(snapshot.voices) == int(generated)
    assert set(snapshot.effect_buses) == {"trim", "echo"}
    restored = sample_instrument.OfflineSampler(prepared, backend)
    with pytest.raises(EngineError, match="incompatible effect bus state"):
        restored.restore(snapshot.model_copy(update={"effect_buses": {}}))
    assert restored.frame == 0
    restored.restore(snapshot)
    later = [
        restored.advance([t for t in trace.actions if a <= t.tick < b], a, b)
        for a, b in [(32, 57), (57, 269), (269, rate)]
    ]
    np.testing.assert_allclose(
        np.concatenate([first, *later]), whole, rtol=0, atol=2e-12
    )

    with pytest.raises(
        EngineError, match="effect buses and direct gain require the offline"
    ):
        sample_instrument.PersistentSampler(prepared)
