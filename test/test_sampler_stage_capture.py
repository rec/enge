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


@pytest.mark.parametrize("backend", ["numpy", "native", "live"])
@pytest.mark.parametrize("named", [False, True], ids=["amplitude", "named"])
@pytest.mark.parametrize(("block_size", "refresh"), [(256, 1552), (257, 1558)])
def test_callback_envelope_restores_queued_controls(
    backend: Literal["numpy", "native", "live"],
    named: bool,
    block_size: int,
    refresh: int,
    tmp_path: Path,
) -> None:
    rate = 48000
    source = sample_score(frames=rate).model_dump(mode="json")
    body = source["body"]
    body["settings"]["controls"] = {"accent": {}}
    slot = body["slots"][0]
    slot["mapping"]["pitch_tracking"] = False
    slot["channels"] = [{"input": "a", "output": "left", "gain": 1}]
    slot["envelope"] = {
        "segments": [{"duration": "1/16 s", "to": 0.25}],
        "release": [{"duration": "1/32 s", "to": 0}],
        "stage_controls": [
            {"phase": "on", "segment_index": 0, "target_depths": {"accent": 0.5}}
        ],
        "stage_control_timing": "callback",
        "dynamic_stage_controls": True,
    }
    if named:
        _bind_named_amplitude(slot)
    doc = SampleInstrumentScore.model_validate(source)
    prepared = sample_instrument.prepare(doc, {"asset": np.tile([0.25, 0], (rate, 1))})
    onset = 512
    note_off = 2600
    actions = sample_instrument.prepare_trace(
        prepared,
        [
            Trigger(tick=onset, ordinal=0, part="main", trigger_id="a", key=60),
            ControlChange(
                tick=1560,
                ordinal=0,
                scope="part",
                part="main",
                control="accent",
                value=1,
            ),
            Release(tick=note_off, ordinal=0, part="main", trigger_id="a"),
        ],
        seed=0,
    ).actions

    def render(split: int | None) -> np.ndarray:
        if backend == "live":
            engine = live.NativeLiveEngine(
                {
                    "sample": sample_instrument.PersistentSampler(
                        prepared, voices=1, envelope_controller_numbers={"accent": 1}
                    )
                },
                rate,
            )
            output = np.empty((rate, 2))
            for start in range(0, rate, block_size):
                end = min(start + block_size, rate)
                queued = [a for a in actions if start <= a.tick < end]
                if split is not None and start < split < end:
                    prior = engine.snapshot()
                    scratch = np.empty_like(output[start:end])
                    engine.advance_into({"sample": queued}, [], start, end, scratch)
                    engine.restore(prior)
                    engine.advance_into(
                        {"sample": queued}, [], start, end, output[start:end]
                    )
                    np.testing.assert_array_equal(output[start:end], scratch)
                else:
                    engine.advance_into(
                        {"sample": queued}, [], start, end, output[start:end]
                    )
            return output
        sampler = sample_instrument.OfflineSampler(
            prepared, backend, envelope_controller_numbers={"accent": 1}
        )
        output = np.empty((rate, 2))
        for start in range(0, rate, block_size):
            end = min(start + block_size, rate)
            queued = [a for a in actions if start <= a.tick < end]
            if split is not None and start < split < end:
                output[start:split] = sampler.advance(
                    queued, start, split, callback_end=end
                )
                state = sample_instrument.SamplerSnapshot.model_validate_json(
                    sampler.snapshot().model_dump_json()
                )
                sampler = sample_instrument.OfflineSampler(
                    prepared, backend, envelope_controller_numbers={"accent": 1}
                )
                sampler.restore(state)
                output[split:end] = sampler.advance([], split, end)
            else:
                output[start:end] = sampler.advance(
                    queued, start, end, callback_end=end
                )
        return output

    whole = render(None)
    split = (1560 // block_size) * block_size + 1
    check_audio(tmp_path / "callback-amplitude.wav", render(split), whole)
    frames = np.arange(onset, note_off)
    elapsed = np.cumsum(np.full(len(frames), 1 / rate, dtype=np.float32))
    expected = np.where(frames < refresh, 0.25, 0.75) * elapsed / 0.0625
    np.testing.assert_allclose(
        whole[onset:note_off, 0],
        (expected**2 if named else expected) / 4,
        rtol=0,
        atol=2e-7,
    )
    assert whole[note_off, 0] == pytest.approx(
        whole[note_off - 1, 0] * (1 - 1 / 1500) ** (2 if named else 1), abs=2e-7
    )
    np.testing.assert_array_equal(whole[note_off + 1502 :], 0)


@pytest.mark.parametrize("dynamic", [False, True], ids=["stage-entry", "dynamic"])
@pytest.mark.parametrize(
    ("backend", "generated", "named"),
    [
        ("numpy", False, False),
        ("native", False, False),
        ("live", False, False),
        ("numpy", True, False),
        ("native", True, False),
        ("live", True, False),
        ("numpy", False, True),
        ("native", False, True),
        ("live", False, True),
        ("live", True, True),
    ],
    ids=[
        "numpy-file",
        "native-file",
        "live-file",
        "numpy-sine",
        "native-sine",
        "live-sine",
        "numpy-named-envelope",
        "native-named-envelope",
        "live-named-envelope",
        "live-named-envelope-sine",
    ],
)
def test_sampler_captures_part_controls_at_envelope_boundaries_and_restores(
    backend: Literal["numpy", "native", "live"],
    generated: bool,
    named: bool,
    dynamic: bool,
    tmp_path: Path,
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
    if dynamic:
        slot["envelope"] = {
            "dynamic_stage_controls": True,
            "segments": [
                {"duration": "1/750 s", "to": 0.25},
                {"duration": "1/6000 s", "to": 0.5},
            ],
            "release": [
                {"duration": "1/1000 s", "to": 0.25},
                {"duration": "1/6000 s", "to": 0},
            ],
            "stage_controls": [
                {
                    "phase": "on",
                    "segment_index": 0,
                    "duration_depths": {"slow": "-1/750 s"},
                    "target_depths": {"accent": 0.5},
                },
                {
                    "phase": "on",
                    "segment_index": 1,
                    "duration_depths": {"tail": "1/1500 s"},
                    "target_depths": {"tail": 0.25},
                },
                {
                    "phase": "release",
                    "segment_index": 0,
                    "duration_depths": {"slow": "-1/1000 s"},
                },
            ],
        }
    if named:
        _bind_named_amplitude(slot)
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
    expected = np.zeros((rate, 2))
    if dynamic:
        events = [
            events[0],
            *(
                ControlChange(
                    tick=t, ordinal=o, scope="part", part="main", control=c, value=v
                )
                for t, o, c, v in (
                    (116, 0, "accent", 1),
                    (116, 1, "slow", 0.875),
                    (134, 0, "tail", 1),
                    (151, 0, "slow", 0),
                    (161, 0, "slow", 1),
                )
            ),
            Release(tick=152, ordinal=0, part="main", trigger_id="a"),
        ]
        events.sort(key=lambda e: (e.tick, e.ordinal))
        ramp = expected[:, 0]
        ramp[104:120] = 0.25 * np.arange(16) / 64
        attack = ramp[119]
        ramp[120:128] = attack + (0.5 - attack) * np.arange(8) / 8
        ramp[128:136] = 0.5
        ramp[136:152] = attack + (0.75 - attack) * np.arange(16, 32) / 40
        release = ramp[151]
        ramp[152:168] = release + (0.25 - release) * np.arange(16) / 48
        ramp[168:176] = 0.25 * (1 - np.arange(8) / 8)
        if named:
            expected **= 2
        partitions = (0, 102, 106, 119, 120, 125, 136, 140, 152, 159, 168, 173, rate)
    else:
        expected[104:107, 0] += [0, 5 / 48, 5 / 16]
        expected[107:109, 0] += [0.75, 19 / 24]
        expected[109:115, 0] += (5 / 6) * (1 - np.arange(6) / 6)
        if named:
            expected **= 2
        other = np.r_[0, 0.125, 0.5 * (1 - np.arange(4) / 4)]
        expected[104:110, 0] += other**2 if named else other
        partitions = (0, 102, 106, 108, 110, rate)
    actions = sample_instrument.prepare_trace(prepared, events, seed=0).actions
    expected *= 0.25
    if generated:
        expected[104:, 0] *= np.cos(2 * np.pi * 440 * np.arange(rate - 104) / rate)

    output = np.empty_like(expected)
    saved_live = None
    saved_offline = None
    for start, end in pairwise(partitions):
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
            snapshot = sampler.snapshot()
            if named and end == 106:
                assert {e.part for e in snapshot.envelopes} == (
                    {"main"} if dynamic else {"main", "other"}
                )
                assert len(snapshot.envelopes) == (1 if dynamic else 2)
                assert all(e.stage_entry is not None for e in snapshot.envelopes)
            saved_offline = snapshot.model_dump_json()
    check_audio(tmp_path / f"sampler-stage-controls-{backend}.wav", output, expected)


def _bind_named_amplitude(slot: dict[str, object]) -> None:
    envelope = slot["envelope"]
    assert isinstance(envelope, dict)
    contour = envelope | {"kind": "envelope"}
    slot["envelope"] = {
        "segments": [{"duration": 0, "to": 1}],
        "release": [{"duration": "1/100 s", "to": 1}],
    }
    slot["envelfos"] = {"contour": contour}
    names = ("first-contour", "second-contour")
    target = {"name": "processing", "parameter": "amplitude"}
    slot["bindings"] = [
        {"name": n, "kind": "envelfo", "reference": "contour"} for n in names
    ]
    slot["modulation"] = {
        "parameters": [
            {
                "target": target,
                "scope": "voice",
                "unit": "ratio",
                "minimum": 0,
                "maximum": 1,
                "default": 1,
            },
        ],
        "sources": [
            {"name": n, "scope": "voice", "minimum": 0, "maximum": 1} for n in names
        ],
        "routes": [
            {
                "name": n,
                "source": n,
                "target": target,
                "operation": "multiply",
                "unit": "ratio",
                "points": [{"input": 0, "amount": 0}, {"input": 1, "amount": 1}],
            }
            for n in names
        ],
    }
