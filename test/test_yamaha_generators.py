from functools import cache
from pathlib import Path

import numpy as np
import pytest
from test_synth import check_audio
from test_yamaha_instrument import instrument
from ufor import synth_trace
from ufor.events import EnvelfoChange, Release, Trigger
from ufor.instrument_trace import RetirementCause, VoiceRetirement
from ufor.synth import SynthInstrumentScore

from enge import yamaha_instrument

pytestmark = pytest.mark.release_qualification


@pytest.mark.parametrize("kind", ["dx7", "tx81z", "tx81z-mono", "wt11", "wt11-mono"])
@pytest.mark.parametrize("scope", ["instrument", "part"])
def test_yamaha_patch_sources_follow_shared_time_and_restore(
    tmp_path: Path, kind: str, scope: str
) -> None:
    plain, reference = shared_clock_reference(kind)
    raw = plain.model_dump(mode="json")
    template = raw["body"]["voices"][0]
    template["envelfos"] = {
        "gesture": {
            "kind": "patch",
            "scope": scope,
            "envelfos": {
                "lfo": {"kind": "lfo", "rate": "80", "phase": "1/4"},
                "output": {
                    "kind": "affine",
                    "input": "lfo",
                    "scale": 0.25,
                    "offset": 0.75,
                },
            },
            "outputs": {"level": "output"},
        }
    }
    template["bindings"] = [
        {"name": "level", "kind": "envelfo", "reference": "gesture", "output": "level"}
    ]
    template["modulation"] = modulation(scope)
    document = SynthInstrumentScore.model_validate(raw)
    split, stop = 853, SHARED_CLOCK_END
    expected = np.zeros((48000, 2))
    signal = 0.75 + 0.25 * np.sin(2 * np.pi * (0.25 + 80 * np.arange(stop) / 48000))
    expected[:stop] = reference * signal[:, None]
    engine = yamaha_instrument.OfflineYamaha(yamaha_instrument.prepare(document))
    first = engine.advance(
        synth_trace.prepare(document.body, list(SHARED_CLOCK_EVENTS), seed=0).actions,
        0,
        split,
    )
    saved = yamaha_instrument.YamahaSnapshot.model_validate_json(
        engine.snapshot().model_dump_json()
    )
    tail = engine.advance([], split, stop)
    engine.restore(saved)
    replay = engine.advance([], split, stop)
    np.testing.assert_array_equal(replay, tail)
    retirements = [
        VoiceRetirement(
            tick=stop,
            ordinal=i,
            voice_id=v.voice_id,
            cause=RetirementCause.transport_stop,
            action="stop",
        )
        for i, v in enumerate(engine.snapshot().voices)
    ]
    check_audio(
        tmp_path / "patch-level.wav",
        np.concatenate([first, replay, engine.advance(retirements, stop, 48000)]),
        expected,
    )


@pytest.mark.parametrize("kind", ["dx7", "tx81z", "wt11"])
@pytest.mark.parametrize("timing", ["event", "voice"])
def test_yamaha_envelope_release_obeys_minimum_hold_and_restores(
    tmp_path: Path, kind: str, timing: str
) -> None:
    raw = instrument(kind).model_dump(mode="json")
    template = raw["body"]["voices"][0]
    template["minimum_hold_seconds"] = "3/40"
    template["envelfos"] = {
        "level": {
            "kind": "envelope",
            "segments": [{"duration": "1/40 s", "to": 1}],
            "release": [{"duration": "1/40 s", "to": 0}],
        }
    }
    template["bindings"] = [
        {
            "name": "level",
            "kind": "envelfo",
            "reference": "level",
            "release_timing": timing,
        }
    ]
    template["modulation"] = modulation("voice")
    document = SynthInstrumentScore.model_validate(raw)
    events = [
        Trigger(tick=0, ordinal=0, part="main", trigger_id="note", key=69, velocity=1),
        Release(tick=1200, ordinal=0, part="main", trigger_id="note"),
    ]
    changes = [
        EnvelfoChange(
            tick=t, ordinal=0, part="main", trigger_id="note", name="level", action=a
        )
        for t, a in [(600, "pause"), (900, "resume")]
    ]
    plain = document.model_dump(mode="json")
    plain["body"]["voices"][0].update(envelfos={}, bindings=[], modulation={})
    split, stop = 751, 4801
    expected = np.zeros((48000, 2))
    expected[:stop] = render(SynthInstrumentScore.model_validate(plain), events, stop)
    release_at = 1200 if timing == "event" else 3600
    frames = np.arange(stop)
    elapsed = frames - np.clip(frames - 600, 0, 300)
    signal = np.minimum(elapsed / 1200, 1)
    at_release = signal[release_at]
    signal[release_at:] = at_release * np.maximum(
        0, 1 - (frames[release_at:] - release_at) / 1200
    )
    expected[:stop] *= signal[:, None]
    engine = yamaha_instrument.OfflineYamaha(yamaha_instrument.prepare(document))
    actions = synth_trace.prepare(
        document.body, sorted([*events, *changes], key=lambda e: e.tick), seed=0
    ).actions
    first = engine.advance([a for a in actions if a.tick < split], 0, split)
    saved = yamaha_instrument.YamahaSnapshot.model_validate_json(
        engine.snapshot().model_dump_json()
    )
    later = [a for a in actions if a.tick >= split]
    tail = engine.advance(later, split, stop)
    engine.restore(saved)
    replay_split = 2101
    replay = np.concatenate(
        [
            engine.advance(
                [a for a in later if a.tick < replay_split], split, replay_split
            ),
            engine.advance(
                [a for a in later if a.tick >= replay_split], replay_split, stop
            ),
        ]
    )
    np.testing.assert_allclose(replay, tail, rtol=0, atol=1e-15)
    retirements = [
        VoiceRetirement(
            tick=stop,
            ordinal=i,
            voice_id=v.voice_id,
            cause=RetirementCause.transport_stop,
            action="stop",
        )
        for i, v in enumerate(engine.snapshot().voices)
    ]
    check_audio(
        tmp_path / "release-level.wav",
        np.concatenate([first, replay, engine.advance(retirements, stop, 48000)]),
        expected,
    )


def modulation(scope: str) -> dict[str, object]:
    return {
        "sources": [{"name": "level", "scope": scope, "minimum": 0, "maximum": 1}],
        "parameters": [
            {
                "target": {"name": "processing", "parameter": "amplitude"},
                "unit": "ratio",
                "scope": "voice",
                "minimum": 0,
                "maximum": 1,
                "default": 1,
            }
        ],
        "routes": [
            {
                "name": "level",
                "source": "level",
                "target": {"name": "processing", "parameter": "amplitude"},
                "unit": "ratio",
                "operation": "multiply",
                "points": [{"input": 0, "amount": 0}, {"input": 1, "amount": 1}],
            }
        ],
    }


@cache
def shared_clock_reference(kind: str) -> tuple[SynthInstrumentScore, np.ndarray]:
    plain = instrument(kind.removesuffix("-mono"))
    if kind.endswith("-mono"):
        raw = plain.model_dump(mode="json")
        template = raw["body"]["voices"][0]
        patch = bytearray.fromhex(template["patch"])
        patch[63] = 1
        template["patch"] = bytes(patch).hex()
        plain = SynthInstrumentScore.model_validate(raw)
    reference = render(plain, list(SHARED_CLOCK_EVENTS), SHARED_CLOCK_END)
    reference.setflags(write=False)
    return plain, reference


def render(
    document: SynthInstrumentScore, events: list[Trigger | Release], frames: int = 48000
) -> np.ndarray:
    return yamaha_instrument.OfflineYamaha(yamaha_instrument.prepare(document)).advance(
        synth_trace.prepare(document.body, events, seed=0).actions, 0, frames
    )


SHARED_CLOCK_END = 2000
SHARED_CLOCK_EVENTS = (
    Trigger(tick=300, ordinal=0, part="main", trigger_id="first", key=69, velocity=1),
    Trigger(tick=651, ordinal=0, part="main", trigger_id="second", key=69, velocity=1),
    Release(tick=801, ordinal=0, part="main", trigger_id="second"),
)


@pytest.mark.parametrize("kind", ["dx7", "tx81z", "wt11"])
def test_yamaha_generator_events_cue_stages_across_restore(
    tmp_path: Path, kind: str
) -> None:
    raw = instrument(kind).model_dump(mode="json")
    template = raw["body"]["voices"][0]
    template["envelfos"] = {
        "clock": {
            "kind": "lfo",
            "scope": "voice",
            "rate": "1",
            "markers": [{"name": "mark", "position": "1/4"}],
        },
        "level": {
            "kind": "stages",
            "initial_stage": "waiting",
            "stages": [
                {
                    "name": n,
                    "envelfo": {
                        "kind": "envelope",
                        "initial": v,
                        "segments": [{"duration": None}],
                    },
                }
                for n, v in [("waiting", 0.5), ("bright", 1)]
            ],
            "transitions": [
                {
                    "from": ["waiting"],
                    "event": "cue.brighten",
                    "action": {"kind": "enter", "stage": "bright"},
                }
            ],
        },
    }
    template["bindings"] = [
        {"name": n, "kind": "envelfo", "reference": n} for n in ("clock", "level")
    ]
    template["modulation"] = modulation("voice")
    template["modulation"]["sources"][0]["minimum"] = -1
    template["modulation"]["sources"].append(
        {"name": "clock", "scope": "voice", "minimum": -1, "maximum": 1}
    )
    template["event_connections"] = [
        {"source": "clock", "port": "mark", "destination": "level", "cue": "brighten"}
    ]
    document = SynthInstrumentScore.model_validate(raw)
    events = [
        Trigger(tick=0, ordinal=0, part="main", trigger_id="note", key=69, velocity=1)
    ]
    expected = render(instrument(kind), events)
    signal = np.ones(48000)
    signal[:12000] = 0.5
    engine = yamaha_instrument.OfflineYamaha(yamaha_instrument.prepare(document))
    first = engine.advance(
        synth_trace.prepare(document.body, events, seed=0).actions, 0, 12000
    )
    saved = yamaha_instrument.YamahaSnapshot.model_validate_json(
        engine.snapshot().model_dump_json()
    )
    tail = engine.advance([], 12000, 48000)
    check_audio(
        tmp_path / "generator-cue.wav",
        np.concatenate([first, tail]),
        expected * signal[:, None],
    )
    engine.restore(saved)
    check_audio(
        tmp_path / "generator-cue-replay.wav",
        np.concatenate([first, engine.advance([], 12000, 48000)]),
        np.concatenate([first, tail]),
    )
