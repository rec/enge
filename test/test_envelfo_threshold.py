from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest
from envelfo.random import random_word
from test_dynamic_synth import onset
from test_lfo_instrument import lfo_score
from test_synth import check_audio
from ufor import envelfo_random, instrument_trace, synth_trace
from ufor.synth import SynthInstrumentScore

from enge import synth


def threshold_score(target: str, probability: float = 1.0) -> SynthInstrumentScore:
    raw = lfo_score("synth").model_dump(mode="json")
    voice = raw["body"]["voices"][0]
    envelfos: dict[str, object] = {
        "clock": {"kind": "lfo", "shape": "square", "rate": "4", "phase": "1/2"},
        "edge": {"kind": "threshold", "input": "clock", "lower": -0.25, "upper": 0.25},
        "level": {"kind": "affine", "input": "edge", "scale": 0.5, "offset": 0.5},
    }
    events: list[dict[str, object]] = []
    output = "level"
    if target == "sample":
        envelfos["held"] = {"kind": "sample_hold", "minimum": 0.5, "maximum": 1}
        events = [
            {
                "source": "edge.rising",
                "target": "held",
                "action": "sample",
                "every": 2,
                "offset": 0,
                "probability": probability,
                "delay": "1/100",
            }
        ]
        envelfos["level"] = {
            "kind": "affine",
            "input": "held",
            "scale": 0.5,
            "offset": 0.5,
        }
    if target in ("cue", "export"):
        envelfos["gesture"] = {
            "kind": "stages",
            "initial_stage": "low",
            "stages": [
                {
                    "name": "low",
                    "envelfo": {
                        "kind": "envelope",
                        "initial": 0.5,
                        "polarity": "bipolar",
                        "segments": [{"duration": None}],
                    },
                },
                {
                    "name": "high",
                    "envelfo": {
                        "kind": "envelope",
                        "initial": 1,
                        "polarity": "bipolar",
                        "segments": [{"duration": None}],
                    },
                },
            ],
            "transitions": [
                {
                    "from": ["low", "high"],
                    "event": "cue.up",
                    "action": {"kind": "enter", "stage": "high"},
                },
                {
                    "from": ["low", "high"],
                    "event": "cue.down",
                    "action": {"kind": "enter", "stage": "low"},
                },
            ],
        }
        events = [
            {
                "source": "edge.rising",
                "target": "gesture",
                "action": "cue",
                "cue": "up",
            },
            {
                "source": "edge.falling",
                "target": "gesture",
                "action": "cue",
                "cue": "down",
            },
        ]
        envelfos["level"] = {
            "kind": "affine",
            "input": "gesture",
            "scale": 0.5,
            "offset": 0.5,
        }
    if target == "start":
        envelfos["attack"] = {
            "kind": "envelope",
            "initial": 0,
            "start": "event",
            "segments": [{"duration": "1/16 s", "to": 1}],
        }
        envelfos["level"] = {
            "kind": "affine",
            "input": "attack",
            "scale": 0.5,
            "offset": 0.5,
        }
        events = [{"source": "edge.rising", "target": "attack"}]
    voice["envelfos"] = {
        "gesture": {
            "kind": "patch",
            "envelfos": envelfos,
            "outputs": {"value": output},
            "events": events,
        }
    }
    voice["bindings"][0].update(reference="gesture", output="value")
    voice["modulation"]["sources"][0]["minimum"] = 0
    voice["modulation"]["routes"][0]["points"] = [
        {"input": 0, "amount": 0},
        {"input": 1, "amount": 1},
    ]
    if target == "export":
        receiver = envelfos.pop("gesture")
        envelfos["level"] = {
            "kind": "affine",
            "input": "edge",
            "scale": 0.5,
            "offset": 0.5,
        }
        patch = voice["envelfos"]["gesture"]
        patch.update(
            events=[], event_outputs={"up": "edge.rising", "down": "edge.falling"}
        )
        voice["envelfos"]["receiver"] = receiver | {}
        voice["bindings"].append(
            {"name": "receiver", "kind": "envelfo", "reference": "receiver"}
        )
        voice["modulation"]["sources"].append(
            {"name": "receiver", "scope": "voice", "minimum": -1, "maximum": 1}
        )
        voice["modulation"]["routes"][0].update(
            source="receiver",
            points=[{"input": -1, "amount": 0}, {"input": 1, "amount": 1}],
        )
        voice["event_connections"] = [
            {
                "source": voice["bindings"][0]["name"],
                "port": p,
                "destination": "receiver",
                "cue": p,
            }
            for p in ("up", "down")
        ]
    return SynthInstrumentScore.model_validate(raw)


@pytest.mark.parametrize(
    "target,probability,initial_high",
    [
        ("gate", 1.0, False),
        ("sample", 1.0, False),
        ("cue", 1.0, False),
        ("start", 1.0, False),
        ("export", 1.0, False),
        ("sample", 0.0, False),
        ("sample", 0.5, False),
        ("sample", 1.0, True),
    ],
)
def test_threshold_gate_and_next_frame_commands_survive_partitions_and_snapshots(
    tmp_path: Path,
    target: str,
    probability: float,
    initial_high: bool,
    envelfo_baseline: Callable[[int], np.ndarray],
) -> None:
    raw = threshold_score(target, probability).model_dump(mode="json")
    patch = raw["body"]["voices"][0]["envelfos"]["gesture"]
    patch["envelfos"]["clock"].update(rate="160", phase="0" if initial_high else "1/2")
    if target == "sample":
        patch["events"][0]["delay"] = "1/4000"
    if target == "start":
        patch["envelfos"]["attack"]["segments"][0]["duration"] = "1/640 s"
    document = SynthInstrumentScore.model_validate(raw)
    events = [onset(0, pitch=0.1).model_copy(update={"controls": {}})]
    actions = synth_trace.prepare(document.body, events, seed=19).actions
    voice = next(a for a in actions if isinstance(a, instrument_trace.VoiceStart))
    half_cycle, active_end = 150, 1200
    gate = np.tile(np.repeat([0.5, 1.0], half_cycle), 4)
    if target in ("cue", "export"):
        gate = np.concatenate(([0.75], (0.5 + 0.5 * gate)[:-1]))
    if target == "sample":
        state = voice.envelfo_key ^ envelfo_random.stream_key(
            0, "patch-gesture-held:sample-hold"
        )
        state, word = random_word(state)
        gate = np.full(active_end, 0.75 + 0.25 * (word >> 11) / 2**53)
        gate_state = voice.envelfo_key ^ envelfo_random.stream_key(
            0, "patch-gesture-held:start-0"
        )
        first_rising = 2 * half_cycle if initial_high else half_cycle
        for at in range(first_rising, active_end, 4 * half_cycle):
            if probability == 0:
                continue
            if probability != 1:
                gate_state, gate_word = random_word(gate_state)
                if gate_word >> 11 >= int(probability * 2**53):
                    continue
            state, word = random_word(state)
            gate[at + 13 :] = 0.75 + 0.25 * (word >> 11) / 2**53
    if target == "start":
        gate = np.full(active_end, 0.5)
        gate[151:226] = 0.5 + 0.5 * np.arange(75) / 75
        gate[226:] = 1.0
    baseline = envelfo_baseline(0)
    expected = np.zeros_like(baseline)
    expected[:active_end] = baseline[:active_end] * gate[:, None]
    retirement = instrument_trace.VoiceRetirement(
        tick=active_end,
        ordinal=0,
        voice_id=voice.voice_id,
        action="stop",
        cause="transport_stop",
    )
    definition = synth.prepare(document)
    for backend in ("numpy", "native", "persistent"):
        renderer = (
            synth.PersistentSynth(definition, voices=1)
            if backend == "persistent"
            else synth.OfflineSynth(definition, backend)
        )
        parts = [renderer.advance(actions, 0, 151)]
        snapshot = renderer.snapshot()
        tail = renderer.advance([], 151, 164)
        renderer.restore(snapshot)
        np.testing.assert_array_equal(
            np.vstack((renderer.advance([], 151, 157), renderer.advance([], 157, 164))),
            tail,
        )
        parts.append(tail)
        for start, end in ((164, 309), (309, active_end)):
            parts.append(renderer.advance([], start, end))
        parts.append(renderer.advance([retirement], active_end, 48000))
        check_audio(
            tmp_path / f"threshold-{target}-{backend}.wav", np.vstack(parts), expected
        )


def test_threshold_hysteresis_resets_on_voice_slot_reuse(tmp_path: Path) -> None:
    raw = threshold_score("gate").model_dump(mode="json")
    children = raw["body"]["voices"][0]["envelfos"]["gesture"]["envelfos"]
    children["clock"].update(shape="sine", rate="20", phase="0")
    children["edge"].update(lower=-0.35, upper=0.45)
    document = SynthInstrumentScore.model_validate(raw)
    first_end, reuse_at, active_end = 600, 3000, 4800
    events = [
        onset(frame=t, trigger_id=n, pitch=0.1).model_copy(update={"controls": {}})
        for t, n in ((0, "first"), (reuse_at, "second"))
    ]
    actions = synth_trace.prepare(document.body, events, seed=5).actions
    first, second = [a for a in actions if isinstance(a, instrument_trace.VoiceStart)]
    stop = instrument_trace.VoiceRetirement(
        tick=first_end,
        ordinal=0,
        voice_id=first.voice_id,
        action="stop",
        cause="transport_stop",
    )
    actions.insert(next(i for i, a in enumerate(actions) if a.tick >= reuse_at), stop)
    actions.append(
        instrument_trace.VoiceRetirement(
            tick=active_end,
            ordinal=0,
            voice_id=second.voice_id,
            action="stop",
            cause="transport_stop",
        )
    )
    # Each 0.1 Hz square-wave note stays at +1 until retirement.
    expected = np.zeros((48000, 2))
    for start, end in ((0, first_end), (reuse_at, active_end)):
        high = False
        values = np.empty(end - start)
        for i, value in enumerate(
            np.sin(2 * np.pi * 20 * np.arange(end - start) / 48000)
        ):
            if not high and value >= 0.45:
                high = True
            elif high and value <= -0.35:
                high = False
            values[i] = 1.0 if high else 0.5
        expected[start:end, 0] = values
    definition = synth.prepare(document)
    for backend in ("numpy", "native", "persistent"):
        renderer = (
            synth.PersistentSynth(definition, voices=1)
            if backend == "persistent"
            else synth.OfflineSynth(definition, backend)
        )
        before = renderer.advance(
            [a for a in actions if a.tick < first_end], 0, first_end
        )
        snapshot = renderer.snapshot()
        after = [a for a in actions if a.tick >= first_end]
        tail = renderer.advance(after, first_end, 48000)
        renderer.restore(snapshot)
        np.testing.assert_array_equal(renderer.advance(after, first_end, 48000), tail)
        check_audio(
            tmp_path / f"threshold-reuse-{backend}.wav",
            np.vstack((before, tail)),
            expected,
        )
