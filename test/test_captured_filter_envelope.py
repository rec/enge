from itertools import pairwise
from math import log
from pathlib import Path

import numpy as np
import pytest
from test_dynamic_synth import onset
from test_lfo_instrument import lfo_score
from test_synth import check_audio
from ufor import synth_trace
from ufor.events import Release
from ufor.instrument_trace import RetirementCause, VoiceRetirement, VoiceStart
from ufor.samples import trace

from enge import sample_instrument, synth


@pytest.mark.parametrize("kind", ["synth", "sampler"])
@pytest.mark.parametrize("release_frame", [600, 3000, 9000])
def test_captured_modulation_matches_equations_and_snapshot_continuation(
    tmp_path: Path, kind: str, release_frame: int, held_synth_audio: np.ndarray
) -> None:
    prototype = lfo_score(kind)
    raw = prototype.model_dump(mode="json")
    voice = raw["body"]["voices" if kind == "synth" else "slots"][0]
    voice["envelope"]["release"] = [{"duration": "2 s", "to": 1}]
    voice["envelfos"]["envelfo"] = {
        "kind": "envelope",
        "initial": 0.2,
        "segments": [
            {"duration": "1/40 s", "to": 0.2},
            {"duration": "1/10 s", "to": 1.0},
            {
                "kind": "exponential_approach",
                "asymptote": 0.0,
                "time_constant": 0.025,
                "threshold": 0.3001,
                "transition_to": 0.3,
                "transition_seconds": 0.0125,
            },
        ],
        "release": [
            {
                "kind": "exponential_approach",
                "asymptote": 0.0,
                "time_constant": 0.0125,
                "threshold": 0.0001,
                "transition_to": 0.0,
                "transition_seconds": 0.0125,
                "minimum_transition_distance": 0.0001,
            }
        ],
    }
    voice["modulation"]["sources"][0]["minimum"] = 0
    voice["modulation"]["routes"][0]["points"] = [
        {"input": 0, "amount": 0},
        {"input": 1, "amount": 1},
    ]
    document = type(prototype).model_validate(raw)
    events = [
        onset(pitch=440).model_copy(update={"controls": {}}),
        Release(tick=release_frame, ordinal=1, part="main", trigger_id="note"),
    ]
    if kind == "synth":
        prepared = synth.prepare(document)
        actions = synth_trace.prepare(document.body, events, seed=0).actions
        source = held_synth_audio
    else:
        samples = {"asset": np.tile([0.125, 0.0625], (96000, 1))}
        prepared = sample_instrument.prepare(document, samples)
        actions = trace.prepare(document.body, events, seed=0).actions
        source = np.array([0.125, 0.25 * 0.125 + 0.0625])
    stop = 16000
    started = next(a for a in actions if isinstance(a, VoiceStart))
    actions.append(
        VoiceRetirement(
            tick=stop,
            ordinal=0,
            voice_id=started.voice_id,
            action="stop",
            cause=RetirementCause.transport_stop,
        )
    )
    gain = levels(np.arange(48000) / 48000, release_frame / 48000)
    assert not np.any(gain[stop:])
    expected = source * gain[:, None]
    for backend in ["numpy", "native"]:
        if kind == "synth":
            renderer = synth.OfflineSynth(prepared, backend=backend)
        else:
            renderer = sample_instrument.OfflineSampler(prepared, backend=backend)
        chunks = []
        boundaries = sorted({0, release_frame, release_frame + 7, 6001, 48000})
        for start, end in pairwise(boundaries):
            chunks.append(
                renderer.advance(
                    [a for a in actions if start <= a.tick < end], start, end
                )
            )
            snapshot = renderer.snapshot()
            restored = type(snapshot).model_validate_json(snapshot.model_dump_json())
            renderer = type(renderer)(prepared, backend=backend)
            renderer.restore(restored)
        check_audio(
            tmp_path / f"{kind}-{backend}.wav", np.concatenate(chunks), expected
        )
    persistent = (
        synth.PersistentSynth(prepared, voices=2)
        if kind == "synth"
        else sample_instrument.PersistentSampler(prepared, voices=2)
    )
    split = release_frame + 7
    head = persistent.advance([a for a in actions if a.tick < split], 0, split)
    snapshot = persistent.snapshot()
    tail_actions = [a for a in actions if a.tick >= split]
    tail = persistent.advance(tail_actions, split, 48000)
    persistent.restore(snapshot)
    replay = np.concatenate(
        [
            persistent.advance([], split, split + 31),
            persistent.advance(tail_actions, split + 31, 48000),
        ]
    )
    np.testing.assert_allclose(replay, tail, atol=1e-10, rtol=1e-9)
    check_audio(
        tmp_path / f"{kind}-persistent.wav", np.concatenate([head, tail]), expected
    )


def levels(at: np.ndarray, release: float) -> np.ndarray:
    def onset_level(age: np.ndarray) -> np.ndarray:
        curve = log(0.3001)
        duration = round(-0.025 * curve * 1e9) / 1e9
        decay_age = np.clip(age - 0.125, 0, duration)
        decay = np.exp(curve * decay_age / duration)
        settling = 0.3001 + (0.3 - 0.3001) * np.clip(
            (age - 0.125 - duration) / 0.0125, 0, 1
        )
        return np.where(
            age < 0.025,
            0.2,
            np.where(
                age < 0.125,
                0.2 + 8 * (age - 0.025),
                np.where(age < 0.125 + duration, decay, settling),
            ),
        )

    initial = float(onset_level(np.asarray(release)))
    curve = log(0.0001 / initial)
    duration = round(-0.0125 * curve * 1e9) / 1e9
    age = np.maximum(0, at - release)
    releasing = np.where(
        age < duration,
        initial * np.exp(curve * np.minimum(age / duration, 1)),
        0.0001 * np.maximum(0, 1 - (age - duration) / 0.0125),
    )
    return np.where(at < release, onset_level(at), releasing)
