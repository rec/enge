from itertools import pairwise
from pathlib import Path
from typing import Literal

import numpy as np
import pytest
from test_dynamic_synth import onset
from test_lfo_instrument import lfo_score
from test_synth import check_audio
from ufor import synth_trace
from ufor.events import EnvelfoChange, PerformanceEvent, Release
from ufor.synth import SynthInstrumentScore

from enge import live, synth


@pytest.mark.parametrize("backend", ["numpy", "native"])
def test_sampled_amplitude_and_modulation_follow_reversal_and_release(
    tmp_path: Path, backend: Literal["numpy", "native"]
) -> None:
    raw = lfo_score("synth").model_dump(mode="json")
    voice = raw["body"]["voices"][0]
    voice["oscillator"] = {"waveform": "square"}
    attack = [0, 0.125, 0.875, 1]
    modulation = [0, 0.5, 0.625, 1]
    release = [0, 0.625, 1]
    voice["envelope"] = {
        "segments": [{"duration": "1/2 s", "to": 1, "progress_table": attack}],
        "release": [{"duration": "1/4 s", "to": 0, "progress_table": release}],
    }
    voice["envelfos"]["envelfo"] = {
        "kind": "envelope",
        "segments": [{"duration": "1/2 s", "to": 1, "progress_table": modulation}],
        "release": [{"duration": "1/4 s", "to": 0, "progress_table": release}],
    }
    voice["modulation"]["sources"][0]["minimum"] = 0
    voice["modulation"]["routes"][0]["points"] = [
        {"input": 0, "amount": 0},
        {"input": 1, "amount": 1},
    ]
    document = SynthInstrumentScore.model_validate(raw)
    start, reverse, forward, end = 1304, 17911, 23916, 31317
    targets: list[Literal["envelope", "envelfo"]] = ["envelope", "envelfo"]
    events: list[PerformanceEvent] = [
        onset(start, pitch=0.1).model_copy(update={"controls": {}}),
        *[
            EnvelfoChange(
                tick=tick,
                ordinal=ordinal,
                part="main",
                trigger_id="note",
                target=target,
                name=None if target == "envelope" else "envelfo",
                action="reverse",
            )
            for tick in (reverse, forward)
            for ordinal, target in enumerate(targets)
        ],
        Release(tick=end, ordinal=0, part="main", trigger_id="note"),
    ]
    actions = synth_trace.prepare(document.body, events, seed=0).actions
    prepared = synth.prepare(document)
    renderer = synth.OfflineSynth(prepared, backend)
    chunks = []
    for first, last in pairwise((0, 8191, 19103, end + 59, 48000)):
        chunks.append(
            renderer.advance(
                [a for a in actions if first <= a.tick < last], first, last
            )
        )
        snapshot = renderer.snapshot()
        renderer = synth.OfflineSynth(prepared, backend)
        renderer.restore(type(snapshot).model_validate_json(snapshot.model_dump_json()))

    frames = np.arange(48000)
    age = np.minimum(frames, end) - start
    age -= 2 * np.clip(frames - reverse, 0, forward - reverse)
    amp = np.interp(age, [0, 8000, 16000, 24000], attack)
    mod = np.interp(age, [0, 8000, 16000, 24000], modulation)
    tail = 1 - np.interp(frames - end, [0, 6000, 12000], release)
    expected = np.zeros((48000, 2))
    expected[:, 0] = amp * mod * tail**2
    check_audio(
        tmp_path / f"sampled-envelope-{backend}.wav", np.concatenate(chunks), expected
    )


@pytest.mark.parametrize("target", ["amplitude", "modulation"])
def test_native_live_round_trips_sampled_envelopes(tmp_path: Path, target: str) -> None:
    raw = lfo_score("synth").model_dump(mode="json")
    voice = raw["body"]["voices"][0]
    segment = {"duration": "1/2 s", "to": 1, "progress_table": [0, 0.125, 1]}
    release = [{"duration": "1/4 s", "to": 0, "progress_table": [0, 0.75, 1]}]
    if target == "amplitude":
        voice["envelope"] = {"segments": [segment], "release": release}
    else:
        voice["envelfos"]["envelfo"] = {
            "kind": "envelope",
            "segments": [segment],
            "release": release,
        }
        voice["modulation"]["sources"][0]["minimum"] = 0
        voice["modulation"]["routes"][0]["points"] = [
            {"input": 0, "amount": 0},
            {"input": 1, "amount": 1},
        ]
    document = SynthInstrumentScore.model_validate(raw)
    prepared = synth.prepare(document)
    release_frame = 16000
    actions = synth_trace.prepare(
        document.body,
        [
            onset(0, pitch=0.1).model_copy(update={"controls": {}}),
            Release(tick=release_frame, ordinal=0, part="main", trigger_id="note"),
        ],
        seed=0,
    ).actions
    expected = synth.OfflineSynth(prepared, "native").advance(actions, 0, 48000)
    engine = live.NativeLiveEngine(
        {"tone": synth.PersistentSynth(prepared, voices=1)}, 48000
    )
    split = release_frame + 43
    audio = np.empty_like(expected)
    engine.advance_into({"tone": actions}, [], 0, split, audio[:split])
    snapshot = engine.snapshot()
    engine.advance_into({"tone": []}, [], split, 48000, audio[split:])
    engine.restore(snapshot)
    replay = np.empty_like(audio[split:])
    engine.advance_into({"tone": []}, [], split, 48000, replay)
    np.testing.assert_array_equal(replay, audio[split:])
    check_audio(tmp_path / f"sampled-envelope-live-{target}.wav", audio, expected)
