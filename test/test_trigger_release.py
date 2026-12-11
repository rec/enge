from pathlib import Path
from typing import Literal

import numpy as np
import pytest
import test_fm
import test_noise
import test_synth
import test_yamaha_instrument
from ufor import synth_trace
from ufor.events import ControlChange, Release, Trigger
from ufor.instrument_trace import TriggerRelease, VoiceRetirement, VoiceStart
from ufor.synth import SynthInstrumentScore

from enge import fm, noise, synth, yamaha_instrument


@pytest.mark.parametrize(
    "kind,backend",
    [
        (k, b)
        for k in ("synth", "fm", "noise")
        for b in ("numpy", "native", "persistent")
    ]
    + [(k, "numpy") for k in ("dx7", "tx81z")],
)
def test_physical_release_does_not_retire_sustained_synth_voices(
    tmp_path: Path, kind: str, backend: Literal["numpy", "native", "persistent"]
) -> None:
    if kind == "synth":
        document = test_synth.score()
    elif kind == "fm":
        document = test_fm.score()
    elif kind == "noise":
        document = test_noise.score()
    else:
        document = test_yamaha_instrument.instrument(kind)
    raw = document.model_dump(mode="json")
    raw["body"].setdefault("controls", {})["hold"] = {"default": 1}
    raw["body"]["sustain"] = {"control": "hold"}
    document = SynthInstrumentScore.model_validate(raw)
    key_up, pedal_up = 300, 901
    prepare_trace = synth_trace.prepare if backend == "numpy" else synth.prepare_trace
    trace = prepare_trace(
        document.body,
        [
            Trigger(
                tick=0, ordinal=0, part="main", trigger_id="note", key=69, pitch_hz=440
            ),
            Release(tick=key_up, ordinal=0, part="main", trigger_id="note"),
            ControlChange(
                tick=pedal_up,
                ordinal=0,
                part="main",
                scope="part",
                control="hold",
                value=0,
            ),
        ],
        seed=0,
    )
    actions = [a for a in trace.actions if not isinstance(a, TriggerRelease)]
    split, active_end = 501, 3600
    voice = next(a for a in actions if isinstance(a, VoiceStart))
    stop = VoiceRetirement(
        tick=active_end,
        ordinal=0,
        voice_id=voice.voice_id,
        cause="transport_stop",
        action="stop",
    )
    observed = sorted(
        [
            *actions,
            TriggerRelease(tick=key_up, ordinal=0, part="main", trigger_id="note"),
        ],
        key=lambda a: (a.tick, a.ordinal),
    )
    expected = renderer(document, kind, backend).advance([*actions, stop], 0, 48000)
    engine = renderer(document, kind, backend)
    first = engine.advance([a for a in observed if a.tick < split], 0, split)
    saved = engine.snapshot()
    assert saved.voices
    later = [a for a in observed if a.tick >= split]
    tail = engine.advance(later, split, active_end)
    engine.restore(saved)
    replay_split = 1291
    replay = np.concatenate(
        [
            engine.advance(later, split, replay_split),
            engine.advance([], replay_split, active_end),
        ]
    )
    np.testing.assert_allclose(replay, tail, rtol=1e-9, atol=1e-10)
    silence = engine.advance([stop], active_end, 48000)
    test_synth.check_audio(
        tmp_path / "physical-release.wav",
        np.concatenate([first, replay, silence]),
        expected,
    )


def renderer(
    document: SynthInstrumentScore,
    kind: str,
    backend: Literal["numpy", "native", "persistent"],
) -> (
    synth.OfflineSynth
    | synth.PersistentSynth
    | fm.OfflineFM
    | noise.OfflineNoise
    | yamaha_instrument.OfflineYamaha
):
    if kind == "synth":
        definition = synth.prepare(document)
        return (
            synth.PersistentSynth(definition)
            if backend == "persistent"
            else synth.OfflineSynth(definition, backend)
        )
    if kind == "fm":
        definition = fm.prepare(document)
        return (
            fm.PersistentFM(definition)
            if backend == "persistent"
            else fm.OfflineFM(definition, backend)
        )
    if kind == "noise":
        definition = noise.prepare(document)
        return (
            noise.PersistentNoise(definition)
            if backend == "persistent"
            else noise.OfflineNoise(definition, backend)
        )
    return yamaha_instrument.OfflineYamaha(yamaha_instrument.prepare(document))
