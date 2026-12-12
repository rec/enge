from pathlib import Path

import numpy as np
import pytest
from test_synth import check_audio
from test_yamaha_generators import modulation
from test_yamaha_instrument import instrument
from ufor import synth_trace
from ufor.control import TempoMap
from ufor.events import Trigger
from ufor.instrument_trace import RetirementCause, VoiceRetirement
from ufor.synth import SynthInstrumentScore

from enge import yamaha_instrument
from enge.synth import EngineError

pytestmark = pytest.mark.release_qualification


@pytest.mark.parametrize("kind", ["dx7", "tx81z", "wt11"])
@pytest.mark.parametrize("generator", ["envelope", "lfo"])
def test_yamaha_beat_sources_follow_host_tempo_and_restore(
    tmp_path: Path, kind: str, generator: str
) -> None:
    raw = instrument(kind).model_dump(mode="json")
    template = raw["body"]["voices"][0]
    body = (
        {
            "kind": "envelope",
            "segments": [{"duration": "2 beats", "to": 1}],
            "clock": "beats",
        }
        if generator == "envelope"
        else {
            "kind": "lfo",
            "scope": "voice",
            "clock": "beats",
            "position_driver": "transport",
            "reset": "transport",
            "rate": "1",
        }
    )
    template["envelfos"] = {"level": body}
    template["bindings"] = [{"name": "level", "kind": "envelfo", "reference": "level"}]
    template["modulation"] = modulation("voice")
    if generator == "lfo":
        template["modulation"]["sources"][0]["minimum"] = -1
        template["modulation"]["routes"][0]["points"][0] = {"input": -1, "amount": 0}
    document = SynthInstrumentScore.model_validate(raw)
    definition = yamaha_instrument.prepare(document)
    clock = TempoMap.model_validate(
        {
            "points": [
                {"at_seconds": "0", "beat": "0", "bpm": "1200"},
                {"at_seconds": "1/40", "beat": "1/2", "bpm": "600"},
                {"at_seconds": "1/20", "beat": "3/4", "bpm": "600", "running": False},
                {"at_seconds": "3/40", "beat": "8", "bpm": "1200"},
            ]
        }
    )
    with pytest.raises(EngineError, match="requires a host tempo map"):
        yamaha_instrument.OfflineYamaha(definition)
    events = [
        Trigger(tick=0, ordinal=0, part="main", trigger_id="note", key=69, velocity=1)
    ]
    actions = synth_trace.prepare(document.body, events, seed=0).actions
    engine = yamaha_instrument.OfflineYamaha(definition, tempo_map=clock)
    split, stop = 2400, 4800
    first = engine.advance(actions, 0, split)
    saved = yamaha_instrument.YamahaSnapshot.model_validate_json(
        engine.snapshot().model_dump_json()
    )
    tail = engine.advance([], split, stop)
    replay = yamaha_instrument.OfflineYamaha(definition, tempo_map=clock)
    replay.restore(saved)
    restored_tail = np.concatenate(
        [
            replay.advance([], split, 3601),
            replay.advance([], 3601, stop),
        ]
    )
    np.testing.assert_allclose(restored_tail, tail, rtol=0, atol=1e-15)
    foreign = yamaha_instrument.OfflineYamaha(
        definition,
        tempo_map=TempoMap.model_validate(
            {"points": [{"at_seconds": "0", "beat": "0", "bpm": "120"}]}
        ),
    )
    before = foreign.snapshot()
    with pytest.raises(EngineError, match="different host tempo map"):
        foreign.restore(saved)
    assert foreign.snapshot() == before
    plain = document.model_dump(mode="json")
    plain["body"]["voices"][0].update(envelfos={}, bindings=[], modulation={})
    baseline = SynthInstrumentScore.model_validate(plain)
    expected = np.zeros((48000, 2))
    expected[:stop] = yamaha_instrument.OfflineYamaha(
        yamaha_instrument.prepare(baseline)
    ).advance(synth_trace.prepare(baseline.body, events, seed=0).actions, 0, stop)
    seconds = np.arange(stop) / 48000
    beats = (
        20 * np.minimum(seconds, 0.025)
        + 10 * np.clip(seconds - 0.025, 0, 0.025)
        + 20 * np.maximum(seconds - 0.075, 0)
    )
    if generator == "lfo":
        beats[3600:] += 7.25
        signal = 0.5 + 0.5 * np.sin(2 * np.pi * beats)
    else:
        signal = beats / 2
    expected[:stop] *= signal[:, None]
    retirement = VoiceRetirement(
        tick=stop,
        ordinal=0,
        voice_id=saved.voices[0].voice_id,
        cause=RetirementCause.transport_stop,
        action="stop",
    )
    check_audio(
        tmp_path / "beat-source.wav",
        np.concatenate(
            [first, restored_tail, replay.advance([retirement], stop, 48000)]
        ),
        expected,
    )
