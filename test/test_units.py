from pathlib import Path
from typing import Literal

import numpy as np
import pytest
import test_fm
import test_synth
from test_dynamic_synth import onset
from test_effects import graph_input
from test_envelfo_latch import latch_score
from test_synth import check_audio
from ufor import audio_effects, instrument_trace, synth_trace
from ufor.events import PerformanceEvent, Trigger
from ufor.samples import instrument, trace
from ufor.synth import SynthInstrumentScore

from enge import effects, fm, presets, sample_instrument, synth


@pytest.mark.parametrize("engine", ["synth", "fm"])
def test_quantity_authored_instruments_match_canonical_audio(
    tmp_path: Path, engine: str
) -> None:
    original = test_fm.score() if engine == "fm" else test_synth.score()
    raw = original.model_dump(mode="json")
    raw["timebases"][0]["rate"]["numerator"] = "48 kHz"
    voice = raw["body"]["voices"][0]
    voice["mapping"]["reference_pitch_hz"] = "0.44 kHz"
    voice["processing"]["volume_db"] = "0 dB"
    voice["processing"]["tuning_cents"] = "1 semitone"
    voice["minimum_hold_seconds"] = "1/3 ms"
    envelopes = (
        [o["envelope"] for o in voice["fm"]["operators"]]
        if engine == "fm"
        else [voice["envelope"]]
    )
    for envelope in envelopes:
        envelope["segments"] = [{"duration": "10 ms", "to": 1}]
        envelope["release"] = [{"duration": "20 ms", "to": 0}]
    authored = SynthInstrumentScore.model_validate(raw)
    # Revalidation of the normalized document exercises the public export boundary.
    canonical = SynthInstrumentScore.model_validate(authored.model_dump(mode="json"))
    assert authored == canonical
    event = Trigger.model_validate(
        {
            "tick": "0 tick",
            "ordinal": 0,
            "part": "main",
            "trigger_id": "note",
            "key": 69,
            "pitch_hz": "0.44 kHz",
        }
    )
    numeric_event = event.model_copy(update={"tick": 0, "pitch_hz": 440.0})
    actions: list[instrument_trace.TraceAction] = list(
        synth_trace.prepare(authored.body, [event], seed=0).actions
    )
    expected_actions: list[instrument_trace.TraceAction] = list(
        synth_trace.prepare(canonical.body, [numeric_event], seed=0).actions
    )
    assert actions == expected_actions
    if engine == "fm":
        definition = fm.prepare(authored)
        renderers = (
            fm.OfflineFM(definition),
            fm.OfflineFM(definition, "native"),
            fm.PersistentFM(definition, voices=1),
        )
        reference = fm.OfflineFM(fm.prepare(canonical))
    else:
        definition = synth.prepare(authored)
        renderers = (
            synth.OfflineSynth(definition),
            synth.OfflineSynth(definition, "native"),
            synth.PersistentSynth(definition, voices=1),
        )
        reference = synth.OfflineSynth(synth.prepare(canonical))
    assert definition.sample_rate == 48000
    assert type(definition.sample_rate) is int
    expected = reference.advance(expected_actions, 0, 48000)
    for backend, renderer in zip(
        ("numpy", "native", "persistent"), renderers, strict=True
    ):
        check_audio(
            tmp_path / f"units-{engine}-{backend}.wav",
            renderer.advance(actions, 0, 48000),
            expected,
        )


def test_quantity_authored_envelfo_preserves_fractional_event_delivery(
    tmp_path: Path,
) -> None:
    canonical = latch_score("lfo", 1, rate_scale=10)
    raw = canonical.model_dump(mode="json")
    patch = raw["body"]["voices"][0]["envelfos"]["gesture"]
    patch["envelfos"]["clock"]["rate"] = "80 Hz"
    patch["envelfos"]["wave"]["rate"] = "20 Hz"
    patch["events"][0]["delay"] = "1201/192 ms"
    patch["events"][1]["delay"] = "3.125 ms"
    authored = SynthInstrumentScore.model_validate(raw)
    assert authored == canonical
    events: list[PerformanceEvent] = [
        onset(0, pitch=0.1).model_copy(update={"controls": {}})
    ]
    actions: list[instrument_trace.TraceAction] = list(
        synth_trace.prepare(authored.body, events, seed=81).actions
    )
    split, active_end = 900, 4800
    voice = next(a for a in actions if isinstance(a, instrument_trace.VoiceStart))
    stop = instrument_trace.VoiceRetirement(
        tick=active_end,
        ordinal=0,
        voice_id=voice.voice_id,
        cause="transport_stop",
        action="stop",
    )
    definition = synth.prepare(authored)
    reference = synth.OfflineSynth(synth.prepare(canonical))
    expected = reference.advance([*actions, stop], 0, 48000)
    # The marker at 750 queues a capture 300.25 frames later.
    assert expected[1049, 0] == expected[1050, 0]
    assert expected[1051, 0] != expected[1050, 0]
    for backend in ("numpy", "native", "persistent"):
        renderer = (
            synth.PersistentSynth(definition, voices=1)
            if backend == "persistent"
            else synth.OfflineSynth(definition, backend)
        )
        first = renderer.advance(actions, 0, split)
        snapshot = renderer.snapshot()
        tail = renderer.advance([], split, active_end)
        if isinstance(renderer, synth.PersistentSynth):
            assert isinstance(snapshot, synth.PersistentSynthSnapshot)
            renderer.restore(snapshot)
        else:
            assert isinstance(snapshot, synth.SynthSnapshot)
            renderer.restore(snapshot)
        np.testing.assert_array_equal(renderer.advance([], split, active_end), tail)
        silence = renderer.advance([stop], active_end, 48000)
        check_audio(
            tmp_path / f"units-envelfo-{backend}.wav",
            np.vstack((first, tail, silence)),
            expected,
        )


@pytest.mark.parametrize("backend", ["numpy", "native"])
def test_quantity_authored_effects_keep_amplitude_decibels_and_automation(
    tmp_path: Path, backend: Literal["numpy", "native"]
) -> None:
    graph = effects.serial_graph(
        audio_effects.AttachmentScope.voice,
        graph_input(),
        [
            audio_effects.Gain.model_validate({"name": "trim", "gain_db": "-6 dB"}),
            audio_effects.TapDelay.model_validate(
                {
                    "name": "echo",
                    "delay_seconds": "1 ms",
                    "maximum_delay_seconds": "10 ms",
                    "feedback": 0,
                }
            ),
        ],
        48000,
    )
    action = audio_effects.ParameterAction.model_validate(
        {
            "tick": "2400 frame",
            "ordinal": 0,
            "processor": "echo",
            "parameter": "delay_seconds",
            "value": "2 ms",
            "duration_frames": "64 frame",
        }
    )
    assert action.duration_frames == 64
    source = np.zeros((48000, 2))
    source[1000] = [1, 0.25]
    source[3200] = [0.25, 1]
    end = audio_effects.InputEndAction(tick=3603, ordinal=0, input="main")
    actual = effects.OfflineEffects(effects.prepare(graph, 48000), backend).advance(
        {"main": source}, [action, end], 0, 48000
    )
    expected = np.zeros_like(source)
    expected[[1048, 3296]] = source[[1000, 3200]] * 10 ** (-6 / 20)
    check_audio(tmp_path / f"units-effects-{backend}.wav", actual, expected)


def test_quantity_authored_sampler_preserves_asset_identity_and_traversal(
    tmp_path: Path,
) -> None:
    document, assets = presets.Patch(engine="sample").prepare_score(48000)
    assert isinstance(document, instrument.SampleInstrumentScore)
    raw = document.model_dump(mode="json")
    raw["timebases"][0]["rate"]["numerator"] = "48 kHz"
    raw["assets"][0]["audio"]["frames"] = "48000 frame"
    raw["assets"][0]["content"]["byte_length"] = "375 KiB"
    raw["body"]["slices"][0]["end_frame"] = "48000 frame"
    raw["body"]["slices"][0]["loop"].update(
        start_frame="0 frame", end_frame="48000 frame"
    )
    voice = raw["body"]["slots"][0]
    voice["mapping"]["reference_pitch_hz"] = "0.22 kHz"
    voice["processing"]["volume_db"] = "-6 dB"
    voice["processing"]["tuning_cents"] = "1 semitone"
    for parameter in voice["modulation"]["parameters"]:
        if parameter["target"]["parameter"] == "tuning_cents":
            parameter["default"] = "1 semitone"
    authored = instrument.SampleInstrumentScore.model_validate(raw)
    canonical = instrument.SampleInstrumentScore.model_validate(
        authored.model_dump(mode="json")
    )
    assert authored.assets[0].content == document.assets[0].content
    events: list[PerformanceEvent] = [
        onset(0, pitch=220).model_copy(update={"controls": {}})
    ]
    actions: list[instrument_trace.TraceAction] = list(
        trace.prepare(authored.body, events, seed=0).actions
    )
    definition = sample_instrument.prepare(authored, assets)
    reference = sample_instrument.OfflineSampler(
        sample_instrument.prepare(canonical, assets)
    )
    expected = reference.advance(actions, 0, 48000)
    for backend in ("numpy", "native", "persistent"):
        renderer = (
            sample_instrument.PersistentSampler(definition, voices=1)
            if backend == "persistent"
            else sample_instrument.OfflineSampler(definition, backend)
        )
        check_audio(
            tmp_path / f"units-sampler-{backend}.wav",
            renderer.advance(actions, 0, 48000),
            expected,
        )
