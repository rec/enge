from pathlib import Path

import numpy as np
import pytest
from test_effects import graph_input
from test_modulated_multitap import replay_audio
from test_noise import scalar_noise, score
from test_rubberband import write_wav
from test_sample_instrument import sample_score
from test_synth import check_audio
from ufor import audio_effects, synth_trace
from ufor.events import ControlChange, Release, Trigger
from ufor.samples.instrument import SampleInstrumentScore
from ufor.samples.processing import ModalBankSettings, ModalMode
from ufor.synth import SynthInstrumentScore

from enge import effects, live, noise, sample_instrument
from enge.modal import fit_modes


def test_fit_struck_body_ignores_sustained_tone(tmp_path: Path) -> None:
    time = np.arange(48000) / 48000
    expected = [(231.7, 0.6, 1.8), (718.2, 0.25, 0.55)]
    strike = 0.1 * np.sin(2 * np.pi * 1100 * time)
    for frequency, gain, decay in expected:
        strike += gain * 0.001 ** (time / decay) * np.sin(2 * np.pi * frequency * time)
    write_wav(tmp_path / "strike.wav", strike[:, None])
    modes = fit_modes(strike)
    for mode, (frequency, gain, decay) in zip(modes, expected, strict=True):
        assert mode.frequency_hz == pytest.approx(frequency, abs=0.1)
        assert mode.gain == pytest.approx(gain, rel=0.01)
        assert mode.decay_seconds == pytest.approx(decay, rel=0.01)
    assert fit_modes(strike, maximum_modes=1) == modes[:1]
    assert fit_modes(np.zeros_like(strike)) == []


def test_modal_tail_retunes_and_damps_across_checkpoint(tmp_path: Path) -> None:
    bank = ModalBankSettings(
        modes=[
            ModalMode(frequency_hz=220, gain=0.8, decay_seconds=1),
            ModalMode(frequency_hz=610, gain=-0.2, decay_seconds=0.4),
            ModalMode(frequency_hz=24000, gain=1, decay_seconds=1),
        ],
        mix=0.75,
    )
    graph = effects.serial_graph(
        audio_effects.AttachmentScope.master,
        graph_input(),
        [audio_effects.ModalBank(name="body", bank=bank)],
        48000,
    )
    source = np.zeros((48000, 2))
    source[0] = [0.5, -0.25]
    actions: list[audio_effects.EffectAction] = [
        audio_effects.InputEndAction(tick=1, ordinal=0, input="main"),
        audio_effects.ParameterAction(
            tick=2001,
            ordinal=0,
            processor="body",
            parameter="transpose_cents",
            value=1200,
        ),
        audio_effects.ParameterAction(
            tick=4001, ordinal=0, processor="body", parameter="damping", value=0.5
        ),
    ]
    frames = np.arange(48000)
    cycles = (frames + np.maximum(0, frames - 2000)) / 48000
    decay = (frames + 9 * np.maximum(0, frames - 4000)) / 48000
    wet = sum(
        m.gain
        * np.cos(2 * np.pi * m.frequency_hz * cycles)
        * 0.001 ** (decay / m.decay_seconds)
        for m in bank.modes[:2]
    )
    expected = source * 0.25 + np.asarray(wet)[:, None] * source[0] * 0.75
    replay_audio(tmp_path, graph, source, actions, expected, True, split=3001)


def modal_controls() -> dict[str, object]:
    targets = [
        {"name": "modal_bank", "parameter": "transpose_cents"},
        {"name": "modal_bank", "parameter": "damping"},
    ]
    return {
        "bindings": [
            {"name": "key", "kind": "key"},
            {"name": "pressure", "kind": "control", "control": "pressure"},
        ],
        "modulation": {
            "parameters": [
                {
                    "target": targets[0],
                    "unit": "cents",
                    "scope": "voice",
                    "minimum": -6900,
                    "maximum": 5800,
                    "default": 0,
                },
                {
                    "target": targets[1],
                    "unit": "ratio",
                    "scope": "voice",
                    "minimum": 0,
                    "maximum": 1,
                    "default": 0,
                },
            ],
            "sources": [
                {"name": "key", "scope": "voice", "minimum": 0, "maximum": 127},
                {"name": "pressure", "scope": "trigger", "minimum": 0, "maximum": 1},
            ],
            "routes": [
                {
                    "name": "track",
                    "source": "key",
                    "target": targets[0],
                    "operation": "add",
                    "unit": "cents",
                    "points": [
                        {"input": 0, "amount": -6900},
                        {"input": 127, "amount": 5800},
                    ],
                },
                {
                    "name": "damp",
                    "source": "pressure",
                    "target": targets[1],
                    "operation": "add",
                    "unit": "ratio",
                    "points": [{"input": 0, "amount": 0}, {"input": 1, "amount": 1}],
                },
            ],
        },
        "processing": {
            "modal_bank": {
                "modes": [{"frequency_hz": 440, "gain": 0.5, "decay_seconds": 0.2}]
            }
        },
    }


def test_noise_chord_rings_after_release_with_independent_damping(
    tmp_path: Path,
) -> None:
    raw = score().model_dump(mode="json")
    raw["body"]["controls"] = {"pressure": {}}
    voice = raw["body"]["voices"][0]
    voice.update(modal_controls())
    voice["envelope"] = {
        "segments": [{"duration": 0, "to": 1}],
        "release": [{"duration": 0, "to": 0}],
    }
    document = SynthInstrumentScore.model_validate(raw)
    events = [
        Trigger(
            tick=0,
            ordinal=i,
            part="main",
            trigger_id=f"note-{i}",
            key=69 + 12 * i,
            controls={"pressure": 0.5 * i},
        )
        for i in range(2)
    ]
    actions = synth_trace.prepare(
        document.body,
        [
            *events,
            *[
                Release(tick=1, ordinal=i, part="main", trigger_id=f"note-{i}")
                for i in range(2)
            ],
        ],
        seed=13,
    ).actions
    prepared = noise.prepare(document)
    time = np.arange(48000) / 48000
    expected = np.zeros((48000, 2))
    for action in actions:
        if isinstance(action, synth_trace.VoiceStart):
            assert action.noise_key is not None
            i = int(action.trigger_id == "note-1")
            tone = (
                scalar_noise(action.noise_key, 0, 1)[0, 0]
                * np.cos(2 * np.pi * 440 * (1 + i) * time)
                * 0.001 ** (time / (0.2 / 10**i))
            )
            expected += tone[:, None] * [0.5, 0.25]
    assert np.max(np.abs(expected)) > 0.01
    split = 131
    for backend in ("numpy", "native"):
        player = noise.OfflineNoise(prepared, backend)
        head = player.advance(list(actions), 0, split)
        saved = noise.NoiseSnapshot.model_validate_json(
            player.snapshot().model_dump_json()
        )
        assert len(saved.voices) == 2
        player = noise.OfflineNoise(prepared, backend)
        player.restore(saved)
        actual = np.vstack([head, player.advance([], split, 48000)])
        check_audio(tmp_path / f"noise-{backend}.wav", actual, expected)
        assert not player.snapshot().voices
    engine = live.NativeLiveEngine(
        {"body": noise.PersistentNoise(prepared, voices=2)}, 1024
    )
    output = np.empty_like(expected)
    engine.advance_into({"body": list(actions)}, [], 0, split, output[:split])
    checkpoint = engine.snapshot()
    for block in (997, 512):
        engine.restore(checkpoint)
        for start in range(split, 48000, block):
            end = min(start + block, 48000)
            engine.advance_into({"body": []}, [], start, end, output[start:end])
        check_audio(tmp_path / f"noise-live-{block}.wav", output, expected)


def test_stereo_strike_responds_to_pressure_after_sample_end(tmp_path: Path) -> None:
    raw = sample_score(frames=8).model_dump(mode="json")
    raw["body"]["settings"]["controls"] = {"pressure": {}}
    slot = raw["body"]["slots"][0]
    slot.update(modal_controls())
    slot["mapping"]["pitch_tracking"] = False
    score = SampleInstrumentScore.model_validate(raw)
    sample = np.zeros((8, 2))
    sample[0] = [0.5, -0.25]
    prepared = sample_instrument.prepare(score, {"asset": sample})
    actions = sample_instrument.prepare_trace(
        prepared,
        [
            Trigger(tick=0, ordinal=0, part="main", trigger_id="strike", key=81),
            ControlChange(
                tick=2001,
                ordinal=0,
                scope="trigger",
                part="main",
                trigger_id="strike",
                control="pressure",
                value=0.5,
            ),
        ],
        seed=0,
    ).actions
    frames = np.arange(48000)
    # Default control smoothing takes 5 ms, starting at the previous value.
    pressure = 0.5 * np.clip((frames - 2001) / 240, 0, 1)
    decay = (np.cumsum(100**pressure) - 1) / 48000
    expected = (np.cos(2 * np.pi * 880 * frames / 48000) * 0.001 ** (decay / 0.2))[
        :, None
    ] * [0.25, -0.0625]
    split = 1045
    first = [a for a in actions if a.tick < split]
    last = [a for a in actions if a.tick >= split]
    for backend in ("numpy", "native"):
        player = sample_instrument.OfflineSampler(prepared, backend)
        head = player.advance(list(first), 0, split)
        snapshot = sample_instrument.SamplerSnapshot.model_validate_json(
            player.snapshot().model_dump_json()
        )
        player = sample_instrument.OfflineSampler(prepared, backend)
        player.restore(snapshot)
        actual = np.vstack([head, player.advance(list(last), split, 48000)])
        check_audio(tmp_path / f"strike-{backend}.wav", actual, expected)
        assert not player.snapshot().voices
    engine = live.NativeLiveEngine(
        {"body": sample_instrument.PersistentSampler(prepared)}, 2048
    )
    result = np.empty_like(expected)
    engine.advance_into({"body": list(first)}, [], 0, split, result[:split])
    checkpoint = engine.snapshot()
    for block in (257, 2048):
        engine.restore(checkpoint)
        for start in range(split, 48000, block):
            end = min(start + block, 48000)
            engine.advance_into(
                {"body": [a for a in last if start <= a.tick < end]},
                [],
                start,
                end,
                result[start:end],
            )
        check_audio(tmp_path / f"strike-live-{block}.wav", result, expected)
