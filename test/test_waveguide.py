from pathlib import Path

import numpy as np
import pytest
from test_modular import note, render_voice
from test_synth import check_audio
from ufor import modular
from ufor.events import ControlChange, Release
from ufor.synth import ModularVoice
from ufor.synth_trace import VoiceStart

from enge import synth, waveguide
from enge.modular import StreamPlayer, render_stream


@pytest.mark.parametrize("model", ["bow", "reed", "flute", "brass"])
def test_sustained_driver_starts_from_silence_and_stays_bounded(
    tmp_path: Path, model: str
) -> None:
    score = guide(model)
    t = np.linspace(0, 1, 19200)
    signals = {
        "hz": np.r_[np.full(28800, 220.0), 20 + t * 5980],
        "drive": np.r_[np.zeros(4800), np.full(24000, 0.6), 2 * t - 1],
        "pressure": np.r_[np.full(28800, 0.5), 1 - t],
        "position": np.r_[np.full(28800, 0.25), t],
        "damping": np.r_[np.full(28800, 0.5), t],
        "stiffness": np.r_[np.zeros(28800), 1 - t],
        "decay": np.r_[np.full(28800, 3.0), 0.01 + t * 59.99],
    }
    y = render_stream(score, 48000, signals, backend="numpy")["out"]
    assert not y[:4800].any()
    assert np.max(np.abs(y)) <= 1
    spectrum = np.abs(np.fft.rfft(np.hanning(12000) * y[16800:28800], 48000))
    assert np.max(spectrum) > 1
    assert np.argmax(spectrum) == pytest.approx(440 if model == "brass" else 220, abs=5)
    native = render_stream(score, 48000, signals)["out"]
    check_audio(tmp_path / f"{model}-range.wav", native[:, None], y[:, None])


@pytest.mark.parametrize("model", list(modular.WaveguideModel))
def test_play_a_note_through_a_change_of_contact(
    tmp_path: Path, model: modular.WaveguideModel
) -> None:
    control, value, before, after = {
        "pluck": ("position", 0.5, 220, 220),
        "bow": ("speed", 0.2, 220, 220),
        "reed": ("pressure", 1.0, 220, 224.4),
        "flute": ("speed", 0.9, 220, 440),
        "brass": ("pressure", 0.9, 440, 660),
    }[model]
    score = waveguide.instrument(model)
    actions = synth.prepare_trace(score, [note(hz=220)], seed=12).actions
    key = next(a.envelfo_key for a in actions if isinstance(a, VoiceStart))
    voice = score.body.voices[0]
    assert isinstance(voice, ModularVoice)
    modules = voice.modular.modules
    key ^= next(i for i, m in enumerate(modules) if m.kind == "waveguide")
    state = waveguide.initial(48000)
    tone = np.zeros(48000)
    for i in range(43800):
        changed = i >= 16800
        pressure = value if changed and control == "pressure" else 0.5
        position = value if changed and control == "position" else 0.25
        speed = value if changed and control == "speed" else 0.6
        if model == "bow":
            speed = 2 * (value if changed else 0.8) - 1
        if model == "pluck":
            speed = float(i == 0)
        if i >= 39000:
            speed = 0.0
        tone[i] = waveguide.step(
            model, 48000, state, [220, speed, pressure, position, 0.5, 0, 3.0], key
        )
    tone[39000:43800] *= 1 - np.arange(4800) / 4800
    assert np.max(np.abs(tone)) <= 1
    for start, expected in ((4800, before), (26400, after)):
        audio = tone[start : start + 12000]
        spectrum = np.abs(np.fft.rfft(audio * np.hanning(len(audio)), 48000))
        assert np.max(spectrum) > 0.1
        if model == "pluck":
            assert spectrum[220] > 1
            if start == 26400:
                assert spectrum[440] < 0.01 * spectrum[220]
        else:
            assert np.argmax(spectrum) == pytest.approx(expected, abs=5)
    samples = render_voice(
        score,
        [
            note(hz=220),
            ControlChange(
                tick=16800,
                ordinal=1,
                control=control,
                scope="trigger",
                part="main",
                trigger_id="a",
                value=value,
            ),
            Release(tick=39000, ordinal=2, part="main", trigger_id="a"),
        ],
        17021,
    )
    check_audio(tmp_path / f"{model}.wav", samples, np.column_stack([tone, tone]))


def guide(model: str) -> modular.ModularScore:
    inputs = ["drive", "hz", "decay", "stiffness", "pressure", "damping", "position"]
    return modular.ModularScore.model_validate(
        {
            "name": "string",
            "title": "Pitch and damping",
            "body": {
                "end_frame": 48000,
                "inputs": inputs,
                "modules": [
                    *[dict(name=k, kind="audio_input", port=k) for k in inputs],
                    dict(name="pitch", kind="affine", input="hz", unit="hz"),
                    dict(
                        name="string",
                        kind="waveguide",
                        model=model,
                        drive="drive",
                        frequency_hz="pitch",
                        damping="damping",
                        stiffness="stiffness",
                        decay_seconds="decay",
                        position="position",
                        pressure="pressure",
                    ),
                ],
                "outputs": {"out": "string"},
            },
        }
    )


def pluck_signals() -> dict[str, np.ndarray]:
    pick = np.zeros(48000)
    pick[0] = 0.5
    return {
        "drive": pick,
        "pressure": np.full(48000, 0.5),
        "damping": np.zeros(48000),
        "position": np.full(48000, 0.5),
        "hz": np.full(48000, 220.0),
        "decay": np.full(48000, 3.0),
        "stiffness": np.zeros(48000),
    }


def check_pluck(path: Path, signals: dict[str, np.ndarray]) -> np.ndarray:
    score = guide("pluck")
    reference = render_stream(score, 48000, signals, backend="numpy")["out"]
    native = render_stream(score, 48000, signals)["out"]
    check_audio(path, native[:, None], reference[:, None])
    return reference


def test_fractional_string_tuning_and_decay(tmp_path: Path) -> None:
    signals = pluck_signals()
    errors = []
    for hz in (20, 55.25, 110, 220, 440, 880, 1760, 3520, 6000):
        signals["hz"].fill(hz)
        tone = check_pluck(tmp_path / f"pitch-{hz}.wav", signals)
        # Compare the phase of the fundamental in the first and last 400 ms.
        carrier = np.hanning(19200) * np.exp(
            -2j * np.pi * hz * np.arange(19200) / 48000
        )
        z = np.dot(tone[-19200:], carrier) / np.dot(tone[:19200], carrier)
        shifted = hz + np.angle(z * np.exp(-2j * np.pi * hz * 0.6)) / (2 * np.pi * 0.6)
        errors.append(abs(1200 * np.log2(shifted / hz)))
        assert abs(z) == pytest.approx(0.001**0.2, rel=0.01)
    print(f"Worst pitch error over the tuning grid: {max(errors):.5f} cents")
    assert max(errors) < 0.001


def test_string_stiffness_stretches_third_partial(tmp_path: Path) -> None:
    signals = pluck_signals()
    signals["hz"].fill(880)
    normal = check_pluck(tmp_path / "normal.wav", signals)
    signals["stiffness"].fill(1)
    stiff = check_pluck(tmp_path / "stiff.wav", signals)
    spectra = [abs(np.fft.rfft(np.hanning(48000) * t)) for t in (normal, stiff)]
    for spectrum in spectra:
        assert np.argmax(spectrum[800:960]) + 800 == 880
    first, second = (np.argmax(s[2600:2800]) + 2600 for s in spectra)
    print(f"Third partial with stiffness 0 and 1: {first}, {second} Hz")
    assert second > first + 5


def test_string_pitch_bend_and_decay_control(tmp_path: Path) -> None:
    signals = pluck_signals()
    regular = check_pluck(tmp_path / "regular.wav", signals)
    signals["decay"].fill(1.0)
    shorter = check_pluck(tmp_path / "shorter.wav", signals)
    assert np.linalg.norm(shorter[-4800:]) < np.linalg.norm(regular[-4800:]) / 20
    signals["decay"].fill(3.0)
    signals["hz"][4800:14400] = np.linspace(220, 440, 9600)
    signals["hz"][14400:33600] = 440
    score = guide("pluck")
    bent = render_stream(score, 48000, signals, backend="numpy")["out"]
    # A sudden return doubles the loop length. Both copies of the previous
    # cycle are initially still in flight, so the octave can dominate.
    assert np.argmax(abs(np.fft.rfft(bent[14400:33600], 48000))[:600]) == 440
    assert 0 < np.max(abs(bent[34000:])) <= 1
    native = render_stream(score, 48000, signals)["out"]
    check_audio(tmp_path / "bend.wav", native[:, None], bent[:, None])


def test_waveguide_playable_key_range(tmp_path: Path) -> None:
    signals = pluck_signals()
    for key in (15, 16, 114, 115):
        signals["hz"].fill(440 * 2 ** ((key - 69) / 12))
        if key in (15, 115):
            for backend in ("numpy", "native"):
                with pytest.raises(ValueError, match="string"):
                    render_stream(guide("pluck"), 48000, signals, backend=backend)
        else:
            assert check_pluck(tmp_path / f"key-{key}.wav", signals).any()


def test_shared_body_rings_after_damping_the_driven_string(tmp_path: Path) -> None:
    score = waveguide.coupled_strings(48000)
    inputs = {n: np.zeros(48000) for n in ("first", "second")}
    inputs["first"][0] = 1
    controls = {"first": np.ones(48000)}
    controls["first"][12000:] = 0
    reference = render_stream(score, 48000, inputs, controls=controls, backend="numpy")
    channels = ["first", "second", "body"]
    assert np.max(np.abs(reference["second"][13800:])) > 1e-6
    isolated = render_stream(
        score, 48000, inputs, controls={"coupling": np.zeros(48000)}
    )
    assert not isolated["second"].any()
    player = StreamPlayer(score, 48000, maximum_block_frames=48000)
    output = {n: np.empty(48000) for n in channels}

    def play(a: int, b: int) -> None:
        player.advance_into(
            {n: s[a:b] for n, s in inputs.items()},
            a,
            b,
            {n: s[a:b] for n, s in output.items()},
            controls={n: s[a:b] for n, s in controls.items()},
        )

    play(0, 12207)
    snapshot = player.snapshot()
    play(12207, 48000)
    player.restore(snapshot)
    for a in range(12207, 48000, 997):
        play(a, min(48000, a + 997))
    check_audio(
        tmp_path / "coupled.wav",
        np.column_stack([output[n] for n in channels]),
        np.column_stack([reference[n] for n in channels]),
    )
    score.body.modules.reverse()
    reversed_audio = render_stream(score, 48000, inputs, controls=controls)
    for n in channels:
        np.testing.assert_array_equal(output[n], reversed_audio[n])
