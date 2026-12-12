import wave
from pathlib import Path

import numpy as np
import pytest
from test_synth import check_audio

from enge import delivery
from enge.restoration import Span


def tone(db: float = -23, seconds: int = 1) -> np.ndarray:
    x = np.sin(2 * np.pi * np.arange(48000 * seconds) / 48) * 10 ** (db / 20)
    return np.column_stack((x, x))


def test_ebu_loudness_gates_and_range(tmp_path: Path) -> None:
    # EBU Tech 3341 case 1 and a two-level programme with gated quiet audio.
    steady = tone(seconds=20)
    meter = delivery.Meter(2)
    readings = meter.feed(steady)
    assert meter.channels[0].sample_peak_dbfs == pytest.approx(-23)
    assert meter.integrated_lufs == pytest.approx(-23, abs=0.1)
    assert readings[-1].short_term_lufs == pytest.approx(-23, abs=0.1)
    assert readings[-1].momentary_lufs == pytest.approx(-23, abs=0.1)
    meter.feed(tone(-50, 10))
    assert meter.finish().integrated_lufs == pytest.approx(-23, abs=0.1)
    mix = np.concatenate([steady, tone(-33, 20)])
    assert delivery.measure(mix).range_lu == pytest.approx(10, abs=0.1)
    delivered, _ = delivery.plan([delivery.measure(steady)], -20).apply(steady[:48000])
    check_audio(tmp_path / "tone.wav", delivered, tone(-20), atol=0.0005)


@pytest.mark.parametrize(
    ("period", "degrees", "peak", "expected"),
    [
        (4, 0, 0.5, -6),
        (4, 45, 0.5, -6),
        (6, 60, 0.5, -6),
        (8, 67.5, 0.5, -6),
        (4, 45, 1.41, 3),
    ],
)
def test_ebu_3341_true_peak(
    tmp_path: Path, period: int, degrees: int, peak: float, expected: float
) -> None:
    x = peak * np.sin(2 * np.pi * np.arange(48000) / period + np.deg2rad(degrees))
    fade = np.linspace(0, 1, 480)
    x[:480] *= fade
    x[-480:] *= fade[::-1]
    audio = np.column_stack([x, x])
    report = delivery.measure(audio)
    assert report.true_peak_dbtp is not None
    assert expected - 0.4 <= report.true_peak_dbtp <= expected + 0.2
    if degrees == 45:
        assert report.channels[0].sample_peak < peak * 0.71
        assert report.channels[0].true_frame % 1 == 0.5
    assert report.integrated_lufs is not None
    output, _ = delivery.plan([report], report.integrated_lufs - 6, 0).apply(audio)
    check_audio(tmp_path / "peak.wav", output, audio * 10 ** (-6 / 20))


def test_stream_boundaries_and_last_peak(tmp_path: Path) -> None:
    audio = tone(seconds=4)[:-17]
    audio[4798:4804, 0] = 1
    audio[9599:9700, 1] = 0
    audio[-30:, 1] = 0
    audio[-1, 0] = -1.1
    meter = delivery.Meter(2)
    for i in range(0, len(audio), 137):
        meter.feed(audio[i : i + 137])
    report = meter.finish()
    assert report == delivery.measure(audio)
    assert report.channels[0].sample_frame == len(audio) - 1
    assert report.channels[0].true_peak >= 1.1
    assert report.channels[0].dc == pytest.approx(audio[:, 0].mean())
    assert report.clipping == [Span(channel=0, start=4798, stop=4804)]
    assert report.silence == [
        Span(channel=1, start=9599, stop=9700),
        Span(channel=1, start=len(audio) - 30, stop=len(audio)),
    ]
    assert report.readings[-1].stop == 187200
    with pytest.raises(ValueError, match="finished"):
        meter.feed(audio)
    quiet = delivery.measure(np.zeros((48000, 1)))
    assert quiet.integrated_lufs is quiet.range_lu is quiet.true_peak_dbtp is None
    with pytest.raises(ValueError, match="gate"):
        delivery.plan([quiet])
    check_audio(tmp_path / "meter.wav", audio[48000:96000], tone())


def test_album_gain_and_peak_decision(tmp_path: Path) -> None:
    first = tone(-20)
    album = tmp_path / "album"
    album.mkdir()
    second = tone(-26)
    reports = [delivery.measure(x) for x in (first, second)]
    plan = delivery.plan(reports, target_lufs=-18)
    assert plan.gain_db == pytest.approx(4.04, abs=0.1)
    for name, x in (("a", first), ("b", second)):
        path = album / f"{name}.wav"
        delivered = plan.export(x, path)
        assert delivered == delivery.measure_wav(path)
        with wave.open(str(path)) as stream:
            out = (
                np.frombuffer(stream.readframes(48000), dtype="<i4").reshape(-1, 2)
                / 2**31
            )
        check_audio(
            tmp_path / f"album-{name}.wav",
            out,
            x * 10 ** (plan.gain_db / 20),
            atol=1e-9,
        )
        with pytest.raises(FileExistsError):
            plan.export(x, path)
    assert set(delivery.measure_folder(album)) == {album / "a.wav", album / "b.wav"}
    first[24000] = 0.98
    unsafe = delivery.plan([delivery.measure(first)], target_lufs=-12)
    assert unsafe.exceeds_ceiling
    with pytest.raises(ValueError, match="lower"):
        unsafe.apply(first)
    limited, after = unsafe.apply(first, limit=True)
    assert after.true_peak_dbtp is not None and after.true_peak_dbtp <= -1 + 1e-9
    assert after == delivery.measure(limited)
    assert np.argmax(abs(limited[:, 0])) == 24000
    # Before lookahead sees the peak the original gain must be unchanged.
    np.testing.assert_allclose(
        limited[:20000], first[:20000] * 10 ** (unsafe.gain_db / 20), atol=1e-8
    )
    check_audio(tmp_path / "limited.wav", limited, np.tile(limited[:, :1], (1, 2)))


def test_aligned_difference_and_matched_audition(tmp_path: Path) -> None:
    x = np.random.default_rng(42).normal(0, 0.1, 96000)
    y = -np.roll(x, 12) * 0.5
    comparison, residual = delivery.compare(x, y)
    assert comparison.alignment.inverted and comparison.alignment.delay_frames == 12
    assert comparison.stop == 95988
    assert comparison.difference.channels[0].sample_peak < 1e-10
    check_audio(tmp_path / "null.wav", residual[:, None], np.zeros((95988, 1)))
    loop = delivery.matched_audition(x[:, None], x[:, None] / 2)
    check_audio(
        tmp_path / "matched.wav",
        loop.read("original", 0, 96000),
        loop.read("repaired", 0, 96000),
    )
