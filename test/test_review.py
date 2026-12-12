from collections.abc import Iterator
from pathlib import Path

import numpy as np
from test_synth import check_audio

from enge.restoration import Losses, Span, find_losses, repair_losses
from enge.review import ReviewIndex, export_review, index_recording, read_candidates


def test_review_and_repair_across_windows(tmp_path: Path) -> None:
    frames = np.arange(97001)
    clean = np.random.default_rng(42).normal(0, 0.1, (len(frames), 2))
    clean[32768:33792, 0] = clean[6144:7168, 0]
    bins = np.where(frames < 40960, 10, 87)
    clean[:, 1] = 0.2 * np.sin(2 * np.pi * frames * bins / 1024)
    audio = clean.copy()
    audio[2045:5121, 0] = 0
    audio[8191:8250, 0] = -1
    audio[12287:12289, 1] = 1
    audio[-6:, 1] = 0
    audio.setflags(write=False)

    directory = tmp_path / "review"
    index = index_recording(
        directory, (audio[i : i + 509] for i in range(0, len(audio), 509))
    )
    assert (
        ReviewIndex.model_validate_json((directory / "index.json").read_text()) == index
    )
    assert index.frames == len(audio)
    for width in index.widths:
        tiles = index.read(directory, width, 8192, len(audio))
        for i, tile in enumerate(tiles, 8192 // width):
            part = audio[i * width : (i + 1) * width]
            np.testing.assert_allclose(tile[:, 0], part.min(axis=0))
            np.testing.assert_allclose(tile[:, 1], part.max(axis=0))
    fine = index.read(directory, 1024, 40959, 40961)
    assert fine[:, 1, 2:].argmax(axis=1).tolist() == [10, 87]
    overview = index.read(directory, 65536, 0, 65536)
    assert np.all(overview[0, 1, [12, 89]] > 40)

    found = list(read_candidates(directory / "candidates.jsonl"))
    (repeat,) = (c for c in found if c.kind == "repeat" and c.span.channel == 0)
    assert repeat.previous_start == 6144
    assert repeat.span == Span(channel=0, start=32768, stop=33792)
    assert any(c.kind == "spectral_change" and c.span.start == 40960 for c in found)
    rejected = repeat.model_copy(update={"note": "Loop confirmed", "rejected": True})
    export_review(tmp_path / "decisions.jsonl", [rejected])
    assert list(read_candidates(tmp_path / "decisions.jsonl")) == [rejected]
    assert repeat in read_candidates(directory / "candidates.jsonl")
    losses = Losses(
        clipping=[c.span for c in found if c.kind == "clipping"],
        dropouts=[c.span for c in found if c.kind == "dropout"],
    )
    assert losses == find_losses(audio)
    assert len(losses.clipping) == len(losses.dropouts) == 2
    repaired, review = repair_losses(audio, losses, aligned=clean)
    assert review == [Span(channel=1, start=len(audio) - 6, stop=len(audio))]
    expected = clean.copy()
    expected[-6:, 1] = 0
    check_audio(tmp_path / "repaired.wav", repaired, expected)


def test_repeated_windows_expire_even_after_silence(tmp_path: Path) -> None:
    signal = np.random.default_rng(42).normal(0, 0.1, (1024, 1))

    def blocks() -> Iterator[np.ndarray]:
        buffer = signal.copy()
        yield buffer
        buffer.fill(0)
        for _ in range(2813):
            yield buffer
        buffer[:] = signal
        yield buffer
        yield buffer

    directory = tmp_path / "minute"
    index = index_recording(directory, blocks())
    gap, repeat = read_candidates(directory / "candidates.jsonl")
    assert gap.span == Span(channel=0, start=1024, stop=2814 * 1024)
    assert repeat.previous_start == gap.span.stop
    assert repeat.span.stop == index.frames
    peaks = index.read(directory, 1024, 0, 48000)[:, 0, 1]
    check_audio(
        tmp_path / "peaks.wav",
        np.repeat(peaks.astype(float), 1024)[:, None],
        np.repeat(np.r_[signal.max(), np.zeros(46)], 1024)[:, None],
        atol=1e-7,
    )
