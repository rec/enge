import csv
import wave
from hashlib import sha256
from pathlib import Path

import numpy as np
import pytest

from enge import processing_record, restoration


def test_export_replays_repair_and_keeps_observations_separate(tmp_path: Path) -> None:
    source = np.random.default_rng(42).normal(0, 0.001, (96000, 2))
    source[43000:56000, 1] = 0.1
    source[48000, 1] = 0.8
    source.setflags(write=False)
    span = restoration.Span(channel=1, start=48000, stop=48001)
    pending = restoration.Span(channel=0, start=0, stop=5)
    repaired, review = restoration.repair_pops(source, [span, pending])
    profile = restoration.learn_noise(repaired, 500, 14000)
    cleaned = restoration.reduce_noise(repaired, profile, maximum_cut_db=6)
    channels = ["left", "right"]
    edits = [
        processing_record.Edit(
            operation="repair_pops", spans=[span], reconstructed=True
        ),
        processing_record.Edit(
            operation="reduce_noise",
            spans=[
                restoration.Span(channel=i, start=0, stop=len(source)) for i in range(2)
            ],
            profile_selection=[
                restoration.Span(channel=i, start=500, stop=14000) for i in range(2)
            ],
            settings={"maximum_cut_db": 6},
        ),
    ]
    observation = processing_record.Observation(
        span=span, measurement="peak", value=0.8, unit="amplitude"
    )
    destination = tmp_path / "take"
    record = processing_record.export_restoration(
        destination,
        source,
        cleaned,
        channels=channels,
        edits=edits,
        observations=[observation],
        review=review,
        export_gain=0.5,
    )
    saved = processing_record.ProcessingRecord.model_validate_json(
        (destination / "record.json").read_bytes()
    )
    assert saved == record
    assert (
        saved.original.samples_sha256
        == sha256(source.astype("<f8").tobytes()).hexdigest()
    )
    assert saved.review == [pending]
    repair, reduction = saved.edits
    assert repair.reconstructed and not reduction.reconstructed
    replay, _ = restoration.repair_pops(source, repair.spans)
    selection = reduction.profile_selection[0]
    learned = restoration.learn_noise(replay, selection.start, selection.stop)
    cut = reduction.settings["maximum_cut_db"]
    assert isinstance(cut, int)
    result = restoration.reduce_noise(replay, learned, maximum_cut_db=cut)
    assert processing_record.Recording.measure(result, channels) == saved.derivative
    path = destination / "derivative.wav"
    assert sha256(path.read_bytes()).hexdigest() == saved.wav_sha256
    with wave.open(str(path)) as stream:
        assert stream.getframerate() == 48000
        assert stream.getnframes() == len(source)
        pcm = np.frombuffer(stream.readframes(len(source)), dtype="<i4").reshape(-1, 2)
    np.testing.assert_array_equal(
        pcm, np.rint(result * saved.export_gain * (2**31 - 1))
    )
    with (destination / "measurements.csv").open(newline="") as file:
        (row,) = csv.DictReader(file)
        assert row["channel"] == "right" and float(row["value"]) == 0.8
    with pytest.raises(FileExistsError):
        processing_record.export_restoration(
            destination, source, source, channels=channels, edits=[], observations=[]
        )
    assert sha256(path.read_bytes()).hexdigest() == saved.wav_sha256
