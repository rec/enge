import wave
from pathlib import Path
from struct import unpack_from

import numpy as np
import pytest
from test_arrangement_effects import library, session
from test_render import decode, decode_pcm
from ufor.arrangement import Cue

from enge.interchange import BroadcastManifest, render_bwf, write_bwf
from enge.render import StemFile, StemManifest, render_stems


def stems(
    *names: str,
    start: int = 0,
    end: int = 48000,
    tail: int = 0,
    cues: list[Cue] | None = None,
) -> StemManifest:
    return StemManifest(
        sample_rate=48000,
        cue=None,
        cues=cues or [],
        start=start,
        musical_end=end,
        tail_frames=tail,
        end=end + tail,
        summing_set=[],
        files=[
            StemFile(
                output=n,
                source=n,
                path="../original.flac",
                role="processed",
                route=None,
                tap="post_effect",
                channels=["left", "right"],
                start=start,
                frames=end + tail - start,
            )
            for n in names
        ],
    )


@pytest.mark.parametrize("tail", [0, 48000])
def test_named_chorus_and_ring_out_match_processed_flac_stems(
    tmp_path: Path, tail: int
) -> None:
    music = library(session())
    paths = {
        n: tmp_path / f"{n}.flac"
        for n in ["dry", "bass", "echo", "bass-print", "echo-print", "mix", "master"]
    }
    output = tmp_path / "stems.json"
    render_stems(
        music,
        "music:/song.toml",
        paths,
        cue="chorus",
        tail_frames=tail,
        manifest=output,
    )
    metadata = StemManifest.model_validate_json(output.read_bytes())
    folder = tmp_path / "chorus"
    result = render_bwf(
        music,
        "music:/song.toml",
        folder,
        list(paths),
        cue="chorus",
        tail_frames=tail,
        block_size=1793,
    )
    assert result.cues == [Cue(name="chorus", start=48000, end=96000)]
    assert result.time_reference == 48000
    assert result.summing_set == ["bass-print", "echo-print"]
    assert result.cue == "chorus"
    assert result.tail_frames == tail
    for original, track in zip(metadata.files, result.files, strict=True):
        assert original.model_copy(update={"path": track.path}) == track
        with wave.open(str(folder / track.path)) as wav:
            assert wav.getnframes() == 48000 + tail
            np.testing.assert_array_equal(
                decode_pcm(wav.readframes(track.frames)), decode(paths[track.output])
            )


def chunks(data: bytes) -> dict[bytes, list[bytes]]:
    result: dict[bytes, list[bytes]] = {}
    position = 0
    while position < len(data):
        tag, size = unpack_from("<4sI", data, position)
        position += 8
        result.setdefault(tag, []).append(data[position : position + size])
        position += size + (size % 2)
    assert position == len(data)
    return result


@pytest.mark.parametrize("origin", [172800000, 2**32 + 7])
def test_chorus_keeps_placement_labels_and_stereo_tail(
    tmp_path: Path, origin: int
) -> None:
    cues = [
        Cue(name="intro", start=0, end=500000),
        Cue(name="chorus", start=480000, end=864000),
        Cue(name="solo", start=576000, end=900000),
        Cue(name="verse", start=864000, end=900000),
        Cue(name="later", start=900000, end=950000),
    ]
    audio = np.zeros((480000, 2))
    audio[42, 0] = 1
    audio[71, 1] = -1
    audio[-1, 0] = 0.125
    folder = tmp_path / "take"
    manifest = write_bwf(
        [{"voice": audio[:48000]}, {"voice": audio[48000:]}],
        folder,
        stems("voice", start=480000, end=864000, tail=96000, cues=cues),
        origin=origin,
    )
    assert (
        BroadcastManifest.model_validate_json((folder / "manifest.json").read_bytes())
        == manifest
    )
    assert manifest.cues == cues
    (track,) = manifest.files
    assert track.channels == ["left", "right"]
    assert track.frames == 480000
    assert manifest.musical_end - manifest.start == 384000
    assert manifest.peaks["voice"] == 1
    path = folder / track.path
    raw = path.read_bytes()
    assert raw[:4] == b"RIFF" and raw[8:12] == b"WAVE"
    assert unpack_from("<I", raw, 4)[0] == len(raw) - 8
    fields = chunks(raw[12:])
    (bext,) = fields[b"bext"]
    assert len(bext) == 602
    assert bext.startswith(b"processed | left/right | voice\0")
    assert unpack_from("<Q", bext, 338)[0] == manifest.time_reference == origin + 480000
    (points,) = fields[b"cue "]
    assert unpack_from("<I", points)[0] == 2
    for i, offset in enumerate([0, 96000]):
        assert unpack_from("<II4sIII", points, 4 + 24 * i) == (
            i + 1,
            offset,
            b"data",
            0,
            0,
            offset,
        )
    (labels,) = fields[b"LIST"]
    assert labels[:4] == b"adtl"
    assert chunks(labels[4:])[b"labl"] == [b"\1\0\0\0chorus\0", b"\2\0\0\0solo\0"]
    with wave.open(str(path)) as f:
        assert (
            f.getframerate(),
            f.getnchannels(),
            f.getsampwidth(),
            f.getnframes(),
        ) == (48000, 2, 3, 480000)
        expected = bytearray(480000 * 6)
        expected[42 * 6 : 42 * 6 + 3] = b"\xff\xff\x7f"
        expected[71 * 6 + 3 : 72 * 6] = b"\x01\x00\x80"
        expected[-6:-3] = b"\x00\x00\x10"
        assert f.readframes(480000) == expected


def test_portable_names_keep_the_original_tracks(tmp_path: Path) -> None:
    names = ["../Voice", "_voice", "CON", "é" * 180, "é" * 181, "a" * 120, "a" * 121]
    folder = tmp_path / "session"
    source = stems(*names)
    manifest = write_bwf([dict.fromkeys(names, np.zeros((48000, 2)))], folder, source)
    folder = folder.rename(tmp_path / "moved")
    assert [f.output for f in manifest.files] == names
    assert len({f.path.lower() for f in manifest.files}) == len(names)
    for t in manifest.files:
        assert Path(t.path).name == t.path and (folder / t.path).is_file()
        assert len(t.path) < 128
    with pytest.raises(FileExistsError):
        write_bwf([], folder, source)


@pytest.mark.parametrize(
    ("origin", "end", "message"),
    [
        (-1, 48000, "reference"),
        (2**64, 48000, "reference"),
        (0, 2**32 // 6, "RIFF"),
        (0, 2**32, "RIFF"),
    ],
)
def test_impossible_headers_fail_before_consuming_audio(
    tmp_path: Path, origin: int, end: int, message: str
) -> None:
    folder = tmp_path / "take"
    with pytest.raises(ValueError, match=message):
        write_bwf(
            [],
            folder,
            stems("lead", end=end),
            origin=origin,
        )
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize(
    ("failure", "message"),
    [
        ("clip", "headroom"),
        ("missing", "selected tracks"),
        ("unequal", "equal frame"),
        ("short", "Expected"),
        ("long", "exceeds"),
        ("nan", "finite"),
    ],
)
def test_bad_final_block_publishes_nothing(
    tmp_path: Path, failure: str, message: str
) -> None:
    first = np.zeros((48000, 2))
    last = {"a": first.copy(), "b": first.copy()}
    match failure:
        case "clip":
            last["b"][-1, 1] = 1.1
        case "nan":
            last["b"][-1, 1] = np.nan
        case "missing":
            del last["a"]
        case "unequal":
            last["b"] = first[:-1]
        case "short":
            last = dict.fromkeys(last, first[:-1])
        case "long":
            last = dict.fromkeys(last, np.zeros((48001, 2)))
    with pytest.raises(ValueError, match=message):
        write_bwf(
            [{"a": first, "b": first}, last],
            tmp_path / "take",
            stems("a", "b", end=96000),
        )
    assert not list(tmp_path.iterdir())
