from collections.abc import Iterable
from json import dumps
from pathlib import Path
from typing import Literal

import numpy as np
import pytest
from test_effects import graph_input
from test_render import decode, gain_score
from test_sample_instrument import sample_score
from test_synth import check_audio, score
from ufor import audio_effects
from ufor.codec import parse_score
from ufor.events import Release, Trigger

from enge import _native, effects, render
from enge.render import StemManifest, render_arrangement, render_stems


def test_processed_chorus_matches_full_mix_and_selective_exports(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    song = session()
    paths = {o["name"]: tmp_path / (o["name"] + ".flac") for o in song["outputs"]}
    manifest = tmp_path / "stems.json"
    music = library(song)
    encode = render._write_flacs

    def check_sum(
        blocks: Iterable[dict[str, np.ndarray]],
        destinations: dict[str, Path],
        rate: int,
    ) -> dict[str, float]:
        batches = list(blocks)
        check_audio(
            tmp_path / "float-sum.wav",
            np.concatenate([b["bass-print"] + b["echo-print"] for b in batches]),
            np.concatenate([b["mix"] for b in batches]),
        )
        return encode(batches, destinations, rate)

    with monkeypatch.context() as context:
        context.setattr(render, "_write_flacs", check_sum)
        render_stems(
            music, "music:/song.toml", paths, block_size=1793, manifest=manifest
        )
    full = {n: decode(p) for n, p in paths.items()}
    metadata = StemManifest.model_validate_json(manifest.read_text())
    assert metadata.summing_set == ["bass-print", "echo-print"]
    assert {f.output: f.role for f in metadata.files} == {
        "dry": "dry",
        "bass": "processed",
        "echo": "return",
        "bass-print": "route",
        "echo-print": "route",
        "mix": "pre_master",
        "master": "mastered",
    }
    assert all(
        f.frames == 144000
        and f.channels == ["left", "right"]
        and f.start == 0
        and f.path == paths[f.output].name
        for f in metadata.files
    )
    check_audio(
        tmp_path / "sum.wav",
        full["bass-print"] + full["echo-print"],
        full["mix"],
        atol=2**-22,
    )
    assert not np.array_equal(full["master"], full["mix"])
    assert np.max(np.abs(full["echo"][48000:52000])) > 0.001
    chorus = render_stems(
        music,
        "music:/song.toml",
        paths,
        cue="chorus",
        block_size=113,
        manifest=manifest,
    )
    assert all(r.frames == 48000 for r in chorus.values())
    for name, path in paths.items():
        check_audio(tmp_path / f"{name}.wav", decode(path), full[name][48000:96000])
    for block in (191, 4000):
        render_arrangement(
            music,
            "music:/song.toml",
            "bass",
            paths["bass"],
            cue="chorus",
            block_size=block,
        )
        check_audio(
            tmp_path / "solo.wav", decode(paths["bass"]), full["bass"][48000:96000]
        )
    # The kick feeds only the detector. Removing it must change the bass.
    song["body"]["clips"][1]["gain"] = 0
    render_arrangement(
        library(song), "music:/song.toml", "bass", paths["bass"], cue="chorus"
    )
    assert np.max(np.abs(decode(paths["bass"]) - full["bass"][48000:96000])) > 0.001


def test_ring_out_releases_notes_without_the_next_attack(tmp_path: Path) -> None:
    song = session()
    paths = {n: tmp_path / f"{n}.flac" for n in ("dry", "mix", "echo")}
    manifest = tmp_path / "stems.json"
    render_stems(
        library(song),
        "music:/song.toml",
        paths,
        cue="chorus",
        tail_frames=48000,
        manifest=manifest,
    )
    metadata = StemManifest.model_validate_json(manifest.read_text())
    assert (
        metadata.start,
        metadata.musical_end,
        metadata.end,
        metadata.tail_frames,
    ) == (48000, 96000, 144000, 48000)
    assert not metadata.summing_set
    assert all(f.frames == 96000 for f in metadata.files)
    before = {n: decode(p) for n, p in paths.items()}
    assert np.any(before["echo"][48000:])
    assert not np.any(before["dry"][-24000:])
    song["body"]["parts"][0]["score"]["body"]["events"].pop()
    render_stems(
        library(song),
        "music:/song.toml",
        paths,
        cue="chorus",
        tail_frames=48000,
        block_size=431,
    )
    for name, path in paths.items():
        check_audio(tmp_path / f"{name}-tail.wav", decode(path), before[name])


def test_lookahead_hears_the_next_attack_only_in_exact_excerpts(tmp_path: Path) -> None:
    song = session()
    body = song["body"]
    # Give the first note a quiet sustain, then drive a limiter at the cut.
    body["parts"][0]["score"]["body"]["events"][2]["velocity"] = 0.01
    body["tracks"][1]["effects"]["processors"][0]["ceiling_db"] = -30
    song["outputs"].append(
        {
            "name": "key",
            "stream": song["outputs"][0]["stream"],
            "binding": {"track": "kick"},
        }
    )
    music = library(song)
    path = tmp_path / "key.flac"
    render_arrangement(music, "music:/song.toml", "key", path)
    reference = decode(path)[48000:96000]
    render_arrangement(
        music, "music:/song.toml", "key", path, cue="chorus", block_size=127
    )
    check_audio(tmp_path / "lookahead.wav", decode(path), reference)
    render_arrangement(
        music, "music:/song.toml", "key", path, cue="chorus", tail_frames=48000
    )
    ring_out = decode(path)
    assert np.any(reference[-240:] != ring_out[47760:48000])
    assert np.array_equal(reference[:-240], ring_out[:47760])


@pytest.mark.parametrize("backend", ["native", "numpy"])
def test_sampler_dry_tap_excludes_returns_and_automation_uses_audible_time(
    tmp_path: Path,
    backend: Literal["native", "numpy"],
) -> None:
    song = session()
    leaf = sample_score(frames=48000).model_dump(mode="json")
    slot = leaf["body"]["slots"][0]
    slot.update(direct_gain=0.5, sends=[{"bus": "copy", "gain": 0.5}])
    leaf["body"]["effect_buses"] = [
        {
            "name": "copy",
            "input_channels": ["left", "right"],
            "graph": effects.serial_graph(
                audio_effects.AttachmentScope.instrument,
                graph_input(),
                [audio_effects.Gain(name="unity")],
                256,
                leaf["name"],
            ).model_dump(mode="json"),
            "returns": [
                {"input": n, "output": n, "gain": 1} for n in ("left", "right")
            ],
        }
    ]
    body = song["body"]
    body["parts"][1]["score"] = leaf
    body["clips"][1]["gain"] = 0
    audio = np.full((48000, 2), 0.125)
    paths = {n: tmp_path / f"{n}.flac" for n in ("dry", "bass", "echo")}
    render_stems(
        library(song),
        "music:/song.toml",
        paths,
        backend=backend,
        load_samples=lambda *_: {"asset": audio},
    )
    dry = decode(paths["dry"])
    assert np.max(dry) > 0
    t = np.arange(len(dry))
    progress = np.clip((t - 39000) / 20000, 0, 1)
    active = (39000 <= t) & (t < 65000)
    gain = np.where(active, 10 ** ((-6 + 6 * progress) / 20), 1)
    expected = 2 * dry * gain[:, None]
    expected[:, 0] *= 1 - np.where(active, progress, 0)
    check_audio(tmp_path / "balance.wav", decode(paths["bass"]), expected, atol=3e-7)
    send = np.where(active, 1 - 0.5 * progress, 1)
    echo = np.zeros_like(expected)
    echo[6000:] = (expected * send[:, None])[:-6000]
    check_audio(tmp_path / "send.wav", decode(paths["echo"]), echo, atol=3e-7)


def test_shared_delay_keeps_repeats_after_both_sends_close(tmp_path: Path) -> None:
    song = session()
    body = song["body"]
    # Repeat the same source on two overlapping placements through one insert.
    body["clips"].append(
        body["clips"][0]
        | {"name": "layer", "timeline_start": 1000, "source_end": 143000}
    )
    body["routes"].append({"source": "kick", "destination": "echo", "gain": 0.25})
    body["routes"][1]["gain"] = 0
    send = body["parts"][-1]["score"]
    send["body"]["curves"][0].update(
        interpolation="hold", initial=1, segments=[{"duration": 9000, "to": 0}]
    )
    body["clips"][1]["source_end"] = 48000
    song["outputs"].append(
        {
            "name": "kick",
            "stream": song["outputs"][0]["stream"],
            "binding": {"track": "kick", "end": 144000},
        }
    )
    paths = {n: tmp_path / f"{n}.flac" for n in ("bass", "kick", "echo")}
    render_stems(library(song), "music:/song.toml", paths, end=144000)
    expected = np.zeros((144000, 2))
    expected[6000:54000] = (
        decode(paths["bass"])[:48000] + 0.25 * decode(paths["kick"])[:48000]
    )
    assert np.any(expected[48000:54000])
    check_audio(tmp_path / "shared.wav", decode(paths["echo"]), expected, atol=2**-22)


def test_bad_parameter_range_is_rejected_before_render(tmp_path: Path) -> None:
    song = session()
    automation = song["body"]["parts"][3]["score"]
    automation["outputs"][0]["stream"]["unit"] = "ratio"
    automation["body"]["unit"] = "ratio"
    automation["body"]["target"]["parameter"] = "mix"
    automation["body"]["curves"][0].update(
        unit="ratio", initial=0, segments=[{"duration": 2000, "to": 2}]
    )
    with pytest.raises(ValueError, match="mix must be"):
        render_arrangement(
            library(song), "music:/song.toml", "master", tmp_path / "mix.flac"
        )
    assert not list(tmp_path.iterdir())


def test_bad_routing_and_cue_leave_no_files(tmp_path: Path) -> None:
    song = session()
    path = tmp_path / "master.flac"
    with pytest.raises(ValueError, match="Unknown arrangement cue"):
        render_arrangement(
            library(song), "music:/song.toml", "master", path, cue="missing"
        )
    with pytest.raises(ValueError, match="either a cue"):
        render_arrangement(
            library(song), "music:/song.toml", "master", path, cue="chorus", end=96000
        )
    key = song["body"]["tracks"][0]["effects"]["inputs"][1]["source"]
    for name, reason in [("missing", "unknown source"), ("master", "cycle")]:
        key["instrument"] = name
        with pytest.raises(ValueError, match=reason):
            render_arrangement(library(song), "music:/song.toml", "master", path)
    assert not list(tmp_path.iterdir())


def library(song: dict) -> _native.PreparedScoreLibrary:
    parse_score(dumps(song), format="json")
    return _native.PreparedScoreLibrary(
        [("music", "/song.toml", None, None, [], dumps(song))], 128
    )


def session() -> dict:
    clock = [{"name": "audio", "rate": {"numerator": 48000}}]
    stream = {
        "family": "sampled",
        "timebase": "audio",
        "quantity": "audio_amplitude",
        "unit": "full_scale",
        "channels": ["left", "right"],
    }
    events = [
        Trigger(
            tick=40000, ordinal=0, part="main", trigger_id="a", key=69, pitch_hz=440
        ),
        Release(tick=60000, ordinal=1, part="main", trigger_id="a"),
        Trigger(
            tick=90000, ordinal=2, part="main", trigger_id="b", key=69, pitch_hz=440
        ),
        Trigger(
            tick=96000, ordinal=3, part="main", trigger_id="next", key=72, pitch_hz=880
        ),
    ]
    sequence = {
        "format": "recs",
        "version": 4,
        "kind": "sequence",
        "name": "notes",
        "title": "Notes",
        "timebases": clock,
        "outputs": [
            {
                "name": "events",
                "binding": {"sequence": True},
                "stream": {
                    "family": "event",
                    "timebase": "audio",
                    "kinds": ["trigger", "release"],
                },
            }
        ],
        "body": {
            "timebase": "audio",
            "start": 0,
            "end": 144000,
            "events": [e.model_dump(mode="json") for e in events],
        },
    }

    def graph(name: str, processor: audio_effects.Processor) -> dict:
        master = name == "master"
        return effects.serial_graph(
            audio_effects.AttachmentScope.master
            if master
            else audio_effects.AttachmentScope.instrument,
            graph_input(),
            [processor],
            257,
            None if master else name,
        ).model_dump(mode="json")

    duck = audio_effects.EffectGraph(
        scope=audio_effects.AttachmentScope.instrument,
        owner="bass",
        maximum_block_frames=257,
        inputs=[
            graph_input(),
            graph_input(
                "key",
                audio_effects.InstrumentStream(instrument="kick", tap="post_effect"),
            ),
        ],
        processors=[
            audio_effects.Compressor(name="duck", threshold_db=-35, ratio=4),
            audio_effects.Gain(name="trim"),
        ],
        connections=[
            audio_effects.Connection(
                processor="duck",
                port=port,
                source=audio_effects.InputSource(input=name),
            )
            for port, name in [("input", "main"), ("detector", "key")]
        ]
        + [
            audio_effects.Connection(
                processor="trim",
                port="input",
                source=audio_effects.ProcessorSource(processor="duck"),
            )
        ],
        output=audio_effects.ProcessorSource(processor="trim"),
    )
    parts = [
        {"name": "notes", "score": sequence},
        {"name": "tone", "score": score().model_dump(mode="json")},
    ]
    controls = []
    for name, quantity, unit, target, initial, to in [
        ("move", "pan", "normalized", {"kind": "pan", "name": "bass"}, 0, 1),
        (
            "fade",
            "effect",
            "db",
            {
                "kind": "effect",
                "name": "bass",
                "processor": "trim",
                "parameter": "gain_db",
            },
            -6,
            0,
        ),
        (
            "send",
            "gain",
            "ratio",
            {"kind": "route", "name": "bass", "destination": "echo"},
            1,
            0.5,
        ),
    ]:
        control = gain_score(name, target, "linear")
        control["outputs"][0]["stream"].update(quantity=quantity, unit=unit)
        control["body"].update(quantity=quantity, unit=unit)
        control["body"]["curves"][0].update(
            unit=unit, initial=initial, segments=[{"duration": 20000, "to": to}]
        )
        parts.append({"name": name, "score": control})
        controls.append(
            {
                "name": name,
                "source": {"part": name, "output": "control"},
                "timeline_start": 39000,
                "source_start": 0,
                "source_end": 26000,
            }
        )
    bindings = {
        "dry": {"track": "bass", "tap": "pre_effect"},
        "bass": {"track": "bass"},
        "echo": {"bus": "echo"},
        "bass-print": {"bus": "master", "route": "bass-out"},
        "echo-print": {"bus": "master", "route": "echo-out"},
        "mix": {"bus": "master", "tap": "pre_effect"},
        "master": {"bus": "master"},
    }
    return {
        "format": "recs",
        "version": 4,
        "kind": "arrangement",
        "name": "song",
        "title": "Song",
        "timebases": clock,
        "outputs": [
            {"name": n, "stream": stream, "binding": b} for n, b in bindings.items()
        ],
        "body": {
            "timebase": "audio",
            "parts": parts,
            "connections": [
                {
                    "source": {"part": "notes", "output": "events"},
                    "destination": {"part": "tone", "input": "performance"},
                }
            ],
            "tracks": [
                {
                    "name": "bass",
                    "stream": stream,
                    "effects": duck.model_dump(mode="json"),
                },
                {
                    "name": "kick",
                    "stream": stream,
                    "effects": graph("kick", audio_effects.Limiter(name="look")),
                },
            ],
            "clips": [
                {
                    "name": n,
                    "track": n,
                    "source": {"part": "tone", "output": "audio"},
                    "source_start": 0,
                    "source_end": 144000,
                    "timeline_start": 0,
                    "gain": 0.2,
                }
                for n in ("bass", "kick")
            ],
            "buses": [
                {
                    "name": "master",
                    "stream": stream,
                    "effects": graph(
                        "master", audio_effects.Waveshaper(name="drive", drive=2)
                    ),
                },
                {
                    "name": "echo",
                    "stream": stream,
                    "is_return": True,
                    "effects": graph(
                        "echo",
                        audio_effects.TapDelay(
                            name="repeat",
                            delay_seconds=0.125,
                            maximum_delay_seconds=0.25,
                        ),
                    ),
                },
            ],
            "routes": [
                {
                    "name": "bass-out",
                    "source": "bass",
                    "destination": "master",
                    "gain": 0.5,
                },
                {"source": "bass", "destination": "echo"},
                {"name": "echo-out", "source": "echo", "destination": "master"},
            ],
            "master": "master",
            "cues": [{"name": "chorus", "start": 48000, "end": 96000}],
            "control_clips": controls,
        },
    }
