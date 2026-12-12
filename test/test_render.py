import subprocess
import wave
from fractions import Fraction
from json import dumps
from pathlib import Path
from typing import Literal

import numpy as np
import pytest
import test_synth
from middy import messages, smf
from test_lfo_instrument import lfo_score, tempo_with_pause_and_seek
from test_sample_instrument import sample_score
from test_synth import check_audio
from ufor import performance_binding, synth_trace
from ufor.control import TempoMap
from ufor.events import EnvelfoChange, PerformanceEvent, Release, Trigger
from ufor.instrument_trace import (
    EnvelfoObservation,
    RetirementCause,
    TraceAction,
    VoiceRetirement,
    VoiceStart,
)
from ufor.samples import instrument, trace
from ufor.samples.enums import TriggerKind
from ufor.synth import SynthInstrumentScore

from enge import _native, fm, live, noise, sample_instrument, synth
from enge.interchange import render_bwf
from enge.midi import MidiPerformance, read_midi
from enge.performance import MidiConverter
from enge.presets import Patch
from enge.render import render_arrangement, render_midi, render_stems, write_flac


def decode(path: Path) -> np.ndarray:
    raw = subprocess.run(
        [
            "flac",
            "--silent",
            "--decode",
            "--stdout",
            "--force-raw-format",
            "--endian=little",
            "--sign=signed",
            str(path),
        ],
        check=True,
        capture_output=True,
    ).stdout
    return decode_pcm(raw)


def decode_pcm(raw: bytes) -> np.ndarray:
    octets = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3).astype(np.int32)
    samples = octets[:, 0] | octets[:, 1] << 8 | octets[:, 2] << 16
    samples = (samples ^ (1 << 23)) - (1 << 23)
    return samples.reshape(-1, 2).astype(np.float64) / (2**23 - 1)


@pytest.mark.parametrize("engine", ["synth", "sampler"])
def test_arrangement_renders_independent_instances_and_preroll(
    engine: Literal["synth", "sampler"], tmp_path: Path
) -> None:
    first = Trigger(
        tick=10, ordinal=0, part="main", trigger_id="a", key=69, pitch_hz=440
    )
    last = Release(tick=350, ordinal=1, part="main", trigger_id="a")
    events: list[PerformanceEvent] = [
        first.model_copy(update={"tick": 480}),
        last.model_copy(update={"tick": 16800}),
    ]
    sequence = {
        "format": "recs",
        "version": 4,
        "kind": "sequence",
        "name": "notes",
        "title": "Notes",
        "timebases": [{"name": "clock", "rate": {"numerator": 1000}}],
        "outputs": [
            {
                "name": "events",
                "stream": {
                    "family": "event",
                    "timebase": "clock",
                    "kinds": ["trigger", "release"],
                },
                "binding": {"sequence": True},
            }
        ],
        "body": {
            "timebase": "clock",
            "start": 0,
            "end": 1000,
            "events": [first.model_dump(mode="json"), last.model_dump(mode="json")],
        },
    }

    sample_data = np.column_stack([np.sin(np.arange(48000) * 0.02), np.zeros(48000)])
    loaded: list[str] = []

    def load(
        origin: str, definition: instrument.SampleInstrumentScore
    ) -> dict[str, np.ndarray]:
        assert definition.name == "triangle"
        loaded.append(origin)
        return {"asset": sample_data}

    if engine == "sampler":
        leaf = sample_score(frames=48000)
        prepared = sample_instrument.prepare(leaf, {"asset": sample_data})
        actual_leaf = sample_instrument.OfflineSampler(prepared, "native").advance(
            [*trace.prepare(leaf.body, events, seed=0).actions], 0, 24000
        )
    else:
        leaf = test_synth.score()
        actual_leaf = synth.OfflineSynth(synth.prepare(leaf), "native").advance(
            [*synth_trace.prepare(leaf.body, events, seed=0).actions], 0, 24000
        )
    leaf_document = leaf.model_dump(mode="json")
    leaf_document["timebases"].append({"name": "events", "rate": {"numerator": 24000}})
    leaf_document["inputs"][0]["stream"]["timebase"] = "events"
    audio = {"timebase": "audio", "channels": ["left", "right"]}
    binding = {"bus": "master", "start": 0, "end": 52800, "gain": 0.5}
    stream = {
        "family": "sampled",
        "quantity": "audio_amplitude",
        "unit": "full_scale",
        **audio,
    }
    outputs: list[dict[str, object]] = [
        {"name": "stereo", "binding": binding, "stream": stream}
    ]
    parts: list[dict[str, object]] = [{"name": "notes", "score": sequence}]
    for name in ("one", "two", "layer"):
        parts.append({"name": name, "score": {"path": "leaf.toml", "sha256": "a" * 64}})
    controls: list[dict[str, object]] = []
    arrangement = {
        "format": "recs",
        "version": 4,
        "kind": "arrangement",
        "name": "session",
        "title": "Session",
        "timebases": [{"name": "audio", "rate": {"numerator": 48000}}],
        "outputs": outputs,
        "body": {
            "timebase": "audio",
            "parts": parts,
            "control_clips": controls,
            "connections": [
                {
                    "source": {"part": "notes", "output": "events"},
                    "destination": {"part": n, "input": "performance"},
                }
                for n in ("one", "two", "layer")
            ],
            "tracks": [{"name": n, "stream": audio} for n in ("dry", "wet")],
            "buses": [
                {"name": "master", "stream": audio, "gain": 0.5},
                {"name": "pre", "stream": audio, "gain": 0.5},
            ],
            "routes": [
                {"source": "dry", "destination": "master", "gain": 0.25},
                {"source": "wet", "destination": "pre", "gain": 0.5},
                {"source": "pre", "destination": "master", "gain": 0.5},
            ],
            "clips": [
                {
                    "name": "a",
                    "source": {"part": "one", "output": "audio"},
                    "track": "dry",
                    "source_start": 2400,
                    "source_end": 16800,
                    "timeline_start": 0,
                    "gain": 0.5,
                },
                {
                    "name": "b",
                    "source": {"part": "two", "output": "audio"},
                    "track": "wet",
                    "source_start": 0,
                    "source_end": 24000,
                    "timeline_start": 24000,
                },
                {
                    "name": "layered",
                    "source": {"part": "layer", "output": "audio"},
                    "track": "dry",
                    "source_start": 0,
                    "source_end": 24000,
                    "timeline_start": 24000,
                    "gain": 0.25,
                },
                {
                    "name": "repeat",
                    "source": {"part": "one", "output": "audio"},
                    "track": "dry",
                    "source_start": 960,
                    "source_end": 3360,
                    "timeline_start": 45000,
                    "gain": 0.5,
                },
            ],
        },
    }

    def library() -> _native.PreparedScoreLibrary:
        return _native.PreparedScoreLibrary(
            [
                ("music", "/arrangement.toml", None, None, [], dumps(arrangement)),
                ("music", "/leaf.toml", "a" * 64, None, [], dumps(leaf_document)),
            ],
            128,
        )

    expected = np.zeros((48000, 2))
    expected[:9600] = actual_leaf[7200:16800] * (0.5 * 0.25 * 0.5 * 0.5)
    expected[19200:43200] = actual_leaf * (0.5 * 0.5 * 0.5 * 0.5 * 0.5)
    expected[19200:43200] += actual_leaf * (0.25 * 0.25 * 0.5 * 0.5)
    expected[40200:42600] += actual_leaf[960:3360] * (0.5 * 0.25 * 0.5 * 0.5)
    expected = np.rint(expected * (2**23 - 1)) / (2**23 - 1)
    prepared_library = library()
    for size in (997, 4000):
        destination = tmp_path / f"arrangement-{engine}-{size}.flac"
        report = render_arrangement(
            prepared_library,
            "music:/arrangement.toml",
            "stereo",
            destination,
            start=4800,
            block_size=size,
            load_samples=load,
        )
        assert (report.frames, report.sample_rate, report.notes) == (48000, 48000, 3)
        check_audio(destination.with_suffix(".wav"), decode(destination), expected)
    assert loaded == (["music:/leaf.toml"] * 2 if engine == "sampler" else [])

    if engine == "sampler":
        loaded.clear()
        for name, target, interpolation in [
            ("fade", {"kind": "clip", "name": "a"}, "linear"),
            ("send", {"kind": "route", "name": "wet", "destination": "pre"}, "hold"),
            ("return", {"kind": "bus", "name": "pre"}, "equal_power"),
        ]:
            parts.append(
                {"name": name, "score": gain_score(name, target, interpolation)}
            )
            controls.append(
                {
                    "name": name,
                    "source": {"part": name, "output": "control"},
                    "source_start": 1000,
                    "source_end": 41000,
                    "timeline_start": 2000,
                }
            )
        dry_binding = {"track": "dry", "gain": 0.0625, "start": 0, "end": 52800}
        wet_binding = {"bus": "pre", "gain": 0.125, "start": 0, "end": 52800}
        outputs.append({"name": "direct", "stream": stream, "binding": dry_binding})
        outputs.append({"name": "returning", "stream": stream, "binding": wet_binding})
        paths = {n: tmp_path / f"{n}.flac" for n in ("direct", "returning", "stereo")}
        # Source tick is timeline frame minus 1000. The excerpt starts mid-ramp.
        direct = np.zeros_like(expected)
        direct[:9600] = (
            actual_leaf[7200:16800] * (np.arange(3800, 13400) / 32000)[:, None]
        )
        direct[19200:43200] = actual_leaf * 0.25
        direct[40200:42600] += actual_leaf[960:3360] * 0.5
        direct *= 0.0625
        wet = np.zeros_like(expected)
        ticks = np.arange(23000, 47000)
        route = np.where(ticks < 32000, 0.25, 1)
        bus = np.sqrt(np.minimum(ticks / 32000, 1))
        wet[19200:43200] = (
            actual_leaf * np.where(ticks < 41000, route * bus, 0.25)[:, None] * 0.125
        )
        for size in (997, 4000):
            reports = render_stems(
                library(),
                "music:/arrangement.toml",
                paths,
                start=4800,
                block_size=size,
                load_samples=load,
            )
            assert all(r.frames == 48000 and r.notes == 3 for r in reports.values())
            for name, reference in (
                ("direct", direct),
                ("returning", wet),
                ("stereo", direct + wet),
            ):
                check_audio(
                    paths[name].with_suffix(".wav"),
                    decode(paths[name]),
                    reference,
                    atol=6e-8,
                )
            np.testing.assert_allclose(
                decode(paths["direct"]) + decode(paths["returning"]),
                decode(paths["stereo"]),
                atol=1.2e-7,
            )
        assert loaded == ["music:/leaf.toml"] * 2
        folder = tmp_path / "chorus"
        manifest = render_bwf(
            library(),
            "music:/arrangement.toml",
            folder,
            list(paths),
            start=4800,
            block_size=2048,
            load_samples=load,
        )
        assert loaded == ["music:/leaf.toml"] * 3
        assert manifest.time_reference == 4800
        assert manifest.end - manifest.start == 48000
        for track in manifest.files:
            with wave.open(str(folder / track.path)) as wav:
                np.testing.assert_array_equal(
                    decode_pcm(wav.readframes(48000)), decode(paths[track.output])
                )
        originals = {n: p.read_bytes() for n, p in paths.items()}
        with pytest.raises(ValueError, match="distinct"):
            render_stems(
                library(), "music:/arrangement.toml", dict.fromkeys(paths, destination)
            )
        wet_binding["end"] = 48000
        with pytest.raises(ValueError, match="explicit end"):
            render_stems(library(), "music:/arrangement.toml", paths)
        wet_binding["end"] = 52800
        wet_binding["gain"] = 100
        with pytest.raises(ValueError, match="headroom"):
            render_stems(library(), "music:/arrangement.toml", paths, load_samples=load)
        assert all(p.read_bytes() == originals[n] for n, p in paths.items())

    binding["normalize"] = "limit"
    original = destination.read_bytes()
    with pytest.raises(ValueError, match="normalization is unsupported"):
        render_arrangement(library(), "music:/arrangement.toml", "stereo", destination)
    assert destination.read_bytes() == original


def gain_score(
    name: str, target: dict[str, str], interpolation: str
) -> dict[str, object]:
    return {
        "format": "recs",
        "version": 4,
        "kind": "automation",
        "name": name,
        "title": name,
        "timebases": [{"name": "audio", "rate": {"numerator": 48000}}],
        "outputs": [
            {
                "name": "control",
                "binding": {"control": True},
                "stream": {
                    "family": "control",
                    "timebase": "audio",
                    "quantity": "gain",
                    "scope": "part",
                    "unit": "ratio",
                },
            }
        ],
        "body": {
            "quantity": "gain",
            "scope": "part",
            "unit": "ratio",
            "target": target,
            "default": 0,
            "curves": [
                {
                    "name": "level",
                    "unit": "ratio",
                    "at": 0,
                    "initial": 0.25 if interpolation == "hold" else 0,
                    "interpolation": interpolation,
                    "segments": [{"duration": 32000, "to": 1}],
                }
            ],
        },
    }


@pytest.mark.parametrize("engine", ["synth", "fm", "noise"])
def test_native_synth_family_trace_matches_layers_and_release_mapping(
    engine: Literal["synth", "fm", "noise"],
) -> None:
    score, _ = Patch(engine=engine).prepare_score(48000)
    assert not isinstance(score, instrument.SampleInstrumentScore)
    voice = score.body.voices[0]
    layer_mapping = voice.mapping.model_copy(
        update={"lowest_key": 60, "highest_key": 60, "minimum_velocity": 0.5}
    )
    voices = [
        voice.model_copy(update={"name": "z-wide"}),
        voice.model_copy(update={"name": "a-layer", "mapping": layer_mapping}),
        voice.model_copy(
            update={
                "name": "tail",
                "mapping": layer_mapping,
                "trigger": TriggerKind.logical_release,
                "frequency_offset_hz": 0.0 if engine == "noise" else -12.5,
            }
        ),
    ]
    definition = score.body.model_copy(update={"voices": voices})
    events: list[PerformanceEvent] = [
        Trigger(
            tick=0,
            ordinal=0,
            part="main",
            trigger_id="quiet",
            key=60,
            velocity=0.49,
            pitch_hz=220,
        ),
        Trigger(
            tick=1,
            ordinal=0,
            part="main",
            trigger_id="layered",
            key=60,
            velocity=0.5,
            pitch_hz=220,
        ),
        Release(tick=2, ordinal=0, part="main", trigger_id="layered"),
    ]
    seed = 2**64 - 1
    native = synth.prepare_trace(definition, events, seed=seed)
    assert native == synth_trace.prepare(definition, events, seed=seed)
    starts = [a for a in native.actions if isinstance(a, synth_trace.VoiceStart)]
    assert starts[0].envelfo_key == 0x2303A83161E3DDB5
    assert starts[0].noise_key == (8322409229319871196 if engine == "noise" else None)
    assert [(a.tick, a.template, a.pitch_hz) for a in starts] == [
        (0, "z-wide", 220),
        (1, "z-wide", 220),
        (1, "a-layer", 220),
        (2, "tail", 220 if engine == "noise" else 207.5),
    ]


@pytest.mark.parametrize(
    "limit,message",
    [
        (3, "generator preparation records"),
        (5, "synth voice template records"),
        (7, "generator preparation records"),
    ],
)
def test_native_trace_counts_controls_and_voices_in_preparation_budget(
    limit: int, message: str
) -> None:
    score, _ = Patch(engine="synth").prepare_score(48000)
    assert not isinstance(score, instrument.SampleInstrumentScore)
    with pytest.raises(ValueError, match=message):
        synth.prepare_trace(score.body, [], seed=0, max_records=limit)


def test_native_trace_orders_quantized_commands_and_cancels_pending_seek() -> None:
    score, _ = Patch(engine="synth").prepare_score(48000)
    assert not isinstance(score, instrument.SampleInstrumentScore)
    clock = TempoMap.model_validate(
        {
            "points": [
                {"at_seconds": "0", "beat": "0", "bpm": "120"},
                {"at_seconds": "1/4", "beat": "1/2", "bpm": "60"},
                {"at_seconds": "1", "beat": "8", "bpm": "60"},
            ]
        }
    )
    queued = EnvelfoChange(
        tick=12000,
        ordinal=0,
        part="main",
        trigger_id="note",
        name="swell",
        action="pause",
        quantize_beats=Fraction(1),
    )
    events: list[PerformanceEvent] = [
        queued.model_copy(
            update={
                "tick": 36000,
                "ordinal": 4,
                "action": "resume",
                "quantize_beats": None,
            }
        ),
        queued,
        queued.model_copy(update={"tick": 6000, "action": "reverse"}),
        queued.model_copy(update={"tick": 9000, "quantize_beats": Fraction(4)}),
    ]
    native = synth.prepare_trace(
        score.body, events, seed=0, tempo_map=clock, sample_rate=48000
    )
    assert native == synth_trace.prepare(
        score.body,
        events,
        seed=0,
        tempo_map=clock,
        sample_rate=48000,
    )
    assert [
        (a.tick, a.ordinal, a.action)
        for a in native.actions
        if isinstance(a, EnvelfoObservation)
    ] == [(36000, 4, "resume"), (36000, 5, "reverse"), (36000, 6, "pause")]


def test_mixed_engine_render_preserves_notes_tails_and_block_boundaries(
    tmp_path: Path,
    backend: Literal["numpy", "native"],
) -> None:
    engines: list[Literal["fm", "synth", "sample", "noise"]] = [
        "fm",
        "synth",
        "sample",
        "noise",
    ]
    patches = {
        f"channel-{c}": Patch(engine=e, pan=(c - 1.5) / 3).prepare_score(48000)
        for c, e in enumerate(engines)
    }
    converters = []
    for c, (part, (score, _)) in enumerate(patches.items(), start=1):
        binding = performance_binding.PerformanceBindingScore.model_validate(
            {
                "name": part,
                "title": part,
                "body": {
                    "instrument": {"selector": f"test:{part}"},
                    "midi": [
                        {
                            "channels": [c],
                            "part": part,
                            "repeated_key_release": "oldest",
                            "controllers": [{"number": 11, "control": "expression"}],
                        }
                    ],
                },
            }
        )
        converters.append(MidiConverter(source=part, binding=binding, instrument=score))
    path = tmp_path / "mixed.mid"
    writer = smf.Writer(path, header=smf.Header(format=0, tracks=1, division=480))
    for c in range(4):
        writer.write(
            smf.Event(
                track=0,
                tick=c * 24,
                record=messages.NoteOn(channel=c + 1, note=60 + c * 4, velocity=102),
            )
        )
    for c in range(1, 5):
        writer.write(
            smf.Event(
                track=0,
                tick=360,
                record=messages.ControlChange(channel=c, controller=11, value=102),
            )
        )
    for c in range(4):
        writer.write(
            smf.Event(
                track=0,
                tick=800,
                record=messages.NoteOff(channel=c + 1, note=60 + c * 4, velocity=0),
            )
        )
    writer.write(smf.Event(track=0, tick=960, record=smf.Meta(kind=0x2F, data=b"")))
    writer.finish()
    performance = read_midi(path, converters=converters)
    full = tmp_path / "full.flac"
    partitioned = tmp_path / "partitioned.flac"
    report = render_midi(performance, patches, full, block_size=60000, backend=backend)
    other = render_midi(
        performance, patches, partitioned, block_size=997, backend=backend
    )
    actual, expected = decode(partitioned), decode(full)
    check_audio(tmp_path / "mixed-engines.wav", actual, expected)
    assert report.frames == other.frames == 60001
    assert report.notes == 4
    assert report.peak == pytest.approx(other.peak)
    assert 0 < report.peak < 1
    assert np.all(actual[44000:] == 0)


@pytest.mark.parametrize("windowed", [False, True])
def test_midi_sampler_starts_on_grid_after_exact_tempo_change(
    tmp_path: Path, backend: Literal["numpy", "native"], windowed: bool
) -> None:
    raw = sample_score(frames=16).model_dump(mode="json")
    raw["body"]["slots"][0].update(
        onset_grid={"period_beats": "2"}, playback={"mode": "one_shot"}
    )
    score = instrument.SampleInstrumentScore.model_validate(raw)
    binding = performance_binding.PerformanceBindingScore.model_validate(
        {
            "name": "main",
            "title": "Main",
            "body": {
                "instrument": {"selector": "test:main"},
                "midi": [
                    {"channels": [1], "part": "main", "repeated_key_release": "oldest"}
                ],
            },
        }
    )
    path = tmp_path / "grid.mid"
    writer = smf.Writer(path, header=smf.Header(format=0, tracks=1, division=7))
    for tick, record in [
        (0, smf.Meta(kind=0x51, data=(500009).to_bytes(3, "big"))),
        (7, smf.Meta(kind=0x51, data=(750013).to_bytes(3, "big"))),
        (8, messages.NoteOn(channel=1, note=69, velocity=127)),
        (16, messages.NoteOff(channel=1, note=69, velocity=0)),
        (16, smf.Meta(kind=0x2F, data=b"")),
    ]:
        writer.write(smf.Event(track=0, tick=tick, record=record))
    writer.finish()
    converter = MidiConverter(source="main", binding=binding, instrument=score)
    performance = read_midi(path, converters=[converter])
    if windowed:
        first = performance.parts["main"][0]
        performance = MidiPerformance(
            sample_rate=performance.sample_rate,
            frames=first.tick + 1,
            parts={"main": [first]},
            tempo_map=performance.tempo_map,
        )
    output = tmp_path / "grid.flac"
    report = render_midi(
        performance,
        {"main": (score, {"asset": np.tile([0.2, 0.1], (16, 1))})},
        output,
        block_size=997,
        backend=backend,
    )
    assert report.frames == (72003 if windowed else 82288)
    expected = np.zeros((report.frames, 2))
    # Beat two is at 60,001.056 frames. Both backends start on the next frame.
    expected[60002:60018] = np.rint(np.array([0.2, 0.15]) * (2**23 - 1)) / (2**23 - 1)
    check_audio(tmp_path / "grid.wav", decode(output), expected)


def test_midi_beat_clock_and_extended_release(
    tmp_path: Path, backend: Literal["numpy", "native"]
) -> None:
    raw = lfo_score("synth").model_dump(mode="json")
    voice = raw["body"]["voices"][0]
    voice["envelfos"]["envelfo"] = {"kind": "lfo", "clock": "beats", "rate": "1"}
    voice["envelope"]["release"][0]["duration"] = "1/2 s"
    score = SynthInstrumentScore.model_validate(raw)
    performance = MidiPerformance(
        sample_rate=48000,
        frames=24001,
        tempo_map=tempo_with_pause_and_seek(),
        parts={
            "main": [
                Trigger(
                    tick=0,
                    ordinal=0,
                    part="main",
                    trigger_id="note",
                    pitch_hz=0.1,
                    key=69,
                ),
                Release(tick=24000, ordinal=1, part="main", trigger_id="note"),
            ]
        },
    )
    path = tmp_path / "tail.flac"
    instruments = {"main": (score, {})}
    with pytest.raises(ValueError, match="active voices"):
        render_midi(performance, instruments, path, backend=backend)
    report = render_midi(
        performance, instruments, path, backend=backend, tail_frames=24000
    )
    assert report.frames == 48001
    expected = synth.OfflineSynth(
        synth.prepare(score), tempo_map=performance.tempo_map
    ).advance(
        synth_trace.prepare(score.body, performance.parts["main"], seed=0).actions,
        0,
        report.frames,
    )
    check_audio(
        tmp_path / "tail.wav",
        decode(path),
        np.rint(expected * (2**23 - 1)) / (2**23 - 1),
    )


@pytest.mark.parametrize("filename", ["audio.flac", "output with spaces/café.flac"])
def test_flac_round_trips_pcm_and_preserves_destination_on_overload(
    tmp_path: Path,
    filename: str,
) -> None:
    t = np.arange(48000) / 48000
    samples = np.column_stack(
        [0.2 * np.sin(2 * np.pi * 440 * t), 0.3 * np.sin(2 * np.pi * 660 * t)]
    )
    path = tmp_path / filename
    assert write_flac([samples], path) == pytest.approx(0.3)
    expected = np.rint(samples * (2**23 - 1)) / (2**23 - 1)
    check_audio(tmp_path / "pcm.wav", decode(path), expected)
    original = path.read_bytes()
    with pytest.raises(ValueError, match="headroom"):
        write_flac([samples, np.full((48000, 2), 1.1)], path)
    assert path.read_bytes() == original


@pytest.mark.parametrize("engine", ["fm", "synth", "sample", "noise"])
def test_preset_velocity_scales_audio_and_survives_snapshot_restore(
    tmp_path: Path,
    backend: Literal["numpy", "native"],
    engine: Literal["fm", "synth", "sample", "noise"],
) -> None:
    score, assets = Patch(engine=engine).prepare_score(48000)
    split, stop = 2401, 7300

    def render(velocity: float) -> np.ndarray:
        events: list[PerformanceEvent] = [
            Trigger(
                tick=0,
                ordinal=0,
                part="main",
                trigger_id="note",
                key=69,
                pitch_hz=440,
                velocity=velocity,
            ),
            Release(tick=3600, ordinal=1, part="main", trigger_id="note"),
        ]
        actions: list[TraceAction]
        if isinstance(score, instrument.SampleInstrumentScore):
            renderer = sample_instrument.OfflineSampler(
                sample_instrument.prepare(score, assets), backend
            )
            actions = list(trace.prepare(score.body, events, seed=0).actions)
        else:
            actions = list(synth_trace.prepare(score.body, events, seed=0).actions)
            if engine == "fm":
                renderer = fm.OfflineFM(fm.prepare(score), backend)
            elif engine == "noise":
                renderer = noise.OfflineNoise(noise.prepare(score), backend)
            else:
                renderer = synth.OfflineSynth(synth.prepare(score), backend)
        voice = next(a for a in actions if isinstance(a, VoiceStart))
        actions.append(
            VoiceRetirement(
                tick=stop,
                ordinal=0,
                voice_id=voice.voice_id,
                action="stop",
                cause=RetirementCause.transport_stop,
            )
        )
        early = [a for a in actions if a.tick < split]
        remaining = [a for a in actions if a.tick >= split]
        first = renderer.advance(early, 0, split)
        snapshot = renderer.snapshot()
        assert any(c.velocity == velocity for c in snapshot.contexts)
        second = renderer.advance(remaining, split, 48000)
        renderer.restore(type(snapshot).model_validate_json(snapshot.model_dump_json()))
        repeated = renderer.advance(remaining, split, 48000)
        np.testing.assert_array_equal(repeated, second)
        output = np.concatenate([first, second])
        if backend != "numpy":
            return output
        if isinstance(renderer, fm.OfflineFM):
            source = fm.PersistentFM(renderer.definition)
        elif isinstance(renderer, noise.OfflineNoise):
            source = noise.PersistentNoise(renderer.definition)
        elif isinstance(renderer, sample_instrument.OfflineSampler):
            source = sample_instrument.PersistentSampler(renderer.definition)
        else:
            source = synth.PersistentSynth(renderer.definition)
        native = live.NativeLiveEngine({"voice": source}, 48000)
        actual = np.empty_like(output)
        native.advance_into(
            {"voice": early},
            [],
            0,
            split,
            actual[:split],
        )
        saved = native.snapshot()
        native.advance_into({"voice": remaining}, [], split, 48000, actual[split:])
        check_audio(tmp_path / f"{engine}-{velocity}-native.wav", actual, output)
        native.restore(saved)
        replay_end = stop + 997
        replay = np.empty_like(actual[split:replay_end])
        for start in range(split, replay_end, 997):
            end = min(start + 997, replay_end)
            native.advance_into(
                {"voice": [a for a in remaining if start <= a.tick < end]},
                [],
                start,
                end,
                replay[start - split : end - split],
            )
        np.testing.assert_array_equal(replay, actual[split:replay_end])
        return output

    loud = render(1.0)
    quiet = render(0.25)
    assert np.max(np.abs(loud)) > 0.01
    check_audio(tmp_path / f"{engine}-velocity.wav", quiet, loud * 0.25)


@pytest.mark.parametrize("engine", ["fm", "synth", "noise"])
@pytest.mark.parametrize("binding", ["velocity", "key"])
def test_persistent_event_bindings_keep_reused_trigger_tails_separate(
    tmp_path: Path, engine: Literal["fm", "synth", "noise"], binding: str
) -> None:
    score, _ = Patch(engine=engine).prepare_score(48000)
    assert not isinstance(score, instrument.SampleInstrumentScore)
    if binding == "key":
        raw = score.model_dump(mode="json")
        voice = raw["body"]["voices"][0]
        voice["bindings"][0]["kind"] = "key"
        next(s for s in voice["modulation"]["sources"] if s["name"] == "velocity")[
            "maximum"
        ] = 127
        route = next(
            r for r in voice["modulation"]["routes"] if r["name"] == "velocity"
        )
        route["points"][-1]["input"] = 127
        score = type(score).model_validate(raw)
    if engine == "fm":
        definition = fm.prepare(score)
        reference = fm.OfflineFM(definition)
        renderer = fm.PersistentFM(definition)
    elif engine == "noise":
        definition = noise.prepare(score)
        reference = noise.OfflineNoise(definition)
        renderer = noise.PersistentNoise(definition)
    else:
        definition = synth.prepare(score)
        reference = synth.OfflineSynth(definition)
        renderer = synth.PersistentSynth(definition)
    events: list[PerformanceEvent] = [
        Trigger(
            tick=t,
            ordinal=0,
            part="main",
            trigger_id="note",
            key=int(v * 128) if binding == "key" else 69,
            pitch_hz=440,
            velocity=v,
        )
        for t, v in [(0, 0.25), (6001, 0.75), (24000, 0)]
    ]
    events.extend(
        Release(tick=t, ordinal=0, part="main", trigger_id="note")
        for t in (6000, 18000, 30000)
    )
    actions = list(synth_trace.prepare(score.body, events, seed=0).actions)
    expected = reference.advance(actions, 0, 48000)
    first = renderer.advance([a for a in actions if a.tick < 7001], 0, 7001)
    saved = renderer.snapshot()
    if binding == "velocity":
        assert sorted(saved.trigger_velocities.values()) == [0.25, 0.75]
    later = [a for a in actions if a.tick >= 7001]
    tail = renderer.advance(later, 7001, 48000)
    assert not renderer.snapshot().trigger_velocities
    check_audio(
        tmp_path / f"{engine}-velocity-tails.wav",
        np.concatenate([first, tail]),
        expected,
    )
    renderer.restore(saved)
    pieces = []
    for start in range(7001, 48000, 997):
        end = min(start + 997, 48000)
        pieces.append(
            renderer.advance([a for a in later if start <= a.tick < end], start, end)
        )
    np.testing.assert_array_equal(np.concatenate(pieces), tail)
    if binding == "key":
        native = live.NativeLiveEngine({"voice": type(renderer)(definition)}, 48000)
        actual = np.empty_like(expected)
        native.advance_into({"voice": actions}, [], 0, 48000, actual)
        check_audio(tmp_path / f"{engine}-key-callback.wav", actual, expected)


def test_render_rejects_incompatible_prepared_rate_before_replacing_output(
    tmp_path: Path,
) -> None:
    path = tmp_path / "existing.flac"
    path.write_bytes(b"existing")
    performance = MidiPerformance(sample_rate=44100, frames=44100, parts={"main": []})
    with pytest.raises(ValueError, match="performance rate"):
        render_midi(
            performance, {"main": Patch(engine="synth").prepare_score(48000)}, path
        )
    assert path.read_bytes() == b"existing"
