"""Stream prepared performances and arrangements to offline FLAC."""

import subprocess
import sys
import wave
from collections.abc import Callable, Iterable
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import Literal

import numpy as np
from pydantic import BaseModel
from reccy.runtime.files import atomic_output
from ufor import synth_trace
from ufor.codec import parse_score
from ufor.events import PerformanceEvent, Trigger
from ufor.instrument_trace import TraceAction
from ufor.library import Library
from ufor.samples import instrument, trace
from ufor.synth import (
    FMVoice,
    NoiseVoice,
    SynthInstrumentScore,
    YamahaVoiceTemplate,
)
from ufor.time import Rate, TickRange

from . import _native, fm, noise, sample_instrument, synth, yamaha_instrument
from .midi import MidiPerformance
from .score_library import prepare_library


class RenderReport(BaseModel, frozen=True):
    frames: int
    sample_rate: int
    notes: int
    peak: float
    elapsed_seconds: float


class _ArrangementPart(BaseModel, frozen=True):
    origin: str
    score: str
    input: str
    input_rate: Rate
    window: TickRange
    events: list[PerformanceEvent]


class _ArrangementClip(BaseModel, frozen=True):
    part: str
    track: str
    source_start: int
    start: int
    end: int
    gain: float


class _BusRoute(BaseModel, frozen=True):
    source: str
    gain: float


class _ArrangementBus(BaseModel, frozen=True):
    name: str
    gain: float
    routes: list[_BusRoute]


class _ArrangementRender(BaseModel, frozen=True):
    sample_rate: int
    channels: list[str]
    start: int
    end: int
    output: str
    gain: float
    instances: dict[str, _ArrangementPart]
    clips: list[_ArrangementClip]
    buses: list[_ArrangementBus]


def render_arrangement(
    library: Library | Path | _native.PreparedScoreLibrary,
    selector: str,
    output: str,
    destination: Path,
    *,
    start: int = 0,
    end: int | None = None,
    block_size: int = 4096,
    backend: Literal["numpy", "native"] = "native",
    load_samples: Callable[
        [str, instrument.SampleInstrumentScore], dict[str, np.ndarray]
    ]
    | None = None,
) -> RenderReport:
    """Render a finite window of a stereo arrangement output to atomic FLAC.

    The host loader supplies decoded sample arrays by asset name, using the
    library identity of the score that owns the assets. The loader verifies
    the source bytes against the score's asset pins before decoding.
    """
    if type(block_size) is not int or block_size <= 0:
        raise ValueError("Arrangement block size must be a positive integer")
    started = perf_counter()
    document = prepare_library(library).prepare_arrangement(
        selector, output, start, end
    )
    plan = _ArrangementRender.model_validate_json(document)
    with TemporaryDirectory(prefix="enge-arrangement-") as directory:
        files = _render_arrangement_parts(
            plan, Path(directory), block_size, backend, load_samples
        )
        peak = write_flac(
            _arrangement_blocks(plan, files, block_size), destination, plan.sample_rate
        )
    return RenderReport(
        frames=plan.end - plan.start,
        sample_rate=plan.sample_rate,
        notes=sum(
            isinstance(e, Trigger) for p in plan.instances.values() for e in p.events
        ),
        peak=peak,
        elapsed_seconds=perf_counter() - started,
    )


def render_midi(
    performance: MidiPerformance,
    instruments: dict[
        str,
        tuple[
            SynthInstrumentScore | instrument.SampleInstrumentScore,
            dict[str, np.ndarray],
        ],
    ],
    destination: Path,
    block_size: int = 4096,
    backend: Literal["numpy", "native"] = "numpy",
    progress: bool = False,
    control_interval: int = 1,
) -> RenderReport:
    """Render resolved named parts with 250ms after the file or last sampler start.

    Native selection applies to oscillator, sampler, and FM engines.
    Runtime includes preparation, rendering, and FLAC encoding. No normalization
    is applied; a non-finite or overloaded mix fails before replacing output.
    """
    if block_size <= 0 or performance.parts.keys() != instruments.keys():
        raise ValueError(
            "Positive block size and one instrument per named part required"
        )
    started = perf_counter()
    end_frame = performance.frames
    streams: list[
        tuple[
            fm.OfflineFM
            | noise.OfflineNoise
            | synth.OfflineSynth
            | sample_instrument.OfflineSampler
            | yamaha_instrument.OfflineYamaha,
            list[TraceAction],
        ]
    ] = []
    for part, (score, assets) in instruments.items():
        events = performance.parts[part]
        renderer: (
            fm.OfflineFM
            | noise.OfflineNoise
            | synth.OfflineSynth
            | sample_instrument.OfflineSampler
            | yamaha_instrument.OfflineYamaha
        )
        if isinstance(score, instrument.SampleInstrumentScore):
            prepared = sample_instrument.prepare(score, assets)
            tempo_map = performance.tempo_map
            renderer = sample_instrument.OfflineSampler(
                prepared, backend, control_interval, tempo_map=tempo_map
            )
            sampled_trace = (
                sample_instrument.prepare_trace(
                    prepared, events, seed=0, tempo_map=tempo_map
                )
                if backend == "native"
                else trace.prepare(
                    score.body,
                    events,
                    seed=0,
                    tempo_map=tempo_map,
                    sample_rate=prepared.sample_rate,
                )
            )
            actions = sampled_trace.actions
            end_frame = max(
                end_frame,
                max(
                    (a.tick + 1 for a in actions if isinstance(a, trace.VoiceStart)),
                    default=0,
                ),
            )
        else:
            yamaha = isinstance(score.body.voices[0], YamahaVoiceTemplate)
            synth_score = (
                _native.PreparedSynthScore(score.model_dump_json())
                if backend == "native" or yamaha
                else score
            )
            renderer = _synth_renderer(score, synth_score, backend, control_interval)
            if isinstance(synth_score, _native.PreparedSynthScore):
                actions = synth.prepare_trace(synth_score, events, seed=0).actions
            else:
                actions = synth_trace.prepare(score.body, events, seed=0).actions
        if (
            renderer.definition.sample_rate != performance.sample_rate
            or renderer.definition.channels != ["left", "right"]
        ):
            raise ValueError(
                "Instruments must match the performance rate and stereo layout"
            )
        streams.append((renderer, list(actions)))
    frames = end_frame + round(performance.sample_rate / 4)

    def blocks() -> Iterable[np.ndarray]:
        cursors = [0] * len(streams)
        next_progress = 0
        for start in range(0, frames, block_size):
            end = min(frames, start + block_size)
            output = np.zeros((end - start, 2))
            for i, (renderer, actions) in enumerate(streams):
                first = cursors[i]
                while cursors[i] < len(actions) and actions[cursors[i]].tick < end:
                    cursors[i] += 1
                output += renderer.advance(actions[first : cursors[i]], start, end)
            if progress and end >= next_progress:
                print(
                    f"Rendered {end / performance.sample_rate:.1f}/"
                    f"{frames / performance.sample_rate:.1f}s audio "
                    f"in {perf_counter() - started:.1f}s",
                    file=sys.stderr,
                    flush=True,
                )
                next_progress = end + 10 * performance.sample_rate
            yield output
        if any(r.voices for r, _ in streams):
            raise ValueError("Render ended with active voices")

    peak = write_flac(blocks(), destination, performance.sample_rate)
    return RenderReport(
        frames=frames,
        sample_rate=performance.sample_rate,
        notes=sum(
            isinstance(e, Trigger) for v in performance.parts.values() for e in v
        ),
        peak=peak,
        elapsed_seconds=perf_counter() - started,
    )


def write_flac(
    blocks: Iterable[np.ndarray], destination: Path, sample_rate: int = 48000
) -> float:
    """Encode float64 stereo blocks as lossless 24-bit PCM; return pre-PCM peak."""
    peak = 0.0
    with TemporaryDirectory(prefix="enge-render-") as directory:
        wav = Path(directory) / "render.wav"
        with wave.open(str(wav), "wb") as output:
            output.setnchannels(2)
            output.setsampwidth(3)
            output.setframerate(sample_rate)
            for block in blocks:
                if (
                    block.ndim != 2
                    or block.shape[1] != 2
                    or not np.all(np.isfinite(block))
                ):
                    raise ValueError("FLAC input must be finite stereo audio")
                if block.size:
                    peak = max(peak, float(np.max(np.abs(block))))
                if peak > 1:
                    raise ValueError(f"Audio exceeds PCM headroom: peak {peak}")
                pcm = np.rint(block * (2**23 - 1)).astype("<i4")
                packed = pcm.view(np.uint8).reshape(-1, 4)[:, :3].copy()
                output.writeframes(packed.tobytes())
        with atomic_output(destination) as temporary:
            subprocess.run(
                [
                    "flac",
                    "--silent",
                    "--force",
                    "--output-name",
                    str(temporary),
                    str(wav),
                ],
                check=True,
            )
    return peak


def _synth_renderer(
    score: SynthInstrumentScore,
    prepared: SynthInstrumentScore | _native.PreparedSynthScore,
    backend: Literal["numpy", "native"],
    control_interval: int,
) -> (
    synth.OfflineSynth
    | fm.OfflineFM
    | noise.OfflineNoise
    | yamaha_instrument.OfflineYamaha
):
    voice = score.body.voices[0]
    if isinstance(voice, YamahaVoiceTemplate):
        if backend != "numpy":
            raise synth.EngineError(
                "Yamaha instruments support only offline NumPy rendering"
            )
        return yamaha_instrument.OfflineYamaha(yamaha_instrument.prepare(prepared))
    if isinstance(voice, FMVoice):
        return fm.OfflineFM(fm.prepare(prepared), backend, control_interval)
    if isinstance(voice, NoiseVoice):
        return noise.OfflineNoise(noise.prepare(prepared), backend, control_interval)
    return synth.OfflineSynth(synth.prepare(prepared), backend, control_interval)


def _render_arrangement_parts(
    plan: _ArrangementRender,
    directory: Path,
    block_size: int,
    backend: Literal["numpy", "native"],
    load_samples: Callable[
        [str, instrument.SampleInstrumentScore], dict[str, np.ndarray]
    ]
    | None,
) -> dict[str, Path]:
    files: dict[str, Path] = {}
    samplers: dict[tuple[str, str], sample_instrument.PreparedSampler] = {}
    for index, (path, part) in enumerate(plan.instances.items()):
        score = parse_score(part.score, format="json")
        renderer: (
            sample_instrument.OfflineSampler
            | synth.OfflineSynth
            | fm.OfflineFM
            | noise.OfflineNoise
            | yamaha_instrument.OfflineYamaha
        )
        actions: list[TraceAction]
        if isinstance(score, instrument.SampleInstrumentScore):
            key = (part.origin, part.score)
            prepared = samplers.get(key)
            if prepared is None:
                audio = load_samples(part.origin, score) if load_samples else {}
                prepared = sample_instrument.prepare(score, audio)
                samplers[key] = prepared
            renderer = sample_instrument.OfflineSampler(prepared, backend)
            actions = [
                *sample_instrument.prepare_trace(prepared, part.events, seed=0).actions
            ]
        elif isinstance(score, SynthInstrumentScore):
            native = _native.PreparedSynthScore(part.score)
            renderer = _synth_renderer(score, native, backend, 1)
            actions = [*synth.prepare_trace(native, part.events, seed=0).actions]
        else:
            raise ValueError("Expected a sampler or synth arrangement instance")
        if (
            renderer.definition.sample_rate != plan.sample_rate
            or renderer.definition.channels != plan.channels
        ):
            raise ValueError(
                "Arrangement and part sample rates and channels must match"
            )

        # Render each instance in source order. The temporary file permits
        # overlapping or reordered clips to read the same source independently.
        file_path = directory / str(index)
        files[path] = file_path
        cursor = 0
        with file_path.open("wb") as file:
            for start in range(
                min(0, actions[0].tick) if actions else 0, part.window.end, block_size
            ):
                end = min(start + block_size, part.window.end)
                first = cursor
                while cursor < len(actions) and actions[cursor].tick < end:
                    cursor += 1
                block = renderer.advance(actions[first:cursor], start, end)
                if end > part.window.start:
                    block[max(0, part.window.start - start) :].tofile(file)
    return files


def _arrangement_blocks(
    plan: _ArrangementRender, files: dict[str, Path], block_size: int
) -> Iterable[np.ndarray]:
    frame_bytes = np.dtype(np.float64).itemsize * 2
    for start in range(plan.start, plan.end, block_size):
        end = min(start + block_size, plan.end)
        shape = (end - start, 2)
        mixed: dict[str, np.ndarray] = {}
        for clip in plan.clips:
            first = max(start, clip.start)
            last = min(end, clip.end)
            if first >= last:
                continue
            window = plan.instances[clip.part].window
            offset = clip.source_start + first - clip.start - window.start
            with files[clip.part].open("rb") as file:
                file.seek(offset * frame_bytes)
                samples = np.fromfile(file, dtype=np.float64, count=(last - first) * 2)
            if clip.track not in mixed:
                mixed[clip.track] = np.zeros(shape)
            mixed[clip.track][first - start : last - start] += (
                samples.reshape(-1, 2) * clip.gain
            )
        for bus in plan.buses:
            audio = np.zeros(shape)
            for route in bus.routes:
                if route.source in mixed:
                    audio += mixed[route.source] * route.gain
            mixed[bus.name] = audio * bus.gain
        audio = mixed.get(plan.output)
        yield np.zeros(shape) if audio is None else audio * plan.gain
