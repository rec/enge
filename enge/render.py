"""Stream prepared performances and arrangements to offline FLAC."""

import subprocess
import sys
from collections import OrderedDict
from collections.abc import Callable, Generator, Iterable
from contextlib import ExitStack, closing
from io import BufferedReader
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import Literal

import numpy as np
from pydantic import BaseModel
from reccy.runtime.files import atomic_output
from ufor import synth_trace
from ufor.codec import parse_score
from ufor.control import TempoMap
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
from ufor.time import TickRange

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
    window: TickRange
    events: list[PerformanceEvent]


class _MixGain(BaseModel, frozen=True):
    gain: float
    lane: int | None

    def apply(
        self, audio: np.ndarray, start: int, gains: list[_native.ArrangementGain]
    ) -> np.ndarray:
        if self.lane is None:
            return audio if self.gain == 1 else audio * self.gain
        values = gains[self.lane].values(start, start + len(audio), self.gain)
        return audio * values[:, None]


class _ArrangementClip(_MixGain):
    part: str
    track: str
    source_start: int
    start: int
    end: int


class _BusRoute(_MixGain):
    source: str


class _ArrangementBus(_MixGain):
    name: str
    routes: list[_BusRoute]


class _Stem(BaseModel, frozen=True):
    source: str
    gain: float


class _ArrangementRender(BaseModel, frozen=True):
    sample_rate: int
    channels: list[str]
    start: int
    end: int
    outputs: dict[str, _Stem]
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
    return render_stems(
        library,
        selector,
        {output: destination},
        start=start,
        end=end,
        block_size=block_size,
        backend=backend,
        load_samples=load_samples,
    )[output]


def render_stems(
    library: Library | Path | _native.PreparedScoreLibrary,
    selector: str,
    destinations: dict[str, Path],
    *,
    start: int = 0,
    end: int | None = None,
    block_size: int = 4096,
    backend: Literal["numpy", "native"] = "native",
    load_samples: Callable[
        [str, instrument.SampleInstrumentScore], dict[str, np.ndarray]
    ]
    | None = None,
) -> dict[str, RenderReport]:
    """Render stereo outputs together. Notes and elapsed time cover the full job."""
    paths = {p.resolve() for p in destinations.values()}
    if not paths or len(paths) != len(destinations):
        raise ValueError("Provide distinct FLAC paths for the selected outputs")
    if any(p.is_dir() or paths.intersection(p.parents) for p in paths):
        raise ValueError("Stem destinations must be files, not directories")
    if type(block_size) is not int or block_size <= 0:
        raise ValueError("Arrangement block size must be a positive integer")
    started = perf_counter()
    document, gains = prepare_library(library).prepare_arrangement(
        selector, list(destinations), start, end
    )
    plan = _ArrangementRender.model_validate_json(document)
    with TemporaryDirectory(prefix="enge-arrangement-") as directory:
        files = _render_arrangement_parts(
            plan, Path(directory), block_size, backend, load_samples
        )
        with closing(_arrangement_blocks(plan, files, block_size, gains)) as blocks:
            peaks = _write_flacs(blocks, destinations, plan.sample_rate)
    elapsed = perf_counter() - started
    notes = sum(
        isinstance(e, Trigger) for p in plan.instances.values() for e in p.events
    )
    return {
        name: RenderReport(
            frames=plan.end - plan.start,
            sample_rate=plan.sample_rate,
            notes=notes,
            peak=peak,
            elapsed_seconds=elapsed,
        )
        for name, peak in peaks.items()
    }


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
    *,
    tail_frames: int | None = None,
) -> RenderReport:
    """Render named parts with a tail after the file or last sampler start.

    The default tail is 250 ms. Include any desired effect decay in tail_frames.
    Native selection applies to oscillator, sampler, noise and FM engines.
    Runtime includes preparation, rendering, and FLAC encoding. No normalization
    is applied; a non-finite or overloaded mix fails before replacing output.
    """
    if tail_frames is None:
        tail_frames = round(performance.sample_rate / 4)
    if type(tail_frames) is not int or tail_frames < 0:
        raise ValueError("tail_frames must be a nonnegative integer")
    if (
        type(block_size) is not int
        or block_size <= 0
        or performance.parts.keys() != instruments.keys()
    ):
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
            renderer = _synth_renderer(
                score, synth_score, backend, control_interval, performance.tempo_map
            )
            if isinstance(synth_score, _native.PreparedSynthScore):
                actions = synth.prepare_trace(
                    synth_score,
                    events,
                    seed=0,
                    tempo_map=performance.tempo_map,
                    sample_rate=performance.sample_rate,
                ).actions
            else:
                actions = synth_trace.prepare(
                    score.body,
                    events,
                    seed=0,
                    tempo_map=performance.tempo_map,
                    sample_rate=performance.sample_rate,
                ).actions
        if (
            renderer.definition.sample_rate != performance.sample_rate
            or renderer.definition.channels != ["left", "right"]
        ):
            raise ValueError(
                "Instruments must match the performance rate and stereo layout"
            )
        streams.append((renderer, list(actions)))
    frames = end_frame + tail_frames

    def blocks() -> Iterable[np.ndarray]:
        cursors = [0] * len(streams)
        next_progress = 0
        for start in range(0, frames, block_size):
            end = min(frames, start + block_size)
            output = None
            for i, (renderer, actions) in enumerate(streams):
                first = cursors[i]
                while cursors[i] < len(actions) and actions[cursors[i]].tick < end:
                    cursors[i] += 1
                audio = renderer.advance(actions[first : cursors[i]], start, end)
                if output is None:
                    output = audio
                else:
                    output += audio
            if progress and end >= next_progress:
                print(
                    f"Rendered {end / performance.sample_rate:.1f}/"
                    f"{frames / performance.sample_rate:.1f}s audio "
                    f"in {perf_counter() - started:.1f}s",
                    file=sys.stderr,
                    flush=True,
                )
                next_progress = end + 10 * performance.sample_rate
            yield np.zeros((end - start, 2)) if output is None else output
        if any(r.voices for r, _ in streams):
            raise ValueError(
                "Render ended with active voices. Check releases or raise tail_frames"
            )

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
    return _write_flacs(
        ({"main": b} for b in blocks), {"main": destination}, sample_rate
    )["main"]


def _write_flacs(
    blocks: Iterable[dict[str, np.ndarray]],
    destinations: dict[str, Path],
    sample_rate: int,
) -> dict[str, float]:
    peaks = dict.fromkeys(destinations, 0.0)
    with ExitStack() as files, ExitStack() as processes:
        encoders = {}
        for name, destination in destinations.items():
            temporary = files.enter_context(atomic_output(destination))
            encoders[name] = processes.enter_context(
                subprocess.Popen(
                    _flac_command(temporary, sample_rate), stdin=subprocess.PIPE
                )
            )
        for batch in blocks:
            for name, block in batch.items():
                encoder = encoders[name]
                assert encoder.stdin is not None
                if block.ndim != 2 or block.shape[1] != 2:
                    raise ValueError("FLAC input must be finite stereo audio")
                for start in range(0, len(block), 16384):
                    chunk = block[start : start + 16384]
                    level = float(np.max(np.abs(chunk)))
                    if not np.isfinite(level):
                        raise ValueError("FLAC input must be finite stereo audio")
                    peaks[name] = max(peaks[name], level)
                    if level > 1:
                        raise ValueError(
                            f"Audio exceeds PCM headroom: peak {level} in {name}"
                        )
                    scaled = np.rint(chunk * (2**23 - 1))
                    pcm = scaled.astype("<i4", order="C")
                    encoder.stdin.write(pcm.view(np.uint8).reshape(-1, 4)[:, :3].copy())
        processes.close()
        for encoder in encoders.values():
            if encoder.returncode:
                raise subprocess.CalledProcessError(encoder.returncode, encoder.args)
    return peaks


def _flac_command(temporary: Path, sample_rate: int) -> list[str]:
    return [
        "flac",
        "--silent",
        "--force",
        "--force-raw-format",
        "--endian=little",
        "--sign=signed",
        "--channels=2",
        "--bps=24",
        f"--sample-rate={sample_rate}",
        "--output-name",
        str(temporary),
        "-",
    ]


def _synth_renderer(
    score: SynthInstrumentScore,
    prepared: SynthInstrumentScore | _native.PreparedSynthScore,
    backend: Literal["numpy", "native"],
    control_interval: int,
    tempo_map: TempoMap | None = None,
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
        return yamaha_instrument.OfflineYamaha(
            yamaha_instrument.prepare(prepared), tempo_map
        )
    if isinstance(voice, FMVoice):
        return fm.OfflineFM(fm.prepare(prepared), backend, control_interval)
    if isinstance(voice, NoiseVoice):
        return noise.OfflineNoise(noise.prepare(prepared), backend, control_interval)
    return synth.OfflineSynth(
        synth.prepare(prepared), backend, control_interval, tempo_map
    )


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
    candidates: dict[tuple[str, str, int, int, int], str] = {}
    for index, (path, part) in enumerate(plan.instances.items()):
        # All instances use the same backend, rate, block size and seed. Share
        # completed audio only after comparing the complete event sequences.
        identity = (
            part.origin,
            part.score,
            part.window.start,
            part.window.end,
            len(part.events),
        )
        previous = candidates.get(identity)
        if previous is not None and plan.instances[previous].events == part.events:
            files[path] = files[previous]
            continue
        candidates[identity] = path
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
                    file.write(
                        np.ascontiguousarray(block[max(0, part.window.start - start) :])
                    )
    return files


def _arrangement_blocks(
    plan: _ArrangementRender,
    files: dict[str, Path],
    block_size: int,
    gains: list[_native.ArrangementGain],
) -> Generator[dict[str, np.ndarray]]:
    readers: OrderedDict[Path, BufferedReader] = OrderedDict()
    try:
        yield from _mix_blocks(plan, files, block_size, readers, gains)
    finally:
        for reader in readers.values():
            reader.close()


def _mix_blocks(
    plan: _ArrangementRender,
    files: dict[str, Path],
    block_size: int,
    readers: OrderedDict[Path, BufferedReader],
    gains: list[_native.ArrangementGain],
) -> Generator[dict[str, np.ndarray]]:
    frame_bytes = np.dtype(np.float64).itemsize * 2
    upcoming = sorted(enumerate(plan.clips), key=lambda x: x[1].start)
    cursor = 0
    active: dict[int, _ArrangementClip] = {}
    for start in range(plan.start, plan.end, block_size):
        end = min(start + block_size, plan.end)
        shape = (end - start, 2)
        mixed: dict[str, np.ndarray] = {}
        active = {i: c for i, c in active.items() if c.end > start}
        while cursor < len(upcoming) and upcoming[cursor][1].start < end:
            index, clip = upcoming[cursor]
            cursor += 1
            if clip.end > start:
                active[index] = clip
        # Preserve authored summation order even when placement order differs.
        previous = None
        for index in sorted(active):
            clip = active[index]
            first = max(start, clip.start)
            last = min(end, clip.end)
            window = plan.instances[clip.part].window
            offset = clip.source_start + first - clip.start - window.start
            path = files[clip.part]
            region = (path, offset, last - first)
            if region != previous:
                if path not in readers:
                    if len(readers) == 16:
                        readers.popitem(last=False)[1].close()
                    readers[path] = path.open("rb")
                readers.move_to_end(path)
                file = readers[path]
                file.seek(offset * frame_bytes)
                samples = np.empty((last - first, 2))
                if file.readinto(samples) != samples.nbytes:
                    raise OSError(
                        f"Short read for {clip.part} at frame {offset}, "
                        f"expected {last - first} frames"
                    )
                previous = region
            if clip.track not in mixed:
                mixed[clip.track] = np.zeros(shape)
            mixed[clip.track][first - start : last - start] += clip.apply(
                samples, first, gains
            )
        for bus in plan.buses:
            audio = np.zeros(shape)
            for route in bus.routes:
                if route.source in mixed:
                    audio += route.apply(mixed[route.source], start, gains)
                elif route.lane is not None:
                    # Check the curve even when the source track is silent.
                    gains[route.lane].values(start, end, route.gain)
            mixed[bus.name] = bus.apply(audio, start, gains)
        stems = {}
        for name, stem in plan.outputs.items():
            audio = mixed.get(stem.source)
            if audio is None:
                audio = np.zeros(shape)
            stems[name] = audio if stem.gain == 1 else audio * stem.gain
        yield stems
