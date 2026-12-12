"""Stream prepared performances and arrangements to offline audio files."""

import subprocess
import sys
from collections import OrderedDict
from collections.abc import Callable, Generator, Iterable
from contextlib import ExitStack, closing
from io import BufferedReader
from os.path import relpath
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import Literal

import numpy as np
from pydantic import BaseModel, Field
from reccy.runtime.files import atomic_output
from ufor import audio_effects, modulation, synth_trace
from ufor.arrangement import Cue
from ufor.codec import parse_score
from ufor.control import TempoMap
from ufor.events import PerformanceEvent, Release, Trigger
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

from . import _native, effects, fm, noise, sample_instrument, synth, yamaha_instrument
from ._pcm import write_pcm24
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
    name: str | None
    source: str


class _Parameter(BaseModel, frozen=True):
    processor: str
    parameter: str
    lane: int


class _Node(_MixGain):
    name: str
    routes: list[_BusRoute]
    bus: bool
    is_return: bool
    effects: audio_effects.EffectGraph | None
    parameters: list[_Parameter]
    pan: float
    pan_lane: int | None
    arrival: int
    latency: int


class _Stem(BaseModel, frozen=True):
    source: str
    gain: float
    tap: Literal["pre_effect", "post_effect"] = "post_effect"
    route: str | None = None


class _ArrangementRender(BaseModel, frozen=True):
    sample_rate: int
    channels: list[str]
    start: int
    end: int
    outputs: dict[str, _Stem]
    cues: list[Cue]
    instances: dict[str, _ArrangementPart]
    clips: list[_ArrangementClip]
    nodes: list[_Node]
    master: str | None
    process_start: int
    lookahead: int


class StemFile(BaseModel, frozen=True):
    path: str
    output: str
    source: str
    route: str | None
    tap: str
    channels: list[str]
    start: int
    frames: int
    role: Literal["dry", "processed", "return", "route", "pre_master", "mastered"]


class StemManifest(BaseModel, frozen=True):
    sample_rate: int
    cue: str | None
    cues: list[Cue] = Field(default_factory=list)
    start: int
    musical_end: int
    tail_frames: int
    end: int
    files: list[StemFile]
    summing_set: list[str]


def render_arrangement(
    library: Library | Path | _native.PreparedScoreLibrary,
    selector: str,
    output: str,
    destination: Path,
    *,
    start: int = 0,
    end: int | None = None,
    cue: str | None = None,
    tail_frames: int = 0,
    manifest: Path | None = None,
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
        cue=cue,
        tail_frames=tail_frames,
        manifest=manifest,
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
    cue: str | None = None,
    tail_frames: int = 0,
    manifest: Path | None = None,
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
    if manifest is not None:
        if manifest.resolve() in paths:
            raise ValueError("Manifest and stem paths must be distinct")
        paths.add(manifest.resolve())
    if any(p.is_dir() or paths.intersection(p.parents) for p in paths):
        raise ValueError("Stem destinations must be files, not directories")
    started = perf_counter()
    plan, blocks = _prepare_stems(
        library,
        selector,
        list(destinations),
        start,
        end,
        cue,
        tail_frames,
        block_size,
        backend,
        load_samples,
    )
    if manifest:
        parent = manifest.resolve().parent
        relative = {
            n: Path(relpath(p.resolve(), parent)).as_posix()
            for n, p in destinations.items()
        }
        metadata = _manifest(plan, relative, cue, tail_frames)
    notes = sum(
        isinstance(e, Trigger) for p in plan.instances.values() for e in p.events
    )
    with closing(blocks):
        peaks = _write_flacs(blocks, destinations, plan.sample_rate)
    if manifest:
        with atomic_output(manifest) as temporary:
            temporary.write_text(metadata.model_dump_json(indent=2) + "\n")
    elapsed = perf_counter() - started
    return {
        name: RenderReport(
            frames=plan.end + tail_frames - plan.start,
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
                peaks[name] = max(peaks[name], write_pcm24(encoder.stdin, name, block))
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


def _prepare_stems(
    library: Library | Path | _native.PreparedScoreLibrary,
    selector: str,
    outputs: list[str],
    start: int,
    end: int | None,
    cue: str | None,
    tail_frames: int,
    block_size: int,
    backend: Literal["numpy", "native"],
    load_samples: Callable[
        [str, instrument.SampleInstrumentScore], dict[str, np.ndarray]
    ]
    | None,
) -> tuple[_ArrangementRender, Generator[dict[str, np.ndarray]]]:
    if type(tail_frames) is not int or tail_frames < 0:
        raise ValueError("Tail length must be a nonnegative frame count")
    if type(block_size) is not int or block_size <= 0:
        raise ValueError("Arrangement block size must be a positive integer")
    document, gains = prepare_library(library).prepare_arrangement(
        selector, outputs, start, end, cue, tail_frames > 0
    )
    plan = _ArrangementRender.model_validate_json(document)
    if plan.end + tail_frames + plan.lookahead > 2**63 - 1:
        raise ValueError("Arrangement processing interval exceeds frame range")

    def blocks() -> Generator[dict[str, np.ndarray]]:
        job = _release_clips(plan, tail_frames) if tail_frames else plan
        with (
            TemporaryDirectory(prefix="enge-arrangement-") as directory,
            ExitStack() as stack,
        ):
            mixer = _Mixer(job, gains, backend, stack)
            files = _render_arrangement_parts(
                job, Path(directory), block_size, backend, load_samples
            )
            yield from _arrangement_blocks(job, files, block_size, mixer)

    return plan, blocks()


def _manifest(
    plan: _ArrangementRender,
    paths: dict[str, str],
    cue: str | None,
    tail: int,
) -> StemManifest:
    nodes = {n.name: n for n in plan.nodes}
    master = nodes.get(plan.master) if plan.master else None
    files = []
    contributions: dict[str, str] = {}
    for name, path in paths.items():
        stem = plan.outputs[name]
        node = nodes.get(stem.source)
        role: Literal["dry", "processed", "return", "route", "pre_master", "mastered"]
        if stem.route is not None:
            role = "route"
            if stem.source == plan.master and stem.gain == 1:
                contributions.setdefault(stem.route, name)
        elif stem.source == plan.master:
            role = "pre_master" if stem.tap == "pre_effect" else "mastered"
        elif stem.tap == "pre_effect":
            role = "dry"
        elif node and node.is_return:
            role = "return"
        else:
            role = "processed"
        files.append(
            StemFile(
                path=path,
                output=name,
                source=stem.source,
                route=stem.route,
                tap=stem.tap,
                channels=plan.channels,
                start=plan.start,
                frames=plan.end + tail - plan.start,
                role=role,
            )
        )
    summing = []
    if master and len(contributions) == len(master.routes):
        summing = [contributions[r.name] for r in master.routes if r.name is not None]
    return StemManifest(
        sample_rate=plan.sample_rate,
        cue=cue,
        cues=plan.cues,
        start=plan.start,
        musical_end=plan.end,
        tail_frames=tail,
        end=plan.end + tail,
        files=files,
        summing_set=summing,
    )


def _release_clips(plan: _ArrangementRender, tail: int) -> _ArrangementRender:
    # Two placements of the same source may reach the cut at different
    # source frames. Each needs its own release, without later triggers.
    instances = {}
    clips = []
    for clip in plan.clips:
        part = plan.instances[clip.part]
        if clip.end < plan.end:
            instances[clip.part] = part
            clips.append(clip)
            continue
        cutoff = clip.source_start + clip.end - clip.start
        key = f"{clip.part}@{cutoff}"
        if key not in instances:
            events = [e for e in part.events if e.tick < cutoff]
            held: dict[tuple[str, str], None] = {}
            for event in events:
                if isinstance(event, Trigger):
                    held[event.part, event.trigger_id] = None
                elif isinstance(event, Release):
                    held.pop((event.part, event.trigger_id), None)
            events.extend(
                Release(tick=cutoff, ordinal=i, part=p, trigger_id=t)
                for i, (p, t) in enumerate(
                    held, start=max((e.ordinal for e in events), default=-1) + 1
                )
            )
            window = TickRange(start=part.window.start, end=cutoff + tail)
            instances[key] = part.model_copy(
                update={"events": events, "window": window}
            )
        clips.append(clip.model_copy(update={"part": key, "end": plan.end + tail}))
    return plan.model_copy(
        update={"instances": instances, "clips": clips, "end": plan.end + tail}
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
) -> dict[str, tuple[Path, int]]:
    files: dict[str, tuple[Path, int]] = {}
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
        width = (
            4
            if isinstance(renderer, sample_instrument.OfflineSampler)
            and renderer.effect_buses
            else 2
        )
        files[path] = file_path, width
        cursor = 0
        with file_path.open("wb") as file:
            for start in range(
                min(0, actions[0].tick) if actions else 0, part.window.end, block_size
            ):
                end = min(start + block_size, part.window.end)
                first = cursor
                while cursor < len(actions) and actions[cursor].tick < end:
                    cursor += 1
                if (
                    isinstance(renderer, sample_instrument.OfflineSampler)
                    and renderer.effect_buses
                ):
                    full, direct = renderer.advance_with_dry_tap(
                        actions[first:cursor], start, end
                    )
                    block = np.column_stack((full, direct))
                else:
                    block = renderer.advance(actions[first:cursor], start, end)
                if end > part.window.start:
                    file.write(
                        np.ascontiguousarray(block[max(0, part.window.start - start) :])
                    )
    return files


class _Insert:
    def __init__(
        self,
        node: _Node,
        graph: audio_effects.EffectGraph,
        plan: _ArrangementRender,
        backend: Literal["numpy", "native"],
        stack: ExitStack,
        gains: list[_native.ArrangementGain],
    ) -> None:
        prepared = effects.prepare(graph, plan.sample_rate)
        if prepared.latency_frames != node.latency - node.arrival:
            raise ValueError(f"{node.name}: effect latency mismatch")
        self.parameters: list[tuple[_Parameter, _native.ArrangementGain, float]] = []
        processors = {p.name: p for p in graph.processors}
        for lane in node.parameters:
            target = modulation.Target(name=lane.processor, parameter=lane.parameter)
            _, base = graph.parameter_definition(target)
            if any(p.target == target for p in graph.modulation.parameters):
                raise ValueError(f"{node.name}: competing modulation for {target}")
            curve = gains[lane.lane]
            # Combined automation can leave a processor's range between
            # authored points. Check the actual values before opening files.
            stop = plan.end + plan.lookahead - node.arrival
            for start in range(0, stop, 16384):
                values = curve.values(start, min(start + 16384, stop), base)
                for value in np.unique(values):
                    audio_effects.validate_parameter(
                        processors[lane.processor], lane.parameter, float(value)
                    )
            self.parameters.append((lane, curve, base))
        self.previous = [p[2] for p in self.parameters]
        self.renderer = effects.OfflineEffects(prepared, backend)
        stack.callback(self.renderer.close)

    def advance(
        self, inputs: dict[str, np.ndarray], start: int, end: int
    ) -> np.ndarray:
        graph = self.renderer.definition.definition
        output = np.zeros((end - start, 2))
        # Upstream latency leaves an initial gap before this graph's frame zero.
        for first in range(max(start, 0), end, graph.maximum_block_frames):
            last = min(first + graph.maximum_block_frames, end)
            section = slice(first - start, last - start)
            actions: list[audio_effects.EffectAction] = []
            for index, (lane, curve, base) in enumerate(self.parameters):
                values = curve.values(first, last, base)
                changes = np.flatnonzero(np.diff(values, prepend=self.previous[index]))
                for offset in changes:
                    actions.append(
                        audio_effects.ParameterAction(
                            tick=first + int(offset),
                            ordinal=index,
                            processor=lane.processor,
                            parameter=lane.parameter,
                            value=float(values[offset]),
                        )
                    )
                self.previous[index] = float(values[-1])
            actions.sort(key=lambda a: (a.tick, a.ordinal))
            output[section] = self.renderer.advance(
                {n: b[section] for n, b in inputs.items()}, actions, first, last
            )
        return output


class _Mixer:
    """Keep taps on the same audible frame at every join, including detectors."""

    def __init__(
        self,
        plan: _ArrangementRender,
        gains: list[_native.ArrangementGain],
        backend: Literal["numpy", "native"],
        stack: ExitStack,
    ) -> None:
        self.plan = plan
        self.gains = gains
        self.inserts = {
            n.name: _Insert(n, n.effects, plan, backend, stack, gains)
            for n in plan.nodes
            if n.effects is not None
        }
        self.history: dict[tuple[str, str, int], np.ndarray] = {}

    def advance(
        self,
        tracks: dict[str, np.ndarray],
        dry: dict[str, np.ndarray],
        start: int,
        end: int,
    ) -> dict[str, np.ndarray]:
        silence = np.zeros((end - start, 2))
        taps: dict[tuple[str, str], tuple[np.ndarray, int]] = {}
        delayed: dict[tuple[str, str, int], np.ndarray] = {}

        def read(source: str, tap: str, arrival: int) -> np.ndarray:
            audio, latency = taps[source, tap]
            delay = arrival - latency
            if not delay:
                return audio
            key = source, tap, delay
            if key not in delayed:
                if key not in self.history:
                    self.history[key] = np.zeros((delay, 2))
                delayed[key] = effects.align_block(audio, self.history[key])
            return delayed[key]

        for node in self.plan.nodes:
            first = start - node.arrival
            if node.bus:
                main = np.zeros_like(silence)
                for route in node.routes:
                    source = read(route.source, "post_effect", node.arrival)
                    contribution = route.apply(source, first, self.gains)
                    main += contribution
                    if route.name is not None:
                        taps[node.name, "route/" + route.name] = (
                            contribution,
                            node.arrival,
                        )
                direct = main
            else:
                main = tracks.get(node.name, silence)
                if node.arrival:
                    taps[node.name, "input"] = main, 0
                    main = read(node.name, "input", node.arrival)
                    taps[node.name, "direct"] = (
                        dry.get(node.name, tracks.get(node.name, silence)),
                        0,
                    )
                    direct = read(node.name, "direct", node.arrival)
                else:
                    direct = dry.get(node.name, main)
            taps[node.name, "pre_effect"] = direct, node.arrival
            if node.effects:
                inputs = {}
                for port in node.effects.inputs:
                    if isinstance(port.source, audio_effects.InstrumentStream):
                        inputs[port.name] = read(
                            port.source.instrument, port.source.tap, node.arrival
                        )
                    else:
                        inputs[port.name] = main
                main = self.inserts[node.name].advance(
                    inputs, first, end - node.arrival
                )
            audible = start - node.latency
            post = node.apply(main, audible, self.gains)
            if node.pan_lane is not None or node.pan:
                pan = (
                    self.gains[node.pan_lane].values(
                        audible, end - node.latency, node.pan
                    )
                    if node.pan_lane is not None
                    else np.full(end - start, node.pan)
                )
                post = post * np.column_stack(
                    (1 - np.maximum(pan, 0), 1 + np.minimum(pan, 0))
                )
            taps[node.name, "post_effect"] = post, node.latency
        stems = {}
        for name, stem in self.plan.outputs.items():
            if stem.source.startswith("root/"):
                taps[stem.source, stem.tap] = tracks.get(stem.source, silence), 0
            tap = "route/" + stem.route if stem.route is not None else stem.tap
            block = read(stem.source, tap, self.plan.lookahead)
            stems[name] = block if stem.gain == 1 else block * stem.gain
        return stems


def _arrangement_blocks(
    plan: _ArrangementRender,
    files: dict[str, tuple[Path, int]],
    block_size: int,
    mixer: _Mixer,
) -> Generator[dict[str, np.ndarray]]:
    readers: OrderedDict[Path, BufferedReader] = OrderedDict()
    try:
        yield from _mix_blocks(plan, files, block_size, readers, mixer)
    finally:
        for reader in readers.values():
            reader.close()


def _mix_blocks(
    plan: _ArrangementRender,
    files: dict[str, tuple[Path, int]],
    block_size: int,
    readers: OrderedDict[Path, BufferedReader],
    mixer: _Mixer,
) -> Generator[dict[str, np.ndarray]]:
    upcoming = sorted(enumerate(plan.clips), key=lambda x: x[1].start)
    cursor = 0
    active: dict[int, _ArrangementClip] = {}
    stop = plan.end + plan.lookahead
    for start in range(plan.process_start, stop, block_size):
        end = min(start + block_size, stop)
        shape = (end - start, 2)
        mixed: dict[str, np.ndarray] = {}
        dry: dict[str, np.ndarray] = {}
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
            path, width = files[clip.part]
            region = (path, offset, last - first)
            if region != previous:
                if path not in readers:
                    if len(readers) == 16:
                        readers.popitem(last=False)[1].close()
                    readers[path] = path.open("rb")
                readers.move_to_end(path)
                file = readers[path]
                file.seek(offset * width * np.dtype(np.float64).itemsize)
                samples = np.empty((last - first, width))
                if file.readinto(samples) != samples.nbytes:
                    raise OSError(
                        f"Short read for {clip.part} at frame {offset}, "
                        f"expected {last - first} frames"
                    )
                previous = region
            if clip.track not in mixed:
                mixed[clip.track] = np.zeros(shape)
            section = slice(first - start, last - start)
            audio = clip.apply(samples, first, mixer.gains)
            if width == 4 and clip.track not in dry:
                dry[clip.track] = mixed[clip.track].copy()
            if clip.track in dry:
                dry[clip.track][section] += audio[:, -2:]
            mixed[clip.track][section] += audio[:, :2]
        stems = mixer.advance(mixed, dry, start, end)
        skip = max(0, plan.start + plan.lookahead - start)
        if skip < end - start:
            yield {n: b[skip:] for n, b in stems.items()}
