"""Reference and native rendering of resolved uFor sample traversal."""

from copy import copy
from fractions import Fraction
from functools import cached_property
from math import ceil, cos, isfinite, pi
from typing import TYPE_CHECKING, Literal, Self

import numpy as np
from envelfo import runtime
from envelfo.callback_envelope import CallbackEnvelopeState
from envelfo.stage_capture import StageEntryState
from pydantic import ConfigDict, Field, field_validator, model_validator
from ufor.base import Model
from ufor.envelfo import EnvelopeState
from ufor.instrument_trace import EnvelfoObservation
from ufor.oscillator import Oscillator, Waveform
from ufor.samples.enums import Direction, LoopCrossfadeMode, LoopMode, PlaybackMode
from ufor.samples.loop_points import ResolvedLoopPoints
from ufor.samples.playback import Playback, Slice
from ufor.samples.processing import BiquadCoefficients, FilterOrder, ResonantFilter
from ufor.samples.source import (
    BandLimitedSource,
    GeneratedSource,
    GranularSource,
    NoiseSource,
    OscillatorPairSource,
    PartialsSource,
    PitchedGeneratedSource,
    SineSource,
    UnisonSource,
    WavetableSource,
    generated_input_channels,
)
from ufor.segments import Segment

from . import _native, filters, granular, native, synth
from .synth import EngineError

if TYPE_CHECKING:
    from ._native import SampleBuffer, SampleTraversal

_SINE = Oscillator(waveform=Waveform.sine)


class PreparedSample(Model, frozen=True):
    """One shared decoded asset and a resolved slice; no file I/O during render."""

    samples: np.ndarray
    native_rate: int = Field(strict=True, gt=0)
    sample_rate: int = Field(strict=True, gt=0)
    slice: Slice
    playback: Playback = Playback()
    play_count: int = Field(default=1, ge=1, le=2**64)
    repeat_span_frames: int | None = Field(
        default=None, gt=0, strict=True, exclude_if=lambda value: value is None
    )
    end_fade_seconds: float = Field(default=0, ge=0)
    end_hold_release_time_constant_seconds: float | None = Field(
        default=None, gt=0, allow_inf_nan=False, exclude_if=lambda value: value is None
    )
    loop_exit_release_time_constant_seconds: float | None = Field(
        default=None, gt=0, allow_inf_nan=False, exclude_if=lambda value: value is None
    )
    terminal_frame: int | None = Field(default=None, ge=0, strict=True)
    loop_points: ResolvedLoopPoints | None = Field(
        default=None, exclude_if=lambda v: v is None
    )

    @cached_property
    def playback_slice(self) -> Slice:
        selection = self.slice
        if (points := self.loop_points) is None:
            return selection
        assert selection.loop is not None
        loop = selection.loop.model_copy(
            update={
                "start_frame": points.start_frame,
                "end_frame": points.end_frame,
                "crossfade_frames": points.pre_entry_fade_frames,
                "crossfade_mode": LoopCrossfadeMode.pre_entry,
            }
        )
        if self.playback.direction == Direction.backward:
            return selection.model_copy(
                update={"end_frame": len(self.samples), "loop": loop}
            )
        return selection.model_copy(update={"start_frame": 0, "loop": loop})

    def for_callback_loop(
        self, points: ResolvedLoopPoints, backend: Literal["numpy", "native"]
    ) -> Self:
        view = self.model_copy(update={"loop_points": points})
        view.__dict__.pop("playback_slice", None)
        if backend == "native":
            view.__dict__["native_traversal"] = self.native_traversal.with_loop_points(
                points.start_frame,
                points.end_frame,
                points.pre_entry_fade_frames,
            )
        return view

    @property
    def terminal_release_time_constant_seconds(self) -> float | None:
        if self.terminal_frame is not None:
            return self.loop_exit_release_time_constant_seconds
        return self.end_hold_release_time_constant_seconds

    @cached_property
    def native_buffer(self) -> "SampleBuffer":
        """One owned Rust audio copy, reused by voices and restored cursors."""
        from . import _native

        return _native.SampleBuffer(self.samples)

    @cached_property
    def native_traversal(self) -> "SampleTraversal":
        from . import _native

        return _native.SampleTraversal(
            self.native_buffer,
            self.slice.model_dump_json(),
            self.playback.model_dump_json(),
            self.sample_rate,
            self.play_count - 1,
            self.end_fade_seconds,
            self.end_hold_release_time_constant_seconds,
            self.repeat_span_frames,
            self.loop_exit_release_time_constant_seconds,
        )

    def narrowed(
        self,
        selection: Slice,
        backend: Literal["numpy", "native"],
        terminal_frame: int | None = None,
    ) -> Self:
        if (terminal_frame is not None) != (
            self.loop_exit_release_time_constant_seconds is not None
        ) or (
            terminal_frame is not None
            and not self.slice.start_frame <= terminal_frame < self.slice.end_frame
        ):
            raise EngineError("Invalid held loop exit window")
        if selection == self.slice and terminal_frame is None:
            return self
        if (
            selection.name != self.slice.name
            or selection.asset != self.slice.asset
            or selection.loop != self.slice.loop
            or (
                selection.loop is not None
                and (
                    selection.start_frame > selection.loop.start_frame
                    or selection.end_frame < selection.loop.end_frame
                )
            )
            or not self.slice.start_frame
            <= selection.start_frame
            < selection.end_frame
            <= self.slice.end_frame
        ):
            raise EngineError("Invalid captured sample source window")
        native_traversal = (
            self.native_traversal.with_source_window(
                selection.start_frame, selection.end_frame, terminal_frame
            )
            if backend == "native"
            else None
        )
        # The view shares immutable decoded audio and the Rust-owned buffer.
        result = self.model_copy(
            update={"slice": selection, "terminal_frame": terminal_frame}
        )
        result.__dict__.pop("native_traversal", None)
        result.__dict__.pop("playback_slice", None)
        if native_traversal is not None:
            result.__dict__["native_traversal"] = native_traversal
        return result

    @field_validator("samples")
    @classmethod
    def immutable_audio(cls, samples: np.ndarray) -> np.ndarray:
        if samples.ndim != 2 or not all(samples.shape):
            raise EngineError("Sample audio must have shape (frames, channels)")
        if samples.dtype != np.float64 or not np.all(np.isfinite(samples)):
            raise EngineError("Sample audio must contain finite float64 values")
        owner = samples
        while isinstance(owner, np.ndarray):
            owner = owner.base
        if isinstance(owner, bytes) and samples.flags.c_contiguous:
            return samples
        # Bytes own the prepared copy, so callers cannot re-enable writes through
        # a view or mutate the asset by changing the original decoding buffer.
        return np.frombuffer(samples.tobytes(), dtype=np.float64).reshape(samples.shape)

    @model_validator(mode="after")
    def supported_traversal(self) -> Self:
        if not isfinite(self.end_fade_seconds * self.sample_rate):
            raise EngineError("Sample end fade must have a finite duration")
        span = self.repeat_span_frames
        if (
            self.play_count > 1
            and self.playback.mode != PlaybackMode.one_shot
            and span is None
        ):
            raise EngineError("Repeated sample playback requires one_shot mode")
        if self.slice.end_frame > len(self.samples):
            raise EngineError("Sample slice exceeds decoded audio")
        length = self.slice.end_frame - self.slice.start_frame
        if span is not None and (
            span >= length
            or self.play_count < 2
            or self.playback.direction == Direction.mirror
            or self.slice.loop is not None
            or self.end_fade_seconds
        ):
            raise EngineError("Invalid explicit sample repeat span settings")
        if self.end_hold_release_time_constant_seconds is not None and (
            (span is None and self.playback.mode != PlaybackMode.one_shot)
            or self.playback.direction == Direction.mirror
            or (span is None and self.play_count != 1)
            or self.end_fade_seconds
            or self.slice.loop is not None
            or length < 2
        ):
            raise EngineError("Invalid held sample end settings")
        if (loop := self.slice.loop) is not None:
            if (count := loop.repeat_count) is not None and count >= 2**64:
                raise EngineError(
                    "Sample loop repeat_count must fit an unsigned 64-bit integer"
                )
            if self.playback.mode != PlaybackMode.while_held:
                raise EngineError("Sample loops require while_held playback")
            if self.playback.direction == Direction.mirror and loop.crossfade_frames:
                raise EngineError("Mirror loops cannot crossfade")
            if loop.crossfade_mode == LoopCrossfadeMode.pre_entry:
                available = (
                    len(self.samples) - loop.end_frame
                    if self.playback.direction == Direction.backward
                    else loop.start_frame
                )
                if loop.crossfade_frames > available:
                    raise EngineError(
                        "Loop crossfade exceeds available pre-entry audio"
                    )
        return self

    model_config = ConfigDict(arbitrary_types_allowed=True)


class SampleState(Model, frozen=True):
    """State before the next output frame, including uncommitted boundary choices.

    Serialize this value and restore with the same prepared sample. Asset storage
    stays outside numerical state, as oscillator settings do for OscillatorState.
    Position and its addition error use output-rate units, before division.
    """

    frame: int = 0
    index: int
    position: float = 0
    error: float = 0
    direction: Literal[-1, 1] = 1
    looping: bool = False
    overlap: bool = False
    released: bool = False
    exhaustion_frame: int | None = None
    repeats_remaining: int | None = Field(default=None, ge=0, le=2**64 - 1)
    plays_remaining: int = Field(default=0, ge=0, le=2**64 - 1)
    end_fade_at: int | None = Field(default=None, ge=0)
    terminal_at: int | None = Field(
        default=None, ge=0, exclude_if=lambda value: value is None
    )

    def native_state(self) -> "_native.SampleState":
        return (
            self.index,
            self.position,
            self.error,
            self.direction,
            self.looping,
            self.overlap,
            self.released,
            self.exhaustion_frame,
            self.repeats_remaining,
            self.plays_remaining,
            self.end_fade_at,
            self.terminal_at,
        )

    @classmethod
    def from_native(cls, frame: int, values: "_native.SampleState") -> Self:
        (
            index,
            position,
            error,
            direction,
            looping,
            overlap,
            released,
            exhaustion,
            repeats_remaining,
            plays_remaining,
            end_fade_at,
            terminal_at,
        ) = values
        return cls(
            frame=frame,
            index=index,
            position=position,
            error=error,
            direction=direction,
            looping=looping,
            overlap=overlap,
            released=released,
            exhaustion_frame=exhaustion,
            repeats_remaining=repeats_remaining,
            plays_remaining=plays_remaining,
            end_fade_at=end_fade_at,
            terminal_at=terminal_at,
        )

    @classmethod
    def start(
        cls,
        definition: PreparedSample,
        *,
        backend: Literal["numpy", "native"] = "numpy",
        alignment_frames: int = 0,
        variation_frames: int = 0,
    ) -> Self:
        if backend == "native":
            return cls.from_native(
                0,
                definition.native_traversal.initial_state(
                    alignment_frames, variation_frames
                ),
            )
        backward = definition.playback.direction == Direction.backward
        direction: Literal[-1, 1] = -1 if backward else 1
        base = (
            definition.slice.end_frame - 1 if backward else definition.slice.start_frame
        )
        offset = alignment_frames + direction * variation_frames
        if definition.repeat_span_frames is not None and offset:
            raise EngineError("An explicit repeat span requires no onset offsets")
        index = base + offset
        state = cls(
            index=index,
            direction=direction,
            exhaustion_frame=None
            if definition.slice.start_frame <= index < definition.slice.end_frame
            else 0,
            looping=definition.slice.loop is not None,
            plays_remaining=definition.play_count - 1,
            repeats_remaining=None
            if definition.slice.loop is None
            else definition.slice.loop.repeat_count,
        )
        if definition.terminal_release_time_constant_seconds is None:
            return state
        cursor = _Cursor(definition, state)
        cursor.settle(0)
        return state.model_copy(
            update={
                "index": cursor.index,
                "looping": cursor.looping,
                "terminal_at": cursor.terminal_at,
            }
        )


class _PreparedSamplerVoice(synth.PreparedVoiceEnvelope, frozen=True):
    """Envelope, filtering, gain, and channel routing for one sampler voice."""

    routes: list[list[float]] = Field(min_length=1)
    pitch_ratio: float = Field(default=1, gt=0)
    gain: float = 1
    filters: list[ResonantFilter] = Field(default_factory=list)
    equalizer: list[BiquadCoefficients] = Field(default_factory=list)

    @model_validator(mode="after")
    def channel_routes(self) -> Self:
        filters.parameters(self.filters, self.sample_rate, 1)
        if not self.routes[0] or any(
            len(r) != len(self.routes[0]) for r in self.routes
        ):
            raise EngineError("Sample route rows must have the same output channels")
        return self


class PreparedSampleVoice(_PreparedSamplerVoice, frozen=True):
    """Resolved file voice; decoded audio stays in the prepared sample."""

    slice: Slice
    terminal_frame: int | None = Field(default=None, ge=0, strict=True)
    callback_loop: bool = Field(default=False, exclude_if=lambda v: not v)


class PreparedGeneratedVoice(_PreparedSamplerVoice, frozen=True):
    generator: GeneratedSource
    reference_pitch_hz: float | None = Field(default=None, gt=0)
    noise_key: int | None = Field(default=None, strict=True, ge=0, lt=2**64)
    oscillator_phase_cycles: float | None = Field(
        default=None, strict=True, ge=0, lt=1, exclude_if=lambda v: v is None
    )

    @model_validator(mode="after")
    def generated_profile(self) -> Self:
        if len(self.routes) != len(generated_input_channels(self.generator)):
            raise EngineError("Generated voice routes must match its source channels")
        if isinstance(self.generator, NoiseSource) != (self.noise_key is not None):
            raise EngineError("Generated noise requires a stream key")
        if self.oscillator_phase_cycles is not None and not (
            isinstance(self.generator, PitchedGeneratedSource)
            and self.generator.phase_cycles == 0
        ):
            raise EngineError(
                "Resolved random phase requires a zero-phase periodic source"
            )
        if self.reference_pitch_hz is None:
            if isinstance(self.generator, WavetableSource):
                raise EngineError("Wavetables require a reference pitch")
            if isinstance(self.generator, SineSource):
                raise EngineError("Generated sine requires a reference pitch")
            if isinstance(self.generator, BandLimitedSource):
                raise EngineError("Band-limited sources require a reference pitch")
            if isinstance(self.generator, UnisonSource):
                raise EngineError("Unison sources require a reference pitch")
            if isinstance(self.generator, OscillatorPairSource):
                raise EngineError("Oscillator pairs require a reference pitch")
        return self


class _SamplerVoiceRenderer(synth.VoiceEnvelopeRenderer):
    definition: _PreparedSamplerVoice
    filter_states: list[filters.FilterState] = Field(default_factory=list)
    backend: Literal["numpy", "native"] = "numpy"
    fade_at: int | None = Field(default=None, ge=0)
    fade_frames: float = Field(default=1, gt=0)
    fade_gain: float = Field(default=1, ge=0, le=1)
    modal_state: list[list[float]] = Field(
        default_factory=list, exclude_if=lambda v: not v
    )
    ringing: bool = Field(default=False, exclude_if=lambda v: not v)
    stage_entry: StageEntryState | None = Field(
        default=None, exclude_if=lambda v: v is None
    )
    callback_state: CallbackEnvelopeState | None = Field(
        default=None, exclude_if=lambda v: v is None
    )

    def _initialize_amplitude_states(self) -> None:
        if self.definition.envelope.stage_controls:
            if self.amplitude_states or self.definition.minimum_hold_seconds:
                raise EngineError("Invalid stage-controlled sampler amplitude state")
            return
        if self.stage_entry is not None:
            raise EngineError("Stage capture requires a controlled sampler envelope")
        super()._initialize_amplitude_states()

    @property
    def complete(self) -> bool:
        if (
            self.fade_at is not None
            and self.frame_count - self.fade_at >= self.fade_frames
        ):
            return True
        if self.definition.envelope.stage_controls:
            state = self.stage_entry
            return (
                state is not None
                and state.phase == "release"
                and state.end_frame is None
            )
        return super().complete

    def release(self) -> bool:
        if self.complete:
            return False
        return super().release()

    def choke_release(self, time_constant_seconds: float) -> bool:
        """Enter or shorten the captured release at the choking frame."""
        if self.definition.envelope.stage_controls:
            raise EngineError("Timed choke release requires a fixed sampler envelope")
        if self.complete:
            return False
        frame = Fraction(self.frame_count)
        state = self.amplitude_states[self.lifetime_op]
        assert isinstance(state.runtime, EnvelopeState)
        self.amplitude_states[self.lifetime_op] = runtime.choke_release(
            self.definition.envelope,
            state,
            frame / self.definition.sample_rate,
            state.runtime.ordinal + 1,
            time_constant_seconds,
        )
        previous = self.release_frame
        self.release_frame = frame if previous is None else min(previous, frame)
        return previous is None

    def active_frames(self, frames: int) -> int:
        if self.complete:
            return 0
        count = (
            frames
            if self.definition.envelope.stage_controls
            else super().active_frames(frames)
        )
        if self.fade_at is not None:
            count = min(
                count, ceil(self.fade_frames) - (self.frame_count - self.fade_at)
            )
        return count

    def amplitude_event(self, action: EnvelfoObservation) -> None:
        if self.definition.envelope.stage_controls:
            raise EngineError("Envelope commands require a fixed sampler envelope")
        super().amplitude_event(action)

    def amplitude_spans(self, frames: int, op: str | None = None) -> np.ndarray:
        body = self.definition.envelope
        if not body.stage_controls:
            return super().amplitude_spans(frames, op)
        if body.stage_control_timing == "callback":
            if self.callback_state is None:
                raise EngineError("Callback amplitude requires a sampler callback")
            return np.array([[0, frames, 1, 0, 0, 1, 0, 0]], dtype=np.float64)
        state = self.stage_entry
        if state is None:
            raise EngineError(
                "Stage-controlled amplitude requires sampler part controls"
            )
        if state.end_frame is None or state.at >= state.end_frame:
            return np.array(
                [[0, frames, state.target, 0, 0, 1, 0, 0]], dtype=np.float64
            )
        if state.at + frames > state.end_frame:
            raise EngineError("Sampler span exceeds the captured amplitude stage")
        rate = self.definition.sample_rate
        parts = body.segments if state.phase == "on" else body.release
        segment = parts[state.segment_index]
        assert isinstance(segment, Segment)
        segment = segment.model_copy(
            update={
                "duration": Fraction(state.end_frame - state.entry_frame, rate),
                "to": state.target,
            }
        )
        spans = native.segment_spans(
            segment,
            state.entry_level,
            Fraction(state.at - state.entry_frame, rate),
            frames,
            rate,
        )
        return np.asarray(
            [
                [a, b, level, delta, origin, duration, 0, curve]
                for a, b, level, delta, origin, duration, curve in spans
            ],
            dtype=np.float64,
        ).reshape(-1, 8)

    def fade(self, seconds: float) -> None:
        frames = seconds * self.definition.sample_rate
        if not isfinite(frames) or frames <= 0:
            raise EngineError("Fade duration must be finite and positive")
        if self.complete and not self.modal_state:
            return
        if self.fade_at is not None:
            self.fade_gain *= max(
                0.0, 1 - (self.frame_count - self.fade_at) / self.fade_frames
            )
        self.fade_at = self.frame_count
        self.fade_frames = frames

    def _fade_curve(self, frames: int) -> np.ndarray | None:
        if self.fade_at is None:
            return None
        return self.fade_gain * np.maximum(
            0.0,
            1
            - (self.frame_count - self.fade_at + np.arange(frames)) / self.fade_frames,
        )

    def _process_audio(
        self,
        audio: np.ndarray,
        active: int,
        values: np.ndarray,
        gains: np.ndarray | None,
        equalizer_coefficients: np.ndarray | None,
    ) -> np.ndarray:
        amplitude = self.amplitude_samples(len(audio)) * self.definition.gain
        if gains is not None:
            amplitude *= gains
        if self.definition.filter_order == FilterOrder.after_amplitude:
            audio *= amplitude[:, None]
        if self.definition.filters or self.definition.equalizer:
            audio[:active], self.filter_states = filters.filter_samples(
                self.definition.filters,
                self.filter_states,
                audio[:active],
                values[:active],
                self.definition.sample_rate,
                backend=self.backend,
                equalizer=self.definition.equalizer,
                equalizer_coefficients=(
                    None
                    if equalizer_coefficients is None
                    else equalizer_coefficients[:active]
                ),
            )
        output = synth.route_samples(audio, self.definition.routes)
        if self.definition.filter_order == FilterOrder.before_amplitude:
            output *= amplitude[:, None]
        return output


class SampleVoiceRenderer(_SamplerVoiceRenderer):
    """A resumable file voice backed by the prepared sample traversal."""

    definition: PreparedSampleVoice
    source: SampleState

    @classmethod
    def start(
        cls,
        definition: PreparedSampleVoice,
        sample: PreparedSample,
        backend: Literal["numpy", "native"] = "numpy",
        *,
        alignment_frames: int = 0,
        variation_frames: int = 0,
    ) -> Self:
        if (
            definition.slice != sample.slice
            or definition.terminal_frame != sample.terminal_frame
            or definition.sample_rate != sample.sample_rate
        ):
            raise EngineError("Sample voice must match its prepared source")
        if len(definition.routes) != sample.samples.shape[1]:
            raise EngineError("Sample routes must map every source channel")
        return cls(
            definition=definition,
            source=SampleState.start(
                sample,
                backend=backend,
                alignment_frames=alignment_frames,
                variation_frames=variation_frames,
            ),
            backend=backend,
            filter_states=filters.initial_states(
                definition.filters, sample.samples.shape[1], len(definition.equalizer)
            ),
        )

    @property
    def complete(self) -> bool:
        source = self.source
        loop = self.definition.slice.loop
        looping = source.looping and not (
            loop is not None
            and loop.mode == LoopMode.until_release
            and self.release_frame is not None
            and self.release_frame <= self.frame_count
        )
        exhausted = source.exhaustion_frame is not None or (
            source.plays_remaining == 0
            and self.definition.terminal_frame is None
            and not self.definition.callback_loop
            and not looping
            and not source.overlap
            and not self.definition.slice.start_frame
            <= source.index
            < self.definition.slice.end_frame
        )
        return exhausted or super().complete

    def active_source_prefix(
        self, sample: PreparedSample, maximum_step: float, frames: int
    ) -> int:
        """Bound control evaluation to the traversal and next pending release."""
        state = self.source
        if state.terminal_at is not None:
            return self.active_frames(frames)
        release_now = False
        if self.release_frame is not None and not state.released:
            until_release = self.release_frame - state.frame
            release_now = until_release <= 0
            if not release_now:
                frames = min(frames, ceil(until_release))
        if self.backend == "native":
            return sample.native_traversal.active_prefix(
                state.native_state(), state.frame, release_now, maximum_step, frames
            )
        cursor = _Cursor(sample, state)
        if release_now:
            cursor.release()
        return cursor.active_prefix(state.frame, maximum_step, frames)

    def _settle_terminal_release(self, sample: PreparedSample) -> None:
        if sample.terminal_frame is not None and self.source.terminal_at is None:
            release_now = (
                self.release_frame is not None
                and self.release_frame <= self.source.frame
                and not self.source.released
            )
            frame = self.source.frame
            if self.backend == "native":
                self.source = SampleState.from_native(
                    frame,
                    sample.native_traversal.settle(
                        self.source.native_state(), frame, release_now
                    ),
                )
            else:
                cursor = _Cursor(sample, self.source)
                if release_now:
                    cursor.release()
                cursor.settle(frame)
                self.source = cursor.snapshot(frame)
        if self.source.terminal_at == self.source.frame == self.frame_count:
            time_constant = sample.terminal_release_time_constant_seconds
            assert time_constant is not None
            self.choke_release(time_constant)

    def render(
        self,
        sample: PreparedSample,
        frames: int,
        pitch_ratios: np.ndarray | None = None,
        gains: np.ndarray | None = None,
        filter_parameters: np.ndarray | None = None,
        equalizer_coefficients: np.ndarray | None = None,
    ) -> np.ndarray:
        """Render source channels through the voice envelope and explicit routes.

        Restore serialized voices with the same immutable prepared source. Pitch
        arrays replace the prepared ratio; gain arrays multiply prepared gain.
        Filter parameters have shape (active frames, filters, 2): cutoff Hz, Q.
        """
        if sample.terminal_release_time_constant_seconds is None:
            return self._render_span(
                sample,
                frames,
                pitch_ratios,
                gains,
                filter_parameters,
                equalizer_coefficients,
            )
        maximum_ratio = (
            self.definition.pitch_ratio
            if pitch_ratios is None
            else float(np.max(pitch_ratios, initial=0))
        )
        maximum_step = maximum_ratio * sample.native_rate
        output = np.zeros((frames, len(self.definition.routes[0])))
        offset = 0
        while offset < frames and not self.complete:
            self._settle_terminal_release(sample)
            count = self.active_source_prefix(
                sample, maximum_step, self.active_frames(frames - offset)
            )
            if count == 0:
                break
            span = slice(offset, offset + count)
            output[span] = self._render_span(
                sample,
                count,
                None if pitch_ratios is None else pitch_ratios[span],
                None if gains is None else gains[span],
                None if filter_parameters is None else filter_parameters[span],
                None
                if equalizer_coefficients is None
                else equalizer_coefficients[span],
            )
            offset += count
        self.frame_count += frames - offset
        return output

    def _render_span(
        self,
        sample: PreparedSample,
        frames: int,
        pitch_ratios: np.ndarray | None,
        gains: np.ndarray | None,
        filter_parameters: np.ndarray | None,
        equalizer_coefficients: np.ndarray | None,
    ) -> np.ndarray:
        count = self.active_frames(frames)
        fade = None if self.modal_state else self._fade_curve(frames)
        values = filters.parameters(
            self.definition.filters,
            self.definition.sample_rate,
            count,
            None if filter_parameters is None else filter_parameters[:count],
            self.frame_count,
            backend=self.backend,
        )
        if count and self.backend == "native":
            from . import native_sample

            output, self.source, memory = native_sample.render(
                sample,
                self.source,
                pitch_steps(
                    sample,
                    self.source,
                    np.full(count, self.definition.pitch_ratio)
                    if pitch_ratios is None
                    else pitch_ratios[:count],
                    self.release_frame,
                    self.backend,
                ),
                self.release_frame,
                self.definition.gain,
                np.ones(count) if gains is None else gains[:count],
                self.amplitude_spans(count),
                np.asarray(self.definition.routes, dtype=np.float64),
                frames,
                filters.native_inputs(
                    self.definition.filters,
                    self.filter_states,
                    values,
                    self.definition.sample_rate,
                    self.definition.equalizer,
                    None
                    if equalizer_coefficients is None
                    else equalizer_coefficients[:count],
                ),
                self.definition.filter_order == FilterOrder.after_amplitude,
            )
            self.filter_states = filters.restored_states(memory)
            if fade is not None:
                output *= fade[:, None]
            self.frame_count += frames
            return output
        output = np.zeros((frames, len(self.definition.routes[0])))
        if count:
            end_fades = np.ones(count)
            audio, self.source = sample_frames(
                sample,
                self.source,
                np.full(count, self.definition.pitch_ratio)
                if pitch_ratios is None
                else pitch_ratios[:count],
                self.release_frame,
                end_fades=end_fades,
            )
            active = (
                count
                if self.source.exhaustion_frame is None
                else max(0, min(count, self.source.exhaustion_frame - self.frame_count))
            )
            output[:count] = self._process_audio(
                audio,
                active,
                values,
                None if gains is None else gains[:count],
                equalizer_coefficients,
            )
            output[:count] *= end_fades[:, None]
        if fade is not None:
            output *= fade[:, None]
        self.frame_count += frames
        return output


class GeneratedVoiceRenderer(_SamplerVoiceRenderer):
    """A continuous source with resumable oscillator and voice state."""

    definition: PreparedGeneratedVoice
    oscillator: synth.OscillatorState
    grain_voice: granular.GrainVoice | None = Field(
        default=None, exclude_if=lambda v: v is None
    )
    unison_oscillators: list[synth.OscillatorState] = Field(
        default_factory=list, exclude_if=lambda v: not v
    )
    partial_oscillators: list[synth.OscillatorState] = Field(
        default_factory=list, exclude_if=lambda v: not v
    )
    modulator: synth.OscillatorState | None = Field(
        default=None, exclude_if=lambda v: v is None
    )

    @model_validator(mode="after")
    def oscillator_count(self) -> Self:
        source = self.definition.generator
        if (self.grain_voice is not None) != isinstance(source, GranularSource):
            raise EngineError("Granular state does not match the voice source")
        count = len(source.voices) - 1 if isinstance(source, UnisonSource) else 0
        partial_count = (
            len(source.partials) - 1 if isinstance(source, PartialsSource) else 0
        )
        if len(self.partial_oscillators) != partial_count:
            raise EngineError("Partial count does not match oscillator state")
        if len(self.unison_oscillators) != count or (
            (self.modulator is not None) != isinstance(source, OscillatorPairSource)
        ):
            raise EngineError("Generated voice has incompatible oscillator state")
        return self

    @classmethod
    def start(
        cls, definition: PreparedGeneratedVoice, backend: Literal["numpy", "native"]
    ) -> Self:
        generator = definition.generator
        phase = definition.oscillator_phase_cycles
        if phase is None:
            phase = (
                generator.phase_cycles
                if isinstance(generator, PitchedGeneratedSource)
                else 0.0
            )
        if isinstance(generator, PartialsSource):
            phase = generator.partials[0].phase_cycles
        position = (phase * definition.sample_rate) % definition.sample_rate
        return cls(
            definition=definition,
            oscillator=synth.OscillatorState(position=position),
            grain_voice=granular.GrainVoice()
            if isinstance(generator, GranularSource)
            else None,
            partial_oscillators=[
                synth.OscillatorState(position=p.phase_cycles * definition.sample_rate)
                for p in generator.partials[1:]
            ]
            if isinstance(generator, PartialsSource)
            else [],
            unison_oscillators=[
                synth.OscillatorState(position=position) for _ in generator.voices[1:]
            ]
            if isinstance(generator, UnisonSource)
            else [],
            modulator=synth.OscillatorState(position=position)
            if isinstance(generator, OscillatorPairSource)
            else None,
            backend=backend,
            filter_states=filters.initial_states(
                definition.filters, len(definition.routes), len(definition.equalizer)
            ),
        )

    def render(
        self,
        frames: int,
        pitch_ratios: np.ndarray,
        gains: np.ndarray,
        filter_parameters: np.ndarray,
        equalizer_coefficients: np.ndarray | None,
        *,
        pair_detune: np.ndarray | None = None,
        pair_depth_scale: np.ndarray | None = None,
        bank: _native.Wavetable | None = None,
        scan: np.ndarray | None = None,
        residual: tuple[np.ndarray, int] | None = None,
        grain_recording: tuple[np.ndarray, int] | None = None,
        grain_values: dict[tuple[str, str], np.ndarray] | None = None,
        grain_capacity: int = 0,
    ) -> np.ndarray:
        count = self.active_frames(frames)
        output = np.zeros((frames, len(self.definition.routes[0])))
        if count:
            rate = self.definition.sample_rate
            generator = self.definition.generator
            if isinstance(generator, PitchedGeneratedSource):
                reference = self.definition.reference_pitch_hz
                assert reference is not None
                with np.errstate(over="ignore", under="ignore"):
                    frequencies = pitch_ratios[:count] * reference
                waveform = (
                    "sine"
                    if isinstance(generator, (SineSource, WavetableSource))
                    else generator.waveform
                )
                if isinstance(generator, WavetableSource):
                    if bank is None:
                        raise EngineError("Missing wavetable cycles")
                    samples, (position, error) = bank.render(
                        (self.oscillator.position, self.oscillator.error),
                        frequencies,
                        np.full(count, generator.scan, dtype=float)
                        if scan is None
                        else scan[:count],
                        rate,
                    )
                    self.oscillator = synth.OscillatorState(
                        position=position, error=error
                    )
                    audio = samples[:, None]
                elif isinstance(generator, UnisonSource):
                    audio = np.zeros((count, 2))
                    states = []
                    for component, state in zip(
                        generator.voices,
                        [self.oscillator, *self.unison_oscillators],
                        strict=True,
                    ):
                        with np.errstate(over="ignore", under="ignore"):
                            tuned = frequencies * 2 ** (component.detune_cents / 1200)
                        samples, state = _periodic_samples(
                            waveform, state, tuned, rate, self.backend
                        )
                        audio[:, 0] += samples * component.left_gain
                        audio[:, 1] += samples * component.right_gain
                        states.append(state)
                    self.oscillator, *self.unison_oscillators = states
                elif isinstance(generator, OscillatorPairSource):
                    audio = self._oscillator_pair(
                        generator,
                        frequencies,
                        rate,
                        pair_detune[:count] if pair_detune is not None else 0.0,
                        pair_depth_scale[:count]
                        if pair_depth_scale is not None
                        else 1.0,
                    )
                else:
                    samples, self.oscillator = _periodic_samples(
                        waveform, self.oscillator, frequencies, rate, self.backend
                    )
                    audio = samples[:, None]
            elif isinstance(generator, GranularSource):
                if self.grain_voice is None or grain_recording is None:
                    raise EngineError("Missing granular voice or recording")
                audio = self.grain_voice.render(
                    generator,
                    grain_recording,
                    rate,
                    pitch_ratios[:count],
                    grain_values or {},
                    grain_capacity,
                    self.backend,
                )[:, None]
            elif isinstance(generator, PartialsSource):
                audio = self._partials(generator, pitch_ratios[:count], residual)
            elif isinstance(generator, NoiseSource):
                key = self.definition.noise_key
                assert key is not None
                audio = _native.sampler_noise_samples(
                    generator.distribution,
                    generator.peak,
                    key,
                    self.frame_count,
                    count,
                    generator.stereo,
                )
            else:
                audio = np.zeros((count, 1))
            values = filters.parameters(
                self.definition.filters,
                rate,
                count,
                filter_parameters[:count],
                self.frame_count,
                backend=self.backend,
            )
            output[:count] = self._process_audio(
                audio, count, values, gains[:count], equalizer_coefficients
            )
        if not self.modal_state and (fade := self._fade_curve(frames)) is not None:
            output *= fade[:, None]
        self.frame_count += frames
        return output

    def _partials(
        self,
        generator: PartialsSource,
        ratios: np.ndarray,
        residual: tuple[np.ndarray, int] | None,
    ) -> np.ndarray:
        rate = self.definition.sample_rate
        ages = self.frame_count + np.arange(len(ratios), dtype=float)
        clock = ages * generator.frame_rate_hz / rate
        audio = np.zeros(len(ratios))
        states = [self.oscillator, *self.partial_oscillators]
        for i, partial in enumerate(generator.partials):
            hz = ratios * partial.frequency_hz
            samples, states[i] = _periodic_samples(
                "sine", states[i], hz, rate, self.backend
            )
            amplitude = np.interp(
                clock,
                [p.frame for p in partial.amplitude],
                [p.value for p in partial.amplitude],
            )
            samples[hz >= rate / 2] = 0
            audio += samples * partial.gain * amplitude
        self.oscillator, *self.partial_oscillators = states
        if residual is not None:
            values, native_rate = residual
            positions = ages * native_rate / rate
            active = positions < len(values)
            index = positions[active].astype(np.intp)
            left = values[index]
            right = values[np.minimum(index + 1, len(values) - 1)]
            audio[active] += left + (positions[active] - index) * (right - left)
        return audio[:, None]

    def _oscillator_pair(
        self,
        source: OscillatorPairSource,
        frequencies: np.ndarray,
        rate: int,
        detune: np.ndarray | float,
        depth_scale: np.ndarray | float,
    ) -> np.ndarray:
        assert self.modulator is not None
        with np.errstate(over="ignore", under="ignore"):
            tuned = (
                frequencies
                * 2 ** (source.modulator_detune_cents / 1200)
                * np.exp2(detune / 1200)
            )
        values, modulator = _periodic_samples(
            source.waveform, self.modulator, tuned, rate, self.backend
        )
        values *= source.depth * depth_scale
        fm = source.mode == "frequency"
        with np.errstate(over="ignore", under="ignore"):
            carrier = frequencies * (1 + values) if fm else frequencies
        samples, oscillator = _periodic_samples(
            source.waveform, self.oscillator, carrier, rate, self.backend, signed=fm
        )
        self.oscillator, self.modulator = oscillator, modulator
        if not fm:
            samples *= values
        return (
            np.repeat(samples[:, None], 2, axis=1)
            if source.stereo
            else samples[:, None]
        )


def _periodic_samples(
    waveform: Literal["sine", "triangle", "square", "saw"],
    state: synth.OscillatorState,
    frequencies: np.ndarray,
    rate: int,
    backend: Literal["numpy", "native"],
    *,
    signed: bool = False,
) -> tuple[np.ndarray, synth.OscillatorState]:
    if signed and not np.all(np.isfinite(frequencies)):
        raise EngineError("Generated FM carrier frequencies must be finite")
    if not signed and not np.all(np.isfinite(frequencies) & (frequencies > 0)):
        label = "sine" if waveform == "sine" else "band-limited"
        raise EngineError(f"Generated {label} frequencies must be positive and finite")
    if waveform == "sine":
        return synth.oscillator_samples(_SINE, state, frequencies, rate, backend)
    samples, (position, error) = _native.band_limited_samples(
        waveform, (state.position, state.error), frequencies, rate, signed=signed
    )
    return samples, synth.OscillatorState(position=position, error=error)


def sample_frames(
    definition: PreparedSample,
    state: SampleState,
    pitch_ratios: np.ndarray,
    release_frame: Fraction | None = None,
    backend: Literal["numpy", "native"] = "numpy",
    end_fades: np.ndarray | None = None,
) -> tuple[np.ndarray, SampleState]:
    """Read, then advance for each ratio; return audio and independent next state.

    release_frame is the effective voice-relative release coordinate, after uFor
    sustain and the voice's minimum hold. An enclosing voice handles envelopes,
    gain, routing and stop. Ratios already contain resolved tuning, but not the
    native/output rate factor. One-shot key-release policy belongs to uFor.
    An optional NumPy end_fades output receives final gains separately so a
    voice can apply them after its filters; otherwise they multiply the audio.
    """
    steps = pitch_steps(definition, state, pitch_ratios, release_frame, backend)
    if end_fades is not None and (backend != "numpy" or end_fades.shape != steps.shape):
        raise EngineError("End fade output requires a matching NumPy frame vector")
    if backend == "native":
        from . import native_sample

        count = len(steps)
        audio, state, _ = native_sample.render(
            definition,
            state,
            steps,
            release_frame,
            1,
            np.ones(count),
            np.array([[0, count, 1, 0, 0, 1, 0, 0]], dtype=np.float64),
            np.eye(definition.samples.shape[1]),
            count,
        )
        return audio, state
    if backend != "numpy":
        raise EngineError(f"Unknown sampler backend: {backend}")

    # A local mutable cursor avoids constructing a Pydantic model at every knot.
    cursor = _Cursor(definition, state)
    output = np.zeros((len(steps), definition.samples.shape[1]), dtype=np.float64)
    release_at, release_offset = (
        (None, 0) if release_frame is None else divmod(release_frame, 1)
    )
    has_end_fade = definition.end_fade_seconds != 0
    for i, raw_step in enumerate(steps):
        if cursor.exhaustion_frame is not None:
            break
        frame = state.frame + i
        step = float(raw_step)
        if release_at == frame and not release_offset:
            cursor.release()
        cursor.settle(frame)
        if cursor.exhaustion_frame is not None:
            break
        end_gain = cursor.end_gain(frame, step) if has_end_fade else 1.0
        if cursor.exhaustion_frame is not None:
            break
        if end_fades is not None:
            end_fades[i] = end_gain
        output[i] = cursor.interpolate(frame)
        if end_fades is None and end_gain != 1.0:
            output[i] *= end_gain
        if release_at == frame and release_offset:
            cursor.validate_repeat_step(step)
            # Multiply the rational time before converting to float. Rounding
            # time first can put an exactly coincident release past a turn.
            before = Fraction(step) * release_offset
            cursor.advance(float(before), frame + 1)
            if cursor.exhaustion_frame is None:
                cursor.release()
                cursor.settle(frame + 1)
                cursor.advance(float(Fraction(step) - before), frame + 1)
        else:
            cursor.advance(step, frame + 1)
    return output, cursor.snapshot(state.frame + len(steps))


def pitch_steps(
    definition: PreparedSample,
    state: SampleState,
    pitch_ratios: np.ndarray,
    release_frame: Fraction | None,
    backend: Literal["numpy", "native"] = "numpy",
) -> np.ndarray:
    """Validate control inputs and convert ratios to output-rate cursor units."""
    if pitch_ratios.ndim != 1 or not np.all(
        np.isfinite(pitch_ratios) & (pitch_ratios > 0)
    ):
        raise EngineError("Sample pitch ratios must be a positive finite vector")
    if release_frame is not None and release_frame < state.frame and not state.released:
        raise EngineError("Sample release cannot precede the current cursor")
    if backend == "native":
        from . import _native

        try:
            return _native.sample_steps(
                np.asarray(pitch_ratios, dtype=np.float64), definition.native_rate
            )
        except ValueError as error:
            raise EngineError(
                "Sample rate-adjusted pitch steps must be finite"
            ) from error
    with np.errstate(over="ignore"):
        steps = pitch_ratios.astype(np.float64) * definition.native_rate
    if not np.all(np.isfinite(steps)):
        raise EngineError("Sample rate-adjusted pitch steps must be finite")
    return steps


class _Cursor:
    def __init__(self, definition: PreparedSample, state: SampleState) -> None:
        self.definition = definition
        self.selection = definition.playback_slice
        loop = self.selection.loop
        self.overlap_width = 0
        self.pre_entry_width = 0
        if loop is not None:
            if loop.crossfade_mode == LoopCrossfadeMode.pre_entry:
                self.pre_entry_width = loop.crossfade_frames
            else:
                self.overlap_width = loop.crossfade_frames
        self.index = state.index
        self.position = state.position
        self.error = state.error
        self.direction = state.direction
        self.looping = state.looping
        self.overlap = state.overlap
        self.released = state.released
        self.exhaustion_frame = state.exhaustion_frame
        self.repeats_remaining = state.repeats_remaining
        self.plays_remaining = state.plays_remaining
        self.end_fade_at = state.end_fade_at
        self.terminal_at = state.terminal_at
        self.directional_start = (
            definition.slice.start_frame
            if self.direction == 1
            else definition.slice.end_frame - 1
        )
        self.end_hold_entry = None
        if definition.end_hold_release_time_constant_seconds is not None:
            self.end_hold_entry = (
                definition.slice.end_frame - 2
                if self.direction == 1
                else definition.slice.start_frame + 1
            )
        self.linear_lookahead = (
            loop is None
            and definition.terminal_frame is None
            and self.end_hold_entry is None
            and definition.repeat_span_frames is None
        )

    def snapshot(self, frame: int) -> SampleState:
        return SampleState(
            frame=frame,
            index=self.index,
            position=self.position,
            error=self.error,
            direction=self.direction,
            looping=self.looping,
            overlap=self.overlap,
            released=self.released,
            exhaustion_frame=self.exhaustion_frame,
            repeats_remaining=self.repeats_remaining,
            plays_remaining=self.plays_remaining,
            end_fade_at=self.end_fade_at,
            terminal_at=self.terminal_at,
        )

    def remaining(self) -> float | None:
        if self.terminal_at is not None:
            return None
        selection = self.selection
        length = selection.end_frame - selection.start_frame
        if (span := self.definition.repeat_span_frames) is not None:
            final_distance = length if self.end_hold_entry is None else length - 2
            phase = self.direction * (self.index - self.directional_start)
            return (
                span * self.plays_remaining
                + final_distance
                - phase
                - self.position / self.definition.sample_rate
            )
        if (entry := self.active_terminal_entry) is not None:
            return (
                self.direction * (entry - self.index)
                - self.position / self.definition.sample_rate
            )
        if self.definition.terminal_frame is not None and (
            self.overlap or self.repeats_remaining is not None
        ):
            boundary, _ = self.boundary()
            return (
                self.direction * (boundary - self.index)
                - self.position / self.definition.sample_rate
            )
        loop = selection.loop
        mirror = self.definition.playback.direction == Direction.mirror
        distance = (
            selection.end_frame - self.index
            if self.direction == 1
            else self.index - selection.start_frame + 1
        )
        if loop is not None and (self.looping or self.overlap):
            repeats = self.repeats_remaining if self.looping else 0
            if repeats is None:
                return None
            length = loop.end_frame - loop.start_frame
            if mirror and repeats:
                boundary = (
                    loop.end_frame - 1 if self.direction == 1 else loop.start_frame
                )
                direction = self.direction * (-1 if repeats % 2 else 1)
                last = loop.end_frame - 1 if direction == -1 else loop.start_frame
                tail = (
                    selection.end_frame - last
                    if direction == 1
                    else last - selection.start_frame + 1
                )
                distance = (
                    self.direction * (boundary - self.index)
                    + (repeats - 1) * (length - 1)
                    + tail
                )
            elif not mirror:
                distance += (repeats + int(self.overlap)) * (
                    length - self.overlap_width
                )
        elif mirror and loop is None and self.direction == 1:
            distance += selection.end_frame - selection.start_frame - 1
        distance += self.plays_remaining * (2 * length - 1 if mirror else length)
        return distance - self.position / self.definition.sample_rate

    def end_gain(self, frame: int, step: float) -> float:
        duration = self.definition.end_fade_seconds * self.definition.sample_rate
        if duration == 0:
            return 1.0
        if self.end_fade_at is None:
            remaining = self.remaining()
            if (
                remaining is not None
                and remaining * self.definition.sample_rate / step <= duration
            ):
                self.end_fade_at = frame
        gain = (
            1.0
            if self.end_fade_at is None
            else max(0.0, 1 - (frame - self.end_fade_at) / duration)
        )
        if gain == 0:
            self.exhaustion_frame = frame
        return gain

    def active_prefix(self, frame: int, maximum_step: float, frames: int) -> int:
        self.settle(frame)
        if self.exhaustion_frame is not None:
            return 0
        rate = self.definition.sample_rate
        duration = self.definition.end_fade_seconds * rate
        if duration and self.end_fade_at is not None:
            frames = min(frames, max(0, ceil(duration) - (frame - self.end_fade_at)))
        distance = self.remaining()
        if distance is None:
            return frames
        if not isfinite(maximum_step) or maximum_step <= 0:
            return min(frames, 1)
        horizon = (distance * rate + min(self.error, 0)) / maximum_step
        known = int(np.nextafter(horizon, -np.inf)) if horizon > 0 else 0
        return min(frames, max(1, known))

    def take_repeat(self) -> bool:
        if self.repeats_remaining == 0:
            self.looping = False
            return False
        if self.repeats_remaining is not None:
            self.repeats_remaining -= 1
        return True

    def release(self) -> None:
        self.released = True
        loop = self.selection.loop
        if loop is not None and loop.mode == LoopMode.until_release:
            self.looping = False

    def settle(self, frame: int) -> None:
        if self.exhaustion_frame is not None or self.terminal_at is not None:
            return
        if (span := self.pending_repeat_span) is not None:
            if self.direction * (self.index - self.directional_start) < span:
                return
            self.index -= self.direction * span
            self.plays_remaining -= 1
            if self.plays_remaining:
                return
        if (
            self.end_hold_entry is not None
            and self.direction * (self.index - self.end_hold_entry) >= 0
        ):
            self.index = self.end_hold_entry + self.direction
            self.position = self.error = 0
            self.terminal_at = frame
            return
        selection = self.selection
        loop = selection.loop
        mirror = self.definition.playback.direction == Direction.mirror
        if loop is not None:
            if self.overlap:
                if self.direction == 1 and self.index == loop.end_frame:
                    self.index = loop.start_frame + self.overlap_width
                    self.overlap = False
                elif self.direction == -1 and self.index == loop.start_frame - 1:
                    self.index = loop.end_frame - 1 - self.overlap_width
                    self.overlap = False
            elif self.looping:
                if mirror:
                    if (
                        self.direction == 1
                        and self.index == loop.end_frame - 1
                        and self.take_repeat()
                    ):
                        self.direction = -1
                    elif (
                        self.direction == -1
                        and self.index == loop.start_frame
                        and self.take_repeat()
                    ):
                        self.direction = 1
                elif self.overlap_width:
                    self.overlap = (
                        self.index
                        == (
                            loop.end_frame - self.overlap_width
                            if self.direction == 1
                            else loop.start_frame + self.overlap_width - 1
                        )
                        and self.take_repeat()
                    )
                elif self.definition.loop_points is not None:
                    excess = (
                        self.index - loop.end_frame
                        if self.direction == 1
                        else loop.start_frame - 1 - self.index
                    )
                    if excess >= 0:
                        length = loop.end_frame - loop.start_frame
                        wraps = excess // length + 1
                        allowed = wraps
                        if self.repeats_remaining is not None:
                            allowed = min(wraps, self.repeats_remaining)
                            self.repeats_remaining -= allowed
                            if allowed < wraps:
                                self.looping = False
                        self.index -= self.direction * allowed * length
                elif (
                    self.direction == 1
                    and self.index == loop.end_frame
                    and self.take_repeat()
                ):
                    self.index = loop.start_frame
                elif (
                    self.direction == -1
                    and self.index == loop.start_frame - 1
                    and self.take_repeat()
                ):
                    self.index = loop.end_frame - 1
        elif (
            mirror
            and self.direction == 1
            and self.index == selection.end_frame - 1
            and selection.end_frame - selection.start_frame > 1
        ):
            self.direction = -1
        if (
            terminal := self.definition.terminal_frame
        ) is not None and not self.overlap:
            if self.repeats_remaining == 0:
                self.looping = False
            if not self.looping and self.direction * (terminal - self.index) <= 1:
                self.index = terminal
                self.position = self.error = 0
                self.terminal_at = frame
                return
        if not selection.start_frame <= self.index < selection.end_frame:
            if self.plays_remaining:
                self.plays_remaining -= 1
                backward = self.definition.playback.direction == Direction.backward
                self.direction = -1 if backward else 1
                self.index = (
                    selection.end_frame - 1 if backward else selection.start_frame
                )
                return
            self.exhaustion_frame = frame
            self.position = self.error = 0

    def read(self) -> np.ndarray:
        audio = self.definition.samples
        loop = self.selection.loop
        if not self.overlap:
            return audio[self.index]
        assert loop is not None
        if self.direction == 1:
            offset = self.index - (loop.end_frame - self.overlap_width)
            incoming = loop.start_frame + offset
        else:
            offset = loop.start_frame + self.overlap_width - 1 - self.index
            incoming = loop.end_frame - 1 - offset
        weight = offset / (self.overlap_width - 1)
        return (1 - weight) * audio[self.index] + weight * audio[incoming]

    def interpolate(self, frame: int) -> np.ndarray:
        fraction = self.position / self.definition.sample_rate
        if (blended := self.pre_entry_read(fraction)) is not None:
            return blended
        first = self.read()
        if not fraction:
            return first
        next_index = self.index + self.direction
        if (
            self.linear_lookahead
            and self.selection.start_frame <= next_index < self.selection.end_frame
        ):
            return first + fraction * (self.definition.samples[next_index] - first)
        # Lookahead cannot commit a transition a later release might cancel.
        following = copy(self)
        following.index = next_index
        following.position = 0
        if self.active_terminal_entry is None and self.pending_repeat_span is None:
            following.settle(frame)
        if following.exhaustion_frame is not None:
            return first
        return first + fraction * (following.read() - first)

    def pre_entry_read(self, fraction: float) -> np.ndarray | None:
        width = self.pre_entry_width
        if not width or not self.looping or self.repeats_remaining == 0:
            return None
        selection = self.selection
        loop = selection.loop
        assert loop is not None
        if not loop.start_frame <= self.index < loop.end_frame:
            return None
        if self.direction == 1:
            distance = loop.end_frame - self.index
            incoming = loop.start_frame - distance
        else:
            distance = self.index - loop.start_frame + 1
            incoming = loop.end_frame - 1 + distance
        if distance > width:
            return None
        audio = self.definition.samples
        outgoing_sample, incoming_sample = audio[self.index], audio[incoming]
        if fraction:
            outgoing_next = min(
                max(self.index + self.direction, selection.start_frame),
                selection.end_frame - 1,
            )
            outgoing_sample = outgoing_sample + fraction * (
                audio[outgoing_next] - outgoing_sample
            )
            incoming_sample = incoming_sample + fraction * (
                audio[incoming + self.direction] - incoming_sample
            )
        weight = (1 - cos(pi * (width - distance + fraction) / width)) * 0.5
        return (1 - weight) * outgoing_sample + weight * incoming_sample

    def advance(self, step: float, frame: int) -> None:
        if self.exhaustion_frame is not None or self.terminal_at is not None:
            return
        self.validate_repeat_step(step)
        increment = step - self.error
        total = self.position + increment
        self.error = (total - self.position) - increment
        whole, self.position = divmod(total, self.definition.sample_rate)
        count = int(whole)
        while count:
            if self.plays_remaining and self.definition.repeat_span_frames is None:
                length = (
                    self.definition.slice.end_frame - self.definition.slice.start_frame
                )
                period = (
                    2 * length - 1
                    if self.definition.playback.direction == Direction.mirror
                    else length
                )
                skipped = min((count - 1) // period, self.plays_remaining)
                self.plays_remaining -= skipped
                count -= skipped * period
            boundary, period = self.boundary()
            # Skip complete repetitions but retain the last one. Its final
            # boundary may coincide exactly with a not-yet-delivered release.
            if period:
                skipped = max(0, (count - 1) // period)
                traversals = (
                    2 if self.definition.playback.direction == Direction.mirror else 1
                )
                if self.repeats_remaining is not None:
                    skippable = max(
                        0,
                        self.repeats_remaining
                        - int(self.definition.terminal_frame is not None),
                    )
                    skipped = min(skipped, skippable // traversals)
                    self.repeats_remaining -= skipped * traversals
                count -= skipped * period
                if skipped and self.repeats_remaining == 0:
                    self.looping = False
                    continue
            move = min(count, self.direction * (boundary - self.index))
            self.index += self.direction * move
            count -= move
            if (
                count
                or self.position
                or self.active_terminal_entry is not None
                or self.pending_repeat_span is not None
            ):
                self.settle(frame)
                if self.exhaustion_frame is not None or self.terminal_at is not None:
                    return

    def boundary(self) -> tuple[int, int]:
        if (span := self.pending_repeat_span) is not None:
            return self.directional_start + self.direction * span, 0
        if (entry := self.active_terminal_entry) is not None:
            return (
                self.index if self.direction * (entry - self.index) < 0 else entry
            ), 0
        selection = self.selection
        loop = selection.loop
        mirror = self.definition.playback.direction == Direction.mirror
        if loop is not None and (self.looping or self.overlap):
            length = loop.end_frame - loop.start_frame
            period = 0
            if mirror:
                if loop.start_frame <= self.index < loop.end_frame:
                    period = 2 * (length - 1)
                return (
                    loop.end_frame - 1 if self.direction == 1 else loop.start_frame,
                    period,
                )
            overlap = self.overlap_width
            if self.direction == 1:
                if (
                    self.looping
                    and loop.start_frame + overlap <= self.index < loop.end_frame
                ):
                    period = length - overlap
                return loop.end_frame - (0 if self.overlap else overlap), period
            if (
                self.looping
                and loop.start_frame <= self.index < loop.end_frame - overlap
            ):
                period = length - overlap
            return loop.start_frame - 1 + (0 if self.overlap else overlap), period
        if (
            mirror
            and loop is None
            and self.direction == 1
            and selection.end_frame - selection.start_frame > 1
        ):
            return selection.end_frame - 1, 0
        return (
            selection.end_frame if self.direction == 1 else selection.start_frame - 1,
            0,
        )

    @property
    def active_terminal_entry(self) -> int | None:
        if self.end_hold_entry is not None:
            return self.end_hold_entry
        if (
            not self.looping
            and not self.overlap
            and self.definition.terminal_frame is not None
        ):
            return self.definition.terminal_frame - self.direction
        return None

    @property
    def pending_repeat_span(self) -> int | None:
        return self.definition.repeat_span_frames if self.plays_remaining else None

    def validate_repeat_step(self, step: float) -> None:
        if (span := self.pending_repeat_span) is not None and (
            step / self.definition.sample_rate > span
        ):
            raise EngineError(
                "One output tick cannot advance farther than the explicit repeat span"
            )
