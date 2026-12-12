"""Check processor memory against the prepared graph before restoring it."""

from __future__ import annotations

from math import isfinite
from typing import TYPE_CHECKING

import numpy as np
from ufor import audio_effects

from . import (
    captured_buffer,
    convolution,
    dynamic_eq,
    limiter,
    lofi,
    looper,
    multiband,
    octave,
    oversampled_compressor,
    oversampled_gate,
    peak_follower_limiter,
    pitch_tracker,
    rectifier,
    spectral_blur,
    spectral_delay,
    spectral_freeze,
    spectral_morph,
    spectral_transform,
    sympathetic_strings,
)
from .synth import EngineError
from .transient import TransientState

if TYPE_CHECKING:
    from .effects import EffectSnapshot, PreparedEffects


def validate_snapshot(
    definition: PreparedEffects,
    snapshot: EffectSnapshot,
    resonant_tunings: dict[str, tuple[int, float]],
) -> None:
    if (
        snapshot.definition != definition.definition
        or snapshot.sample_rate != definition.sample_rate
        or snapshot.tempo_map != definition.tempo_map
        or snapshot.audio_digests != definition.audio_digests
    ):
        raise EngineError("Snapshot belongs to different prepared effects")
    layouts = definition.layouts
    for processor in definition.definition.processors:
        if isinstance(processor, audio_effects.HysteresisDistortion):
            memory = snapshot.processors[processor.name].hysteresis_distortion
            width = definition.hysteresis_distortion_kernels[processor.name].state_width
            if (
                memory is None
                or len(memory) != len(layouts[processor.name])
                or any(len(row) != width for row in memory)
            ):
                raise EngineError("Invalid hysteresis distortion snapshot")
        if isinstance(processor, audio_effects.Rectifier):
            memory = snapshot.processors[processor.name].rectifier
            if (
                memory is None
                or len(memory) != len(layouts[processor.name])
                or any(len(row) != rectifier.STATE_WIDTH for row in memory)
            ):
                raise EngineError("Invalid rectifier snapshot")
        if isinstance(processor, audio_effects.ModalBank):
            memory = snapshot.processors[processor.name].modal_bank
            if (
                memory is None
                or len(memory)
                != len(layouts[processor.name]) * len(processor.bank.modes)
                or any(len(m) != 2 for m in memory)
            ):
                raise EngineError("Invalid modal bank snapshot")
        if isinstance(processor, audio_effects.SympatheticStrings):
            memory = snapshot.processors[processor.name].sympathetic_strings
            if (
                memory is None
                or len(memory)
                != len(definition.sympathetic_strings_settings[processor.name])
                or any(len(row) != sympathetic_strings.STATE_WIDTH for row in memory)
            ):
                raise EngineError("Invalid sympathetic strings snapshot")
        if isinstance(processor, audio_effects.OversampledCompressor):
            memory = snapshot.processors[processor.name].oversampled_compressor
            if (
                memory is None
                or len(memory) != len(layouts[processor.name])
                or any(len(row) != oversampled_compressor.STATE_WIDTH for row in memory)
            ):
                raise EngineError("Invalid oversampled compressor snapshot")
        if isinstance(processor, audio_effects.OversampledGate):
            memory = snapshot.processors[processor.name].oversampled_gate
            if (
                memory is None
                or len(memory) != len(layouts[processor.name])
                or any(
                    len(row) != oversampled_gate.STATE_WIDTH
                    or row[-2] not in (0, 1)
                    or not (row[-1].is_integer() and 0 <= row[-1] < 2**31)
                    for row in memory
                )
            ):
                raise EngineError("Invalid oversampled gate snapshot")
        if isinstance(processor, audio_effects.PeakFollowerLimiter):
            memory = snapshot.processors[processor.name].peak_follower_limiter
            if (
                memory is None
                or len(memory) != len(layouts[processor.name])
                or any(len(row) != peak_follower_limiter.STATE_WIDTH for row in memory)
            ):
                raise EngineError("Invalid peak follower limiter snapshot")
        if isinstance(processor, audio_effects.AutoPan):
            phase = snapshot.processors[processor.name].auto_pan_phase
            if phase is None or not 0 <= np.float32(phase) < 1:
                raise EngineError("Invalid auto-pan snapshot")
        if isinstance(processor, audio_effects.Lofi):
            memory = snapshot.processors[processor.name].lofi
            if (
                memory is None
                or len(memory) != len(layouts[processor.name])
                or any(
                    len(row) != lofi.STATE_WIDTH or not 0 <= row[-1] < 1
                    for row in memory
                )
            ):
                raise EngineError("Invalid LoFi snapshot")
        if isinstance(processor, audio_effects.Equalizer):
            memory = snapshot.processors[processor.name].filter_states
            channels = len(layouts[processor.name])
            if len(memory) != len(processor.bands) or any(
                len(b.integrators) != channels
                or any(
                    len(row) != 2 or not all(map(isfinite, row))
                    for row in b.integrators
                )
                for b in memory
            ):
                raise EngineError("Invalid equalizer snapshot")
            continue
        if isinstance(processor, audio_effects.DynamicEQ):
            state = snapshot.processors[processor.name]
            dynamic_eq.validate_state(
                state.filter_states,
                state.reduction_db,
                len(layouts[processor.name]),
            )
            continue
        if isinstance(processor, audio_effects.MultibandCompressor):
            state = snapshot.processors[processor.name].multiband
            if state is None:
                raise EngineError("Missing multiband snapshot")
            multiband.validate_state(state, len(layouts[processor.name]))
            continue
        if isinstance(processor, audio_effects.CapturedBuffer):
            state = snapshot.processors[processor.name].captured_buffer
            if state is None:
                raise EngineError("Missing captured buffer snapshot")
            captured_buffer.validate_state(
                state,
                captured_buffer.window_frames(
                    processor.window_seconds, definition.sample_rate
                ),
                len(layouts[processor.name]),
                processor.mode,
                processor.maximum_pending_actions,
                snapshot.frame,
            )
            continue
        if isinstance(processor, audio_effects.Looper):
            state = snapshot.processors[processor.name].looper
            if state is None:
                raise EngineError("Missing looper snapshot")
            looper.validate_state(
                state,
                looper.recording_frames(
                    processor.maximum_recording_seconds, definition.sample_rate
                ),
                len(layouts[processor.name]),
                processor.maximum_pending_actions,
                snapshot.frame,
            )
            continue
        if isinstance(processor, audio_effects.SpectralFreeze):
            state = snapshot.processors[processor.name].spectral_freeze
            if state is None:
                raise EngineError("Missing spectral freeze snapshot")
            spectral_freeze.validate_state(
                state, len(layouts[processor.name]), snapshot.frame
            )
            continue
        if isinstance(processor, audio_effects.SpectralBlur):
            state = snapshot.processors[processor.name].spectral_blur
            if state is None:
                raise EngineError("Missing spectral blur snapshot")
            spectral_blur.validate_state(
                state,
                len(layouts[processor.name]),
                snapshot.frame,
                processor.time_hops,
            )
            continue
        if isinstance(processor, audio_effects.TransientShaper):
            state = snapshot.processors[processor.name].transient
            if state is None:
                raise EngineError("Missing transient shaper snapshot")
            TransientState.model_validate(state.model_dump())
            continue
        if isinstance(processor, audio_effects.Limiter):
            state = snapshot.processors[processor.name].limiter
            if state is None:
                raise EngineError("Missing limiter snapshot")
            limiter.validate_state(
                state,
                audio_effects.processor_latency(processor, definition.sample_rate),
                len(layouts[processor.name]),
            )
            continue
        if isinstance(processor, audio_effects.OctaveDivider):
            state = snapshot.processors[processor.name].octave
            if state is None:
                raise EngineError("Missing octave divider snapshot")
            octave.validate_state(state, len(layouts[processor.name]))
            continue
        if isinstance(processor, audio_effects.SpectralDelay):
            state = snapshot.processors[processor.name].spectral_delay
            if state is None:
                raise EngineError("Missing spectral delay snapshot")
            spectral_delay.validate_state(
                state, len(layouts[processor.name]), snapshot.frame, processor.bands
            )
            continue
        if isinstance(processor, audio_effects.SpectralMorph):
            state = snapshot.processors[processor.name].spectral_morph
            if state is None:
                raise EngineError("Missing spectral morph snapshot")
            spectral_morph.validate_state(
                state, len(layouts[processor.name]), snapshot.frame
            )
            continue
        if isinstance(processor, audio_effects.ClickReducer):
            memory = snapshot.processors[processor.name].click_reducer
            channels = len(layouts[processor.name])
            if (
                memory is None
                or len(memory.previous) != channels
                or len(memory.center) != channels
            ):
                raise EngineError("Invalid click reducer snapshot")
            continue
        if isinstance(processor, audio_effects.PitchTracker):
            memory = snapshot.processors[processor.name].pitch_tracker
            settings = definition.pitch_settings[processor.name]
            if (
                memory is None
                or len(memory.history) != pitch_tracker.WINDOW
                or memory.samples_in_group >= settings.group
            ):
                raise EngineError("Invalid pitch tracker snapshot")
            continue
        if isinstance(processor, audio_effects.SpectralDenoiser):
            memory = snapshot.processors[processor.name].spectral_denoiser
            if memory is None:
                raise EngineError("Missing spectral denoiser snapshot")
            spectral_transform.validate_state(
                memory, len(layouts[processor.name]), snapshot.frame
            )
            continue
        if isinstance(processor, audio_effects.Bitcrusher):
            state = snapshot.processors[processor.name].bitcrusher
            if (
                state is None
                or type(state.remaining) is not int
                or len(state.held) != len(layouts[processor.name])
                or not 0 <= state.remaining <= 65535
                or any(not isfinite(v) or abs(v) > 1 for v in state.held)
            ):
                raise EngineError("Invalid bitcrusher snapshot")
            continue
        if isinstance(processor, audio_effects.Convolution):
            state = snapshot.processors[processor.name].convolution
            if state is None:
                raise EngineError("Missing convolution snapshot")
            convolution.validate_state(state, definition.convolutions[processor.name])
            continue
        if isinstance(processor, audio_effects.ResonantDelay):
            state = snapshot.processors[processor.name].resonant_delay
            frames, _ = resonant_tunings[processor.name]
            channels = len(layouts[processor.name])
            if (
                state is None
                or len(state.history) != frames
                or not 0 <= state.write < frames
                or any(
                    len(r) != channels or not all(isfinite(v) for v in r)
                    for r in state.history
                )
                or any(
                    len(f.memory) != channels or not all(isfinite(v) for v in f.memory)
                    for f in (state.tuning, state.damping)
                )
            ):
                raise EngineError("Invalid resonant delay snapshot")
            continue
        if not isinstance(
            processor, (audio_effects.TapDelay, audio_effects.MatrixDelay)
        ):
            continue
        state = snapshot.processors[processor.name].tap_delay
        if state is None or (state.damping is not None) != (
            processor.damping_hz is not None
        ):
            raise EngineError("Tap damping preparation differs from snapshot")
        if state.damping is not None and (
            len(state.damping.memory) != len(layouts[processor.name])
            or not all(isfinite(v) for v in state.damping.memory)
        ):
            raise EngineError("Invalid tap damping memory")
