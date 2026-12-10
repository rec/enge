import numpy as np
from ufor.audio_effects import AutoPan, AutoPanWave


def process(
    processor: AutoPan, phase: float, advance: np.float32, audio: np.ndarray
) -> tuple[np.ndarray, float]:
    position = np.float32(phase)
    shifted = position + np.float32(processor.phase_offset)
    shifted -= np.trunc(shifted)
    depth = np.float32(processor.depth) * np.float32(0.5)
    dry_gain = np.float32(processor.dry)
    wet_gain = np.float32(processor.wet)
    one = np.float32(1)
    displacement = depth * (
        _wave(processor.wave, position) - _wave(processor.wave, shifted)
    )
    wet = np.empty_like(audio)
    wet[0] = audio[0] * float((one - displacement) * wet_gain + dry_gain)
    wet[1] = audio[1] * float((one + displacement) * wet_gain + dry_gain)
    position += advance
    position -= np.trunc(position)
    return wet, float(position)


def _wave(wave: AutoPanWave, phase: np.float32) -> np.float32:
    if wave == AutoPanWave.triangle:
        scaled = np.float32(4) * phase
        if phase < 0.25:
            return scaled
        if phase > 0.75:
            return scaled - np.float32(4)
        return np.float32(2) - scaled
    if wave == AutoPanWave.parabolic:
        centered = phase + phase - np.float32(1)
        return np.float32(-4) * centered * (np.float32(1) - abs(centered))
    if wave == AutoPanWave.ramp:
        return np.float32(2) * phase - np.float32(1)
    if wave == AutoPanWave.saw:
        return np.float32(1) - np.float32(2) * phase
    return np.float32(phase < _PULSE_WIDTHS[wave])


_PULSE_WIDTHS = {
    AutoPanWave.pulse_75: 0.75,
    AutoPanWave.square: 0.5,
    AutoPanWave.pulse_25: 0.25,
    AutoPanWave.pulse_12_5: 0.125,
}
