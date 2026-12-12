"""Host-side loudness, peak and delivery checks for 48 kHz mono and stereo."""

import wave
from collections.abc import Iterable
from functools import cache
from math import isfinite, log10
from pathlib import Path

import numpy as np
from pydantic import BaseModel, ConfigDict, Field
from ufor import audio_effects

from . import effects
from .alignment import Alignment, estimate_alignment
from .audition import Audition
from .restoration import LossScanner, Span

_HOP = 4800
_RADIUS = 24


class Reading(BaseModel, frozen=True):
    """Exclusive window end. None denotes silence or an incomplete window."""

    stop: int
    momentary_lufs: float | None
    short_term_lufs: float | None


class Channel(BaseModel, frozen=True):
    dc: float
    sample_peak: float
    sample_frame: int
    true_peak: float
    true_frame: float

    @property
    def sample_peak_dbfs(self) -> float | None:
        return 20 * log10(self.sample_peak) if self.sample_peak else None


class Report(BaseModel, frozen=True):
    frames: int
    channels: list[Channel]
    readings: list[Reading]
    integrated_lufs: float | None
    range_lu: float | None
    clipping: list[Span]
    silence: list[Span]

    @property
    def true_peak_dbtp(self) -> float | None:
        peak = max(c.true_peak for c in self.channels)
        return 20 * log10(peak) if peak else None


class Meter:
    """Feed consecutive blocks. Retain observations and filter history, not audio."""

    def __init__(self, channels: int) -> None:
        if channels not in (1, 2):
            raise ValueError("Provide one or two channels")
        self._block = np.empty((_HOP, channels))
        self._fill = 0
        self._history = np.zeros((_HOP * 2, channels))
        self._frames = 0
        self._sums = np.zeros(channels)
        self._peaks = np.zeros((channels, 2))
        self._positions = np.zeros((channels, 2))
        self._powers: list[float] = []
        self._readings: list[Reading] = []
        self._scanner = LossScanner()
        self._clips: list[Span] = []
        self._silence: list[Span] = []
        self._finished = False

    def feed(self, block: np.ndarray) -> list[Reading]:
        """Return new 100 ms observations. Call outside the audio callback."""
        if self._finished:
            raise ValueError("Meter already finished")
        if (
            block.ndim != 2
            or block.shape[1] != self._block.shape[1]
            or block.dtype.kind != "f"
            or not np.isfinite(block).all()
        ):
            raise ValueError("Expected finite floating audio with unchanged channels")
        start = len(self._readings)
        while len(block):
            count = min(_HOP - self._fill, len(block))
            self._block[self._fill : self._fill + count] = block[:count]
            self._fill += count
            block = block[count:]
            if self._fill == _HOP:
                self._consume(self._block)
                self._fill = 0
        return self._readings[start:]

    @property
    def integrated_lufs(self) -> float | None:
        return _integrated(self._readings)

    @property
    def channels(self) -> list[Channel]:
        """Cumulative levels through complete hops. True peaks lag by 24 frames."""
        if not self._frames:
            return []
        return [
            Channel(
                dc=float(s / self._frames),
                sample_peak=p[0],
                sample_frame=int(t[0]),
                true_peak=p[1],
                true_frame=t[1],
            )
            for s, p, t in zip(self._sums, self._peaks, self._positions, strict=True)
        ]

    def finish(self) -> Report:
        if self._finished or self._frames + self._fill == 0:
            raise ValueError("Expected an unfinished meter with audio")
        self._finished = True
        if self._fill:
            self._consume(self._block[: self._fill])
        # Close trailing plateaus without contributing padding to the report.
        final = self._scanner.feed(np.zeros((1, len(self._sums))), final=True)
        self._clips.extend(final.clipping)
        for span in final.dropouts:
            if self._frames - span.start >= 4:
                self._silence.append(span.model_copy(update={"stop": self._frames}))
        self._interpolate(np.zeros((_RADIUS, len(self._sums))))
        levels = _gated([r.short_term_lufs for r in self._readings], 20)
        return Report(
            frames=self._frames,
            channels=self.channels,
            readings=self._readings,
            integrated_lufs=self.integrated_lufs,
            range_lu=float(np.ptp(np.percentile(levels, [10, 95])))
            if len(levels)
            else None,
            clipping=self._clips,
            silence=self._silence,
        )

    def _consume(self, x: np.ndarray) -> None:
        self._sums += x.sum(axis=0)
        losses = self._scanner.feed(x)
        self._clips.extend(losses.clipping)
        self._silence.extend(losses.dropouts)
        for channel, samples in enumerate(x.T):
            i = int(np.argmax(abs(samples)))
            if abs(samples[i]) > self._peaks[channel, 0]:
                self._peaks[channel, 0] = abs(samples[i])
                self._positions[channel, 0] = self._frames + i
        self._interpolate(x)
        self._frames += len(x)
        joined = np.concatenate((self._history, x))
        if len(x) == _HOP:
            # Overlap-save with 200 ms of input history. The slowest K pole
            # has decayed below double precision before the retained window.
            filtered = np.fft.irfft(
                np.fft.rfft(joined, axis=0) * _weight()[:, None], axis=0
            )
            self._powers.append(float(np.sum(filtered[-_HOP:] ** 2) / _HOP))
            del self._powers[:-30]
            self._readings.append(
                Reading(
                    stop=self._frames,
                    momentary_lufs=self._level(4),
                    short_term_lufs=self._level(30),
                )
            )
        self._history = joined[-2 * _HOP :]

    def _level(self, count: int) -> float | None:
        if len(self._powers) < count:
            return None
        power = sum(self._powers[-count:]) / count
        return -0.691 + 10 * log10(power) if power > 1e-30 else None

    def _interpolate(self, block: np.ndarray) -> None:
        # Keep the original samples and three quarter-frame sinc phases.
        origin = self._frames - _RADIUS
        start = max(0, -origin)
        if start >= len(block):
            return
        joined = np.concatenate((self._history[-2 * _RADIUS :], block))
        for channel, x in enumerate(joined.T):
            for phase, kernel in enumerate(_phases()):
                values = (
                    x[_RADIUS : _RADIUS + len(block)]
                    if phase == 0
                    else np.convolve(x, kernel, "valid")
                )
                values = abs(values[start:])
                i = int(np.argmax(values))
                if values[i] > self._peaks[channel, 1]:
                    self._peaks[channel, 1] = values[i]
                    self._positions[channel, 1] = origin + start + i + phase / 4


def measure(audio: np.ndarray) -> Report:
    if audio.ndim != 2:
        raise ValueError("Expected audio shaped (frames, channels)")
    meter = Meter(audio.shape[1])
    meter.feed(audio)
    return meter.finish()


def measure_wav(path: Path) -> Report:
    """Read an integer PCM WAV in blocks."""
    with wave.open(str(path)) as stream:
        if stream.getframerate() != 48000:
            raise ValueError("Delivery analysis requires 48 kHz")
        channels = stream.getnchannels()
        meter = Meter(channels)
        width = stream.getsampwidth()
        while data := stream.readframes(65536):
            if width == 3:
                triples = np.frombuffer(data, dtype=np.uint8).reshape(-1, 3)
                words = np.zeros((len(triples), 4), dtype=np.uint8)
                words[:, 1:] = triples
                samples = words.view("<i4").astype(float) / 2**31
            elif width == 1:
                samples = (
                    np.frombuffer(data, dtype=np.uint8).astype(float) - 128
                ) / 128
            else:
                samples = np.frombuffer(data, dtype=f"<i{width}").astype(float) / 2 ** (
                    8 * width - 1
                )
            meter.feed(samples.reshape(-1, channels))
        report = meter.finish()
        if report.frames != stream.getnframes():
            raise ValueError("Truncated WAV")
        return report


def measure_folder(directory: Path) -> dict[Path, Report]:
    return {
        p: measure_wav(p)
        for p in sorted(directory.iterdir())
        if p.is_file() and p.suffix.lower() == ".wav"
    }


class GainPlan(BaseModel, frozen=True):
    gain_db: float
    projected_dbtp: float
    ceiling_dbtp: float = Field(le=0)

    model_config = ConfigDict(allow_inf_nan=False)

    @property
    def exceeds_ceiling(self) -> bool:
        return self.projected_dbtp > self.ceiling_dbtp

    def apply(
        self, audio: np.ndarray, *, limit: bool = False
    ) -> tuple[np.ndarray, Report]:
        """Apply the shared gain, then measure the result. Limiting is opt-in."""
        if self.exceeds_ceiling and not limit:
            raise ValueError(
                "Choose a lower loudness target or explicitly enable limiting"
            )
        if (
            audio.ndim != 2
            or audio.shape[1] not in (1, 2)
            or not audio.size
            or audio.dtype.kind != "f"
        ):
            raise ValueError("Expected floating mono or stereo audio")
        result = audio.astype(float) * 10 ** (self.gain_db / 20)
        ceiling = 10 ** (self.ceiling_dbtp / 20)
        if self.exceeds_ceiling:
            channels = ["mono"] if audio.shape[1] == 1 else ["left", "right"]
            graph = effects.serial_graph(
                audio_effects.AttachmentScope.master,
                audio_effects.GraphInput(
                    name="main", channels=channels, source=audio_effects.MainStream()
                ),
                [audio_effects.Limiter(name="limit", ceiling_db=self.ceiling_dbtp)],
                48000,
            )
            prepared = effects.prepare(graph, 48000)
            latency = prepared.latency_frames
            padded = np.pad(result, ((0, latency), (0, 0)))
            result = effects.process_audio(
                prepared, {"main": padded}, backend="native"
            )[latency:]
        report = measure(result)
        peak = max(c.true_peak for c in report.channels)
        if peak > ceiling * (1 + 1e-12):
            if not limit:
                raise ValueError("Audio exceeds the planned peak ceiling")
            result *= ceiling / peak
            report = measure(result)
        return result, report

    def export(self, audio: np.ndarray, path: Path, *, limit: bool = False) -> Report:
        """Create a PCM32 WAV without replacing a file. Meter the encoded samples."""
        result, _ = self.apply(audio, limit=limit)
        if result.size * 4 > 2**32 - 37:
            raise ValueError("Delivery exceeds the PCM32 WAV size limit")
        with path.open("xb") as file, wave.open(file, "wb") as stream:
            stream.setframerate(48000)
            stream.setnchannels(result.shape[1])
            stream.setsampwidth(4)
            stream.writeframes(np.rint(result * (2**31 - 1)).astype("<i4").tobytes())
        return measure_wav(path)


def plan(
    reports: Iterable[Report], target_lufs: float = -23, ceiling_dbtp: float = -1
) -> GainPlan:
    """Pool complete loudness windows across tracks, without cross-track windows."""
    items = list(reports)
    level = _integrated(r for item in items for r in item.readings)
    if level is None:
        raise ValueError("No programme loudness above the gate")
    if not isfinite(target_lufs) or not isfinite(ceiling_dbtp) or ceiling_dbtp > 0:
        raise ValueError("Expected finite targets and a nonpositive peak ceiling")
    gain = target_lufs - level
    peak = max(c.true_peak for item in items for c in item.channels)
    return GainPlan(
        gain_db=gain, projected_dbtp=20 * log10(peak) + gain, ceiling_dbtp=ceiling_dbtp
    )


def matched_audition(first: np.ndarray, second: np.ndarray) -> Audition:
    """Attenuate the louder aligned take for A/B playback."""
    a, b = measure(first).integrated_lufs, measure(second).integrated_lufs
    if a is None or b is None:
        raise ValueError("Both takes need measurable loudness")
    return Audition(
        first * 10 ** (min(0, b - a) / 20), second * 10 ** (min(0, a - b) / 20)
    )


class Comparison(BaseModel, frozen=True):
    alignment: Alignment
    reference: Report
    other: Report
    difference: Report
    start: int
    stop: int


def compare(
    reference: np.ndarray, other: np.ndarray, *, maximum_delay_frames: int = 96
) -> tuple[Comparison, np.ndarray]:
    """Compare two mono takes. Exclude padding and fractional-delay filter edges."""
    match = estimate_alignment(
        reference, other, maximum_delay_frames=maximum_delay_frames
    )
    offset = round(match.delay_frames)
    margin = 32 if offset != match.delay_frames else 0
    start = max(0, margin - offset)
    stop = min(len(reference), len(other) - margin - offset)
    difference = reference[start:stop] - match.align(other)[start:stop]
    return Comparison(
        alignment=match,
        reference=measure(reference[:, None]),
        other=measure(other[:, None]),
        difference=measure(difference[:, None]),
        start=start,
        stop=stop,
    ), difference


def _gated(values: Iterable[float | None], relative_db: float) -> np.ndarray:
    levels = np.array([v for v in values if v is not None and v >= -70])
    if not len(levels):
        return levels
    threshold = 10 * log10(float(np.mean(10 ** (levels / 10)))) - relative_db
    return levels[levels >= threshold]


def _integrated(readings: Iterable[Reading]) -> float | None:
    levels = _gated((r.momentary_lufs for r in readings), 10)
    if not len(levels):
        return None
    return 10 * log10(float(np.mean(10 ** (levels / 10))))


@cache
def _weight() -> np.ndarray:
    # ITU-R BS.1770-5, Annex 1, tables 1 and 2 at 48 kHz.
    z = np.exp(-2j * np.pi * np.fft.rfftfreq(3 * _HOP))
    shelf = (1.53512485958697 - 2.69169618940638 * z + 1.19839281085285 * z * z) / (
        1 - 1.69065929318241 * z + 0.73248077421585 * z * z
    )
    high = (1 - z) ** 2 / (1 - 1.99004745483398 * z + 0.99007225036621 * z * z)
    return shelf * high


@cache
def _phases() -> list[np.ndarray]:
    offsets = np.arange(-_RADIUS, _RADIUS + 1)
    phases = []
    for i in range(4):
        kernel = np.sinc(offsets + i / 4) * np.kaiser(len(offsets), 9)
        phases.append(kernel / kernel.sum())
    return phases
