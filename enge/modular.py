"""Sample-synchronous execution of uFor modular patches."""

from __future__ import annotations

from fractions import Fraction
from math import isfinite, sin, sqrt, tau
from typing import Literal

import numpy as np
from envelfo import runtime
from pydantic import BaseModel, ConfigDict, Field
from ufor import envelfo, modular, modulation
from ufor.base import Model
from ufor.control import Polarity, Scope
from ufor.noise import white_sample
from ufor.samples.controls import ControlDeclaration
from ufor.samples.processing import ControlBinding
from ufor.synth import ModularVoice, frequency

from . import _native, filters, synthesis
from .granular import GrainVoice


class PatchState(Model, frozen=True):
    """Continuation of one voice or one independent stream."""

    frame: int
    values: list[float]
    first: list[float]
    second: list[float]
    gates: list[bool]
    pending: list[int]
    sounds: dict[int, list[float]] = Field(default_factory=dict)
    grains: dict[int, GrainVoice] = Field(default_factory=dict)
    fault: str | None = None
    fault_frame: int | None = None


class StreamSnapshot(BaseModel, frozen=True):
    score: modular.ModularScore
    sample_rate: int
    frame: int
    stopped: bool
    state: PatchState | _native.ModularPatch

    model_config = ConfigDict(arbitrary_types_allowed=True)


class StreamPlayer:
    """Run a continuous modular score independently of instrument voices."""

    def __init__(
        self,
        score: modular.ModularScore,
        sample_rate: int,
        maximum_block_frames: int = 1024,
        *,
        backend: Literal["numpy", "native"] = "native",
    ) -> None:
        if type(sample_rate) is not int or sample_rate <= 0:
            raise ValueError("Expected a positive integer sample rate")
        if type(maximum_block_frames) is not int or maximum_block_frames <= 0:
            raise ValueError("Expected a positive maximum block size")
        self.score = modular.ModularScore.model_validate_json(score.model_dump_json())
        self.sample_rate = sample_rate
        self.frame = 0
        self.stopped = False
        self.maximum_block_frames = maximum_block_frames
        body = self.score.body
        self.sources = [
            m
            for m in body.modules
            if isinstance(m, (modular.AudioInput, modular.ModularControl))
        ]
        self.names = sorted(body.outputs)
        self.reference: ReferencePatch | None = None
        self.state: PatchState | _native.ModularPatch
        if backend == "numpy":
            self.reference = ReferencePatch(body, sample_rate)
            self.state = self.reference.initial()
        elif backend == "native":
            document = body.model_dump_json(include={"modules", "outputs"})
            self.state = _native.ModularPatch(
                document, sample_rate, 0, synthesis.tables(body)
            )
            self._inputs = np.empty((maximum_block_frames, len(self.sources)))
            self._outputs = np.empty((maximum_block_frames, len(self.names)))
        else:
            raise ValueError(f"Unknown modular backend {backend}")

    @property
    def fault(self) -> str | None:
        """Name of the first invalid module, if the patch was silenced."""
        return (
            self.state.fault
            if isinstance(self.state, PatchState)
            else self.state.fault()
        )

    def stop(self) -> None:
        """End this patch immediately at the current block boundary."""
        self.stopped = True

    def snapshot(self) -> StreamSnapshot:
        state = (
            self.state.model_copy(deep=True)
            if isinstance(self.state, PatchState)
            else self.state.snapshot()
        )
        return StreamSnapshot(
            score=self.score.model_copy(deep=True),
            sample_rate=self.sample_rate,
            frame=self.frame,
            stopped=self.stopped,
            state=state,
        )

    def restore(self, snapshot: StreamSnapshot) -> None:
        if (
            snapshot.score != self.score
            or snapshot.sample_rate != self.sample_rate
            or type(snapshot.state) is not type(self.state)
        ):
            raise ValueError(
                "Snapshot requires the same modular score, sample rate and backend"
            )
        self.state = (
            snapshot.state.model_copy(deep=True)
            if isinstance(snapshot.state, PatchState)
            else snapshot.state.snapshot()
        )
        self.frame = snapshot.frame
        self.stopped = snapshot.stopped

    def advance_into(
        self,
        inputs: dict[str, np.ndarray],
        start: int,
        end: int,
        outputs: dict[str, np.ndarray],
        *,
        controls: dict[str, np.ndarray] | None = None,
    ) -> None:
        """Process mono vectors for [start, end). Omitted controls use defaults."""
        body = self.score.body
        count = end - start
        if (
            self.stopped
            or start != self.frame
            or not 0 < count <= self.maximum_block_frames
            or (body.end_frame is not None and end > body.end_frame)
        ):
            raise ValueError("Invalid modular stream interval")
        controls = controls or {}
        if (
            inputs.keys() != set(body.inputs)
            or outputs.keys() != body.outputs.keys()
            or not controls.keys() <= body.controls.keys()
        ):
            raise ValueError("Expected declared modular inputs, outputs and controls")
        for block in (*inputs.values(), *outputs.values(), *controls.values()):
            if block.shape != (count,) or block.dtype != np.float64:
                raise ValueError("Expected one float64 sample per frame")
        for name, block in controls.items():
            declaration = body.controls[name]
            declaration.validate_value(float(np.min(block)))
            declaration.validate_value(float(np.max(block)))
        for i, name in enumerate(self.names):
            if not outputs[name].flags.writeable or any(
                np.shares_memory(outputs[name], outputs[n]) for n in self.names[:i]
            ):
                raise ValueError("Modular outputs must be writable and distinct")
        sources = {}
        for i, m in enumerate(self.sources):
            signal = (
                inputs[m.port]
                if isinstance(m, modular.AudioInput)
                else controls.get(m.control, body.controls[m.control].default)
            )
            if self.reference is None:
                self._inputs[:count, i] = signal
            else:
                sources[m.name] = np.broadcast_to(signal, (count,))
        if isinstance(self.state, PatchState):
            assert self.reference is not None
            result, self.state = self.reference.render(self.state, count, sources)
            for name, data in result.items():
                outputs[name][:] = data
        else:
            self.state.advance_into(self._inputs[:count], self._outputs[:count])
            for i, name in enumerate(self.names):
                outputs[name][:] = self._outputs[:count, i]
        self.frame = end
        self.stopped = end == body.end_frame


def render_stream(
    score: modular.ModularScore,
    sample_rate: int,
    inputs: dict[str, np.ndarray],
    *,
    controls: dict[str, np.ndarray] | None = None,
    backend: Literal["numpy", "native"] = "native",
    block_size: int = 4096,
) -> dict[str, np.ndarray]:
    """Render a finite stream score from frame zero through its exclusive end."""
    if (end := score.body.end_frame) is None:
        raise ValueError("Offline modular playback requires end_frame")
    player = StreamPlayer(score, sample_rate, block_size, backend=backend)
    controls = controls or {}
    if any(v.shape != (end,) for v in (*inputs.values(), *controls.values())):
        raise ValueError("Supply the full interval for each modular input and control")
    outputs = {n: np.empty(end) for n in score.body.outputs}
    for start in range(0, end, block_size):
        stop = min(start + block_size, end)
        player.advance_into(
            {n: v[start:stop] for n, v in inputs.items()},
            start,
            stop,
            {n: v[start:stop] for n, v in outputs.items()},
            controls={n: v[start:stop] for n, v in controls.items()},
        )
        if player.fault is not None:
            raise ValueError(f"Invalid signal in modular instance at {player.fault}")
    return outputs


def route_inputs(
    voice: ModularVoice, controls: dict[str, ControlDeclaration]
) -> ModularVoice:
    """Expose patch inputs through the existing scoped modulation scheduler."""
    spec = voice.modulation
    sources = {s.name: s for s in spec.sources}
    bindings = list(voice.bindings)
    routes = list(spec.routes)
    parameters = list(spec.parameters)
    used = set(sources).union(r.name for r in routes)
    index = 0
    for m in voice.modular.modules:
        if not isinstance(m, (modular.ModularControl, modular.Generator)):
            continue
        while (name := f"modular-{index}") in used:
            index += 1
        used.add(name)
        if isinstance(m, modular.ModularControl):
            minimum = -1 if controls[m.control].polarity == Polarity.bipolar else 0
            source = modulation.Source(
                name=name, scope=m.scope, minimum=minimum, maximum=1
            )
            sources[name] = source
            bindings.append(
                ControlBinding(name=name, control=m.control, smoothing=Fraction(0))
            )
        else:
            source = sources[m.binding]
        target = modulation.Target(name="modular", parameter=m.name)
        parameters.append(
            modulation.Parameter(
                target=target,
                unit=modulation.Unit.logical,
                scope=Scope.voice,
                minimum=min(0, source.minimum),
                maximum=max(0, source.maximum),
                default=0,
            )
        )
        routes.append(
            modulation.Route(
                name=name,
                source=source.name,
                target=target,
                operation=modulation.Operation.add,
                unit=modulation.Unit.logical,
                points=[
                    modulation.Point(input=x, amount=x)
                    for x in dict.fromkeys((source.minimum, source.maximum))
                ],
            )
        )
    return voice.model_copy(
        update={
            "bindings": bindings,
            "modulation": spec.model_copy(
                update={
                    "parameters": parameters,
                    "sources": list(sources.values()),
                    "routes": routes,
                }
            ),
        }
    )


def voice_samples(
    voice: ModularVoice,
    state: PatchState | _native.ModularPatch,
    reference: ReferencePatch | None,
    pitch: np.ndarray,
    remaining_hold: int | None,
    signals: dict[tuple[str, str], np.ndarray],
    key: int,
) -> tuple[np.ndarray, PatchState | _native.ModularPatch]:
    count = len(pitch)
    inputs: dict[str, np.ndarray] = {}
    for m in voice.modular.modules:
        if m.kind == "note_pitch":
            inputs[m.name] = pitch
        elif m.kind == "note_gate":
            inputs[m.name] = (
                np.ones(count)
                if remaining_hold is None
                else (np.arange(count) < remaining_hold).astype(float)
            )
        elif m.kind in ("control", "generator"):
            inputs[m.name] = signals["modular", m.name]
    if isinstance(state, PatchState):
        assert reference is not None
        outputs, state = reference.render(state, count, inputs, key)
        return outputs["mono"][:, None], state
    block = np.column_stack(list(inputs.values())) if inputs else np.empty((count, 0))
    audio = np.empty((count, 1))
    state.advance_into(block, audio)
    return audio, state


class ReferencePatch:
    """Run the portable schedule with NumPy blocks and scalar signal operators."""

    def __init__(self, patch: modular.ModularPatch, sample_rate: int) -> None:
        self.rate = sample_rate
        self.modules = patch.modules
        self.schedule = patch.prepare(sample_rate)
        self.tables = synthesis.tables(patch)
        self.samples = {
            i: np.asarray(m.samples)
            for i, m in enumerate(self.modules)
            if isinstance(m, modular.Granular)
        }
        self.jacks = {
            i: [self.schedule.inputs[i][k] for k in synthesis.JACKS[m.kind]]
            for i, m in enumerate(self.modules)
            if m.kind in synthesis.JACKS
        }
        self.seconds = Fraction(1, sample_rate)
        self.thresholds = {
            i: envelfo.Threshold(input=m.name, lower=m.lower, upper=m.upper)
            for i, m in enumerate(self.modules)
            if isinstance(m, modular.ModularThreshold)
        }
        self.slews = {
            i: envelfo.Slew(input=m.name, rise=m.rise, fall=m.fall)
            for i, m in enumerate(self.modules)
            if isinstance(m, modular.ModularSlew)
        }
        self.quantizers = {
            i: envelfo.Quantize(input=m.name, origin=m.origin, step=m.step)
            for i, m in enumerate(self.modules)
            if isinstance(m, modular.ModularQuantize)
        }

    def initial(self) -> PatchState:
        n = len(self.modules)
        return PatchState(
            frame=0,
            values=[0.0] * n,
            first=[0.0] * n,
            second=[0.0] * n,
            gates=[False] * n,
            pending=[0] * n,
            sounds={
                i: synthesis.initial(self.modules[i], self.rate) for i in self.jacks
            },
            grains={i: GrainVoice() for i in self.samples},
        )

    def render(
        self,
        state: PatchState,
        frames: int,
        inputs: dict[str, np.ndarray],
        key: int = 0,
    ) -> tuple[dict[str, np.ndarray], PatchState]:
        """Supply each external source by module name, already aligned to this block."""
        outputs = {n: np.zeros(frames) for n in self.schedule.outputs}
        values = state.values.copy()
        first, second = state.first.copy(), state.second.copy()
        gates, pending = state.gates.copy(), state.pending.copy()
        sounds = {i: s.copy() for i, s in state.sounds.items()}
        grains = {i: g.model_copy(deep=True) for i, g in state.grains.items()}
        fault = state.fault
        fault_frame = state.fault_frame

        def read(jack: int | float) -> float:
            return values[jack] if isinstance(jack, int) else jack

        for offset in range(frames):
            if fault is not None:
                break
            age = state.frame + offset
            for i in self.schedule.order:
                m = self.modules[i]
                j = self.schedule.inputs[i]
                previous = values[i] if age else None
                if isinstance(m, modular.Note) and m.kind == "note_on":
                    value = float(age == 0)
                elif isinstance(
                    m,
                    (
                        modular.Note,
                        modular.ModularControl,
                        modular.Generator,
                        modular.AudioInput,
                    ),
                ):
                    value = float(inputs[m.name][offset])
                elif isinstance(m, modular.Noise):
                    value = white_sample(key ^ i, age)
                elif i in sounds:
                    value = synthesis.step(
                        m,
                        self.rate,
                        sounds[i],
                        [read(k) for k in self.jacks[i]],
                        key ^ i,
                        age,
                        self.tables.get(i),
                    )
                elif isinstance(m, modular.Granular):
                    hz, position, freeze, duration, density = (
                        read(j[k])
                        for k in (
                            "frequency_hz",
                            "position",
                            "freeze",
                            "duration_seconds",
                            "density_hz",
                        )
                    )
                    pitch = hz / m.reference_hz
                    if not (
                        0 < hz < self.rate / 2
                        and isfinite(pitch)
                        and pitch > 0
                        and 0 <= position <= 1
                        and 0 <= freeze <= 1
                        and 0.001 <= duration <= 2
                        and 0.1 <= density <= min(self.rate, 1000)
                    ):
                        fault = m.name
                        break
                    value = grains[i].sample(
                        self.samples[i],
                        1.0,
                        self.rate,
                        pitch,
                        position,
                        freeze,
                        duration,
                        density,
                        2001,
                    )
                elif isinstance(m, modular.ModularOscillator):
                    hz = read(j["frequency_hz"])
                    if not 0 <= hz < self.rate / 2:
                        fault = m.name
                        break
                    phase = first[i] / self.rate
                    value = 2 * phase - 1 if m.kind == "saw" else sin(tau * phase)
                    step = hz - second[i]
                    total = first[i] + step
                    second[i] = (total - first[i]) - step
                    first[i] = total % self.rate
                elif isinstance(m, modular.ModularAffine):
                    value = m.offset + m.scale * read(j["input"])
                elif isinstance(m, modular.Lowpass):
                    cutoff = read(j["cutoff_hz"])
                    if not 0 < cutoff < self.rate / 2:
                        fault = m.name
                        break
                    coefficients = filters.state_variable_coefficients(
                        cutoff, sqrt(0.5), self.rate
                    )
                    value, _, first[i], second[i] = filters.state_variable_step(
                        read(j["input"]), first[i], second[i], coefficients
                    )
                    if not isfinite(first[i]) or not isfinite(second[i]):
                        first[i] = second[i] = 0.0
                        fault = m.name
                        break
                elif isinstance(m, modular.Pitch):
                    try:
                        value = frequency(read(j["base_hz"]), read(j["cents"]))
                    except (OverflowError, ValueError):
                        fault = m.name
                        break
                    if value <= 0:
                        fault = m.name
                        break
                elif isinstance(m, modular.ModularSum):
                    value = read(j["a"]) + read(j["b"])
                elif isinstance(m, modular.ModularProduct):
                    value = read(j["input"]) * read(j["gain"])
                elif isinstance(m, modular.ModularThreshold):
                    value, _ = runtime.threshold_value(
                        self.thresholds[i], read(j["input"]), previous
                    )
                elif isinstance(m, modular.ModularSlew):
                    value = runtime.slew_value(
                        self.slews[i], read(j["input"]), previous, self.seconds
                    )
                elif isinstance(m, modular.ModularQuantize):
                    try:
                        value = envelfo.quantize_value(
                            self.quantizers[i], read(j["input"])
                        )
                    except (ValueError, OverflowError):
                        fault = m.name
                        break
                elif isinstance(m, modular.ModularGate):
                    a, b = read(j["a"]), read(j["b"])
                    value = min(a, b) if m.kind == "and" else max(a, b)
                elif isinstance(m, modular.Invert):
                    value = 1 - read(j["gate"])
                elif isinstance(m, modular.ModularClock):
                    value = float(
                        (-age * m.subdivisions) % m.period_frames < m.subdivisions
                    )
                elif isinstance(m, (modular.ModularLatch, modular.ModularPulse)):
                    gate = bool(read(j["gate"]))
                    rising = gate and not gates[i]
                    gates[i] = gate
                    if isinstance(m, modular.ModularLatch):
                        value = runtime.latch_value(
                            read(j["input"]), None if pending[i] else previous
                        )
                        pending[i] = int(rising)
                    else:
                        if rising:
                            pending[i] = m.frames
                        value = float(pending[i] > 0)
                        pending[i] -= int(value)
                else:
                    raise ValueError(f"Unsupported scheduled module {m.name}")
                if not isfinite(value):
                    fault = m.name
                    break
                values[i] = value
            if fault is not None:
                fault_frame = age
                break
            for name, index in self.schedule.outputs.items():
                outputs[name][offset] = values[index]
            for i in self.schedule.delays:
                first[i] = read(self.schedule.inputs[i]["input"])
            for i in self.schedule.delays:
                values[i] = first[i]
        return outputs, PatchState(
            frame=state.frame + frames,
            values=values,
            first=first,
            second=second,
            gates=gates,
            pending=pending,
            sounds=sounds,
            grains=grains,
            fault=fault,
            fault_frame=fault_frame,
        )
