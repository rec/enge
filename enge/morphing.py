"""Expand a recorded pedal or XY pad into uFor voice and insert actions."""

from collections.abc import Mapping, Sequence
from fractions import Fraction
from itertools import groupby

from envelfo.runtime import envelfo_at, initial_envelfo
from pydantic import BaseModel, Field
from ufor import audio_effects, instrument_trace, modulation
from ufor.envelfo import LFO, Envelope
from ufor.events import ControlChange, PerformanceEvent
from ufor.morphing import ControlTarget, InsertTarget, Morph
from ufor.samples import instrument, processing
from ufor.synth import SynthInstrumentScore

from . import effects


class SceneSnapshot(BaseModel, frozen=True):
    morph: Morph
    frame: int = Field(ge=0)
    x: float = Field(ge=0, le=1)
    y: float | None = Field(ge=0, le=1)
    parts: list[str]
    voices: dict[str, tuple[str, str]]


class ScenePlayer:
    """Apply one morph to one owner's prepared trace, before submitting the block."""

    def __init__(
        self,
        morph: Morph,
        instruments: Mapping[
            str, SynthInstrumentScore | instrument.SampleInstrumentScore
        ],
        instrument_effects: Mapping[str, effects.PreparedEffects] | None = None,
    ) -> None:
        if morph.owner not in instruments:
            raise ValueError(f"Unknown scene owner {morph.owner}")
        score = instruments[morph.owner]
        graph = (instrument_effects or {}).get(morph.owner)
        self.morph = Morph.model_validate_json(morph.model_dump_json())
        self._controls: dict[tuple[str, str], ControlTarget] = {}
        self._inserts: dict[tuple[str, str], InsertTarget] = {}
        self._trigger_defaults: dict[str, float] = {}
        for target in self.morph.targets:
            if isinstance(target, ControlTarget):
                default = _validate_control(score, target, self.morph.scenes)
                if target.scope == "trigger":
                    self._trigger_defaults[target.control] = default
                self._controls[target.scope, target.control] = target
            else:
                _validate_insert(graph, morph.owner, target, self.morph.scenes)
                self._inserts[target.processor, target.parameter] = target
        self._state = SceneSnapshot(
            morph=self.morph,
            frame=0,
            x=0,
            y=0 if morph.y_control else None,
            parts=[],
            voices={},
        )

    def snapshot(self) -> SceneSnapshot:
        return self._state.model_copy(deep=True)

    def restore(self, state: SceneSnapshot) -> None:
        if state.morph != self.morph or (state.y is None) != (
            self.morph.y_control is None
        ):
            raise ValueError("Checkpoint belongs to another morph")
        self._state = state.model_copy(deep=True)

    def advance(
        self,
        actions: Sequence[instrument_trace.TraceAction],
        positions: Sequence[ControlChange],
        start: int,
        end: int,
        *,
        insert_actions: Sequence[audio_effects.EffectAction] = (),
    ) -> tuple[list[instrument_trace.TraceAction], list[audio_effects.EffectAction]]:
        """Return source and instrument effect batches for [start, end).

        Axis changes precede note actions on their frame. A released voice
        keeps its last trigger value while the instrument insert continues.
        """
        state = self._state
        if start != state.frame or start >= end:
            raise ValueError("Expected a contiguous nonempty scene block")
        if any(
            not start <= a.tick < end for a in (*actions, *positions, *insert_actions)
        ):
            raise ValueError("Scene events must belong to this block")
        for a in insert_actions:
            if (
                isinstance(a, audio_effects.ParameterAction)
                and (a.processor, a.parameter) in self._inserts
            ):
                raise ValueError(f"Conflicting writer for {a.processor}.{a.parameter}")
        for event in actions:
            if isinstance(event, instrument_trace.TriggerContext):
                for name, default in self._trigger_defaults.items():
                    if event.controls.get(name) != default:
                        raise ValueError(f"Conflicting trigger value for {name}")
            if (
                isinstance(event, instrument_trace.ControlObservation)
                and (event.scope, event.control) in self._controls
            ) or (
                isinstance(event, instrument_trace.KeyPressureObservation)
                and ("trigger", event.control) in self._controls
            ):
                raise ValueError(f"Conflicting writer for {event.control}")
        voices = state.voices.copy()
        parts = state.parts.copy()
        output: list[instrument_trace.TraceAction] = []
        inserts: list[audio_effects.EffectAction] = []
        grouped = {
            tick: list(group)
            for tick, group in groupby(
                sorted(actions, key=lambda a: (a.tick, a.ordinal)), key=lambda a: a.tick
            )
        }
        movement = _movement(self.morph, positions, state.x, state.y)
        if not start:
            movement.setdefault(0, (state.x, state.y))
        x, y = state.x, state.y
        values = self.morph.values(x, y)
        for tick in sorted(grouped.keys() | movement.keys()):
            ordinal = 0
            if tick in movement:
                x, y = movement[tick]
                values = self.morph.values(x, y)
                for target in self._inserts.values():
                    inserts.append(
                        _parameter(target, tick, ordinal, values[target.name])
                    )
                    ordinal += 1
                for control in self._controls.values():
                    addresses: list[tuple[str | None, str | None]]
                    if control.scope == "instrument":
                        addresses = [(None, None)]
                    elif control.scope == "part":
                        addresses = [(p, None) for p in parts]
                    else:
                        addresses = list(dict.fromkeys(voices.values()))
                    for part, trigger in addresses:
                        output.append(
                            _observation(
                                control,
                                tick,
                                ordinal,
                                values[control.name],
                                part,
                                trigger,
                            )
                        )
                        ordinal += 1
            for action in grouped.get(tick, []):
                if isinstance(
                    action,
                    (instrument_trace.TriggerContext, instrument_trace.VoiceStart),
                ):
                    if action.part not in parts:
                        parts.append(action.part)
                        for control in self._controls.values():
                            if control.scope == "part":
                                output.append(
                                    _observation(
                                        control,
                                        tick,
                                        ordinal,
                                        values[control.name],
                                        action.part,
                                        None,
                                    )
                                )
                                ordinal += 1
                if isinstance(action, instrument_trace.TriggerContext):
                    controls = action.controls.copy()
                    for control in self._controls.values():
                        if control.scope == "trigger":
                            controls[control.control] = values[control.name]
                    action = action.model_copy(update={"controls": controls})
                elif (
                    isinstance(action, instrument_trace.VoiceStart)
                    and action.trigger_id is not None
                ):
                    voices[action.voice_id] = (action.part, action.trigger_id)
                elif isinstance(action, instrument_trace.VoiceRetirement):
                    voices.pop(action.voice_id, None)
                output.append(action.model_copy(update={"ordinal": ordinal}))
                ordinal += 1
        if insert_actions:
            inserts.extend(insert_actions)
            inserts.sort(key=lambda a: (a.tick, a.ordinal))
            inserts = [
                a.model_copy(update={"ordinal": i}) for i, a in enumerate(inserts)
            ]
        self._state = SceneSnapshot(
            morph=self.morph, frame=end, x=x, y=y, parts=parts, voices=voices
        )
        return output, inserts


def capture_scene(
    targets: Sequence[ControlTarget | InsertTarget],
    score: SynthInstrumentScore | instrument.SampleInstrumentScore,
    insert: effects.PreparedEffects | None = None,
) -> dict[str, float]:
    """Capture only the selected authored control and insert defaults."""
    scene: dict[str, float] = {}
    for target in targets:
        if target.name in scene:
            raise ValueError(f"Duplicate target {target.name}")
        if isinstance(target, ControlTarget):
            scene[target.name] = _validate_control(score, target, [])
        else:
            if insert is None or insert.definition.owner is None:
                raise ValueError(f"Missing insert for {target.name}")
            scene[target.name] = _validate_insert(
                insert, insert.definition.owner, target, []
            )
    return scene


def record_positions(
    morph: Morph, events: Sequence[PerformanceEvent]
) -> list[ControlChange]:
    """Keep only the instrument pedal or pad events, independent of the endpoints."""
    positions = [
        a
        for a in events
        if isinstance(a, ControlChange)
        and a.control in (morph.control, morph.y_control)
        and a.scope == "instrument"
    ]
    _movement(morph, positions, 0, 0 if morph.y_control else None)
    return positions


def generator_positions(
    control: str,
    source: Envelope | LFO,
    sample_rate: int,
    start: int,
    end: int,
    *,
    ordinal: int = 0,
) -> list[ControlChange]:
    """Sample a unipolar seconds-clock generator anchored at frame zero."""
    if source.clock != "seconds" or sample_rate <= 0 or not 0 <= start < end:
        raise ValueError("Expected a seconds clock, positive rate and valid interval")
    state = initial_envelfo(source, Fraction(0))
    # Include the preceding frame so a held value never retriggers smoothing
    # at a block boundary. Observe at exact absolute times for reproducible takes.
    previous = None
    events = []
    for frame in range(max(0, start - 1), end):
        sample = envelfo_at(source, state, Fraction(frame, sample_rate))
        value = sample.value * sample.weight
        if not 0 <= value <= 1:
            raise ValueError("Scene generator must stay in [0, 1]")
        if frame >= start and value != previous:
            events.append(
                ControlChange(
                    tick=frame,
                    ordinal=ordinal,
                    control=control,
                    scope="instrument",
                    value=value,
                )
            )
        previous = value
    return events


def print_lanes(
    morph: Morph, positions: Sequence[ControlChange]
) -> dict[str, list[tuple[int, float]]]:
    """Print editable (frame, value) points in each selected target's units."""
    movement = _movement(morph, positions, 0, 0 if morph.y_control else None)
    movement.setdefault(0, (0, 0 if morph.y_control else None))
    lanes: dict[str, list[tuple[int, float]]] = {t.name: [] for t in morph.targets}
    for frame, (x, y) in sorted(movement.items()):
        for name, value in morph.values(x, y).items():
            lanes[name].append((frame, value))
    return lanes


def _movement(
    morph: Morph, positions: Sequence[ControlChange], x: float, y: float | None
) -> dict[int, tuple[float, float | None]]:
    result = {}
    previous = (-1, -1)
    for event in positions:
        if (
            (event.tick, event.ordinal) <= previous
            or event.scope != "instrument"
            or event.control not in (morph.control, morph.y_control)
            or not 0 <= event.value <= 1
        ):
            raise ValueError("Expected ordered instrument axis changes in [0, 1]")
        previous = (event.tick, event.ordinal)
        if event.control == morph.control:
            x = event.value
        else:
            y = event.value
        result[event.tick] = (x, y)
    return result


def _observation(
    target: ControlTarget,
    tick: int,
    ordinal: int,
    value: float,
    part: str | None,
    trigger: str | None,
) -> instrument_trace.ControlObservation:
    return instrument_trace.ControlObservation(
        tick=tick,
        ordinal=ordinal,
        scope=target.scope,
        control=target.control,
        value=value,
        part=part,
        trigger_id=trigger,
    )


def _parameter(
    target: InsertTarget, tick: int, ordinal: int, value: float
) -> audio_effects.ParameterAction:
    return audio_effects.ParameterAction(
        tick=tick,
        ordinal=ordinal,
        processor=target.processor,
        parameter=target.parameter,
        value=value,
    )


def _validate_insert(
    graph: effects.PreparedEffects | None,
    owner: str,
    target: InsertTarget,
    scenes: list[dict[str, float]],
) -> float:
    if (
        graph is None
        or graph.definition.owner != owner
        or graph.definition.scope != audio_effects.AttachmentScope.instrument
    ):
        raise ValueError(f"Missing instrument insert for {owner}")
    address = modulation.Target(name=target.processor, parameter=target.parameter)
    unit, default = graph.definition.parameter_definition(address)
    if unit != target.unit:
        raise ValueError(f"Incompatible unit for {target.name}: expected {unit}")
    if target.rule == "mute" and not target.parameter.endswith("_gain"):
        raise ValueError("Mute requires a linear amplitude gain")
    if target.parameter.endswith(("-solo", "-muted")) or target.parameter in (
        "bits",
        "hold_frames",
    ):
        raise ValueError("Scene targets must be continuous")
    for scene in scenes:
        audio_effects.validate_action(
            graph.definition, _parameter(target, 0, 0, scene[target.name])
        )
    return default


def _validate_control(
    score: SynthInstrumentScore | instrument.SampleInstrumentScore,
    target: ControlTarget,
    scenes: list[dict[str, float]],
) -> float:
    layers: list[processing.SoundSettings]
    if isinstance(score, SynthInstrumentScore):
        declaration = score.body.require_control(target.control)
        layers = list(score.body.voices)
    else:
        if (
            target.rule == "equal_power"
            and score.body.pan_law != processing.PanLaw.native
        ):
            raise ValueError("Equal power requires native mono pan")
        declaration = score.body.settings.require_control(target.control)
        layers = [
            score.body.settings,
            *(slot.settings for slot in instrument.resolve_slots(score.body).values()),
        ]
    for scene in scenes:
        declaration.validate_value(scene[target.name])
    found = False
    for layer in layers:
        names = {
            b.name
            for b in layer.bindings
            if isinstance(b, processing.ControlBinding) and b.control == target.control
        }
        for source in layer.modulation.sources:
            if source.name not in names or source.scope != target.scope:
                continue
            found = True
            for scene in scenes:
                if not source.minimum <= scene[target.name] <= source.maximum:
                    raise ValueError(f"Scene value exceeds the range of {source.name}")
            routes = [r for r in layer.modulation.routes if r.source == source.name]
            if target.rule != "linear":
                parameter = "pan" if target.rule == "equal_power" else "amplitude"
                if not any(
                    r.target.name == "processing" and r.target.parameter == parameter
                    for r in routes
                ):
                    raise ValueError(f"{target.name} requires a {parameter} route")
    if not found:
        raise ValueError(f"Missing {target.scope} binding for {target.control}")
    return declaration.default
