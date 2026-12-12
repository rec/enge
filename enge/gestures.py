"""Frame-timed performances and non-destructive edits on the host control thread."""

from bisect import bisect_left
from collections.abc import Iterable, Sequence
from fractions import Fraction
from itertools import pairwise
from math import isfinite
from operator import attrgetter
from typing import Self

from envelfo.runtime import slew_value
from pydantic import BaseModel, Field, model_validator
from ufor.base import Identifier
from ufor.envelfo import Slew
from ufor.envelope import curve_progress
from ufor.events import (
    ControlChange,
    EnvelfoChange,
    KeyPressure,
    PerformanceEvent,
    Release,
    Trigger,
)
from ufor.number import MAX_INTEGER

from .midi import LiveInput


class Recorder:
    """Capture accepted events in host order, on the host's absolute frame clock."""

    def __init__(self, sample_rate: int, *, origin: int = 0) -> None:
        if type(sample_rate) is not int or not 0 < sample_rate <= MAX_INTEGER:
            raise ValueError("Expected a positive integer sample rate")
        if type(origin) is not int:
            raise ValueError("Expected an integer transport origin")
        self.sample_rate = sample_rate
        self.origin = origin
        self._events: list[PerformanceEvent] = []
        self._last = origin
        self._loss: int | None = None

    def record(self, events: Iterable[PerformanceEvent]) -> None:
        """Append a merged batch atomically. Iterable order breaks same-frame ties."""
        self._check_frame(self._last)
        batch: list[PerformanceEvent] = []
        previous = self._last
        for event in events:
            if event.tick < previous:
                raise ValueError("Events must not move backward")
            previous = event.tick
            batch.append(
                event.model_copy(
                    deep=True,
                    update={
                        "tick": event.tick - self.origin,
                        "ordinal": len(self._events) + len(batch),
                    },
                )
            )
        self._events.extend(batch)
        self._last = previous

    def drain(
        self, source: LiveInput, *, frame: int
    ) -> dict[str, list[PerformanceEvent]]:
        """Record one MIDI drain and return the original batch for the host."""
        self._check_frame(frame)
        completed = False
        try:
            parts = source.drain(frame=frame)
            self.record(
                sorted((e for p in parts.values() for e in p), key=lambda e: e.ordinal)
            )
            self._last = frame
            completed = True
            return parts
        finally:
            if not completed:
                self.report_loss(frame)

    def report_loss(self, frame: int) -> None:
        """Stop capture at the first known input failure, even during silence."""
        if self._loss is None:
            self._check_frame(frame)
            self._loss = frame - self.origin

    def finish(self, end: int) -> "Take":
        """Snapshot the recording through the exclusive absolute end frame."""
        if type(end) is not int or end < self._last:
            raise ValueError("End precedes the last observation")
        return Take(
            sample_rate=self.sample_rate,
            origin=self.origin,
            frames=end - self.origin,
            events=self._events,
            loss_frame=self._loss,
        )

    def _check_frame(self, frame: int) -> None:
        if self._loss is not None:
            raise RuntimeError("Capture stopped after input loss")
        if type(frame) is not int or frame < self._last:
            raise ValueError("Expected a nondecreasing integer host frame")


class Lane(BaseModel, frozen=True):
    """One resolved control. Omit part for an instrument-wide control."""

    control: Identifier
    part: Identifier | None = None
    trigger_id: Identifier | None = None

    @model_validator(mode="after")
    def addressed(self) -> Self:
        if self.trigger_id is not None and self.part is None:
            raise ValueError("A trigger lane needs a part")
        return self

    def matches(self, event: PerformanceEvent) -> bool:
        return (
            isinstance(event, ControlChange)
            and event.control == self.control
            and event.part == self.part
            and event.trigger_id == self.trigger_id
        )


class Take(BaseModel, frozen=True, extra="forbid"):
    """A single ordered performance. All event ticks are take-relative frames."""

    sample_rate: int = Field(strict=True, gt=0, le=MAX_INTEGER)
    origin: int = Field(strict=True)
    frames: int = Field(strict=True, ge=0, le=MAX_INTEGER)
    events: list[PerformanceEvent]
    loss_frame: int | None = Field(default=None, strict=True, ge=0)

    @model_validator(mode="after")
    def ordered(self) -> Self:
        if self.loss_frame is not None and self.loss_frame > self.frames:
            raise ValueError("Loss lies outside the take")
        last = 0
        for i, event in enumerate(self.events):
            if event.ordinal != i or not last <= event.tick < self.frames:
                raise ValueError(
                    "Expected ordered events inside the take with consecutive ordinals"
                )
            if self.loss_frame is not None and event.tick > self.loss_frame:
                raise ValueError("Unexpected event after input loss")
            last = event.tick
        return self

    def block(self, start: int, end: int) -> list[PerformanceEvent]:
        """Read [start, end) without consuming events or resetting their clocks."""
        self._interval(start, end)
        key = attrgetter("tick")
        first = bisect_left(self.events, start, key=key)
        last = bisect_left(self.events, end, lo=first, key=key)
        return self.events[first:last]

    def at_rate(self, ticks_per_second: int) -> list[PerformanceEvent]:
        """Express events on another integer clock without rounding."""
        if type(ticks_per_second) is not int or ticks_per_second <= 0:
            raise ValueError("Expected a positive integer clock rate")
        result = []
        for event in self.events:
            tick, remainder = divmod(event.tick * ticks_per_second, self.sample_rate)
            if remainder or tick > MAX_INTEGER:
                raise ValueError(
                    f"Cannot represent frame {event.tick} at {ticks_per_second} "
                    f"ticks per second for {event}"
                )
            result.append(event.model_copy(update={"tick": tick}))
        return result

    def lane(self, target: Lane) -> list[ControlChange]:
        return [
            e for e in self.events if isinstance(e, ControlChange) and target.matches(e)
        ]

    def edit(
        self,
        other: "Take",
        *,
        lanes: Sequence[Lane] = (),
        note_parts: Sequence[str] = (),
        start: int = 0,
        end: int | None = None,
        overdub: bool = False,
    ) -> "Take":
        """Replace or overdub selected lanes on the common take-relative timeline."""
        stop = self.frames if end is None else end
        self._interval(start, stop)
        if self.loss_frame is not None or other.loss_frame is not None:
            raise ValueError("Cannot edit an incomplete take")
        if self.sample_rate != other.sample_rate or other.frames < stop:
            raise ValueError("The new take must cover the edit at the same sample rate")
        if not lanes and not note_parts:
            raise ValueError("Select controls or note parts to edit")
        if any(t.trigger_id is not None and t.part in note_parts for t in lanes):
            raise ValueError("Note edits already include their trigger controls")
        before: list[PerformanceEvent] = []
        after: list[PerformanceEvent] = []
        if not overdub:
            for lane in dict.fromkeys(lanes):
                original = self.lane(lane)
                incoming = other.lane(lane)
                if start:
                    _restore(incoming, start, before)
                if stop < self.frames and (
                    any(p.tick < stop for p in incoming)
                    or any(start <= p.tick < stop for p in original)
                ):
                    _restore(original, stop, after)

        def selected(event: PerformanceEvent, owned: set[tuple[str, str]]) -> bool:
            if _note(event) in owned:
                return True
            return start <= event.tick < stop and (
                isinstance(event, KeyPressure)
                and event.part in note_parts
                or any(t.matches(event) for t in lanes)
            )

        outgoing = _owned(self.events, note_parts, start, stop)
        incoming_notes = _owned(other.events, note_parts, start, stop)
        kept = [e for e in self.events if overdub or not selected(e, outgoing)]
        added = [e for e in other.events if selected(e, incoming_notes)]
        if any(e.tick >= self.frames for e in added):
            raise ValueError("The destination would cut off an inserted note")
        released = {(e.part, e.trigger_id) for e in added if isinstance(e, Release)}
        if incoming_notes - released:
            raise ValueError("Record each inserted note through its release")
        used = {(e.part, e.trigger_id) for e in kept if isinstance(e, Trigger)}
        names: dict[tuple[str, str], str] = {}
        reserved = used | incoming_notes
        index = 0
        for part, name in sorted(incoming_notes):
            if (part, name) in used:
                index += 1
                while (part, f"take-{index}") in reserved:
                    index += 1
                names[part, name] = f"take-{index}"
        for i, event in enumerate(added):
            if (address := _note(event)) is not None and address in names:
                added[i] = event.model_copy(update={"trigger_id": names[address]})
        return self._edited([*before, *after, *kept, *added])

    def passes(self, frames: int) -> list["Take"]:
        """Split an unrolled recording, keeping late releases with their attacks."""
        if type(frames) is not int or frames <= 0 or self.loss_frame is not None:
            raise ValueError("Looping requires a positive length and a complete take")
        groups: list[list[PerformanceEvent]] = [
            [] for _ in range(0, self.frames, frames)
        ]
        owners: dict[tuple[str, str], int] = {}
        for event in self.events:
            index = event.tick // frames
            if (address := _note(event)) is not None:
                if isinstance(event, Trigger):
                    owners[address] = index
                if address not in owners:
                    raise ValueError(f"Missing attack for {address}")
                index = owners[address]
            groups[index].append(
                event.model_copy(update={"tick": event.tick - index * frames})
            )
        held: dict[Lane | tuple[str, int], PerformanceEvent] = {}
        result = []
        for i, group in enumerate(groups):
            offset = i * frames
            length = min(frames, self.frames - offset)
            if group and group[-1].tick >= length:
                # A note held past the boundary still hears pedal and knob
                # changes through its release, but no attacks from the next pass.
                length = group[-1].tick + 1
                group.extend(
                    e.model_copy(update={"tick": e.tick - offset})
                    for e in self.block(offset + frames, offset + length)
                    if _note(e) is None
                )
                group.sort(key=attrgetter("ordinal"))
            events = [e.model_copy(update={"tick": 0}) for e in held.values()]
            for event in group:
                if event.tick >= frames:
                    break
                if isinstance(event, ControlChange) and event.trigger_id is None:
                    held[Lane(control=event.control, part=event.part)] = event
                if isinstance(event, KeyPressure):
                    held[event.part, event.key] = event
            result.append(
                Take(
                    sample_rate=self.sample_rate,
                    origin=self.origin + offset,
                    frames=length,
                    events=_ordered([*events, *group]),
                )
            )
        return result

    def curve(
        self,
        lane: Lane,
        *,
        step_frames: int = 1,
        tolerance: float = 0,
        slew: Slew | None = None,
    ) -> "Take":
        """Print a continuous lane as linear changes, optionally limiting its slope."""
        if self.loss_frame is not None:
            raise ValueError("Cannot edit an incomplete take")
        points = self.lane(lane)
        if not points:
            raise ValueError(f"Missing control lane {lane}")
        knots = simplify(points, tolerance)
        changes = _interpolate(knots, step_frames=step_frames)
        if slew is not None:
            previous = None
            last = changes[0].tick
            for i, point in enumerate(changes):
                previous = slew_value(
                    slew,
                    point.value,
                    previous,
                    Fraction(point.tick - last, self.sample_rate),
                )
                if not -1 <= previous <= 1:
                    raise ValueError("Slew leaves the control range")
                changes[i] = point.model_copy(update={"value": previous})
                last = point.tick
            # Keep following a held final value until it settles or the take ends.
            target = points[-1]
            elapsed = Fraction(step_frames, self.sample_rate)
            for frame in range(last + step_frames, self.frames, step_frames):
                value = slew_value(slew, target.value, previous, elapsed)
                if value == previous:
                    break
                changes.append(
                    target.model_copy(update={"tick": frame, "value": value})
                )
                previous = value
        # Original ordinals preserve ties with notes and unrelated controls.
        combined = [e for e in self.events if not lane.matches(e)]
        combined.extend(changes)
        combined.sort(key=attrgetter("tick", "ordinal"))
        return self._edited(combined)

    def _interval(self, start: int, end: int) -> None:
        if (
            type(start) is not int
            or type(end) is not int
            or not 0 <= start < end <= self.frames
        ):
            raise ValueError("Expected a nonempty frame interval inside the take")

    def _edited(self, events: list[PerformanceEvent]) -> "Take":
        return Take(
            sample_rate=self.sample_rate,
            origin=self.origin,
            frames=self.frames,
            events=_ordered(events),
        )


def simplify(points: Sequence[ControlChange], tolerance: float) -> list[ControlChange]:
    """Reduce linear knots in one lane within an absolute control-value error."""
    if not isfinite(tolerance) or tolerance < 0:
        raise ValueError("Expected finite nonnegative tolerance")
    if not points:
        return []
    first = points[0]
    lane = Lane(control=first.control, part=first.part, trigger_id=first.trigger_id)
    keep = {0, len(points) - 1}
    for i, (a, b) in enumerate(pairwise(points)):
        if not lane.matches(b) or (a.tick, a.ordinal) >= (b.tick, b.ordinal):
            raise ValueError("Expected one ordered control lane")
        if a.tick == b.tick:
            keep.update((i, i + 1))

    # Between knots the error of two straight lines is itself linear.
    # Splitting at its largest absolute value therefore bounds every frame.
    spans = list(pairwise(sorted(keep)))
    while spans:
        left, right = spans.pop()
        worst = tolerance
        split = None
        for i in range(left + 1, right):
            error = abs(
                points[i].value - _linear(points[left], points[right], points[i].tick)
            )
            if error > worst:
                worst, split = error, i
        if split is not None:
            keep.add(split)
            spans.extend([(left, split), (split, right)])
    return [points[i] for i in sorted(keep)]


def _interpolate(
    points: Sequence[ControlChange],
    *,
    step_frames: int = 1,
) -> list[ControlChange]:
    """Print a linear lane at the requested spacing, including all original knots."""
    if type(step_frames) is not int or step_frames < 1:
        raise ValueError("Expected a positive frame spacing")
    result: list[ControlChange] = []
    for point in points:
        if result:
            previous = result[-1]
            for frame in range(previous.tick + step_frames, point.tick, step_frames):
                result.append(
                    previous.model_copy(
                        update={"tick": frame, "value": _linear(previous, point, frame)}
                    )
                )
        result.append(point)
    return result


def _linear(a: ControlChange, b: ControlChange, frame: int) -> float:
    progress = curve_progress((frame - a.tick) / (b.tick - a.tick), 0)
    return a.value + (b.value - a.value) * progress


def _ordered(events: list[PerformanceEvent]) -> list[PerformanceEvent]:
    events.sort(key=attrgetter("tick"))
    return [e.model_copy(update={"ordinal": i}) for i, e in enumerate(events)]


def _restore(
    points: list[ControlChange], frame: int, result: list[PerformanceEvent]
) -> None:
    for point in reversed(points):
        if point.tick == frame:
            return
        if point.tick < frame:
            result.append(point.model_copy(update={"tick": frame}))
            return
    raise ValueError(f"Record the starting control value before frame {frame}")


def _note(event: PerformanceEvent) -> tuple[str, str] | None:
    if isinstance(event, (Trigger, Release, EnvelfoChange)):
        return event.part, event.trigger_id
    if isinstance(event, ControlChange) and event.trigger_id is not None:
        assert event.part is not None
        return event.part, event.trigger_id
    return None


def _owned(
    events: list[PerformanceEvent], parts: Sequence[str], start: int, end: int
) -> set[tuple[str, str]]:
    if not parts:
        return set()
    owned: set[tuple[str, str]] = set()
    seen: set[tuple[str, str]] = set()
    for event in events:
        address = _note(event)
        if address is None or address[0] not in parts:
            continue
        if isinstance(event, Trigger):
            if address in seen:
                raise ValueError(
                    f"Note editing requires distinct trigger identities: {address}"
                )
            seen.add(address)
            if start <= event.tick < end:
                owned.add(address)
        elif address not in seen:
            raise ValueError(f"Missing attack for {address}")
    return owned
