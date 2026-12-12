"""Parallel wet sends with one aligned dry signal."""

from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict
from ufor import audio_effects

from . import effects


class ReturnSnapshot(BaseModel, frozen=True):
    first: effects.EffectSnapshot
    second: effects.EffectSnapshot
    histories: list[np.ndarray]
    tail_frames: int | None
    cutoff: int | None

    model_config = ConfigDict(arbitrary_types_allowed=True)


class WetReturns:
    """Crossfade the input to two wet graphs while their outputs keep ringing.

    Set tail_frames for a one-way transition. The first position of 1 ends
    the first send. Its aligned output is cut after that many more frames.
    """

    def __init__(
        self,
        first: effects.PreparedEffects,
        second: effects.PreparedEffects,
        *,
        backend: Literal["numpy", "native"] = "native",
        tail_frames: int | None = None,
    ) -> None:
        if tail_frames is not None and (
            type(tail_frames) is not int or tail_frames < 0
        ):
            raise ValueError("Expected a nonnegative tail length in frames")
        if first.sample_rate != second.sample_rate or first.channels != second.channels:
            raise ValueError("Wet returns require the same sample rate and channels")
        self.latency_frames = max(first.latency_frames, second.latency_frames)
        self.channels = len(first.channels)
        self.maximum_block_frames = min(
            g.definition.maximum_block_frames for g in (first, second)
        )
        self._histories = [
            np.zeros((self.latency_frames - latency, self.channels))
            for latency in (0, first.latency_frames, second.latency_frames)
        ]
        for g in (first, second):
            graph = g.definition
            if len(graph.inputs) != 1 or graph.inputs[0].channels != g.channels:
                raise ValueError(
                    "Wet returns need one main input matching the output layout"
                )
            # Every path out of the input must pass through a fully wet processor.
            wet = {
                p.name
                for p in graph.processors
                if isinstance(p, (audio_effects.TapDelay, audio_effects.Reverb))
                and p.mix == 1
            }
            if (
                isinstance(graph.output, audio_effects.InputSource)
                or any(
                    isinstance(c.source, audio_effects.InputSource)
                    and c.processor not in wet
                    for c in graph.connections
                )
                or any(
                    r.target.name in wet and r.target.parameter == "mix"
                    for r in graph.modulation.routes
                )
            ):
                raise ValueError("Start each return with a fully wet delay or reverb")
        self._graphs = [effects.OfflineEffects(g, backend) for g in (first, second)]
        self.tail_frames = tail_frames
        self._cutoff: int | None = None

    @property
    def frame(self) -> int:
        return self._graphs[0].frame

    def snapshot(self) -> ReturnSnapshot:
        return ReturnSnapshot(
            first=self._graphs[0].snapshot(),
            second=self._graphs[1].snapshot(),
            histories=[h.copy() for h in self._histories],
            tail_frames=self.tail_frames,
            cutoff=self._cutoff,
        )

    def restore(self, state: ReturnSnapshot) -> None:
        if (
            state.first.frame != state.second.frame
            or state.tail_frames != self.tail_frames
            or len(state.histories) != 3
            or any(
                a.shape != b.shape or b.dtype != np.float64 or not np.isfinite(b).all()
                for a, b in zip(self._histories, state.histories, strict=True)
            )
        ):
            raise ValueError("Incompatible wet return checkpoint")
        graphs = [effects.OfflineEffects(g.definition, g.backend) for g in self._graphs]
        graphs[0].restore(state.first)
        graphs[1].restore(state.second)
        self._graphs = graphs
        self._histories = [h.copy() for h in state.histories]
        self._cutoff = state.cutoff

    def advance(self, audio: np.ndarray, positions: np.ndarray) -> np.ndarray:
        """Process one position per frame. Supply silence to render remaining tails."""
        frames = len(audio)
        if (
            not 0 < frames <= self.maximum_block_frames
            or audio.shape != (frames, self.channels)
            or not np.isfinite(audio).all()
            or positions.shape != (frames,)
            or not np.all((0 <= positions) & (positions <= 1))
        ):
            raise ValueError("Invalid wet return block or pedal position")
        start = self.frame
        end = start + frames
        cutoff = self._cutoff
        actions: list[audio_effects.EffectAction] = []
        if self.tail_frames is not None:
            hits = np.flatnonzero(positions == 1)
            if cutoff is None and len(hits):
                at = start + int(hits[0])
                cutoff = at + self.tail_frames
                actions.append(
                    audio_effects.InputEndAction(
                        tick=at,
                        ordinal=0,
                        input=self._graphs[0].definition.definition.inputs[0].name,
                    )
                )
            if cutoff is not None:
                if np.any(positions[max(0, cutoff - self.tail_frames - start) :] != 1):
                    raise ValueError(
                        "Cannot reverse a one-way transition after the first send ends"
                    )
                if start <= cutoff < end:
                    actions.append(audio_effects.StopAction(tick=cutoff, ordinal=1))
        result = effects.align_block(audio, self._histories[0]).astype(np.float64)
        for i, graph in enumerate(self._graphs):
            send = audio * (positions if i else 1 - positions)[:, None]
            wet = graph.advance(
                {graph.definition.definition.inputs[0].name: send},
                [] if i else actions,
                start,
                end,
            )
            aligned = effects.align_block(wet, self._histories[i + 1])
            if not i and cutoff is not None and cutoff < end:
                aligned[max(0, cutoff - start) :] = 0
                self._histories[i + 1].fill(0)
            result += aligned
        self._cutoff = cutoff
        return result
