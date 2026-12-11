from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest
from test_dynamic_synth import onset
from test_envelfo_latch import latch_score
from test_envelfo_sample_hold import sample_hold_score
from test_envelfo_threshold import threshold_score
from test_lfo_instrument import lfo_settings
from test_sample_instrument import sample_score
from test_synth import check_audio
from ufor.events import EnvelfoChange, LFOChange, PerformanceEvent, Release
from ufor.instrument_trace import RetirementCause, VoiceRetirement, VoiceStart
from ufor.samples import instrument, trace

from enge import live, sample_instrument


@pytest.mark.parametrize(
    "profile",
    [
        "voice",
        "part",
        "instrument",
        "envelope",
        "stages",
        "filters",
        "patch_lfo",
        "patch_stages",
        "threshold_sample",
        "threshold_cue",
        "latch_lfo",
        "latch_stages",
        "latch_threshold",
    ],
)
def test_common_and_slot_generators_preserve_commands_seeds_and_continuation(
    tmp_path: Path, profile: str
) -> None:
    raw = sample_score().model_dump(mode="json")
    if profile.startswith("threshold_"):
        settings = (
            threshold_score(profile.removeprefix("threshold_"), 0.5)
            .body.voices[0]
            .model_dump(mode="json")
        )
        patch = settings["envelfos"]["gesture"]
        patch["envelfos"]["clock"]["rate"] = "20"
        if profile == "threshold_sample":
            patch["events"][0]["delay"] = "1/500"
    elif profile.startswith("latch_"):
        settings = (
            latch_score(profile.removeprefix("latch_"), 0.5, rate_scale=5)
            .body.voices[0]
            .model_dump(mode="json")
        )
    elif profile.startswith("patch_"):
        settings = (
            sample_hold_score(profile.removeprefix("patch_"), 0.5)
            .body.voices[0]
            .model_dump(mode="json")
        )
        patch = settings["envelfos"]["gesture"]
        clock = patch["envelfos"]["clock"]
        if profile == "patch_stages":
            clock = clock["stages"][0]["envelfo"]
        clock["rate"] = "40"
        patch["events"][0]["delay"] = "1/80"
        patch["events"][1]["delay"] = "1/160"
    else:
        settings = lfo_settings(
            profile if profile in ("voice", "part", "instrument") else "voice"
        ).model_dump(mode="json")
        if profile in ("envelope", "stages"):
            envelope = {
                "kind": "envelope",
                "segments": [{"duration": "1/40 s", "to": 1}],
                "release": [{"duration": "1/40 s", "to": 0}],
            }
            if profile == "stages":
                envelope.pop("release")
            else:
                settings["modulation"]["sources"][0]["minimum"] = 0
                settings["modulation"]["routes"][0]["points"][0]["input"] = 0
            settings["envelfos"]["envelfo"] = (
                envelope
                if profile == "envelope"
                else {
                    "kind": "stages",
                    "initial_stage": "rise",
                    "stages": [{"name": "rise", "envelfo": envelope}],
                }
            )
        else:
            settings["envelfos"]["envelfo"].update(
                rate="20", delay="1/40", fade_in="1/40"
            )
    common = raw["body"]["settings"]
    slot = raw["body"]["slots"][0]
    for target in (common, slot):
        target.update(
            {n: deepcopy(settings[n]) for n in ("envelfos", "bindings", "modulation")}
        )
    if profile in ("voice", "part", "instrument"):
        slot["envelfos"]["envelfo"]["rate"] = "35"
        slot["envelfos"]["envelfo"]["scope"] = "voice"
        slot["modulation"]["sources"][0]["scope"] = "voice"
    if profile == "filters":
        for target in (common, slot):
            target["processing"] = {
                "filters": [{"name": "tone", "response": "lowpass", "cutoff_hz": 500}]
            }
            target["modulation"]["parameters"].append(
                {
                    "target": {"name": "filter-tone", "parameter": "cutoff_hz"},
                    "unit": "hz",
                    "scope": "voice",
                    "minimum": 20,
                    "maximum": 10000,
                    "default": 500,
                }
            )
            target["modulation"]["routes"].append(
                {
                    "name": "cutoff",
                    "source": "envelfo",
                    "target": {"name": "filter-tone", "parameter": "cutoff_hz"},
                    "unit": "hz",
                    "operation": "add",
                    "points": [
                        {"input": -1, "amount": 0},
                        {"input": 1, "amount": 2000},
                    ],
                }
            )
    common["envelope"] = {
        "segments": [{"duration": 0, "to": 1}],
        "release": [{"duration": "1/40 s", "to": 0}],
    }
    slot["playback"]["start_delay_seconds"] = 0.00201
    document = instrument.SampleInstrumentScore.model_validate(raw)
    audio = np.full((96000, 2), 0.125)
    if profile == "filters":
        audio *= np.sin(2 * np.pi * np.arange(len(audio))[:, None] * [440, 880] / 48000)
    definition = sample_instrument.prepare(document, {"asset": audio})
    events: list[PerformanceEvent] = [
        onset(0, pitch=440).model_copy(update={"controls": {}}),
        onset(700, "other", "other", pitch=440).model_copy(update={"controls": {}}),
        Release(tick=1800, ordinal=0, part="main", trigger_id="note"),
        Release(tick=2600, ordinal=0, part="other", trigger_id="other"),
        # Both replay partitions observe the first completed release before this onset.
        onset(3401, pitch=440).model_copy(update={"controls": {}}),
    ]
    if profile in ("voice", "envelope", "stages"):
        events.extend(
            EnvelfoChange(
                tick=t,
                ordinal=0,
                name="envelfo",
                part="main",
                trigger_id="note",
                action=a,
            )
            for t, a in ((900, "pause"), (1100, "resume"))
        )
    elif profile == "instrument":
        events.extend(
            [
                LFOChange(tick=900, ordinal=0, name="envelfo", action="pause"),
                LFOChange(tick=1100, ordinal=0, name="envelfo", action="resume"),
                LFOChange(
                    tick=1400, ordinal=0, name="envelfo", action="rate", rate=35.625
                ),
                LFOChange(
                    tick=1600, ordinal=0, name="envelfo", action="seek", position=0.3
                ),
                LFOChange(
                    tick=1700, ordinal=0, name="envelfo", action="shift", offset=-0.125
                ),
            ]
        )
    if profile == "voice":
        events.extend(
            [
                EnvelfoChange(
                    tick=1400,
                    ordinal=0,
                    name="envelfo",
                    part="main",
                    trigger_id="note",
                    action="seek",
                    position=0.3,
                ),
                EnvelfoChange(
                    tick=1600,
                    ordinal=0,
                    name="envelfo",
                    part="main",
                    trigger_id="note",
                    action="shift",
                    offset=-0.125,
                ),
            ]
        )
    actions = trace.prepare(document.body, events, seed=81).actions
    starts = [a for a in actions if isinstance(a, VoiceStart)]
    active_end = 4000
    actions.extend(
        VoiceRetirement(
            tick=active_end,
            ordinal=i,
            voice_id=a.voice_id,
            cause=RetirementCause.transport_stop,
            action="stop",
        )
        for i, a in enumerate(starts)
    )
    expected = sample_instrument.OfflineSampler(definition).advance(actions, 0, 48000)
    engine = live.NativeLiveEngine(
        {"sample": sample_instrument.PersistentSampler(definition, voices=2)}, 48000
    )
    actual = np.empty_like(expected)
    snapshots = []
    for start, end in (
        (0, 40),
        (40, 1200),
        (1200, 2400),
        (2400, 3100),
        (3100, 48000),
    ):
        engine.advance_into(
            {"sample": [a for a in actions if start <= a.tick < end]},
            [],
            start,
            end,
            actual[start:end],
        )
        if end in (40, 2400):
            snapshots.append((end, engine.snapshot()))
    check_audio(tmp_path / "native-sample-generators.wav", actual, expected)
    replay_end = active_end + 997
    for frame, snapshot in snapshots:
        engine.restore(snapshot)
        replay = np.empty_like(actual[frame:replay_end])
        for start in range(frame, replay_end, 997):
            end = min(start + 997, replay_end)
            engine.advance_into(
                {"sample": [a for a in actions if start <= a.tick < end]},
                [],
                start,
                end,
                replay[start - frame : end - frame],
            )
        np.testing.assert_array_equal(replay, actual[frame:replay_end])
