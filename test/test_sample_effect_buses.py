from math import pi, sqrt
from pathlib import Path
from typing import Literal

import numpy as np
import pytest
from test_sample_instrument import sample_score
from test_synth import check_audio
from ufor import audio_effects, instrument_trace
from ufor.events import PerformanceEvent, Release, Trigger
from ufor.samples.instrument import SampleInstrumentScore
from ufor.samples.processing import EqualizerBand, FilterResponse, ResonantFilter

from enge import effects, live, sample_instrument
from enge.synth import EngineError


@pytest.mark.parametrize(
    ("gain_db", "generated", "processor_kind"),
    [
        (0.0, False, "gain"),
        (-6.0, False, "gain"),
        (-6.0, True, "gain"),
        (0.0, False, "matrix"),
        (0.0, False, "filter"),
        (0.0, False, "equalizer"),
    ],
    ids=["identity", "gain", "generated-shaped", "matrix", "filter", "equalizer"],
)
def test_sampler_mixes_post_pan_sends_and_restores_shared_tails(
    tmp_path: Path,
    gain_db: float,
    generated: bool,
    processor_kind: Literal["gain", "matrix", "filter", "equalizer"],
) -> None:
    rate = 48000
    raw = sample_score(frames=rate).model_dump(mode="json")
    raw["outputs"][0]["stream"]["channels"] = ["left", "right", "aux-left", "aux-right"]
    raw["assets"][0]["audio"]["channels"] = ["mono"]
    raw["body"]["slices"][0]["end_frame"] = 48 if generated else 8
    pan = [
        {"input": "mono", "output": output, "gain": sqrt(0.5)}
        for output in ("aux-left", "aux-right")
    ]
    raw["body"]["slots"] = [
        {
            "name": name,
            "slice": "slice",
            "mapping": {"lowest_key": key, "highest_key": key, "pitch_tracking": False},
            "channels": pan,
            "processing": {"pan": -1},
            "playback": {"mode": "one_shot"},
            "direct_gain": direct,
            "sends": [{"bus": "trim", "gain": trim}, {"bus": "echo", "gain": echo}],
        }
        for name, key, direct, trim, echo in [
            ("first", 60, 0.5, 0.5, 0.75),
            ("second", 61, 0.0, 0.25, 0.5),
        ]
    ]
    if generated:
        raw["body"]["settings"]["controls"] = {"window": {"default": 1}}
        raw["body"]["slots"][0]["source_window"] = {
            "offset_depths": {"window": 2},
            "end_depths": {"window": -1},
        }
        slot = raw["body"]["slots"][1]
        del slot["slice"], slot["playback"]
        slot["mapping"]["reference_pitch_hz"] = 440
        slot["source"] = {"kind": "sine", "phase_cycles": 0.25}
        slot["envelope"] = {
            "segments": [
                {"duration": "1/3000 s", "to": 1, "progress_table": [0, 0.25, 1]}
            ],
            "release": [{"duration": 0, "to": 0}],
        }
    tap = audio_effects.TapDelay(
        name="delay", delay_seconds=0.001, maximum_delay_seconds=0.003, feedback=0.5
    )
    trim = (
        audio_effects.ChannelMatrix(
            name="matrix",
            input_channels=["left", "right"],
            output_channels=["left", "right"],
            coefficients=[[0.25, 0.125], [0.5, 0.75]],
        )
        if processor_kind == "matrix"
        else audio_effects.Gain(name="gain", gain_db=gain_db)
    )
    if processor_kind == "filter":
        trim = audio_effects.Filter(
            name="filter",
            filters=[
                ResonantFilter(
                    name="lowpass",
                    response=FilterResponse.lowpass,
                    cutoff_hz=rate / 4,
                    q=0.5,
                )
            ],
        )
    if processor_kind == "equalizer":
        trim = audio_effects.Equalizer(
            name="equalizer",
            bands=[
                EqualizerBand(
                    name=f"band-{i}",
                    frequency_hz=rate / 4,
                    gain_db=level,
                    resonance=0.5 * 10 ** (-level / 40),
                )
                for i, level in enumerate((6, -3))
            ],
        )
    raw["body"]["effect_buses"] = [
        {
            "name": name,
            "input_channels": ["aux-left", "aux-right"],
            "graph": effects.serial_graph(
                audio_effects.AttachmentScope.instrument,
                audio_effects.GraphInput(
                    name="send",
                    channels=["left", "right"],
                    source=audio_effects.MainStream(),
                ),
                [processor],
                block,
                owner=raw["name"],
            ),
            "returns": [
                {"input": "left", "output": left, "gain": gain},
                {"input": "right", "output": right, "gain": gain},
            ],
        }
        for name, processor, block, left, right, gain in [
            ("trim", trim, 193, "aux-right", "aux-left", 0.5),
            ("echo", tap, 127, "left", "right", 1.0),
        ]
    ]
    score = SampleInstrumentScore.model_validate(raw)
    audio = np.zeros((rate, 1))
    audio[:48] = 0.25
    prepared = sample_instrument.prepare(score, {"asset": audio})
    events: list[PerformanceEvent] = [
        Trigger(tick=0, ordinal=0, part="main", trigger_id="first", key=60),
        Trigger(tick=4, ordinal=0, part="main", trigger_id="second", key=61),
    ]
    if generated:
        events.append(Release(tick=68, ordinal=0, part="main", trigger_id="second"))
    trace = sample_instrument.prepare_trace(score.body, events, 0)

    # Keep a full-length run for each backend. The remaining cases need only
    # the first 64 repeats of the same feedback delay.
    render_end = rate if processor_kind == "gain" and gain_db == 0 else 64 * 48
    expected = np.zeros((rate, len(prepared.channels)))
    file_frames = 45 if generated else 8
    expected[:file_frames, 2] = 0.125
    second = np.full(8, 0.25)
    if generated:
        age = np.arange(64)
        level = np.interp(age, [0, 8, 16], [0, 0.25, 1])
        second = level * np.cos(2 * pi * age * 440 / rate)
    trim_level = 0.5 * (0.25 if processor_kind == "matrix" else 10 ** (gain_db / 20))
    expected[:file_frames, 3] += 0.25 * trim_level * 0.5
    expected[4 : 4 + len(second), 3] += second * trim_level * 0.25
    if processor_kind == "matrix":
        expected[:file_frames, 2] += 0.25 * 0.5 * 0.5 * 0.5
        expected[4 : 4 + len(second), 2] += second * 0.5 * 0.5 * 0.25
    if processor_kind == "filter":
        # A lowpass at one quarter of the sample rate with Q=1/2 has
        # denominator [1, 0, 0] and numerator [1/4, 1/2, 1/4].
        expected[:, 3] = np.convolve(expected[:, 3], [0.25, 0.5, 0.25])[:rate]
    if processor_kind == "equalizer":
        # With this Q and center frequency, each band's denominator is unity.
        for level in (6, -3):
            gain = 10 ** (level / 20)
            kernel = [(1 + gain) / 2, 0, (1 - gain) / 2]
            expected[:, 3] = np.convolve(expected[:, 3], kernel)[:rate]
    for frame in range(48, rate, 48):
        decay = 0.5 ** (frame // 48 - 1)
        expected[frame : frame + file_frames, 0] += 0.25 * decay * 0.75
        length = min(len(second), rate - frame - 4)
        expected[frame + 4 : frame + 4 + length, 0] += second[:length] * decay * 0.5
    np.testing.assert_allclose(expected[render_end:], 0, rtol=0, atol=2e-12)
    for backend in ("numpy", "native"):
        sampler = sample_instrument.OfflineSampler(prepared, backend)
        actual = np.zeros_like(expected)
        actual[:32] = sampler.advance([a for a in trace.actions if a.tick < 32], 0, 32)
        snapshot = sample_instrument.SamplerSnapshot.model_validate_json(
            sampler.snapshot().model_dump_json()
        )
        assert len(snapshot.voices) == (2 if generated else 0)
        assert set(snapshot.effect_buses) == {"trim", "echo"}
        restored = sample_instrument.OfflineSampler(prepared, backend)
        with pytest.raises(EngineError, match="incompatible effect bus state"):
            restored.restore(snapshot.model_copy(update={"effect_buses": {}}))
        assert restored.frame == 0
        restored.restore(snapshot)
        for start, end in ((32, 57), (57, 269), (269, render_end)):
            actual[start:end] = restored.advance(
                [a for a in trace.actions if start <= a.tick < end], start, end
            )
        check_audio(tmp_path / f"shared-sampler-bus-{backend}.wav", actual, expected)

    dry = np.zeros_like(expected)
    dry[:file_frames, 2] = 0.125
    check_native_bus_returns(
        prepared, list(trace.actions), expected, dry, tmp_path, render_end
    )


def check_native_bus_returns(
    prepared: sample_instrument.PreparedSampler,
    actions: list[instrument_trace.TraceAction],
    expected: np.ndarray,
    dry: np.ndarray,
    tmp_path: Path,
    render_end: int,
) -> None:
    def owner(
        master: effects.PreparedEffects | None = None, block: int = 127
    ) -> live.NativeLiveEngine:
        return live.NativeLiveEngine(
            {"sample": sample_instrument.PersistentSampler(prepared, voices=2)},
            block,
            master,
        )

    graph = audio_effects.EffectGraph(
        scope=audio_effects.AttachmentScope.master,
        maximum_block_frames=127,
        inputs=[
            audio_effects.GraphInput(
                name="main",
                channels=prepared.channels,
                source=audio_effects.MainStream(),
            ),
            audio_effects.GraphInput(
                name="dry",
                channels=prepared.channels,
                source=audio_effects.InstrumentStream(
                    instrument="sample", tap="pre_effect"
                ),
            ),
        ],
        processors=[audio_effects.Gain(name="passthrough", gain_db=0)],
        connections=[
            audio_effects.Connection(
                processor="passthrough",
                port="input",
                source=audio_effects.InputSource(input="main"),
            )
        ],
        output=audio_effects.ProcessorSource(processor="passthrough"),
    )
    master = effects.prepare(graph, prepared.sample_rate)
    post = graph.inputs[1].model_copy(
        update={
            "source": audio_effects.InstrumentStream(
                instrument="sample", tap="post_effect"
            )
        }
    )
    untouched = sample_instrument.PersistentSampler(prepared, voices=2)
    with pytest.raises(EngineError, match="no post-effect instrument tap"):
        live.NativeLiveEngine(
            {"sample": untouched},
            127,
            effects.prepare(
                graph.model_copy(update={"inputs": [graph.inputs[0], post]}),
                prepared.sample_rate,
            ),
        )
    assert untouched.effect_buses
    attachment = effects.prepare(
        effects.serial_graph(
            audio_effects.AttachmentScope.instrument,
            graph.inputs[0],
            [audio_effects.Gain(name="level", gain_db=-6)],
            127,
            owner="sample",
        ),
        48000,
    )
    combined = effects.prepare(
        audio_effects.EffectGraph(
            scope=audio_effects.AttachmentScope.master,
            maximum_block_frames=127,
            inputs=[*graph.inputs, post.model_copy(update={"name": "wet"})],
            processors=[
                audio_effects.Mixer(
                    name="sum",
                    inputs=[audio_effects.MixerInput(name=n) for n in ("dry", "wet")],
                )
            ],
            connections=[
                audio_effects.Connection(
                    processor="sum", port=n, source=audio_effects.InputSource(input=n)
                )
                for n in ("dry", "wet")
            ],
            output=audio_effects.ProcessorSource(processor="sum"),
        ),
        48000,
    )
    for mode in ("native", "live"):
        attached = (
            live.NativeLiveEngine(
                {"sample": untouched},
                127,
                combined,
                instrument_effects={"sample": attachment},
            )
            if mode == "live"
            else live.LiveEngine(
                {"sample": sample_instrument.OfflineSampler(prepared, "native")},
                effects.OfflineEffects(combined, "native"),
                instrument_effects={"sample": attachment},
            )
        )
        mixed = np.zeros_like(expected)
        for start in range(0, render_end, 127):
            end = min(render_end, start + 127)
            attached.advance_into(
                {"sample": [a for a in actions if start <= a.tick < end]},
                [],
                start,
                end,
                mixed[start:end],
            )
        check_audio(
            tmp_path / f"sampler-taps-{mode}.wav",
            mixed,
            dry + expected * 10 ** (-6 / 20),
        )
    bypass = owner()
    with pytest.raises(EngineError, match="require a host effect chain"):
        bypass.advance_into(
            {"sample": actions},
            [audio_effects.StopAction(tick=0, ordinal=0)],
            0,
            32,
            np.empty((32, len(prepared.channels))),
        )
    assert bypass.frame == 0
    bypass.snapshot()
    with pytest.raises(EngineError, match="cannot fit the live block capacity"):
        owner(block=128)

    expected_dry = owner(
        effects.prepare(
            graph.model_copy(
                update={
                    "connections": [
                        graph.connections[0].model_copy(
                            update={"source": audio_effects.InputSource(input="dry")}
                        )
                    ]
                }
            ),
            prepared.sample_rate,
        )
    )
    tapped = np.empty((127, len(prepared.channels)))
    expected_dry.advance_into({"sample": actions}, [], 0, 127, tapped)
    np.testing.assert_array_equal(tapped, dry[:127])

    engine = owner(master)
    output = np.zeros_like(expected)
    engine.advance_into(
        {"sample": [a for a in actions if a.tick < 32]}, [], 0, 32, output[:32]
    )
    snapshot = engine.snapshot()
    metadata = snapshot.source_states["sample"]
    assert isinstance(metadata, sample_instrument.PersistentSamplerSnapshot)
    assert not metadata.state.effect_buses
    modified = prepared.document.model_dump(mode="json")
    modified["body"]["effect_buses"][0]["returns"][0]["gain"] = 1.0
    differing = sample_instrument.prepare(
        SampleInstrumentScore.model_validate(modified),
        {"asset": prepared.samples["first"].samples},
    )
    other = live.NativeLiveEngine(
        {"sample": sample_instrument.PersistentSampler(differing, voices=2)},
        127,
        master,
    )
    with pytest.raises(ValueError, match="different live sampler effect buses"):
        other.restore(snapshot)
    assert other.frame == 0
    engine = owner(master)
    engine.restore(snapshot)
    for start in range(32, render_end, 127):
        end = min(start + 127, render_end)
        engine.advance_into(
            {"sample": [a for a in actions if start <= a.tick < end]},
            [],
            start,
            end,
            output[start:end],
        )
    check_audio(tmp_path / "native-live-sample-buses.wav", output, expected)
