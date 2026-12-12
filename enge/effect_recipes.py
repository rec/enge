"""Editable uFor graphs for common mixing tasks."""

from collections.abc import Sequence

import numpy as np
from ufor import assets, audio_effects, modulation
from ufor.control import Scope
from ufor.samples import processing
from ufor.time import Rate, Timebase

from . import effects


def rhythmic_spectral_capture(
    bpm: float,
    *,
    intervals_cents: Sequence[float] = (0, 400, 700),
    delay_beats: tuple[float, float] = (0.25, 0.5),
    sample_rate: int = 48000,
    maximum_block_frames: int = 1024,
) -> audio_effects.EffectGraph:
    """Hold a stereo chord and echo alternating octave bands at a fixed tempo.

    Send CaptureAction to each voice at selected onsets. Release with
    FreezeAction(frozen=False). Delays round to the nearest analysis hop.
    """
    if not intervals_cents:
        raise ValueError("Provide at least one chord interval")
    if not np.isfinite(bpm) or bpm <= 0 or sample_rate <= 0:
        raise ValueError("Expected positive tempo and sample rate")
    hop = audio_effects.SPECTRAL_FREEZE_HOP_FRAMES
    size = audio_effects.SPECTRAL_FREEZE_WINDOW_FRAMES
    delays = [round(b * 60 * sample_rate / (bpm * hop)) for b in delay_beats]
    if len(delays) != 2 or not all(1 <= d <= 64 for d in delays):
        raise ValueError("Choose two beat delays spanning 1 to 64 analysis hops")
    voices = [
        audio_effects.SpectralFreeze(name=f"voice{i}", transpose_cents=c)
        for i, c in enumerate(intervals_cents)
    ]
    gain = float(-20 * np.log10(len(voices)))
    chord = audio_effects.Mixer(
        name="chord",
        inputs=[audio_effects.MixerInput(name=v.name, gain_db=gain) for v in voices],
    )
    echo = audio_effects.SpectralDelay(
        name="echo",
        bands=[
            audio_effects.SpectralDelayBand(
                upper_bin=b, delay_hops=delays[i % 2], feedback=0.25
            )
            for i, b in enumerate((8, 16, 32, 64, 128, 256, size // 2 + 1))
        ],
    )
    connections = [
        audio_effects.Connection(
            processor=echo.name,
            port="input",
            source=audio_effects.ProcessorSource(processor=chord.name),
        )
    ]
    for voice in voices:
        connections.extend(
            [
                audio_effects.Connection(
                    processor=voice.name,
                    port="input",
                    source=audio_effects.InputSource(input="main"),
                ),
                audio_effects.Connection(
                    processor=chord.name,
                    port=voice.name,
                    source=audio_effects.ProcessorSource(processor=voice.name),
                ),
            ]
        )
    return audio_effects.EffectGraph(
        scope=audio_effects.AttachmentScope.master,
        inputs=[
            audio_effects.GraphInput(
                name="main",
                channels=["left", "right"],
                source=audio_effects.MainStream(),
            )
        ],
        processors=[*voices, chord, echo],
        connections=connections,
        output=audio_effects.ProcessorSource(processor=echo.name),
        maximum_block_frames=maximum_block_frames,
    )


def hybrid_room(
    response: np.ndarray,
    sample_rate: int,
    *,
    crossover_seconds: float = 0.06,
    overlap_seconds: float = 0.04,
    decay_seconds: float = 2,
    damping_hz: float = 6000,
    maximum_block_frames: int = 1024,
) -> effects.PreparedEffects:
    """Prepare a wet mono-to-stereo room from a stereo impulse response.

    The first synthetic return arrives at the crossover. Match total stereo
    energy over the overlap for the requested initial decay and damping.
    """
    start = round(crossover_seconds * sample_rate)
    length = round(overlap_seconds * sample_rate)
    stop = start + length
    first = min(audio_effects.reverb_delay_frames(sample_rate))
    if start < first or length < 2:
        raise ValueError("Crossover must allow the first reverb return and a fade")
    if response.ndim != 2 or response.shape[1] != 2 or len(response) < stop:
        raise ValueError("Supply a stereo response through the end of the overlap")
    early = np.array(response[:stop], dtype=float, copy=True)
    if not np.isfinite(early).all():
        raise ValueError("Expected finite impulse response samples")
    main = audio_effects.GraphInput(
        name="main", channels=["mono"], source=audio_effects.MainStream()
    )
    late = audio_effects.Reverb(
        name="late",
        predelay_seconds=(start - first) / sample_rate,
        maximum_predelay_seconds=crossover_seconds,
        decay_seconds=decay_seconds,
        damping_hz=damping_hz,
        mix=1,
    )
    scope = audio_effects.AttachmentScope.master
    probe = effects.serial_graph(scope, main, [late], maximum_block_frames)
    impulse = np.zeros((stop, 1))
    impulse[0] = 1
    tail = effects.process_audio(
        effects.prepare(probe, sample_rate), {"main": impulse}, backend="native"
    )[start:]
    # Solve ||faded + gain * tail||² = ||measured||², including correlation.
    window = early[start:]
    energy = np.sum(window**2)
    window *= np.cos(np.linspace(0, np.pi / 2, length))[:, None]
    lost = energy - np.sum(window**2)
    if lost <= 0:
        raise ValueError("Choose an overlap with measurable decay")
    cross = np.sum(window * tail)
    power = np.sum(tail**2)
    gain = (np.sqrt(cross**2 + power * lost) - cross) / power
    stereo = ["left", "right"]
    reflections = audio_effects.Convolution(
        name="reflections",
        input_channels=main.channels,
        output_channels=stereo,
        kernels=[
            audio_effects.ConvolutionKernel(
                input_channel="mono", output_channel=c, asset="early", channel=c
            )
            for c in stereo
        ],
    )
    mixer = audio_effects.Mixer(
        name="room",
        inputs=[
            audio_effects.MixerInput(name="reflections"),
            audio_effects.MixerInput(name="late", gain_db=float(20 * np.log10(gain))),
        ],
    )
    connections = []
    for branch in (reflections, late):
        connections.extend(
            [
                audio_effects.Connection(
                    processor=branch.name,
                    port="input",
                    source=audio_effects.InputSource(input=main.name),
                ),
                audio_effects.Connection(
                    processor=mixer.name,
                    port=branch.name,
                    source=audio_effects.ProcessorSource(processor=branch.name),
                ),
            ]
        )
    graph = audio_effects.EffectGraph(
        scope=scope,
        inputs=[main],
        processors=[reflections, late, mixer],
        connections=connections,
        output=audio_effects.ProcessorSource(processor=mixer.name),
        timebases=[Timebase(name="ir", rate=Rate(numerator=sample_rate))],
        assets=[
            assets.AudioAsset(
                name="early",
                location=assets.RelativeFileLocation(path="early.wav"),
                encoding="wav",
                content=assets.ContentIdentity(),
                audio=assets.AudioDescription(
                    timebase="ir", channels=stereo, frames=stop
                ),
            )
        ],
        maximum_block_frames=maximum_block_frames,
    )
    return effects.prepare(graph, sample_rate, audio={"early": early})


def pitch_following_resonance(
    harmonics: Sequence[int] = (1, 2),
    *,
    q: float = 10,
    threshold_db: float = -30,
    maximum_cut_db: float = 9,
    minimum_confidence: float = 0.85,
    maximum_block_frames: int = 1024,
) -> audio_effects.EffectGraph:
    """Reduce loud harmonics of a single pitched source in the stereo average.

    The tracker reports zero for uncertain pitch and at its lower limit.
    Return to unity ratio there so existing cuts decay with the EQ release.
    """
    if not harmonics or any(type(h) is not int or h < 1 for h in harmonics):
        raise ValueError("Select one or more positive integer harmonics")
    if len(set(harmonics)) != len(harmonics):
        raise ValueError("Select each harmonic only once")
    main = audio_effects.GraphInput(
        name="main", channels=["left", "right"], source=audio_effects.MainStream()
    )
    tracker = audio_effects.PitchTracker(
        name="tracker", minimum_confidence=minimum_confidence
    )
    span = tracker.maximum_hz - tracker.minimum_hz
    processors: list[audio_effects.Processor] = [
        audio_effects.ChannelMatrix(
            name="mid",
            input_channels=main.channels,
            output_channels=["mono"],
            coefficients=[[0.5, 0.5]],
        ),
        tracker,
    ]
    source: audio_effects.InputSource | audio_effects.ProcessorSource = (
        audio_effects.InputSource(input=main.name)
    )
    connections = [
        audio_effects.Connection(processor="mid", port="input", source=source),
        audio_effects.Connection(
            processor=tracker.name,
            port="input",
            source=audio_effects.ProcessorSource(processor="mid"),
        ),
    ]
    parameters = []
    routes = []
    for harmonic in harmonics:
        name = f"harmonic{harmonic}"
        low = harmonic * tracker.minimum_hz
        processors.append(
            audio_effects.DynamicEQ(
                name=name,
                center_hz=low,
                q=q,
                threshold_db=threshold_db,
                maximum_cut_db=maximum_cut_db,
                attack_seconds=0.002,
                release_seconds=0.015,
            )
        )
        connections.append(
            audio_effects.Connection(processor=name, port="input", source=source)
        )
        source = audio_effects.ProcessorSource(processor=name)
        for control, unit, base, limit in (
            ("center_hz", modulation.Unit.hz, low, harmonic * tracker.maximum_hz),
            ("ratio", modulation.Unit.ratio, 1, 4),
        ):
            target = modulation.Target(name=name, parameter=control)
            parameters.append(
                modulation.Parameter(
                    target=target,
                    scope=Scope.voice,
                    unit=unit,
                    minimum=base,
                    maximum=limit,
                    default=base,
                )
            )
            points = [modulation.Point(input=0, amount=0)]
            if control == "ratio":
                points.append(modulation.Point(input=1 / span, amount=limit - base))
            points.append(modulation.Point(input=1, amount=limit - base))
            routes.append(
                modulation.Route(
                    name=f"{name}-{control}",
                    source="pitch",
                    target=target,
                    operation=modulation.Operation.add,
                    unit=unit,
                    points=points,
                )
            )
    return audio_effects.EffectGraph(
        scope=audio_effects.AttachmentScope.master,
        inputs=[main],
        processors=processors,
        connections=connections,
        output=source,
        bindings=[processing.FollowerBinding(name="pitch", processor=tracker.name)],
        modulation=modulation.Modulation(
            sources=[
                modulation.Source(name="pitch", scope="voice", minimum=0, maximum=1)
            ],
            parameters=parameters,
            routes=routes,
        ),
        maximum_block_frames=maximum_block_frames,
    )


def frequency_selective_ducking(
    centers_hz: Sequence[float] = (500, 1500, 4000),
    *,
    q: float = 2,
    maximum_cut_db: float = 6,
    threshold_db: float = -30,
    full_cut_db: float = -12,
    attack_seconds: float = 0.005,
    release_seconds: float = 0.12,
    backing: audio_effects.GraphInput | None = None,
    lead: audio_effects.GraphInput | None = None,
    maximum_block_frames: int = 1024,
) -> audio_effects.EffectGraph:
    """Duck the backing alone according to each lead band's linked peak.

    The reduction grows linearly with envelope amplitude between threshold
    and full cut. Each bell has its own cap. Overlapping cuts can add.
    """
    if not threshold_db < full_cut_db < 0:
        raise ValueError("Expected threshold_db < full_cut_db < 0")
    backing = backing or audio_effects.GraphInput(
        name="backing", channels=["left", "right"], source=audio_effects.MainStream()
    )
    lead = lead or audio_effects.GraphInput(
        name="lead", channels=["mono"], source=audio_effects.HostStream(stream="lead")
    )
    processors: list[audio_effects.Processor] = []
    bindings: list[processing.Binding] = []
    bands = []
    connections = [
        audio_effects.Connection(
            processor="duck",
            port="input",
            source=audio_effects.InputSource(input=backing.name),
        )
    ]
    sources = []
    parameters = []
    routes = []
    for i, hz in enumerate(centers_hz):
        band, detector, level = f"band{i}", f"detector{i}", f"level{i}"
        bands.append(
            processing.EqualizerBand(name=band, frequency_hz=hz, gain_db=0, resonance=q)
        )
        processors.append(
            audio_effects.Filter(
                name=detector,
                filters=[
                    processing.ResonantFilter(
                        name=band,
                        response=processing.FilterResponse.bandpass,
                        cutoff_hz=hz,
                        q=q,
                    )
                ],
            )
        )
        processors.append(
            audio_effects.Follower(
                name=level,
                attack_seconds=attack_seconds,
                release_seconds=release_seconds,
            )
        )
        connections.extend(
            [
                audio_effects.Connection(
                    processor=detector,
                    port="input",
                    source=audio_effects.InputSource(input=lead.name),
                ),
                audio_effects.Connection(
                    processor=level,
                    port="input",
                    source=audio_effects.ProcessorSource(processor=detector),
                ),
            ]
        )
        bindings.append(processing.FollowerBinding(name=band, processor=level))
        sources.append(
            modulation.Source(name=band, scope="voice", minimum=0, maximum=1)
        )
        target = modulation.Target(name="duck", parameter=f"{band}-gain_db")
        parameters.append(
            modulation.Parameter(
                target=target,
                scope=Scope.voice,
                unit=modulation.Unit.db,
                minimum=-maximum_cut_db,
                maximum=0,
                default=0,
            )
        )
        routes.append(
            modulation.Route(
                name=f"cut{i}",
                source=band,
                target=target,
                operation=modulation.Operation.add,
                unit=modulation.Unit.db,
                points=[
                    modulation.Point(input=0, amount=0),
                    modulation.Point(input=10 ** (threshold_db / 20), amount=0),
                    modulation.Point(
                        input=10 ** (full_cut_db / 20), amount=-maximum_cut_db
                    ),
                    modulation.Point(input=1, amount=-maximum_cut_db),
                ],
            )
        )
    processors.append(audio_effects.Equalizer(name="duck", bands=bands))
    return audio_effects.EffectGraph(
        scope=audio_effects.AttachmentScope.master,
        inputs=[backing, lead],
        processors=processors,
        connections=connections,
        output=audio_effects.ProcessorSource(processor="duck"),
        bindings=bindings,
        modulation=modulation.Modulation(
            sources=sources, parameters=parameters, routes=routes
        ),
        maximum_block_frames=maximum_block_frames,
    )
