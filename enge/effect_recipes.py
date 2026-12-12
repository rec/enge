"""Editable uFor graphs for common mixing tasks."""

from collections.abc import Sequence

from ufor import audio_effects, modulation
from ufor.control import Scope
from ufor.samples import processing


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
