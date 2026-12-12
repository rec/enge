"""Prepare sampler source slots and effect buses for native live playback."""

from json import dumps

import numpy as np
from ufor import audio_effects
from ufor.envelfo import Patch
from ufor.samples import instrument, processing
from ufor.samples.source import GranularSource

from . import _native, control, effects, filters, granular, modal, synth
from .sample_instrument import (
    NativeSampleControls,
    NativeSampleGenerators,
    PersistentSampler,
)


def prepare_slots(
    sampler: PersistentSampler,
    runtime: _native.LiveRuntime,
    batch_capacity: int,
    maximum_block_frames: int,
) -> tuple[
    dict[str, int], dict[int, NativeSampleControls], dict[int, NativeSampleGenerators]
]:
    slot_indices: dict[str, int] = {}
    controls_by_source: dict[int, NativeSampleControls] = {}
    generators_by_source: dict[int, NativeSampleGenerators] = {}
    authored_buses = sampler.definition.document.body.effect_buses
    if authored_buses and (sampler.frame or sampler._native_bus_owner):
        raise synth.EngineError("Live sampler effect buses require a fresh sampler")
    for bus in authored_buses:
        graph = bus.graph
        if graph.maximum_block_frames < maximum_block_frames:
            raise synth.EngineError(
                f"Sampler effect bus {bus.name} cannot fit the live block capacity"
            )
        if (
            graph.envelfos
            or graph.bindings
            or graph.modulation.routes
            or graph.modulation.parameters
            or any(
                not isinstance(
                    p,
                    (
                        audio_effects.Gain,
                        audio_effects.Filter,
                        audio_effects.Equalizer,
                        audio_effects.Rectifier,
                        audio_effects.Lofi,
                        audio_effects.AutoPan,
                        audio_effects.PeakFollowerLimiter,
                        audio_effects.OversampledGate,
                        audio_effects.OversampledCompressor,
                        audio_effects.SympatheticStrings,
                        audio_effects.HysteresisDistortion,
                        audio_effects.PlateReverb,
                        audio_effects.TapDelay,
                        audio_effects.ChannelMatrix,
                    ),
                )
                for p in graph.processors
            )
        ):
            raise synth.EngineError(
                f"Sampler effect bus {bus.name} supports static gain, filter, "
                "equalizer, rectifier, LoFi, auto-pan, peak follower limiter, "
                "oversampled gate and compressor, sympathetic strings, hysteresis "
                "distortion, plate reverb, tap delay, "
                "and channel matrices"
            )
    common = sampler.common_settings
    for slot in sampler.definition.document.body.slots:
        sample = sampler.definition.samples.get(slot.name)
        settings = sampler.slot_settings[slot.name]
        envelope = settings.envelope or common.envelope
        assert envelope is not None
        routes = np.array(
            sampler.definition.routes[slot.name],
            dtype=np.float64,
        )
        filter_definitions = [
            *settings.processing.filters,
            *common.processing.filters,
        ]
        filter_values = filters.parameters(
            filter_definitions,
            sampler.definition.sample_rate,
            1,
            backend="native",
        )
        filter_states = filters.initial_states(
            filter_definitions,
            1 if sample is None else sample.samples.shape[1],
            len(sampler.definition.equalizer[slot.name]),
        )
        filter_order = (
            settings.processing.filter_order
            if settings.processing.filters or settings.processing.equalizer
            else common.processing.filter_order
        )
        rows = []
        smoothing = []
        parameters = [0.0] * 12
        filter_groups: list[list[tuple[int, int, int, bool, float, float]]] = []
        equalizer_routes: list[tuple[int, int, int, int, str]] = []
        spatial = sampler.definition.spatial_targets.get(slot.name)
        spatial_indices: list[range] = []
        oscillator_pair_indices = None
        scan_target = None
        grain_start = None
        modal_bank = None
        maps = []
        names = []
        scopes = []
        events: dict[int, str] = {}
        callback_controls: list[
            tuple[int, str, list[float], float, float, float | None, str | None]
        ] = []
        key_pressure_controls: dict[int, int] = {}
        per_key_pressure_controls: list[int] = []
        lfo_parameter_count = 0
        lfo_parameters: dict[int, dict[str, int]] = {}
        route_depth_parameters: list[tuple[int, int, int]] = []
        generator_groups: list[
            tuple[
                processing.SoundSettings,
                synth.PersistentModulation,
                list[int],
                list[tuple[str, str, int]],
                int,
            ]
        ] = []
        for group, template in enumerate((common, settings)):
            bindings = {
                b.name: b
                for b in template.bindings
                if isinstance(b, processing.ControlBinding)
            }
            owners = {p.target.name for p in template.modulation.parameters}
            eq_targets = []
            band_offset = len(settings.processing.equalizer) if group == 0 else 0
            for band_index, band in enumerate(
                template.processing.equalizer, band_offset
            ):
                owner = f"eq-{band.name}"
                if owner not in owners:
                    continue
                width = (
                    "resonance"
                    if band.bandwidth_octaves is None
                    else "bandwidth_octaves"
                )
                index = len(parameters) // 3 + len(eq_targets)
                eq_targets.extend(
                    [(owner, "frequency_hz"), (owner, "gain_db"), (owner, width)]
                )
                equalizer_routes.append(
                    (
                        band_index,
                        index,
                        index + 1,
                        index + 2,
                        band.model_dump_json(),
                    )
                )
            additional_targets = eq_targets.copy()
            if spatial is not None:
                start = len(parameters) // 3 + len(eq_targets)
                spatial_indices.append(range(start, start + len(spatial.targets)))
                additional_targets.extend(("processing", n) for n in spatial.targets)
            if bank := template.processing.modal_bank:
                modal_bank = (
                    bank.model_dump_json(),
                    len(parameters) // 3 + len(additional_targets),
                )
                additional_targets.extend(modal.TARGETS)
            source_targets = []
            if (
                group == 1
                and isinstance(slot, instrument.GeneratedSampleSlot)
                and isinstance(slot.source, GranularSource)
            ):
                grain_start = len(parameters) // 3 + len(additional_targets)
                source_targets = [
                    (n, p, getattr(slot.source, p)) for n, p in granular.TARGETS
                ]
            elif "wavetable" in owners:
                scan_target = len(parameters) // 3 + len(additional_targets)
                source_targets = [
                    (p.target.name, p.target.parameter, p.default)
                    for p in template.modulation.parameters
                    if p.target.name == "wavetable"
                ]
            elif "oscillator-pair" in owners:
                start = len(parameters) // 3 + len(additional_targets)
                oscillator_pair_indices = (start, start + 1)
                source_targets = [
                    ("oscillator-pair", "detune_cents", 0.0),
                    ("oscillator-pair", "depth_scale", 1.0),
                ]
            authored = (
                sampler.definition.authored_settings
                if group == 0
                else sampler.definition.authored_slot_settings.get(slot.name)
            )
            lfo_targets = [
                (p.target.name, p.target.parameter, p.default)
                for p in template.modulation.parameters
                if p.target.is_lfo_parameter()
            ]
            depth_targets = [
                (p.target.name, p.target.parameter, p.default)
                for p in template.modulation.parameters
                if processing.route_depth_name(p.target) is not None
            ]
            lfo_parameter_count += len(lfo_targets) + len(depth_targets)
            prepared = synth._persistent_modulation(
                sampler.definition.sample_rate,
                common.controls,
                authored if authored is not None else template,
                patch_binding_order=[b.name for b in template.bindings]
                if authored is not None
                else None,
                additional_targets=[
                    *((name, field, None) for name, field in additional_targets),
                    *source_targets,
                    *lfo_targets,
                    *depth_targets,
                ],
            )
            controls = prepared[0]
            filter_offset = len(parameters) // 3
            first_lfo = filter_offset + len(additional_targets) + len(source_targets)
            first_filter = first_lfo + len(lfo_targets) + len(depth_targets)
            if template.envelfos:
                generator_groups.append(
                    (
                        template,
                        prepared,
                        [
                            2 * group,
                            2 * group + 1,
                            *range(
                                filter_offset,
                                filter_offset + len(prepared[2]) // 3 - 2,
                            ),
                        ],
                        [
                            (n.removeprefix("envelfo-"), p, first_lfo + i)
                            for i, (n, p, _) in enumerate(lfo_targets)
                        ],
                        len(maps),
                    )
                )
            controls[:, 2] = np.where(
                controls[:, 2] < 2,
                controls[:, 2] + 2 * group,
                controls[:, 2] + filter_offset - 2,
            )
            rows.append(controls)
            events.update({len(names) + i: k for i, k in prepared[19].items()})
            for (
                i,
                name,
                points,
                step,
                duration,
                initial,
                pressure_binding,
            ) in prepared[24]:
                index = len(names) + i
                pressure_group = None
                if pressure_binding is not None:
                    key = control.callback_control_key(bindings[pressure_binding])
                    lane = sampler._callback_depth_lanes[key]
                    key_pressure_controls[index] = lane
                    pressure_group = str(lane)
                elif prepared[4][i] == "trigger":
                    per_key_pressure_controls.append(index)
                callback_controls.append(
                    (index, name, points, step, duration, initial, pressure_group)
                )
            smoothing.extend(prepared[1])
            parameters[group * 6 : group * 6 + 6] = prepared[2][:6]
            parameters.extend(prepared[2][6:])
            filter_groups.append(
                [
                    (
                        first_filter + 2 * i,
                        first_filter + 2 * i + 1,
                        int(stages),
                        bool(boundary),
                        float(minimum),
                        float(maximum),
                    )
                    for i, (
                        _,
                        stages,
                        boundary,
                        minimum,
                        maximum,
                        _,
                        _,
                    ) in enumerate(prepared[14])
                ]
            )
            scopes.extend(prepared[4])
            names.extend(prepared[5])
            maps.extend(prepared[18][0])
        fades = []
        for (
            name,
            scope,
            facts,
            duration,
            interval,
            shape,
        ) in sampler.native_fade_routes[slot.name]:
            default, scope_index, minimum = facts
            start, end = interval
            rows.append(
                np.array(
                    [
                        [
                            default,
                            scope_index,
                            len(parameters) // 3,
                            0,
                            minimum,
                            1,
                        ]
                    ],
                    dtype=np.float64,
                )
            )
            smoothing.append(duration)
            parameters.extend([0, 0, 1])
            scopes.append(scope)
            names.append(name)
            maps.append((0, [(start, 0.0), (end, 1.0)]))
            fades.append(shape)
        stage_names = sampler.stage_control_names.get(slot.name, [])
        named_stage_names = sorted(
            {
                name
                for template in (common, settings)
                for stage in template.modulation_stage_controls()
                for name in stage.duration_depths.keys() | stage.target_depths.keys()
            }
            - set(stage_names)
        )
        if sampler._callback_control_names:
            # Callback timing sums depths in physical MIDI controller order.
            ordered = sorted(
                [*stage_names, *named_stage_names],
                key=lambda n: (sampler.envelope_controller_numbers.get(n, 128), n),
            )
            if stage_names:
                stage_names, named_stage_names = ordered, []
            else:
                named_stage_names = ordered
        stage_controls = (len(names), stage_names) if stage_names else None
        stage_indices = {
            name: len(names) + i
            for i, name in enumerate((*stage_names, *named_stage_names))
        }
        declarations = sampler.definition.document.body.settings.controls
        for name in stage_indices:
            # Raw stage inputs occupy a suffix without modulation routes.
            rows.append(np.array([[declarations[name].default, 1, 0, 0, 0, 1]]))
            smoothing.append((0, 1))
            scopes.append("part")
            names.append(name)
        voice_arguments = (
            sampler.voice_capacity,
            batch_capacity,
            filters.native_inputs(
                filter_definitions,
                filter_states,
                filter_values,
                sampler.definition.sample_rate,
                sampler.definition.equalizer[slot.name],
            ),
            filter_order == processing.FilterOrder.after_amplitude,
        )
        envelope_json = envelope.model_dump_json()
        if isinstance(slot, instrument.GeneratedSampleSlot):
            source = runtime.add_generated_sample(
                slot.source.model_dump_json(),
                slot.mapping.reference_pitch_hz,
                routes,
                envelope_json,
                *voice_arguments,
                direct_gain=slot.direct_gain,
                stage_controls=stage_controls,
                wavetable=sampler.definition.wavetables.get(slot.name),
                scan_target=scan_target,
                residual=sampler.definition.residuals.get(slot.name),
                grains=(
                    *sampler.definition.grain_recordings[slot.name],
                    grain_start,
                    sampler.definition.document.body.maximum_grains,
                )
                if grain_start is not None
                else None,
            )
        else:
            assert sample is not None
            source = runtime.add_sample(
                sample.native_traversal,
                routes,
                envelope_json,
                0,
                *voice_arguments,
                direct_gain=slot.direct_gain,
                stage_controls=stage_controls,
            )
        slot_indices[slot.name] = source
        runtime.set_sample_controls(
            source,
            np.concatenate(rows),
            smoothing,
            parameters,
            maps,
            sampler.context_capacity,
            fades,
            [f for g in reversed(filter_groups) for f in g],
            sorted(equalizer_routes),
            spatial=(
                (
                    sampler.definition.document.body.pan_law,
                    list(zip(*spatial_indices, strict=True)),
                )
                if spatial is not None
                else None
            ),
            spatial_pair_start=spatial.pair_start if spatial is not None else 0,
            oscillator_pair=oscillator_pair_indices,
            modal_bank=modal_bank,
            lfo_parameter_count=lfo_parameter_count,
            named_stage_controls=len(named_stage_names),
            callback_controls=callback_controls,
        )
        controls_by_source[source] = NativeSampleControls(
            names=names,
            scopes=scopes,
            events=events,
            callback_depths=len(callback_controls) > len(per_key_pressure_controls),
            key_pressure_controls=key_pressure_controls,
            per_key_pressure_controls=per_key_pressure_controls,
        )
        if generator_groups:
            bank = _native.GeneratorBank(
                sampler.definition.sample_rate,
                sampler.voice_capacity,
                len(parameters) // 3,
                np.empty((0, 4)),
                [],
                [],
                [],
            )
            generator_maps: list[list[tuple[int, list[tuple[float, float]]]]] = [
                [],
                [],
                [],
                [],
            ]
            metadata = NativeSampleGenerators(
                lfos={},
                voice_lfos={},
                envelopes={},
                stages={},
                scopes=[],
                patch_targets=[],
            )
            route_order: list[tuple[int, int]] = []
            for (
                template,
                prepared,
                parameter_map,
                lfo_slots,
                control_offset,
            ) in generator_groups:
                generators, _, transforms = synth._prepare_native_generators(
                    sampler.definition.sample_rate,
                    sampler.voice_capacity,
                    template,
                    prepared,
                    sampler.controls.tempo_map,
                    stage_controls=stage_indices,
                )
                lfo, envelope, stage, _ = bank.append(generators, parameter_map)
                offsets = [control_offset, *(len(m) for m in generator_maps)]
                route_depth_parameters.extend(
                    (kind, offsets[kind] + route, parameter_map[index])
                    for kind, route, index in prepared[22]
                )
                for name, parameter, index in lfo_slots:
                    if name in prepared[9]:
                        lfo_parameters.setdefault(lfo + prepared[9][name], {})[
                            parameter
                        ] = index
                for target, sources, base in (
                    (
                        metadata.lfos,
                        {
                            n: v
                            for n, v in prepared[8].items()
                            if template.envelfos[n].scope == "instrument"
                        },
                        lfo,
                    ),
                    (metadata.voice_lfos, prepared[9], lfo),
                    (metadata.envelopes, prepared[12], envelope),
                    (metadata.stages, prepared[16], stage),
                ):
                    for name, index in sources.items():
                        target.setdefault(name, []).append(base + index)
                metadata.scopes.extend(sorted(prepared[13]))
                metadata.patch_targets.extend(
                    sorted(synth._patch_child_names(template))
                )
                metadata.patch_targets.extend(
                    n for n, v in template.envelfos.items() if isinstance(v, Patch)
                )
                route_order.extend((k, offsets[k] + i) for k, i in prepared[23])
                for target, mappings in zip(
                    generator_maps, [*prepared[18][1:], transforms], strict=True
                ):
                    target.extend(mappings)
            ordered_controls = {i for k, i in route_order if k == 0}
            route_order.extend(
                (0, i) for i in range(len(maps)) if i not in ordered_controls
            )
            runtime.set_sample_generators(
                source,
                bank,
                generator_maps,
                [(n, p.get("rate"), p.get("depth")) for n, p in lfo_parameters.items()],
                route_depth_parameters,
                route_order=route_order,
            )
            generators_by_source[source] = metadata
    for bus in authored_buses:
        prepared = sampler.effect_buses[bus.name]
        sends = [
            (slot_indices[slot.name], send.gain)
            for slot in sampler.slots.values()
            for send in slot.sends
            if send.bus == bus.name
        ]
        runtime.set_effect_graph(
            *effects.native_live_graph(prepared.renderer.definition),
            batch_capacity,
            sampler_bus=(
                dumps(bus.model_dump(mode="json"), sort_keys=True),
                bus.graph.maximum_block_frames,
                (prepared.input_channels[0], prepared.input_channels[1]),
                sends,
                prepared.returns,
            ),
        )
    return slot_indices, controls_by_source, generators_by_source
