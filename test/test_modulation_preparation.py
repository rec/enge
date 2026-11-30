"""Native route layout, host metadata and bounded preparation."""

import json
from pathlib import Path

import numpy as np
import pytest
from test_live import native_oscillator_runtime
from test_synth import check_audio
from ufor import modulation
from ufor.envelfo_random import stream_key

from enge import _native, control


@pytest.mark.parametrize("frames", [1, 2])
def test_scaled_route_inputs_keep_authored_source_order(frames: int) -> None:
    raw = control_context("instrument")["modulation"]
    template = raw["routes"][0]
    raw["sources"] = [
        {"name": n, "scope": "instrument", "minimum": 0, "maximum": 1}
        for n in ("b", "c", "a")
    ]
    raw["routes"] = [
        {**template, "name": n, "source": s, "points": points}
        for n, s, points in (
            ("first", "b", [{"input": 0, "amount": 1e200}]),
            ("second", "c", [{"input": 0, "amount": 1e200}]),
            ("zero", "a", [{"input": 0, "amount": 0}, {"input": 1, "amount": 1}]),
        )
    ]
    definition = modulation.Modulation.model_validate(raw)
    signals = {n: np.ones((frames, 2)) for n in ("a", "b", "c")}
    scales = {"zero": np.zeros(frames)}
    native = _native.PreparedModulation(definition.model_dump_json())
    for prepared in (None, native):
        actual = control.modulation_samples(
            definition, signals, frames, prepared=prepared, route_scales=scales
        )
        np.testing.assert_array_equal(actual["processing", "amplitude"], 0)


@pytest.mark.parametrize("scope", ["instrument", "part", "trigger"])
def test_routes_keep_sorted_slots_exact_smoothing_and_latched_events(
    scope: str,
) -> None:
    context = control_context(scope)
    for name, kind, maximum in [("a-key", "key", 127), ("b-velocity", "velocity", 1)]:
        context["modulation"]["sources"].append(
            {"name": name, "scope": "voice", "minimum": 0, "maximum": maximum}
        )
        context["bindings"].append({"kind": kind, "name": name})
        context["modulation"]["routes"].append(
            {**context["modulation"]["routes"][0], "name": name, "source": name}
        )
    prepared = _native.prepare_modulation(48000, json.dumps(context), [], TARGETS)
    np.testing.assert_array_equal(
        prepared[0],
        [
            [0, 3, 0, 1, 0, 127],
            [0, 3, 0, 1, 0, 1],
            [0.25, ["instrument", "part", "trigger"].index(scope), 0, 1, 0, 1],
        ],
    )
    assert prepared[1] == [(0, 1), (0, 1), (48000, 7)]
    assert prepared[2] == [1, 0, 2]
    assert prepared[3] == {"gain": [2]}
    assert prepared[4] == ["voice", "voice", scope]
    assert prepared[5] == ["", "", "gain"]
    assert prepared[13] == {"voice", scope}
    assert prepared[19] == {0: "key", 1: "velocity"}


def test_route_budget_combines_declarations_and_host_targets() -> None:
    text = json.dumps(control_context("instrument"))
    _native.prepare_modulation(48000, text, [], TARGETS, max_records=10)
    with pytest.raises(ValueError):
        _native.prepare_modulation(48000, text, [], TARGETS, max_records=9)
    context = control_context("instrument")
    context["modulation"]["routes"][0]["points"] = [
        {"input": i / 10000, "amount": i / 10000} for i in range(10001)
    ]
    text = json.dumps(context)
    with pytest.raises(ValueError):
        _native.prepare_modulation(48000, text, [], TARGETS)
    prepared = _native.prepare_modulation(48000, text, [], TARGETS, max_records=10009)
    assert len(prepared[18][0][0][1]) == 10001


@pytest.mark.parametrize(
    "failure", ["target", "duplicate_index", "default", "smoothing"]
)
def test_route_preparation_rejects_invalid_host_facts_and_frame_overflow(
    failure: str,
) -> None:
    targets = TARGETS
    context = control_context("instrument")
    if failure == "target":
        targets = [("other", "amplitude", 0, 1, 0, 2)]
    elif failure == "duplicate_index":
        targets = TARGETS + [("other", "amplitude", 0, 1, 0, 2)]
    elif failure == "default":
        targets = [("processing", "amplitude", 0, float("nan"), 0, 2)]
    else:
        context["bindings"][0]["smoothing"] = str(2**63 - 1)
    with pytest.raises(ValueError):
        _native.prepare_modulation(48000, json.dumps(context), [], targets)


def test_expanded_generator_slots_share_the_preparation_budget() -> None:
    context = control_context("voice")
    context["controls"] = {}
    context["bindings"] = [
        {"kind": "envelfo", "name": "z-control", "reference": "shape"}
    ]
    documents = [
        (
            "shape",
            json.dumps(
                {
                    "kind": "envelope",
                    "segments": [{"duration": "0 s", "to": 0} for _ in range(2000)],
                }
            ),
        )
    ]
    route = context["modulation"]["routes"][0]
    context["modulation"]["routes"] = [
        {**route, "name": f"route-{i}"} for i in range(5)
    ]
    with pytest.raises(ValueError):
        _native.prepare_modulation(48000, json.dumps(context), documents, TARGETS)
    prepared = _native.prepare_modulation(
        48000,
        json.dumps(context),
        documents,
        TARGETS,
        max_records=13000,
    )
    assert prepared[12] == {"shape": 0}
    assert prepared[21] == ([], [0, 0, 0, 0, 0], [])
    assert len(prepared[10]) == 5
    args = (48000, 1, 1, prepared[6], prepared[7], prepared[10], prepared[11])
    with pytest.raises(ValueError, match="record limit"):
        _native.GeneratorBank(*args, max_records=10010)
    _native.GeneratorBank(*args, max_records=10011)


def test_sample_hold_routes_reuse_the_key_of_the_generator_reference() -> None:
    context = control_context("voice")
    context["controls"] = {}
    context["modulation"]["sources"][0]["minimum"] = -1
    context["bindings"] = [
        {"kind": "envelfo", "name": "z-control", "reference": "shape"}
    ]
    route = context["modulation"]["routes"][0]
    context["modulation"]["routes"] = [route, {**route, "name": "duplicate-route"}]
    prepared = _native.prepare_modulation(
        48000,
        json.dumps(context),
        [
            (
                "shape",
                json.dumps({"kind": "sample_hold"}),
            )
        ],
        TARGETS,
    )
    key = stream_key(0, "shape:sample-hold")
    assert prepared[12] == {"shape": 0}
    assert prepared[21] == ([], [0, 0], [])
    assert [r[3] for r in prepared[11]] == [key, key]
    _native.GeneratorBank(
        48000, 1, 1, prepared[6], prepared[7], prepared[10], prepared[11]
    )


def test_generator_source_maps_keep_route_order_instead_of_sorting_root_names() -> None:
    context = control_context("instrument")
    context["controls"] = {}
    context["modulation"]["sources"] = [
        {"name": n, "scope": "instrument", "minimum": -1, "maximum": 1}
        for n in ("a-first", "b-second", "c-shared")
    ]
    context["bindings"] = [
        {"kind": "envelfo", "name": n, "reference": r}
        for n, r in [
            ("a-first", "z-root"),
            ("b-second", "a-root"),
            ("c-shared", "z-root"),
        ]
    ]
    route = context["modulation"]["routes"][0]
    context["modulation"]["routes"] = [
        {**route, "name": n, "source": n} for n in ("c-shared", "b-second", "a-first")
    ]
    documents = [
        (n, json.dumps({"kind": "lfo", "scope": "instrument", "rate": "1"}))
        for n in ("a-root", "z-root")
    ]
    prepared = _native.prepare_modulation(
        48000, json.dumps(context), documents, TARGETS
    )
    assert list(prepared[8]) == ["z-root", "a-root"]
    assert prepared[8] == {"z-root": 0, "a-root": 1}
    assert prepared[21] == ([0, 1, 0], [], [])


@pytest.mark.parametrize("failure", ["mapping", "sum"])
def test_shared_arithmetic_failures_zero_the_callback_without_heap_operations(
    tmp_path: Path, failure: str
) -> None:
    count = 1 if failure == "mapping" else 2
    documents = [json.dumps({"kind": "lfo", "rate": "1"})] * count
    bank = _native.GeneratorBank(
        48000, 1, 2, np.array([[0, 0, 0, 1]] * count, dtype=float), documents, [], []
    )
    source = native_oscillator_runtime(bank)
    points = [(-1e308, 0.25), (1e308, 0.75)] if failure == "mapping" else [(0, 1e308)]
    source.set_route_maps(1, [(0, points)] * count)
    runtime = _native.LiveRuntime([source], 48000, 64, 4)
    runtime.submit(0, np.array([[0, 0, 0, 220, 0.2, 0]], dtype=float))
    actual = np.ones((48000, 2))
    with pytest.raises(ValueError, match="non-finite scalar arithmetic"):
        runtime.process_into(actual)
    assert runtime.failed()
    check_audio(tmp_path / "failed-math.wav", actual, np.zeros_like(actual))


def test_sound_settings_supply_shared_defaults_and_ordered_native_filter_slots() -> (
    None
):
    context = json.dumps(
        {"modulation": {}, "bindings": [], "controls": {}, "event_connections": []}
    )
    prepared = _native.prepare_modulation(
        48000,
        context,
        [],
        [
            ("processing", "amplitude", 0, None, 0, 2),
            ("processing", "tuning_cents", 1, None, -120000, 120000),
        ],
        sound_settings=SOUND_SETTINGS,
        max_records=14,
    )
    assert prepared[2][::3] == [1, 25, 12000, 2, 200, 1]
    np.testing.assert_array_equal(
        prepared[14], [[3, 2, 1, 10, 12000, 2, 3], [1, 1, 0, 1, 23976, 4, 5]]
    )
    with pytest.raises(ValueError, match="limit"):
        _native.prepare_modulation(
            48000,
            context,
            [],
            [
                ("processing", "amplitude", 0, None, 0, 2),
                ("processing", "tuning_cents", 1, None, -120000, 120000),
            ],
            sound_settings=SOUND_SETTINGS,
            max_records=13,
        )


@pytest.mark.parametrize(
    ("name", "parameter", "unit", "default", "minimum", "error"),
    [
        ("filter-z", "cutoff_hz", "hz", 18000, 10, None),
        ("filter-z", "cutoff_hz", "hz", 12000, 10, "unit and default"),
        ("filter-z", "q", "db", 2, 1, "unit and default"),
        ("filter-z", "q", "ratio", 2, 0, "domain conflicts"),
        ("processing", "volume_db", "db", 0, -6, "unsupported modulation target"),
    ],
)
def test_shared_target_validation_uses_authored_facts_before_filter_bounds(
    name: str,
    parameter: str,
    unit: str,
    default: float,
    minimum: float,
    error: str | None,
) -> None:
    context = json.dumps(
        {
            "modulation": {
                "parameters": [
                    {
                        "target": {"name": name, "parameter": parameter},
                        "scope": "voice",
                        "unit": unit,
                        "default": default,
                        "minimum": minimum,
                        "maximum": max(4, default + 1),
                    }
                ]
            },
            "bindings": [],
            "controls": {},
            "event_connections": [],
        }
    )
    if error is not None:
        with pytest.raises(ValueError, match=error):
            _native.prepare_modulation(
                48000, context, [], [], sound_settings=SOUND_SETTINGS
            )
    else:
        prepared = _native.prepare_modulation(
            48000, context, [], [], sound_settings=SOUND_SETTINGS
        )
        assert prepared[2][:3] == [18000, 10, 18001]
        assert prepared[14][0, 4] == 12000


@pytest.mark.parametrize("default", [2, 1])
def test_fm_targets_use_graph_defaults_and_keep_filter_slots_after_the_carrier(
    default: float,
) -> None:
    graph = _native.PreparedFm(
        json.dumps(
            {
                "operators": [{"name": "a", "ratio": 2}, {"name": "b"}],
                "edges": [{"source": "a", "destination": "b", "index": 3}],
                "carrier": "b",
                "carrier_level": 0.75,
            }
        ),
        48000,
    )
    context = json.dumps(
        {
            "modulation": {
                "parameters": [
                    {
                        "target": {"name": "operator-a", "parameter": "ratio"},
                        "scope": "voice",
                        "unit": "ratio",
                        "default": default,
                        "minimum": 0.5,
                        "maximum": 4,
                    }
                ]
            },
            "bindings": [],
            "controls": {},
            "event_connections": [],
        }
    )
    slots = [
        ("processing", "amplitude", 0, None, 0, 2),
        ("processing", "tuning_cents", 1, None, -120000, 120000),
    ]
    settings = json.dumps(
        json.loads(SOUND_SETTINGS) | {"modulation": json.loads(context)["modulation"]}
    )
    if default != 2:
        with pytest.raises(ValueError, match="unit and default must match"):
            _native.prepare_modulation(
                48000, context, [], slots, sound_settings=settings, fm=graph
            )
        return
    prepared = _native.prepare_modulation(
        48000, context, [], slots, sound_settings=settings, fm=graph
    )
    assert prepared[2][::3] == [1, 25, 2, 0, 1, 0, 3, 0.75, 12000, 2, 200, 1]


def control_context(scope: str) -> dict:
    target = {"name": "processing", "parameter": "amplitude"}
    return {
        "modulation": {
            "parameters": [
                {
                    "target": target,
                    "unit": "ratio",
                    "scope": "voice",
                    "minimum": 0,
                    "maximum": 2,
                    "default": 1,
                }
            ],
            "sources": [
                {"name": "z-control", "scope": scope, "minimum": 0, "maximum": 1}
            ],
            "routes": [
                {
                    "name": "gain",
                    "source": "z-control",
                    "target": target,
                    "operation": "multiply",
                    "unit": "ratio",
                    "points": [{"input": 0, "amount": 0}, {"input": 1, "amount": 1}],
                }
            ],
        },
        "bindings": [
            {
                "kind": "control",
                "name": "z-control",
                "control": "gain",
                "smoothing": "1/7 s",
            }
        ],
        "controls": {"gain": {"default": 0.25}},
        "event_connections": [],
    }


TARGETS = [("processing", "amplitude", 0, 0.5, -10, 10)]
SOUND_SETTINGS = json.dumps(
    {
        "processing": {
            "tuning_cents": "25 cents",
            "filters": [
                {
                    "name": "z",
                    "response": "notch",
                    "cutoff_hz": "18 kHz",
                    "q": 2,
                    "minimum_hz": 10,
                    "nyquist_ratio": 0.5,
                    "boundary": "clamp",
                    "stages": 2,
                },
                {"name": "a", "response": "highpass", "cutoff_hz": 200, "q": 1},
            ],
        }
    }
)
