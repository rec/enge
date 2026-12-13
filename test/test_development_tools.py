from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from types import ModuleType
from xml.etree import ElementTree

import pytest


def load_tool(name: str) -> ModuleType:
    source = Path(__file__).resolve().parents[1] / "scripts" / f"{name}.py"
    spec = spec_from_file_location(name, source)
    assert spec is not None and spec.loader is not None
    tool = module_from_spec(spec)
    spec.loader.exec_module(tool)
    return tool


check_wt11_reference = load_tool("check_wt11_reference")
summarize_callback_audit = load_tool("summarize_callback_audit")


def test_callback_summary_combines_reports_and_retains_nonzero_heap_counts(
    tmp_path: Path,
) -> None:
    reports = []
    for i in range(2):
        root = ElementTree.Element("testsuites")
        suite = ElementTree.SubElement(root, "testsuite")
        for _ in range(2):
            case = ElementTree.SubElement(suite, "testcase")
            properties = ElementTree.SubElement(case, "properties")
            ElementTree.SubElement(
                properties,
                "property",
                name="native_callback_heap",
                value=str({"successful": (3, 0, 0, 0), "failed": (1, 2, 3, 4)}),
            )
            ElementTree.SubElement(
                properties,
                "property",
                name="native_call_heap",
                value=str({"successful": (3, 0, 0, 0), "failed": (1, 9, 0, 9)}),
            )
        report = tmp_path / f"audit-{i}.xml"
        ElementTree.ElementTree(root).write(report)
        reports.append(report)
    summary = summarize_callback_audit.summarize(reports)
    assert summary.tests == 4
    assert summary.successful == [12, 0, 0, 0]
    assert summary.failed == [4, 8, 12, 16]
    assert summary.native_call.successful == [12, 0, 0, 0]
    assert summary.native_call.failed == [4, 36, 0, 36]


def test_callback_summary_rejects_reports_without_heap_measurements(
    tmp_path: Path,
) -> None:
    report = tmp_path / "ordinary.xml"
    report.write_text("<testsuites><testsuite><testcase /></testsuite></testsuites>")
    with pytest.raises(ValueError, match="No native_callback_heap"):
        summarize_callback_audit.summarize([report])


@pytest.mark.parametrize("rate", [0, 50, 99])
def test_wt11_reference_check_detects_mismatches_throughout_legal_range(
    rate: int,
) -> None:
    reference = list(range(101))
    check_wt11_reference.compare_rates(reference, reference[:100])
    actual = reference[:100]
    actual[rate] += 1
    with pytest.raises(ValueError, match=f"rates: {rate}$"):
        check_wt11_reference.compare_rates(reference, actual)
    with pytest.raises(ValueError, match="exactly 100"):
        check_wt11_reference.compare_rates(reference, actual[:-1])


def test_reference_table_is_read_as_data_without_executing_source(
    tmp_path: Path,
) -> None:
    reference = tmp_path / "reference.py"
    reference.write_text('raise RuntimeError("must not run")\npr = (1, 2, 3)\n')
    assert check_wt11_reference.rate_table(reference, "pr") == [1, 2, 3]
    with pytest.raises(ValueError, match="Missing table"):
        check_wt11_reference.rate_table(reference, "missing")
    with pytest.raises(ValueError, match="DXconvert revision"):
        check_wt11_reference.check(reference)
