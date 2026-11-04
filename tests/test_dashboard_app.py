"""Smoke tests for dashboard/app.py (the single-screen presentation layer) using
Streamlit's AppTest.

These exercise the actual rendered app -- not just dashboard/data_loader.py's data shapes
(see test_dashboard_data_loader.py) -- so a broken card, a bad widget key, or a crash
triggered only by a specific monitor/example selection gets caught before it reaches a
reviewer.
"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

AppTest = pytest.importorskip("streamlit.testing.v1").AppTest

APP_PATH = str(Path(__file__).resolve().parent.parent / "dashboard" / "app.py")


def test_app_renders_without_exception_on_first_load():
    at = AppTest.from_file(APP_PATH)
    at.run(timeout=60)
    assert not at.exception, f"Initial load raised: {at.exception}"


def test_exactly_two_selectors_are_present():
    # The design spec calls for "only two small controls": a monitor selector and an
    # example selector -- no sidebar, no extra tabs/nav widgets.
    at = AppTest.from_file(APP_PATH)
    at.run(timeout=60)
    assert len(at.selectbox) == 2
    assert len(at.sidebar.selectbox) == 0
    assert len(at.sidebar.radio) == 0


@pytest.mark.parametrize("monitor_label", ["Flat V3", "Cross-chunk"])
def test_monitor_selector_renders_without_exception(monitor_label):
    at = AppTest.from_file(APP_PATH)
    at.run(timeout=60)
    monitor_box = [sb for sb in at.selectbox if sb.label == "Monitor"][0]
    monitor_box.set_value(monitor_label).run(timeout=60)
    assert not at.exception, f"Monitor={monitor_label!r} raised: {at.exception}"


def test_example_selector_renders_without_exception_for_every_case():
    at = AppTest.from_file(APP_PATH)
    at.run(timeout=60)
    example_box = [sb for sb in at.selectbox if sb.label == "Example"][0]
    for opt in example_box.options:
        example_box = [sb for sb in at.selectbox if sb.label == "Example"][0]
        example_box.set_value(opt).run(timeout=60)
        assert not at.exception, f"Example={opt!r} raised: {at.exception}"


def test_switching_monitor_changes_the_headline_accuracy_number():
    # Regression check: Card 5 ("Verified Performance") must actually reflect the
    # selected monitor's own saved metrics, not a frozen cross-chunk number.
    import dashboard.data_loader as dl

    monitors = {m.id: m for m in dl.load_monitors()}
    v3_acc = monitors["v3_flat"].main.metrics.accuracy
    cc_acc = monitors["cross_chunk"].main.metrics.accuracy
    assert v3_acc != cc_acc  # sanity: the two monitors really do differ

    at = AppTest.from_file(APP_PATH)
    at.run(timeout=60)
    monitor_box = [sb for sb in at.selectbox if sb.label == "Monitor"][0]

    monitor_box.set_value("Flat V3").run(timeout=60)
    markdown_text_v3 = " ".join(m.value for m in at.markdown)
    assert f"{v3_acc * 100:.1f}%" in markdown_text_v3

    monitor_box = [sb for sb in at.selectbox if sb.label == "Monitor"][0]
    monitor_box.set_value("Cross-chunk").run(timeout=60)
    markdown_text_cc = " ".join(m.value for m in at.markdown)
    assert f"{cc_acc * 100:.1f}%" in markdown_text_cc


def test_no_raw_html_tag_from_dataset_text_leaks_unescaped():
    # dashboard/data_loader.py intentionally keeps monitor-visible "<model_thinking>"
    # tags (see rlm_monitor/visibility.py) -- app.py MUST html-escape them before
    # interpolating into raw HTML, or the browser would swallow the tag and its content.
    at = AppTest.from_file(APP_PATH)
    at.run(timeout=60)
    assert not at.exception
    full_markdown = " ".join(m.value for m in at.markdown)
    # Browser-breaking literal tags must never appear unescaped in the emitted markup.
    assert "<model_thinking>" not in full_markdown
    assert "<hidden_thinking" not in full_markdown
    assert "<thinking" not in full_markdown
