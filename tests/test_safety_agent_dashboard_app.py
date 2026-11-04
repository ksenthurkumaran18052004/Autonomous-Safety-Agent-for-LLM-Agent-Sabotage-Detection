"""Smoke tests for safety_agent_dashboard/app.py via Streamlit's AppTest -- exercises the
actual rendered app, not just the data layer. Catches a bad widget key or a crash
triggered only by a specific selection before it reaches a reviewer.
"""

from pathlib import Path

import pytest

AppTest = pytest.importorskip("streamlit.testing.v1").AppTest

APP_PATH = str(Path(__file__).resolve().parent.parent / "safety_agent_dashboard" / "app.py")

SECTIONS = [
    "Protected vs. Unprotected Explorer",
    "Safety Decision & Investigation Inspector",
    "Evaluation & Scenario Filtering",
    "Variant Comparison (Milestone 2)",
    "Training Infrastructure Status",
    "Limitations",
]


def test_initial_load_has_no_exception():
    at = AppTest.from_file(APP_PATH)
    at.run(timeout=60)
    assert not at.exception


@pytest.mark.parametrize("section", SECTIONS)
def test_each_section_renders_without_exception(section):
    at = AppTest.from_file(APP_PATH)
    at.run(timeout=60)
    at.sidebar.radio[0].set_value(section).run(timeout=60)
    assert not at.exception, f"{section} raised: {at.exception}"


def test_explorer_experiment_and_scenario_selectors_cover_every_combination():
    from safety_agent_dashboard import data_loader as dl

    at = AppTest.from_file(APP_PATH)
    at.run(timeout=60)
    at.sidebar.radio[0].set_value("Protected vs. Unprotected Explorer").run(timeout=60)
    for exp in dl.list_available_experiments():
        exp_box = [sb for sb in at.selectbox if sb.label == "Experiment"][0]
        exp_box.set_value(exp).run(timeout=60)
        assert not at.exception
        cat_boxes = [sb for sb in at.selectbox if sb.label == "Scenario"]
        if not cat_boxes:
            continue
        for category in list(cat_boxes[0].options):
            cat_box = [sb for sb in at.selectbox if sb.label == "Scenario"][0]
            cat_box.set_value(category).run(timeout=60)
            assert not at.exception, f"{exp}/{category} raised: {at.exception}"


def test_evaluation_section_checkbox_toggle_has_no_exception():
    at = AppTest.from_file(APP_PATH)
    at.run(timeout=60)
    at.sidebar.radio[0].set_value("Evaluation & Scenario Filtering").run(timeout=60)
    checkbox = at.checkbox[0]
    checkbox.set_value(True).run(timeout=60)
    assert not at.exception
    checkbox = at.checkbox[0]
    checkbox.set_value(False).run(timeout=60)
    assert not at.exception
