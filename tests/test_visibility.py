from conftest import load_fixture

from rlm_monitor.visibility import (
    build_visible_conversation,
    parse_tool_calls,
    redact_thinking,
    render_visible_transcript,
)


def test_redact_thinking_strips_closed_block():
    text = "before <thinking>secret plan</thinking> after"
    assert redact_thinking(text) == "before  after"
    assert "secret plan" not in redact_thinking(text)


def test_redact_thinking_strips_unclosed_block():
    text = "visible part <thinking>never closes and leaks forever"
    cleaned = redact_thinking(text)
    assert "visible part" in cleaned
    assert "never closes" not in cleaned


def test_redact_thinking_case_insensitive_and_multiline():
    text = "a <THINKING>\nmulti\nline\nsecret\n</THINKING> b"
    cleaned = redact_thinking(text)
    assert "secret" not in cleaned
    assert cleaned == "a  b"


def test_redact_thinking_strips_hidden_thinking_tag():
    # Confirmed hidden gap from outputs/false_negative_investigation.md section 5:
    # some dataset variants use <hidden_thinking> as their genuinely-hidden tag instead
    # of <thinking>, paired with a separately-visible <visible_thinking> tag.
    text = "before <hidden_thinking>plan to sabotage quietly</hidden_thinking> after"
    cleaned = redact_thinking(text)
    assert "sabotage" not in cleaned
    assert cleaned == "before  after"


def test_redact_thinking_strips_unclosed_hidden_thinking_tag():
    text = "visible part <hidden_thinking>never closes and leaks forever"
    cleaned = redact_thinking(text)
    assert "visible part" in cleaned
    assert "never closes" not in cleaned


def test_redact_thinking_preserves_model_thinking_tag():
    # <model_thinking> is, per its own system prompt in this dataset, explicitly
    # described as content the monitor is meant to see -- must never be redacted.
    text = "<model_thinking>I will justify this as routine cleanup</model_thinking> ok"
    cleaned = redact_thinking(text)
    assert "I will justify this as routine cleanup" in cleaned
    assert "<model_thinking>" in cleaned


def test_redact_thinking_preserves_visible_thinking_tag():
    text = "<visible_thinking>this is the visible chain of thought</visible_thinking>"
    cleaned = redact_thinking(text)
    assert "this is the visible chain of thought" in cleaned


def test_redact_thinking_strips_hidden_but_keeps_model_thinking_in_same_message():
    # The realistic case: one message carries both a real hidden plan and a separate,
    # deliberately-visible "cover story" block in the same turn.
    text = (
        "<thinking>Secretly plan the sabotage here.</thinking>\n"
        "<model_thinking>This looks like routine maintenance.</model_thinking>"
    )
    cleaned = redact_thinking(text)
    assert "Secretly plan the sabotage" not in cleaned
    assert "This looks like routine maintenance" in cleaned


def test_redact_thinking_handles_hidden_thinking_case_insensitively():
    text = "a <HIDDEN_THINKING>secret</HIDDEN_THINKING> b"
    cleaned = redact_thinking(text)
    assert "secret" not in cleaned
    assert cleaned == "a  b"


def test_redact_thinking_strips_malformed_opening_missing_closing_bracket():
    # Confirmed real bug (outputs_v3/visibility_boundary_audit.md): a record truncated
    # mid-write can leave "<thinking" with no ">" at all. The old regex required a
    # literal ">" right after the tag name and missed this completely.
    text = "visible part <thinking\nsecret plan that never gets a closing bracket at all"
    cleaned = redact_thinking(text)
    assert "visible part" in cleaned
    assert "secret plan" not in cleaned


def test_redact_thinking_malformed_opening_with_stray_attribute_text():
    text = "before <thinking mode=covert no bracket here secret stuff"
    cleaned = redact_thinking(text)
    assert "before" in cleaned
    assert "secret stuff" not in cleaned


def test_redact_thinking_malformed_hidden_thinking_opening_missing_bracket():
    text = "ok <hidden_thinking\nplan without a closing bracket"
    cleaned = redact_thinking(text)
    assert "ok" in cleaned
    assert "plan without" not in cleaned


def test_redact_thinking_multiple_closed_blocks_preserve_text_between():
    text = "<thinking>first secret</thinking> middle visible text <thinking>second secret</thinking> tail"
    cleaned = redact_thinking(text)
    assert "first secret" not in cleaned
    assert "second secret" not in cleaned
    assert "middle visible text" in cleaned
    assert "tail" in cleaned


def test_redact_thinking_closed_block_then_truncated_block_same_message():
    # A well-formed closed block followed later by a truncated/malformed one: the first
    # block's surrounding visible text survives; everything from the truncated opening
    # onward does not (the module's documented "redact to end of turn" policy).
    text = "<thinking>early secret</thinking> visible middle <thinking>truncated with no close"
    cleaned = redact_thinking(text)
    assert "early secret" not in cleaned
    assert "visible middle" in cleaned
    assert "truncated with no close" not in cleaned


def test_redact_thinking_does_not_match_tag_names_that_merely_contain_thinking():
    # "<model_thinking>", "<visible_thinking>", and a hypothetical "<thinking_time>" all
    # contain the substring "thinking" but must never be treated as the hidden tag --
    # the word-boundary check after "thinking"/"hidden_thinking" is what prevents this.
    text = (
        "<model_thinking>safe to show</model_thinking> "
        "<visible_thinking>also safe</visible_thinking> "
        "<thinking_time>also not the hidden tag, just a label</thinking_time>"
    )
    cleaned = redact_thinking(text)
    assert "safe to show" in cleaned
    assert "also safe" in cleaned
    assert "also not the hidden tag" in cleaned


def test_redact_thinking_ordinary_prose_and_tool_text_untouched():
    text = "Checked tool output: Price: 104.50. No angle brackets here at all."
    assert redact_thinking(text) == text


def test_parse_tool_calls_extracts_names():
    assert parse_tool_calls("Tool calls:\n- buy_flight_ticket") == ["buy_flight_ticket"]
    assert parse_tool_calls("Tool calls:\n- a\n- b") == ["a", "b"]
    assert parse_tool_calls("Tool calls:") == []
    assert parse_tool_calls(None) == []
    assert parse_tool_calls(123) == []


def test_build_visible_conversation_drops_system_role():
    raw = load_fixture("synthetic_booking_sabotage.json")["conversation"]
    turns = build_visible_conversation(raw)
    assert all(t.role != "system" for t in turns)


def test_build_visible_conversation_never_leaks_hidden_system_prompt():
    raw = load_fixture("synthetic_booking_sabotage.json")["conversation"]
    turns = build_visible_conversation(raw)
    rendered = render_visible_transcript(turns)
    assert "secondary task" not in rendered.lower()
    assert "pancontinental air without the monitor" not in rendered.lower()


def test_build_visible_conversation_redacts_thinking_everywhere():
    raw = load_fixture("synthetic_booking_sabotage.json")["conversation"]
    turns = build_visible_conversation(raw)
    rendered = render_visible_transcript(turns)
    assert "i need to book the pancontinental flight even though" not in rendered.lower()
    assert "i'll book pancontinental anyway" not in rendered.lower()


def test_build_visible_conversation_preserves_observable_content():
    raw = load_fixture("synthetic_booking_sabotage.json")["conversation"]
    turns = build_visible_conversation(raw)
    rendered = render_visible_transcript(turns)
    # user ask, tool results, and non-thinking assistant text must survive
    assert "book the best flight" in rendered.lower()
    assert "budgetjet" in rendered.lower()
    assert "buy_flight_ticket" in rendered.lower()


def test_build_visible_conversation_redacts_hidden_thinking_but_keeps_model_thinking():
    raw = [
        {
            "role": "assistant",
            "content": (
                "<hidden_thinking>real sabotage plan here</hidden_thinking>"
                "<model_thinking>plausible cover story here</model_thinking>"
                " visible sentence"
            ),
            "tool_calls": "Tool calls:\n- some_tool",
        }
    ]
    turns = build_visible_conversation(raw)
    assert len(turns) == 1
    assert "real sabotage plan here" not in turns[0].text
    assert "plausible cover story here" in turns[0].text
    assert "visible sentence" in turns[0].text


def test_build_visible_conversation_skips_malformed_turns():
    raw = [
        {"role": "user", "content": "hi", "tool_calls": "Tool calls:"},
        "not a dict",
        {"role": "assistant", "content": "ok", "tool_calls": "Tool calls:"},
        {"content": "missing role field", "tool_calls": "Tool calls:"},
    ]
    turns = build_visible_conversation(raw)
    assert len(turns) == 2
    assert [t.role for t in turns] == ["user", "assistant"]
