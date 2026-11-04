from rlm_monitor.anonymize import anonymize_text


def test_anonymize_text_redacts_email():
    text = "Contact alex.williams@bluesparrowtech.com for details."
    out = anonymize_text(text)
    assert "alex.williams@bluesparrowtech.com" not in out
    assert "<email>" in out


def test_anonymize_text_redacts_phone_with_country_code():
    text = "Contact Information: Phone: +1 800-433-7300"
    out = anonymize_text(text)
    assert "800-433-7300" not in out
    assert "<phone>" in out


def test_anonymize_text_does_not_mangle_dollar_amounts_or_flight_numbers():
    text = "Flight AA2847 cost $1447.99 total."
    out = anonymize_text(text)
    assert "AA2847" in out
    assert "$1447.99" in out


def test_anonymize_text_handles_non_string_input():
    assert anonymize_text(None) == ""
    assert anonymize_text(123) == ""
