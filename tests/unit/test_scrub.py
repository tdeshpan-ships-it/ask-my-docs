from rag.ingest.scrub import PIIScrubber


def test_redacts_ssn_and_email_without_leaking_values():
    scrubber = PIIScrubber()
    result = scrubber.scrub("Contact 123-45-6789 or jane.doe@example.org for details.")
    assert "123-45-6789" not in result.text
    assert "jane.doe@example.org" not in result.text
    assert "[REDACTED:SSN]" in result.text
    assert result.redactions == {"ssn": 1, "email": 1}


def test_clean_text_is_unchanged():
    scrubber = PIIScrubber()
    result = scrubber.scrub("Donors must be between 18 and 60 years of age.")
    assert result.total_redactions == 0
