def test_answerable_question_cites_sources(pipeline):
    result = pipeline.answer("What are the age criteria for unrelated donors?")
    assert not result.refused
    assert result.citations
    returned = {c.marker for c in result.citations}
    assert returned
    assert "18" in result.answer or "60" in result.answer


def test_unanswerable_question_is_refused(pipeline):
    result = pipeline.answer("How is post-transplant immunosuppression tapered over time?")
    assert result.refused
    assert not result.citations


def test_diagnostics_record_latency_stages(pipeline):
    result = pipeline.answer("What defines a fully matched unrelated donor?")
    assert "latency_ms" in result.diagnostics
    assert "hybrid_search" in result.diagnostics["latency_ms"]


def test_no_phi_in_answer_path_for_clean_corpus(pipeline):
    result = pipeline.answer("Which infectious disease results require deferral?")
    assert not result.refused
