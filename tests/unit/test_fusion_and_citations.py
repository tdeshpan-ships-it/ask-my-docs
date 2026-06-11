from rag.generate.citations import check_citations, extract_markers
from rag.interfaces.types import Chunk, ScoredChunk
from rag.retrieve.fusion import reciprocal_rank_fusion


def _chunk(cid: str) -> Chunk:
    return Chunk(chunk_id=cid, text=cid, source="s", title="t")


def test_rrf_rewards_agreement_across_lists():
    a = [ScoredChunk(_chunk("x"), 9.0), ScoredChunk(_chunk("y"), 8.0)]
    b = [ScoredChunk(_chunk("y"), 0.9), ScoredChunk(_chunk("z"), 0.8)]
    fused = reciprocal_rank_fusion([a, b])
    assert fused[0].chunk.chunk_id == "y"


def test_extract_markers_dedupes_in_order():
    assert extract_markers("Foo [C2] bar [C1] baz [C2].") == ["C2", "C1"]


def test_check_citations_flags_invalid_and_uncited():
    report = check_citations(
        "The donor age range is 18 to 60 [C9]. "
        "Confirmatory typing must agree at all required loci before clearance.",
        valid_markers={"C1"},
    )
    assert report.invalid_markers == ["C9"]
    assert report.uncited_sentences
