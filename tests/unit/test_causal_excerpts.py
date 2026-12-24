from uuid import uuid4

from agent_research.agent.nodes.quality import passage_terms
from agent_research.agent.nodes.quality_steps import review_excerpts
from agent_research.agent.nodes.retrieve import EXCERPT_SIZE, excerpt_starts


def test_related_passages_keep_the_reason_and_the_specific_result():
    reason = "Longer infrared wavelengths require colder detectors to reduce noise."
    result = "Webb's MIRI instrument uses a helium cryocooler to reach a temperature below 7 kelvin."
    page = "Mission overview and timeline. " * 16 + reason + " Mission overview and timeline. " * 38 + result
    question = "Why does Webb's MIRI instrument need to reach a colder temperature?"
    terms = passage_terms(question + " longer wavelengths detector noise helium cryocooler")
    starts = excerpt_starts(page, set(), terms=terms)
    passages = [page[start:start + EXCERPT_SIZE] for start in starts]
    assert len(passages) == 2
    assert any(reason in passage for passage in passages)
    assert any(result in passage for passage in passages)

    source_id = str(uuid4())
    rows = [
        {"evidence_id": str(uuid4()), "source_id": source_id, "associated_subquestion_ids": ["cause"],
         "content": passage}
        for passage in passages
    ]
    reviewed = review_excerpts(rows, {source_id: {"domain": "science.nasa.gov"}},
                               {"cause": question}, {"cause": set()})
    assert {row["evidence_id"] for row in reviewed} == {row["evidence_id"] for row in rows}


def test_passage_ranking_does_not_count_terms_in_a_cut_off_reason():
    reason = "Longer infrared wavelengths require colder detectors to reduce noise from the instrument."
    result = "Webb's MIRI instrument uses a helium cryocooler to reach a temperature below 7 kelvin."
    page = (
        "This mission overview describes the observatory, telescope, and its instruments. "
        "The telescope suppresses background noise. " + "Mission overview and timeline. " * 13
        + reason + " Mission overview and timeline. " * 38 + result
    )
    terms = passage_terms(
        "Webb MIRI temperature instrument cryocooler helium longer wavelengths noise observatory telescope mission"
    )
    passages = [page[start:start + EXCERPT_SIZE] for start in excerpt_starts(page, set(), terms=terms)]
    assert any(reason in passage for passage in passages)
