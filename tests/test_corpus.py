import math

import pytest
from pydantic import ValidationError

from mas.messages import ToolCall
from mas.tools import Corpus, Passage, ToolRegistry, corpus_tools, tokenize
from mas.tools.corpus import format_hits, format_passage, split_sentences


def p(id_, title, text):
    return Passage(id=id_, title=title, text=text)


# Synthetic, written for these tests: a HotpotQA-style item with two gold paragraphs and
# distractors that share surface words with the question.
HOTPOT_LIKE = [
    p("p0", "Lake Varn", "Lake Varn is a freshwater lake in the north of Ostria."),
    p("p1", "Varn River", "The Varn River flows south from the mountains into Lake Varn."),
    p("p2", "Ilse Marek", "Ilse Marek is a painter. She was born in Kettle Bay in 1931."),
    p("p3", "Kettle Bay", "Kettle Bay is a fishing town. Its lighthouse was built in 1874."),
    p("p4", "Ostria", "Ostria is a country with many lakes and a long coastline."),
    p("p5", "Marek (surname)", "Marek is a surname common in central Europe."),
    p("p6", "Lighthouse", "A lighthouse is a tower that emits light to guide ships."),
    p("p7", "1931 in art", "Many painters exhibited in 1931, a busy year for galleries."),
    p("p8", "Bay", "A bay is a recessed body of water connected to an ocean or lake."),
    p("p9", "Fishing", "Fishing is the activity of trying to catch fish."),
]


def test_tokenize_normalizes_and_drops_stopwords():
    assert tokenize("The Quick-Brown fox_jumps, in 1931!") == [
        "quick",
        "brown",
        "fox",
        "jumps",
        "1931",
    ]
    # NFKC turns full-width digits and letters into ASCII; casefold handles the German sharp s.
    full_width = "\uff11\uff19\uff13\uff11 \uff21\uff22\uff23 Stra\u00dfe"
    assert tokenize(full_width) == ["1931", "abc", "strasse"]
    assert tokenize("the of and") == []


def test_bm25_matches_hand_computation():
    corpus = Corpus([p("a", "", "cat cat dog"), p("b", "", "dog bird"), p("c", "", "fish")])
    n, k1, b = 3, 1.2, 0.75
    avg = (3 + 2 + 1) / 3

    def idf(df):
        return math.log(1 + (n - df + 0.5) / (df + 0.5))

    def term(tf, dl, df):
        return idf(df) * tf * (k1 + 1) / (tf + k1 * (1 - b + b * dl / avg))

    expected_a = term(2, 3, 1) + term(1, 3, 2)
    expected_b = term(1, 2, 2)
    got = corpus.scores("cat dog")
    assert got[0] == pytest.approx(expected_a, rel=1e-12)
    assert got[1] == pytest.approx(expected_b, rel=1e-12)
    assert got[2] == 0.0


def test_idf_stays_positive_for_terms_in_most_passages():
    # "lake" is in 7 of 10 passages; the classic Robertson IDF would be log(3.5/7.5) < 0.
    passages = [p(f"d{i}", "", "lake water") for i in range(7)]
    passages += [p("x", "", "volcano rock"), p("y", "", "desert"), p("z", "", "lake volcano")]
    corpus = Corpus(passages)
    assert math.log((10 - 8 + 0.5) / (8 + 0.5)) < 0
    assert corpus.idf("lake") > 0
    # So of two equal-length passages, the one with both query words ranks first. With the
    # classic IDF, matching "lake" would subtract from z's score and x would win.
    hits = corpus.search("lake volcano", k=2)
    assert [h.passage_id for h in hits] == ["z", "x"]


def test_repeated_query_words_count_once():
    corpus = Corpus(HOTPOT_LIKE)
    assert corpus.scores("varn varn varn") == corpus.scores("varn")


def test_search_ranks_gold_paragraphs_first():
    corpus = Corpus(HOTPOT_LIKE)
    hits = corpus.search("When was the lighthouse built in the town where Ilse Marek was born?", 3)
    # Both gold paragraphs (the person, then the town) above every distractor.
    assert [h.passage_id for h in hits] == ["p2", "p3", "p5"]
    assert [h.rank for h in hits] == [1, 2, 3]
    assert hits == sorted(hits, key=lambda h: -h.score)


def test_search_skips_zero_scores_and_breaks_ties_by_corpus_order():
    corpus = Corpus([p("a", "", "alpha"), p("b", "", "beta"), p("c", "", "beta")])
    hits = corpus.search("beta", k=5)
    assert [h.passage_id for h in hits] == ["b", "c"]
    assert corpus.search("gamma") == []


def test_search_reports_matched_terms_and_best_sentence():
    corpus = Corpus(HOTPOT_LIKE)
    (hit,) = corpus.search("Ilse Marek born", k=1)
    assert hit.passage_id == "p2"
    assert hit.matched_terms == ("born", "ilse", "marek")
    # The two names carry more IDF than "born", so their sentence is the snippet.
    assert hit.snippet == "Ilse Marek is a painter."


def test_snippet_picks_sentence_with_rare_terms():
    corpus = Corpus(HOTPOT_LIKE)
    (hit,) = corpus.search("Kettle Bay lighthouse 1874", k=1)
    assert hit.passage_id == "p3"
    assert hit.snippet == "Its lighthouse was built in 1874."


def test_long_snippets_are_shortened_on_a_word_boundary():
    text = "Needle " + " ".join(["word"] * 200) + "."
    corpus = Corpus([p("a", "T", text)])
    (hit,) = corpus.search("needle")
    assert len(hit.snippet) <= 240
    assert hit.snippet.endswith("...")
    assert not hit.snippet[:-3].endswith(" ")


def test_parameters_change_scoring_as_documented():
    docs = [p("short", "", "apple"), p("long", "", "apple " + "filler " * 20)]
    no_norm = Corpus(docs, b=0.0).scores("apple")
    assert no_norm[0] == pytest.approx(no_norm[1])
    full_norm = Corpus(docs, b=1.0).scores("apple")
    assert full_norm[0] > full_norm[1]
    # k1 = 0: term frequency doesn't matter, only presence.
    binary = Corpus([p("one", "", "apple x"), p("two", "", "apple apple")], k1=0.0, b=0.0)
    s = binary.scores("apple")
    assert s[0] == pytest.approx(s[1])


@pytest.mark.parametrize(("kwargs", "match"), [({"k1": -1}, "k1"), ({"b": 1.5}, "b")])
def test_bad_parameters_are_rejected(kwargs, match):
    with pytest.raises(ValueError, match=match):
        Corpus(HOTPOT_LIKE, **kwargs)


def test_corpus_rejects_empty_and_duplicate_ids():
    with pytest.raises(ValueError, match="at least one"):
        Corpus([])
    with pytest.raises(ValueError, match="duplicate"):
        Corpus([p("a", "x", "y"), p("a", "z", "w")])
    with pytest.raises(ValueError, match="k must be"):
        Corpus(HOTPOT_LIKE).search("lake", k=0)


def test_passage_fills_text_and_sentences_from_each_other():
    given = Passage(id="h1", title="T", sentences=("First one.", " Second one. "))
    assert given.text == "First one. Second one."
    assert given.sentences == ("First one.", "Second one.")
    split = Passage(id="h2", title="T", text="Dr. Who arrived. Then he left! Why? 3 more.")
    # The splitter is simple: an abbreviation followed by a capital is split too.
    assert split.sentences == ("Dr.", "Who arrived.", "Then he left!", "Why?", "3 more.")
    assert split_sentences("") == ()


@pytest.mark.parametrize(
    "kwargs",
    [
        {"id": "a", "title": "", "text": "  "},
        {"id": "", "title": "T", "text": "x"},
        {"id": "has space", "title": "T", "text": "x"},
        {"id": "a", "title": "T", "text": "x", "extra": 1},
    ],
)
def test_bad_passages_are_rejected(kwargs):
    with pytest.raises(ValidationError):
        Passage(**kwargs)


def test_get_by_id_title_and_close_matches():
    corpus = Corpus(HOTPOT_LIKE)
    assert corpus.get("p3").title == "Kettle Bay"
    assert corpus.get("  kettle   BAY ").id == "p3"
    with pytest.raises(KeyError, match="Did you mean: 'Kettle Bay'"):
        corpus.get("Kettle Bey")
    with pytest.raises(KeyError) as info:
        corpus.get("zzzzzzzz")
    assert "Did you mean" not in info.value.args[0]


def test_format_helpers():
    corpus = Corpus(HOTPOT_LIKE)
    assert format_hits("nothing", []).startswith("No passages matched 'nothing'")
    text = format_hits("kettle", corpus.search("kettle", 1))
    assert text.startswith("1. [p3] Kettle Bay (score ")
    assert format_passage(corpus.get("p2")) == (
        "[p2] Ilse Marek\n(0) Ilse Marek is a painter.\n(1) She was born in Kettle Bay in 1931."
    )


def test_tools_through_the_registry():
    reg = ToolRegistry(corpus_tools(Corpus(HOTPOT_LIKE), max_k=5))
    assert reg.names() == ["search", "read"]
    params = reg.get("search").spec.parameters
    assert params["properties"]["k"]["maximum"] == 5
    assert params["required"] == ["query"]

    ok = reg.execute(ToolCall(id="1", name="search", arguments={"query": "Ilse Marek"}))
    assert ok.ok
    assert "[p2] Ilse Marek" in ok.content

    too_many = reg.execute(ToolCall(id="2", name="search", arguments={"query": "x", "k": 6}))
    assert too_many.error_type == "invalid_arguments"

    empty = reg.execute(ToolCall(id="3", name="search", arguments={"query": "the of ?"}))
    assert empty.error_type == "empty_query"

    missing = reg.execute(ToolCall(id="4", name="read", arguments={"passage": "Kettle Bey"}))
    assert missing.error_type == "not_found"
    assert "Did you mean: 'Kettle Bay'" in missing.content

    read = reg.execute(ToolCall(id="5", name="read", arguments={"passage": "p3"}))
    assert read.content.splitlines()[0] == "[p3] Kettle Bay"


def test_each_corpus_gets_its_own_tools():
    a = ToolRegistry(corpus_tools(Corpus([p("a", "Alpha", "alpha text")])))
    b = ToolRegistry(corpus_tools(Corpus([p("b", "Beta", "beta text")])))
    call = ToolCall(id="1", name="read", arguments={"passage": "a"})
    assert a.execute(call).ok
    assert b.execute(call).error_type == "not_found"


def test_max_k_must_be_positive():
    with pytest.raises(ValueError, match="max_k"):
        corpus_tools(Corpus(HOTPOT_LIKE), max_k=0)
