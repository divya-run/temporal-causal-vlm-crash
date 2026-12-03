"""Unit tests that run without a GPU or the dataset."""
from t23.data import parse_options, to_question
from t23.parse import parse_answer
from t23.probes import order_permutation, sample_indices
from t23.prompts import answer_prompt, letters_phrase
from t23.stats import binom_two_sided, mcnemar_exact, wilson

SPATIAL_002 = {"scene_name": "000002", "question": "is the truck to my front-left, front-right, back-left, or back-right?",
               "ground_truth": "B", "options": ["B. left", "A. right"]}


def test_options_keep_scrambled_letters():
    listed, content = parse_options(["C. [8,11]", "B. [0,3]", "A. [4,7]"])
    assert listed == ["C", "B", "A"] and content["A"] == "[4,7]"


def test_spatial_prompt_offers_only_real_letters_and_no_mapping():
    q = to_question(SPATIAL_002, "spatial")
    p = answer_prompt(q, 4)
    assert "(A or B)" in p and "C" not in p.split("\n")[-1]
    assert "A means left" not in p          # the Dec 1 draft fix was wrong for this data
    assert "B. left" in p and "A. right" in p


def test_parser_rejects_nonexistent_letter():
    q = to_question(SPATIAL_002, "spatial")
    assert parse_answer("C", q.content) == (None, "invalid")      # the E1 spatial failure
    assert parse_answer("B.", q.content) == ("B", "letter")
    assert parse_answer("It is to the left", q.content) == ("B", "content")


def test_relabel_moves_ids_not_content():
    q = to_question(SPATIAL_002, "spatial").relabelled()
    assert q.listed == ["A", "B"] and q.content == {"A": "left", "B": "right"} and q.ground_truth == "A"


def test_sampling_matches_e1_and_single_is_middle():
    assert sample_indices(50, 4) == [0, 12, 25, 37]
    assert sample_indices(50, 1) == [25]


def test_shuffle_is_seeded_and_never_identity():
    for s in [f"{i:06d}" for i in range(1, 61)]:
        p = order_permutation(4, "shuffle", s)
        assert p != [0, 1, 2, 3] and sorted(p) == [0, 1, 2, 3]
        assert p == order_permutation(4, "shuffle", s)
    assert order_permutation(4, "reverse", "x") == [3, 2, 1, 0]


def test_stats():
    lo, hi = wilson(28, 60)
    assert 0.34 < lo < 0.36 and 0.59 < hi < 0.60
    assert abs(binom_two_sided(30, 60, 0.5) - 1.0) < 1e-9
    assert mcnemar_exact(0, 0) == 1.0 and mcnemar_exact(0, 10) < 0.01
    assert letters_phrase(["C", "A", "B"]) == "A, B, or C"
