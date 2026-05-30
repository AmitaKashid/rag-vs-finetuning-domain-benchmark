from rag_vs_ft_benchmark.evaluation.bertscore import lexical_semantic_f1
from rag_vs_ft_benchmark.evaluation.rouge import rouge_l_f1


def test_rouge_l_exact_match_is_one():
    assert rouge_l_f1("the answer is correct", "the answer is correct") == 1.0


def test_rouge_l_partial_match_is_between_zero_and_one():
    score = rouge_l_f1("answer uses evidence", "answer uses domain evidence")
    assert 0 < score < 1


def test_lexical_semantic_f1_handles_empty_text():
    assert lexical_semantic_f1("", "reference") == 0.0
