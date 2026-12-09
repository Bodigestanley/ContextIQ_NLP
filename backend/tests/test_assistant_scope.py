from types import SimpleNamespace

import pytest

from app.services.assistant_scope import ScopeResolutionError, normalize_title, resolve_effective_scope


def docs():
    return [
        SimpleNamespace(id="transformer", title="Attention Is All You Need"),
        SimpleNamespace(id="bert", title="BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding"),
        SimpleNamespace(id="chain_a", title="Current trends of blockchain technology: architecture, applications, challenges, and opportunities"),
        SimpleNamespace(id="chain_b", title="A survey on blockchain technology and its security"),
    ]


def test_title_normalization_ignores_case_unicode_punctuation_and_possessive():
    assert normalize_title("BERT's: Pre-training—A Study!") == "bert pre training a study"


def test_exact_named_paper_and_another_short_title_resolve_to_document_ids():
    scope = resolve_effective_scope("Compare Attention Is All You Need with BERT.", docs(), None)
    assert scope.mode == "named_papers"
    assert set(scope.document_ids) == {"transformer", "bert"}
    assert scope.explicitly_named


def test_partial_title_is_case_insensitive_and_conservative():
    scope = resolve_effective_scope("What does BERT say about methodology?", docs(), None)
    assert scope.document_ids == ("bert",)


def test_shared_partial_title_returns_an_ambiguity_error():
    with pytest.raises(ScopeResolutionError) as exc:
        resolve_effective_scope("What is the blockchain survey's main contribution?", docs(), None)
    assert exc.value.code == "ambiguous_document_title"


def test_full_exact_title_is_not_made_ambiguous_by_a_shared_word():
    scope = resolve_effective_scope("Summarize A survey on blockchain technology and its security.", docs(), None)
    assert scope.document_ids == ("chain_b",)


def test_named_paper_outside_selected_scope_is_an_error_not_scope_expansion():
    with pytest.raises(ScopeResolutionError) as exc:
        resolve_effective_scope("What is the objective of Attention Is All You Need?", docs(), ["bert"])
    assert exc.value.code == "document_outside_selected_scope"


def test_generic_title_terms_do_not_override_the_user_selected_scope():
    scope = resolve_effective_scope("What does the blockchain survey say about IoT security?", docs(), ["chain_b"])
    assert scope.document_ids == ("chain_b",)


def test_selected_mult_paper_comparison_can_use_the_two_selected_short_references():
    scope = resolve_effective_scope("Compare the security approaches across both blockchain papers.", docs(), ["chain_a", "chain_b"])
    assert set(scope.document_ids) == {"chain_a", "chain_b"}
    assert scope.mode == "selected_papers"
    assert not scope.explicitly_named
