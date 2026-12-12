"""The raw-text bake's batched map: the ids each document would get from its own tokenizer call, empty documents
dropped in the map, and an ``attention_mask`` only on unpacked rows."""

import pytest
from datasets import Dataset

from halo.data.pipeline.map_cache_key import map_cache_file_name
from halo.data.pipeline.text_rows import build_text_batch_processor
from halo.data.preprocessed.metadata import PreprocessingConfig
from halo.data.preprocessed.tokenization import tokenize_dataset

_EOS = 7
_TEXTS = ["one two three", "", None, "a " * 40, "  ", "x", 5, "last words here"]


@pytest.fixture(autouse=True)
def _isolated_datasets_cache(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "hf_datasets"))


class _CountingTokenizer:
    """Word ids, and the number of calls, so a test sees one call per batch rather than per document."""

    name_or_path = "org/counting-tokenizer"
    eos_token_id = _EOS

    def __init__(self):
        self.calls = 0

    def __call__(self, text, add_special_tokens=True, truncation=False, **kwargs):
        assert not add_special_tokens and not truncation
        self.calls += 1
        if isinstance(text, list):
            return {"input_ids": [self._ids(one) for one in text]}
        return {"input_ids": self._ids(text)}

    @staticmethod
    def _ids(text):
        return [10 + len(word) for word in text.split()]


def _expected(texts, max_length, append_eos, truncate):
    """The per-document rule: EOS last, and under truncation the EOS slot reserved before the cut."""
    rows = []
    for text in texts:
        if not isinstance(text, str) or not text:
            continue
        ids = _CountingTokenizer._ids(text)
        if truncate:
            ids = ids[: max_length - 1 if append_eos else max_length]
        ids = ids + [_EOS] if append_eos else ids
        if ids:  # the old filter pass dropped an empty row
            rows.append(ids)
    return rows


@pytest.mark.parametrize("append_eos", [True, False])
@pytest.mark.parametrize("truncate", [True, False])
def test_batch_matches_per_document_rule(append_eos, truncate):
    tokenizer = _CountingTokenizer()
    process = build_text_batch_processor(tokenizer, max_length=8, append_eos=append_eos, truncate=truncate)

    out = process({"text": _TEXTS})

    assert out["input_ids"] == _expected(_TEXTS, 8, append_eos, truncate)
    assert tokenizer.calls == 1
    if truncate:
        assert out["attention_mask"] == [[1] * len(ids) for ids in out["input_ids"]]
    else:
        assert "attention_mask" not in out


def test_batch_of_empty_documents_calls_no_tokenizer():
    tokenizer = _CountingTokenizer()
    out = build_text_batch_processor(tokenizer, max_length=8)({"text": ["", None]})
    assert out == {"input_ids": [], "attention_mask": []}
    assert tokenizer.calls == 0


@pytest.mark.parametrize("pack_sequences", [True, False])
def test_tokenize_dataset_text_mode_drops_empty_documents_in_the_map(pack_sequences):
    texts = ["", "first doc"] * 600 + [""] * 1100 + ["tail doc words"]
    config = PreprocessingConfig(
        model_name_or_path="fake/model", mode="text", max_length=16, num_proc=2, pack_sequences=pack_sequences
    )

    tokenized = tokenize_dataset(Dataset.from_dict({"text": texts}), _CountingTokenizer(), config)

    assert tokenized["input_ids"] == _expected(texts, 16, True, not pack_sequences)
    assert ("attention_mask" in tokenized.column_names) is not pack_sequences


def test_text_mode_refuses_completion_only_labels():
    """tokenize_dataset returns a text bake before the label pass, which holds only while text mode cannot ask for
    completion-only labels."""
    with pytest.raises(ValueError, match="train_on_completions_only"):
        PreprocessingConfig(
            model_name_or_path="fake/model",
            mode="text",
            train_on_completions_only=True,
            assistant_message_template="<|assistant|>",
        )


def _cache_name(tokenizer=None, **knobs):
    process = build_text_batch_processor(tokenizer or _CountingTokenizer(), **{"max_length": 8, **knobs})
    return map_cache_file_name("map", process, Dataset.from_dict({"text": ["a b"]}), "tokenize", {"batched": True})


@pytest.mark.parametrize(
    "changed",
    [{"max_length": 16}, {"append_eos": False}, {"truncate": False}, {"text_field": "body"}],
)
def test_every_output_knob_reaches_the_cache_name(changed):
    """The knobs are free variables of the map, keyed only through its closure: one the key missed would let a
    later bake reuse rows tokenized under another setting."""
    assert _cache_name(**changed) != _cache_name()


def test_packed_eos_reaches_the_cache_name():
    """Packed, no cap is captured, so the EOS id lives in the appended tail alone."""
    other = _CountingTokenizer()
    other.eos_token_id = _EOS + 1
    assert _cache_name(other, truncate=False) != _cache_name(truncate=False)
    assert _cache_name(truncate=False) == _cache_name(truncate=False)


def test_tokenizer_returning_fewer_encodings_raises():
    class _ShortTokenizer(_CountingTokenizer):
        def __call__(self, text, **kwargs):
            return {"input_ids": super().__call__(text, **kwargs)["input_ids"][:-1]}

    with pytest.raises(ValueError, match="2 documents"):
        build_text_batch_processor(_ShortTokenizer(), max_length=8)({"text": ["one", "two"]})


@pytest.mark.parametrize("pack_sequences", [True, False])
def test_stored_widths_match_the_writers_own(pack_sequences):
    """Pinned features replace the narrow widths datasets' writer picks for these column names; the bake keeps them,
    so the artifact stores what the per-row map stored."""
    config = PreprocessingConfig(
        model_name_or_path="fake/model", mode="text", max_length=16, num_proc=1, pack_sequences=pack_sequences
    )
    tokenized = tokenize_dataset(Dataset.from_dict({"text": ["one two", "three"]}), _CountingTokenizer(), config)
    columns = {name: [[1]] for name in tokenized.column_names}

    assert tokenized.features == Dataset.from_dict(columns).features


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
