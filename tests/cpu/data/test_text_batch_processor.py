"""The raw-text bake's batched map: the ids each document would get from its own tokenizer call, empty documents
dropped in the map, and an ``attention_mask`` only on unpacked rows."""

import pytest
from datasets import Dataset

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


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
