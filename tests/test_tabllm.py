"""Unit tests for branches/tabllm.py. No real FLAN-T5 download: tiny random T5 + fake tokenizer."""
import importlib
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from branches import tabllm

ROOT = Path(__file__).resolve().parents[1]


# ------------------------------------------------------------------ import behaviour
def test_import_does_not_load_torch_or_model():
    code = ("import sys; import branches.tabllm as t; "
            "print('torch' in sys.modules, 'transformers' in sys.modules)")
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True,
                         check=True).stdout.split()
    assert out == ["False", "False"]


# ------------------------------------------------------------------ serialization
def test_readable_names():
    assert tabllm.readable_name("spd_x") == "speed x"
    assert tabllm.readable_name("pos_noise_y") == "position noise y"
    assert tabllm.readable_name("hed_x") == "heading x"
    assert tabllm.readable_name("dst_port") == "destination port"
    assert tabllm.readable_name("src_bytes") == "source bytes"
    assert tabllm.readable_name("mystery_col") == "mystery_col"      # unknown -> unchanged


def test_serialize_format_and_order():
    df = pd.DataFrame({"spd_x": ["25"], "pos_x": ["120"], "pos_y": ["340"]})
    out = tabllm.serialize_frame(df, ["spd_x", "pos_x", "pos_y"])
    assert out == ["The speed x is 25. The position x is 120. The position y is 340."]
    out2 = tabllm.serialize_frame(df, ["pos_x", "pos_y", "spd_x"])
    assert out2 == ["The position x is 120. The position y is 340. The speed x is 25."]
    assert tabllm.serialize_frame(df, ["spd_x", "pos_x", "pos_y"]) == out   # deterministic
    assert tabllm.serialize_row(df.iloc[0].to_dict(), ["spd_x", "pos_x", "pos_y"]) == out[0]


def test_numeric_text_kept_verbatim_and_categorical_meaning():
    df = pd.DataFrame({"pos_x": ["202.14251065628477"], "spd_x": ["2.8272856324838477e-06"],
                       "proto": ["tcp"], "service": ["none"]})
    s = tabllm.serialize_frame(df, ["pos_x", "spd_x", "proto", "service"])[0]
    assert "The position x is 202.14251065628477." in s
    assert "The speed x is 2.8272856324838477e-06." in s
    assert "The protocol is tcp." in s and "The service is none." in s


def test_missing_values_are_reported():
    df = pd.DataFrame({"pos_x": ["1.0", ""], "pos_y": ["nan", "2"]})
    with pytest.raises(tabllm.SerializationError, match="missing"):
        tabllm.serialize_frame(df, ["pos_x", "pos_y"])
    out = tabllm.serialize_frame(df, ["pos_x", "pos_y"], allow_missing=True)
    assert out[1].startswith("The position x is missing.")


@pytest.mark.parametrize("dataset", ["veremi", "toniot"])
def test_real_configs_have_no_forbidden_columns(dataset):
    cfg = tabllm.load_columns_config(dataset, ROOT / "configs")
    fields = tabllm.select_fields(cfg, dataset)
    bad = {"label", "type", "attack_type", "row_id", "sender", "senderPseudo", "messageID",
           "receiver", "src_ip", "dst_ip", "src_port"}
    assert not set(fields) & bad
    assert fields == cfg["tabllm_fields"]                       # config order preserved


@pytest.mark.parametrize("bad", ["label", "type", "row_id", "sender", "src_ip", "attack_type"])
def test_forbidden_column_rejected(bad):
    cfg = {"row_id": "row_id", "label": "label", "id": [], "tabllm_fields": ["pos_x", bad]}
    ds = "veremi" if bad == "sender" else "toniot"
    with pytest.raises(tabllm.SerializationError, match="forbidden"):
        tabllm.select_fields(cfg, ds)


def test_config_declared_id_rejected():
    cfg = {"row_id": "row_id", "label": "label", "id": ["vehicle_tag"],
           "tabllm_fields": ["pos_x", "vehicle_tag"]}
    with pytest.raises(tabllm.SerializationError):
        tabllm.select_fields(cfg, "veremi")


def test_check_columns_missing_and_extra():
    cfg = {"row_id": "row_id", "label": "label", "numeric": ["a"]}
    with pytest.raises(tabllm.SerializationError, match="missing"):
        tabllm.check_columns(["row_id", "label"], cfg, ["a"])
    assert tabllm.check_columns(["row_id", "label", "a", "surprise"], cfg, ["a"]) == ["surprise"]


def test_load_rows_order_and_types(tmp_path):
    p = tmp_path / "d.csv"
    pd.DataFrame({"row_id": [0, 1, 2, 3], "pos_x": [1.5, 2.25, 3.0, 4.0],
                  "label": [0, 1, 0, 1]}).to_csv(p, index=False)
    cfg = {"row_id": "row_id", "label": "label", "numeric": ["pos_x"]}
    df = tabllm.load_rows(p, cfg, ["pos_x"], np.array([3, 0, 2]))
    assert list(df.index) == [3, 0, 2]
    assert list(df["pos_x"]) == ["4.0", "1.5", "3.0"]            # raw text, not re-formatted
    assert "label" not in df.columns
    with pytest.raises(tabllm.SerializationError):
        tabllm.load_rows(p, cfg, ["pos_x"], np.array([0, 9]))


# ------------------------------------------------------------------ pooling / embedding
torch = pytest.importorskip("torch")


def test_masked_mean_pool_ignores_padding():
    h = torch.tensor([[[1.0, 1.0], [3.0, 3.0], [100.0, -100.0]],
                      [[2.0, 4.0], [50.0, 50.0], [50.0, 50.0]]])
    m = torch.tensor([[1, 1, 0], [1, 0, 0]])
    out = tabllm.masked_mean_pool(h, m)
    assert torch.allclose(out, torch.tensor([[2.0, 2.0], [2.0, 4.0]]))
    with pytest.raises(ValueError):
        tabllm.masked_mean_pool(h, torch.zeros(2, 3, dtype=torch.long))


class FakeTokenizer:
    """Whitespace tokenizer with an EOS id, mimicking the HF call signature."""

    def __init__(self, vocab_size=50):
        self.vocab_size = vocab_size

    def _ids(self, t):
        return [hash(w) % (self.vocab_size - 2) + 2 for w in t.split()] + [1]

    def __call__(self, texts, padding=False, truncation=False, max_length=None,
                 return_tensors=None, add_special_tokens=True):
        ids = [self._ids(t) for t in texts]
        if truncation and max_length:
            ids = [x[:max_length] for x in ids]
        if not padding:
            return {"input_ids": ids}
        L = max(len(x) for x in ids)
        inp = [x + [0] * (L - len(x)) for x in ids]
        att = [[1] * len(x) + [0] * (L - len(x)) for x in ids]
        return {"input_ids": torch.tensor(inp), "attention_mask": torch.tensor(att)}


@pytest.fixture(scope="module")
def tiny_encoder():
    from transformers import T5Config, T5EncoderModel
    torch.manual_seed(0)
    cfg = T5Config(vocab_size=50, d_model=768, d_kv=8, d_ff=32, num_layers=1, num_heads=2)
    return T5EncoderModel(cfg).eval()


def test_embed_texts_shape_order_and_batch_invariance(tiny_encoder):
    tok = FakeTokenizer()
    texts = ["The speed x is 1.", "The speed x is 2. The position y is 3.",
             "The protocol is tcp.", "a b c d e f g", "x"]
    lens = tabllm.token_lengths(texts, tok)
    E1 = tabllm.embed_texts(texts, tok, tiny_encoder, "cpu", batch_size=2, max_len=64,
                            lengths=lens, progress_every=0)
    E2 = tabllm.embed_texts(texts, tok, tiny_encoder, "cpu", batch_size=5, max_len=64,
                            progress_every=0)
    assert E1.shape == (5, 768) and E1.dtype == np.float32
    assert np.isfinite(E1).all()
    np.testing.assert_allclose(E1, E2, atol=1e-5)    # padding / batching does not change output
    single = tabllm.embed_texts([texts[1]], tok, tiny_encoder, "cpu", 1, 64, progress_every=0)
    np.testing.assert_allclose(E1[1], single[0], atol=1e-5)


def test_embed_is_mean_of_unpadded_hidden_states(tiny_encoder):
    tok = FakeTokenizer()
    t = "one two three"
    enc = tok([t], padding=True, return_tensors="pt")
    with torch.no_grad():
        h = tiny_encoder(**enc).last_hidden_state[0]
    E = tabllm.embed_texts([t, "a much longer sentence with many more words in it"], tok,
                           tiny_encoder, "cpu", 2, 64, progress_every=0)
    np.testing.assert_allclose(E[0], h.mean(0).numpy(), atol=1e-5)


def test_no_gradients_and_no_decoder(tiny_encoder):
    assert not hasattr(tiny_encoder, "decoder")            # encoder-only model class
    assert not hasattr(tiny_encoder, "lm_head")            # no LM / classification head
    tok = FakeTokenizer()
    tabllm.embed_texts(["a b"], tok, tiny_encoder, "cpu", 1, 8, progress_every=0)
    assert all(p.grad is None for p in tiny_encoder.parameters())
    assert not tiny_encoder.training


def test_validate_outputs():
    ids = np.arange(4)
    E = np.zeros((4, 768), np.float32)
    tabllm.validate_outputs(E, ids, ids)
    with pytest.raises(ValueError):
        tabllm.validate_outputs(E[:, :10], ids, ids)
    with pytest.raises(ValueError):
        tabllm.validate_outputs(E, ids[::-1], ids)
    bad = E.copy()
    bad[0, 0] = np.nan
    with pytest.raises(ValueError):
        tabllm.validate_outputs(bad, ids, ids)
    with pytest.raises(ValueError):
        tabllm.validate_outputs(E, np.array([0, 1, 1, 3]), np.array([0, 1, 1, 3]))


def test_fingerprint_changes_with_inputs():
    ids = np.arange(3)
    a = tabllm.fingerprint("m", "r", "float32", 100, ids, "t")
    assert a == tabllm.fingerprint("m", "r", "float32", 100, ids, "t")
    assert a != tabllm.fingerprint("m", "r2", "float32", 100, ids, "t")
    assert a != tabllm.fingerprint("m", "r", "float32", 101, ids, "t")
    assert a != tabllm.fingerprint("m", "r", "float32", 100, ids[::-1], "t")
    assert a != tabllm.fingerprint("m", "r", "float32", 100, ids, "t2")


def test_chunked_embedding_resumes(tmp_path, tiny_encoder, monkeypatch):
    tok = FakeTokenizer()
    texts = [f"word{i} " * (i % 4 + 1) for i in range(10)]
    lens = tabllm.token_lengths(texts, tok)
    E = tabllm.embed_in_chunks(texts, lens, tok, tiny_encoder, "cpu", 3, 64,
                               tmp_path / "parts", "fp1", chunk_size=4)
    assert E.shape == (10, 768)
    calls = []
    orig = tabllm.embed_texts
    monkeypatch.setattr(tabllm, "embed_texts", lambda *a, **k: calls.append(1) or orig(*a, **k))
    E2 = tabllm.embed_in_chunks(texts, lens, tok, tiny_encoder, "cpu", 3, 64,
                                tmp_path / "parts", "fp1", chunk_size=4)
    assert calls == [] and np.array_equal(E, E2)           # reused parts
    tabllm.embed_in_chunks(texts, lens, tok, tiny_encoder, "cpu", 3, 64,
                           tmp_path / "parts", "fp2", chunk_size=4)
    assert len(calls) == 3                                  # stale parts discarded
