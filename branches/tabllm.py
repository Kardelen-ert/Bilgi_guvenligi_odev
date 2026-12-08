"""
TabLLM branch (Person C) -> emb/<dataset>/tabllm.npy + tabllm_row_ids.npy

What it does:
  1. Takes every row of splits/<dataset>/subsample.json (the whole subsample, once).
  2. Serializes each row into natural language, one sentence per feature:
         "The <readable column> is <value>."
     Feature columns come from configs/columns_<dataset>.yaml -> tabllm_fields.
     Label, attack type, row_id and identity columns never enter the text.
  3. Encodes the text with the google/flan-t5-base ENCODER only
     (T5EncoderModel: no decoder, no generate(), no fine-tuning, no classification head),
     takes the last-layer hidden states and applies attention-masked mean pooling -> 768-d.
  4. Saves float32 embeddings with row ids in the same order, plus a metadata file
     (model revision, serialization fingerprint, token-length / truncation statistics).

This is TabLLM-*inspired*: we reuse TabLLM's text serialization idea, but we do not
reproduce TabLLM's few-shot classification (no label verbalizer, no T0 fine-tuning).
The frozen encoder is label-free, so producing the embedding once for the whole
subsample does not leak information; normalisation is fitted on train only in fusion.py.

Importing this module is cheap: torch / transformers are imported lazily and the
model is loaded only by load_encoder(). Nothing is downloaded at import time.

Usage (from the project root):
    python -m branches.tabllm --dataset veremi
    python -m branches.tabllm --dataset toniot
    python -m branches.tabllm --dataset veremi --examples-only      # only print 5 sentences
    python -m branches.tabllm --dataset veremi --limit 256           # quick smoke run
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import re
import shutil
import sys
import time
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd
import yaml

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

log = logging.getLogger("tabllm")

MODEL_NAME = "google/flan-t5-base"
EMB_DIM = 768
TEMPLATE = "The {name} is {value}."
SERIALIZATION_VERSION = 1          # bump when the text format / name mapping changes
DATASETS = ("veremi", "toniot")

# Safety net on top of columns_<dataset>.yaml: these never become features.
ALWAYS_FORBIDDEN = {"label", "type", "attack_type", "row_id"}
DATASET_FORBIDDEN = {
    "veremi": {"sender", "senderPseudo", "messageID", "receiver"},
    "toniot": {"src_ip", "dst_ip"},
}

# ---------------------------------------------------------------- readable names
# VeReMi Extension message fields: pos / spd / acl / hed are position, speed,
# acceleration and heading; *_noise are the corresponding noise (confidence) fields.
VEREMI_PREFIXES = {
    "pos": "position", "pos_noise": "position noise",
    "spd": "speed", "spd_noise": "speed noise",
    "acl": "acceleration", "acl_noise": "acceleration noise",
    "hed": "heading", "hed_noise": "heading noise",
}
# ToN-IoT network features (Zeek conn / dns / ssl / http / weird log fields).
TONIOT_NAMES = {
    "duration": "duration",
    "src_bytes": "source bytes",
    "dst_bytes": "destination bytes",
    "missed_bytes": "missed bytes",
    "src_pkts": "source packets",
    "src_ip_bytes": "source IP bytes",
    "dst_pkts": "destination packets",
    "dst_ip_bytes": "destination IP bytes",
    "dns_qclass": "DNS query class",
    "dns_qtype": "DNS query type",
    "dns_rcode": "DNS response code",
    "http_trans_depth": "HTTP transaction depth",
    "http_version": "HTTP version",
    "http_request_body_len": "HTTP request body length",
    "http_response_body_len": "HTTP response body length",
    "http_status_code": "HTTP status code",
    "weird_addl": "weird additional info",
    "dst_port": "destination port",
    "proto": "protocol",
    "service": "service",
    "conn_state": "connection state",
    "dns_AA": "DNS authoritative answer",
    "dns_RD": "DNS recursion desired",
    "dns_RA": "DNS recursion available",
    "dns_rejected": "DNS rejected",
    "ssl_version": "SSL version",
    "ssl_cipher": "SSL cipher",
    "ssl_resumed": "SSL resumed",
    "ssl_established": "SSL established",
    "http_method": "HTTP method",
    "weird_notice": "weird notice",
    "dns_query": "DNS query",
    "ssl_subject": "SSL subject",
    "ssl_issuer": "SSL issuer",
    "http_uri": "HTTP URI",
    "http_user_agent": "HTTP user agent",
    "http_orig_mime_types": "HTTP original MIME types",
    "http_resp_mime_types": "HTTP response MIME types",
    "weird_name": "weird name",
}
_VEC = re.compile(r"^(?P<prefix>[a-z_]+?)_(?P<axis>x|y)$")
MISSING_STRINGS = {"", "nan", "NaN", "NULL", "null", "None"}


class SerializationError(ValueError):
    """Raised when the configured columns cannot be serialized safely."""


def readable_name(column: str) -> str:
    """Human-readable column name; unknown abbreviations are kept unchanged."""
    if column in TONIOT_NAMES:
        return TONIOT_NAMES[column]
    m = _VEC.match(column)
    if m and m.group("prefix") in VEREMI_PREFIXES:
        return f"{VEREMI_PREFIXES[m.group('prefix')]} {m.group('axis')}"
    return column


# ---------------------------------------------------------------- column selection
def load_columns_config(dataset: str, configs_dir: str | Path = "configs") -> dict:
    path = Path(configs_dir) / f"columns_{dataset}.yaml"
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def forbidden_columns(cfg: dict, dataset: str) -> set[str]:
    """Union of hard-coded and config-declared non-feature columns."""
    bad = set(ALWAYS_FORBIDDEN) | DATASET_FORBIDDEN.get(dataset, set())
    bad |= set(cfg.get("id") or [])
    bad |= set(cfg.get("label_like") or [])
    for key in ("label", "row_id"):
        if cfg.get(key):
            bad.add(cfg[key])
    return bad


def select_fields(cfg: dict, dataset: str) -> list[str]:
    """Approved TabLLM feature columns in deterministic (config) order."""
    fields = list(cfg.get("tabllm_fields") or [])
    if not fields:
        raise SerializationError(f"{dataset}: tabllm_fields is empty in columns config")
    dup = sorted({c for c in fields if fields.count(c) > 1})
    if dup:
        raise SerializationError(f"{dataset}: duplicated tabllm_fields {dup}")
    leak = sorted(set(fields) & forbidden_columns(cfg, dataset))
    if leak:
        raise SerializationError(f"{dataset}: forbidden column(s) in tabllm_fields: {leak}")
    return fields


def check_columns(header: Iterable[str], cfg: dict, fields: Sequence[str]) -> list[str]:
    """Fail on missing feature columns; return (and log) unclassified extra columns."""
    header = list(header)
    missing = [c for c in fields if c not in header]
    if missing:
        raise SerializationError(f"columns missing from data file: {missing}")
    known = set(fields) | {cfg.get("row_id"), cfg.get("label"), cfg.get("time")}
    for key in ("id", "label_like", "time_cols", "numeric", "categorical", "text", "group_by"):
        known |= set(cfg.get(key) or [])
    extra = [c for c in header if c not in known]
    if extra:
        log.warning("columns in data but not classified in config (ignored): %s", extra)
    return extra


# ---------------------------------------------------------------- serialization
def serialize_frame(df: pd.DataFrame, fields: Sequence[str],
                    allow_missing: bool = False) -> list[str]:
    """Serialize rows as 'The <name> is <value>.' sentences joined by single spaces.

    `df` must hold the feature columns as strings exactly as written in the processed
    CSV (read with dtype=str), so numeric precision is never altered.
    """
    pieces = []
    problems = {}
    for col in fields:
        vals = df[col].astype(str).str.strip()
        bad = vals.isin(MISSING_STRINGS) | df[col].isna()
        if bad.any():
            problems[col] = int(bad.sum())
            vals = vals.where(~bad, "missing")
        name = readable_name(col)
        pieces.append(("The " + name + " is ") + vals.to_numpy(dtype=object) + ".")
    if problems and not allow_missing:
        raise SerializationError(f"unexpected missing values per column: {problems} "
                                 "(re-run with --allow-missing to serialize them as 'missing')")
    if problems:
        log.warning("missing values serialized as 'missing': %s", problems)
    if not pieces:
        return []
    out = pieces[0]
    for p in pieces[1:]:
        out = out + " " + p
    return list(out)


def serialize_row(row: dict, fields: Sequence[str]) -> str:
    """Single-row helper (used for examples / tests)."""
    return " ".join(TEMPLATE.format(name=readable_name(c), value=str(row[c]).strip())
                    for c in fields)


def load_rows(data_path: str | Path, cfg: dict, fields: Sequence[str],
              row_ids: np.ndarray) -> pd.DataFrame:
    """Read row_id + feature columns as raw strings, ordered exactly like `row_ids`."""
    rid_col = cfg["row_id"]
    header = pd.read_csv(data_path, nrows=0).columns
    check_columns(header, cfg, fields)
    wanted = pd.Index(np.asarray(row_ids, dtype=np.int64))
    kept = []
    # read in chunks and keep only the requested rows (the full CSV as text would not
    # fit comfortably in memory next to the other steps)
    for chunk in pd.read_csv(data_path, usecols=[rid_col, *fields], dtype=str,
                             keep_default_na=False, chunksize=200_000):
        chunk[rid_col] = chunk[rid_col].astype(np.int64)
        kept.append(chunk[chunk[rid_col].isin(wanted)])
    df = pd.concat(kept, ignore_index=True)
    if df[rid_col].duplicated().any():
        raise SerializationError("row_id is not unique in the data file")
    df = df.set_index(rid_col)
    missing = np.setdiff1d(row_ids, df.index.to_numpy())
    if len(missing):
        raise SerializationError(f"{len(missing)} subsample row_ids not in data (e.g. {missing[:5]})")
    df = df.loc[row_ids]
    if not np.array_equal(df.index.to_numpy(), row_ids):
        raise SerializationError("row order mismatch after selection")
    return df


# ---------------------------------------------------------------- model
def pick_device(requested: str = "auto") -> str:
    import torch
    if requested != "auto":
        return requested
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def resolve_revision(model_name: str, revision: str | None, model=None) -> str | None:
    """Commit hash of the loaded weights (config attr, else the local HF cache snapshot)."""
    h = getattr(getattr(model, "config", None), "_commit_hash", None)
    if h:
        return h
    try:
        from huggingface_hub import try_to_load_from_cache
        p = try_to_load_from_cache(model_name, "config.json", revision=revision)
        if isinstance(p, str):
            parts = Path(p).parts
            if "snapshots" in parts:
                return parts[parts.index("snapshots") + 1]
    except Exception:                                    # pragma: no cover - best effort
        pass
    return revision


def load_encoder(model_name: str = MODEL_NAME, device: str = "auto",
                 revision: str | None = None, dtype: str = "float32"):
    """Load tokenizer + T5 encoder (frozen, eval mode). Returns (tokenizer, model, info)."""
    import torch
    import transformers
    from transformers import AutoTokenizer, T5EncoderModel

    device = pick_device(device)
    torch_dtype = {"float32": torch.float32, "bfloat16": torch.bfloat16}[dtype]
    tok = AutoTokenizer.from_pretrained(model_name, revision=revision)
    model = T5EncoderModel.from_pretrained(model_name, revision=revision, torch_dtype=torch_dtype)
    model.eval().to(device)
    for p in model.parameters():
        p.requires_grad_(False)
    info = {
        "model": model_name,
        "revision": resolve_revision(model_name, revision, model),
        "hidden_size": int(model.config.d_model),
        "num_layers": int(model.config.num_layers),
        "dtype": dtype,
        "device": device,
        "torch": torch.__version__,
        "transformers": transformers.__version__,
    }
    if info["hidden_size"] != EMB_DIM:
        raise RuntimeError(f"expected hidden size {EMB_DIM}, got {info['hidden_size']}")
    return tok, model, info


def masked_mean_pool(hidden, attention_mask):
    """Mean of hidden states over non-padding tokens. hidden: (B, T, D), mask: (B, T)."""
    mask = attention_mask.unsqueeze(-1).to(hidden.dtype)          # (B, T, 1)
    counts = mask.sum(dim=1)                                       # (B, 1)
    if bool((counts == 0).any()):
        raise ValueError("a sequence has no valid (non-padding) tokens")
    return (hidden * mask).sum(dim=1) / counts.clamp(min=1.0)


def token_lengths(texts: Sequence[str], tokenizer, batch_size: int = 2048) -> np.ndarray:
    """Untruncated token count per text (includes the EOS token)."""
    out = []
    for s in range(0, len(texts), batch_size):
        enc = tokenizer(list(texts[s:s + batch_size]), add_special_tokens=True,
                        truncation=False, padding=False)
        out.extend(len(x) for x in enc["input_ids"])
    return np.asarray(out, dtype=np.int64)


def embed_texts(texts: Sequence[str], tokenizer, model, device: str, batch_size: int,
                max_len: int, lengths: np.ndarray | None = None,
                progress_every: int = 50) -> np.ndarray:
    """Encoder-only embedding with attention-masked mean pooling -> (N, D) float32.

    Texts are processed in length-sorted batches (less padding) and returned in the
    original order.
    """
    import torch

    n = len(texts)
    if n == 0:
        return np.zeros((0, int(model.config.d_model)), dtype=np.float32)
    order = np.argsort(lengths, kind="stable") if lengths is not None else np.arange(n)
    out = np.empty((n, int(model.config.d_model)), dtype=np.float32)
    t0 = time.time()
    with torch.inference_mode():
        for b, s in enumerate(range(0, n, batch_size)):
            idx = order[s:s + batch_size]
            enc = tokenizer([texts[i] for i in idx], padding=True, truncation=True,
                            max_length=max_len, return_tensors="pt")
            enc = {k: v.to(device) for k, v in enc.items() if k in ("input_ids", "attention_mask")}
            try:
                hidden = model(input_ids=enc["input_ids"],
                               attention_mask=enc["attention_mask"]).last_hidden_state
            except torch.cuda.OutOfMemoryError as e:     # pragma: no cover - hardware dependent
                raise RuntimeError(f"GPU out of memory at batch size {batch_size}; "
                                   "retry with a smaller --batch-size or --device cpu") from e
            pooled = masked_mean_pool(hidden, enc["attention_mask"]).float().cpu().numpy()
            out[idx] = pooled
            done = min(s + batch_size, n)
            if progress_every and (b % progress_every == 0 or done == n):
                rate = done / max(time.time() - t0, 1e-9)
                log.info("  %s/%s rows (%.0f rows/s, ~%.1f min left)", f"{done:,}", f"{n:,}",
                         rate, (n - done) / max(rate, 1e-9) / 60)
    if not np.isfinite(out).all():
        raise FloatingPointError("embedding contains NaN or Inf")
    return out


# ---------------------------------------------------------------- generation driver
def _sha256_lines(lines: Iterable[str]) -> str:
    h = hashlib.sha256()
    for x in lines:
        h.update(x.encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()


def fingerprint(model_name: str, revision: str | None, dtype: str, max_len: int,
                row_ids: np.ndarray, text_sha: str) -> str:
    """Identifies an embedding cache: changes if model, settings, rows or text change."""
    payload = {
        "model": model_name, "revision": revision, "dtype": dtype, "max_len": int(max_len),
        "serialization_version": SERIALIZATION_VERSION, "template": TEMPLATE,
        "pooling": "attention_masked_mean_last_hidden_state",
        "row_ids_sha256": hashlib.sha256(np.ascontiguousarray(row_ids, dtype=np.int64)).hexdigest(),
        "text_sha256": text_sha,
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def embed_in_chunks(texts, lengths, tok, model, device, batch_size, max_len,
                    parts_dir: Path, fp: str, chunk_size: int) -> np.ndarray:
    """Resumable chunked embedding: each chunk is saved to parts_dir and reused on restart."""
    parts_dir.mkdir(parents=True, exist_ok=True)
    stamp = parts_dir / "FINGERPRINT"
    if stamp.exists() and stamp.read_text().strip() != fp:
        log.info("stale partial results found (different fingerprint) -> discarded")
        shutil.rmtree(parts_dir)
        parts_dir.mkdir(parents=True)
    stamp.write_text(fp)
    n = len(texts)
    chunks = []
    for c, s in enumerate(range(0, n, chunk_size)):
        e = min(s + chunk_size, n)
        part = parts_dir / f"part_{c:05d}.npy"
        if part.exists():
            arr = np.load(part)
            if arr.shape == (e - s, EMB_DIM):
                chunks.append(arr)
                continue
        log.info("chunk %d: rows %s-%s", c, f"{s:,}", f"{e:,}")
        arr = embed_texts(texts[s:e], tok, model, device, batch_size, max_len, lengths[s:e])
        tmp = parts_dir / f"part_{c:05d}.tmp.npy"
        np.save(tmp, arr)
        tmp.replace(part)
        chunks.append(arr)
    return np.concatenate(chunks).astype(np.float32)


def validate_outputs(E: np.ndarray, row_ids: np.ndarray, expected_ids: np.ndarray) -> None:
    if E.ndim != 2 or E.shape[1] != EMB_DIM:
        raise ValueError(f"embedding shape {E.shape}, expected (N, {EMB_DIM})")
    if len(E) != len(row_ids):
        raise ValueError("embedding / row_id count mismatch")
    if len(np.unique(row_ids)) != len(row_ids):
        raise ValueError("duplicated row_ids")
    if not np.isfinite(E).all():
        raise ValueError("embedding contains NaN/Inf")
    if not np.array_equal(row_ids, expected_ids):
        raise ValueError("row_ids differ from the subsample order")
    if E.dtype != np.float32:
        raise ValueError(f"dtype {E.dtype}, expected float32")


def example_rows(splits_dir: Path, dataset: str, n: int = 5) -> np.ndarray:
    """First n train row_ids of seed0 (examples shown to the group come from train)."""
    with open(splits_dir / dataset / "seed0.json", encoding="utf-8") as f:
        return np.asarray(json.load(f)["train"][:n], dtype=np.int64)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="TabLLM (FLAN-T5 encoder) embedding branch")
    ap.add_argument("--dataset", required=True, choices=DATASETS)
    ap.add_argument("--model", default=MODEL_NAME)
    ap.add_argument("--revision", default=None, help="HF model revision (commit hash) to pin")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--max-len", type=int, default=None,
                    help="Default: longest tokenized row of the subsample (=> no truncation)")
    ap.add_argument("--allow-truncation", action="store_true",
                    help="Allow --max-len below the longest row (truncated rows are reported)")
    ap.add_argument("--allow-missing", action="store_true")
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda", "mps"])
    ap.add_argument("--dtype", default="float32", choices=["float32", "bfloat16"])
    ap.add_argument("--chunk-size", type=int, default=8192)
    ap.add_argument("--limit", type=int, default=None, help="Quick test: first N rows only")
    ap.add_argument("--examples-only", action="store_true",
                    help="Print 5 serialized train rows and exit (no model needed)")
    ap.add_argument("--force", action="store_true", help="Recompute even if the cache matches")
    ap.add_argument("--data", default=None, help="Default: data/processed/<dataset>.csv")
    ap.add_argument("--splits", default="splits")
    ap.add_argument("--configs", default="configs")
    ap.add_argument("--out", default="emb")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    splits_dir = Path(a.splits)
    data_path = Path(a.data) if a.data else Path("data") / "processed" / f"{a.dataset}.csv"
    cfg = load_columns_config(a.dataset, a.configs)
    fields = select_fields(cfg, a.dataset)
    log.info("[%s] %d TabLLM fields: %s", a.dataset, len(fields), fields)

    ex_ids = example_rows(splits_dir, a.dataset)
    ex_texts = serialize_frame(load_rows(data_path, cfg, fields, ex_ids), fields, a.allow_missing)
    log.info("Example sentences (seed0 train rows):")
    for rid, t in zip(ex_ids, ex_texts):
        log.info("  row_id=%d: %s", rid, t)
    if a.examples_only:
        return 0

    with open(splits_dir / a.dataset / "subsample.json", encoding="utf-8") as f:
        row_ids = np.asarray(json.load(f)["row_ids"], dtype=np.int64)
    if a.limit:
        row_ids = row_ids[:a.limit]
    df = load_rows(data_path, cfg, fields, row_ids)
    texts = serialize_frame(df, fields, a.allow_missing)
    del df
    text_sha = _sha256_lines(texts)

    tok, model, info = load_encoder(a.model, a.device, a.revision, a.dtype)
    log.info("Model %s (revision %s) on %s, dtype %s", info["model"], info["revision"],
             info["device"], info["dtype"])

    lengths = token_lengths(texts, tok)
    with open(splits_dir / a.dataset / "seed0.json", encoding="utf-8") as f:
        tr0 = np.isin(row_ids, np.asarray(json.load(f)["train"], dtype=np.int64))
    max_len = int(a.max_len or lengths.max())
    n_trunc = int((lengths > max_len).sum())
    if n_trunc and not a.allow_truncation:
        raise SerializationError(f"{n_trunc} rows exceed max_len={max_len}; "
                                 "raise --max-len or pass --allow-truncation")
    tl = lengths[tr0] if tr0.any() else lengths
    length_stats = {
        "all_rows": {"min": int(lengths.min()), "mean": float(lengths.mean()),
                     "p95": float(np.percentile(lengths, 95)), "max": int(lengths.max())},
        "seed0_train": {"min": int(tl.min()), "mean": float(tl.mean()),
                        "p95": float(np.percentile(tl, 95)), "max": int(tl.max())},
        "max_len": max_len, "truncated_rows": n_trunc,
        "truncated_fraction": n_trunc / len(lengths),
    }
    log.info("Token lengths: %s", length_stats)

    fp = fingerprint(info["model"], info["revision"], a.dtype, max_len, row_ids, text_sha)
    out_dir = Path(a.out) / a.dataset
    out_dir.mkdir(parents=True, exist_ok=True)
    suffix = f"_limit{a.limit}" if a.limit else ""
    e_path, r_path = out_dir / f"tabllm{suffix}.npy", out_dir / f"tabllm{suffix}_row_ids.npy"
    m_path = out_dir / f"tabllm{suffix}_meta.json"
    if not a.force and e_path.exists() and r_path.exists() and m_path.exists():
        old = json.loads(m_path.read_text(encoding="utf-8"))
        if old.get("fingerprint") == fp:
            E_old, r_old = np.load(e_path), np.load(r_path)
            validate_outputs(E_old, r_old, row_ids)
            log.info("Cache is up to date (fingerprint match) -> nothing to do: %s", e_path)
            return 0
        log.info("Existing embedding has a different fingerprint -> recomputing")

    t0 = time.time()
    E = embed_in_chunks(texts, lengths, tok, model, info["device"], a.batch_size, max_len,
                        out_dir / f"_tabllm{suffix}_parts", fp, a.chunk_size)
    elapsed = time.time() - t0
    validate_outputs(E, row_ids, row_ids)

    # write data first, metadata (with fingerprint) last: a crash never leaves a
    # metadata file that vouches for incomplete arrays
    if m_path.exists():
        m_path.unlink()
    np.save(e_path, E)
    np.save(r_path, row_ids)
    (out_dir / f"tabllm{suffix}_examples.txt").write_text(
        "\n".join(f"row_id={r}: {t}" for r, t in zip(ex_ids, ex_texts)) + "\n", encoding="utf-8")
    meta = {
        "dataset": a.dataset, "fingerprint": fp, "n_rows": int(len(row_ids)),
        "dim": int(E.shape[1]), "dtype_saved": "float32", **info,
        "batch_size": a.batch_size, "fields": fields,
        "readable_names": {c: readable_name(c) for c in fields},
        "template": TEMPLATE, "serialization_version": SERIALIZATION_VERSION,
        "pooling": "attention-masked mean of last_hidden_state (encoder only)",
        "token_lengths": length_stats, "text_sha256": text_sha,
        "seconds": elapsed, "data_file": str(data_path),
    }
    m_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    shutil.rmtree(out_dir / f"_tabllm{suffix}_parts", ignore_errors=True)
    log.info("Saved -> %s %s (%.1f min)", e_path, E.shape, elapsed / 60)
    return 0


if __name__ == "__main__":
    sys.exit(main())
