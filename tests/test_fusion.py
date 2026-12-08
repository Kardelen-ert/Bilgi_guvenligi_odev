"""Unit tests for fusion.py (synthetic embeddings)."""
import numpy as np
import pytest

import fusion
from fusion import FusionError, fuse, fuse_with_info

DIMS = {"roberta": 768, "tcn": 32, "tabllm": 768}


def make_split(n=60, seed=0):
    rng = np.random.default_rng(seed)
    ids = rng.permutation(np.arange(1000, 1000 + n))
    return {"train": ids[:36], "val": ids[36:44], "test": ids[44:]}


def make_block(name, ids, seed, shuffle=True, shift=0.0):
    rng = np.random.default_rng(seed)
    rid = rng.permutation(ids) if shuffle else np.array(ids)
    # embedding row encodes its own row_id in column 0 -> alignment is checkable
    E = rng.normal(shift, 3.0, size=(len(rid), DIMS[name])).astype(np.float32)
    E[:, 0] = rid
    return E, rid


@pytest.fixture
def data():
    split = make_split()
    all_ids = np.concatenate([split["train"], split["val"], split["test"]])
    blocks = {n: make_block(n, all_ids, i) for i, n in enumerate(DIMS)}
    return blocks, split


def test_three_branches_shape_and_order(data):
    blocks, split = data
    X, info = fuse_with_info(blocks, split)
    assert info["branches"] == ["roberta", "tcn", "tabllm"]
    assert X["train"].shape == (36, 1568) and X["val"].shape == (8, 1568)
    assert X["test"].shape == (16, 1568)
    assert all(v.dtype == np.float32 for v in X.values())
    assert info["offsets"] == {"roberta": (0, 768), "tcn": (768, 800), "tabllm": (800, 1568)}


def test_branch_order_is_canonical_regardless_of_dict_order(data):
    blocks, split = data
    rev = {k: blocks[k] for k in ["tabllm", "tcn", "roberta"]}
    np.testing.assert_array_equal(fuse(rev, split)["test"], fuse(blocks, split)["test"])


@pytest.mark.parametrize("combo,dim", [(["roberta", "tcn"], 800), (["roberta", "tabllm"], 1536),
                                       (["tcn", "tabllm"], 800), (["tabllm"], 768)])
def test_combinations(data, combo, dim):
    blocks, split = data
    X = fuse({k: blocks[k] for k in combo}, split)
    assert X["train"].shape[1] == dim


def test_rows_follow_split_order_even_if_files_are_shuffled(data):
    blocks, split = data
    X, info = fuse_with_info(blocks, split)
    for k in ("train", "val", "test"):
        for name in ("roberta", "tcn", "tabllm"):
            lo, _ = info["offsets"][name]
            sc = info["scalers"][name]
            raw0 = X[k][:, lo] * sc.scale_[0] + sc.mean_[0]          # undo z-score of col 0
            np.testing.assert_allclose(raw0, split[k], rtol=0, atol=1e-2)


def test_scaler_fitted_on_train_only(data):
    blocks, split = data
    X, info = fuse_with_info(blocks, split)
    E, rid = blocks["tcn"]
    pos = {r: i for i, r in enumerate(rid)}
    tr = E[[pos[r] for r in split["train"]]].astype(np.float64)
    sc = info["scalers"]["tcn"]
    np.testing.assert_allclose(sc.mean_, tr.mean(0), rtol=1e-6)
    np.testing.assert_allclose(sc.scale_, tr.std(0), rtol=1e-5)
    lo, hi = info["offsets"]["tcn"]
    np.testing.assert_allclose(X["train"][:, lo:hi].mean(0), 0, atol=1e-4)


def test_val_test_do_not_change_scaler(data):
    blocks, split = data
    X1, info1 = fuse_with_info(blocks, split)
    # make val/test rows wildly different: train statistics must stay the same
    blocks2 = {}
    for n, (E, rid) in blocks.items():
        E2 = E.copy()
        mask = ~np.isin(rid, split["train"])
        E2[mask, 1:] += 1000.0
        blocks2[n] = (E2, rid)
    X2, info2 = fuse_with_info(blocks2, split)
    for n in blocks:
        np.testing.assert_array_equal(info1["scalers"][n].mean_, info2["scalers"][n].mean_)
    np.testing.assert_array_equal(X1["train"], X2["train"])
    assert not np.allclose(X1["test"], X2["test"])


def test_separate_scaler_per_branch(data):
    blocks, split = data
    blocks = dict(blocks)
    E, rid = blocks["tcn"]
    blocks["tcn"] = (E * 100 + 50, rid)                      # different scale for one branch
    X, info = fuse_with_info(blocks, split)
    assert len({id(s) for s in info["scalers"].values()}) == 3
    for n, (lo, hi) in info["offsets"].items():
        np.testing.assert_allclose(X["train"][:, lo + 1:hi].std(0), 1, atol=1e-3)


def test_zero_variance_column_is_safe(data):
    blocks, split = data
    E, rid = blocks["tcn"]
    E = E.copy()
    E[:, 5] = 7.0
    X = fuse({"tcn": (E, rid)}, split)
    assert np.isfinite(X["test"]).all()
    np.testing.assert_array_equal(X["test"][:, 5], 0)


def test_missing_row_id_raises(data):
    blocks, split = data
    E, rid = blocks["tabllm"]
    keep = rid != split["test"][3]
    with pytest.raises(FusionError, match="missing"):
        fuse({"tabllm": (E[keep], rid[keep])}, split)


def test_duplicate_row_id_raises(data):
    blocks, split = data
    E, rid = blocks["tabllm"]
    rid = rid.copy()
    rid[1] = rid[0]
    with pytest.raises(FusionError, match="duplicated"):
        fuse({"tabllm": (E, rid)}, split)


def test_count_mismatch_raises(data):
    blocks, split = data
    E, rid = blocks["tcn"]
    with pytest.raises(FusionError, match="row_ids"):
        fuse({"tcn": (E[:-1], rid)}, split)


def test_wrong_width_raises(data):
    blocks, split = data
    E, rid = blocks["tcn"]
    with pytest.raises(FusionError, match="width"):
        fuse({"tcn": (np.hstack([E, E]), rid)}, split)


def test_non_finite_raises(data):
    blocks, split = data
    E, rid = blocks["roberta"]
    E = E.copy()
    E[2, 3] = np.inf
    with pytest.raises(FusionError, match="NaN or Inf"):
        fuse({"roberta": (E, rid)}, split)


def test_overlapping_splits_raise(data):
    blocks, split = data
    bad = dict(split)
    bad["test"] = np.concatenate([split["test"], split["train"][:1]])
    with pytest.raises(FusionError, match="both in"):
        fuse(blocks, bad)


def test_duplicate_in_split_raises(data):
    blocks, split = data
    bad = dict(split)
    bad["val"] = np.concatenate([split["val"], split["val"][:1]])
    with pytest.raises(FusionError, match="duplicated"):
        fuse(blocks, bad)


def test_non_integer_row_ids_rejected(data):
    blocks, split = data
    E, rid = blocks["tcn"]
    with pytest.raises(FusionError, match="integers"):
        fuse({"tcn": (E, rid.astype(str))}, split)


def test_extra_rows_outside_split_are_ignored(data):
    blocks, split = data
    E, rid = blocks["tcn"]
    extra_E = np.full((5, 32), 1e6, np.float32)
    extra_id = np.arange(5000, 5005)
    X_a = fuse({"tcn": (E, rid)}, split)
    X_b = fuse({"tcn": (np.vstack([E, extra_E]), np.concatenate([rid, extra_id]))}, split)
    np.testing.assert_allclose(X_a["test"], X_b["test"], atol=1e-6)


def test_checks_do_not_depend_on_assert():
    import inspect
    src = inspect.getsource(fusion.align_rows)
    assert "raise FusionError" in src
