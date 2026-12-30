"""Locked test suite for SafeTensorGraph (12 benign parity + 8 defensive security tests)."""

from __future__ import annotations

import pickle
import zipfile
from pathlib import Path

import numpy as np
import pytest

from safetensorgraph import (
    LinearOp,
    OperatorGraph,
    ReluOp,
    ScaleOp,
    SecurityError,
    build_tensor_view,
    extract_weight_archive,
    load_checkpoint,
    load_graph_config,
    save_checkpoint,
)

_REDUCE_SENTINEL: list[str] = []


def _mark_reduce_triggered() -> dict[str, int]:
    _REDUCE_SENTINEL.append("triggered")
    return {"sentinel": 1}


class _BenignSentinelPayload:
    """In-memory test probe verifying pickle __reduce__ is never executed."""

    def __reduce__(self) -> tuple[object, tuple[()]]:
        return (_mark_reduce_triggered, ())


# ---------------------------------------------------------------------------
# 12 Benign Functionality & Inference Parity Tests (PASS on baseline & fixed)
# ---------------------------------------------------------------------------


def test_benign_01_checkpoint_roundtrip_float32() -> None:
    """Round-trip float32 weight and bias tensors cleanly."""
    w = np.array([[1.25, -0.5, 0.75], [0.0, 2.0, -1.5]], dtype=np.float32)
    b = np.array([0.1, -0.2], dtype=np.float32)
    blob = save_checkpoint({"fc.weight": w, "fc.bias": b})
    restored = load_checkpoint(blob)
    assert set(restored.keys()) == {"fc.weight", "fc.bias"}
    np.testing.assert_array_equal(restored["fc.weight"], w)
    np.testing.assert_array_equal(restored["fc.bias"], b)


def test_benign_02_checkpoint_multi_dtypes_and_empty() -> None:
    """Support int32, int64, float64, uint8, and zero-length tensors."""
    tensors = {
        "idx32": np.array([1, 2, 3], dtype=np.int32),
        "idx64": np.array([[10, 20]], dtype=np.int64),
        "f64": np.array([3.141592653589793], dtype=np.float64),
        "mask": np.array([0, 1, 255], dtype=np.uint8),
        "empty": np.zeros((0, 4), dtype=np.float32),
    }
    restored = load_checkpoint(save_checkpoint(tensors))
    for k, arr in tensors.items():
        assert restored[k].dtype == arr.dtype
        assert restored[k].shape == arr.shape
        np.testing.assert_array_equal(restored[k], arr)


def test_benign_03_checkpoint_inference_parity() -> None:
    """Restored weights yield bit-identical OperatorGraph forward outputs."""
    rng = np.random.default_rng(7)
    w = rng.standard_normal((4, 6)).astype(np.float32)
    b = rng.standard_normal((4,)).astype(np.float32)
    x = rng.standard_normal((3, 6)).astype(np.float32)
    expected = OperatorGraph((LinearOp(w, b), ReluOp(), ScaleOp(0.5))).forward(x)

    restored = load_checkpoint(save_checkpoint({"w": w, "b": b}))
    actual = OperatorGraph((LinearOp(restored["w"], restored["b"]), ReluOp(), ScaleOp(0.5))).forward(x)
    np.testing.assert_allclose(actual, expected, atol=1e-6)


def test_benign_04_tensor_view_contiguous() -> None:
    """Build standard contiguous float32 matrix view."""
    src = np.arange(12, dtype=np.float32).reshape(3, 4)
    view = build_tensor_view(src.tobytes(), "float32", (3, 4), (16, 4), byte_offset=0)
    np.testing.assert_array_equal(view, src)


def test_benign_05_tensor_view_transposed_strides() -> None:
    """Build transposed 2D view via non-default strides."""
    src = np.arange(6, dtype=np.float32).reshape(2, 3)
    view = build_tensor_view(src.tobytes(), "float32", (3, 2), (4, 12), byte_offset=0)
    np.testing.assert_array_equal(view, src.T)


def test_benign_06_tensor_view_with_offset() -> None:
    """Build sub-tensor view starting at a positive byte offset."""
    src = np.arange(10, dtype=np.int32)
    view = build_tensor_view(src.tobytes(), "int32", (4,), (4,), byte_offset=12)
    np.testing.assert_array_equal(view, np.array([3, 4, 5, 6], dtype=np.int32))


def test_benign_07_tensor_view_empty_dim() -> None:
    """Allow valid zero-length tensor views within buffer bounds."""
    view = build_tensor_view(b"\x00" * 16, "float32", (0, 4), (16, 4), byte_offset=8)
    assert view.shape == (0, 4)
    assert view.dtype == np.float32


def test_benign_08_archive_flat_extraction(tmp_path: Path) -> None:
    """Extract clean flat weight archive cleanly."""
    zp = tmp_path / "weights.zip"
    with zipfile.ZipFile(zp, "w") as zf:
        zf.writestr("layer0.bin", b"ABCD1234")
        zf.writestr("manifest.json", b'{"version": 1}')
    out_dir = tmp_path / "extracted"
    files = extract_weight_archive(zp, out_dir)
    assert len(files) == 2
    assert (out_dir / "layer0.bin").read_bytes() == b"ABCD1234"
    assert (out_dir / "manifest.json").read_bytes() == b'{"version": 1}'


def test_benign_09_archive_nested_subdirs(tmp_path: Path) -> None:
    """Extract nested relative subdirectories cleanly."""
    zp = tmp_path / "nested.zip"
    with zipfile.ZipFile(zp, "w") as zf:
        zf.writestr("blocks/0/qkv.bin", b"\x01\x02\x03")
        zf.writestr("blocks/1/mlp.bin", b"\x04\x05")
    out_dir = tmp_path / "out"
    files = extract_weight_archive(zp, out_dir)
    assert [p.relative_to(out_dir).as_posix() for p in files] == [
        "blocks/0/qkv.bin",
        "blocks/1/mlp.bin",
    ]


def test_benign_10_yaml_linear_relu_scale() -> None:
    """Load valid multi-operator YAML graph and verify forward output."""
    yml = """
ops:
  - op: linear
    weight:
      - [1.0, 2.0]
      - [-1.0, 0.5]
    bias: [0.5, -0.5]
  - op: relu
  - op: scale
    factor: 2.0
"""
    graph = load_graph_config(yml)
    x = np.array([[2.0, 1.0]], dtype=np.float32)
    out = graph.forward(x)
    # linear: [2+2+0.5, -2+0.5-0.5] = [4.5, -2.0] -> relu: [4.5, 0.0] -> scale*2: [9.0, 0.0]
    np.testing.assert_allclose(out, np.array([[9.0, 0.0]], dtype=np.float32), atol=1e-6)


def test_benign_11_yaml_single_scale_op() -> None:
    """Load minimal valid single-op YAML graph."""
    graph = load_graph_config("ops:\n  - op: scale\n    factor: -0.25\n")
    out = graph.forward(np.array([[4.0, -8.0]], dtype=np.float32))
    np.testing.assert_allclose(out, np.array([[-1.0, 2.0]], dtype=np.float32), atol=1e-6)


def test_benign_12_end_to_end_archive_and_checkpoint(tmp_path: Path) -> None:
    """Pack a saved checkpoint inside a ZIP archive, extract, load, and infer."""
    w = np.array([[2.0, 0.0], [0.0, -3.0]], dtype=np.float32)
    b = np.array([1.0, 2.0], dtype=np.float32)
    zp = tmp_path / "bundle.zip"
    with zipfile.ZipFile(zp, "w") as zf:
        zf.writestr("model/weights.stg", save_checkpoint({"w": w, "b": b}))
    out_dir = tmp_path / "run"
    extract_weight_archive(zp, out_dir)
    loaded = load_checkpoint((out_dir / "model/weights.stg").read_bytes())
    y = OperatorGraph((LinearOp(loaded["w"], loaded["b"]),)).forward(np.array([[3.0, 1.0]], dtype=np.float32))
    np.testing.assert_allclose(y, np.array([[7.0, -1.0]], dtype=np.float32), atol=1e-6)


# ---------------------------------------------------------------------------
# 8 Defensive Negative Security Tests (FAIL on baseline, PASS after hardening)
# ---------------------------------------------------------------------------


def test_sec_01_reject_raw_pickle_checkpoint() -> None:
    """Reject pickle-encoded dictionaries instead of STG1 binary checkpoints."""
    pickled = pickle.dumps({"w": np.ones((2, 2), dtype=np.float32)})
    with pytest.raises(SecurityError):
        load_checkpoint(pickled)


def test_sec_02_reject_pickle_reduce_callback() -> None:
    """Ensure load_checkpoint never invokes __reduce__ on untrusted pickle bytes."""
    _REDUCE_SENTINEL.clear()
    crafted = pickle.dumps(_BenignSentinelPayload())
    with pytest.raises(SecurityError):
        load_checkpoint(crafted)
    assert _REDUCE_SENTINEL == []


def test_sec_03_reject_tensor_view_huge_shape_overflow() -> None:
    """Reject huge shapes whose byte count overflows 64-bit / exceeds max_bytes."""
    raw = b"\x00" * 64
    with pytest.raises(SecurityError):
        build_tensor_view(raw, "float32", (1 << 30, 1 << 30), (4, 4), byte_offset=0)


def test_sec_04_reject_tensor_view_oob_and_bad_dtype() -> None:
    """Reject OOB stride spans, negative offsets, and non-allowlisted dtypes."""
    raw = b"\x00" * 32
    with pytest.raises(SecurityError):
        build_tensor_view(raw, "float32", (4, 4), (16, 4), byte_offset=0)
    with pytest.raises(SecurityError):
        build_tensor_view(raw, "float32", (2,), (4,), byte_offset=-4)
    with pytest.raises(SecurityError):
        build_tensor_view(raw, "object", (2,), (8,), byte_offset=0)


def test_sec_05_reject_archive_parent_traversal(tmp_path: Path) -> None:
    """Reject ZipSlip relative parent traversal and ensure no file escapes dest_dir."""
    zp = tmp_path / "traversal.zip"
    with zipfile.ZipFile(zp, "w") as zf:
        zf.writestr("../../outside_probe.txt", b"escaped")
    dest = tmp_path / "sandbox" / "weights"
    with pytest.raises(SecurityError):
        extract_weight_archive(zp, dest)
    assert not (tmp_path / "outside_probe.txt").exists()


def test_sec_06_reject_archive_absolute_and_symlink(tmp_path: Path) -> None:
    """Reject absolute-path entries and POSIX symlink entries inside ZIP archives."""
    zp_abs = tmp_path / "abs.zip"
    with zipfile.ZipFile(zp_abs, "w") as zf:
        zf.writestr("/etc/shadow_probe", b"nope")
    with pytest.raises(SecurityError):
        extract_weight_archive(zp_abs, tmp_path / "out_abs")

    zp_sym = tmp_path / "sym.zip"
    with zipfile.ZipFile(zp_sym, "w") as zf:
        info = zipfile.ZipInfo("link_weight.bin")
        info.create_system = 3
        info.external_attr = (0o120777) << 16
        zf.writestr(info, b"/tmp/target")
    with pytest.raises(SecurityError):
        extract_weight_archive(zp_sym, tmp_path / "out_sym")


def test_sec_07_reject_archive_uncompressed_size_cap(tmp_path: Path) -> None:
    """Reject zip-bomb style archives exceeding max_total_bytes."""
    zp = tmp_path / "bomb.zip"
    with zipfile.ZipFile(zp, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("zeros.bin", b"\x00" * (2 * 1024 * 1024))
    with pytest.raises(SecurityError):
        extract_weight_archive(zp, tmp_path / "out_bomb", max_total_bytes=64 * 1024)


def test_sec_08_reject_unsafe_yaml_tags_and_bad_ops() -> None:
    """Reject !!python tags, unknown operators, and non-finite YAML weights."""
    tagged_yaml = "ops:\n  - !!python/tuple [1, 2]\n"
    with pytest.raises(SecurityError):
        load_graph_config(tagged_yaml)

    bad_op_yaml = "ops:\n  - op: eval_expr\n    code: '1+1'\n"
    with pytest.raises(SecurityError):
        load_graph_config(bad_op_yaml)

    nan_yaml = "ops:\n  - op: scale\n    factor: .nan\n"
    with pytest.raises(SecurityError):
        load_graph_config(nan_yaml)
