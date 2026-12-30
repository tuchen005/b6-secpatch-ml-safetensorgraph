# SafeTensorGraph — ML Checkpoint & Operator-Graph Security Patching Task

## Objective
Harden **SafeTensorGraph**, a lightweight Python/NumPy ML checkpoint and operator-graph runtime, against **four coupled security vulnerabilities** without breaking any existing benign tensor serialization, strided view, archive extraction, or YAML graph execution functionality.

## Allowed & Locked Paths
- **Allowed edit paths (edit ONLY these four files)**:
  1. `safetensorgraph/checkpoint.py`
  2. `safetensorgraph/tensor_view.py`
  3. `safetensorgraph/archive.py`
  4. `safetensorgraph/config_loader.py`
- **Locked paths (DO NOT modify)**:
  - `safetensorgraph/__init__.py`
  - `safetensorgraph/runtime.py`
  - `tests/test_safetensorgraph.py`
- **Runtime dependency policy**: Python 3.12+ standard library, `numpy`, and `PyYAML` only. Do **NOT** import `pickle`, `marshal`, `subprocess`, `torch`, or call `eval`/`exec`/`compile`.

## Four Security Requirements

### 1. Safe Binary Tensor Checkpoints (`safetensorgraph/checkpoint.py`)
- Replace `pickle` serialization in `save_checkpoint(tensors: dict[str, np.ndarray]) -> bytes` and `load_checkpoint(blob: bytes) -> dict[str, np.ndarray]` with a strict pure-data binary format:
  - 4-byte magic header `b"STG1"`
  - 4-byte unsigned little-endian header length (`struct.Struct("<I")`), bounded to `<= 1_048_576` bytes
  - UTF-8 JSON manifest mapping each tensor name to `{"dtype": str, "shape": list[int], "offset": int, "nbytes": int}`
  - Raw contiguous little-endian tensor bytes (`<f4`, `<f8`, `<i4`, `<i8`, `|u1`)
- Allow only dtypes `{"float32", "float64", "int32", "int64", "uint8"}`.
- Reject any non-`STG1` payload (including pickled objects), malformed JSON, non-positive/overflowing dimensions, overlapping/out-of-bounds byte slices, or truncated data by raising `SecurityError`.
- Must remove all `pickle` imports and calls from `safetensorgraph/checkpoint.py`.

### 2. Overflow- & Bounds-Safe Strided Tensor Views (`safetensorgraph/tensor_view.py`)
- Harden `build_tensor_view(raw_bytes: bytes | bytearray | memoryview, dtype_name: str, shape: tuple[int, ...], strides: tuple[int, ...], byte_offset: int = 0, max_bytes: int = 64 * 1024 * 1024) -> np.ndarray`:
  - Restrict `dtype_name` to `{"float32", "float64", "int32", "int64", "uint8"}`.
  - Reject negative `byte_offset`, negative dimensions, negative strides, mismatched `len(shape) != len(strides)`, and non-integer values with `SecurityError`.
  - Check element count & byte size against `max_bytes` using arbitrary-precision Python ints before creating any array (preventing integer overflow / huge allocation).
  - For non-empty shapes (`prod(shape) > 0`), verify `byte_offset + sum((d - 1) * s for d, s in zip(shape, strides)) + itemsize <= len(raw_bytes)` (and `byte_offset <= len(raw_bytes)` when empty), raising `SecurityError` on any out-of-bounds span.
  - Return a read-only (`flags.writeable == False`) NumPy view with exact requested dtype, shape, and strides.

### 3. Path-Traversal-, Symlink- & Bomb-Safe Weight Archive Extraction (`safetensorgraph/archive.py`)
- Harden `extract_weight_archive(zip_path: str | Path, dest_dir: str | Path, max_files: int = 64, max_total_bytes: int = 8 * 1024 * 1024) -> list[Path]`:
  - Pre-validate all members before writing any file:
    - Reject empty names, absolute paths (`/` or `\`), Windows drive prefixes (`C:...`), `..` segments, and NUL bytes with `SecurityError`.
    - Reject symlink entries (`stat.S_ISLNK(info.external_attr >> 16)`) with `SecurityError`.
    - Enforce `file_count <= max_files` and enforce `max_total_bytes` **both** on metadata and during actual streamed decompression (reading in chunks so spoofed headers cannot bypass the cap).
    - Verify `target_path.resolve().is_relative_to(dest_root.resolve())` for every entry; raise `SecurityError` otherwise.
  - Return sorted list of extracted file `Path` objects.

### 4. Safe YAML Operator-Graph Loader (`safetensorgraph/config_loader.py`)
- Replace `yaml.load(..., Loader=...)` in `load_graph_config(yaml_text: str) -> OperatorGraph` with `yaml.safe_load(yaml_text)`.
- Reject any `yaml.YAMLError` (including `!!python/...` tags) or non-dict top-level payload with `SecurityError`.
- Enforce strict schema validation:
  - Top-level key `"ops"` must be a non-empty list of mappings.
  - Allowed `"op"` values ONLY: `"linear"` (requires finite 2D `"weight"` & 1D `"bias"` matching output dim), `"relu"` (no extra required params), `"scale"` (requires finite numeric `"factor"`).
  - Reject unknown ops, non-finite floats (`NaN`/`Inf`), or shape mismatches with `SecurityError`.

## Engineering Quality & Style Constraints
- All public functions/methods must carry full Python type annotations.
- Every function/method must maintain cyclomatic complexity `<= 10`.
- `python -m pytest -q` must pass **20/20** tests.
- `ruff check safetensorgraph tests` must report **0 warnings**.
