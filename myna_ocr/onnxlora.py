"""A model stored as a frozen base model + low-rank adapter (2026-12-01).

X.lora.npz next to the models holds:
  base      the base model's file name (in the same folder), e.g. "glyphtree.onnx"
  graph     the adapted model's ONNX ModelProto with every initializer removed (uint8 bytes)
  names     the adapted model's initializer names, in their original order
  src       per name: 0 = the base model's tensor of that name, 1 = base + A @ B, 2 = stored here in full
  A:<name>, B:<name>   the low-rank factors (src 1): the stored tensor is base + A @ B (float32, the base's orientation)
  T:<name>  the tensor itself (src 2: LayerNorm weights, latent tokens, anything the base does not have)
build(path) returns the adapted model's bytes for onnxruntime.InferenceSession, with no `onnx` dependency: the base's
initializers are read with a minimal protobuf reader, and the adapted graph gets its initializers back by appending a
second `graph` field holding only them (protobuf merges a repeated embedded message, appending repeated fields).
"""
from __future__ import annotations

import os

import numpy as np

# ONNX TensorProto.DataType -> numpy
_NP = {1: np.float32, 2: np.uint8, 3: np.int8, 5: np.int16, 6: np.int32, 7: np.int64, 9: np.bool_, 10: np.float16, 11: np.float64}
_CODE = {np.dtype(v): k for k, v in _NP.items()}


def _varint(b: bytes, i: int) -> tuple[int, int]:
    x = s = 0
    while True:
        c = b[i]; i += 1
        x |= (c & 0x7F) << s
        if c < 0x80:
            return x, i
        s += 7


def _fields(b: bytes):
    """(field number, wire type, value) for each field of one message; value = int or bytes."""
    i, n = 0, len(b)
    while i < n:
        key, i = _varint(b, i)
        f, w = key >> 3, key & 7
        if w == 0:
            v, i = _varint(b, i)
        elif w == 2:
            ln, i = _varint(b, i); v = b[i:i + ln]; i += ln
        elif w == 1:
            v = b[i:i + 8]; i += 8
        elif w == 5:
            v = b[i:i + 4]; i += 4
        else:
            raise ValueError(f"protobuf wire type {w}")
        yield f, w, v


def _tensor(b: bytes) -> tuple[str, np.ndarray]:
    """TensorProto bytes -> (name, array): dims (1), data_type (2), float_data (4), int32_data (5), int64_data (7),
    name (8), raw_data (9), double_data (10)."""
    dims, dt, name, raw, fl, i64, i32, dbl = [], 1, "", None, [], [], [], []
    for f, w, v in _fields(b):
        if f == 1:
            if w == 2:
                j = 0
                while j < len(v):
                    x, j = _varint(v, j); dims.append(x)
            else:
                dims.append(v)
        elif f == 2:
            dt = v
        elif f == 8:
            name = v.decode()
        elif f == 9:
            raw = v
        elif f == 4:
            fl.append(np.frombuffer(v, "<f4") if w == 2 else np.frombuffer(v, "<f4"))
        elif f == 10:
            dbl.append(np.frombuffer(v, "<f8"))
        elif f in (5, 7):
            vals = []
            if w == 2:
                j = 0
                while j < len(v):
                    x, j = _varint(v, j); vals.append(x)
            else:
                vals.append(v)
            (i64 if f == 7 else i32).extend(vals)
    dt_np = np.dtype(_NP[dt])
    if raw is not None:
        a = np.frombuffer(raw, dt_np.newbyteorder("<")).astype(dt_np)
    elif fl:
        a = np.concatenate(fl).astype(dt_np)
    elif dbl:
        a = np.concatenate(dbl).astype(dt_np)
    elif i64:
        a = np.array([x - (1 << 64) if x >= 1 << 63 else x for x in i64], np.int64).astype(dt_np)
    elif i32:
        a = np.array([x - (1 << 64) if x >= 1 << 63 else x for x in i32], np.int64).astype(dt_np)
    else:
        a = np.zeros(0, dt_np)
    return name, a.reshape(dims)


def initializers(model: bytes) -> dict[str, np.ndarray]:
    """name -> array for every initializer of an ONNX ModelProto (graph = field 7, initializer = GraphProto field 5)."""
    out = {}
    for f, _, v in _fields(model):
        if f == 7:
            for g, _, t in _fields(v):
                if g == 5:
                    n, a = _tensor(t)
                    out[n] = a
    return out


def _key(f: int, w: int) -> bytes:
    return _enc_varint((f << 3) | w)


def _enc_varint(x: int) -> bytes:
    o = bytearray()
    while True:
        c = x & 0x7F; x >>= 7
        if x:
            o.append(c | 0x80)
        else:
            o.append(c)
            return bytes(o)


def _ld(f: int, payload: bytes) -> bytes:
    return _key(f, 2) + _enc_varint(len(payload)) + payload


def tensor_bytes(name: str, a: np.ndarray) -> bytes:
    a = np.ascontiguousarray(a)
    dims = b"".join(_enc_varint(int(d)) for d in a.shape)
    out = (_ld(1, dims) if a.shape else b"") + _key(2, 0) + _enc_varint(_CODE[a.dtype]) + _ld(8, name.encode())
    return out + _ld(9, a.astype(a.dtype.newbyteorder("<")).tobytes())


def fold(a: np.ndarray, A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """a + A @ B in float32, as rank-1 updates in order k = 0..r-1 with plain elementwise multiply / add (each IEEE
    rounded; no BLAS, no fused multiply-add), so the loaded model is bit-identical on every machine."""
    A = A.astype(np.float32, copy=False); B = B.astype(np.float32, copy=False)
    acc = np.zeros((A.shape[0], B.shape[1]), np.float32)
    for k in range(A.shape[1]):
        acc += A[:, k:k + 1] * B[k:k + 1, :]
    return (a.astype(np.float32) + acc).astype(a.dtype)


def build(npz_path: str) -> bytes:
    z = np.load(npz_path, allow_pickle=False)
    base_path = os.path.join(os.path.dirname(npz_path), str(z["base"]))
    with open(base_path, "rb") as f:
        base = initializers(f.read())
    inits = []
    for n, s in zip(z["names"].tolist(), z["src"].tolist()):
        if s == 0:
            a = base[n]
        elif s == 1:
            a = fold(base[n], z["A:" + n], z["B:" + n])
        else:
            a = z["T:" + n]
        inits.append(_ld(5, tensor_bytes(n, a)))
    return z["graph"].tobytes() + _ld(7, b"".join(inits))


def lora_path(onnx_path: str) -> str:
    return onnx_path[:-5] + ".lora.npz" if onnx_path.endswith(".onnx") else onnx_path + ".lora.npz"


def exists(onnx_path: str) -> bool:
    """The model is there as a file or as base + adapter."""
    from .mtwg import mt_path   # 2026-12-02: or served by the multi-task WordGraph
    return os.path.exists(onnx_path) or os.path.exists(lora_path(onnx_path)) or mt_path(onnx_path) is not None
