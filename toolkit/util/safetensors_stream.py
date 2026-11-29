"""Streaming safetensors reader: read a checkpoint one tensor at a time.

Why: ``safetensors.torch.load_file`` maps the whole file AND materializes
copies of every tensor, so loading a 33 GB checkpoint costs 2x its size in
committed memory for the duration of the call (measured on this box: peak
commit = 2x file size, with both ``load_file`` and a manual ``safe_open``
loop over a full dict). This reader parses the container itself and returns
freshly allocated tensors, one at a time, so peak memory is
``model + one tensor`` instead of ``model + file + file``.

Format (stable since safetensors 0.2): 8-byte little-endian header length,
a JSON header mapping ``key -> {dtype, shape, data_offsets}``, then the
tensor data as a single little-endian blob. ``__metadata__`` is not a tensor.
"""

import json
import os
import struct
from typing import Dict, Iterator, Tuple

import torch

# safetensors dtype tags -> torch dtypes
_DTYPES = {
    "F64": torch.float64,
    "F32": torch.float32,
    "BF16": torch.bfloat16,
    "F16": torch.float16,
    "F8_E4M3": torch.float8_e4m3fn,
    "F8_E5M2": torch.float8_e5m2,
    "I64": torch.int64,
    "I32": torch.int32,
    "I16": torch.int16,
    "I8": torch.int8,
    "U8": torch.uint8,
    "BOOL": torch.bool,
}

# dtype tags we cannot rebuild from raw bytes on this torch build
_UNSUPPORTED = {
    tag: dt for tag, dt in _DTYPES.items() if dt is None or not hasattr(dt, "itemsize")
}


def _dtype_for(tag: str) -> torch.dtype:
    dtype = _DTYPES.get(tag)
    if dtype is None:
        raise ValueError(f"unsupported safetensors dtype {tag!r}")
    return dtype


def read_safetensors_header(path: str) -> Tuple[dict, int]:
    """Return (header, offset_of_data_section)."""
    with open(path, "rb") as f:
        raw_len = f.read(8)
        if len(raw_len) != 8:
            raise ValueError(f"{path}: not a safetensors file (short header)")
        header_len = struct.unpack("<Q", raw_len)[0]
        header_raw = f.read(header_len)
        if len(header_raw) != header_len:
            raise ValueError(f"{path}: truncated safetensors header")
        header = json.loads(header_raw.decode("utf-8"))
    if not isinstance(header, dict):
        raise ValueError(f"{path}: safetensors header is not an object")
    return header, 8 + header_len


def iter_state_dict_stream(
    path: str,
) -> Iterator[Tuple[str, torch.Tensor]]:
    """Yield ``(key, tensor)`` from a safetensors file, one tensor at a time.

    Tensors are read in file order (a single forward pass over the data
    section) and are private, writable allocations - they never alias the
    file, so callers may modify them in place afterwards.
    """
    header, data_start = read_safetensors_header(path)
    file_size = os.path.getsize(path)
    keys = sorted(
        (k for k, v in header.items() if k != "__metadata__"),
        key=lambda k: header[k]["data_offsets"][0],
    )
    with open(path, "rb") as f:
        for key in keys:
            spec = header[key]
            dtype = _dtype_for(spec["dtype"])
            shape = list(spec["shape"])
            start, end = spec["data_offsets"]
            nbytes = end - start
            if nbytes < 0 or data_start + end > file_size:
                raise ValueError(f"{path}: bad data_offsets for {key!r}")
            f.seek(data_start + start)
            numel = 1
            for dim in shape:
                numel *= dim
            if numel == 0 or nbytes == 0:
                yield key, torch.empty(shape, dtype=dtype)
                continue
            # read straight into the tensor's storage: one read() per tensor,
            # no intermediate bytes/bytearray copy
            tensor = torch.empty(nbytes, dtype=torch.uint8)
            read = f.readinto(tensor.numpy())
            if read != nbytes:
                raise ValueError(f"{path}: short read for {key!r}")
            tensor = tensor.view(dtype)
            if len(tensor) != numel:
                raise ValueError(
                    f"{path}: {key!r} size mismatch ({len(tensor)} != {numel})"
                )
            yield key, tensor.view(shape) if tensor.is_contiguous() else tensor.reshape(shape)


def load_file_stream(path: str) -> Dict[str, torch.Tensor]:
    """Drop-in for ``safetensors.torch.load_file`` with a 1-tensor peak.

    Returns the full dict (the caller still decides how to hand it over -
    ``load_state_dict(assign=True)`` moves these tensors without copying).
    """
    return dict(iter_state_dict_stream(path))


def load_state_dict_low_peak(path: str, device: str = "cpu") -> Dict[str, torch.Tensor]:
    """``safetensors.torch.load_file`` with a one-tensor peak, with fallback.

    PITFALL this exists for: ``load_file`` maps the whole file AND materializes
    copies of every tensor, so the call costs 2x the checkpoint in committed
    memory for its duration (measured: opening a ``safe_open`` handle commits
    the file, reading tensors through it is free - they are views - and
    ``load_file`` then adds a full second copy on top). For a 33 GB fp8
    checkpoint on a 64 GB box that transient peak (71 GB commit) is what looks
    like "the weights got duplicated before sampling". On Windows the file
    mapping is also charged to the process, so this is not just page cache.
    """
    try:
        state_dict = load_file_stream(path)
    except Exception as exc:
        # never let the fast path break a load: fall back to the reference reader
        print(
            f"[safetensors] streaming read failed for {os.path.basename(path)} "
            f"({exc}); falling back to safetensors.torch.load_file",
            flush=True,
        )
        from safetensors.torch import load_file

        state_dict = load_file(path, device=device)
        return state_dict
    if device not in ("cpu", "cpu:0", None):
        state_dict = {k: v.to(device=device) for k, v in state_dict.items()}
    return state_dict
