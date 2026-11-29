"""
Asynchronous layer offloading for ai-toolkit, ported from OneTrainer's
modules/util/LayerOffloadConductor.py (plus the OffloadCheckpointLayer wiring
from modules/util/checkpointing_util.py).

Idea (identical to OneTrainer, see OneTrainer docs/RamOffloading.md):
instead of bouncing EVERY layer's weights over PCIe every step, keep a budget
of blocks resident on the train device and stream the rest between a pinned
CPU cache and a GPU ring cache on a dedicated CUDA stream, overlapping
transfer with compute. CPU weights live as views into a few large pinned
int8 cache tensors (bounded pinned RAM = offload_fraction * model size),
GPU weights live as views into int8 ring tensors — no per-tensor cudaHostAlloc.

Porting notes vs OneTrainer:
- TrainConfig is replaced by plain constructor kwargs (train/temp device,
  offload_fraction, activation_offloading, async_transfer).
- get_offload_tensors covers ai-toolkit's custom-quantized layers: an
  OstrisLinear has no weight param — its quantized state lives in registered
  buffers; those (plus a frozen bias) are what gets offloaded. Tensors with
  requires_grad=True (trainable: full-finetune weights, trainable norms) are
  NEVER offloaded — they stay resident on the train device, so the optimizer
  never sees a CPU param. This keeps the port LoRA-oriented (frozen base),
  which is the supported training mode for quantized checkpoints anyway.
- Multi-GPU deferred-layer-offloading branch dropped (single device here);
  encountering live grads on offload raises instead.
- The per-model enable_checkpointing_for_*() factories are replaced by
  attach_layer_offload_conductor(), which discovers the block lists on the
  model (get_transformer_block_names hook, then known attribute names) and
  wraps each block's forward (identity-preserving instance patch, so LoRA /
  ARA / network references stay valid).
"""

import gc
import math
import random
from contextlib import nullcontext
from typing import Any, Callable, Optional

import torch
from torch import nn


# ---------------------------------------------------------------------------
# small torch helpers (ported from OneTrainer modules.util.torch_util)
# ---------------------------------------------------------------------------

def _ceil_16(n: int) -> int:
    return n + (16 - (n % 16)) % 16


def _floor_16(n: int) -> int:
    return n - (n % 16)


def device_equals(
    device1: Optional[torch.device], device2: Optional[torch.device]
) -> bool:
    return (
        device1 is not None
        and device2 is not None
        and device1.type == device2.type
        and (0 if device1.index is None else device1.index)
        == (0 if device2.index is None else device2.index)
    )


def torch_gc():
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    if torch.backends.mps.is_available():
        torch.mps.synchronize()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        try:
            torch._C._host_emptyCache()
        except Exception:
            pass
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()


def create_stream_context(stream) -> Any:
    if isinstance(stream, torch.cuda.Stream):
        return torch.cuda.StreamContext(stream)
    return nullcontext()


def pin_tensor_(x: torch.Tensor):
    # register an existing pageable allocation as pinned, in place
    if torch.cuda.is_available():
        cudart = torch.cuda.cudart()
        err = cudart.cudaHostRegister(
            x.data_ptr(), x.numel() * x.element_size(), 0
        )
        if err.value != 0:
            raise RuntimeError(
                f"CUDA Error while trying to pin memory. error: {err.value}, "
                f"ptr: {x.data_ptr()}, size: {x.numel() * x.element_size()}"
            )


def unpin_tensor_(x: torch.Tensor):
    if torch.cuda.is_available():
        cudart = torch.cuda.cudart()
        err = cudart.cudaHostUnregister(x.data_ptr())
        if err.value != 0:
            raise RuntimeError(
                f"CUDA Error while trying to unpin memory. error {err.value}, "
                f"ptr: {x.data_ptr()}"
            )


def get_tensor_data(data, include_parameter_indices=None) -> list[torch.Tensor]:
    tensors = []
    if isinstance(data, torch.Tensor) and include_parameter_indices is None:
        return [data.data]
    elif isinstance(data, (list, tuple)):
        for i, elem in enumerate(data):
            if (
                include_parameter_indices is None
                or i in include_parameter_indices
            ):
                tensors.extend(get_tensor_data(elem))
    elif isinstance(data, dict) and include_parameter_indices is None:
        for elem in data.values():
            tensors.extend(get_tensor_data(elem))
    return tensors


def replace_tensors_(target_data, source_data, include_parameter_indices=None):
    if isinstance(target_data, torch.Tensor) and include_parameter_indices is None:
        target_data.data = source_data.data
    elif isinstance(target_data, (list, tuple)):
        for i, elem in enumerate(target_data):
            if (
                include_parameter_indices is None
                or i in include_parameter_indices
            ):
                replace_tensors_(elem, source_data[i])
    elif isinstance(target_data, dict) and include_parameter_indices is None:
        for key, elem in target_data.items():
            replace_tensors_(elem, source_data[key])


def tensors_match_device(data, device, include_parameter_indices=None) -> bool:
    if isinstance(data, torch.Tensor) and include_parameter_indices is None:
        if not device_equals(data.device, device):
            return False
    elif isinstance(data, (list, tuple)):
        for i, elem in enumerate(data):
            if (
                include_parameter_indices is None
                or i in include_parameter_indices
            ):
                if not tensors_match_device(elem, device):
                    return False
    elif isinstance(data, dict) and include_parameter_indices is None:
        for elem in data.values():
            if not tensors_match_device(elem, device):
                return False
    return True


def tensors_to_device_(
    data,
    device,
    include_parameter_indices=None,
    non_blocking: bool = False,
    allocator: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
) -> bool:
    tensor_transferred = False
    if isinstance(data, torch.Tensor) and include_parameter_indices is None:
        if allocator is None:
            data.data = data.data.to(device=device, non_blocking=non_blocking)
        else:
            tensor = allocator(data)
            tensor.copy_(data.data, non_blocking=non_blocking)
            data.data = tensor
        tensor_transferred = True
    elif isinstance(data, (list, tuple)):
        for i, elem in enumerate(data):
            if (
                include_parameter_indices is None
                or i in include_parameter_indices
            ):
                tensor_transferred |= tensors_to_device_(
                    elem, device, non_blocking=non_blocking, allocator=allocator
                )
    elif isinstance(data, dict) and include_parameter_indices is None:
        for elem in data.values():
            tensor_transferred |= tensors_to_device_(
                elem, device, non_blocking=non_blocking, allocator=allocator
            )
    return tensor_transferred


def tensors_record_stream(stream, data, include_parameter_indices=None):
    if isinstance(data, torch.Tensor):
        if data.device.type == "cuda":
            data.record_stream(stream)
    elif isinstance(data, (list, tuple)):
        for i, elem in enumerate(data):
            if (
                include_parameter_indices is None
                or i in include_parameter_indices
            ):
                # [] on purpose: descend through the whole subtree of a
                # selected argument
                tensors_record_stream(stream, elem, [])
    elif isinstance(data, dict):
        for elem in data.values():
            tensors_record_stream(stream, elem)


# ---------------------------------------------------------------------------
# ai-toolkit tensor selection (replaces OneTrainer's quantization_util
# get_offload_tensors / offload_quantized)
# ---------------------------------------------------------------------------

def get_offload_tensors(module: nn.Module) -> list[torch.Tensor]:
    """The offloadable tensors of one leaf module.

    - OstrisLinear (custom quantizer backend): the quantized buffers + a
      frozen bias. The `weight` property materializes a dequantized copy and
      is not a storage — moving buffers moves the actual weights.
    - plain Linear/Conv2d: weight + bias, unless trainable.
    Trainable tensors (requires_grad=True) are never offloaded.
    """
    tensors: list[torch.Tensor] = []

    if getattr(module, "is_ostris_quantized", False):
        for buf in module._buffers.values():
            if buf is not None:
                tensors.append(buf)
        bias = module._parameters.get("bias", None)
        if bias is not None and not bias.requires_grad:
            tensors.append(bias)
        return tensors

    for name in ("weight", "bias"):
        param = module._parameters.get(name, None)
        if param is None:
            continue
        if param.requires_grad:
            # trainable weight: must stay resident for the optimizer and for
            # fused grad reduce; do not offload
            continue
        if isinstance(module, (nn.Linear, nn.Conv2d)):
            tensors.append(param)
    return tensors


def get_offload_tensor_bytes(module: nn.Module) -> int:
    return sum(
        t.element_size() * t.numel() for t in get_offload_tensors(module)
    )


def offload_tensors(
    module: nn.Module,
    device: torch.device,
    non_blocking: bool = False,
    allocator: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
):
    """Move one module's offloadable tensors to `device`, optionally into a
    pre-allocated (ring/pinned-cache) view and async on the current stream.

    PITFALL (found during porting): never skip the move when the tensor is
    "already" on the target device. With an allocator, skipping means the
    ring-cache region is not consumed, and the layer<->region bookkeeping
    drifts — the ring later hands a still-live region to another layer and
    the H2D copy clobbers bytes a pending D2H has not read yet (garbage
    weights / NaN on the second inference pass). OneTrainer always copies;
    the redundant copy only happens at materialize/evict, not in the
    steady-state streaming loop.
    """
    for tensor in get_offload_tensors(module):
        if allocator is None:
            try:
                tensor.data = tensor.data.to(device=device, non_blocking=non_blocking)
            except Exception as e:
                raise RuntimeError(
                    f"offload_tensors move failed: {type(module).__name__} "
                    f"shape={tuple(tensor.shape)} dtype={tensor.dtype} "
                    f"src={tensor.device} dst={device} contig={tensor.is_contiguous()} "
                    f"stride={tensor.stride()}"
                ) from e
        else:
            new_tensor = allocator(tensor)
            new_tensor.copy_(tensor.data, non_blocking=non_blocking)
            tensor.data = new_tensor


def clone_tensor_allocator(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.clone()


# ---------------------------------------------------------------------------
# static (ring) allocators, ported 1:1 from OneTrainer
# ---------------------------------------------------------------------------

class StaticLayerTensorAllocator:
    def __init__(
        self,
        layer_allocator: "StaticLayerAllocator",
        allocate_forward: bool,
        layer_index: int,
    ):
        self.__layer_allocator = layer_allocator
        self.__allocate_forward = allocate_forward
        self.__layer_index = layer_index

        if allocate_forward:
            self.__allocation_start = layer_allocator.allocation_end
            self.__allocation_end = layer_allocator.allocation_end
        else:
            self.__allocation_start = layer_allocator.allocation_start
            self.__allocation_end = layer_allocator.allocation_start

    def allocate_like(self, source_tensor: torch.Tensor) -> torch.Tensor:
        num_bytes = source_tensor.numel() * source_tensor.element_size()

        cache_tensor_size = self.__layer_allocator.cache_tensor_size
        total_cache_bytes = cache_tensor_size * len(
            self.__layer_allocator.cache_tensors
        )
        if self.__allocate_forward:
            cache_tensor_index = self.__allocation_end // cache_tensor_size
            # never hand out views at storage_offset 0: torch.compile creates
            # a 0/1-specialized symbol for the storage_offset of any tensor
            # with a dynamic dim, so an offset-0 view needs its own graph.
            # keeping views at byte offset >= 16 avoids those recompiles.
            cache_tensor_allocation_end = max(
                _ceil_16(self.__allocation_end % cache_tensor_size), 16
            )

            if cache_tensor_allocation_end + num_bytes > cache_tensor_size:
                cache_tensor_index += 1
                cache_tensor_allocation_end = 16
            if (
                cache_tensor_index * cache_tensor_size
                + cache_tensor_allocation_end
                + num_bytes
                > total_cache_bytes
            ):
                cache_tensor_index = 0
                cache_tensor_allocation_end = 16

            self.__allocation_end = (
                cache_tensor_index * cache_tensor_size
                + cache_tensor_allocation_end
            )
            self.__layer_allocator.ensure_allocation(cache_tensor_index)
            cache_tensor = self.__layer_allocator.cache_tensors[
                cache_tensor_index
            ]
            allocated_tensor = cache_tensor[
                cache_tensor_allocation_end : cache_tensor_allocation_end
                + num_bytes
            ]
            self.__allocation_end += num_bytes
            self.__layer_allocator.allocation_end = self.__allocation_end
        else:
            cache_tensor_index = self.__allocation_start // cache_tensor_size
            cache_tensor_allocation_start = (
                self.__allocation_start % cache_tensor_size
            )

            # "< 16" not "< 0": first 16 bytes of every cache tensor are
            # reserved so no view lands at storage_offset 0 (see above)
            if cache_tensor_allocation_start - num_bytes < 16:
                cache_tensor_index -= 1
                cache_tensor_allocation_start = cache_tensor_size
            if cache_tensor_index < 0:
                cache_tensor_index = (
                    len(self.__layer_allocator.cache_tensors) - 1
                )
                cache_tensor_allocation_start = cache_tensor_size

            new_allocation_start = _floor_16(
                cache_tensor_allocation_start - num_bytes
            )
            self.__layer_allocator.ensure_allocation(cache_tensor_index)
            cache_tensor = self.__layer_allocator.cache_tensors[
                cache_tensor_index
            ]
            allocated_tensor = cache_tensor[
                new_allocation_start : new_allocation_start + num_bytes
            ]
            self.__allocation_start = (
                cache_tensor_index * cache_tensor_size + new_allocation_start
            )
            self.__layer_allocator.allocation_start = self.__allocation_start

        return allocated_tensor.view(dtype=source_tensor.dtype).view(
            size=source_tensor.shape
        )

    def deallocate(self, deallocate_forward):
        if deallocate_forward:
            self.__layer_allocator.allocation_start = self.__allocation_end
        else:
            self.__layer_allocator.allocation_end = self.__allocation_start


class StaticLayerAllocator:
    def __init__(self, device: torch.device):
        self.device = device
        self.__is_pinned = device.type == "cpu"

        self.__max_tensor_bytes = 0
        self.cache_tensors: list[Optional[torch.Tensor]] = []
        self.cache_tensor_size = 0

        self.allocation_start = 0
        self.allocation_end = 0

        self.__tensor_allocators: list[
            Optional[StaticLayerTensorAllocator]
        ] = []

    def allocate_cache(self, layers: list[nn.Module], target_bytes: int):
        if any(x is not None for x in self.cache_tensors):
            return

        self.__max_tensor_bytes = 0
        for layer in layers:
            layer_tensor_bytes = [
                get_offload_tensor_bytes(x) for x in layer.modules()
            ]
            self.__max_tensor_bytes = max(
                self.__max_tensor_bytes, *layer_tensor_bytes
            )

        cache_bytes = target_bytes
        if self.__max_tensor_bytes == 0 or cache_bytes == 0:
            return
        num_cache_tensors = min(
            math.ceil(int(cache_bytes * 0.10) / self.__max_tensor_bytes),
            math.ceil(cache_bytes / (self.__max_tensor_bytes * 2)),
            10,
        )
        # + max_tensor_bytes so even the largest tensors fit in the remainder;
        # + 4kb for alignment overhead
        self.cache_tensor_size = (
            math.ceil(cache_bytes / num_cache_tensors)
            + self.__max_tensor_bytes
            + 4096
        )

        self.__tensor_allocators = [None] * len(layers)
        self.cache_tensors = [None] * num_cache_tensors
        self.allocation_start = 0
        self.allocation_end = 0

    def ensure_allocation(self, cache_tensor_index: int):
        if self.cache_tensors[cache_tensor_index] is None:
            torch_gc()

            self.cache_tensors[cache_tensor_index] = torch.zeros(
                (self.cache_tensor_size,), dtype=torch.int8, device=self.device
            )

            if self.__is_pinned:
                pin_tensor_(self.cache_tensors[cache_tensor_index])

    def deallocate_cache(self):
        for cache_tensor in self.cache_tensors:
            if cache_tensor is not None and self.__is_pinned:
                try:
                    unpin_tensor_(cache_tensor)
                except Exception:
                    pass

        self.cache_tensors = [None] * len(self.cache_tensors)
        self.__tensor_allocators = [None] * len(self.__tensor_allocators)

    def get_allocator(
        self, layer_index: int, allocate_forward: bool
    ) -> StaticLayerTensorAllocator:
        allocator = StaticLayerTensorAllocator(
            self, allocate_forward, layer_index
        )
        self.__tensor_allocators[layer_index] = allocator
        return allocator

    def deallocate_layer(self, layer_index: int, deallocate_forward: bool):
        if self.__tensor_allocators[layer_index] is not None:
            self.__tensor_allocators[layer_index].deallocate(deallocate_forward)
            self.__tensor_allocators[layer_index] = None


class StaticActivationAllocator:
    def __init__(self, device: torch.device):
        self.__device = device
        self.__is_pinned = device.type == "cpu"

        self.__cache_tensors: list[torch.Tensor] = []
        self.__current_cache_tensor = 0
        self.__current_cache_tensor_offset = 0
        self.__allocated_bytes = 0
        self.__max_allocated_bytes = 0

    def reserve_cache(self, tensors: list[torch.Tensor]):
        num_bytes = sum(
            tensor.element_size() * tensor.numel() for tensor in tensors
        ) + len(tensors) * 16
        if num_bytes == 0:
            return
        if len(self.__cache_tensors) == 0:
            num_bytes = max(num_bytes, self.__max_allocated_bytes)

        cache_found = False
        while self.__current_cache_tensor < len(self.__cache_tensors):
            if (
                self.__cache_tensors[self.__current_cache_tensor].shape[0]
                - self.__current_cache_tensor_offset
                >= num_bytes
            ):
                cache_found = True
                break
            self.__current_cache_tensor += 1
            self.__current_cache_tensor_offset = 0

        if not cache_found:
            torch_gc()
            cache_tensor = torch.zeros(
                (num_bytes,), dtype=torch.int8, device=self.__device
            )
            if self.__is_pinned:
                pin_tensor_(cache_tensor)
            self.__cache_tensors.append(cache_tensor)
            self.__allocated_bytes += num_bytes

        self.__max_allocated_bytes = max(
            self.__max_allocated_bytes, self.__allocated_bytes
        )

    def allocate_like(self, source_tensor: torch.Tensor) -> torch.Tensor:
        num_bytes = source_tensor.element_size() * source_tensor.numel()
        cache_tensor = self.__cache_tensors[self.__current_cache_tensor]
        allocated_tensor = cache_tensor[
            self.__current_cache_tensor_offset : self.__current_cache_tensor_offset
            + num_bytes
        ]
        self.__current_cache_tensor_offset += _ceil_16(num_bytes)
        return allocated_tensor.view(dtype=source_tensor.dtype).view(
            size=source_tensor.shape
        )

    def deallocate(self):
        if len(self.__cache_tensors) > 1:
            if self.__is_pinned:
                for cache_tensor in self.__cache_tensors:
                    try:
                        unpin_tensor_(cache_tensor)
                    except Exception:
                        pass
            self.__cache_tensors = []
            torch_gc()
            num_bytes = self.__allocated_bytes + 4096
            cache_tensor = torch.zeros(
                (num_bytes,), dtype=torch.int8, device=self.__device
            )
            if self.__is_pinned:
                pin_tensor_(cache_tensor)
            self.__cache_tensors = [cache_tensor]

        self.__current_cache_tensor = 0
        self.__current_cache_tensor_offset = 0
        self.__allocated_bytes = sum(
            cache_tensor.shape[0] for cache_tensor in self.__cache_tensors
        )

    def deallocate_cache(self):
        if self.__is_pinned:
            for cache_tensor in self.__cache_tensors:
                try:
                    unpin_tensor_(cache_tensor)
                except Exception:
                    pass
        self.__cache_tensors = []


# ---------------------------------------------------------------------------
# stream/event sync, ported 1:1
# ---------------------------------------------------------------------------

class SyncEvent:
    def __init__(self, torch_event=None, log_msg: Optional[str] = None):
        self.__torch_event = torch_event
        self.__log_msg = log_msg

    def record(self):
        if self.__torch_event is not None:
            self.__torch_event.record()

    def wait(self, stream):
        if self.__torch_event is not None and stream is not None:
            stream.wait_event(self.__torch_event)

    def synchronize(self):
        if self.__torch_event is not None and not self.__torch_event.query():
            self.__torch_event.synchronize()

    def __repr__(self) -> str:
        if self.__torch_event is None:
            return "event(None)"
        return f"event({self.__log_msg}, done={self.__torch_event.query()})"


# ---------------------------------------------------------------------------
# offload strategy (which blocks live where), ported 1:1
# ---------------------------------------------------------------------------

class LayerOffloadStrategy:
    def __init__(self, layers: list[nn.Module], layer_offload_fraction: float):
        layer_bytes = [
            sum(get_offload_tensor_bytes(x) for x in layer.modules())
            for layer in layers
        ]
        total_bytes = sum(layer_bytes)
        self.total_bytes = total_bytes
        target_loaded_bytes = int(total_bytes * (1.0 - layer_offload_fraction))

        self.initial_loaded_layers = self.__get_layers_below(
            layer_bytes, 0, target_loaded_bytes, is_forward=True, is_cyclic=False
        )

        # fwd->bwd: after the last block the backward starts immediately, do
        # not offload the tail; fwd->fwd (inference loops): prefetch from the
        # front cyclically; bwd: mirrored.
        self.forward_backward_loaded_layers = [
            self.__get_layers_below(
                layer_bytes, i, target_loaded_bytes, True, False
            )
            for i in range(len(layers))
        ]
        self.forward_forward_loaded_layers = [
            self.__get_layers_below(
                layer_bytes, i, target_loaded_bytes, True, True
            )
            for i in range(len(layers))
        ]
        self.backward_forward_loaded_layers = [
            self.__get_layers_below(
                layer_bytes, i, target_loaded_bytes, False, False
            )
            for i in range(len(layers))
        ]

        all_loaded = (
            self.forward_backward_loaded_layers
            + self.forward_forward_loaded_layers
            + self.backward_forward_loaded_layers
        )
        self.max_loaded_bytes = max(
            sum(layer_bytes[i] for i in loaded) for loaded in all_loaded
        )
        min_loaded_bytes = min(
            sum(layer_bytes[i] for i in loaded) for loaded in all_loaded
        )
        self.max_offloaded_bytes = total_bytes - min_loaded_bytes + max(
            layer_bytes
        ) if total_bytes else 0

    @staticmethod
    def __get_layers_below(
        layer_bytes: list[int],
        start_layer: int,
        max_bytes: int,
        is_forward: bool,
        is_cyclic: bool,
    ) -> list[int]:
        accumulator = 0
        layers = []
        if is_forward and is_cyclic:
            for i in range(start_layer, len(layer_bytes)):
                accumulator += layer_bytes[i]
                if accumulator > max_bytes and len(layers) >= 2:
                    break
                layers.append(i)
            for i in range(start_layer):
                accumulator += layer_bytes[i]
                if accumulator > max_bytes and len(layers) >= 2:
                    break
                layers.append(i)
        elif is_forward:
            for i in range(start_layer, len(layer_bytes)):
                accumulator += layer_bytes[i]
                if accumulator > max_bytes and len(layers) >= 2:
                    break
                layers.append(i)
            for i in range(start_layer - 1, -1, -1):
                accumulator += layer_bytes[i]
                if accumulator > max_bytes and len(layers) >= 2:
                    break
                layers.append(i)
        else:
            for i in range(start_layer, -1, -1):
                accumulator += layer_bytes[i]
                if accumulator > max_bytes and len(layers) >= 2:
                    break
                layers.append(i)
            for i in range(start_layer + 1, len(layer_bytes)):
                accumulator += layer_bytes[i]
                if accumulator > max_bytes and len(layers) >= 2:
                    break
                layers.append(i)
        return sorted(layers)

    def get_layers_to_offload(
        self,
        layer_index: int,
        is_forward: bool,
        is_next_forward: bool,
        loaded_layers: list[int],
    ) -> list[int]:
        if is_forward and is_next_forward:
            layers = sorted(
                i
                for i in loaded_layers
                if i not in self.forward_forward_loaded_layers[layer_index]
            )
        elif is_forward:
            layers = sorted(
                i
                for i in loaded_layers
                if i not in self.forward_backward_loaded_layers[layer_index]
            )
        else:
            layers = sorted(
                (
                    i
                    for i in loaded_layers
                    if i not in self.backward_forward_loaded_layers[layer_index]
                ),
                reverse=True,
            )

        if is_forward:
            return [x for x in layers if x >= layer_index] + [
                x for x in layers if x < layer_index
            ]
        return [x for x in layers if x < layer_index] + [
            x for x in layers if x >= layer_index
        ]

    def get_layers_to_load(
        self,
        layer_index: int,
        is_forward: bool,
        is_next_forward: bool,
        loaded_layers: list[int],
    ) -> list[int]:
        if is_forward and is_next_forward:
            layers = sorted(
                i
                for i in self.forward_forward_loaded_layers[layer_index]
                if i not in loaded_layers
            )
        elif is_forward:
            layers = sorted(
                i
                for i in self.forward_backward_loaded_layers[layer_index]
                if i not in loaded_layers
            )
        else:
            layers = sorted(
                (
                    i
                    for i in self.backward_forward_loaded_layers[layer_index]
                    if i not in loaded_layers
                ),
                reverse=True,
            )

        if is_forward:
            return [x for x in layers if x >= layer_index] + [
                x for x in layers if x < layer_index
            ]
        return [x for x in layers if x < layer_index] + [
            x for x in layers if x >= layer_index
        ]


# ---------------------------------------------------------------------------
# the conductor
# ---------------------------------------------------------------------------

class LayerOffloadConductor:
    def __init__(
        self,
        module: nn.Module,
        train_device: torch.device,
        temp_device: torch.device = torch.device("cpu"),
        offload_fraction: float = 1.0,
        activation_offloading: bool = False,
        async_transfer: bool = True,
    ):
        self.__module = module
        self.__layers: list[nn.Module] = []
        self.__layer_device_map: list[Optional[torch.device]] = []
        self.__layer_offload_fraction = offload_fraction

        self.__layer_activations_included_offload_param_indices_map: list[
            list[int]
        ] = []

        self.__train_device = train_device
        self.__temp_device = temp_device

        self.__offload_activations = activation_offloading
        self.__offload_layers = offload_fraction > 0
        self.__async_transfer = async_transfer and train_device.type == "cuda"

        if self.__async_transfer:
            self.__train_stream = torch.cuda.default_stream(self.__train_device)
            self.__layer_transfer_stream = torch.cuda.Stream(self.__train_device)
            self.__activations_transfer_stream = torch.cuda.Stream(
                self.__train_device
            )
        else:
            self.__train_stream = None
            self.__layer_transfer_stream = None
            self.__activations_transfer_stream = None

        self.__train_device_layer_allocator = StaticLayerAllocator(
            self.__train_device
        )
        self.__temp_device_layer_allocator = StaticLayerAllocator(
            self.__temp_device
        )
        self.__temp_device_activations_allocator = StaticActivationAllocator(
            self.__temp_device
        )

        self.__layer_train_event_map: list[SyncEvent] = []
        self.__layer_transfer_event_map: list[SyncEvent] = []

        self.__activations_map: dict[int, Any] = {}
        self.__call_index_layer_index_map: dict[int, int] = {}
        self.__activations_transfer_event_map: dict[int, SyncEvent] = {}

        self.__offload_strategy: Optional[LayerOffloadStrategy] = None
        # flipped off in materialize() when nothing is streamable (all block
        # weights trainable): conductor degrades to pure checkpointing
        self.__streaming_enabled = True
        self.__is_forward_pass = False
        self.__keep_graph = False

        self.__is_active = False

        # Execution-order discovery. Attach-time block-list order can differ
        # from real execution order (flux3 interleaves content/txt/single per
        # depth; the ring windows assume execution order). Until one full
        # pass has been observed, the conductor does synchronous per-layer
        # bouncing (correct, not fast), records the call order, and rebuilds
        # the strategy/windows at the start of the next pass.
        self.__order_known = False
        self.__discovery_complete = False
        self.__observed_order: list[nn.Module] = []
        self.__observed_ids: set[int] = set()
        self.__index_of: dict[int, int] = {}

    def offload_activated(self) -> bool:
        return self.__offload_activations or self.__offload_layers

    @property
    def train_device(self) -> torch.device:
        return self.__train_device

    @property
    def is_active(self) -> bool:
        return self.__is_active

    def release(self):
        """Final teardown: unpin all static cache buffers before dropping the
        conductor, otherwise cudaHostRegister'd pages stay reserved."""
        self.__wait_all_layer_transfers()
        self.__wait_all_activation_transfers()

        self.__train_device_layer_allocator.deallocate_cache()
        self.__temp_device_layer_allocator.deallocate_cache()
        self.__temp_device_activations_allocator.deallocate_cache()

        self.__is_active = False

    def get_stats(self) -> dict:
        """Byte stats for user-facing logs: what the ring will cost on GPU
        and pinned CPU. fraction=0 means 'offload nothing' — everything stays
        resident and the conductor only adds streaming/checkpoint overhead."""
        strategy = self.__offload_strategy
        if strategy is None:
            return {}
        return {
            "model_bytes": strategy.total_bytes,
            "gpu_ring_bytes": strategy.max_loaded_bytes,
            "pinned_cpu_bytes": strategy.max_offloaded_bytes,
            "offload_fraction": self.__layer_offload_fraction,
            "num_layers": len(self.__layers),
        }

    def evict(self):
        if not self.__layers:
            return
        torch_gc()

        self.__wait_all_layer_transfers()
        self.__wait_all_activation_transfers()

        # deallocate the caches first so the gc can reclaim them
        self.__train_device_layer_allocator.deallocate_cache()
        self.__temp_device_layer_allocator.deallocate_cache()
        self.__temp_device_activations_allocator.deallocate_cache()

        self.__module_to_device_except_layers(self.__temp_device)
        for layer_index, layer in enumerate(self.__layers):
            self.__layers[layer_index].to(self.__temp_device)
            for module in layer.modules():
                offload_tensors(module, self.__temp_device, allocator=clone_tensor_allocator)
            self.__layer_device_map[layer_index] = None

        self.__is_active = False
        torch_gc()

    def materialize(self):
        """Idempotent: an active conductor is a no-op (the trainer keeps it
        active across steps; samplers may call it before every sample)."""
        if self.__is_active or not self.__layers:
            return

        torch_gc()

        self.__wait_all_layer_transfers()
        self.__wait_all_activation_transfers()

        self.__offload_strategy = LayerOffloadStrategy(
            self.__layers, self.__layer_offload_fraction
        )
        self.__streaming_enabled = self.__offload_strategy.total_bytes > 0
        if not self.__streaming_enabled:
            # No offloadable (frozen) tensors at all — e.g. every block weight
            # is trainable. Streaming degenerates: keep the checkpointing
            # wrappers but leave everything resident on the train device.
            self.__module_to_device_except_layers(self.__train_device)
            with torch.no_grad():
                for layer_index, layer in enumerate(self.__layers):
                    layer.to(self.__train_device)
                    self.__layer_device_map[layer_index] = self.__train_device
            self.__is_active = True
            return

        self.__train_device_layer_allocator.allocate_cache(
            self.__layers, self.__offload_strategy.max_loaded_bytes
        )
        self.__temp_device_layer_allocator.allocate_cache(
            self.__layers, self.__offload_strategy.max_offloaded_bytes
        )
        self.__module_to_device_except_layers(self.__train_device)

        with torch.no_grad():
            for layer_index, layer in enumerate(self.__layers):
                if self.__layer_device_map[layer_index] is None:
                    layer.to(self.__train_device)

                    if layer_index in self.__offload_strategy.initial_loaded_layers:
                        allocator = self.__train_device_layer_allocator.get_allocator(
                            layer_index, allocate_forward=True
                        )
                        for module in layer.modules():
                            offload_tensors(
                                module,
                                self.__train_device,
                                allocator=allocator.allocate_like,
                            )
                        self.__layer_device_map[layer_index] = self.__train_device
                    else:
                        allocator = self.__temp_device_layer_allocator.get_allocator(
                            layer_index, allocate_forward=True
                        )
                        for module in layer.modules():
                            offload_tensors(
                                module,
                                self.__temp_device,
                                allocator=allocator.allocate_like,
                            )
                        self.__layer_device_map[layer_index] = self.__temp_device

                    if self.__async_transfer:
                        event = SyncEvent(
                            self.__train_stream.record_event(),
                            f"train on {self.__train_device}",
                        )
                        self.__layer_train_event_map[layer_index] = event

        self.__is_active = True
        torch_gc()

    def add_layer(self, layer: nn.Module, included_offload_param_indices: Optional[list[int]] = None):
        if included_offload_param_indices is None:
            included_offload_param_indices = []

        self.__layers.append(layer)
        self.__layer_device_map.append(None)
        self.__layer_train_event_map.append(SyncEvent())
        self.__layer_transfer_event_map.append(SyncEvent())
        self.__layer_activations_included_offload_param_indices_map.append(
            included_offload_param_indices
        )
        self.__index_of[id(layer)] = len(self.__layers) - 1

    def resolve_index(self, layer: nn.Module) -> int:
        """Current conductor index of a block object (indices change when the
        learned execution order reorders layers)."""
        return self.__index_of[id(layer)]

    # -- execution-order discovery -----------------------------------------

    def __note_new_call(self, keep_graph: bool):
        if self.__discovery_complete and not self.__order_known:
            self.__rebuild_windows()
        if not self.__order_known or not self.__streaming_enabled:
            return
        if self.__async_transfer:
            self.__layer_transfer_stream.wait_stream(self.__train_stream)
        self.__wait_all_layer_transfers()
        self.__clear_activations()
        self.__is_forward_pass = True
        self.__keep_graph = keep_graph

    def __note_execution(self, layer_index: int):
        layer = self.__layers[layer_index]
        if id(layer) in self.__observed_ids:
            return
        self.__observed_ids.add(id(layer))
        self.__observed_order.append(layer)
        if len(self.__observed_order) >= len(self.__layers):
            self.__discovery_complete = True

    def __naive_stage(self, layer_index: int):
        """Discovery-phase staging: synchronous move, plain tensors (no ring)."""
        cur = self.__layer_device_map[layer_index]
        if cur is not None and device_equals(cur, self.__train_device):
            return
        with torch.no_grad():
            layer = self.__layers[layer_index]
            for module in layer.modules():
                # allocator=None: plain synchronous .to() move (clone_tensor_allocator would clone on the source device)
                offload_tensors(module, self.__train_device, non_blocking=False)
            self.__layer_device_map[layer_index] = self.__train_device

    def __naive_release(self, layer_index: int):
        cur = self.__layer_device_map[layer_index]
        if cur is None or not device_equals(cur, self.__train_device):
            return
        if not self.__offload_layers:
            return
        with torch.no_grad():
            layer = self.__layers[layer_index]
            for module in layer.modules():
                offload_tensors(module, self.__temp_device, non_blocking=False)
            self.__layer_device_map[layer_index] = self.__temp_device

    def __rebuild_windows(self):
        """Re-order layers to the observed execution order and rebuild the
        offload strategy + ring windows. No-op if the order already matches."""
        old = self.__layers
        if [id(l) for l in self.__observed_order] == [id(l) for l in old]:
            self.__order_known = True
            self.__observed_order = []
            self.__observed_ids.clear()
            return

        new_layers = list(self.__observed_order)

        self.__wait_all_layer_transfers()
        self.__train_device_layer_allocator.deallocate_cache()
        self.__temp_device_layer_allocator.deallocate_cache()
        self.__temp_device_activations_allocator.deallocate_cache()
        self.__train_device_layer_allocator = StaticLayerAllocator(
            self.__train_device
        )
        self.__temp_device_layer_allocator = StaticLayerAllocator(
            self.__temp_device
        )
        self.__temp_device_activations_allocator = StaticActivationAllocator(
            self.__temp_device
        )

        # park everything on CPU; materialize() below re-places layers
        # through the fresh windows from a clean state
        self.__module_to_device_except_layers(self.__temp_device)
        with torch.no_grad():
            for layer in new_layers:
                layer.to(self.__temp_device)

        self.__layers = new_layers
        self.__layer_device_map = [None] * len(new_layers)
        self.__layer_train_event_map = [SyncEvent() for _ in new_layers]
        self.__layer_transfer_event_map = [SyncEvent() for _ in new_layers]
        self.__layer_activations_included_offload_param_indices_map = [
            [] for _ in new_layers
        ]
        self.__index_of = {id(l): i for i, l in enumerate(new_layers)}
        self.__observed_order = []
        self.__observed_ids.clear()
        self.__discovery_complete = False
        self.__order_known = True
        self.__is_active = False
        torch_gc()
        self.materialize()

    def start_forward(self, keep_graph: bool):
        if not self.__is_active or not self.__streaming_enabled:
            return

        if self.__async_transfer:
            self.__layer_transfer_stream.wait_stream(self.__train_stream)
        self.__wait_all_layer_transfers()
        self.__clear_activations()

        self.__is_forward_pass = True
        self.__keep_graph = keep_graph

    def before_layer(
        self,
        layer_index: int,
        call_index: int,
        activations: Any,
        keep_graph: bool = False,
    ) -> Any:
        if not self.__is_active or not self.__streaming_enabled:
            return activations

        if call_index not in self.__call_index_layer_index_map:
            self.__note_new_call(keep_graph)

        if not self.__order_known:
            # discovery pass: record execution order, synchronous bounce
            self.__note_execution(layer_index)
            if self.__offload_layers:
                self.__naive_stage(layer_index)
            return activations

        self.__call_index_layer_index_map[call_index] = layer_index

        if torch.is_grad_enabled() and self.__is_forward_pass:
            # Offloading requires the use_reentrant=True checkpointing variant:
            # gradients are only enabled during the recompute (back pass).
            self.__is_forward_pass = False

        if self.__offload_activations and not self.__is_forward_pass:
            self.__wait_activations_transfer(call_index)

            tensor_indices = self.__layer_activations_included_offload_param_indices_map[
                layer_index
            ]

            if call_index in self.__activations_map:
                replace_tensors_(
                    activations, self.__activations_map.pop(call_index), tensor_indices
                )

            if not tensors_match_device(activations, self.__train_device, tensor_indices):
                self.__schedule_activations_to_device(
                    activations, self.__train_device, call_index, wait_train_stream=False
                )
                self.__wait_activations_transfer(call_index)

            if call_index - 1 in self.__activations_map:
                self.__schedule_activations_to_device(
                    self.__activations_map[call_index - 1],
                    self.__train_device,
                    call_index - 1,
                    wait_train_stream=False,
                )

        if self.__offload_layers:
            self.__wait_layer_transfer(layer_index)

            for i in self.__offload_strategy.get_layers_to_offload(
                layer_index=layer_index,
                is_forward=self.__is_forward_pass,
                is_next_forward=not self.__keep_graph,
                loaded_layers=self.__get_loaded_layers(),
            ):
                self.__schedule_layer_to(i, self.__temp_device, is_forward=self.__is_forward_pass)

            for i in self.__offload_strategy.get_layers_to_load(
                layer_index=layer_index,
                is_forward=self.__is_forward_pass,
                is_next_forward=not self.__keep_graph,
                loaded_layers=self.__get_loaded_layers(),
            ):
                self.__schedule_layer_to(i, self.__train_device, is_forward=self.__is_forward_pass)

            # The strategy's wait-ahead assumes weights were pre-staged by a
            # previous pass (training recompute). On inference-only passes
            # (sampling) and on the very first call, the current layer's H2D
            # copy may have just been scheduled above on the transfer stream —
            # the compute stream must not race it.
            self.__wait_layer_transfer(layer_index)

        return activations

    def after_layer(self, layer_index: int, call_index: int, activations: Any):
        if not self.__streaming_enabled:
            return
        if not self.__is_active:
            return

        if not self.__order_known:
            self.__naive_release(layer_index)
            return

        if self.__async_transfer:
            tensors_record_stream(self.__train_stream, activations)

        if self.__offload_activations and self.__keep_graph and self.__is_forward_pass:
            self.__activations_map[call_index] = activations
            self.__schedule_activations_to_device(
                activations, self.__temp_device, call_index, wait_train_stream=True
            )

        if self.__async_transfer:
            event = SyncEvent(
                self.__train_stream.record_event(), f"train on {self.__train_device}"
            )
            self.__layer_train_event_map[layer_index] = event

    # -- internals ----------------------------------------------------------

    def __get_loaded_layers(self) -> list[int]:
        return [
            i
            for i in range(len(self.__layers))
            if device_equals(self.__layer_device_map[i], self.__train_device)
        ]

    def __module_to_device_except_layers(self, device: torch.device):
        sub_module_parameters = set(
            sum([list(x.parameters()) for x in self.__layers], [])
        )
        sub_module_buffers = set(
            sum([list(x.buffers()) for x in self.__layers], [])
        )

        def convert(t):
            if t in sub_module_parameters or t in sub_module_buffers or t.is_meta:
                return t
            return t.to(device=device)

        self.__module._apply(convert)

    def __clear_activations(self):
        self.__activations_map.clear()
        self.__call_index_layer_index_map.clear()
        self.__activations_transfer_event_map.clear()
        self.__temp_device_activations_allocator.deallocate()

    def __wait_all_layer_transfers(self):
        for layer_index in range(len(self.__layers)):
            self.__wait_layer_transfer(layer_index)

    def __wait_all_activation_transfers(self):
        for call_index in list(self.__activations_transfer_event_map.keys()):
            self.__wait_activations_transfer(call_index)

    def __wait_layer_train(self, layer_index: int):
        self.__layer_train_event_map[layer_index].wait(self.__layer_transfer_stream)
        self.__layer_train_event_map[layer_index] = SyncEvent()

    def __wait_layer_transfer(self, layer_index: int):
        if self.__async_transfer:
            self.__layer_transfer_event_map[layer_index].wait(self.__train_stream)
            self.__layer_transfer_event_map[layer_index] = SyncEvent()

    def __wait_activations_transfer(self, call_index: int):
        event = self.__activations_transfer_event_map.pop(call_index, None)
        if event is not None:
            event.wait(self.__train_stream)

    def __schedule_layer_to(self, layer_index: int, device: torch.device, is_forward: bool):
        current_device = self.__layer_device_map[layer_index]
        if device_equals(device, current_device):
            return

        layer_deallocator = (
            self.__temp_device_layer_allocator
            if device_equals(device, self.__train_device)
            else self.__train_device_layer_allocator
        )
        layer_allocator = (
            self.__train_device_layer_allocator
            if device_equals(device, self.__train_device)
            else self.__temp_device_layer_allocator
        )
        allocator = layer_allocator.get_allocator(layer_index, is_forward)
        allocator_fn = allocator.allocate_like

        if not is_forward and device_equals(device, self.__temp_device):
            layer = self.__layers[layer_index]
            for module in layer.modules():
                for parameter in module.parameters():
                    if parameter.grad is not None:
                        # single-device ai-toolkit has no fused back-pass /
                        # async grad reduce for offloaded params: a trainable
                        # weight that still holds a grad must not be shipped
                        # to CPU (LoRA bases are frozen, so this only fires
                        # on unsupported full-finetune setups)
                        raise RuntimeError(
                            "Gradients are still active while attempting to "
                            "offload a layer — conductor offloading supports "
                            "frozen bases only (LoRA on quantized/frozen "
                            "checkpoints)"
                        )

        with create_stream_context(self.__layer_transfer_stream):
            with torch.no_grad():
                self.__wait_layer_train(layer_index)
                layer = self.__layers[layer_index]
                for module in layer.modules():
                    offload_tensors(
                        module,
                        device,
                        non_blocking=self.__async_transfer,
                        allocator=allocator_fn,
                    )

                layer_deallocator.deallocate_layer(
                    layer_index, deallocate_forward=is_forward
                )

                if self.__async_transfer:
                    event = SyncEvent(
                        self.__layer_transfer_stream.record_event(),
                        f"transfer to {device}",
                    )
                    self.__layer_transfer_event_map[layer_index] = event

                self.__layer_device_map[layer_index] = device

    def __schedule_activations_to_device(
        self,
        activations: Any,
        device: torch.device,
        call_index: int,
        wait_train_stream: bool,
    ):
        layer_index = self.__call_index_layer_index_map[call_index]

        activations_allocator = (
            self.__temp_device_activations_allocator
            if device_equals(device, self.__temp_device)
            else None
        )
        allocator_fn = (
            activations_allocator.allocate_like
            if activations_allocator is not None
            else None
        )

        event = None
        if wait_train_stream and self.__async_transfer:
            event = SyncEvent(
                self.__train_stream.record_event(),
                f"train before activations transfer {call_index}",
            )

        with create_stream_context(self.__activations_transfer_stream):
            tensor_indices = self.__layer_activations_included_offload_param_indices_map[
                layer_index
            ]

            if event is not None:
                event.wait(self.__activations_transfer_stream)

            tensors = get_tensor_data(activations, tensor_indices)
            if activations_allocator is not None:
                activations_allocator.reserve_cache(tensors)
            tensors_to_device_(
                activations,
                device,
                tensor_indices,
                non_blocking=self.__async_transfer,
                allocator=allocator_fn,
            )

            if self.__async_transfer:
                tensors_record_stream(self.__activations_transfer_stream, tensors)
                self.__activations_transfer_event_map[call_index] = SyncEvent(
                    self.__activations_transfer_stream.record_event(),
                    f"transfer to {device}",
                )

            del tensors


# ---------------------------------------------------------------------------
# per-block checkpoint wrapper (ported from OneTrainer checkpointing_util,
# single-device variant) + attach/detach API
# ---------------------------------------------------------------------------

_current_call_index = 0


def _generate_call_index() -> int:
    global _current_call_index
    _current_call_index += 1
    return _current_call_index


def _kwargs_to_args(fun: Callable, args: tuple, kwargs: dict) -> tuple:
    if not kwargs:
        return args
    import inspect

    signature = dict(inspect.signature(fun).parameters)
    parameters = []
    for i, (key, value) in enumerate(signature.items()):
        if i < len(args):
            parameters.append(args[i])
        elif key in kwargs:
            parameters.append(kwargs[key])
        elif value.default is not value.empty:
            parameters.append(value.default)
    return tuple(parameters)


def _has_grad_fn(data) -> bool:
    if isinstance(data, torch.Tensor):
        return data.grad_fn is not None
    if isinstance(data, (list, tuple)):
        return any(_has_grad_fn(x) for x in data)
    if isinstance(data, dict):
        return any(_has_grad_fn(x) for x in data.values())
    return False


def _add_dummy_grad_fn_(data):
    if isinstance(data, torch.Tensor):
        if data.grad_fn is not None:
            return data
        grad_tensor = torch.zeros(
            size=(0, *data.shape[1:]),
            requires_grad=True,
            device=data.device,
            dtype=data.dtype,
        )
        return torch.cat([data, grad_tensor], dim=0)
    if isinstance(data, list):
        for i, elem in enumerate(data):
            if isinstance(elem, torch.Tensor):
                if elem.grad_fn is not None:
                    return data
                grad_tensor = torch.zeros(
                    size=(0, *elem.shape[1:]),
                    requires_grad=True,
                    device=elem.device,
                    dtype=elem.dtype,
                )
                data[i] = torch.cat([elem, grad_tensor], dim=0)
                return data
            else:
                data[i] = _add_dummy_grad_fn_(elem)
    if isinstance(data, tuple):
        for i, elem in enumerate(data):
            if isinstance(elem, torch.Tensor):
                if elem.grad_fn is not None:
                    return data
                grad_tensor = torch.zeros(
                    size=(0, *elem.shape[1:]),
                    requires_grad=True,
                    device=elem.device,
                    dtype=elem.dtype,
                )
                as_list = list(data)
                as_list[i] = torch.cat([elem, grad_tensor], dim=0)
                return tuple(as_list)
            else:
                as_list = list(data)
                as_list[i] = _add_dummy_grad_fn_(elem)
                data = tuple(as_list)
    return data


class OffloadCheckpointLayer:
    """Wraps one block: drives the conductor (start_forward/before/after) and,
    when grad is enabled, runs the block through use_reentrant=True gradient
    checkpointing — the recompute is what fires the backward-direction layer
    swaps. Replaces the model's own gradient checkpointing."""

    def __init__(
        self,
        block: nn.Module,
        orig_forward: Callable,
        conductor: LayerOffloadConductor,
        layer_index: int,
        checkpointing: bool,
        train_device: torch.device,
    ):
        self.block = block
        self.orig_forward = orig_forward
        self.conductor = conductor
        self.layer_index = layer_index
        self.checkpointing = checkpointing
        # dummy tensor with grad: reentrant checkpointing needs at least one
        # input that requires grad, even for a fully-frozen block (LoRA)
        self.dummy = torch.zeros(
            (1,), device=train_device, requires_grad=True
        )

    def __checkpointing_forward(self, dummy: torch.Tensor, call_id: int, *args):
        layer_index = self.conductor.resolve_index(self.block)

        args = self.conductor.before_layer(
            layer_index, call_id, args, keep_graph=True
        )
        output = self.orig_forward(*args)
        self.conductor.after_layer(layer_index, call_id, args)

        # reentrant checkpointing requires an output with grad_fn; a block
        # without trainable parameters (layer filter) would not have one
        if torch.is_grad_enabled() and not _has_grad_fn(output):
            output = _add_dummy_grad_fn_(output)

        return output

    def __call__(self, *args, **kwargs):
        call_id = _generate_call_index()
        args = _kwargs_to_args(self.orig_forward, args, kwargs)

        if torch.is_grad_enabled():
            if not self.checkpointing:
                raise NotImplementedError(
                    "conductor layer offloading requires gradient checkpointing"
                )
            return torch.utils.checkpoint.checkpoint(
                self.__checkpointing_forward,
                self.dummy,
                call_id,
                *args,
                use_reentrant=True,
            )
        else:
            layer_index = self.conductor.resolve_index(self.block)
            args = self.conductor.before_layer(layer_index, call_id, args)
            output = self.orig_forward(*args)
            self.conductor.after_layer(layer_index, call_id, args)
            return output


# block-list names tried (in execution order) when the model does not declare
# get_transformer_block_names()
_DEFAULT_BLOCK_NAMES = [
    "transformer_blocks",
    "single_transformer_blocks",
    "double_blocks",
    "single_blocks",
    "double_stream_blocks",
    "single_stream_blocks",
    "layers",
    "blocks",
]


def attach_layer_offload_conductor(
    model: nn.Module,
    train_device: torch.device,
    offload_fraction: float = 1.0,
    activation_offloading: bool = False,
    async_transfer: bool = True,
    temp_device: torch.device = torch.device("cpu"),
    checkpointing: bool = True,
    block_names: Optional[list[str]] = None,
) -> Optional[LayerOffloadConductor]:
    """Install conductor-based async layer offloading on `model`.

    Replaces MemoryManager-based per-layer bouncing for this module. The
    block lists (in execution order!) come from get_transformer_block_names()
    when available, else from known attribute names. Each block's forward is
    wrapped in place (block object identity preserved for LoRA references).
    The model's own gradient_checkpointing flag is force-disabled: the
    wrappers ARE the checkpointing. Returns the conductor (kept on the model
    as `model._layer_offload_conductor` and as an intercepted `.to`).
    """
    if getattr(model, "_layer_offload_conductor", None) is not None:
        return model._layer_offload_conductor

    train_device = torch.device(train_device)
    if train_device.type != "cuda":
        raise ValueError("conductor offloading requires a cuda train device")

    if block_names is None:
        hook = getattr(model, "get_transformer_block_names", None)
        names = hook() if hook is not None else None
        if not names:
            names = _DEFAULT_BLOCK_NAMES
        block_names = names

    conductor = LayerOffloadConductor(
        module=model,
        train_device=train_device,
        temp_device=torch.device(temp_device),
        offload_fraction=offload_fraction,
        activation_offloading=activation_offloading,
        async_transfer=async_transfer,
    )

    layer_index = 0
    wrapped = []
    for name in block_names:
        # dotted paths allowed (see v2 _mixin get_transformer_block_names)
        module_list = model
        for part in name.split("."):
            module_list = getattr(module_list, part, None)
            if module_list is None:
                break
        if module_list is None or len(module_list) == 0:
            continue
        if not isinstance(module_list, (nn.ModuleList, list)):
            continue
        for block in module_list:
            if getattr(block, "_aitk_conductor_wrapped", False):
                continue
            conductor.add_layer(block)
            orig_forward = block.forward
            block._aitk_conductor_orig_forward = orig_forward
            wrapper = OffloadCheckpointLayer(
                block=block,
                orig_forward=orig_forward,
                conductor=conductor,
                layer_index=layer_index,
                checkpointing=checkpointing,
                train_device=train_device,
            )
            block.forward = wrapper
            block._aitk_conductor_wrapped = True
            wrapped.append(block)
            layer_index += 1

    if layer_index == 0:
        return None

    # the wrappers do their own reentrant checkpointing; the model's built-in
    # GC would double-wrap (and non-reentrant GC breaks the backward swap
    # direction)
    if getattr(model, "gradient_checkpointing", False):
        model.gradient_checkpointing = False
    enable_gc = getattr(model, "disable_gradient_checkpointing", None)
    if callable(enable_gc):
        try:
            enable_gc()
        except Exception:
            pass

    model._layer_offload_conductor = conductor

    # intercept device moves on the whole module: parking/loading routes
    # through evict()/materialize() instead of a raw .to that would clone
    # every ring-cache view
    orig_to = model.to

    def conductor_to(*args, **kwargs):
        target = kwargs.get("device", None)
        for arg in args:
            if isinstance(arg, (torch.device, str)) and not isinstance(
                arg, torch.dtype
            ):
                try:
                    target = torch.device(arg)
                except (TypeError, RuntimeError):
                    pass
            elif isinstance(arg, torch.device):
                target = arg
        if target is not None:
            target = torch.device(target)
            if device_equals(target, train_device):
                conductor.materialize()
                return model
            if target.type == "cpu":
                conductor.evict()
                return model
        return orig_to(*args, **kwargs)

    model._aitk_conductor_orig_to = orig_to
    model.to = conductor_to

    # PITFALL: nn.Module.to() on a PARENT container (a generation pipeline that
    # holds this transformer) never goes through the wrapper above - it walks its
    # children through _apply. A raw move there replaces every tensor the ring
    # caches point at, so the conductor keeps streaming dead memory: samples come
    # out garbage and it usually ends in a hard native crash with no traceback.
    # Guard _apply the same way, inferring the caller's intent from the
    # transform itself (it is just a tensor -> tensor function).
    orig_apply = model._apply

    def conductor_apply(fn, recurse=True, *args, **kwargs):
        # our own placement code routes through _apply too - do not re-enter
        if getattr(conductor, "_aitk_in_placement", False):
            return orig_apply(fn, recurse, *args, **kwargs)
        probe = torch.zeros(1)
        try:
            moved = fn(probe)
        except Exception:
            return orig_apply(fn, recurse, *args, **kwargs)
        if moved.device.type != probe.device.type:
            conductor._aitk_in_placement = True
            try:
                if device_equals(moved.device, train_device):
                    conductor.materialize()
                else:
                    # cpu or any other target: the conductor owns placement
                    conductor.evict()
            finally:
                conductor._aitk_in_placement = False
            return model
        if moved.dtype != probe.dtype:
            # a dtype cast on a quantized model inflates the storage (fp8 ->
            # bf16 = 2x bytes) and the load path picked these dtypes on purpose
            return model
        return orig_apply(fn, recurse, *args, **kwargs)

    model._aitk_conductor_orig_apply = orig_apply
    model._apply = conductor_apply

    conductor.materialize()
    return conductor


def detach_layer_offload_conductor(model: nn.Module):
    conductor = getattr(model, "_layer_offload_conductor", None)
    if conductor is None:
        return
    try:
        conductor.release()
    finally:
        orig_to = getattr(model, "_aitk_conductor_orig_to", None)
        if orig_to is not None:
            model.to = orig_to
            del model._aitk_conductor_orig_to
        orig_apply = getattr(model, "_aitk_conductor_orig_apply", None)
        if orig_apply is not None:
            model._apply = orig_apply
            del model._aitk_conductor_orig_apply
        del model._layer_offload_conductor
