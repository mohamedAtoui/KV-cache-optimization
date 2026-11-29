"""Reference storage codec. Attention deliberately uses unpacked floating-point KV."""

from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class PackedTensor:
    data: torch.Tensor
    scales: torch.Tensor
    width: int
    bits: int
    dtype: torch.dtype

    @classmethod
    def pack(cls, tensor: torch.Tensor, bits: int) -> "PackedTensor":
        if bits not in (4, 8):
            raise ValueError("bits must be 4 or 8")
        if tensor.ndim < 1 or tensor.shape[-1] == 0:
            raise ValueError("expected a nonempty final dimension")
        if not tensor.is_floating_point() or not torch.isfinite(tensor).all():
            raise ValueError("cache must contain finite floating-point values")
        bound = (1 << (bits - 1)) - 1
        values = tensor.float()
        scales = values.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8) / bound
        quantized = (values / scales).round().clamp(-bound, bound).to(torch.int8)
        if bits == 8:
            data = quantized
        else:
            # Offset encoding leaves zero as nibble 8. Pad only the final axis.
            unsigned = (quantized.to(torch.int16) + 8).to(torch.uint8)
            unsigned = F.pad(unsigned, (0, tensor.shape[-1] % 2), value=8)
            data = unsigned[..., ::2] | (unsigned[..., 1::2] << 4)
        return cls(data, scales, tensor.shape[-1], bits, tensor.dtype)

    def unpack(self) -> torch.Tensor:
        if self.bits == 8:
            values = self.data.float()
        else:
            low = (self.data & 15).to(torch.int16) - 8
            high = (self.data >> 4).to(torch.int16) - 8
            values = (
                torch.stack((low, high), dim=-1).flatten(-2)[..., : self.width].float()
            )
        return (values * self.scales).to(self.dtype)

    @property
    def storage_bytes(self) -> int:
        return sum(t.untyped_storage().nbytes() for t in (self.data, self.scales))


@dataclass(frozen=True)
class PackedCache:
    layers: tuple[tuple[PackedTensor, PackedTensor], ...]

    @classmethod
    def pack(cls, legacy_cache, bits: int) -> "PackedCache":
        return cls(
            tuple(
                (PackedTensor.pack(k, bits), PackedTensor.pack(v, bits))
                for k, v in legacy_cache
            )
        )

    def unpack(self) -> tuple[tuple[torch.Tensor, torch.Tensor], ...]:
        return tuple((key.unpack(), value.unpack()) for key, value in self.layers)

    @property
    def storage_bytes(self) -> int:
        return sum(t.storage_bytes for layer in self.layers for t in layer)
