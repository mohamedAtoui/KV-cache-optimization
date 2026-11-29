import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM

from kv_bench.packed_cache import PackedTensor
from kv_bench.packed_benchmark import measure


@pytest.mark.parametrize("bits", [4, 8])
@pytest.mark.parametrize("width", [1, 7, 32])
def test_codec_has_bounded_error_and_owns_packed_storage(bits, width):
    torch.manual_seed(1)
    tensor = torch.randn(2, 4, 3, width)
    packed = PackedTensor.pack(tensor, bits)
    restored = packed.unpack()
    assert restored.shape == tensor.shape
    assert restored.dtype == tensor.dtype
    assert torch.all((restored - tensor).abs() <= packed.scales / 2 + 1e-6)
    assert packed.data.numel() == 2 * 4 * 3 * (width if bits == 8 else (width + 1) // 2)
    assert packed.storage_bytes == packed.data.numel() + packed.scales.numel() * 4
    tensor.fill_(100)
    assert restored.max() < 10  # the codec does not retain the floating source


def test_zero_and_invalid_input():
    assert torch.equal(
        PackedTensor.pack(torch.zeros(2, 8), 4).unpack(), torch.zeros(2, 8)
    )
    with pytest.raises(ValueError):
        PackedTensor.pack(torch.tensor([float("nan")]), 4)
    with pytest.raises(ValueError):
        PackedTensor.pack(torch.ones(2), 3)


def test_tiny_model_really_decodes_with_packed_cache():
    model = LlamaForCausalLM(
        LlamaConfig(
            vocab_size=32,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
        )
    ).eval()
    prompt = torch.tensor([[1, 2, 3]])
    plain = measure(model, prompt, 16, 2)
    packed = measure(model, prompt, 4, 2)
    assert packed["final_cache_storage_bytes"] < plain["final_cache_storage_bytes"]
    assert len(packed["generated_token_ids"]) == 2
    assert len(packed["decode_ms_per_token"]) == 2
    assert packed["cuda_peak_allocated_bytes"] is None
    assert packed["decode_tokens_per_second"] > 0
