"""Actual packed-cache reference decode benchmark; no fused low-bit attention."""

import argparse
import gc
import hashlib
import json
import platform
import subprocess
import time
from pathlib import Path

import torch
import transformers
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    LlamaConfig,
    LlamaForCausalLM,
)

from kv_bench.packed_cache import PackedCache


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def storage_bytes(cache):
    if isinstance(cache, PackedCache):
        return cache.storage_bytes
    return sum(t.untyped_storage().nbytes() for layer in cache for t in layer)


def legacy(cache):
    # Transformers 4.44 Llama returns legacy tuples; DynamicCache supports this conversion.
    return cache.to_legacy_cache() if hasattr(cache, "to_legacy_cache") else cache


@torch.inference_mode()
def measure(model, input_ids, bits, steps):
    """Timing includes unpack, model forward, and re-pack; excludes tokenisation."""
    device = input_ids.device
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
    synchronize(device)
    start = time.perf_counter()
    output = model(input_ids, use_cache=True)
    cache = legacy(output.past_key_values)
    if bits != 16:
        cache = PackedCache.pack(cache, bits)
    token = output.logits[:, -1:].argmax(-1)
    del output
    synchronize(device)
    prefill_ms = (time.perf_counter() - start) * 1000
    prefill_storage = storage_bytes(cache)
    timings, tokens = [], []
    for _ in range(steps):
        synchronize(device)
        start = time.perf_counter()
        past = cache.unpack() if isinstance(cache, PackedCache) else cache
        # Drop the persisted cache before forward; past owns its unpacked buffers.
        del cache
        output = model(token, past_key_values=past, use_cache=True)
        del past
        cache = legacy(output.past_key_values)
        if bits != 16:
            cache = PackedCache.pack(cache, bits)
        token = output.logits[:, -1:].argmax(-1)
        del output
        synchronize(device)
        timings.append((time.perf_counter() - start) * 1000)
        tokens.append(int(token.item()))
    return {
        "bits": bits,
        "prefill_ms": prefill_ms,
        "decode_ms_per_token": timings,
        "decode_tokens_per_second": steps / (sum(timings) / 1000),
        "prefill_cache_storage_bytes": prefill_storage,
        "final_cache_storage_bytes": storage_bytes(cache),
        "cuda_peak_allocated_bytes": (
            torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None
        ),
        "generated_token_ids": tokens,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--tiny", action="store_true", help="offline random-weight Llama"
    )
    parser.add_argument("--models", nargs="+", default=[])
    parser.add_argument("--revision", default="main")
    parser.add_argument("--contexts", nargs="+", type=int, default=[16, 32])
    parser.add_argument("--steps", type=int, default=4)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.tiny == bool(args.models):
        parser.error("choose --tiny or --models")
    if min(*args.contexts, args.steps, args.repeats) < 1:
        parser.error("contexts, steps, and repeats must be positive")
    torch.manual_seed(args.seed)
    torch.set_num_threads(1)
    device = torch.device(args.device)
    dtype = torch.float16 if args.device == "cuda" else torch.float32
    provenance = subprocess.run(
        ["git", "rev-parse", "HEAD"], capture_output=True, text=True
    )
    report = {
        "schema_version": 1,
        "measurement_mode": "packed_reference_decode",
        "limitations": "Full unpack/repack per token; not fused attention. CPU baseline uses FP32.",
        "config": {**vars(args), "output": str(args.output), "dtype": str(dtype)},
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "platform": platform.platform(),
            "device": torch.cuda.get_device_name(device)
            if args.device == "cuda"
            else "cpu",
            "git_revision": provenance.stdout.strip(),
        },
        "source_sha256": {
            name: hashlib.sha256(
                Path(__file__).with_name(name).read_bytes()
            ).hexdigest()
            for name in ("packed_benchmark.py", "packed_cache.py")
        },
        "models": [],
    }
    for name in ["random-tiny-llama"] if args.tiny else args.models:
        if args.tiny:
            config = LlamaConfig(
                vocab_size=64,
                hidden_size=32,
                intermediate_size=64,
                num_hidden_layers=2,
                num_attention_heads=4,
                num_key_value_heads=2,
                max_position_embeddings=max(args.contexts) + args.steps,
            )
            model = LlamaForCausalLM(config)
            ids = [1, 7, 13, 29]
        else:
            model = AutoModelForCausalLM.from_pretrained(
                name,
                revision=args.revision,
                torch_dtype=dtype,
                attn_implementation="eager",
            )
            tokenizer = AutoTokenizer.from_pretrained(name, revision=args.revision)
            ids = tokenizer.encode(
                "A reproducible cache benchmark uses fixed input tokens."
            )
        model = model.to(device=device, dtype=dtype).eval()
        rows = []
        for length in args.contexts:
            if length + args.steps > model.config.max_position_embeddings:
                raise ValueError(
                    "context plus generated tokens exceeds the model's position limit"
                )
            prompt = torch.tensor(
                (ids * (length // len(ids) + 1))[:length], device=device
            )[None]
            digest = hashlib.sha256(prompt.cpu().numpy().tobytes()).hexdigest()
            for bits in (16, 8, 4):
                measure(
                    model, prompt, bits, 1
                )  # one unreported warm-up per configuration
                for repeat in range(args.repeats):
                    rows.append(
                        {
                            "context": length,
                            "repeat": repeat,
                            "input_sha256": digest,
                            **measure(model, prompt, bits, args.steps),
                        }
                    )
        report["models"].append(
            {
                "name": name,
                "resolved_revision": model.config._commit_hash,
                "model_config": model.config.to_dict(),
                "measurements": rows,
            }
        )
        del model
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(args.output)


if __name__ == "__main__":
    main()
