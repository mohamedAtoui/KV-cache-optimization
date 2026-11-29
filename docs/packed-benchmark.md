# Packed-cache measurement protocol

`kv_bench.packed_benchmark` is a reference decode path tested against
Transformers 4.44.2 and PyTorch 2.2.2. Llama-style legacy KV tuples are required.
It is separate from the historical quality simulation.

- INT8 uses signed bytes. INT4 stores two offset-encoded nibbles per byte.
- Every token/head has a float32 scale. Odd head widths use one padding nibble.
- Storage bytes count actual tensor backing storage, including scales and padding.
- Packed storage persists between decode steps. Each step unpacks for ordinary
  attention, then repacks the entire updated cache. Transient FP buffers can make
  CUDA peak allocation exceed the full-precision baseline. No speedup is assumed.
- `bits=16` means the unquantised baseline. CUDA uses FP16; CPU uses FP32 because
  CPU FP16 attention is not the hardware target. The saved dtype is authoritative.
- Timings include unpack, forward, argmax, and pack. Tokenisation, model loading,
  CPU result transfer, and one warm-up per mode/context are excluded.
- CUDA is synchronised around measurements. Peak allocation includes model
  weights, KV, logits, and temporary buffers, not reserved allocator memory.
- Decode throughput is generated steps divided by their elapsed time. Raw token
  times are retained instead of presenting only an average.
- The repeated fixed prompt is a systems workload, not a quality benchmark.
  Generated tokens may diverge across quantisation modes.

Run multiple models by passing multiple names to `--models`; the same context grid
and repeat count apply to each. Use immutable model revisions for comparisons.
The resolved model revision, complete config, source revision, environment, prompt
hashes and raw measurements are saved in one JSON file after every model.

`results/tiny-cpu.json` is a real offline random-weight smoke run on a CPU. It
validates export and decoding, and provides no evidence about pretrained quality
or GPU speed. GPU/multi-model measurements must be run on the intended hardware;
none are fabricated from the analytical tables.
