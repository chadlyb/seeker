# Glossary

Model terms (routed expert, shared expert, Engram, expert record, and others) are in the [project glossary](../GLOSSARY.md). These terms are specific to the converter.

- **Source:** the original FP8 checkpoint, 48 safetensors shards on the NAS.
- **Shard:** one source file, `model-NNNNN-of-00048.safetensors`.
- **Stage:** the Mac folder that holds source files during conversion. Shards come and go; `meta/` and `headers/` stay.
- **Build:** the converter's output, read by the runtime.
- **Task:** the unit of work and of restart. Its id looks like `L-3` (dense layer), `XL-3-0` (backbone experts, chunk 0), `XM-0-0` (MTP experts) or `EG-14-5` (Engram rows, chunk 5).
- **Chunk:** a task's share of a large item: 8 experts, or 1 MiB rows of an Engram table.
- **Manifest:** `manifest.jsonl`, one sha256 per written region. A task is done when its line exists.
- **Stride:** the bytes one expert takes on disk, rounded up to 16 KiB.
- **Clipping search:** trying several narrower quantization ranges per group, and keeping the one with the lowest error.
- **Group:** the run of values that share one scale and bias: 64 for experts and the head, 32 for Engram.
- **mxfp8:** MLX's FP8 layout: uint32 words of e4m3 codes plus one e8m0 scale per group of 32.
- **Affine quantization:** storing `value = bias + scale * q`, with q in a few bits.
