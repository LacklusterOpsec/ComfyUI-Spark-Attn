# comfy-spark-attn

> **Stopgap — delete this when ComfyUI ships the same thing.** This node exists only
> until [ComfyUI #17988](https://github.com/Comfy-Org/ComfyUI/pull/17988) lands the
> spark-attn option in core `comfy_extras/nodes_sparse_attention.py`. When it does,
> remove this folder and use the core node. The two register different node ids and
> load side by side, so leaving both installed means two ways to configure the same
> feature and no way to tell from a workflow which one ran it.

A standalone copy of ComfyUI's built-in **Model Sparse Attention** node
(`comfy_extras/nodes_sparse_attention.py`), packaged as a custom node so the
Spark-Attn additions stay independent of ComfyUI updates.

Registered as **`SparkAttnPatch`** / "Model Sparse Attention (Spark-attn)" — a
different node id from the core node, so both can be installed and loaded side by
side.

## What it adds over the core node

- **Clip-length keep-percent ramp** (spark-attn only). `keep_percent` is the value at
  `long_clip_seconds`; `keep_percent_short` is the value at `short_clip_seconds`; the
  percentage is interpolated linearly between them. MiniMax-H3's packed layout gives the
  exact clip length (audio rows are 1/40 s each, video is `1 + 4·(latent_t−1)` frames at
  24 fps), so the ramp is resolution independent. Models without an H3 layout keep the
  flat percentage.
- **Presets** in the spark-attn option:
  - `balanced` — 20% at 5 s → 10% at 14.4 s. The curve Spark's authors measured.
  - `quality` — 30% → 15% (1.5× the blocks), for six-step distilled models such as Pika
    H3 Flex, or difficult shots.
  - `fast` — 12.5% → 6.25% (0.625× the blocks).
  - `custom` — use the `keep_percent*` fields.
- **Verbose logs with the block budget**, e.g.
  `SparkAttnPatch: 5.2s clip: keep 19.8% of key blocks exactly (46 of 230 blocks + 15 sink blocks, ~2.9k of 15.7k tokens)`,
  plus a patch-time summary line naming the preset.

Everything else (sol-attn, sla, vsa, the H3 chunked producer, sink conditioning,
dense_blocks, sigma windows) is unchanged from the core node.

## Requirements

- ComfyUI with the MiniMax H3 nodes (`comfy.ldm.minimax`). Without them the node still
  loads for other models via the generic chunked override.
- comfy-kitchen built from [PR #367](https://github.com/Comfy-Org/comfy-kitchen/pull/367)
  (`sol-reblock`). Only spark-attn needs it; sol-attn, sla and vsa work with the current
  release. Editing this node never needs a rebuild; only comfy-kitchen C++/CUDA changes
  do.

### Building comfy-kitchen

`key_order_from` (spark-attn's key row ordering) is not in the released wheels yet, so
spark-attn needs a build from that PR's branch. CUDA 12.8+, nvcc, CMake and MSVC:

```powershell
git clone --branch sol-reblock https://github.com/kijai/comfy-kitchen
cd comfy-kitchen
$env:COMFY_CUDA_ARCHS = "75-real;80-real;89;100f;120f"   # Windows x64 default set
python setup.py bdist_wheel --no-hip
python -m pip install --force-reinstall --no-deps dist\comfy_kitchen-*.whl
```

`COMFY_CUDA_ARCHS` decides who can run the wheel. `75-real;80-real;89;100f;120f` is
setup.py's Windows default (Turing, Ampere datacenter, Ada, Blackwell); add `86` for
RTX 30-series, and Linux adds `90a-real` for Hopper. A single-arch build (`120f` for
RTX 50-series) is much faster, but every other GPU logs `no compiled sol_attn kernel for
this GPU` and silently runs dense attention.

Without a `key_order_from` kernel the spark-attn call raises instead of falling back, and
the HIP backend rejects row orders outright, so spark-attn is CUDA-only — use another
method on ROCm.

## Install

Drop the folder in `ComfyUI/custom_nodes/` and restart ComfyUI. It is already
importable with the V3 node API (`comfy_entrypoint`); no `NODE_CLASS_MAPPINGS`, no web
assets.

## Tuning notes (MiniMax-H3, 6-step Pika Flex)

H3 uses `shift=12`, which maps Pika's six sigmas to percent `0 / 25 / 50 / 75 / 90 / 96`.
`start_percent`/`end_percent` therefore select whole steps:

- `start_percent=0` — every step sparse, including step 1 at sigma 1.0 (key grouping on
  pure noise).
- `start_percent=0.01` — only step 1 dense.
- `start_percent=0.30` — steps 1–2 dense.
- `end_percent=0.95` — last step dense (combine as 0.01 / 0.95).

`min_tokens=12288` gates ~4.5 s at 480×864 (a 5.17 s clip is ~15.7 k tokens). Lower it
to 8192 if you generate shorter clips.

## Keeping it in sync with core

This is a fork, not a wrapper: it does not import the core node, so core changes do not
silently alter its behaviour. To pick up a core fix:

1. Copy the new `comfy_extras/nodes_sparse_attention.py` over `nodes.py`.
2. Re-apply the fork edits: module docstring, the tolerant `MiniMaxH3Model` import,
   `SparkAttnPatch`/`SparkAttnExtension` class names, `node_id="SparkAttnPatch"`, the
   display name and search aliases, the `SparkAttnPatch:` log tag, and the
   `SPARK_PRESETS` / ramp block above `SparseAttnPatch`.

`git diff --no-index comfy_extras/nodes_sparse_attention.py custom_nodes/ComfyUI-Spark-Attn/nodes.py`
shows exactly what the fork adds.

## Tests

```powershell
<comfyui venv>\python.exe -m pytest custom_nodes/ComfyUI-Spark-Attn/tests -q
```

The tests load `nodes.py` by path, so they do not depend on the package being registered.
`tests/pytest.ini` keeps pytest's rootdir out of the package directory and puts the ComfyUI
root on `sys.path`, because the hyphenated folder name is not a valid package identifier.

## License

GPL-3.0, the same license as ComfyUI. `nodes.py` is a fork of
`comfy_extras/nodes_sparse_attention.py`, and the spark-attn patches are kijai's (ComfyUI PR
#17988). The spark-attn kernels live in comfy-kitchen (PR #367, Apache-2.0), which is a
runtime requirement and is not vendored here.
