"""Standalone Spark-Attn sparse attention patch.

A self-contained fork of ComfyUI's built-in ``Model Sparse Attention`` node
(``comfy_extras/nodes_sparse_attention.py``) that adds the clip-length
keep-percent ramp and spark-attn presets. It registers as ``SparkAttnPatch`` so it
can coexist with the core node in the same install.
"""

from .nodes import comfy_entrypoint

__all__ = ["comfy_entrypoint"]
