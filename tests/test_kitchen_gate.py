"""The spark-attn build gate: it has to fire before a model is patched, and only for spark."""

import importlib.util
import inspect
from pathlib import Path

import pytest

NODES = Path(__file__).resolve().parents[1] / "nodes.py"
_spec = importlib.util.spec_from_file_location("comfy_spark_attn_nodes_gate", NODES)
nsa = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(nsa)


def test_gate_agrees_with_the_installed_signature():
    """The gate is driven by the signature, so its verdict must track it either way:
    None here means this comfy-kitchen has key grouping, which is what the gate says."""
    has_key_order = "key_order_from" in inspect.signature(nsa.ck.sol_attn).parameters
    assert (nsa.SPARK_KITCHEN_GAP is None) == has_key_order


def test_gate_names_the_build_it_needs(monkeypatch):
    def sol_attn_without_key_order(q, k, v, tau=1.0):
        raise AssertionError("not called")

    monkeypatch.setattr(nsa.ck, "sol_attn", sol_attn_without_key_order)
    gap = nsa.spark_kitchen_gap()

    assert gap is not None
    assert "key_order_from" in gap and "#367" in gap
    assert "comfy-kitchen" in gap and "sol-attn" in gap   # says what is missing and the way out


def test_execute_refuses_spark_before_patching(monkeypatch):
    """model is None: reaching the patch step would raise something else entirely."""
    monkeypatch.setattr(nsa, "SPARK_KITCHEN_GAP", "spark-attn needs the #367 build")
    with pytest.raises(RuntimeError, match="#367"):
        nsa.SparkAttnPatch.execute(None, {"selection": "spark-attn", "keep_percent": 10.0}, 0.0, 1.0)


def test_gate_is_silent_when_the_build_has_key_grouping(monkeypatch):
    if nsa.SPARK_KITCHEN_GAP is not None:
        pytest.skip("this comfy-kitchen predates key grouping")

    def sol_attn_with_key_order(q, k, v, tau=1.0, key_order_from=None):
        return None

    monkeypatch.setattr(nsa.ck, "sol_attn", sol_attn_with_key_order)
    assert nsa.spark_kitchen_gap() is None