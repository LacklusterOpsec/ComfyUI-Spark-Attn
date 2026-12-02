"""Spark-Attn keep-percent ramp and presets, tested against the standalone node module."""

import importlib.util
import logging
from pathlib import Path

import pytest

NODES = Path(__file__).resolve().parents[1] / "nodes.py"
_spec = importlib.util.spec_from_file_location("comfy_spark_attn_nodes", NODES)
nsa = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(nsa)


class Layout:
    def __init__(self, latent_t=31, audio_t=200):
        self.signature = (100, latent_t, 42, 24, audio_t)
        self.seq_len = 0


def options(seconds, latent_t=31):
    return {"minimax_h3_layout": Layout(latent_t, round(seconds * 40))}


def make_patch(spark_attn=True, verbose=False, **kwargs):
    return nsa.SparseAttnPatch(
        tau=1.0, topk_ratio=0.10, vsa=False, spark_attn=spark_attn, sigma_start=1.0, sigma_end=0.0,
        min_tokens=0, dense_blocks=set(), sink_conditioning="off", extra_tokens=0, verbose=verbose,
        **kwargs,
    )


@pytest.mark.parametrize("audio_t, seconds", [(200, 5.0), (388, 9.7), (576, 14.4)])
def test_clip_seconds_uses_the_audio_clock(audio_t, seconds):
    assert nsa.clip_seconds({"minimax_h3_layout": Layout(audio_t=audio_t)}) == pytest.approx(seconds)


def test_clip_seconds_falls_back_to_the_video_timeline():
    assert nsa.clip_seconds({"minimax_h3_layout": Layout(latent_t=31, audio_t=0)}) == pytest.approx(121 / 24)
    assert nsa.clip_seconds({}) is None


@pytest.mark.parametrize("seconds, kept", [(3.0, 0.20), (5.0, 0.20), (9.7, 0.15), (14.4, 0.10), (20.0, 0.10)])
def test_keep_ratio_ramps_from_short_to_long(seconds, kept):
    patch = make_patch(keep_ratio_short=0.20, short_seconds=5.0, long_seconds=14.4)
    assert patch.keep_ratio(options(seconds)) == pytest.approx(kept)


def test_keep_ratio_stays_flat_without_a_ramp():
    ramped = make_patch(keep_ratio_short=0.20, short_seconds=5.0, long_seconds=14.4)
    assert ramped.keep_ratio({}) == 0.10
    assert make_patch(keep_ratio_short=0.10).keep_ratio(options(9.7)) == 0.10
    assert make_patch(keep_ratio_short=0.20, short_seconds=5.0, long_seconds=5.0).keep_ratio(options(9.7)) == 0.10
    assert make_patch(keep_ratio_short=0.20, spark_attn=False).keep_ratio(options(5.0)) == 0.10


def test_ramp_percent_clamps_and_interpolates():
    assert nsa.ramp_percent(0.20, 0.10, 5.0, 14.4, 1.0) == 0.20
    assert nsa.ramp_percent(0.20, 0.10, 5.0, 14.4, 9.7) == pytest.approx(0.15)
    assert nsa.ramp_percent(0.20, 0.10, 5.0, 14.4, 30.0) == 0.10


def test_ramp_summary_reports_the_schedule():
    assert nsa.ramp_summary(0.20, 0.10, 5.0, 14.4) == (
        "spark-attn keeps 20.0% up to 5s, 15.0% at 9.7s, 10.0% from 14.4s on "
        "(MiniMax-H3 clip length; other models keep 10.0%)"
    )


def test_kept_blocks_matches_the_kernel_budget():
    from comfy_kitchen.backends.eager.sol_attn import _topk_count

    for blocks in (0, 1, 2, 7, 64, 488, 930, 1370):
        for ratio in (0.05, 0.1, 0.15, 0.2, 0.5, 0.95):
            assert nsa.kept_blocks(ratio, blocks) == _topk_count(blocks, ratio)


def test_verbose_log_reports_the_block_budget(caplog):
    patch = make_patch(keep_ratio_short=0.20, short_seconds=5.0, long_seconds=14.4, verbose=True)
    with caplog.at_level(logging.INFO):
        patch.keep_ratio(options(5.0), tokens=32148, sink=(0, 15))
    assert ("SparkAttnPatch: 5.0s clip: keep 20.0% of key blocks exactly "
            "(98 of 488 blocks + 15 sink blocks, ~6.3k of 32.1k tokens)") in caplog.text


@pytest.mark.parametrize("preset, expected", [
    ("balanced", (20.0, 10.0)),
    ("quality", (30.0, 15.0)),
    ("fast", (12.5, 6.25)),
])
def test_spark_presets_scale_the_measured_curve(preset, expected):
    assert nsa.spark_keep_percents(preset, 10.0, 20.0) == expected
    assert nsa.SPARK_PRESETS[preset] == expected
    assert expected[0] == 2 * expected[1]


def test_custom_preset_uses_the_inputs():
    assert nsa.spark_keep_percents("custom", 8.0, 26.0) == (26.0, 8.0)


def test_node_registers_under_its_own_id():
    schema = nsa.SparkAttnPatch.GET_SCHEMA()
    assert schema.node_id == "SparkAttnPatch"
    spark = next(o for o in next(i for i in schema.inputs
                                if getattr(i, "id", None) == "selection").options if o.key == "spark-attn")
    assert [getattr(i, "id", i) for i in spark.inputs] == [
        "preset", "keep_percent", "keep_percent_short", "short_clip_seconds", "long_clip_seconds"]
