# SPDX-License-Identifier: Apache-2.0
"""Convert AgentScope Piccolo-4B Q8_0 GGUF to MLX group-32 weights."""

import argparse
import json
import shutil
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
from mlx_lm.models.qwen3_5 import Qwen3_5TextModel, TextModelArgs


def convert(src: Path, qwen: Path, out: Path):
    cfg = json.loads((qwen / "config.json").read_text())["text_config"]
    cfg.update(
        model_type="qwen3_5",
        architectures=["PiccoloDecisionModel"],
        max_position_embeddings=32000,
        quantization=dict(bits=8, group_size=32),
    )
    a, b = mx.load(str(src / "Piccolo-4B-Q8_0.gguf"), return_metadata=True)
    if b.get("qwen35.decision.type") != "blink" or cfg["hidden_size"] != 2560:
        raise ValueError("Expected Piccolo-4B-Q8_0 and Qwen3.5-4B text configuration")
    mapping = dict(
        attn_norm="input_layernorm",
        post_attention_norm="post_attention_layernorm",
        ffn_gate="mlp.gate_proj",
        ffn_up="mlp.up_proj",
        ffn_down="mlp.down_proj",
        attn_q="self_attn.q_proj",
        attn_k="self_attn.k_proj",
        attn_v="self_attn.v_proj",
        attn_output="self_attn.o_proj",
        attn_q_norm="self_attn.q_norm",
        attn_k_norm="self_attn.k_norm",
        attn_qkv="linear_attn.in_proj_qkv",
        attn_gate="linear_attn.in_proj_z",
        ssm_alpha="linear_attn.in_proj_a",
        ssm_beta="linear_attn.in_proj_b",
        ssm_a="linear_attn.A_log",
        ssm_dt="linear_attn.dt_bias",
        ssm_conv1d="linear_attn.conv1d",
        ssm_norm="linear_attn.norm",
        ssm_out="linear_attn.out_proj",
    )

    def unshuffle(x):
        # GGUF groups value heads by their position within each key group.
        return x.reshape(2, 16, -1, *x.shape[1:]).swapaxes(0, 1).reshape(x.shape)

    weights = {}
    for k, x in a.items():
        if k.startswith("blk."):
            _, i, t, *s = k.split(".")
            if t in ("ssm_a", "ssm_dt", "ssm_alpha", "ssm_beta", "attn_gate"):
                x = unshuffle(x)
            if t in ("attn_qkv", "ssm_conv1d"):
                x = mx.concatenate([x[:4096], unshuffle(x[4096:])])
            if t == "ssm_out":
                x = unshuffle(x.T).T
            if t == "ssm_a":
                x = mx.log(-x)
            if t == "ssm_dt":
                s = []
            if t == "ssm_conv1d":
                x = x[..., None]
            name = ".".join(["layers", i, mapping[t], *s])
        else:
            name = k.replace("token_embd", "embed_tokens").replace(
                "output_norm", "norm"
            )
        weights[name] = (
            x
            if x.dtype == mx.uint32 or name.endswith("A_log")
            else x.astype(mx.bfloat16)
        )
    model = Qwen3_5TextModel(TextModelArgs.from_dict(cfg))
    nn.quantize(model, group_size=32, bits=8)
    model.load_weights(list(weights.items()), strict=True)
    out.mkdir(exist_ok=False, parents=True)
    mx.save_safetensors(str(out / "model.safetensors"), weights)
    for f in ["tokenizer.json", "tokenizer_config.json"]:
        shutil.copy(qwen / f, out / f)
    for f in ["LICENSE", "THIRD_PARTY_LICENSES.md", "decision-inference.json"]:
        shutil.copy(src / f, out / f)
    (out / "config.json").write_text(json.dumps(cfg, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source", type=Path, required=True, help="Piccolo-4B-Q8_0 release directory"
    )
    parser.add_argument(
        "--qwen",
        type=Path,
        required=True,
        help="Qwen3.5-4B config and tokenizer directory",
    )
    parser.add_argument(
        "--output", type=Path, required=True, help="New output directory"
    )
    args = parser.parse_args()
    convert(args.source, args.qwen, args.output)
