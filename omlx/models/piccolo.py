# SPDX-License-Identifier: Apache-2.0
"""Text Piccolo-4B. QwenPaw flex_twice layout.

State indexing and token boundaries adapted from FlexDM v1.0,
Copyright 2026 1000luca, MIT (see LICENSE-FlexDM).
"""

import json
from dataclasses import dataclass
from pathlib import Path
from string import ascii_uppercase

import mlx.core as mx
import mlx.nn as nn
from mlx_lm.models.qwen3_5 import Qwen3_5TextModel, TextModelArgs
from tokenizers import Tokenizer

from .decision import DecisionContextLengthError, DecisionRequestError
from .openjev import choice_confidence, score_confidence


@dataclass
class PiccoloPlan:
    questions: dict
    items: list


def text(value):
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    return json.dumps(
        value, ensure_ascii=False, separators=(", ", ": "), allow_nan=False
    )


def indexed(value):
    if isinstance(value, dict):
        return {k: indexed(v) for k, v in value.items()}
    if not isinstance(value, list):
        return value
    result = []
    for i, child in enumerate(value):
        entry = indexed(child)
        if len(value) >= 8:
            fields = entry if isinstance(entry, dict) else {"value": entry}
            entry = {"_index": i, **fields}
        result.append(entry)
    return result


def instruction(q):
    value = q.get("instructions")
    if q["type"] == "noul" and value in (None, ""):
        return "Which answer fits the context?"
    return text(value)


def options(q):
    criteria = q.get("criteria")
    if q["type"] == "noul" and (criteria is None or isinstance(criteria, dict)):
        return [(key, (criteria or {}).get(key)) for key in ("false", "true")]
    if q["type"] == "choice" and isinstance(criteria, dict):
        return list(criteria.items())
    if q["type"] == "score" and isinstance(criteria, list):
        return [(str(i), value) for i, value in enumerate(criteria)]
    raise DecisionRequestError("Invalid Piccolo criteria")


def tiled_layer(layer, hidden, rows):
    """Bound the 256-dim SDPA fallback. Every query still sees every key."""
    attn = layer.self_attn
    x = layer.input_layernorm(hidden)
    batch, length, _ = x.shape
    q, gate = mx.split(
        attn.q_proj(x).reshape(batch, length, attn.num_attention_heads, -1),
        2,
        axis=-1,
    )
    shape = (batch, length, attn.num_key_value_heads, -1)
    k = attn.rope(attn.k_norm(attn.k_proj(x).reshape(shape)).transpose(0, 2, 1, 3))
    v = attn.v_proj(x).reshape(shape).transpose(0, 2, 1, 3)
    q = attn.rope(attn.q_norm(q).transpose(0, 2, 1, 3))
    mx.eval(q, k, v, gate)
    tiles = []
    for i in range(0, length, rows):
        tile = mx.fast.scaled_dot_product_attention(
            q[:, :, i : i + rows], k, v, scale=attn.scale
        )
        mx.eval(tile)
        tiles.append(tile)
    output = mx.concatenate(tiles, axis=2).transpose(0, 2, 1, 3)
    out = (output * mx.sigmoid(gate)).reshape(batch, length, -1)
    h = hidden + attn.o_proj(out)
    return h + layer.mlp(layer.post_attention_layernorm(h))


class PiccoloModel:
    has_vision = False

    def __init__(self, model_path: str, trust_remote_code: bool = False):
        self.path = Path(model_path)

    def load(self):
        cfg = json.loads((self.path / "config.json").read_text())
        self.limit = cfg["max_position_embeddings"]
        self.tokenizer = Tokenizer.from_file(str(self.path / "tokenizer.json"))
        codes = list(ascii_uppercase) + [
            a + b for a in ascii_uppercase for b in ascii_uppercase
        ]
        self.codes = [c for c in codes if self.tokenizer.token_to_id(c) is not None][
            :255
        ]
        self.labels = [self.tokenizer.token_to_id(c) for c in self.codes]
        prefix = self._ids("Answer: (")
        if len(self.labels) != 255 or any(
            self._ids("Answer: (" + code) != prefix + [token]
            for code, token in zip(self.codes, self.labels, strict=True)
        ):
            raise ValueError("Incompatible Piccolo tokenizer")
        self.net = Qwen3_5TextModel(TextModelArgs.from_dict(cfg))
        nn.quantize(self.net, **cfg["quantization"])
        self.net.load_weights(str(self.path / "model.safetensors"), strict=True)
        self.net.eval()
        mx.eval(self.net.parameters())

    def close(self):
        self.net = self.tokenizer = None

    def _ids(self, value):
        return self.tokenizer.encode(value, add_special_tokens=False).ids

    def encode(self, request, truncate=True):
        if request.get("images") or request.get("videos"):
            raise DecisionRequestError("Piccolo-4B supports text only")
        questions = request["questions"]
        header = "Questions that will be asked about the context:\n"
        header += (
            "".join("- " + instruction(q) + "\n" for q in questions.values()) + "\n"
        )
        state = "Context:\n" + text(indexed(request["state"]))
        ctx = self._ids("<|im_start|>user\n") + self._ids(header) + self._ids(state)
        suffix = self._ids("<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")
        suffix += self._ids("Answer: (")
        parts = []
        once = len(ctx)
        for name, q in questions.items():
            opts = options(q)
            if not 2 <= len(opts) <= len(self.labels):
                raise DecisionRequestError("Expected 2 to 255 candidates")
            part = self._ids("\n\nQuestion: " + instruction(q) + "\nOptions:")
            lines = []
            for i, (key, desc) in enumerate(opts):
                option = key
                if q["type"] == "noul":
                    option = "yes" if key == "true" else "no"
                if desc not in (None, ""):
                    option += ": " + text(desc)
                if len(opts) <= 10:
                    lines.append(f"\n({self.codes[i]}) {option}")
                else:
                    part += (
                        self._ids("\n(") + [self.labels[i]] + self._ids(") " + option)
                    )
            part += self._ids("".join(lines))
            once += len(part) + len(suffix)
            parts.append((name, opts, part))
        again = []
        if once <= 3000:
            again = self._ids(
                "\n\nRead the same input again before answering:\n" + header + state
            )
        items = []
        for name, opts, part in parts:
            ids = ctx + part + (again + part if again else []) + suffix
            if len(ids) > self.limit:
                raise DecisionContextLengthError(
                    f"Piccolo prompt exceeds {self.limit} tokens"
                )
            items.append((name, opts, ids))
        return PiccoloPlan(questions, items)

    def run(self, plan, chunk_size):
        answers = {}
        total = 0
        for name, opts, ids in plan.items:
            # A full prompt is required. No causal mask and no KV reuse.
            h = self.net.embed_tokens(mx.array([ids]))
            # Limit each attention score matrix to 128 MiB at 16 bits.
            rows = (128 << 20) // (2 * 16 * len(ids))
            for layer in self.net.layers:
                if not layer.is_linear and rows < len(ids):
                    h = tiled_layer(layer, h, rows)
                else:
                    h = layer(h, mask=None, cache=None)
                if rows < len(ids):
                    mx.eval(h)
                    yield 0
            last = self.net.norm(h[:, -1, :]).astype(mx.float32)
            rows = self.net.embed_tokens(mx.array(self.labels[: len(opts)])).astype(
                mx.float32
            )
            probs = mx.softmax((rows @ last.T).flatten()).tolist()
            kind = plan.questions[name]["type"]
            answer = {"type": kind}
            if kind == "noul":
                answer["noul"] = probs[1]
            else:
                answer["probabilities"] = dict(zip([k for k, _ in opts], probs))
                if kind == "choice":
                    answer["choice"] = opts[probs.index(max(probs))][0]
                    answer["confidence"] = choice_confidence(probs)
                else:
                    answer["legend"] = dict(opts)
                    answer["score"] = sum(i * p for i, p in enumerate(probs))
                    answer["confidence"] = score_confidence(probs)
            answers[name] = answer
            total += len(ids)
            yield len(ids)
        return {"answers": answers, "input_tokens": total}
