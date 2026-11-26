"""Build the directory ``vllm serve`` loads LiveStar-8B from.

    python -m livestar_vllm_model.checkpoint --src <local-model> --out <local-prepared-model>

The weight shards stay where they are (symlinks, resolved to the real files). Six files
are rewritten; the first three each for a failure measured under vllm-latest
(transformers 5.16, sentencepiece 0.2.2):

  * ``config.json``: ``architectures`` names the plugin class and ``num_tome_tokens``
    records the 16 the HF remote code hardcodes; ``auto_map`` keeps only the config
    class, since the modeling files are not copied.
  * ``configuration_livestar_chat.py``: transformers 5 default-constructs the config
    to log it, and the original leaves ``llm_config`` unset when none is given
    (``AttributeError: ... no attribute 'llm_config'``). Default it to InternLM2 and
    accept an already-built config, as InternVL3.5's own config class does.
  * ``tokenizer.model``: sentencepiece >= 0.2.1 refuses a piece containing NUL, and
    piece 354 is exactly ``'\\x00'`` (score -188). It is renamed and marked UNUSED;
    every id keeps its number.
  * ``generation_config.json``, ``tokenizer_config.json``, ``special_tokens_map.json``:
    the end of turn. LiveStar's ``chat()`` stops on ``<|im_end|>`` alone (the template
    separator), while the checkpoint declares ``</s>`` as the tokenizer EOS and
    ``[<|im_end|>, <|im_start|>]`` as the generation EOS; the service reports and stops
    on their union. All three now say ``<|im_end|>``, which drops ``<|im_start|>``
    from the stop set. It does NOT move the tokenizer's EOS: tokenization_internlm2.py
    hardcodes ``eos_token_id`` to the sentencepiece EOS (2), so the served stop set
    measured 2026-09-28 is ``[2, 92542]`` and the engine declares both. Encoding does
    not read the EOS token (``add_eos_token`` is off), so no id moves.

Everything else is copied byte for byte. ``livestar_vllm_manifest.json`` records the
sha256 of every source and output file.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil

COPIED = (
    "configuration_livestar_llm.py", "configuration_livestar_vit.py", "tokenization_internlm2.py",
    "added_tokens.json", "model.safetensors.index.json",
)
#: The end of turn ``modeling_livestar_chat.py`` stops on (``template.sep.strip()``).
TURN_END = "<|im_end|>"
TURN_END_ID = 92542
NUL_PIECE_ID = 354
NUL_PIECE_NAME = "<livestar_unused_nul_354>"

CONFIG_PATCHES = (
    ("        if llm_config is None:\n            llm_config = {}\n",
     "        if llm_config is None:\n            llm_config = {'architectures': ['InternLM2ForCausalLM']}\n"),
    ("        self.vision_config = InternVisionConfig(**vision_config)\n"
     "        if llm_config.get('architectures', None) is not None:\n",
     "        self.vision_config = (InternVisionConfig(**vision_config)\n"
     "                              if isinstance(vision_config, dict) else vision_config)\n"
     "        if not isinstance(llm_config, dict):\n"
     "            self.llm_config = llm_config\n"
     "        elif llm_config.get('architectures', None) is not None:\n"),
)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def patch_config_json(data, tome_tokens=16):
    data = dict(data)
    data["architectures"] = ["LiveStarChatModel"]
    data["num_tome_tokens"] = int(tome_tokens)
    data["auto_map"] = {"AutoConfig": data["auto_map"]["AutoConfig"]}
    return data


def patch_config_source(text):
    for old, new in CONFIG_PATCHES:
        if text.count(old) != 1:
            raise ValueError("configuration_livestar_chat.py changed; patch anchor not found once")
        text = text.replace(old, new)
    return text


def patch_tokenizer_model(blob):
    from sentencepiece import sentencepiece_model_pb2 as pb

    model = pb.ModelProto()
    model.ParseFromString(blob)
    bad = [i for i, p in enumerate(model.pieces) if "\x00" in p.piece]
    if bad != [NUL_PIECE_ID]:
        raise ValueError("expected exactly piece %d to contain NUL, found %s" % (NUL_PIECE_ID, bad))
    model.pieces[NUL_PIECE_ID].piece = NUL_PIECE_NAME
    model.pieces[NUL_PIECE_ID].type = pb.ModelProto.SentencePiece.UNUSED
    return model.SerializeToString()


def patch_turn_end(name, data):
    """Point every EOS declaration at ``<|im_end|>``; see the module docstring."""
    data = dict(data)
    if name == "generation_config.json":
        data["eos_token_id"] = TURN_END_ID
    elif name == "tokenizer_config.json":
        if data["added_tokens_decoder"][str(TURN_END_ID)]["content"] != TURN_END:
            raise ValueError("id %d is not %s in this tokenizer" % (TURN_END_ID, TURN_END))
        data["eos_token"] = TURN_END
    elif name == "special_tokens_map.json":
        data["eos_token"] = dict(data["eos_token"], content=TURN_END)
    else:
        raise ValueError(name)
    return data


def build(src, out):
    src, out = Path(src).resolve(), Path(out)
    if out.exists():
        raise SystemExit("refusing to overwrite " + str(out))
    out.mkdir(parents=True)
    sources, outputs = {}, {}

    def record(name, source):
        sources[name] = sha256(source)
        outputs[name] = sha256(out / name)

    config = json.loads((src / "config.json").read_text())
    (out / "config.json").write_text(json.dumps(patch_config_json(config), indent=2) + "\n")
    record("config.json", src / "config.json")

    name = "configuration_livestar_chat.py"
    (out / name).write_text(patch_config_source((src / name).read_text()))
    record(name, src / name)

    (out / "tokenizer.model").write_bytes(patch_tokenizer_model((src / "tokenizer.model").read_bytes()))
    record("tokenizer.model", src / "tokenizer.model")

    for name in ("generation_config.json", "tokenizer_config.json", "special_tokens_map.json"):
        data = patch_turn_end(name, json.loads((src / name).read_text()))
        (out / name).write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
        record(name, src / name)

    for name in COPIED:
        shutil.copyfile(src / name, out / name)
        record(name, src / name)

    index = json.loads((src / "model.safetensors.index.json").read_text())
    shards = sorted(set(index["weight_map"].values()))
    for name in shards:
        target = (src / name).resolve()
        if not target.is_file():
            raise SystemExit("missing weight file " + str(target))
        os.symlink(target, out / name)
    manifest = dict(schema=1, source_dir=str(src), rewritten=["config.json", "configuration_livestar_chat.py",
                                                                "tokenizer.model", "generation_config.json",
                                                                "tokenizer_config.json", "special_tokens_map.json"],
                    linked=shards, source_sha256=sources, output_sha256=outputs,
                    nul_piece=dict(id=NUL_PIECE_ID, renamed_to=NUL_PIECE_NAME, type="UNUSED"))
    (out / "livestar_vllm_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--src", required=True, help="LiveStar's inference/ directory (weights present)")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    manifest = build(a.src, a.out)
    print("built %s: %d rewritten, %d copied, %d linked"
          % (a.out, len(manifest["rewritten"]), len(COPIED), len(manifest["linked"])))


if __name__ == "__main__":
    main()
