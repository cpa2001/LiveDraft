"""The vLLM LiveStar plugin against the HF remote code it ports.

``tome.py`` must give the same bits as ``InternVLChatModel.merge_tokens``; the
reference is taken from ``inference/modeling_livestar_chat.py``'s own source (the
module itself needs the 4.37.2 remote-code package to import). The checkpoint
patches must find their anchors in the files they rewrite.
"""

import ast
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from typing import Callable, Tuple

import pytest

torch = pytest.importorskip("torch")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "integrations" / "vllm_livestar_model"))

from livestar_vllm_model import checkpoint, tome  # noqa: E402

MODELING = ROOT / "inference" / "modeling_livestar_chat.py"


def _reference():
    tree = ast.parse(MODELING.read_text())
    wanted = {"bipartite_soft_matching", "merge_wavg"}
    body = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in wanted]
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "InternVLChatModel")
    body += [node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == "merge_tokens"]
    assert len(body) == 3
    namespace = dict(torch=torch, Tuple=Tuple, Callable=Callable)
    exec(compile(ast.Module(body=body, type_ignores=[]), str(MODELING), "exec"), namespace)
    heads = 32
    owner = SimpleNamespace(config=SimpleNamespace(llm_config=SimpleNamespace(num_attention_heads=heads)))
    return lambda x, target: namespace["merge_tokens"](owner, x, target), heads


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_merge_tokens_matches_hf_bitwise(dtype):
    reference, heads = _reference()
    gen = torch.Generator().manual_seed(0)
    # LiveStar's shape: 256 tokens of 4096 (pixel_shuffle of 1024) per frame, merged to 16.
    x = torch.randn(3, 256, 4096, generator=gen).to(dtype)
    want = reference(x.clone(), 16)
    got = tome.merge_tokens(x.clone(), 16, heads)
    assert got.shape == (3, 16, 4096)
    assert torch.equal(got, want)


def test_merge_schedule_matches_livestar():
    assert tome.merge_schedule(256, 16) == [128, 64, 32, 16]
    assert sum(tome.merge_schedule(256, 16)) == 240


def test_config_json_patch():
    path = ROOT / "inference" / "config.json"
    if not path.is_file():
        pytest.skip("LiveStar checkpoint config.json unavailable")
    data = json.loads(path.read_text())
    patched = checkpoint.patch_config_json(data)
    assert patched["architectures"] == ["LiveStarChatModel"]
    assert patched["num_tome_tokens"] == 16
    assert patched["auto_map"] == {"AutoConfig": "configuration_livestar_chat.InternVLChatConfig"}
    assert patched["llm_config"] == data["llm_config"]


def test_config_source_patch_finds_its_anchors():
    text = (ROOT / "inference" / "configuration_livestar_chat.py").read_text()
    patched = checkpoint.patch_config_source(text)
    assert "llm_config = {'architectures': ['InternLM2ForCausalLM']}" in patched
    assert "if not isinstance(llm_config, dict):" in patched
    compile(patched, "configuration_livestar_chat.py", "exec")


def test_tokenizer_patch_renames_only_the_nul_piece():
    pb = pytest.importorskip("sentencepiece.sentencepiece_model_pb2")
    path = ROOT / "inference" / "tokenizer.model"
    if not path.is_file():
        pytest.skip("LiveStar checkpoint tokenizer.model unavailable")
    blob = path.read_bytes()
    before, after = pb.ModelProto(), pb.ModelProto()
    before.ParseFromString(blob)
    after.ParseFromString(checkpoint.patch_tokenizer_model(blob))
    assert len(before.pieces) == len(after.pieces) == 92544
    changed = [i for i, (a, b) in enumerate(zip(before.pieces, after.pieces))
               if (a.piece, a.type, a.score) != (b.piece, b.type, b.score)]
    assert changed == [checkpoint.NUL_PIECE_ID]
    assert after.pieces[checkpoint.NUL_PIECE_ID].piece == checkpoint.NUL_PIECE_NAME
