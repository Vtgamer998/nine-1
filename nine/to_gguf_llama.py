"""
NINE-1 -> GGUF (llama.cpp) export.

Converte checkpoints .pt do NINE-1 (arquitetura llama: RMSNorm + RoPE + GQA +
MLP gateado SiLU) para o formato GGUF aceito pelo llama.cpp, permitindo rodar
em apps Android (llama.cpp, etc.) como os modelos Qwen.

Por que a arquitetura "llama":
    - llama.cpp tem o loader "llama" mais completo e mais testado;
    - o Python/hf_checkpoint do NINE-1 usa exatamente as mesmas operacoes
      (RMSNorm pre-attention/pre-ffn, RoPE, GQA, ffn SiLU gateado, tied embd).

Uso:
    python -m nine.to_gguf_llama ckpt.pt --tok tokenizer.json --out nine1.gguf

Requisitos: torch, numpy, gguf-py (vendido em vendor/gguf-py ou do llama.cpp).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

# gguf-py: vendored no repo, ou do checkout do llama.cpp
_GGUF_CANDIDATES = (
    Path(__file__).resolve().parent.parent / "vendor" / "gguf-py",
    Path.home() / "llama.cpp" / "gguf-py",
)
for _cand in _GGUF_CANDIDATES:
    if (_cand / "gguf" / "gguf_writer.py").exists():
        if str(_cand) not in sys.path:
            sys.path.insert(0, str(_cand))
try:
    from gguf import GGUFWriter  # type: ignore
    from gguf.constants import Keys, GGMLQuantizationType  # type: ignore
    from gguf.constants import LlamaFileType  # noqa: F401  (re-export util)
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "gguf-py nao encontrado. Instale o gguf-py do llama.cpp "
        "(llama.cpp/gguf-py) ou rode com o diretorio vendor/ do repo."
    ) from exc


# ---------------------------------------------------------------------------
# Constantes
# ---------------------------------------------------------------------------

# token_type (include/llama.h)
TT_NORMAL = 1
TT_CONTROL = 3
TT_BYTE = 6

# NOTA IMPORTANTE sobre token_type no llama arch:
#   O tokenizador BPE do llama.cpp aplica _bytes_to_unicode_ (alfabeto GPT-2,
#   "caf"...) tanto ao pre-tokenizar quanto nas merges. Se marcarmos os 256
#   tokens-base como BYTE (6), llama.cpp chama token_to_byte() que faz
#   text.substr(3,2) esperando o formato "<0xNN>" -> excecao ("basic_string"
#   no libc++). Mantemos esses tokens como NORMAL: o decode de BPE usa
#   llama_decode_text(), que desfaz _bytes_to_unicode_ corretamente.
TT_BYTE_BASE = TT_NORMAL

# ordem canonica dos especiais do NINE-1 (ver nine/tokenizer.py)
SPECIAL_TOKEN_ORDER = ["<|pad|>", "<|bos|>", "<|eos|>", "<|unk|>"]


# Mapa de tensores: nome no state dict do NINE-1 -> nome no gguf
# (dimensoes do gguf sao o reverso das do torch)
TENSOR_MAP_STATIC = {
    "transformer.wte.weight":  "token_embd.weight",   # [n_vocab, n_embd]
    "transformer.ln_f.weight": "output_norm.weight",   # [n_embd]
    "lm_head.weight":           "output.weight",      # [n_vocab, n_embd] (tied)
}

TENSOR_MAP_PER_LAYER = {
    "ln_1.weight":             "attn_norm.weight",     # [n_embd]
    "attn.q_proj.weight":      "attn_q.weight",        # [n_head*hd, n_embd]
    "attn.k_proj.weight":      "attn_k.weight",        # [n_head_kv*hd, n_embd]
    "attn.v_proj.weight":      "attn_v.weight",        # [n_head_kv*hd, n_embd]
    "attn.c_proj.weight":      "attn_output.weight",  # [n_embd, n_head*hd]
    "ln_2.weight":             "ffn_norm.weight",      # [n_embd]
    "mlp.gate_proj.weight":    "ffn_gate.weight",      # [n_ff, n_embd]
    "mlp.up_proj.weight":      "ffn_up.weight",        # [n_ff, n_embd]
    "mlp.down_proj.weight":    "ffn_down.weight",      # [n_embd, n_ff]
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _log(msg: str, verbose: bool = True) -> None:
    if verbose:
        print(f"[gguf] {msg}")


def map_tensor_names(state: Dict[str, torch.Tensor],
                     n_layer: int) -> List[Tuple[str, str]]:
    """Retorna [(nome no state dict, nome no gguf)] para os tensores conhecidos."""
    out: List[Tuple[str, str]] = []
    for src, dst in TENSOR_MAP_STATIC.items():
        if src in state:
            out.append((src, dst))

    for i in range(n_layer):
        prefix = f"transformer.h.{i}."
        for src_suffix, dst_suffix in TENSOR_MAP_PER_LAYER.items():
            src = prefix + src_suffix
            if src in state:
                dst = f"blk.{i}.{dst_suffix}"
                out.append((src, dst))
    return out


# Tensores que o llama.cpp mantem em F32 (ver _tensor_requires_f32 no
# conversion/base.py): n_dims <= 1 ou nome terminando em _norm.weight.
# Motivo: build_norm() faz ggml_mul(ativacao_f32, peso) e o backend CPU
# nao suporta mul f32 x f16.
FORCE_F32_SUFFIXES = ("attn_norm.weight", "ffn_norm.weight", "output_norm.weight")


def tensor_dtype(name: str, default: str) -> str:
    """Retorna o dtype a usar para um tensor do gguf."""
    if name in FORCE_F32_SUFFIXES or name.endswith("_norm.weight"):
        return "float32"
    return default


def add_llama_tensor(writer: GGUFWriter, name: str,
                     tensor: torch.Tensor, dtype: str = "float16",
                     verbose: bool = False) -> None:
    """
    Adiciona tensor no gguf.

    NOTA IMPORTANTE: gguf-py reverte internamente as dimensoes ao escrever
    (ver GGUFWriter.write_ti_data_to_file: 'ti.shape[n_dims-1-j]'). Por isso
    passamos o shape NA ORDEM TORCH ([out_features, in_features]); o arquivo
    guarda [in, out], que e exatamente o que create_tensor() do llama.cpp
    espera (ne[0] = dimensao de contracao).
    """
    dtype = tensor_dtype(name, dtype)
    np_dtype = {"float16": np.float16, "float32": np.float32}[dtype]
    arr = tensor.detach().to(getattr(torch, dtype)).contiguous().numpy()
    if not arr.flags["C_CONTIGUOUS"]:
        arr = np.ascontiguousarray(arr)
    writer.add_tensor(name, arr)
    if verbose:
        _log(f"tensor {name}: torch{tuple(tensor.shape)} -> "
             f"gguf dims(reversos)={tuple(reversed(arr.shape))} dtype={dtype}", True)


# ---------------------------------------------------------------------------
# Tokenizer
# ---------------------------------------------------------------------------
def load_tokenizer_json(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def build_tokenizer_kv(writer: GGUFWriter, tok: Dict[str, Any],
                       verbose: bool = False,
                       special_ids: Optional[Dict[str, int]] = None) -> None:
    """
    Escreve os KVs do tokenizer BPE (modelo "gpt2", pre "gpt-2").

    Formato do nine/tokenizer.py:
        vocab:  {str(id): token_string}   (id -> token)
        merges: {"left\\u241Fright": merged_token_string}  (ordem = rank)
    """
    vocab_raw = tok.get("vocab", {})
    vocab = [(int(k), v) for k, v in vocab_raw.items()]
    vocab.sort(key=lambda item: item[0])

    tokens = [tok for _, tok in vocab]

    merges_raw = tok.get("merges", {})
    if isinstance(merges_raw, dict):
        merges_list = [f"{a} {b}" for a, b in
                       (k.split("\u241f", 1) for k in merges_raw.keys())]
    elif isinstance(merges_raw, list):
        merges_list = [" ".join(m) for m in merges_raw if isinstance(m, (list, tuple))]
    else:
        merges_list = []

    # Ids especiais: procura no proprio vocab (nao assumir posicao fixa)
    if special_ids is None:
        special_ids = {}
        for name in SPECIAL_TOKEN_ORDER:
            for tokid, toks in vocab:
                if toks == name and tokid not in special_ids.values():
                    special_ids[name] = tokid
                    break

    # token_type: especiais -> CONTROL, resto (bytes + merges) -> NORMAL.
    # NUNCA marcar os 256 tokens-base como BYTE no arch llama (ver TT_BYTE_BASE).
    special_set = set(special_ids.keys())
    token_types: List[int] = []
    for tokid, toks in vocab:
        if toks in special_set:
            token_types.append(TT_CONTROL)
        else:
            token_types.append(TT_NORMAL)

    writer.add_tokenizer_model("gpt2")
    writer.add_tokenizer_pre("gpt-2")
    writer.add_token_list(tokens)
    writer.add_token_types(token_types)
    writer.add_token_merges(merges_list)

    if special_ids:
        if "<|pad|>" in special_ids:
            writer.add_pad_token_id(special_ids["<|pad|>"])
        if "<|bos|>" in special_ids:
            writer.add_bos_token_id(special_ids["<|bos|>"])
        if "<|eos|>" in special_ids:
            writer.add_eos_token_id(special_ids["<|eos|>"])
        if "<|unk|>" in special_ids:
            writer.add_unk_token_id(special_ids["<|unk|>"])

    # NINE-1 nao adiciona BOS/EOS automaticamente
    writer.add_add_bos_token(False)
    writer.add_add_eos_token(False)

    if verbose:
        _log(f"tokenizer: {len(tokens)} tokens, {len(merges_list)} merges, "
             f"ids especiais={special_ids}", True)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def convert(checkpoint: str, tokenizer: str, output: str,
            arch_name: str = "llama",
            ftype: Optional[int] = None,  # None -> inferido de dtype
            model_name: str = "NINE-1",
            dtype: str = "float16",
            verbose: bool = False) -> str:
    """
    Converte um checkpoint .pt do NINE-1 para GGUF compativel com llama.cpp.

    Args:
        checkpoint: caminho do .pt (formato: {"model": state_dict, "cfg": {...}}).
        tokenizer:  caminho do tokenizer.json do NINE-1.
        output:     caminho de saida .gguf.
        ftype:      file_type do gguf (1 = F16, 7 = Q8_0, ...).
    """
    if not os.path.exists(checkpoint):
        raise FileNotFoundError(checkpoint)
    if not os.path.exists(tokenizer):
        raise FileNotFoundError(tokenizer)

    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
    state = ckpt.get("model", ckpt)
    cfg = ckpt.get("cfg", ckpt.get("config", {}))
    if not isinstance(cfg, dict):
        cfg = {}

    n_layer = int(cfg.get("n_layer", 0)) or _infer_n_layer(state)
    n_embd = int(cfg.get("n_embd", 0)) or _infer_dim(state, "transformer.wte.weight")
    n_head = int(cfg.get("n_head", 8))
    n_kv_heads = int(cfg.get("n_kv_heads") or 0) or n_head
    block_size = int(cfg.get("block_size", 256))
    vocab_size = int(cfg.get("vocab_size", len(state.get("transformer.wte.weight", [[0]]))))
    mlp_ratio = float(cfg.get("mlp_ratio", 4.0))

    head_dim = n_embd // n_head if n_head else n_embd
    ffn = int(n_embd * mlp_ratio)
    arch_dtype = dtype

    # file_type do gguf: 0=F32, 1=F16 (inferido do dtype por padrao)
    if ftype is None:
        ftype = 1 if arch_dtype == "float16" else 0

    if n_layer <= 0:
        raise ValueError("nao foi possivel determinar n_layer")
    _log(f"config: n_layer={n_layer} n_embd={n_embd} n_head={n_head} "
         f"n_kv_heads={n_kv_heads} head_dim={head_dim} ffn={ffn} "
         f"vocab={vocab_size} block_size={block_size}", verbose)

    writer = GGUFWriter(path=None, arch=arch_name)

    # --- metadata geral -----------------------------------------------------
    writer.add_name(model_name)
    writer.add_quantization_version(2)
    writer.add_file_type(ftype)

    # --- hparams llama ------------------------------------------------------
    writer.add_context_length(block_size)
    writer.add_embedding_length(n_embd)
    writer.add_embedding_length_out(n_embd)
    writer.add_block_count(n_layer)
    writer.add_head_count(n_head)
    writer.add_head_count_kv(n_kv_heads)
    writer.add_rope_dimension_count(head_dim)
    writer.add_rope_freq_base(10000.0)          # NINE-1 usa theta=10000
    writer.add_layer_norm_rms_eps(1e-6)         # NINE-1 RMSNorm eps=1e-6
    writer.add_feed_forward_length(ffn)

    # --- tokenizer ----------------------------------------------------------
    tok_data = load_tokenizer_json(tokenizer)
    build_tokenizer_kv(writer, tok_data, verbose=verbose, special_ids=None)

    # --- tensores -----------------------------------------------------------
    mapped = map_tensor_names(state, n_layer)
    n_tied = 0
    for src, dst in mapped:
        if src not in state:
            continue
        if src == "lm_head.weight":
            # pesos atados ao embedding: llama.cpp detecta e usa o token_embd
            n_tied += 1
            continue
        add_llama_tensor(writer, dst, state[src], dtype=arch_dtype, verbose=verbose)

    if n_tied:
        _log(f"{n_tied} tensor(es) atado(s) omitido(s) (llama.cpp usa token_embd)", verbose)

    # Saida: header, kv e dados dos tensores
    out_path = Path(output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    writer.write_header_to_file(path=out_path)
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    size_mb = out_path.stat().st_size / (1024 * 1024)
    _log(f"salvo {out_path} ({size_mb:.2f} MiB)", verbose)
    return str(out_path)


def _infer_n_layer(state: Dict[str, torch.Tensor]) -> int:
    max_i = -1
    for k in state:
        if k.startswith("transformer.h.") and ".ln_1.weight" in k:
            try:
                max_i = max(max_i, int(k.split(".")[2]))
            except (IndexError, ValueError):
                continue
    return max_i + 1 if max_i >= 0 else 0


def _infer_dim(state: Dict[str, torch.Tensor], key: str) -> int:
    t = state.get(key)
    return int(t.shape[1]) if t is not None and t.dim() >= 2 else 0


# pequeno atalho de conveniencia (mantido para compat de chamadas antigas)
def add_source_hf_repo_if_available(writer, value):  # pragma: no cover
    writer.add_string("general.source", value)


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Converte checkpoint NINE-1 (.pt) para GGUF (arquitetura llama)")
    p.add_argument("checkpoint", help="checkpoint .pt do NINE-1")
    p.add_argument("--tok", required=True, help="tokenizer.json do NINE-1")
    p.add_argument("--out", required=True, help="arquivo .gguf de saida")
    p.add_argument("--name", default="NINE-1", help="general.name do gguf")
    p.add_argument("--ftype", type=int, default=None,
                   help="file_type gguf (1=F16, 0=F32); padrao: inferido de --dtype")
    p.add_argument("--dtype", default="float16", choices=["float16", "float32"],
                   help="dtype dos tensores no gguf")
    p.add_argument("--verbose", "-v", action="store_true")
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    convert(args.checkpoint, args.tok, args.out,
            model_name=args.name, ftype=args.ftype, dtype=args.dtype,
            verbose=args.verbose)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())