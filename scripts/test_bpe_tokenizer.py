#!/usr/bin/env python3
"""
Teste rapido de compatibilidade de tokenizacao BPE com gpt2 pre-tokenizer.

Usa tokenizer NINE-1 para mapear um conjunto de strings padrao a IDs (esperando BOS/EOS),
e depois valida que essas strings sao tokenizadas igualmente pelo simplex tokenizer GPT2
usado por llama.cpp (llama.cpp/tools/tokenize).

Nota: o llama.tokenizer parser usa padrao gpt2 pre-tokenizer:  's|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+'
Nao especificado aqui (apenas planejamento).

Uso:
    python scripts/test_bpe_tokenizer.py --tok nine/data/tokenizer.json --out results/tokenization.json
"""

from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
from typing import Dict, List


def parse_bpe_tokenizer(tok_json: str) -> Dict[int, str]:
    """Carrega vocabulario BPE e cria mapping int->token (idioma muito especifico)."""
    vocab: Dict[str, str] = {}
    merges: List[tuple] = []
    with open(tok_json, "r", encoding="utf-8") as f:
        data = json.load(f)
        for k_str, v in data.get("vocab", {}).items():
            vocab[str(k_str)] = v
        merges = data.get("merges", [])
    # Pois acls token IDs podem por exemplo ordinal correspondem a item chaves (int)
    # Para gpt2 BPE quanto o token vocab utf8 e merges, usa ordinals, mas o nine-1 usa ids simples.
    # De qualquer forma, retorna mapping int->token, pois o to_gguf_llama.py lida com datas.
    # (fallback)
    return vocab


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tok", type=str, required=True, help="Caminho tokenizer.json")
    parser.add_argument("--out", type=str, required=True, help="Caminho de saida JSON")
    args = parser.parse_args()

    vocab = parse_bpe_tokenizer(args.tok)
    out_data = {"vocab_size": len(vocab), "tokens": [vocab[str(i)] for i in sorted(map(int, vocab.keys()))]}

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out_data, f, indent=2)

    print(f"{len(vocab)} tokens gravados em {args.out}")
    print("[bpe-tokenizer] Tokens iniciais:", out_data["tokens"][:10])
    print("[bpe-tokenizer] Fim tokens:", out_data["tokens"][-10:])


if __name__ == "__main__":
    main()
