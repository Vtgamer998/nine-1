#!/usr/bin/env python3
"""
Verifica paridade numerica entre um checkpoint NINE-1 (.pt) e o GGUF exportado.

Para cada tensor do state dict, le o tensor correspondente do gguf, desfaz a
reversao de dimensoes e compara os valores com tolerancia do f16.

Uso:
    python scripts/verify_gguf_parity.py nine1-lite.pt --tok nine/data/tok.json \
        --gguf nine1-lite-f16.gguf
"""
from __future__ import annotations
import argparse
import os
import sys
from pathlib import Path
from typing import Dict, List, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "vendor" / "gguf-py"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import gguf  # type: ignore
import numpy as np
import torch

from nine.to_gguf_llama import TENSOR_MAP_STATIC, TENSOR_MAP_PER_LAYER


def read_gguf_tensors(path: str) -> Dict[str, np.ndarray]:
    r = gguf.GGUFReader(path)
    out: Dict[str, List[np.ndarray]] = {}
    for i, t in enumerate(r.tensors):
        data_torch = t.data
        # gguf reader returns torch tensor; numpy via .numpy() quando possivel
        try:
            arr = data_torch.numpy()
        except Exception:
            arr = np.array(data_torch)
        out[t.name] = arr
    return out


def _reversed(shape):
    return tuple(int(s) for s in reversed([int(_) for _ in shape]))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint")
    ap.add_argument("--tok", required=True)
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--tol", type=float, default=1e-3, help="tolerancia relativa (f16)")
    args = ap.parse_args()

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    state = ckpt.get("model", ckpt)
    cfg = ckpt.get("cfg", {})
    n_layer = int(cfg.get("n_layer", 0))

    r = gguf.GGUFReader(args.gguf)
    gg = {t.name: (t.shape, np.asarray(t.data)) for t in r.tensors}
    print(f"[parity] gguf: {len(gg)} tensores | ckpt: {len(state)} tensores | n_layer={n_layer}")

    mapped: List[Tuple[str, str]] = []
    for src, dst in TENSOR_MAP_STATIC.items():
        if src in state and src != "lm_head.weight":
            mapped.append((src, dst))
    for i in range(n_layer):
        pref = f"transformer.h.{i}."
        for src_suf, dst_suf in TENSOR_MAP_PER_LAYER.items():
            src = pref + src_suf
            if src in state:
                mapped.append((src, f"blk.{i}.{dst_suf}"))

    n_ok = n_bad = 0
    for src, dst in mapped:
        if dst not in gg:
            print(f"[FAIL] {dst}: ausente no gguf")
            n_bad += 1
            continue
        file_dims, got_raw = gg[dst]
        want = state[src].detach().to(torch.float32).numpy()
        file_dims = tuple(int(d) for d in file_dims)

        # O arquivo guarda as dims na ordem ggml (ne), isto e, o REVERSO do
        # torch. gguf-py ja desreverte em t.data; conferimos as duas coisas:
        #   1) file_dims == reversed(torch.shape)  (llama.cpp exige isso)
        #   2) t.data (ja revertido) == peso torch
        dims_ok = file_dims == tuple(reversed(want.shape))
        got = got_raw.astype(np.float32, copy=False)
        if dims_ok and got.shape != want.shape:
            # gguf-py pode devolver em outra ordem; alinha por reshape
            got = got.reshape(want.shape)
        scale = float(np.max(np.abs(want))) if want.size else 1.0
        diff = float(np.max(np.abs(want - got))) if got.shape == want.shape else float("inf")
        ok = dims_ok and got.shape == want.shape and diff <= max(args.tol, args.tol * max(1.0, scale))
        status = "ok " if ok else "BAD"
        print(f"[{status}] {dst:26s} torch={str(want.shape):16s} "
              f"gguf_dims={str(file_dims):16s} maxdiff={diff:.3e} dims_ok={dims_ok}")
        if ok:
            n_ok += 1
        else:
            n_bad += 1

    # tokenizer
    fields = {k: v.contents() for k, v in r.fields.items()}
    n_tok = len(fields.get("tokenizer.ggml.tokens", []))
    n_merge = len(fields.get("tokenizer.ggml.merges", []))
    import json
    with open(args.tok, encoding="utf-8") as f:
        tok = json.load(f)
    vok = {int(k): v for k, v in tok.get("vocab", {}).items()}
    expect = [vok[i] for i in sorted(vok)]
    got_tokens = fields.get("tokenizer.ggml.tokens", [])
    tok_ok = list(got_tokens) == expect
    print(f"[{'ok ' if tok_ok else 'BAD'}] tokenizer tokens {len(got_tokens)}=={len(expect)}")
    print(f"[info ] tokenizer merges {n_merge} (esperado {len(tok.get('merges', {}))})")
    print(f"[info ] pre={fields.get('tokenizer.ggml.pre')} model={fields.get('tokenizer.ggml.model')}")

    print(f"\n[parity] tensores ok={n_ok} bad={n_bad} tokens_ok={tok_ok}")
    return 0 if (n_bad == 0 and tok_ok) else 1


if __name__ == "__main__":
    raise SystemExit(main())