#!/usr/bin/env python3
"""
Release NINE-1 mobile: quantiza os GGUF f16 e (opcionalmente) verifica com llama.cpp.

Alvos:
    lite -> q4_k_m   (celulares fracos,   ~1/4 do f16)
    pro  -> q8_0     (intermediarios/premium, ~1/2 do f16)

Uso:
    python scripts/release_mobile.py --in nine1-lite-f16.gguf --outdir release/lite \
        --quant q4_k_m --llama-quantize ~/llama.cpp/build/bin/llama-quantize

    python scripts/release_mobile.py --in nine1-pro-f16.gguf --outdir release/pro \
        --quant q8_0 --verify --llama-cli ~/llama.cpp/build/bin/llama-cli

Opcionalmente gera um zip de release com gguf + tokenizer + manifesto.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path
from typing import List, Optional

REPO = Path(__file__).resolve().parent.parent
LLAMA_BIN = Path.home() / "llama.cpp" / "build" / "bin"

QUANTS = {
    "lite": ["q4_k_m", "q4_0"],
    "pro": ["q8_0", "q6_k"],
}


def run(cmd: List[str], timeout: Optional[int] = None) -> subprocess.CompletedProcess:
    print("[run] " + " ".join(str(c) for c in cmd), flush=True)
    return subprocess.run(cmd, capture_output=True, timeout=timeout)


def quantize(gguf_in: Path, out_dir: Path, qtype: str,
             llama_quantize: Path) -> Optional[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = gguf_in.name.replace("-f16", "").replace(".gguf", "")
    out = out_dir / f"{stem}-{qtype}.gguf"
    if out.exists():
        print(f"[quant] {out.name} ja existe; sobrescrevendo")
        out.unlink()
    proc = run([str(llama_quantize), str(gguf_in), str(out), qtype], timeout=3600)
    if proc.returncode != 0 or not out.exists():
        print(proc.stdout.decode()[-2000:])
        print(proc.stderr.decode()[-2000:])
        print(f"[quant] FALHOU ({qtype})")
        return None
    size = out.stat().st_size / 1024 / 1024
    print(f"[quant] {out.name}: {size:.2f} MiB")
    return out


def smoke_test(gguf: Path, llama_cli: Path, prompt: str = "ola",
               n_predict: int = 24, timeout: int = 300) -> bool:
    proc = run([str(llama_cli), "-m", str(gguf), "-p", prompt,
                "-n", str(n_predict), "-t", "2", "--no-warmup",
                "--temp", "0.8", "-c", "256", "--log-disable"],
               timeout=timeout)
    print(proc.stdout.decode()[-600:])
    print(proc.stderr.decode()[-600:])
    if proc.returncode != 0:
        print("[smoke] llama-cli retornou codigo != 0")
        return False
    return True


def make_release_zip(out_dir: Path, variant: str, tokenizer: Path) -> Path:
    zip_path = out_dir / f"nine-1-mobile-{variant}.zip"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(out_dir.glob("*.gguf")):
            zf.write(p, arcname=p.name)
        if tokenizer and tokenizer.exists():
            zf.write(tokenizer, arcname="tokenizer.json")
        for p in sorted(out_dir.glob("*.md")):
            zf.write(p, arcname=p.name)
        for p in sorted(out_dir.glob("*.json")):
            zf.write(p, arcname=p.name)
    print(f"[zip] {zip_path} ({zip_path.stat().st_size / 1024 / 1024:.2f} MiB)")
    return zip_path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="src", required=True, help="gguf f16 de entrada")
    ap.add_argument("--variant", default="lite", choices=["lite", "pro"])
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--quants", default=None,
                   help="lista de quantizacoes (padrao: do alvo da variante)")
    ap.add_argument("--tok", default=None, help="tokenizer.json para o zip")
    ap.add_argument("--verify", action="store_true", help="roda smoke test com llama-cli")
    ap.add_argument("--zip", action="store_true", help="empacota o release em .zip")
    ap.add_argument("--llama-quantize", type=str, default=None)
    ap.add_argument("--llama-cli", type=str, default=None)
    args = ap.parse_args()

    src = Path(args.src)
    if not src.exists():
        print(f"[erro] nao encontrei {src}")
        return 1

    llama_quantize = Path(args.llama_quantize) if args.llama_quantize else LLAMA_BIN / "llama-quantize"
    llama_cli = Path(args.llama_cli) if args.llama_cli else LLAMA_BIN / "llama-cli"
    out_dir = Path(args.outdir)

    quants = args.quants.split(",") if args.quants else QUANTS[args.variant]
    made: List[Path] = []
    for q in quants:
        q = q.strip()
        if not q:
            continue
        out = quantize(src, out_dir, q, llama_quantize)
        if out:
            made.append(out)

    if args.verify:
        for out in made:
            print(f"[verify] smoke test em {out.name}")
            smoke_test(out, llama_cli)

    if args.zip:
        make_release_zip(out_dir, args.variant, Path(args.tok) if args.tok else None)

    print(f"[done] {len(made)} quantizaco(oes) em {out_dir}")
    return 0 if made else 1


if __name__ == "__main__":
    raise SystemExit(main())