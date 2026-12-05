#!/usr/bin/env python3
"""
Script remoto de treino NINE-1 mobile, executado pela VM do Colab.

Preparado para ser rodado via:
    colab exec --session nine-1-mobile --file /content/train_mobile_colab.py \
        --variants lite,pro --epochs 1 --vocab 4096 --block-size 512

Ele:
  1. Descompacta o tarball do repo em /content/nine-1.
  2. Prepara corpus (seed PT-BR + instruct + codigo Python do repo).
  3. Treina o tokenizer BPE com regex GPT-2 exato (llama.cpp compativel).
  4. Treina as variantes Lite e Pro (MLP gateado SiLU, RMSNorm, RoPE, GQA).
  5. Exporta checkpoints .pt e GGUF f16 (arquitetura llama).
  6. Escreve manifestos e um zip de release em /content/nine-1/artifacts.

Variantes:
  lite: 4L / 4H / 256d  (~4M params, ~4 MiB q4_k_m)
  pro : 8L / 8H / 512d (~35M params, ~40 MiB q8_0)

Uso direto (para testar localmente):
    python scripts/train_mobile_colab.py --variants lite --epochs 1
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path
from typing import Dict, List, Optional

REPO = Path("/content/nine-1") if Path("/content").exists() else Path(__file__).resolve().parent.parent
ARTIFACTS = REPO / "artifacts"
DATA_DIR = REPO / "nine" / "data"

LITE = dict(n_layer=4, n_head=4, n_kv_heads=2, n_embd=256, mlp_ratio=4.0)
PRO = dict(n_layer=8, n_head=8, n_kv_heads=4, n_embd=512, mlp_ratio=4.0)

VARIANTS = {"lite": LITE, "pro": PRO}


def log(msg: str) -> None:
    print(f"[ninemobile] {msg}", flush=True)


# ---------------------------------------------------------------------------
# Setup
# ---------------------------------------------------------------------------

def is_colab() -> bool:
    try:
        import google.colab  # noqa: F401
        return True
    except Exception:
        return False


def unpack_repo() -> None:
    """Descompacta o tarball no Colab. Idempotente via marker."""
    marker = REPO / ".unpacked_ok"
    if marker.exists():
        log(f"repo ja descompactado ({REPO}); reutilizando")
        return
    tar = Path("/content") / "nine-1-mobile.tar.gz"
    if not tar.exists():
        log(f"tarball nao encontrado em {tar}; usando repo existente")
        return
    REPO.mkdir(parents=True, exist_ok=True)
    shutil.rmtree(REPO, ignore_errors=True)
    shutil.unpack_archive(tar, REPO)
    marker.write_text("ok")
    log(f"repo descompactado em {REPO}")


def pip(*pkgs: str) -> None:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *pkgs],
                   check=False)


# ---------------------------------------------------------------------------
# Corpus
# ---------------------------------------------------------------------------

def prepare_corpus(vocab: int, block_size: int) -> Path:
    """
    Monta corpus de treino a partir do repo:
      - seeds PT-BR (nine/data/seed/*.py)
      - instruct seed (nine/data/instruct_seed.py)
      - codigo Python do repo (nine/*.py, scripts/)

    Retorna o caminho do .bin tokenizado.
    """
    # prep_data rejeita paths absolutos (protecao contra path traversal),
# entao usamos caminhos relativos e rodamos com cwd=REPO.
    paths = ["nine/data/seed", "nine/data/instruct_seed.py",
             "nine", "scripts", "app.py"]
    found = [p for p in paths if (REPO / p).exists()]
    if not found:
        raise FileNotFoundError(f"nenhum caminho de corpus encontrado: {paths}")

    bin_out = DATA_DIR / "corpus-mobile.bin"
    tok_out = DATA_DIR / "nine1-mobile-tok.json"

    cmd = [sys.executable, "-m", "nine.prep_data",
           "--paths", *found,
           "--out", "nine/data/corpus-mobile.txt",
           "--train_bpe", "--vocab", str(vocab),
           "--pattern", "gpt2",
           "--tok_out", "nine/data/nine1-mobile-tok.json",
           "--bin_out", "nine/data/corpus-mobile.bin"]
    log(f"preparando corpus: {' '.join(cmd)}")
    proc = subprocess.run(cmd, capture_output=True, cwd=REPO)
    if proc.returncode != 0:
        log(proc.stdout.decode()[-2000:])
        log(proc.stderr.decode()[-2000:])
        raise RuntimeError("prep_data falhou")
    log(proc.stdout.decode()[-800:])
    if not bin_out.exists():
        raise FileNotFoundError(bin_out)
    return bin_out


# ---------------------------------------------------------------------------
# Treino
# ---------------------------------------------------------------------------

def train_variant(variant: str, bin_path: Path, vocab: int, block_size: int,
                  epochs: int, use_gpu: bool, max_iters: Optional[int] = None) -> Path:
    """Treina uma variante e retorna o checkpoint .pt."""
    cfg = VARIANTS[variant]
    out = DATA_DIR / f"nine1-{variant}.pt"

    device = "cuda" if use_gpu else "cpu"
    batch = 32 if use_gpu else 16
    if max_iters is None:
        max_iters = 1200 if variant == "lite" else 2500
        if epochs != 1:
            max_iters = max(200, max_iters // max(1, epochs))

    cmd = [sys.executable, "-m", "nine.train",
           "--data", str(bin_path),
           "--vocab", str(vocab),
           "--block_size", str(block_size),
           "--n_layer", str(cfg["n_layer"]),
           "--n_head", str(cfg["n_head"]),
           "--n_kv_heads", str(cfg["n_kv_heads"]),
           "--n_embd", str(cfg["n_embd"]),
           "--mlp_mode", "gated",
           "--batch_size", str(batch),
           "--max_iters", str(max_iters),
           "--device", device,
           "--out", str(out)]
    log(f"treinando '{variant}': {' '.join(cmd)}")
    started = time.time()
    proc = subprocess.run(cmd, capture_output=True, cwd=REPO)
    elapsed = time.time() - started
    if proc.returncode != 0:
        log(proc.stdout.decode()[-2000:])
        log(proc.stderr.decode()[-2000:])
        raise RuntimeError(f"treino de '{variant}' falhou")
    log(f"'{variant}' terminado em {elapsed / 60:.1f} min -> {out}")
    return out


def export_gguf(ckpt: Path, variant: str, tokenizer: Path) -> Path:
    out = ARTIFACTS / f"nine-1-{variant}-f16.gguf"
    cmd = [sys.executable, "-m", "nine.to_gguf_llama",
           str(ckpt), "--tok", str(tokenizer),
           "--out", str(out), "--name", f"NINE-1 {variant.upper()}",
           "--ftype", str(1)]
    log(f"exportando gguf para '{variant}': {' '.join(cmd)}")
    proc = subprocess.run(cmd, capture_output=True, cwd=REPO)
    if proc.returncode != 0:
        log(proc.stdout.decode()[-2000:])
        log(proc.stderr.decode()[-2000:])
        raise RuntimeError(f"exportacao gguf de '{variant}' falhou")
    log(f"gguf salvo: {out} ({out.stat().st_size / 1024 / 1024:.2f} MiB)")
    return out


# ---------------------------------------------------------------------------
# Release
# ---------------------------------------------------------------------------

def write_manifest(variant: str, ckpt: Path, gguf: Path, tokenizer: Path,
                   vocab: int, block_size: int, duration: float) -> Path:
    cfg = VARIANTS[variant]
    manifest = {
        "model": "nine-1",
        "variant": variant,
        "target": "celulares fracos" if variant == "lite" else "celulares intermediarios/premium",
        "architecture": "llama",
        "mlp_mode": "gated",
        "tokenizer": "gpt2 BPE (pre-tokenizer identico ao nativo do llama.cpp)",
        "vocab_size": vocab,
        "block_size": block_size,
        "n_layer": cfg["n_layer"],
        "n_head": cfg["n_head"],
        "n_kv_heads": cfg["n_kv_heads"],
        "n_embd": cfg["n_embd"],
        "checkpoint": ckpt.name,
        "gguf_f16": gguf.name,
        "gguf_f16_mib": round(gguf.stat().st_size / 1024 / 1024, 2),
        "quantize_target": "q4_k_m" if variant == "lite" else "q8_0",
        "train_minutes": round(duration / 60, 1),
    }
    path = ARTIFACTS / f"manifest-{variant}.json"
    path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
    log(f"manifesto: {path}")
    return path


def make_zip() -> Path:
    zip_path = ARTIFACTS / "nine-1-mobile-release.zip"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(ARTIFACTS.glob("*")):
            if p.name == zip_path.name:
                continue
            zf.write(p, arcname=p.name)
    log(f"release zip: {zip_path} ({zip_path.stat().st_size / 1024 / 1024:.2f} MiB)")
    return zip_path


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Treino remoto NINE-1 mobile no Colab")
    p.add_argument("--variants", type=str, default="lite,pro")
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--vocab", type=int, default=4096)
    p.add_argument("--block_size", type=int, default=512)
    p.add_argument("--max-iters", type=int, default=None,
                   help="sobrescreve max_iters por variante (teste rapido)")
    return p.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    debug_log = ARTIFACTS / "colab-debug.log"
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    with open(debug_log, "a", encoding="utf-8") as dbg:
        dbg.write(f"--- inicio {time.strftime('%H:%M:%S')} argv={argv or sys.argv[1:]}\n")

    def dbg(msg: str) -> None:
        with open(debug_log, "a", encoding="utf-8") as fh:
            fh.write(msg + "\n")
        log(msg)

    variants = [v.strip() for v in args.variants.split(",") if v.strip()]
    if not variants:
        print("[erro] --variants vazio")
        return 2

    log(f"repo={REPO} colab={is_colab()}")
    unpack_repo()
    sys.path.insert(0, str(REPO))

    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    tokenizer = DATA_DIR / "nine1-mobile-tok.json"

    if not tokenizer.exists():
        prepare_corpus(args.vocab, args.block_size)
    else:
        log(f"reaproveitando tokenizer existente: {tokenizer}")

    use_gpu = False
    try:
        import torch
        use_gpu = torch.cuda.is_available()
    except Exception:
        pass
    log(f"torch cuda disponivel: {use_gpu}")

    # O .bin pode nao ter sido enviado no tarball: so confia no tokenizer se o
    # .bin tambem existir.
    bin_path = DATA_DIR / "corpus-mobile.bin"
    if not bin_path.exists():
        log(f"corpus .bin ausente; preparando ({bin_path})")
        prepare_corpus(args.vocab, args.block_size)
    elif not tokenizer.exists():
        prepare_corpus(args.vocab, args.block_size)

    produced: List[Path] = []
    for variant in variants:
        if variant not in VARIANTS:
            log(f"variante desconhecida, pulando: {variant}")
            continue
        started = time.time()
        ckpt = train_variant(variant, bin_path,
                             args.vocab, args.block_size,
                             args.epochs, use_gpu, max_iters=args.max_iters)
        gguf = export_gguf(ckpt, variant, tokenizer)
        write_manifest(variant, ckpt, gguf, tokenizer,
                       args.vocab, args.block_size, time.time() - started)
        produced += [ckpt, gguf]

    # copia tokenizer + checkpoints para artifacts
    for src in [tokenizer, *[p for p in produced if p.suffix == ".pt"]]:
        dst = ARTIFACTS / src.name
        shutil.copy2(src, dst)
        log(f"copiado: {dst}")
    make_zip()
    log("finalizado. artefatos em " + str(ARTIFACTS))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())