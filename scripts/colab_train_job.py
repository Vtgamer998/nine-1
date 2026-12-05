#!/usr/bin/env python3
"""
Orquestrador do treino NINE-1 mobile no Google Colab via CLI.

Fluxo:
  1. Empacota o repo em tarball (sem .git/artefatos).
  2. Cria uma sessao Colab (`colab new`), com GPU T4 (fallback CPU).
  3. Sobe o tarball e o script remoto.
  4. Roda o treino (Lite e/ou Pro) com `colab exec`.
  5. Baixa os artefatos (checkpoints .pt, gguf f16, tokenizer, manifestos).
  6. Para a sessao.

Uso:
    python scripts/colab_train_job.py --all --timeout 7200
    python scripts/colab_train_job.py --lite-only --num-epochs 1
    python scripts/colab_train_job.py --pro-only --gpu t4 --session nine-1-mobile

Notas:
  - `colab exec --timeout` exige segundos; o treino longo precisa de timeout grande.
  - Use --reuse para criar a sessao com nome fixo e poder reconectar.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path
from typing import List, Optional, Sequence

REPO_ROOT = Path(__file__).resolve().parent.parent
SESSION = "nine-1-mobile"
REMOTE_DIR = "/content/nine-1"
TARBALL = "nine-1-mobile.tar.gz"


# ---------------------------------------------------------------------------
# Subprocess helpers
# ---------------------------------------------------------------------------

def run(cmd: Sequence[str], quiet: bool = False, timeout: Optional[int] = None
        ) -> subprocess.CompletedProcess:
    """Roda comando e imprime; retorna CompletedProcess."""
    printable = " ".join(str(c) for c in cmd)
    if not quiet:
        print(f"[run] {printable}")
    try:
        proc = subprocess.run(list(cmd), capture_output=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        print(f"[run] TIMEOUT apos {timeout}s: {printable}")
        raise
    return proc


def run_colab(args: Sequence[str], quiet: bool = False,
              timeout: Optional[int] = None) -> subprocess.CompletedProcess:
    return run(["colab", *args], quiet=quiet, timeout=timeout)


def show(proc: subprocess.CompletedProcess, max_chars: int = 3000) -> None:
    for stream in (proc.stdout, proc.stderr):
        if not stream:
            continue
        text = stream.decode("utf-8", "replace") if isinstance(stream, bytes) else stream
        text = text.strip()
        if text:
            print(text[:max_chars] + ("..." if len(text) > max_chars else ""))


# ---------------------------------------------------------------------------
# Tarball
# ---------------------------------------------------------------------------

def make_tarball(dest: Path, exclude: Sequence[str] = ()) -> Path:
    """Cria tarball do repo (sem .git, caches, artefatos)."""
    if dest.exists():
        dest.unlink()
    exclude_dirs = {".git", "__pycache__", ".mypy_cache", ".pytest_cache",
                    "build", "results", "colab_output"}
    exclude_dirs.update(exclude)
    n = 0
    with tarfile.open(dest, "w:gz", compresslevel=6) as tar:
        for path in sorted(REPO_ROOT.rglob("*")):
            rel_parts = set(path.relative_to(REPO_ROOT).parts)
            if rel_parts & exclude_dirs:
                continue
            if path.is_file():
                # arcname relativo ao repo: ao descompactar em /content/nine-1
                # reproduzimos exatamente a arvore do repo
                tar.add(path, arcname=str(path.relative_to(REPO_ROOT)), recursive=False)
                n += 1
    print(f"[tar] {dest} ({n} arquivos, {dest.stat().st_size / 1024 / 1024:.2f} MiB)")
    return dest


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------

# O CLI do Colab nao repassa argv para `colab exec --file`, entao geramos um
# runner com os argumentos embutidos e fazemos upload/exec dele.
RUNNER = '''#!/usr/bin/env python3
import runpy
import shutil
import sys
from pathlib import Path

REPO = Path("/content/nine-1")
tarball = Path("/content/nine-1-mobile.tar.gz")

# 1. descompacta o repo (idempotente: um marker evita re-descompactar)
MARKER = REPO / ".unpacked_ok"
if tarball.exists() and not MARKER.exists():
    shutil.rmtree(REPO, ignore_errors=True)
    shutil.unpack_archive(tarball, REPO)
    MARKER.write_text("ok")

# 2. roda o pipeline com os argumentos do job
sys.argv = [
    str(REPO / "scripts" / "train_mobile_colab.py"),
    "--variants", "{variants}",
    "--epochs", "{epochs}",
    "--vocab", "{vocab}",
    "--block_size", "{block_size}",
    "--max-iters", "{max_iters}",
]
runpy.run_path(str(REPO / "scripts" / "train_mobile_colab.py"),
               run_name="__main__")
'''


def colab_job(variants: List[str], timeout: float, gpu: Optional[str],
              session: str, num_epochs: int, vocab: int, block_size: int,
              reuse: bool, keep_session: bool,
              max_iters: Optional[int] = None) -> Path:
    if not variants:
        raise ValueError("nenhuma variante selecionada")
    remote_script = REPO_ROOT / "scripts" / "train_mobile_colab.py"
    if not remote_script.exists():
        raise FileNotFoundError(f"script remoto nao encontrado: {remote_script}")

    tarball = REPO_ROOT / TARBALL
    make_tarball(tarball)

    runner = REPO_ROOT / "runner_generated.py"
    runner.write_text(RUNNER.format(
        variants=",".join(variants),
        epochs=num_epochs,
        vocab=vocab,
        block_size=block_size,
        max_iters="" if max_iters is None else max_iters,
    ))

    # 1. sessao ----------------------------------------------------------------
    if reuse:
        existing = run_colab(["sessions"], quiet=True)
        show(existing, 1500)
    print(f"[colab] criando sessao '{session}' (gpu={gpu or 'cpu'})...")
    create_args = ["new", "--session", session]
    if gpu:
        create_args += ["--gpu", gpu]
    proc = run_colab(create_args, timeout=420)
    show(proc, 1500)
    if proc.returncode != 0:
        raise RuntimeError("falha ao criar sessao Colab")

    try:
        # 2. upload ------------------------------------------------------------
        # NOTA: `colab exec --file` le o arquivo LOCALMENTE e envia o codigo para
        # a VM, por isso o runner NAO e enviado: so o tarball do repo.
        uploads = (
            (tarball, "/content/" + TARBALL),
        )
        for local, remote in uploads:
            proc = run_colab(["upload", str(local), remote, "--session", session],
                            timeout=1200)
            show(proc, 1500)
            if proc.returncode != 0:
                raise RuntimeError(f"falha no upload de {local}")

        # 3. exec --------------------------------------------------------------
        cmd = ["exec", "--session", session,
               "--file", str(runner),
               "--timeout", str(int(timeout))]
        print(f"[colab] treinando {variants} (timeout {int(timeout)}s)...")
        proc = run_colab(cmd, timeout=int(timeout) + 600)
        show(proc, 6000)
        if proc.returncode != 0:
            print("[colab] AVISO: exec retornou codigo != 0")

        # 4. coleta ------------------------------------------------------------
        print("[colab] listando artefatos...")
        listing = run_colab(["ls", REMOTE_DIR, "--session", session], quiet=True)
        show(listing, 2000)

        out_dir = REPO_ROOT / "colab_output"
        out_dir.mkdir(parents=True, exist_ok=True)
        artifacts = [
            "nine-1-lite-f16.gguf", "nine-1-pro-f16.gguf",
            "nine1-lite.pt", "nine1-pro.pt",
            "nine1-mobile-tok.json",
            "manifest-lite.json", "manifest-pro.json",
            "colab-debug.log",
        ]
        for name in artifacts:
            remote = f"{REMOTE_DIR}/artifacts/{name}"
            local = out_dir / name
            proc = run_colab(["download", remote, str(local), "--session", session],
                            quiet=True, timeout=1200)
            if proc.returncode == 0 and local.exists():
                print(f"[dl] {name} ({local.stat().st_size / 1024:.1f} KiB)")
            else:
                print(f"[dl] indisponivel: {name}")
        return out_dir
    finally:
        runner.unlink(missing_ok=True)
        if not keep_session:
            print("[colab] encerrando sessao...")
            stop = run_colab(["stop", "--session", session], quiet=True, timeout=180)
            show(stop, 800)


# ---------------------------------------------------------------------------
# Argparse
# ---------------------------------------------------------------------------

def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Treino NINE-1 mobile no Colab CLI (checkpoints .pt + gguf)")
    p.add_argument("--lite-only", action="store_true", help="treina somente o Lite")
    p.add_argument("--pro-only", action="store_true", help="treina somente o Pro")
    p.add_argument("--all", action="store_true", help="treina Lite e Pro")
    p.add_argument("--variants", type=str, default="",
                   help="lista explicita, ex: lite,pro (sobrescreve as flags)")
    p.add_argument("--session", type=str, default=SESSION)
    p.add_argument("--timeout", type=float, default=7200,
                   help="timeout do colab exec, em segundos")
    p.add_argument("--gpu", type=str, default="T4",
                   help="variante de GPU (T4, L4, ...) ou vazio para CPU")
    p.add_argument("--num-epochs", type=int, default=1)
    p.add_argument("--vocab", type=int, default=4096)
    p.add_argument("--block-size", type=int, default=512)
    p.add_argument("--reuse", action="store_true",
                   help="busca sessao existente antes de criar")
    p.add_argument("--keep-session", action="store_true",
                   help="nao encerra a sessao ao terminar")
    p.add_argument("--max-iters", type=int, default=None,
                   help="sobrescreve max_iters por variante (teste rapido)")
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    if args.variants:
        variants = [v.strip() for v in args.variants.split(",") if v.strip()]
    else:
        variants = []
        if args.lite_only or args.all:
            variants.append("lite")
        if args.pro_only or args.all:
            variants.append("pro")
    if not variants:
        print("[erro] use --lite-only, --pro-only, --all ou --variants")
        return 2
    variants = [v for v in variants if v in ("lite", "pro")]

    colab_job(variants=variants, timeout=args.timeout,
              gpu=args.gpu or None, session=args.session,
              num_epochs=args.num_epochs, vocab=args.vocab,
              block_size=args.block_size, reuse=args.reuse,
              keep_session=args.keep_session, max_iters=args.max_iters)
    print("[done] artefatos em colab_output/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())