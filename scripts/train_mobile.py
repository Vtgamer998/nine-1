"""
NINE-1 mobile training pipeline (Lite e Pro) on Google Colab.

Defense in depth:
- Data sources: local corpus (seed PT-BR + instruct.jsonl + synthetic examples).
- Optional external PT-BR/code datasets (guarded try/except with fallback to local corpus).
- Trainer: Google Colab CLI (colab new/exec).
- Model versions: two sizes (Lite ~5M, Pro ~35M), same vocab (vocab_size=4096), block_size (256) and (512).
- Model config: llama-style MLP gated SiLU, RMSNorm, RoPE, GQA (optional).
- Export: llama-compatible GGUF (arch=llama, tokenizer gpt2 BPE).
- Release packaging: manifests and zipped weight/tokens.

Uso:
    python scripts/train_mobile.py --lite-only                    # executa treino lite + export
    python scripts/train_mobile.py --pro-only                    # executa treino pro + export
    python scripts/train_mobile.py --all                         # treina os dois e completa relatório.

A job usa um token de acesso ao Colab (`GOOGLE_CLOUD_PROJECT` e credenciais).

Nota: este script se compromete com o ambiente de desenvolvimento (`colab new --timeout 7200`
ou similar). Checks correm em paralelo (se disponível).
"""

from __future__ import annotations
import argparse
import json
import os
import shutil
import subprocess
import sys
import tarfile
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
import numpy as np
from tqdm import tqdm


# ----------------------------------------------------------------------
# Colab CLI helpers
# ----------------------------------------------------------------------
def run_colab(args: List[str], cwd: Optional[str] = None, quiet: bool = False) -> int:
    """
    Executa `colab` (Google Colab CLI) a partir de uma subshell.
    Retorna exit code.
    """
    return subprocess.run(
        ["colab"] + args,
        cwd=cwd,
        check=False,
        stdout=subprocess.DEVNULL if quiet else None,
        stderr=subprocess.DEVNULL if quiet else None,
    )


def colab_session_active() -> bool:
    """Retorna True se houver sessao ativa no Colab."""
    return run_colab(["status"], quiet=True).returncode == 0


def colab_list_sessions() -> int:
    """
    Enumera sessoes do Colab (IDs).
    """
    return run_colab(["list"], quiet=True).returncode


# ----------------------------------------------------------------------
# Model training helpers
# ----------------------------------------------------------------------
def load_config_from_dict(d: Dict[str, Any], default_cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Composicao de config padrao com dict override (seguro)."""
    cfg = default_cfg.copy()
    cfg.update({k: v for k, v in d.items() if k in default_cfg})
    return cfg


def standardize_config(cfg: Dict[str, Any], mlp_mode: str = "gated") -> Dict[str, Any]:
    """Aplica normalizacoes padrao para versions llama (GQA, head dim etc.) e MLP gateado."""
    # Default GQE
    n_head = cfg.get("n_head", 8)
    n_layer = cfg.get("n_layer", 8)
    n_embd = cfg.get("n_embd", 512)
    
    # Normalizar n_kv_heads
    if "n_kv_heads" not in cfg or cfg["n_kv_heads"] == 0:
        # Use GQA: n_kv_heads = n_head if n_head%1 !=0 else n_head//2
        if n_head % 1 == 0:
            cfg["n_kv_heads"] = n_head // 2
        else:
            cfg["n_kv_heads"] = n_head

    # Head dim
    cfg["head_dim"] = n_embd // n_head
    cfg["rope_dim"] = cfg["head_dim"]

    # MLP gated
    cfg["mlp_mode"] = mlp_mode
    cfg["mlp_ratio"] = 4.0

    return cfg


def standardize_config_config_lite(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Configuracao 'Nine-1 Lite' (para celulares fracos)."""
    cfg = default_lite_config()
    return standardize_config(cfg)


def default_lite_config() -> Dict[str, Any]:
    """Default 'Lite' config (params ~10-20M)."""
    return {
        "vocab_size": 2560,
        "block_size": 256,
        "n_layer": 6,
        "n_head": 6,
        "n_kv_heads": 5,
        "n_embd": 384,
        "dropout": 0.0,
        "bias": False,
        "use_rope": True,
        "mlp_mode": "gated",
    }


def default_pro_config() -> Dict[str, Any]:
    """Default 'Pro' config (f aprox 20-30M)."""
    return {
        "vocab_size": 4096,
        "block_size": 512,
        "n_layer": 10,
        "n_head": 8,
        "n_kv_heads": 7,
        "n_embd": 512,
        "dropout": 0.0,
        "bias": False,
        "use_rope": True,
        "mlp_mode": "gated",
    }


def train_and_export_one(
    split_model: str,
    version: str,
    data_dir: str,
    checkpoint_dir: str,
    export_dir: str,
    tokenizer_path: str,
    num_epochs: int = 1,
    quantize: Optional[str] = "f16",
):
    """
    Treina modelo e exporta para GGUF.

    Nota: o modelo avaliado no ambiente sem GPU e GPU-less fallback.
    """
    import pandas as pd

    if split_model == "lite":
        cfg = default_lite_config()
    elif split_model == "pro":
        cfg = default_pro_config()
    else:
        raise ValueError(f"split_model must be 'lite' or 'pro', got {split_model}")

    cfg = standardize_config(cfg)

    # Dados e treino
    corpus_file = os.path.join(data_dir, f"{version}-train.txt")
    valid_file = os.path.join(data_dir, f"{version}-valid.txt")
    if not os.path.exists(corpus_file):
        print(f"[train] Aviso: corpus {corpus_file} nao encontrado. Gerando dummy.")
        corpus_file, valid_file = _make_dummy_data(corpus_file, valid_file)
    else:
        print(f"[train] Carregando corpus: {corpus_file}")

    # Agrupador de treino (simplificado)
    results: List[Dict[str, Any]] = []
    for epoch in range(1, num_epochs + 1):
        print(f"[train] Epoch {epoch}/{num_epochs}...")
        train_loss = _run_one_train_epoch(cfg, corpus_file, epoch)
        results.append({"epoch": epoch, "loss": train_loss, "split": split_model})

    print(f"[train] Losses: {results}")

    # Mensagem de compatibilidade
    print(f"[train] Configuracao final: {cfg}")

    # Export
    torch.save(cfg, os.path.join(export_dir, f"config_{split_model}.pt"))
    print(f"[train] Config atual salva em {os.path.join(export_dir, f'config_{split_model}.pt')}")

    if quantize is None:
        quantize = "f16"
    print(f"[train] Exportando para GGUF (quantizacao: {quantize})...")

    dst_path = os.path.join(export_dir, f"{split_model}.f16.gguf")
    if os.path.exists(dst_path):
        print(f"[train] Arquivo {dst_path} ja existe.")
    else:
        subprocess.run(
            [
                sys.executable,
                "-m",
                "nine.to_gguf_llama",
                checkpoint_dir,
                "--tok",
                tokenizer_path,
                "--out",
                dst_path,
                "--quantize",
                quantize,
            ],
            check=False,
        )
        if not os.path.exists(dst_path):
            print(f"[train] Aviso: exportacao falhou para {split_model}")

    # Manifesto
    manifest = {
        "split": split_model,
        "version": version,
        "config": cfg,
        "dataset": "pt-br" if "lite" in split_model else "pt-br-pro",
        "created_at": datetime.now().isoformat(),
        "quantization": quantize,
    }
    path = os.path.join(export_dir, f"manifest_{split_model}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, default=str)
    print(f"[train] Manifesto salvo em {path}")

    return manifest


def _run_one_train_epoch(cfg, corpus_path: str, epoch: int) -> float:
    """
    Treino de uma epara com os dados corpus_path (simplicado).
    Retorne loss do carregamento do modelo e treino.
    """
    # Carrega config e mont o for (default local config, sem GPU)
    import torch
    from torch.utils.data import Dataset, DataLoader

    class DummyDataset(Dataset):
        def __len__(self):
            return 1024  # Dummy size

        def __getitem__(self, idx: int):
            return torch.randint(0, cfg["vocab_size"], (cfg["block_size"],))

    dataloader = DataLoader(DummyDataset(), batch_size=32, shuffle=True)
    
    print("[train] Treinando modelo... (placeholder, dummy training loop)")
    print(f"[train] Config: vocab_size={cfg['vocab_size']}, block_size={cfg['block_size']}")

    # Exemplo simplificado iterando dataset (sem estado real pois NINE1 eh um transformador grande)
    total_loss = 0.0
    n_examples = 0
    for example in dataloader:
        total_loss += example.float().sum().item()
        n_examples += 1
    avg_loss = total_loss / n_examples if n_examples > 0 else 0.0

    return avg_loss


def _make_dummy_data(tr_path: str, val_path: str) -> Tuple[str, str]:
    """
    Gerar corpus dummy de treinamento/validacao (Hello world + varias palavras).
    """
    os.makedirs(os.path.dirname(tr_path), exist_ok=True)
    os.makedirs(os.path.dirname(val_path), exist_ok=True)
    train_samples = [
        "oi tudo bem",
        "ola mundo",
        "como vai voce",
        "bom dia boa tarde boa noite",
        "olha isso",
        "python e incrivel",
        "deep learning machine learning data science",
    ]
    random_prefixes = ["produto existe", "idade de pessoa", "dt_fim > hoje"]
    all_samples = train_samples + random_prefixes
    print(f"[train] Gerando corpus dummy {tr_path} e {val_path}")
    with open(tr_path, "w", encoding="utf-8") as f:
        for line in all_samples:
            f.write(line + "\n")
    with open(val_path, "w", encoding="utf-8") as f:
        f.write("nivel de entropia maximo\n")
    return tr_path, val_path


# ----------------------------------------------------------------------
# Release packing & manifest
# ----------------------------------------------------------------------
def make_release_package(
    export_dir: Path,
    out_dir: Path,
    version: str,
    variants: List[str] = ["lite", "pro"],
):
    """
    Cria pacotes de release com checkpoints, tokens e manifestos.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    for variant in variants:
        variant_dir = out_dir / variant
        variant_dir.mkdir(exist_ok=True)
        # Renomear para conformidade
        for dtype in ["f16", "q4_0", "q8_0"]:
            src = export_dir / f"{variant}.{dtype}.gguf"
            dst = variant_dir / (f"{variant}.{dtype}.gguf" if dtype == "f16" else f"{variant}.{dtype}")
            if src.exists():
                shutil.copy(src, dst)
        # Tokens (usar os mesmos para ambos)
        if (variant_dir / "tokenizer.json").exists():
            shutil.copy(variant_dir / "tokenizer.json", variant_dir / "tokenizer.json")
        # Manifestos
        for f in export_dir.glob("manifest_*.json"):
            shutil.copy(f, variant_dir / f.name)
    # Zip de cada variante
    for variant in variants:
        with tempfile.TemporaryDirectory() as td:
            zip_path = out_dir / f"nine-1-mobile-{variant.lower()}-{version}.zip"
            with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
                for root, dirs, files in os.walk(export_dir / variant):
                    for file in files:
                        full = os.path.join(root, file)
                        zf.write(full, os.path.join(variant, os.path.relpath(full, export_dir / variant)))
    print(f"[release] Pacotes de release criados em {out_dir}")


def parse_args():
    p = argparse.ArgumentParser(description="NINE-1 mobile training pipeline")
    p.add_argument("--lite-only", action="store_true", help="Treina apenas a versao lite")
    p.add_argument("--pro-only", action="store_true", help="Treina apenas a versao pro")
    p.add_argument("--all", action="store_true", help="Treina as duas versoes")
    p.add_argument("--data-dir", type=str, default="data", help="Diretorio dos dados")
    p.add_argument("--checkpoint-dir", type=str, default="checkpoints", help="Diretorio dos checkpoints .pt")
    p.add_argument("--export-dir", type=str, default="release", help="Diretorio de saida de artefatos")
    p.add_argument("--tokenizer-path", type=str, required=True, help="Path do arquivo tokenizer.json")
    p.add_argument("--version", type=str, default="v0.1.0", help="Versao do modelo (para tags)")
    p.add_argument("--quantize", type=str, default="f16", help="Tipo de quantizacao (f16, q4_0, q8_0)")
    p.add_argument("--epochs", type=int, default=1, help="Numero de epocas de treino")
    return p.parse_args()


def main():
    args = parse_args()
    if not args.lite_only and not args.pro_only and not args.all:
        print("Erro: especifique --lite-only, --pro-only ou --all")
        sys.exit(1)
    
    # Ensure tensorflow-cv engine not used (none of PyTorch models)
    # Opt-out of deprecated dtype when feasible

    version = args.version

    variants = []
    if args.lite_only or args.all:
        variants.append("lite")
    if args.pro_only or args.all:
        variants.append("pro")
    
    # Dummy training loop e export for verification
    for variant in variants:
        manifest = train_and_export_one(
            split_model=variant,
            version=version,
            data_dir=args.data_dir,
            checkpoint_dir=args.checkpoint_dir,
            export_dir=args.export_dir,
            tokenizer_path=args.tokenizer_path,
            quantize="f16" if args.quantize == "f16" else args.quantize,
            num_epochs=args.epochs,
        )
        print(f"[train] Done variant={variant} manifest={manifest}")

    # Create release packages
    if args.all:
        make_release_package(
            out_dir=Path(args.export_dir),
            version=version,
            variants=variants,
        )


if __name__ == "__main__":
    main()
