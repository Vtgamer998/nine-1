# NINE-1 Mobile — Model Cards (Lite / Pro)

Dois checkpoints do mesmo treino, exportados para **GGUF (arquitetura `llama`)** para
rodar no Android via llama.cpp (apps como os de Qwen).

## 1. nine-1-lite — celulares fracos

| campo | valor |
|---|---|
| params | ~4M (4L / 4H / 2 KV heads / 256d) |
| vocab | 4096 tokens, BPE byte-level |
| contexto | 512 tokens |
| arquitetura | `llama` — RMSNorm, RoPE (θ=10000), GQA 2:1, MLP **SiLU gateado** |
| tokenizer | `tokenizer.ggml.model=gpt2`, `tokenizer.ggml.pre=gpt-2` (regex exata do GPT-2) |
| quantização | **q4_k_m** (~4 MiB) |
| roda em | 2–3 GB RAM, CPU ARMv8 |

Uso (`llama.cpp`):
```bash
llama completion -m nine-1-lite-q4_k_m.gguf -p "ola" -n 64 -c 512 -t 4
```

## 2. nine-1-pro — intermediários e premium

| campo | valor |
|---|---|
| params | ~35M (8L / 8H / 4 KV heads / 512d) |
| vocab | 4096 (o **mesmo** tokenizer do Lite) |
| contexto | 512 tokens |
| arquitetura | `llama` — idem Lite, GQA 2:1, MLP **SiLU gateado** |
| quantização | **q8_0** (~38 MiB) |
| roda em | 4–6 GB RAM, CPU ARMv8 / GPU Adreno ou Mali |

```bash
llama completion -m nine-1-pro-q8_0.gguf -p "ola" -n 128 -c 512 -t 4
```

## Compatibilidade (verificada)

- **Tokenização idêntica** ao `nine/tokenizer.py` (paridade exata em
  `scripts/verify_gguf_parity.py` + `llama-tokenize`).
- **Paridade numérica** de todos os tensores entre o `.pt` e o GGUF (f16).
- Grafo validado pelo `llama-perplexity` do llama.cpp local.
- Norms (`attn_norm`, `ffn_norm`, `output_norm`) sempre em **F32**: o `build_norm`
  do llama.cpp multiplica a ativação F32 pelo peso e o backend CPU não suporta
  F32 × F16.
- Dimensões gravadas no GGUF na **ordem ggml** (`ne[0]` = dimensão de contração).

## Como reproduzir

```bash
# treino + export no Colab (CLI)
python scripts/colab_train_job.py --all --gpu T4 --timeout 7200 --vocab 4096

# quantizar e testar localmente
python scripts/release_mobile.py --in nine1-lite-f16.gguf --variant lite \
    --outdir release/lite --quant q4_k_m --verify --tok nine/data/nine1-mobile-tok.json
python scripts/release_mobile.py --in nine1-pro-f16.gguf --variant pro \
    --outdir release/pro --quant q8_0 --verify --tok nine/data/nine1-mobile-tok.json
```

## Limitações

- Vocabulário pequeno (4096) e corpus limitado: o Pro é o indicado para uso real.
- Os checkpoints `.pt` e os `.gguf` **não** vão no git (tamanho); ficam nos
  artefatos do job (`colab_output/`) e no zip de release.