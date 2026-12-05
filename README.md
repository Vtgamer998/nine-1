# NINE-1

> **LLM de código e texto em PT-BR, escrito do zero em PyTorch puro.**
> Transformer decoder com RoPE + RMSNorm + GQA + MLP SiLU gateado, tokenizer BPE
> byte-level e treino em CPU/GPU — com **export para GGUF** (arquitetura `llama`)
> para rodar em apps Android via llama.cpp.

![status](https://img.shields.io/badge/status-alpha-orange)
![python](https://img.shields.io/badge/python-3.10+-blue)
![license](https://img.shields.io/badge/license-MIT-green)

O NINE-1 é um modelo de linguagem pequeno e auditável: do tokenizer ao GGUF que
roda no celular, tudo está neste repositório e em poucos milhares de linhas de
Python.

> **NINE-Music é um projeto separado.** As gerações de música `nine/music_*.py`,
> `music_ui.py` e `scripts/train_music.sh` neste checkout vêm de um fork
> musical; para o modelo de linguagem, ignore-os.

---

## O que tem aqui

- **Modelo** (`nine/model.py`): decoder Transformer em PyTorch puro
  - RoPE (θ=10000), RMSNorm pré-norm, GQA, MLP **SiLU gateado** (padrão llama)
  - pesos amarrados (embedding ↔ lm_head), KV cache na geração
  - sem dependência de `transformers`, `safetensors` ou aceleradores
- **Tokenizer** (`nine/tokenizer.py`): BPE byte-level treinável, com o
  **pre-tokenizer regex exato do GPT-2** (`pattern="gpt2"`) para casar 1:1 com
  o llama.cpp
- **Treino** (`nine/train.py`, `nine/prep_data.py`): corpus → BPE → `.bin` → loop
  de treino com warmup + cosine LR, validação e checkpoint do melhor modelo
- **Pós-treino** (`nine/finetune.py`, `nine/dpo_train.py`, `nine/fuse.py`):
  LoRA para instruct e merge de adaptadores
- **Export móvel** (`nine/to_gguf_llama.py`, `nine/to_gguf.py`, `nine/quantize.py`):
  checkpoint `.pt` → **GGUF** compatível com llama.cpp
- **Inferência** (`nine/cli.py`, `nine/webui*.py`): CLI e UI web

---

## Instalação

```bash
git clone https://github.com/Vtgamer998/nine-1
cd nine-1
pip install -r requirements.txt
```

No **Termux/Android** o PyTorch oficial não tem wheel; use os pacotes do sistema:

```bash
pkg install python-numpy python-torch
pip install typing_extensions sympy
```

Para o export GGUF o gguf-py já está vendido em `vendor/gguf-py` (não precisa
instalar nada).

---

## Uso rápido

### 1. Preparar corpus e tokenizer

```bash
# corre o BPE no corpus e gera corpus.bin (token IDs uint16)
python -m nine.prep_data \
    --paths nine/data/seed \
    --out nine/data/corpus.txt \
    --train_bpe --vocab 4096 --pattern gpt2 \
    --tok_out nine/data/tok.json \
    --bin_out nine/data/corpus.bin
```

`--pattern gpt2` é o que garante que o tokenizer vai casar exatamente com o
llama.cpp (veja [Compatibilidade](#compatibilidade-com-o-llamacpp)).

### 2. Treinar

```bash
python -m nine.train \
    --data nine/data/corpus.bin \
    --tok nine/data/tok.json \
    --out nine/data/nine1-base.pt \
    --vocab 4096 --block_size 512 \
    --n_layer 8 --n_head 8 --n_kv_heads 4 --n_embd 512 \
    --mlp_mode gated \
    --batch_size 32 --max_iters 3000 --lr 3e-4 \
    --device cuda      # ou cpu
```

Presets prontos em `nine/model.py`: `tiny_config()` (~10M), `small_config()`
(~30M) e `medium_config()` (~100M) — todos já com `mlp_mode="gated"`.

### 3. Gerar

```bash
python -m nine.cli \
    --ckpt nine/data/nine1-base.pt \
    --tok nine/data/tok.json \
    --mode instruct \
    --tokens 200 \
    "escreva uma funcao que inverta uma string em python"
```

### 4. Exportar para o celular (GGUF)

```bash
# f16
python -m nine.to_gguf_llama nine/data/nine1-base.pt \
    --tok nine/data/tok.json \
    --out nine1-f16.gguf --name "NINE-1" --verbose

# quantizar e testar
python scripts/release_mobile.py --in nine1-f16.gguf --variant lite \
    --outdir release/lite --quant q4_k_m --verify
```

O GGUF resultante roda em qualquer app Android baseado em llama.cpp, do mesmo
jeito que os modelos Qwen.

---

## Treino no Google Colab

O pipeline completo (corpus → BPE → treino → export GGUF) roda no Colab via CLI:

```bash
# cria a sessao com GPU T4, sobe o repo, treina e baixa os artefatos
python scripts/colab_train_job.py --all --gpu T4 --timeout 7200 --vocab 4096
```

Variações úteis:

| Comando | Efeito |
|---------|--------|
| `--lite-only` / `--pro-only` | treina só uma variante |
| `--variants lite,pro` | lista explícita |
| `--gpu T4` / `--gpu ""` | GPU T4 ou CPU |
| `--max-iters N` | limita iterações por variante (teste rápido) |
| `--keep-session` | mantém a sessão aberta para inspecionar |

O job gera em `colab_output/`: `nine-1-lite-f16.gguf`, `nine-1-pro-f16.gguf`,
os checkpoints `.pt`, o tokenizer e os manifestos.

### Variantes móveis

| Variante | Params | Alvo | Quant |
|----------|--------|------|-------|
| `lite` | ~4M (4L/4H/2 KV/256d) | celulares fracos | `q4_k_m` (~4 MiB) |
| `pro`  | ~35M (8L/8H/4 KV/512d) | intermediários/premium | `q8_0` (~38 MiB) |

---

## Compatibilidade com o llama.cpp

Para o GGUF carregar, quatro detalhes importam — todos verificados contra o
código-fonte do llama.cpp:

1. **MLP SiLU gateado** em vez de GELU — o loader `llama` só aceita
   `ffn_gate`/`ffn_up`/`ffn_down`.
2. **Pre-tokenizer GPT-2 exato** (`tokenizer.ggml.pre = "gpt-2"`). O regex
   anterior do projeto incluía strings, comentários e `_` em palavras, o que
   divergia do llama.cpp e produzia tokens diferentes. Use `pattern="gpt2"`.
3. **Metadados obrigatórios** da arquitetura: `llama.context_length`,
   `embedding_length`, `block_count`, `head_count`, `head_count_kv`,
   `rope.dimension_count`, `rope.freq_base=10000`,
   `attention.layer_norm_rms_epsilon=1e-6`, `feed_forward_length`.
4. **Dimensões na ordem ggml** — o gguf-py já reverte as dimensões ao escrever,
   então os tensores são passados no formato PyTorch.

Além disso, as **RMSNorm são gravadas em F32**: o `build_norm` do llama.cpp
multiplica a ativação F32 pelo peso e o backend CPU não suporta F32 × F16.
E os 256 tokens-base **não** podem ser marcados como `token_type=BYTE`
(`token_to_byte()` espera o formato `<0xNN>`); use `NORMAL` e o decode BPE
desfaz o mapeamento de bytes corretamente.

Verifique com:

```bash
python scripts/verify_gguf_parity.py nine1-lite.pt \
    --tok nine/data/tok.json --gguf nine1-lite-f16.gguf
```

---

## Estrutura

```
nine-1/
├── nine/
│   ├── model.py           # Transformer (RoPE, RMSNorm, GQA, MLP gateado)
│   ├── tokenizer.py       # BPE byte-level, pattern "gpt2" opcional
│   ├── train.py           # loop de treino + checkpoint do melhor
│   ├── prep_data.py       # corpus -> BPE -> corpus.bin
│   ├── cli.py             # CLI de geracao (base/instruct/chat)
│   ├── finetune.py        # LoRA instruct
│   ├── dpo_train.py       # DPO
│   ├── fuse.py            # merge de LoRA no base
│   ├── quantize.py        # meio-passo / int8 simples
│   ├── to_gguf_llama.py   # export GGUF (arquitetura llama)
│   ├── to_gguf.py         # export GGUF generico
│   ├── dataset.py         # Dataset + get_batch
│   ├── webui.py           # UI web
│   ├── data/seed/         # corpus semente em PT-BR (33 arquivos)
│   └── music_*.py         # legado do fork NINE-Music (outro projeto)
├── scripts/
│   ├── colab_train_job.py     # orquestra o treino no Colab
│   ├── train_mobile_colab.py  # pipeline remoto (corpus/treino/export)
│   ├── release_mobile.py      # quantiza q4_k_m/q8_0 + smoke test
│   ├── train_mobile.py        # pipeline local (treino + export)
│   ├── verify_gguf_parity.py  # paridade .pt <-> GGUF
│   └── train_music.sh         # legado do fork NINE-Music
├── tests/test_basic.py
├── notebooks/
├── vendor/gguf-py/        # gguf-py oficial (usado pelo exporter)
├── docs/MODEL-CARDS-mobile.md
└── requirements.txt
```

---

## Testes

```bash
python tests/test_basic.py
for f in nine/model.py nine/tokenizer.py nine/to_gguf_llama.py; do \
    python -m py_compile "$f"; done
```

O GitHub Actions roda `tests/test_basic.py` e o check de sintaxe em Python
3.10–3.12.

---

## Limitações

- Vocabulário pequeno (4096) e corpus enxuto: o modelo é **didático**; o
  checkpoint maior (~35M) é o indicado para uso real.
- Treino longo pede GPU — em CPU use `--max_iters` baixo e batch pequeno.
- Os artefatos `.pt`/`.gguf` **não** são versionados (tamanho); ficam nos
  artefatos do job do Colab e no zip de release.

## Créditos

nanoGPT (Andrej Karpathy), GPT-2 (Radford et al.), RoPE (Su et al.),
GQA (Ainslie et al.), RMSNorm (Zhang & Sennrich), LLaMA (Touvron et al.) e o
llama.cpp (ggml-org).