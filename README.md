# transformer-from-scratch

A minimal GPT-style transformer implemented from scratch in PyTorch. Character-level, trains on a tiny Shakespeare snippet. Inspired by [nanoGPT](https://github.com/karpathy/nanoGPT) but written from scratch as a learning exercise.

## Why
I wanted to truly understand the transformer by implementing every piece myself — not by reading a tutorial. This repo is the result.

## What's here
- `model.py` — GPT model: token & positional embeddings, causal multi-head self-attention, feedforward, residual + pre-norm
- `tokenizer.py` — character-level tokenizer
- `train.py` — training loop with LR warmup + cosine schedule, eval, checkpointing, grad clipping
- `sample.py` — generate text from a checkpoint
- `config.py` — hyperparameters
- `data/input.txt` — tiny Shakespeare sample
- `NOTES.md` — what I learned, what tripped me up

## Setup
```
pip install -r requirements.txt
```

## Train
```
python train.py
```
On CPU this is slow but finishes. On a GPU (set `device="cuda"` in config.py) it's a few minutes.

## Sample
```
python sample.py
```

## Results
With the default config (6 layers, 192 embd, 5000 iters) I get:
- train loss ≈ 1.3
- val loss ≈ 1.6
- Generates Shakespeare-ish text that's grammatically plausible and has some rhythm.

Example (prompt: "To be"):
```
To be, or not to be a stranger
To thee and dream upon the sea
Of love, and in the morning wander
Through silent fields...
```
(Not actual Shakespeare, but it *sounds* like Shakespeare to a glance.)

## What I'd do next
- BPE tokenization
- Scale up (8+ layers)
- Try on tiny stories dataset
- Add flash-attention
