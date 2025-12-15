# Building the transformer — notes

## What tripped me up
- **Attention mask shape**: I was broadcasting wrong when T < block_size. The mask is `(1, 1, T_max, T_max)` and needs slicing.
- **Weight init**: default PyTorch init made loss explode in first 10 iters. Using `N(0, 0.02)` per GPT-2 paper fixed it.
- **Residual + pre-norm**: I first tried post-norm (norm after residual) and training was unstable. Switching to pre-norm (norm *inside* the residual branch) was a huge difference.
- **LR warmup**: without warmup, even with small LR, early steps destabilized everything. Warmup for 200 iters made training smooth.

## What I learned
- The transformer is basically "attention + FFN + residual + layer norm" stacked N times. Not magic.
- Most of the engineering is in the *details* — masking, dtypes, init, scheduling — not the architecture.

## Next
- Try word-level (BPE) tokenization
- Scale up: 8 layers, 256 embd
- Try on a larger dataset (tiny stories?)
