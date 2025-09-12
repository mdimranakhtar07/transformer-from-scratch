"""Model + training config."""
from dataclasses import dataclass


@dataclass
class Config:
    # model
    vocab_size: int = 65            # set after tokenizer is built
    block_size: int = 128           # context length
    n_embd: int = 128
    n_head: int = 4
    n_layer: int = 4
    dropout: float = 0.1

    # training
    batch_size: int = 32
    learning_rate: float = 3e-4
    max_iters: int = 3000
    eval_interval: int = 200
    eval_iters: int = 50
    device: str = "cpu"             # "cuda" if available

    # data
    data_path: str = "data/input.txt"
    ckpt_dir: str = "checkpoints"
