"""Model + training config."""
from dataclasses import dataclass


@dataclass
class Config:
    # model
    vocab_size: int = 65
    block_size: int = 128
    n_embd: int = 192
    n_head: int = 6
    n_layer: int = 6
    dropout: float = 0.1

    # training
    batch_size: int = 64
    learning_rate: float = 3e-4
    max_iters: int = 5000
    eval_interval: int = 250
    eval_iters: int = 50
    warmup_iters: int = 200
    grad_clip: float = 1.0
    device: str = "cpu"

    # data
    data_path: str = "data/input.txt"
    ckpt_dir: str = "checkpoints"
