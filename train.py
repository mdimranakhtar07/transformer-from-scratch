"""Training loop with warmup + cosine schedule + eval."""
import math
import torch
from pathlib import Path
from config import Config
from tokenizer import CharTokenizer
from model import GPT


def get_batch(data, cfg: Config):
    ix = torch.randint(len(data) - cfg.block_size, (cfg.batch_size,))
    x = torch.stack([data[i : i + cfg.block_size] for i in ix])
    y = torch.stack([data[i + 1 : i + 1 + cfg.block_size] for i in ix])
    return x.to(cfg.device), y.to(cfg.device)


@torch.no_grad()
def estimate_loss(model, train_data, val_data, cfg: Config):
    out = {}
    model.eval()
    for split, data in [("train", train_data), ("val", val_data)]:
        losses = torch.zeros(cfg.eval_iters)
        for k in range(cfg.eval_iters):
            xb, yb = get_batch(data, cfg)
            _, loss = model(xb, yb)
            losses[k] = loss.item()
        out[split] = losses.mean().item()
    model.train()
    return out


def lr_schedule(it: int, cfg: Config, warmup: int = 200) -> float:
    if it < warmup:
        return cfg.learning_rate * it / warmup
    progress = (it - warmup) / max(1, cfg.max_iters - warmup)
    return cfg.learning_rate * 0.5 * (1.0 + math.cos(math.pi * progress))


def main():
    cfg = Config()
    tok = CharTokenizer.from_file(cfg.data_path)
    cfg.vocab_size = tok.vocab_size
    text = Path(cfg.data_path).read_text()
    data = torch.tensor(tok.encode(text), dtype=torch.long)
    n = int(0.9 * len(data))
    train_data, val_data = data[:n], data[n:]

    model = GPT(cfg).to(cfg.device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate)

    ckpt_dir = Path(cfg.ckpt_dir)
    ckpt_dir.mkdir(exist_ok=True)

    for it in range(cfg.max_iters):
        lr = lr_schedule(it, cfg)
        for pg in opt.param_groups:
            pg["lr"] = lr

        xb, yb = get_batch(train_data, cfg)
        _, loss = model(xb, yb)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if it % cfg.eval_interval == 0 or it == cfg.max_iters - 1:
            losses = estimate_loss(model, train_data, val_data, cfg)
            print(f"iter {it}  lr {lr:.2e}  train {losses['train']:.4f}  val {losses['val']:.4f}")
            torch.save(model.state_dict(), ckpt_dir / "last.pt")


if __name__ == "__main__":
    main()
