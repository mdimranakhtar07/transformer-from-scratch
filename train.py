"""Training loop."""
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

    for it in range(cfg.max_iters):
        xb, yb = get_batch(train_data, cfg)
        _, loss = model(xb, yb)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if it % cfg.eval_interval == 0:
            print(f"iter {it}: loss {loss.item():.4f}")


if __name__ == "__main__":
    main()
