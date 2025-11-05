"""Generate text from a trained checkpoint."""
import torch
from pathlib import Path
from config import Config
from tokenizer import CharTokenizer
from model import GPT


def main():
    cfg = Config()
    tok = CharTokenizer.from_file(cfg.data_path)
    cfg.vocab_size = tok.vocab_size

    model = GPT(cfg).to(cfg.device)
    state = torch.load(Path(cfg.ckpt_dir) / "last.pt", map_location=cfg.device)
    model.load_state_dict(state)
    model.eval()

    prompt = "To be"
    idx = torch.tensor([tok.encode(prompt)], dtype=torch.long, device=cfg.device)
    out = model.generate(idx, max_new_tokens=300, temperature=0.8, top_k=40)
    print(tok.decode(out[0].tolist()))


if __name__ == "__main__":
    main()
