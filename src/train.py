"""Step 10: pretrain Mini-BERT with Masked Language Modeling.

  python src\train.py --test      short run (200 steps)
  python src\train.py             full run
  python src\train.py --resume    continue a stopped run
"""
import argparse
import csv
import time
from dataclasses import asdict

import torch
from torch.nn import functional as F

from config import BertConfig
from data import DATA_DIR
from mlm_data import build_chunks, make_loader
from model import MiniBertForMLM, count_parameters

CKPT_DIR = DATA_DIR.parent / "checkpoints"


def lr_factor(step, warmup, total):
    """Goes 0 -> 1 during warmup, then 1 -> 0 until the end."""
    if step < warmup:
        return (step + 1) / warmup
    return max(0.0, (total - step) / max(1, total - warmup))


def make_optimizer(model, lr):
    """AdamW; weight decay on matrices only, not on biases or LayerNorm."""
    decay = [p for p in model.parameters() if p.dim() >= 2]
    no_decay = [p for p in model.parameters() if p.dim() < 2]
    groups = [{"params": decay, "weight_decay": 0.01}, {"params": no_decay, "weight_decay": 0.0}]
    return torch.optim.AdamW(groups, lr=lr)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--test", action="store_true", help="short 200-step run")
    parser.add_argument("--resume", action="store_true", help="continue from the checkpoint")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--max-steps", type=int, help="stop after this many steps")
    args = parser.parse_args()

    name = "mlm_test" if args.test or args.max_steps else "mlm"
    CKPT_DIR.mkdir(exist_ok=True)
    ckpt_path = CKPT_DIR / f"{name}.pt"
    log_path = CKPT_DIR / f"{name}_loss.csv"
    if name == "mlm" and ckpt_path.exists() and not args.resume:
        raise SystemExit(f"{ckpt_path} already exists. Use --resume, or rename/delete it first.")

    torch.manual_seed(0)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_amp = device == "cuda"                     # fp16: faster, less memory

    config = BertConfig()
    model = MiniBertForMLM(config).to(device).train()
    loader = make_loader(build_chunks("train", num_lines=200_000), batch_size=args.batch_size)

    total = args.max_steps or (200 if args.test else args.epochs * len(loader))
    warmup = max(1, min(1000, total // 10))
    optimizer = make_optimizer(model, args.lr)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: lr_factor(s, warmup, total))
    scaler = torch.amp.GradScaler(device, enabled=use_amp)

    step = 0
    if args.resume:
        ckpt = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        scaler.load_state_dict(ckpt["scaler"])
        step = ckpt["step"]
        print("resumed at step", step)
    else:
        log_path.write_text("step,loss,lr\n")

    def save():
        torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(),
                    "step": step, "config": asdict(config)}, ckpt_path)

    print(f"device {device} | parameters {count_parameters(model):,} | steps {total:,} | warmup {warmup}")
    log_every = 20 if total <= 500 else 100
    running, count, start = 0.0, 0, time.time()

    try:
        while step < total:
            for inputs, labels in loader:
                inputs, labels = inputs.to(device), labels.to(device)

                with torch.autocast(device, dtype=torch.float16, enabled=use_amp):
                    logits = model(inputs)                                   # (B, L, vocab)
                    loss = F.cross_entropy(logits.view(-1, config.vocab_size),
                                           labels.view(-1), ignore_index=-100)

                optimizer.zero_grad(set_to_none=True)      # forget old gradients
                scaler.scale(loss).backward()              # compute new gradients
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)      # speed limit
                old_scale = scaler.get_scale()
                scaler.step(optimizer)                     # update the weights
                scaler.update()
                if scaler.get_scale() >= old_scale:        # skip if the update was skipped
                    scheduler.step()

                step += 1
                running += loss.item()
                count += 1

                if step % log_every == 0 or step == total:
                    speed = count / (time.time() - start)
                    lr = scheduler.get_last_lr()[0]
                    left = (total - step) / speed / 60
                    print(f"step {step:6d}/{total} | loss {running / count:.3f} | lr {lr:.2e} "
                          f"| {speed:.1f} steps/s | {left:.0f} min left", flush=True)
                    with open(log_path, "a", newline="") as f:
                        csv.writer(f).writerow([step, round(running / count, 4), lr])
                    running, count, start = 0.0, 0, time.time()

                if step % 500 == 0:
                    save()
                if step >= total:
                    break
    except KeyboardInterrupt:
        print("\nstopped by you; saving...")

    save()
    print("saved", ckpt_path)


if __name__ == "__main__":
    main()
