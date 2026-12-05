"""Shared training loop for the BiLSTM-attention model and the Transformer.

    python -m src.train --model transformer --dry-run                    # 2 epochs x 2 batches on CPU, nothing to clean up
    python -m src.train --model lstm --out /content/drive/MyDrive/runs   # full run; add --resume after a Colab disconnect

Per run, <out>/<name>/ holds: last.pt (every epoch, for --resume), best.pt (lowest validation loss),
metrics.csv (one row per epoch) and run_info.json (config, parameter count, best epoch, time to best).
The model is selected on validation loss without label smoothing (token-weighted); BLEU is not computed here.
"""
import argparse
import csv
import itertools
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from src.data.dataloader import get_dataloader, PAD_ID, VOCAB_SIZE
from src.models.lstm_seq2seq import Seq2SeqLSTM
from src.models.transformer import Transformer

# ---- the only model-specific parts: constructor, forward call, optimizer and lr schedule (Table 1) ----
SPECS = {
    "lstm": dict(
        build=lambda a: Seq2SeqLSTM(dropout=a.dropout, attention=not getattr(a, "no_attention", False)),  # getattr: older checkpoints
        forward=lambda m, b: m(b["src_ids"], b["src_lengths"], b["src_padding_mask"], b["tgt_input_ids"]),
        lr=1e-3, betas=(0.9, 0.999), clip=1.0, warmup=0, dropout=0.3,
        schedule=lambda a: (lambda step: 1.0),                                   # constant lr
    ),
    "transformer": dict(
        build=lambda a: Transformer(VOCAB_SIZE, n_layers=getattr(a, "n_layers", None) or 3,   # getattr: checkpoints saved before --n-layers existed
                                    dropout=a.dropout, pad_idx=PAD_ID),
        forward=lambda m, b: m(b["src_ids"], b["tgt_input_ids"]),
        lr=5e-4, betas=(0.9, 0.98), clip=None, warmup=2000, dropout=0.3,
        schedule=lambda a: (lambda step: min((step + 1) / a.warmup, (a.warmup / (step + 1)) ** 0.5)),  # linear warmup, then 1/sqrt(step)
    ),
}
CSV_FIELDS = ["epoch", "train_loss", "train_loss_ls", "val_loss", "lr", "grad_norm", "epoch_time_s", "elapsed_s", "is_best"]


def loss_terms(logits, target, eps):
    """Returns (sum of plain NLL, sum of label-smoothed loss, #non-PAD tokens). Same maths as F.cross_entropy(label_smoothing=eps)."""
    logp = F.log_softmax(logits.float(), dim=-1)
    mask = target.ne(PAD_ID)
    nll = -logp.gather(-1, target.unsqueeze(-1)).squeeze(-1)
    smoothed = (1 - eps) * nll + eps * (-logp.mean(dim=-1))
    return (nll * mask).sum(), (smoothed * mask).sum(), mask.sum()


def to_device(batch, device):
    return {k: v.to(device, non_blocking=True) for k, v in batch.items()}


def take(loader, n):
    return loader if n is None else itertools.islice(loader, n)


def train_epoch(model, spec, loader, opt, sched, scaler, device, amp, a):
    model.train()
    nll_sum = ls_sum = n_tok = 0.0
    gsum, gcount, t0 = 0.0, 0, time.time()
    for step, batch in enumerate(take(loader, a.max_train_batches), 1):
        batch = to_device(batch, device)
        with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
            logits = spec["forward"](model, batch)
        nll, ls, n = loss_terms(logits, batch["tgt_target_ids"], a.label_smoothing)
        loss = ls / n
        if not torch.isfinite(loss):
            raise RuntimeError(f"non-finite training loss at step {step}: {loss.item()}")
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), spec["clip"] or float("inf")).item()
        scaler.step(opt)
        scaler.update()
        sched.step()
        nll_sum, ls_sum, n_tok = nll_sum + nll.item(), ls_sum + ls.item(), n_tok + n.item()
        if math.isfinite(gn):                                     # inf/nan = step skipped by the fp16 scaler
            gsum, gcount = gsum + gn, gcount + 1
        if step % a.log_every == 0:
            print(f"  step {step:5d} | loss {ls.item() / n.item():.4f} | lr {opt.param_groups[0]['lr']:.2e} | {time.time() - t0:.0f}s", flush=True)
    return nll_sum / n_tok, ls_sum / n_tok, gsum / max(gcount, 1)


@torch.no_grad()
def evaluate(model, spec, loader, device, amp, max_batches):
    model.eval()
    nll_sum = n_tok = 0.0
    for batch in take(loader, max_batches):
        batch = to_device(batch, device)
        with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
            logits = spec["forward"](model, batch)
        nll, _, n = loss_terms(logits, batch["tgt_target_ids"], 0.0)
        nll_sum, n_tok = nll_sum + nll.item(), n_tok + n.item()
    return nll_sum / n_tok


def atomic_save(obj, path):
    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)                                         # a Colab kill mid-write cannot corrupt the old checkpoint


def rng_state():
    return {"torch": torch.get_rng_state(), "python": random.getstate(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}


def set_rng_state(s):
    torch.set_rng_state(s["torch"].cpu())
    random.setstate(s["python"])
    if s["cuda"] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([state.cpu() for state in s["cuda"]])


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, choices=SPECS)
    p.add_argument("--out", default="checkpoints", help="parent folder of the run folder (use a Drive path on Colab)")
    p.add_argument("--name", default=None, help="run folder name (default: model name, or dryrun_<model>)")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--patience", type=int, default=5)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=None, help="peak lr (default from Table 1)")
    p.add_argument("--warmup", type=int, default=None, help="warmup steps (Transformer only)")
    p.add_argument("--dropout", type=float, default=None)
    p.add_argument("--n-layers", type=int, default=None, help="encoder and decoder layers (Transformer only, default 3, e.g. 2 for ablation A2)")
    p.add_argument("--no-attention", action="store_true", help="LSTM only: remove Luong attention and input feeding (ablation A3)")
    p.add_argument("--label-smoothing", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="auto", help="auto | cpu | cuda")
    p.add_argument("--no-amp", action="store_true", help="disable fp16 mixed precision (only used on cuda)")
    p.add_argument("--resume", action="store_true", help="continue from <out>/<name>/last.pt if it exists")
    p.add_argument("--log-every", type=int, default=100)
    p.add_argument("--max-train-batches", type=int, default=None)
    p.add_argument("--max-val-batches", type=int, default=None)
    p.add_argument("--dry-run", action="store_true",
                   help="2 epochs x 2 train batches + 1 val batch, CPU unless --device is given; also reloads the checkpoints to verify them")
    return p.parse_args()


def main():
    a = parse_args()
    spec = SPECS[a.model]
    if a.dry_run:
        a.epochs, a.max_train_batches, a.max_val_batches = 2, a.max_train_batches or 2, a.max_val_batches or 1
        a.batch_size, a.log_every = min(a.batch_size, 8), 1
        a.device = "cpu" if a.device == "auto" else a.device
    if a.model == "lstm" and a.n_layers is not None:
        sys.exit("--n-layers only applies to --model transformer (the LSTM is fixed at 2+2 layers).")
    if a.model == "transformer" and a.no_attention:
        sys.exit("--no-attention only applies to --model lstm.")
    if a.model == "transformer" and a.n_layers is None:
        a.n_layers = 3
    for k in ("lr", "warmup", "dropout"):
        if getattr(a, k) is None:
            setattr(a, k, spec[k])
    default_name = a.model if a.n_layers in (None, 3) else f"{a.model}_{a.n_layers}layer"   # never reuses the main run's folder
    if a.no_attention:
        default_name += "_noattn"
    a.name = a.name or (f"dryrun_{default_name}" if a.dry_run else default_name)
    device = torch.device("cuda" if a.device == "auto" and torch.cuda.is_available() else "cpu" if a.device == "auto" else a.device)
    amp = device.type == "cuda" and not a.no_amp

    out = Path(a.out) / a.name
    out.mkdir(parents=True, exist_ok=True)
    last_path, best_path, csv_path, info_path = out / "last.pt", out / "best.pt", out / "metrics.csv", out / "run_info.json"
    resuming = a.resume and last_path.exists() and not a.dry_run
    if last_path.exists() and not resuming and not a.dry_run:
        sys.exit(f"{last_path} already exists: pass --resume to continue it, or --name <other> for a new run (nothing was overwritten).")

    torch.manual_seed(a.seed)
    random.seed(a.seed)
    model = spec["build"](a).to(device)
    n_params = sum(p.numel() for p in model.parameters())          # shared/tied weights are counted once
    opt = torch.optim.Adam(model.parameters(), lr=a.lr, betas=spec["betas"])
    sched = torch.optim.lr_scheduler.LambdaLR(opt, spec["schedule"](a))
    scaler = torch.amp.GradScaler(device.type, enabled=amp)

    start, best_val, best_epoch, bad, elapsed, best_elapsed = 1, math.inf, 0, 0, 0.0, 0.0
    if resuming:
        ck = torch.load(last_path, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"]); scaler.load_state_dict(ck["scaler"])
        start, best_val, best_epoch = ck["epoch"] + 1, ck["best_val"], ck["best_epoch"]
        bad, elapsed, best_elapsed = ck["bad_epochs"], ck["elapsed_s"], ck["best_elapsed_s"]
        set_rng_state(ck["rng"])
        print(f"Resumed from {last_path} (finished epoch {ck['epoch']}, best val {best_val:.4f} at epoch {best_epoch})")
    elif a.resume:
        print(f"--resume given but {last_path} not found: starting a fresh run")

    print(f"{a.model}: {n_params / 1e6:.2f}M params | device {device} | amp {amp} | batch {a.batch_size} | lr {a.lr} | dropout {a.dropout} | out {out}")
    train_dl = get_dataloader("train", batch_size=a.batch_size)
    val_dl = get_dataloader("validation", batch_size=a.batch_size, shuffle=False)
    print(f"train {len(train_dl.dataset)} pairs, validation {len(val_dl.dataset)} pairs")
    if a.dry_run:
        print("first validation batch:", {k: tuple(v.shape) for k, v in next(iter(val_dl)).items()})

    new_csv = not (resuming and csv_path.exists())
    csv_file = open(csv_path, "w" if new_csv else "a", newline="")
    writer = csv.DictWriter(csv_file, CSV_FIELDS)
    if new_csv:
        writer.writeheader()

    def save_info():
        info = dict(args=vars(a), params=n_params, device=str(device), amp=amp, torch=torch.__version__,
                    best_epoch=best_epoch, best_val_loss=best_val, time_to_best_s=best_elapsed, total_train_time_s=elapsed)
        info_path.write_text(json.dumps(info, indent=2))

    last_val = math.nan
    for epoch in range(start, a.epochs + 1):
        if bad >= a.patience:                                      # resumed a run that had already early-stopped
            print(f"Early stopping was already reached at epoch {epoch - 1}: nothing to train.")
            break
        t0 = time.time()
        train_loss, train_loss_ls, gnorm = train_epoch(model, spec, train_dl, opt, sched, scaler, device, amp, a)
        last_val = evaluate(model, spec, val_dl, device, amp, a.max_val_batches)
        dt = time.time() - t0
        elapsed += dt
        is_best = last_val < best_val
        if is_best:
            best_val, best_epoch, bad, best_elapsed = last_val, epoch, 0, elapsed
        else:
            bad += 1
        row = dict(epoch=epoch, train_loss=f"{train_loss:.5f}", train_loss_ls=f"{train_loss_ls:.5f}", val_loss=f"{last_val:.5f}",
                   lr=f"{opt.param_groups[0]['lr']:.3e}", grad_norm=f"{gnorm:.3f}", epoch_time_s=f"{dt:.1f}",
                   elapsed_s=f"{elapsed:.1f}", is_best=int(is_best))
        writer.writerow(row); csv_file.flush()
        print(f"epoch {epoch:2d} | train {train_loss:.4f} | val {last_val:.4f}{' *best*' if is_best else ''} | "
              f"grad {gnorm:.2f} | {dt:.0f}s | patience {bad}/{a.patience}", flush=True)

        if is_best:
            atomic_save(dict(model=model.state_dict(), epoch=epoch, val_loss=last_val, args=vars(a)), best_path)
        atomic_save(dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), scaler=scaler.state_dict(),
                         epoch=epoch, best_val=best_val, best_epoch=best_epoch, bad_epochs=bad, elapsed_s=elapsed,
                         best_elapsed_s=best_elapsed, rng=rng_state(), args=vars(a)), last_path)
        save_info()
        if bad >= a.patience:
            print(f"Early stopping: no validation improvement for {a.patience} epochs.")
            break
    csv_file.close()
    print(f"Done. Best val loss {best_val:.4f} at epoch {best_epoch} ({best_elapsed / 60:.1f} min of training to reach it).")

    if a.dry_run:                                                  # checkpoints must reload into a fresh model and give the same loss
        for path, expected in ((last_path, last_val), (best_path, best_val)):
            fresh = spec["build"](a).to(device)
            fresh.load_state_dict(torch.load(path, map_location=device, weights_only=False)["model"])
            got = evaluate(fresh, spec, val_dl, device, amp, a.max_val_batches)
            assert abs(got - expected) < 1e-4, f"{path.name}: reloaded val loss {got} != {expected}"
            print(f"checkpoint check OK: {path.name} reloads to val loss {got:.4f}")
        print(f"DRY RUN OK. Files in {out}: {sorted(p.name for p in out.iterdir())}")


if __name__ == "__main__":
    main()