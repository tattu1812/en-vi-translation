"""Fine-tune a pretrained EnViT5 (T5) on the team's IWSLT'15 split as the reference model, and score it with the team's BLEU code.

    python -m src.finetune_envit5 --dry-run                                   # 2 epochs x 2 batches, checkpoint + decode checks
    python -m src.finetune_envit5 --out /content/drive/MyDrive/en-vi-translation/checkpoints --resume
    python -m src.finetune_envit5 --out <same> --predict test                 # beam-5 BLEU of <out>/<name>/best
    python -m src.finetune_envit5 --out <same> --predict test --checkpoint VietAI/envit5-translation --name envit5_translation_zeroshot

The model uses its own tokenizer (inputs "en: <sentence>", targets "vi: <sentence>"); BLEU is computed on detokenised text with
src.evaluation.bleu, exactly like for the other models. Validation loss is in EnViT5 tokens, so it is NOT comparable with the
other models' validation loss, only BLEU is.
Run folder <out>/<name>/ : metrics.csv + run_info.json (same columns as train.py), best/ (save_pretrained, standalone),
last.pt (model + optimizer, for --resume), eval_<split>/ (predictions.vi, bleu.json).
"""
import argparse
import csv
import itertools
import json
import math
import os
import random
import re
import shutil
import sys
import time
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from src.data.dataloader import DATA_DIR
from src.evaluation.bleu import evaluate as bleu_evaluate, load_lines
from src.train import CSV_FIELDS, atomic_save, rng_state, set_rng_state

SRC_PREFIX, TGT_PREFIX = "en: ", "vi: "


def load_tokenizer(name):
    """AutoTokenizer, with fallbacks: the old EnViT5 repo has only spiece.model + a legacy tokenizer.json, which some transformers versions fail to parse."""
    errors = []
    for how in ("auto", "slow", "fast"):
        try:
            if how == "auto":
                tok = AutoTokenizer.from_pretrained(name)
            elif how == "slow":
                tok = AutoTokenizer.from_pretrained(name, use_fast=False)
            else:
                from transformers import T5TokenizerFast
                tok = T5TokenizerFast.from_pretrained(name)
            ids = tok("en: Hello world.")["input_ids"]
            if ids[-1] != tok.eos_token_id or len(ids) < 4 or "Hello" not in tok.decode(ids, skip_special_tokens=True):
                raise ValueError(f"tokenizer sanity check failed: {ids}")
            if how != "auto":
                print(f"(tokenizer loaded with fallback '{how}'; AutoTokenizer failed: {errors[0]})")
            return tok
        except Exception as e:                               # try the next way
            errors.append(f"{how}: {type(e).__name__}: {str(e)[:200]}")
    raise RuntimeError("could not load the tokenizer:\n  " + "\n  ".join(errors) + "\nTry: pip install 'transformers<5'")


class Pairs(Dataset):
    def __init__(self, split):
        self.en, self.vi = load_lines(DATA_DIR / f"{split}.en"), load_lines(DATA_DIR / f"{split}.vi")
        if len(self.en) != len(self.vi):
            raise ValueError(f"{split}: source/target line counts differ")

    def __len__(self):
        return len(self.en)

    def __getitem__(self, i):
        return self.en[i], self.vi[i]


def make_loader(split, tok, batch_size, max_len, shuffle):
    def collate(batch):
        enc = tok([SRC_PREFIX + e for e, _ in batch], text_target=[TGT_PREFIX + v for _, v in batch],
                  max_length=max_len, truncation=True, padding=True, return_tensors="pt")
        labels = enc["labels"].masked_fill(enc["labels"] == tok.pad_token_id, -100)          # -100 = ignored by the loss
        return {"input_ids": enc["input_ids"], "attention_mask": enc["attention_mask"], "labels": labels}
    return DataLoader(Pairs(split), batch_size=batch_size, shuffle=shuffle, collate_fn=collate, num_workers=0)


def to_device(batch, device):
    return {k: v.to(device) for k, v in batch.items()}


def take(loader, n):
    return loader if n is None else itertools.islice(loader, n)


def forward_logits(model, batch):
    decoder_input_ids = model.prepare_decoder_input_ids_from_labels(labels=batch["labels"])    # shift right, -100 -> pad
    return model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"],
                 decoder_input_ids=decoder_input_ids, use_cache=False).logits


def amp_settings(a, device):
    dtype = {"fp32": None, "fp16": torch.float16, "bf16": torch.bfloat16}[a.precision]
    if dtype is not None and device.type != "cuda":
        print(f"--precision {a.precision} needs cuda: running in fp32 on {device}.")
        dtype = None
    return dtype


def train_epoch(model, loader, opt, sched, scaler, device, dtype, a):
    model.train()
    nll_sum = ls_sum = n_tok = 0.0
    gsum, gcount, steps, pending, t0 = 0.0, 0, 0, 0, time.time()
    params = [p for p in model.parameters() if p.requires_grad]
    opt.zero_grad(set_to_none=True)

    def optimizer_step():
        nonlocal gsum, gcount, steps, pending
        scaler.unscale_(opt)
        gn = torch.nn.utils.clip_grad_norm_(params, a.clip).item()
        scaler.step(opt); scaler.update(); sched.step(); opt.zero_grad(set_to_none=True)
        if math.isfinite(gn):                                      # inf/nan = step skipped by the fp16 scaler
            gsum, gcount = gsum + gn, gcount + 1
        steps, pending = steps + 1, 0
        if steps % a.log_every == 0:
            print(f"  step {steps:5d} | loss {ls_sum / n_tok:.4f} | lr {opt.param_groups[0]['lr']:.2e} | {time.time() - t0:.0f}s", flush=True)

    for batch in take(loader, a.max_train_batches):
        batch = to_device(batch, device)
        with torch.autocast(device.type, dtype=dtype, enabled=dtype is not None):
            logits = forward_logits(model, batch)
        flat, labels = logits.float().view(-1, logits.size(-1)), batch["labels"].view(-1)
        n = labels.ne(-100).sum()
        ls = F.cross_entropy(flat, labels, ignore_index=-100, label_smoothing=a.label_smoothing, reduction="sum")
        with torch.no_grad():
            nll = F.cross_entropy(flat, labels, ignore_index=-100, reduction="sum")
        loss = ls / n
        if not torch.isfinite(loss):
            raise RuntimeError(f"non-finite training loss ({loss.item()}). T5 models often overflow in fp16: rerun with --precision fp32.")
        scaler.scale(loss / a.accum_steps).backward()
        nll_sum, ls_sum, n_tok, pending = nll_sum + nll.item(), ls_sum + ls.item(), n_tok + n.item(), pending + 1
        if pending == a.accum_steps:
            optimizer_step()
    if pending:                                                    # leftover micro-batches at the end of the epoch
        optimizer_step()
    return nll_sum / n_tok, ls_sum / n_tok, gsum / max(gcount, 1)


@torch.no_grad()
def evaluate_loss(model, loader, device, dtype, max_batches):
    model.eval()
    nll_sum = n_tok = 0.0
    for batch in take(loader, max_batches):
        batch = to_device(batch, device)
        with torch.autocast(device.type, dtype=dtype, enabled=dtype is not None):
            logits = forward_logits(model, batch)
        labels = batch["labels"].view(-1)
        nll_sum += F.cross_entropy(logits.float().view(-1, logits.size(-1)), labels, ignore_index=-100, reduction="sum").item()
        n_tok += labels.ne(-100).sum().item()
    return nll_sum / n_tok


def strip_prefix(text):
    return re.sub(r"^\s*vi\s*:\s*", "", text).strip()


@torch.no_grad()
def translate(model, tok, sentences, device, dtype=None, beams=5, batch_size=16, max_len=192):
    """Beam-search translation; sorted by length for speed, returned in the original order."""
    device = torch.device(device)
    model.eval()
    order = sorted(range(len(sentences)), key=lambda i: len(sentences[i]), reverse=True)    # longest first: out-of-memory shows up immediately
    out = [None] * len(sentences)
    for s in range(0, len(order), batch_size):
        idx = order[s:s + batch_size]
        enc = tok([SRC_PREFIX + sentences[i] for i in idx], max_length=max_len, truncation=True, padding=True, return_tensors="pt").to(device)
        with torch.autocast(device.type, dtype=dtype, enabled=dtype is not None):
            gen = model.generate(**enc, num_beams=beams, max_new_tokens=max_len, do_sample=False)
        for i, text in zip(idx, tok.batch_decode(gen, skip_special_tokens=True)):
            out[i] = strip_prefix(text)
    return out


def save_best(model, tok, path, meta):
    tmp, old = path.with_name(path.name + ".tmp"), path.with_name(path.name + ".old")
    shutil.rmtree(tmp, ignore_errors=True)
    model.save_pretrained(tmp)
    tok.save_pretrained(tmp)
    (tmp / "meta.json").write_text(json.dumps(meta, indent=2))
    if path.exists():
        shutil.rmtree(old, ignore_errors=True)
        os.replace(path, old)
    os.replace(tmp, path)
    shutil.rmtree(old, ignore_errors=True)


def run_predict(a, device, dtype, out_dir):
    ckpt = a.checkpoint or str(out_dir / "best")
    tok, model = load_tokenizer(ckpt), AutoModelForSeq2SeqLM.from_pretrained(ckpt).to(device)
    sources, references = load_lines(DATA_DIR / f"{a.predict}.en"), load_lines(DATA_DIR / f"{a.predict}.vi")
    if a.max_samples:
        sources, references = sources[:a.max_samples], references[:a.max_samples]
    start = time.perf_counter()
    predictions = translate(model, tok, sources, device, dtype, a.beam_size, a.eval_batch_size, a.max_len)
    elapsed = time.perf_counter() - start
    result = bleu_evaluate(sources, predictions, references)
    result["metadata"] = dict(model="envit5", checkpoint=ckpt, split=a.predict, method="beam", beam_size=a.beam_size, device=str(device),
                              precision=a.precision, params=sum(p.numel() for p in model.parameters()), num_predictions=len(predictions),
                              empty_predictions=sum(not p.strip() for p in predictions), decoding_time_seconds=round(elapsed, 2),
                              sentences_per_second=round(len(predictions) / max(elapsed, 1e-9), 3),
                              smoke_test=bool(a.max_samples) or a.dry_run)
    target = out_dir / f"eval_{a.predict}{'_dryrun' if a.dry_run else ''}"
    target.mkdir(parents=True, exist_ok=True)
    (target / "predictions.vi").write_text("\n".join(predictions) + "\n", encoding="utf-8")
    (target / "bleu.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Corpus BLEU ({a.predict}, beam {a.beam_size}): {result['overall']['bleu']} | {len(predictions)} sentences in {elapsed:.0f}s -> {target}")
    for group, stats in result["by_length"].items():
        print(f"  {group}: BLEU={stats['bleu']}, n={stats['num_sentences']}")
    return result


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model-name", default="VietAI/envit5-base", help="Hugging Face name or local folder (use envit5-base, the pretrained-only model)")
    p.add_argument("--out", default="runs")
    p.add_argument("--name", default=None, help="run folder (default: derived from --model-name)")
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--patience", type=int, default=2)
    p.add_argument("--batch-size", type=int, default=16, help="micro-batch; effective batch = batch-size x accum-steps")
    p.add_argument("--accum-steps", type=int, default=2)
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--warmup", type=int, default=500, help="optimizer steps of linear warmup; then linear decay to 0 at the last epoch")
    p.add_argument("--clip", type=float, default=1.0)
    p.add_argument("--label-smoothing", type=float, default=0.1)
    p.add_argument("--max-len", type=int, default=192, help="max tokens of source and of target (EnViT5 tokens)")
    p.add_argument("--precision", default="fp32", choices=["fp32", "fp16", "bf16"], help="T5 often overflows in fp16; fp32 is the safe default")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="auto")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--log-every", type=int, default=100, help="in optimizer steps")
    p.add_argument("--max-train-batches", type=int, default=None)
    p.add_argument("--max-val-batches", type=int, default=None)
    p.add_argument("--predict", choices=["validation", "test"], default=None, help="translate a split with beam search and report BLEU, no training")
    p.add_argument("--checkpoint", default=None, help="with --predict: folder or hub name to translate with (default <out>/<name>/best)")
    p.add_argument("--beam-size", type=int, default=5)
    p.add_argument("--eval-batch-size", type=int, default=16)
    p.add_argument("--max-samples", type=int, default=None, help="with --predict: only the first N sentences (smoke test)")
    p.add_argument("--dry-run", action="store_true", help="2 epochs x 2 train batches + 1 val batch, CPU unless --device is given, then reload and decode checks")
    return p.parse_args()


def main():
    a = parse_args()
    a.model = "envit5"                                              # recorded in run_info.json for the notebook's plots
    if a.dry_run:
        a.epochs, a.max_train_batches, a.max_val_batches = 2, a.max_train_batches or 2, a.max_val_batches or 1
        a.batch_size, a.log_every = min(a.batch_size, 4), 1
        a.device = "cpu" if a.device == "auto" else a.device
        a.max_samples = a.max_samples or 4
    device = torch.device("cuda" if a.device == "auto" and torch.cuda.is_available() else "cpu" if a.device == "auto" else a.device)
    dtype = amp_settings(a, device)
    base = a.name or Path(a.model_name.rstrip("/")).name.replace("-", "_").lower()
    a.name = f"dryrun_{base}" if a.dry_run else base
    out = Path(a.out) / a.name
    out.mkdir(parents=True, exist_ok=True)

    if a.predict and not a.dry_run:
        run_predict(a, device, dtype, out)
        return

    last_path, best_path, csv_path, info_path = out / "last.pt", out / "best", out / "metrics.csv", out / "run_info.json"
    resuming = a.resume and last_path.exists() and not a.dry_run
    if last_path.exists() and not resuming and not a.dry_run:
        sys.exit(f"{last_path} already exists: pass --resume to continue it, or --name <other> for a new run (nothing was overwritten).")

    torch.manual_seed(a.seed)
    random.seed(a.seed)
    tok = load_tokenizer(a.model_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(a.model_name).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    train_dl = make_loader("train", tok, a.batch_size, a.max_len, shuffle=True)
    val_dl = make_loader("validation", tok, a.batch_size, a.max_len, shuffle=False)
    steps_per_epoch = math.ceil((a.max_train_batches or len(train_dl)) / a.accum_steps)
    total_steps = steps_per_epoch * a.epochs
    warm = min(a.warmup, max(total_steps // 2, 1))
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.weight_decay)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min((s + 1) / warm, max(0.0, (total_steps - s) / max(total_steps - warm, 1))))
    scaler = torch.amp.GradScaler(device.type, enabled=dtype == torch.float16)

    start, best_val, best_epoch, bad, elapsed, best_elapsed = 1, math.inf, 0, 0, 0.0, 0.0
    if resuming:
        ck = torch.load(last_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"]); scaler.load_state_dict(ck["scaler"])
        start, best_val, best_epoch = ck["epoch"] + 1, ck["best_val"], ck["best_epoch"]
        bad, elapsed, best_elapsed = ck["bad_epochs"], ck["elapsed_s"], ck["best_elapsed_s"]
        set_rng_state(ck["rng"])
        del ck
        print(f"Resumed from {last_path} (finished epoch {start - 1}, best val {best_val:.4f} at epoch {best_epoch})")
    elif a.resume:
        print(f"--resume given but {last_path} not found: starting a fresh run")

    print(f"{a.model_name}: {n_params / 1e6:.1f}M params | device {device} | precision {a.precision if dtype else 'fp32'} | "
          f"batch {a.batch_size}x{a.accum_steps} | lr {a.lr} | {steps_per_epoch} optimizer steps/epoch | out {out}")
    print(f"train {len(train_dl.dataset)} pairs, validation {len(val_dl.dataset)} pairs")
    if a.dry_run:
        b = next(iter(val_dl))
        print("first validation batch:", {k: tuple(v.shape) for k, v in b.items()})
        print("  source:", tok.decode(b["input_ids"][0], skip_special_tokens=True)[:80])
        print("  target:", tok.decode(b["labels"][0].clamp(min=0), skip_special_tokens=True)[:80])

    new_csv = not (resuming and csv_path.exists())
    csv_file = open(csv_path, "w" if new_csv else "a", newline="")
    writer = csv.DictWriter(csv_file, CSV_FIELDS)
    if new_csv:
        writer.writeheader()

    def save_info():
        info_path.write_text(json.dumps(dict(args=vars(a), params=n_params, device=str(device), amp=dtype is not None, torch=torch.__version__,
                                             best_epoch=best_epoch, best_val_loss=best_val, time_to_best_s=best_elapsed,
                                             total_train_time_s=elapsed), indent=2))

    last_val = math.nan
    for epoch in range(start, a.epochs + 1):
        if bad >= a.patience:
            print(f"Early stopping was already reached at epoch {epoch - 1}: nothing to train.")
            break
        t0 = time.time()
        train_loss, train_loss_ls, gnorm = train_epoch(model, train_dl, opt, sched, scaler, device, dtype, a)
        last_val = evaluate_loss(model, val_dl, device, dtype, a.max_val_batches)
        dt = time.time() - t0
        elapsed += dt
        is_best = last_val < best_val
        if is_best:
            best_val, best_epoch, bad, best_elapsed = last_val, epoch, 0, elapsed
        else:
            bad += 1
        writer.writerow(dict(epoch=epoch, train_loss=f"{train_loss:.5f}", train_loss_ls=f"{train_loss_ls:.5f}", val_loss=f"{last_val:.5f}",
                             lr=f"{opt.param_groups[0]['lr']:.3e}", grad_norm=f"{gnorm:.3f}", epoch_time_s=f"{dt:.1f}",
                             elapsed_s=f"{elapsed:.1f}", is_best=int(is_best)))
        csv_file.flush()
        print(f"epoch {epoch:2d} | train {train_loss:.4f} | val {last_val:.4f}{' *best*' if is_best else ''} | grad {gnorm:.2f} | "
              f"{dt / 60:.1f} min | patience {bad}/{a.patience}", flush=True)
        if is_best:
            save_best(model, tok, best_path, dict(epoch=epoch, val_loss=last_val, model_name=a.model_name))
        atomic_save(dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), scaler=scaler.state_dict(), epoch=epoch,
                         best_val=best_val, best_epoch=best_epoch, bad_epochs=bad, elapsed_s=elapsed, best_elapsed_s=best_elapsed,
                         rng=rng_state(), args=vars(a)), last_path)
        save_info()
        if bad >= a.patience:
            print(f"Early stopping: no validation improvement for {a.patience} epochs.")
            break
    csv_file.close()
    print(f"Done. Best val loss {best_val:.4f} at epoch {best_epoch} ({best_elapsed / 60:.1f} min of training to reach it).")

    if a.dry_run:                                                   # checkpoints must reload and give the same loss; decoding + BLEU must run
        fresh = AutoModelForSeq2SeqLM.from_pretrained(best_path).to(device)
        got = evaluate_loss(fresh, val_dl, device, dtype, a.max_val_batches)
        assert abs(got - best_val) < 1e-3, f"best/ reloaded val loss {got} != {best_val}"
        print(f"checkpoint check OK: best/ reloads to val loss {got:.4f}")
        fresh = AutoModelForSeq2SeqLM.from_pretrained(a.model_name).to(device)
        fresh.load_state_dict(torch.load(last_path, map_location="cpu", weights_only=False)["model"])
        got = evaluate_loss(fresh, val_dl, device, dtype, a.max_val_batches)
        assert abs(got - last_val) < 1e-3, f"last.pt reloaded val loss {got} != {last_val}"
        print(f"checkpoint check OK: last.pt reloads to val loss {got:.4f}")
        a.predict = "validation"
        run_predict(a, device, dtype, out)
        print(f"DRY RUN OK. Files in {out}: {sorted(p.name for p in out.iterdir())}")


if __name__ == "__main__":
    main()