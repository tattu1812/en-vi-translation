"""Shared evaluation pipeline for LSTM and Transformer."""

import argparse
import json
import time
from pathlib import Path

import torch
import sentencepiece as spm

from src.train import SPECS
from src.data.dataloader import (
    get_dataloader,
    DATA_DIR,
    TOKENIZER_PATH,
    PAD_ID,
    UNK_ID,
    BOS_ID,
    EOS_ID,
    VOCAB_SIZE,
)
from src.decoding.greedy import greedy_decode
from src.decoding.beam_search import beam_search
from src.evaluation.bleu import evaluate, load_lines


def load_model(checkpoint_path, device):
    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )

    config = argparse.Namespace(**checkpoint["args"])
    model_name = config.model

    if model_name not in SPECS:
        raise ValueError(f"Unknown model: {model_name}")

    model = SPECS[model_name]["build"](config)
    model.load_state_dict(checkpoint["model"], strict=True)

    model = model.to(device)
    model.eval()

    return model, checkpoint


def decode_tokens(tokenizer, token_ids):
    clean_ids = []

    for token_id in token_ids:
        token_id = int(token_id)

        if token_id == EOS_ID:
            break

        if token_id in (PAD_ID, BOS_ID):
            continue

        clean_ids.append(token_id)

    return tokenizer.decode(clean_ids).strip()


@torch.inference_mode()
def generate_predictions(
    model,
    loader,
    tokenizer,
    device,
    method="beam",
    beam_size=5,
    max_length=None,
    length_alpha=1.0,
    max_samples=None,
):
    predictions = []
    finished_count = 0

    model.eval()

    for batch in loader:
        src_ids = batch["src_ids"].to(device)
        src_lengths = batch["src_lengths"].to(device)
        src_mask = batch["src_padding_mask"].to(device)

        if max_samples is not None:
            remaining = max_samples - len(predictions)

            if remaining <= 0:
                break

            src_ids = src_ids[:remaining]
            src_lengths = src_lengths[:remaining]
            src_mask = src_mask[:remaining]

        kwargs = dict(
            pad_id=PAD_ID,
            bos_id=BOS_ID,
            eos_id=EOS_ID,
            max_length=max_length,
            length_alpha=length_alpha,
        )

        if method == "greedy":
            result = greedy_decode(
                model, src_ids, src_lengths,
                src_mask, **kwargs
            )
        elif method == "beam":
            result = beam_search(
                model, src_ids, src_lengths,
                src_mask,
                beam_size=beam_size,
                **kwargs
            )
        else:
            raise ValueError(f"Unknown method: {method}")

        for ids in result.token_ids.cpu().tolist():
            predictions.append(
                decode_tokens(tokenizer, ids)
            )

        finished_count += int(
            result.finished.sum().item()
        )

        print(
            f"Decoded: {len(predictions)}",
            flush=True
        )

        if (
            max_samples is not None
            and len(predictions) >= max_samples
        ):
            break

    return predictions, finished_count


def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate NMT models using SacreBLEU"
    )

    parser.add_argument(
        "--checkpoint", required=True
    )

    parser.add_argument(
        "--method",
        choices=["greedy", "beam"],
        default="beam"
    )

    parser.add_argument(
        "--split",
        choices=["validation", "test"],
        default="test"
    )

    parser.add_argument(
        "--beam-size", type=int, default=5
    )

    parser.add_argument(
        "--batch-size", type=int, default=16
    )

    parser.add_argument(
        "--max-length", type=int, default=None
    )

    parser.add_argument(
        "--length-alpha", type=float, default=1.0
    )

    parser.add_argument(
        "--max-samples", type=int, default=None,
        help="Evaluate a subset for smoke testing"
    )

    parser.add_argument(
        "--device",
        choices=["auto", "cpu", "cuda"],
        default="auto"
    )

    parser.add_argument(
        "--output-dir", required=True
    )

    return parser.parse_args()


def main():
    args = parse_args()

    for name in (
        "batch_size", "beam_size",
        "max_length", "max_samples"
    ):
        value = getattr(args, name)
        if value is not None and value < 1:
            raise ValueError(f"{name} must be positive")

    if args.device == "auto":
        device = torch.device(
            "cuda" if torch.cuda.is_available()
            else "cpu"
        )
    else:
        device = torch.device(args.device)

    tokenizer = spm.SentencePieceProcessor(
        model_file=str(TOKENIZER_PATH)
    )

    actual = (
        tokenizer.pad_id(),
        tokenizer.unk_id(),
        tokenizer.bos_id(),
        tokenizer.eos_id(),
        tokenizer.get_piece_size(),
    )

    expected = (
        PAD_ID, UNK_ID, BOS_ID,
        EOS_ID, VOCAB_SIZE
    )

    if actual != expected:
        raise ValueError("Tokenizer configuration mismatch")

    model, checkpoint = load_model(
        args.checkpoint, device
    )

    loader = get_dataloader(
        args.split,
        batch_size=args.batch_size,
        shuffle=False
    )

    sources = load_lines(
        DATA_DIR / f"{args.split}.en"
    )

    references = load_lines(
        DATA_DIR / f"{args.split}.vi"
    )

    if not (
        len(sources) == len(references)
        == len(loader.dataset)
    ):
        raise ValueError("Dataset size mismatch")

    if args.max_samples is not None:
        sources = sources[:args.max_samples]
        references = references[:args.max_samples]

    config = checkpoint["args"]

    print("Model:", config["model"])
    print("Checkpoint epoch:", checkpoint["epoch"])
    print("Decoding:", args.method)
    print("Device:", device)

    start = time.perf_counter()

    predictions, finished_count = generate_predictions(
        model=model,
        loader=loader,
        tokenizer=tokenizer,
        device=device,
        method=args.method,
        beam_size=args.beam_size,
        max_length=args.max_length,
        length_alpha=args.length_alpha,
        max_samples=args.max_samples,
    )

    elapsed = time.perf_counter() - start

    result = evaluate(
        sources, predictions, references
    )

    result["metadata"] = {
        "model": config["model"],
        "checkpoint": str(args.checkpoint),
        "checkpoint_epoch": checkpoint["epoch"],
        "checkpoint_args": config,
        "split": args.split,
        "method": args.method,
        "beam_size": (
            args.beam_size
            if args.method == "beam" else 1
        ),
        "length_alpha": args.length_alpha,
        "max_length": args.max_length,
        "max_samples": args.max_samples,
        "device": str(device),
        "num_predictions": len(predictions),
        "finished_count": finished_count,
        "unfinished_count": (
            len(predictions) - finished_count
        ),
        "empty_predictions": sum(
            not p.strip() for p in predictions
        ),
        "decoding_time_seconds": round(elapsed, 4),
        "sentences_per_second": round(
            len(predictions) / max(elapsed, 1e-9), 4
        ),
        "smoke_test": (
            args.max_samples is not None
            or bool(config.get("dry_run", False))
        ),
    }

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    (output_dir / "predictions.vi").write_text(
        "\n".join(predictions) + "\n",
        encoding="utf-8"
    )

    (output_dir / "bleu.json").write_text(
        json.dumps(
            result, ensure_ascii=False, indent=2
        ) + "\n",
        encoding="utf-8"
    )

    print("\n=== EVALUATION RESULTS ===")
    print("Corpus BLEU:", result["overall"]["bleu"])
    print("Signature:", result["overall"]["signature"])

    for group, stats in result["by_length"].items():
        print(
            f"{group}: BLEU={stats['bleu']}, "
            f"n={stats['num_sentences']}"
        )

    print("Saved:", output_dir)


if __name__ == "__main__":
    main()
