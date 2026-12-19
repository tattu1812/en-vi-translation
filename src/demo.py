"""Gradio demo: English -> Vietnamese with any trained checkpoint, greedy or beam search, with an attention heatmap.

    python -m src.demo --checkpoints-dir checkpoints
    
Every <checkpoints-dir>/<run>/best.pt becomes one entry of the model list (the run folder name is the label).
"""
import argparse
import re
import sys
import time
import unicodedata
from pathlib import Path

import gradio as gr
import sentencepiece as spm
import torch
from matplotlib.figure import Figure

from src.data.dataloader import BOS_ID, DATA_DIR, EOS_ID, PAD_ID, TOKENIZER_PATH
from src.decoding.beam_search import beam_search
from src.decoding.greedy import greedy_decode
from src.train import SPECS
from src.evaluation.attention_data import aggregate_attention, labels


# Same logic as load_model / decode_tokens in src/evaluate.py, copied here on purpose: importing src.evaluate also imports
# src.evaluation.bleu (sacrebleu), which the demo does not need. The demo only needs torch, sentencepiece, gradio and matplotlib.
def load_model(checkpoint_path, device):
    ck = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model = SPECS[ck["args"]["model"]]["build"](argparse.Namespace(**ck["args"]))   # args stored in best.pt rebuild the exact architecture
    model.load_state_dict(ck["model"], strict=True)
    return model.to(device).eval(), ck


def decode_tokens(sp, token_ids):
    ids = []
    for t in map(int, token_ids):
        if t == EOS_ID:
            break
        if t not in (PAD_ID, BOS_ID):
            ids.append(t)
    return sp.decode(ids).strip()


def clean(text):
    """Light normalisation only. normalize_text() expects Moses-tokenised IWSLT lines and would, e.g., glue `,'Oh` together."""
    return re.sub(r"\s+", " ", unicodedata.normalize("NFC", text).replace(" ", " ")).strip()


def describe(args):
    if args["model"] == "lstm":
        return "BiLSTM không attention, không input feeding" if args.get("no_attention") else "BiLSTM + Luong attention"
    return f"Transformer {args.get('n_layers') or 3} lớp"


class Registry:
    """All checkpoints, loaded once."""

    def __init__(self, root, device, include_dryrun=False):
        self.device, self.models = device, {}
        for path in sorted(Path(root).glob("*/best.pt")):
            name = path.parent.name
            if name.startswith("dryrun_") and not include_dryrun:
                continue
            try:
                model, ck = load_model(path, device)
            except Exception as e:                                   # a broken checkpoint should not take the demo down
                print(f"Bỏ qua {path}: {type(e).__name__}: {e}")
                continue
            self.models[name] = dict(model=model, kind=ck["args"]["model"], arch=describe(ck["args"]), epoch=ck.get("epoch"),
                                     val_loss=ck.get("val_loss"), params=sum(p.numel() for p in model.parameters()))
            print(f"Đã nạp {name}: {self.models[name]['arch']}")

    def info(self, name):
        m = self.models[name]
        return (f"**{name}**: {m['arch']}, {m['params'] / 1e6:.2f}M tham số. "
                f"Checkpoint tốt nhất: epoch {m['epoch']}, validation loss {m['val_loss']:.4f}.")


def attention_figure(m, sp, src_ids, out_ids, device):
    """Attention while producing `out_ids`, by teacher-forcing the finished translation (beam search itself returns none)."""
    if m["kind"] == "lstm" and "không attention" in m["arch"]:
        return None
    src = torch.tensor([src_ids], device=device)
    tgt_in = torch.tensor([[BOS_ID] + out_ids[:-1]], device=device)       # row t = attention used to predict out_ids[t]
    with torch.inference_mode():
        if m["kind"] == "lstm":
            _, attn = m["model"](src, torch.tensor([len(src_ids)], device=device), src.eq(PAD_ID), tgt_in, return_attention=True)
            grid, title = attn[0], "Attention của LSTM"
        else:
            _, cross = m["model"](src, tgt_in, return_attn=True)          # last decoder layer, (1, heads, T, S)
            grid, title = cross[0].mean(0), "Cross-attention lớp decoder cuối (trung bình các head)"
    grouped = aggregate_attention(grid.float().cpu().numpy(), sp, src_ids, out_ids)
    source_labels, target_labels = labels(grouped.source_groups), labels(grouped.target_groups)
    grid = grouped.weights
    fig = Figure(figsize=(max(6, 0.65 * len(source_labels) + 2), max(4, 0.4 * len(target_labels) + 2)), layout="constrained")
    ax = fig.subplots()
    image = ax.imshow(grid, cmap="Blues", aspect="auto", interpolation="nearest", vmin=0, vmax=max(float(grid.max()), 1.0))
    fig.colorbar(image, ax=ax, label="Attention gộp nguồn, trung bình đích")
    ax.set_xticks(range(len(source_labels)), source_labels, rotation=90, fontsize=8)
    ax.set_yticks(range(len(target_labels)), target_labels, fontsize=8)
    ax.set(xlabel="Từ nguồn (tiếng Anh)", ylabel="Từ sinh ra (tiếng Việt)", title=title)
    return fig


def build_app(reg, sp, max_src_tokens, default_model):
    device = reg.device
    en, vi = (DATA_DIR / "validation.en"), (DATA_DIR / "validation.vi")
    examples, refs = [], {}
    if en.exists() and vi.exists():                                      # a few validation sentences of moderate length, with references
        pairs = [(clean(a), b.strip()) for a, b in zip(en.read_text(encoding="utf-8").splitlines(), vi.read_text(encoding="utf-8").splitlines())]
        pool = [p for p in pairs if 8 <= len(sp.encode(p[0])) <= 25]
        picked = pool[:: max(1, len(pool) // 6)][:6]
        examples, refs = [[a] for a, _ in picked], dict(picked)

    def translate(text, run, method, beam_size, want_attention):
        text = clean(text)
        if not text:
            raise gr.Error("Hãy nhập một câu tiếng Anh.")
        m = reg.models[run]
        ids, note = sp.encode(text, out_type=int), ""
        if len(ids) > max_src_tokens:
            note = f" Câu dài ({len(ids)} token): chỉ dịch {max_src_tokens} token đầu."
            ids = ids[:max_src_tokens]
        ids = ids + [EOS_ID]                                              # the training data ends every source with EOS
        src, lengths = torch.tensor([ids], device=device), torch.tensor([len(ids)], device=device)
        kw = dict(pad_id=PAD_ID, bos_id=BOS_ID, eos_id=EOS_ID)
        start = time.perf_counter()
        if method == "greedy":
            res = greedy_decode(m["model"], src, lengths, src.eq(PAD_ID), **kw)
        else:
            res = beam_search(m["model"], src, lengths, src.eq(PAD_ID), beam_size=int(beam_size), **kw)
        out_ids = res.token_ids[0, : int(res.lengths[0])].tolist()
        took = time.perf_counter() - start
        status = (f"{took:.2f} s trên {device.type.upper()} · {'hoàn tất' if bool(res.finished[0]) else 'bị cắt ở độ dài tối đa'}"
                  f" · log-prob {float(res.log_scores[0]):.2f}.{note}")
        fig = attention_figure(m, sp, ids, out_ids, device) if want_attention else None
        return decode_tokens(sp, out_ids) or "(mô hình không sinh ra từ nào)", refs.get(text, ""), status, fig

    with gr.Blocks(title="Dịch máy Anh–Việt") as app:
        gr.Markdown("# Dịch máy Anh → Việt\nMô hình tự cài đặt, huấn luyện trên IWSLT'15 (phụ đề TED, khoảng 131 nghìn cặp câu). "
                    "Dịch tốt nhất với câu văn nói; câu chuyên ngành hoặc rất dài thường sai.")
        with gr.Row():
            with gr.Column():
                src_box = gr.Textbox(label="Tiếng Anh", lines=4, placeholder="Nhập một câu tiếng Anh...")
                with gr.Row():
                    run_box = gr.Dropdown(list(reg.models), value=default_model, label="Mô hình")
                    method_box = gr.Radio([("Beam search", "beam"), ("Greedy", "greedy")], value="beam", label="Cách giải mã")
                beam_box = gr.Slider(2, 10, value=5, step=1, label="Beam size")
                attn_box = gr.Checkbox(value=True, label="Vẽ attention")
                go = gr.Button("Dịch", variant="primary")
                if examples:
                    gr.Examples(examples, inputs=[src_box], label="Câu ví dụ (tập validation)")
                info_box = gr.Markdown(reg.info(default_model))
            with gr.Column():
                out_box = gr.Textbox(label="Tiếng Việt", lines=4, interactive=False)
                ref_box = gr.Textbox(label="Bản dịch tham chiếu (chỉ có với câu ví dụ)", lines=2, interactive=False)
                status_box = gr.Markdown()
        plot_box = gr.Plot(label="Attention")
        run_box.change(reg.info, run_box, info_box)
        method_box.change(lambda mth: gr.update(visible=mth == "beam"), method_box, beam_box)
        go.click(translate, [src_box, run_box, method_box, beam_box, attn_box], [out_box, ref_box, status_box, plot_box])
    return app


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoints-dir", default="checkpoints")
    p.add_argument("--device", default="auto", help="auto | cpu | cuda")
    p.add_argument("--port", type=int, default=7860)
    p.add_argument("--share", action="store_true", help="public gradio.live link (needed on Colab)")
    p.add_argument("--max-src-tokens", type=int, default=100)
    p.add_argument("--include-dryrun", action="store_true")
    a = p.parse_args()

    device = torch.device("cuda" if a.device == "auto" and torch.cuda.is_available() else "cpu" if a.device == "auto" else a.device)
    reg = Registry(a.checkpoints_dir, device, a.include_dryrun)
    if not reg.models:
        sys.exit(f"Không tìm thấy <run>/best.pt nào trong {a.checkpoints_dir}")
    sp = spm.SentencePieceProcessor(model_file=str(TOKENIZER_PATH))
    default = next((n for n in ("lstm", "transformer") if n in reg.models), next(iter(reg.models)))
    build_app(reg, sp, a.max_src_tokens, default).launch(server_name="127.0.0.1" if not a.share else None, server_port=a.port, share=a.share)


if __name__ == "__main__":
    main()
