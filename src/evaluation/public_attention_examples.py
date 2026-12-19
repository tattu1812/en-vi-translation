"""Generate public illustrations from newly authored sentences and real checkpoints."""
import argparse
from pathlib import Path
import numpy as np
import sentencepiece as spm
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from src.data.dataloader import TOKENIZER_PATH, DATA_DIR
from src.decoding.beam_search import beam_search
from src.evaluation.attention_data import aggregate_attention, labels
from src.evaluation.visualize_attention import EXPECTED, sha, replay, validate_attention, fig_heat
from src.models.lstm_seq2seq import Seq2SeqLSTM
from src.models.transformer import Transformer

SENTENCES = {
    'short': 'A curious otter paints tiny umbrellas.',
    'medium': 'After the rain, our neighbors planted purple herbs beside the quiet library.',
    'long': 'Before sunrise, the village bicycle mechanic carefully repaired a wobbly cart so that the children could deliver fresh bread to their grandparents across the river.',
}

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--lstm', type=Path, required=True)
    parser.add_argument('--transformer', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        raise ValueError('output must be empty')
    for split in ('train', 'validation', 'test'):
        lines = set((DATA_DIR / (split + '.en')).read_text(encoding='utf8').splitlines())
        if any(s in lines for s in SENTENCES.values()):
            raise ValueError('example matches a dataset sentence')
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    sp = spm.SentencePieceProcessor(model_file=str(TOKENIZER_PATH))
    collected = {}
    for kind, checkpoint in [('lstm', args.lstm), ('transformer', args.transformer)]:
        if sha(checkpoint) != EXPECTED[kind]:
            raise ValueError('checkpoint SHA mismatch: ' + kind)
        ck = torch.load(checkpoint, map_location='cpu', weights_only=True)
        model = Seq2SeqLSTM(dropout=ck['args']['dropout'], attention=True) if kind == 'lstm' else Transformer(8000, n_layers=3, dropout=ck['args']['dropout'])
        model.load_state_dict(ck['model'], strict=True)
        model.eval()
        for name, sentence in SENTENCES.items():
            src_ids = sp.encode(sentence, out_type=int) + [3]
            source = (torch.tensor([src_ids]), torch.tensor([len(src_ids)]), torch.zeros((1,len(src_ids)), dtype=torch.bool))
            with torch.inference_mode():
                hypothesis = beam_search(model, *source, beam_size=5, length_alpha=1.0)
                ids = hypothesis.token_ids[0,:int(hypothesis.lengths[0])].tolist()
                raw = replay(model, source, ids, kind).cpu().numpy()
            validate_attention(raw)
            grouped = aggregate_attention(raw, sp, src_ids, ids)
            if not np.allclose(grouped.weights.sum(axis=-1), 1, atol=2e-5) or grouped.weights.max() > 1.00002:
                raise ValueError('word attention is not row-normalized')
            collected[kind,name] = (grouped.weights, labels(grouped.source_groups), labels(grouped.target_groups))
            print(kind, name, 'decoded and validated', flush=True)
        del model, ck
    for name in SENTENCES:
        l, xs, yl = collected['lstm',name]
        h, xt, yt = collected['transformer',name]
        assert xs == xt
        fig_heat(l,xs,yl,'LSTM Luong — '+name,args.output/(name+'_lstm'),1)
        fig_heat(h.mean(axis=0),xs,yt,'Transformer cross-attention — '+name,args.output/(name+'_transformer'),1)
        for i, head in enumerate(h):
            fig_heat(head,xs,yt,f'Transformer head {i+1} — {name}',args.output/(name+f'_head{i+1}'),1)
        fig, axes = plt.subplots(1,2,figsize=(max(16,len(xs)*.65),max(6,max(len(yl),len(yt))*.3)))
        for ax, matrix, ys, title in zip(axes,(l,h.mean(axis=0)),(yl,yt),('LSTM Luong','Transformer mean cross-attention')):
            image=ax.imshow(matrix,aspect='auto',interpolation='nearest',vmin=0,vmax=1,cmap='viridis')
            ax.set_xticks(range(len(xs)),xs,rotation=90,fontsize=7);ax.set_yticks(range(len(ys)),ys,fontsize=7)
            ax.set(xlabel='Source words',ylabel='Generated words',title=title)
        fig.colorbar(image,ax=axes.ravel().tolist(),label='Source-summed, target-mean attention',shrink=.7)
        fig.savefig(args.output/(name+'_comparison.png'),dpi=300,bbox_inches='tight')
        fig.savefig(args.output/(name+'_comparison.pdf'),bbox_inches='tight');plt.close(fig)

if __name__ == '__main__':
    main()
