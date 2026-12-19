"""Render word attention; use --position-only for a privacy-preserving image."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import sentencepiece as spm
from src.data.dataloader import TOKENIZER_PATH
from src.evaluation.attention_data import aggregate_attention, labels


def position_labels(source_ids, target_ids):
    """Display positions only; EOS is explicit, never display the token IDs."""
    source, target = np.asarray(source_ids), np.asarray(target_ids)
    if len(source) < 1 or source[-1] != 3 or (source[:-1] == 3).any():
        raise ValueError('source must end in a single EOS')
    if (source == 0).any() or (target == 0).any() or len(target) < 1:
        raise ValueError('expected unpadded batch-one sequences')
    if (target[:-1] == 3).any():
        raise ValueError('target EOS must be final if present')
    xs = [f'S{i+1}' for i in range(len(source)-1)] + ['EOS']
    ys = [f'T{i+1}' for i in range(len(target))]
    if target[-1] == 3:
        ys[-1] = 'EOS'
    return xs, ys


def position_matrix(attention):
    a = np.asarray(attention)
    if a.ndim == 3:
        a = a.mean(axis=0)
    if a.ndim != 2 or not np.isfinite(a).all() or (a < -1e-7).any() or not np.allclose(a.sum(axis=-1), 1, atol=2e-5):
        raise ValueError('invalid attention weights')
    return a


def draw(ax, matrix, xs, ys, title, vmax=1.0, position_only=True):
    image = ax.imshow(matrix, aspect='auto', interpolation='nearest', vmin=0, vmax=vmax, cmap='viridis')
    ax.set_title(title); ax.set_xlabel('Source position' if position_only else 'Source words'); ax.set_ylabel('Generated target position' if position_only else 'Generated words')
    ax.set_xticks(range(len(xs)), xs, rotation=90, fontsize=6)
    ax.set_yticks(range(len(ys)), ys, fontsize=6)
    return image


def save_figure(figure, base):
    figure.savefig(base.with_suffix('.png'), dpi=200, bbox_inches='tight', metadata={'Software':'Matplotlib'})
    figure.savefig(base.with_suffix('.pdf'), bbox_inches='tight', metadata={'Title':'Attention visualization'})
    plt.close(figure)


def render(attention_dir, output, position_only=False):
    if output.exists() and any(output.iterdir()):
        raise FileExistsError('output directory must be empty')
    output.mkdir(parents=True, exist_ok=True)
    tokenizer = None if position_only else spm.SentencePieceProcessor(model_file=str(TOKENIZER_PATH))
    prepared = {}
    for name, number in (('short', 15), ('medium', 6), ('long', 3)):
        for model in ('lstm', 'transformer'):
            base = attention_dir / model / name
            with np.load(base.with_suffix('.npz')) as saved:
                attention = saved['attention'].copy(); source_ids = saved['source_ids'].copy(); target_ids = saved['target_ids'].copy()
            if position_only:
                xs, ys = position_labels(source_ids, target_ids); transformed = attention
            else:
                grouped = aggregate_attention(attention, tokenizer, source_ids, target_ids)
                xs, ys = labels(grouped.source_groups), labels(grouped.target_groups); transformed = grouped.weights
                meta_path = base.with_suffix('.json')
                if not meta_path.is_file():
                    raise FileNotFoundError(f'metadata required for word-level export: {meta_path}')
                meta = json.loads(meta_path.read_text(encoding='utf8'))
                meta.update(word_source_groups=grouped.source_groups, word_target_groups=grouped.target_groups,
                            word_attention_shape=list(transformed.shape), excluded_padding_mass=grouped.excluded_padding_mass,
                            aggregation='For each target word, average target subwords; sum source subwords per source word. No further normalization. EOS retained; PAD excluded with mass recorded.')
                (output / f'{model}_{name}.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
                np.savez_compressed(output / f'{model}_{name}.npz',attention=attention,word_attention=transformed,source_ids=source_ids,target_ids=target_ids)
            prepared[(model,name)] = (transformed,xs,ys)
    for name, number in (('short', 15), ('medium', 6), ('long', 3)):
        vmax = 1.0 if position_only else max(1.0, *(float(prepared[(model,name)][0].max()) for model in ('lstm','transformer')))
        if not position_only:
            for model in ('lstm', 'transformer'):
                meta_path=output / f'{model}_{name}.json'; meta=json.loads(meta_path.read_text(encoding='utf8'))
                meta['color_scale']={'min':0,'max':vmax,'meaning':'source-summed, target-mean attention'}
                meta_path.write_text(json.dumps(meta,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
        for model in ('lstm', 'transformer'):
                attention, xs, ys = prepared[(model,name)]
                matrix = position_matrix(attention) if position_only else (attention.mean(axis=0) if attention.ndim==3 else attention)
                if matrix.shape != (len(ys),len(xs)):
                    raise ValueError('attention shape and positions differ')
                if model == 'transformer' and attention.shape[0] != 4:
                    raise ValueError('expected four heads')
                fig, ax = plt.subplots(figsize=(max(9,len(xs)*.25+3), max(6,len(ys)*.22+2)))
                im = draw(ax, matrix, xs, ys, f'{model.upper()} cross-attention — example {number} — '+('position-only' if position_only else 'word-level attention'), vmax, position_only)
                fig.colorbar(im,ax=ax,label='Attention weight' if position_only else 'Source-summed, target-mean attention');fig.tight_layout()
                save_figure(fig, output / f'{model}_{name}_mean')
                if model == 'transformer':
                    fig, axes = plt.subplots(2,2,figsize=(max(18,len(xs)*.55),max(14,len(ys)*.48)))
                    for h, ax in enumerate(axes.flat):
                        im=draw(ax,attention[h],xs,ys,f'Head {h+1}',vmax,position_only)
                    fig.subplots_adjust(left=.08,right=.88,bottom=.10,top=.92,wspace=.25,hspace=.38)
                    cax=fig.add_axes([.91,.25,.015,.5]);fig.colorbar(im,cax=cax,label='Attention weight' if position_only else 'Source-summed, target-mean attention')
                    fig.suptitle(f'Transformer final decoder cross-attention — example {number} — '+('position-only' if position_only else 'word-level attention'))
                    save_figure(fig,output / f'transformer_{name}_heads')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--attention-dir',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--position-only',action='store_true',help='Hide token text and export only position labels for sharing')
    a=p.parse_args();render(a.attention_dir,a.output,position_only=a.position_only)


if __name__ == '__main__':
    main()
