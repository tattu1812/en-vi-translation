"""Render shareable position-only attention from existing private NPZ artifacts."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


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


def draw(ax, matrix, xs, ys, title):
    image = ax.imshow(matrix, aspect='auto', interpolation='nearest', vmin=0, vmax=1, cmap='viridis')
    ax.set_title(title); ax.set_xlabel('Source position'); ax.set_ylabel('Generated target position')
    ax.set_xticks(range(len(xs)), xs, rotation=90, fontsize=6)
    ax.set_yticks(range(len(ys)), ys, fontsize=6)
    return image


def save_figure(figure, base):
    figure.savefig(base.with_suffix('.png'), dpi=200, bbox_inches='tight', metadata={'Software':'Matplotlib'})
    figure.savefig(base.with_suffix('.pdf'), bbox_inches='tight', metadata={'Title':'Position-only attention'})
    plt.close(figure)


def render(attention_dir, output):
    if output.exists() and any(output.iterdir()):
        raise FileExistsError('output directory must be empty')
    output.mkdir(parents=True, exist_ok=True)
    for name, number in (('short', 15), ('medium', 6), ('long', 3)):
        for model in ('lstm', 'transformer'):
            with np.load(attention_dir / model / (name + '.npz')) as saved:
                attention = saved['attention']; xs, ys = position_labels(saved['source_ids'], saved['target_ids'])
                matrix = position_matrix(attention)
                if matrix.shape != (len(ys),len(xs)):
                    raise ValueError('attention shape and positions differ')
                if model == 'transformer' and attention.shape[0] != 4:
                    raise ValueError('expected four heads')
                fig, ax = plt.subplots(figsize=(max(9,len(xs)*.25+3), max(6,len(ys)*.22+2)))
                im = draw(ax, matrix, xs, ys, f'{model.upper()} cross-attention — example {number} — position-only')
                fig.colorbar(im,ax=ax,label='Attention weight');fig.tight_layout()
                save_figure(fig, output / f'{model}_{name}_mean')
                if model == 'transformer':
                    fig, axes = plt.subplots(2,2,figsize=(max(18,len(xs)*.55),max(14,len(ys)*.48)))
                    for h, ax in enumerate(axes.flat):
                        im=draw(ax,attention[h],xs,ys,f'Head {h+1}')
                    fig.subplots_adjust(left=.08,right=.88,bottom=.10,top=.92,wspace=.25,hspace=.38)
                    cax=fig.add_axes([.91,.25,.015,.5]);fig.colorbar(im,cax=cax,label='Attention weight')
                    fig.suptitle(f'Transformer final decoder cross-attention — example {number} — position-only')
                    save_figure(fig,output / f'transformer_{name}_heads')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--attention-dir',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();render(a.attention_dir,a.output)


if __name__ == '__main__':
    main()
