"""A1: controlled greedy versus shared beam-search evaluation (no training)."""
import argparse
import contextlib
import csv
import hashlib
import importlib.metadata
import json
import os
import platform
import statistics
import subprocess
import sys
import time
from pathlib import Path

import sacrebleu
import torch
from sacrebleu.metrics import BLEU

from src.data.dataloader import IWSLT15Dataset, collate_fn, DATA_DIR, TOKENIZER_PATH
from src.decoding.greedy import greedy_decode
from src.decoding.beam_search import beam_search
from src.evaluation.bleu import evaluate
from src.models.lstm_seq2seq import Seq2SeqLSTM
from src.models.transformer import Transformer

ROOT = Path(__file__).resolve().parents[2]
SOURCE_SHA = 'bc1b31d100baf0f55a49154ee785c18489f3685f'
CHECKPOINTS = {
    'lstm': ('lstm/lstm/best.pt', 29),
    'transformer': ('transformer/transformer/best.pt', 30),
}
RUNS = {'lstm_greedy': ('lstm', 1), 'lstm_beam5': ('lstm', 5),
        'transformer_greedy': ('transformer', 1), 'transformer_beam5': ('transformer', 5)}


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    os.replace(tmp, path)


def sync(device):
    if device.type == 'cuda':
        torch.cuda.synchronize(device)


def amp(device, precision):
    return torch.autocast('cuda', dtype=torch.float16) if precision == 'fp16' else contextlib.nullcontext()


def dataset_info(data, tokenizer):
    manifest = {}
    for line in (ROOT / 'src/data/SHA256SUMS').read_text(encoding='utf-8').splitlines():
        expected, rel = line.split(None, 1)
        rel = rel.strip()
        if rel.startswith('processed/'):
            path = data / Path(rel).name
        elif rel.endswith('.model'):
            path = tokenizer
        else:
            continue
        raw = path.read_bytes()
        norm = raw.replace(b'\r\n', b'\n') if rel.startswith('processed/') else raw
        manifest[rel] = {'raw_sha256': hashlib.sha256(raw).hexdigest(),
                         'lf_sha256': hashlib.sha256(norm).hexdigest(),
                         'expected_sha256': expected,
                         'content_matches_lf': raw.decode('utf-8').splitlines() == norm.decode('utf-8').splitlines() if rel.startswith('processed/') else None}
        if hashlib.sha256(norm).hexdigest() != expected:
            raise ValueError(f'dataset/tokenizer mismatch: {path}')
    return manifest


def provenance(args, cp, data):
    if args.provenance == 'MISMATCH':
        raise ValueError('provenance MISMATCH: official A1 is blocked')
    evidence = None
    if args.provenance != 'UNKNOWN':
        if not args.provenance_evidence:
            raise ValueError('confirmed provenance requires evidence JSON')
        evidence = json.loads(Path(args.provenance_evidence).read_text(encoding='utf-8'))
        if not evidence.get('source') or not evidence.get('statement'):
            raise ValueError('evidence requires source and statement')
        if args.provenance == 'HASH_VERIFIED':
            expected_cp = {k: v['sha256'] for k, v in cp.items()}
            expected_data = {k: v['expected_sha256'] for k, v in data.items()}
            if evidence.get('checkpoint_sha256') != expected_cp or evidence.get('training_artifact_sha256') != expected_data:
                raise ValueError('training hashes do not match supplied evidence')
    if args.full and args.provenance == 'UNKNOWN':
        raise ValueError('full official A1 blocked: training provenance UNKNOWN')
    return {'status': args.provenance, 'evidence': evidence}


def model_for(name, checkpoint, device):
    ck = torch.load(checkpoint, map_location='cpu', weights_only=True)
    args = ck['args']
    if ck['epoch'] != CHECKPOINTS[name][1] or args['model'] != name:
        raise ValueError(f'unexpected checkpoint metadata for {name}')
    if name == 'lstm':
        if args.get('no_attention', False):
            raise ValueError('A1 requires LSTM Attention')
        model = Seq2SeqLSTM(dropout=args.get('dropout', 0.3), attention=True)
    else:
        if args.get('n_layers') not in (None, 3):
            raise ValueError('A1 requires Transformer 3 layers')
        model = Transformer(vocab_size=8000, n_layers=3, dropout=args.get('dropout', 0.3))
    model.load_state_dict(ck['model'], strict=True)
    return model.to(device).eval()


def inputs(dataset, start, end, device):
    batch = collate_fn([dataset[i] for i in range(start, end)])
    return tuple(batch[k].to(device) for k in ('src_ids', 'src_lengths', 'src_padding_mask'))


def decode(model, x, beam, alpha):
    return greedy_decode(model, *x, length_alpha=alpha) if beam == 1 else beam_search(model, *x, beam_size=beam, length_alpha=alpha)


def score_details(pred, refs):
    metric = BLEU(tokenize='13a', lowercase=False, smooth_method='exp', effective_order=False)
    result = metric.corpus_score(pred, [refs])
    return {'hypothesis_length': result.sys_len, 'reference_length': result.ref_len,
            'length_ratio': result.sys_len / result.ref_len if result.ref_len else None,
            'brevity_penalty': result.bp}


def run_one(name, model, width, dataset, src, refs, count, args, out, manifest_hash):
    dest = out / name
    dest.mkdir(parents=True, exist_ok=True)
    complete = dest / 'complete.json'
    if complete.exists():
        record = json.loads(complete.read_text(encoding='utf-8'))
        predictions_path = dest / 'predictions.vi'
        if (record.get('manifest_hash') == manifest_hash and predictions_path.exists()
                and record.get('prediction_sha256') == sha(predictions_path)
                and len(predictions_path.read_text(encoding='utf-8').splitlines()) == count
                and (dest / 'evaluation.json').exists() and (dest / 'inference_stats.json').exists()
                and record.get('evaluation_sha256') == sha(dest / 'evaluation.json')
                and record.get('stats_sha256') == sha(dest / 'inference_stats.json')):
            print(name, 'reused', flush=True)
            return
        raise ValueError(f'existing {name} output does not match manifest: choose a new output directory')
    device = torch.device(args.device)
    predictions, lengths, ended = [], [], []
    # Equal single-batch warmup for each strategy; outside timed section.
    sample = inputs(dataset, 0, min(count, args.batch_size), device)
    with torch.inference_mode(), amp(device, args.precision):
        warm = decode(model, sample, width, args.length_alpha)
        if width == 1:
            one = beam_search(model, *sample, beam_size=1, length_alpha=args.length_alpha)
            if not torch.equal(warm.token_ids, one.token_ids) or not torch.equal(warm.lengths, one.lengths):
                raise RuntimeError('beam size 1 differs from greedy')
        sync(device)
        if device.type == 'cuda':
            torch.cuda.reset_peak_memory_stats(device)
        elapsed = 0.0
        for start in range(0, count, args.batch_size):
            batch = inputs(dataset, start, min(count, start + args.batch_size), device)
            sync(device)
            before = time.perf_counter()
            result = decode(model, batch, width, args.length_alpha)
            sync(device)
            elapsed += time.perf_counter() - before
            for i in range(result.token_ids.shape[0]):
                n = int(result.lengths[i]); ids = result.token_ids[i, :n].tolist()
                if any(not 0 <= t < 8000 or t in (0, 2) for t in ids):
                    raise ValueError('invalid generated token ID')
                if (3 in ids) != bool(result.finished[i]) or (3 in ids and ids[-1] != 3):
                    raise ValueError('invalid EOS termination')
                prediction = dataset.tokenizer.decode([t for t in ids if t not in (0, 2, 3)])
                if '\n' in prediction or '\r' in prediction:
                    raise ValueError('prediction contains newline')
                predictions.append(prediction); lengths.append(n); ended.append(bool(result.finished[i]))
    if len(predictions) != count:
        raise ValueError('prediction count mismatch')
    evaluation = evaluate(src[:count], predictions, refs[:count])
    evaluation['overall'].update(score_details(predictions, refs[:count]))
    stats = {'sentences': count, 'inference_seconds': elapsed, 'average_seconds_per_sentence': elapsed / count,
             'sentences_per_second': count / elapsed, 'generated_tokens_per_second': sum(lengths) / elapsed,
             'generated_tokens_including_eos': sum(lengths), 'eos_termination_rate': sum(ended) / count,
             'generated_length': {'min': min(lengths), 'max': max(lengths), 'mean': statistics.mean(lengths)},
             'peak_allocated_bytes': torch.cuda.max_memory_allocated(device) if device.type == 'cuda' else None,
             'peak_reserved_bytes': torch.cuda.max_memory_reserved(device) if device.type == 'cuda' else None,
             'timing_excludes': ['tokenization', 'batch_collation', 'detokenization', 'model_load', 'warmup', 'bleu'],
             'warmup': 'one batch for each configuration; CUDA synchronized before/after timed batches'}
    (dest / 'predictions.vi').write_text('\n'.join(predictions) + '\n', encoding='utf-8')
    write_json(dest / 'evaluation.json', evaluation); write_json(dest / 'inference_stats.json', stats)
    write_json(complete, {'manifest_hash': manifest_hash, 'prediction_sha256': sha(dest / 'predictions.vi'),
                          'evaluation_sha256': sha(dest / 'evaluation.json'), 'stats_sha256': sha(dest / 'inference_stats.json')})
    print(name, f'{elapsed:.3f}s', flush=True)


def summaries(out, sources, references, manifest_hash, count):
    results = {}
    for name in RUNS:
        d = out / name
        if (d / 'complete.json').exists():
            marker=json.loads((d/'complete.json').read_text(encoding='utf-8'))
            if (marker.get('manifest_hash') != manifest_hash
                    or any(not (d/file).exists() or marker.get(key) != sha(d/file) for key,file in
                           [('prediction_sha256','predictions.vi'),('evaluation_sha256','evaluation.json'),('stats_sha256','inference_stats.json')])
                    or len((d/'predictions.vi').read_text(encoding='utf-8').splitlines()) != count):
                raise ValueError(f'invalid existing result {name}; choose a new output directory')
            results[name] = {'evaluation': json.loads((d/'evaluation.json').read_text(encoding='utf-8')),
                             'stats': json.loads((d/'inference_stats.json').read_text(encoding='utf-8'))}
    comparison = {}
    for model in CHECKPOINTS:
        g, b = model+'_greedy', model+'_beam5'
        if g in results and b in results:
            comparison[model] = {'delta_bleu': results[b]['evaluation']['overall']['bleu'] - results[g]['evaluation']['overall']['bleu']}
            gp=(out/g/'predictions.vi').read_text(encoding='utf-8').splitlines(); bp=(out/b/'predictions.vi').read_text(encoding='utf-8').splitlines()
            comparison[model]['differing_examples'] = [{'index':i,'source':sources[i], 'reference':references[i], 'greedy':x,'beam':y} for i,(x,y) in enumerate(zip(gp,bp)) if x!=y][:20]
    write_json(out/'summary.json', {'experiments': results, 'comparison': comparison})
    (out/'A1_REPORT.md').write_text('# A1 results\n\n'
        + ('SMOKE ONLY — NOT OFFICIAL.\n\n' if out.name.startswith('smoke_') else 'Official full evaluation.\n\n')
        + f'Completed configurations: {len(results)}/4. See summary.csv, by_length.csv, summary.json and manifest.json.\n', encoding='utf-8')
    with (out/'summary.csv').open('w', encoding='utf-8', newline='') as f:
        w=csv.writer(f); w.writerow(['experiment','bleu','seconds','sentences_per_second'])
        for n,r in results.items(): w.writerow([n,r['evaluation']['overall']['bleu'],r['stats']['inference_seconds'],r['stats']['sentences_per_second']])
    with (out/'by_length.csv').open('w', encoding='utf-8', newline='') as f:
        w=csv.writer(f); w.writerow(['experiment','group','bleu','num_sentences'])
        for n,r in results.items():
            for group,v in r['evaluation']['by_length'].items(): w.writerow([n,group,v['bleu'],v['num_sentences']])
    if len(results) == 4:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        figdir=out/'figures'; figdir.mkdir(exist_ok=True)
        for field,label in [('bleu','Corpus BLEU'),('seconds','Inference time (s)')]:
            values=[results[n]['evaluation']['overall']['bleu'] if field=='bleu' else results[n]['stats']['inference_seconds'] for n in RUNS]
            fig, ax=plt.subplots(); ax.bar(list(RUNS),values); ax.set_ylabel(label); ax.tick_params(axis='x',rotation=25); fig.tight_layout(); fig.savefig(figdir/(field+'.png')); plt.close(fig)
        fig,ax=plt.subplots()
        for n,r in results.items(): ax.scatter(r['stats']['inference_seconds'],r['evaluation']['overall']['bleu'],label=n)
        ax.set_xlabel('Inference time (s)'); ax.set_ylabel('Corpus BLEU'); ax.legend(); fig.tight_layout(); fig.savefig(figdir/'quality_speed.png'); plt.close(fig)
        fig,ax=plt.subplots()
        for n,r in results.items(): ax.plot(list(r['evaluation']['by_length']),[v['bleu'] for v in r['evaluation']['by_length'].values()],marker='o',label=n)
        ax.set_ylabel('Corpus BLEU by source-length group'); ax.legend(); fig.tight_layout(); fig.savefig(figdir/'by_length.png'); plt.close(fig)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--lstm-checkpoint', type=Path, required=True); p.add_argument('--transformer-checkpoint', type=Path, required=True)
    p.add_argument('--audit-inventory', type=Path, required=True, help='checkpoint inventory from prior audit')
    p.add_argument('--device', choices=['cpu','cuda'], default='cuda'); p.add_argument('--precision', choices=['fp32','fp16'], default='fp32')
    p.add_argument('--batch-size', type=int, default=1); p.add_argument('--beam-size', type=int, choices=[5], default=5)
    p.add_argument('--length-alpha', type=float, default=1.0); p.add_argument('--dataset-path', type=Path, default=DATA_DIR)
    p.add_argument('--tokenizer', type=Path, default=TOKENIZER_PATH); p.add_argument('--output-dir', type=Path, required=True)
    p.add_argument('--experiment', choices=['all']+list(RUNS), default='all'); group=p.add_mutually_exclusive_group(required=True)
    group.add_argument('--smoke-limit', type=int); group.add_argument('--full', action='store_true')
    p.add_argument('--provenance', choices=['UNKNOWN','TEAM_CONFIRMED','HASH_VERIFIED','MISMATCH'], default='UNKNOWN')
    p.add_argument('--provenance-evidence', type=Path)
    args=p.parse_args()
    if args.batch_size < 1 or args.length_alpha != 1.0: p.error('batch size must be positive and A1 length alpha must be 1.0')
    if args.precision=='fp16' and args.device!='cuda': p.error('fp16 requires CUDA')
    if args.device=='cuda' and not torch.cuda.is_available(): p.error('CUDA is unavailable')
    if sacrebleu.__version__ != '2.6.0': p.error('requires sacrebleu==2.6.0')
    gitsha=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    if gitsha != SOURCE_SHA: raise ValueError('source HEAD is not the audited commit')
    if subprocess.run(['git','diff','--quiet','HEAD','--'],cwd=ROOT).returncode != 0:
        raise ValueError('tracked source modifications require a new validated source identity')
    inventory=json.loads(args.audit_inventory.read_text(encoding='utf-8')); cp={}
    for name,path in [('lstm',args.lstm_checkpoint),('transformer',args.transformer_checkpoint)]:
        actual=sha(path); key=CHECKPOINTS[name][0]
        entries={k.replace('\\','/'):v for k,v in inventory[name]['files'].items()}
        if entries[key]['sha256']!=actual: raise ValueError(f'checkpoint hash mismatch: {path}')
        cp[name]={'path':str(path.resolve()),'sha256':actual,'best_epoch':CHECKPOINTS[name][1]}
    ds=dataset_info(args.dataset_path,args.tokenizer); prov=provenance(args,cp,ds)
    dataset=IWSLT15Dataset('test',data_dir=args.dataset_path,tokenizer_path=args.tokenizer)
    src=(args.dataset_path/'test.en').read_text(encoding='utf-8').splitlines(); refs=(args.dataset_path/'test.vi').read_text(encoding='utf-8').splitlines()
    if len(src)!=1268 or len(refs)!=1268: raise ValueError('expected 1268 tst2013 lines')
    count=len(src) if args.full else args.smoke_limit
    if not args.full and not 1 <= count < len(src): p.error('smoke limit must be between 1 and 1267')
    device=torch.device(args.device); out=args.output_dir/('full' if args.full else f'smoke_{count}')
    manifest={'source_git_sha':gitsha,'script_sha256':sha(__file__),'checkpoint':cp,'dataset':ds,'provenance':prov,
              'mode':'FULL_OFFICIAL' if args.full else 'SMOKE_NOT_OFFICIAL','sentences':count,'precision':args.precision,
              'device':args.device,'batch_size':args.batch_size,'beam_size':args.beam_size,'length_alpha':args.length_alpha,
              'max_length':'source token count including EOS + 50','python':platform.python_version(),'torch':torch.__version__,
              'cuda':torch.version.cuda,'sacrebleu':sacrebleu.__version__,'gpu':torch.cuda.get_device_name(device) if device.type=='cuda' else None,
              'gpu_compute_capability':list(torch.cuda.get_device_capability(device)) if device.type=='cuda' else None,
              'gpu_total_bytes':torch.cuda.get_device_properties(device).total_memory if device.type=='cuda' else None,
              'packages':{n:importlib.metadata.version(n) for n in ['sentencepiece','numpy','sacremoses','matplotlib','pytest']},
              'timing':'decode only; sync before/after each batch; one warmup batch per configuration'}
    canonical=json.dumps(manifest,sort_keys=True,ensure_ascii=False).encode(); manifest_hash=hashlib.sha256(canonical).hexdigest()
    old=out/'manifest.json'
    if old.exists() and json.loads(old.read_text(encoding='utf-8'))!=manifest: raise ValueError('output manifest differs; choose a new directory')
    write_json(old,manifest)
    selected=list(RUNS) if args.experiment=='all' else [args.experiment]
    for model_name in CHECKPOINTS:
        runs=[n for n in selected if RUNS[n][0]==model_name]
        if not runs: continue
        model=model_for(model_name,cp[model_name]['path'],device)
        try:
            for name in runs:
                run_one(name,model,RUNS[name][1],dataset,src,refs,count,args,out,manifest_hash)
                summaries(out,src,refs,manifest_hash,count)
        finally:
            del model
            if device.type=='cuda': torch.cuda.empty_cache()
    print('Output:',out,flush=True)


if __name__=='__main__':
    main()
