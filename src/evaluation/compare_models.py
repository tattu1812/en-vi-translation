"""Compare audited model metrics and training logs without inference or training."""
import argparse,csv,hashlib,json,pathlib,statistics
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sacrebleu.metrics import BLEU
from src.evaluation.verify_a1_artifacts import paired_bootstrap

ROOT=pathlib.Path(__file__).resolve().parents[2]
def load_json(p):return json.loads(pathlib.Path(p).read_text(encoding='utf8'))
def compare(a,b):return {'absolute':a-b,'relative_percent':(a/b-1)*100 if b else None}
def load_history(path):
 path=pathlib.Path(path)
 if not path.exists():return None
 with path.open(encoding='utf8',newline='') as f: rows=list(csv.DictReader(f))
 if [int(r['epoch']) for r in rows]!=list(range(1,len(rows)+1)):raise ValueError('training epochs not consecutive')
 return rows
def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--a1-results',type=pathlib.Path,required=True);p.add_argument('--lstm-training',type=pathlib.Path,required=True);p.add_argument('--transformer-training',type=pathlib.Path,required=True);p.add_argument('--output',type=pathlib.Path,required=True);args=p.parse_args()
 if args.output.exists() and any(args.output.iterdir()):raise SystemExit('Output exists; refuse overwrite')
 args.output.mkdir(parents=True,exist_ok=True); figs=args.output/'figures';figs.mkdir();tables=args.output/'tables';tables.mkdir();(args.output/'training').mkdir()
 summ=load_json(args.a1_results/'summary.json');manifest=load_json(args.a1_results/'manifest.json');runs=summ['experiments']; required=['lstm_greedy','lstm_beam5','transformer_greedy','transformer_beam5']
 if set(runs)!=set(required) or manifest['sentences']!=1268 or manifest['precision']!='fp32' or manifest['batch_size']!=1 or manifest['gpu']!='Tesla T4':raise ValueError('A1 benchmark not compatible')
 for rel in ('processed/test.en','processed/test.vi','tokenizer/spm_envi_bpe_8000.model'):
  data=(ROOT/'src/data'/rel).read_bytes(); data=data.replace(b'\r\n',b'\n') if rel.startswith('processed/') else data
  if hashlib.sha256(data).hexdigest()!=manifest['dataset'][rel]['expected_sha256']:raise ValueError('dataset/tokenizer SHA mismatch: '+rel)
 manifest_hash=hashlib.sha256(json.dumps(manifest,sort_keys=True,ensure_ascii=False).encode()).hexdigest()
 for name in required:
  folder=args.a1_results/name;marker=load_json(folder/'complete.json')
  if marker['manifest_hash']!=manifest_hash:raise ValueError('A1 manifest mismatch: '+name)
  for field,filename in [('prediction_sha256','predictions.vi'),('evaluation_sha256','evaluation.json'),('stats_sha256','inference_stats.json')]:
   if hashlib.sha256((folder/filename).read_bytes()).hexdigest()!=marker[field]:raise ValueError('A1 artifact SHA mismatch: '+name+'/'+filename)
  if load_json(folder/'evaluation.json')!=runs[name]['evaluation'] or load_json(folder/'inference_stats.json')!=runs[name]['stats']:raise ValueError('A1 summary mismatch: '+name)
 refs=(ROOT/'src/data/processed/test.vi').read_text(encoding='utf8').splitlines();pred={n:(args.a1_results/n/'predictions.vi').read_text(encoding='utf8').splitlines() for n in required}
 if any(len(v)!=len(refs) for v in pred.values()):raise ValueError('prediction count mismatch')
 metric=BLEU(tokenize='13a',lowercase=False,smooth_method='exp',effective_order=False)
 boot=paired_bootstrap(metric,pred['transformer_beam5'],pred['lstm_beam5'],refs,seed=42,samples=1000)
 history={};config={}
 for model,directory in [('lstm',args.lstm_training),('transformer',args.transformer_training)]:
  rows=load_history(directory/'metrics.csv');info=load_json(directory/'run_info.json') if (directory/'run_info.json').exists() else None;history[model]=rows
  if rows is None or info is None:config[model]={'training_log':'NOT_AVAILABLE','parameters':None};continue
  best=min(rows,key=lambda r:float(r['val_loss']));assert int(best['epoch'])==info['best_epoch'];assert abs(float(best['val_loss'])-info['best_val_loss'])<1e-5
  config[model]={'epochs':len(rows),'best_epoch':info['best_epoch'],'best_val_loss':info['best_val_loss'],'parameters':info['params'],'time_to_best_s':info['time_to_best_s'],'total_time_s':info['total_train_time_s'],'mean_epoch_s':statistics.mean(float(r['epoch_time_s']) for r in rows),'training_device':info['device'],'amp':info['amp'],'batch_size':info['args']['batch_size'],'gpu_model':'NOT_AVAILABLE','training_peak_gpu_memory':'NOT_AVAILABLE','optimizer_lr':info['args']['lr'],'dropout':info['args']['dropout'],'source_files':['metrics.csv','run_info.json']}
  (args.output/'training'/f'{model}_history.json').write_text(json.dumps(rows,indent=2)+'\n',encoding='utf8')
 result={'source_a1_manifest':manifest,'models':config,'evaluation':{n:runs[n] for n in required},'beam_bleu_difference_lstm_minus_transformer':compare(runs['lstm_beam5']['evaluation']['overall']['bleu'],runs['transformer_beam5']['evaluation']['overall']['bleu']),'paired_bootstrap_lstm_minus_transformer':boot,'training_comparability':'NOT_VERIFIED: training GPU model and peak memory unavailable; do not treat durations as fair speed benchmark'}
 (tables/'comparison.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
 with (tables/'comparison.csv').open('w',encoding='utf8',newline='') as f:
  w=csv.writer(f);w.writerow(['model','strategy','bleu','seconds','sentences_per_second','peak_allocated_bytes','parameters']);
  for name in required:
   model='lstm' if name.startswith('lstm') else 'transformer';x=runs[name];w.writerow([model,'greedy' if name.endswith('greedy') else 'beam5',x['evaluation']['overall']['bleu'],x['stats']['inference_seconds'],x['stats']['sentences_per_second'],x['stats']['peak_allocated_bytes'],config[model]['parameters']])
 colors=['#35679e','#d18a27']; models=['lstm','transformer'];labels=['LSTM Attention','Transformer 3 layers']
 def save(fig,name):
  fig.tight_layout();fig.savefig(figs/(name+'.png'),dpi=300);fig.savefig(figs/(name+'.pdf'));plt.close(fig)
 def bars(name,title,ylabel,vals):
  fig,ax=plt.subplots(figsize=(7,5));b=ax.bar(labels,vals,color=colors);ax.set_title(title);ax.set_ylabel(ylabel);ax.set_ylim(0,max(vals)*1.2);ax.bar_label(b,fmt='%.2f',padding=3);save(fig,name)
 bars('beam_bleu','Beam-5 translation quality','Corpus SacreBLEU',[runs[m+'_beam5']['evaluation']['overall']['bleu'] for m in models]);
 if all(config[m].get('parameters') is not None for m in models):bars('parameters','Model parameter count','Parameters (millions)',[config[m]['parameters']/1e6 for m in models])
 bars('decode_time','Beam-5 decoding time','Seconds / 1,268 sentences',[runs[m+'_beam5']['stats']['inference_seconds'] for m in models]);bars('throughput','Beam-5 decoding throughput','Sentences / second',[runs[m+'_beam5']['stats']['sentences_per_second'] for m in models])
 groups=['le_10','11_20','21_30','gt_30'];fig,ax=plt.subplots(figsize=(8,5))
 for m,c,l in zip(models,colors,labels):ax.plot(['≤10','11–20','21–30','>30'],[runs[m+'_beam5']['evaluation']['by_length'][g]['bleu'] for g in groups],marker='o',label=l,color=c)
 ax.set_ylim(0,40);ax.set_title('Beam-5 BLEU by source length');ax.set_xlabel('Source words (whitespace split)');ax.set_ylabel('Corpus SacreBLEU');ax.legend();save(fig,'bleu_by_length')
 fig,ax=plt.subplots(figsize=(7,5))
 for m,c,l in zip(models,colors,labels):
  r=runs[m+'_beam5'];ax.scatter(r['stats']['inference_seconds'],r['evaluation']['overall']['bleu'],color=c,label=l,s=80)
 ax.set_xlim(left=0);ax.set_ylim(0,35);ax.set_title('Beam-5 quality–speed trade-off');ax.set_xlabel('Seconds / 1,268 sentences');ax.set_ylabel('Corpus SacreBLEU');ax.legend();save(fig,'quality_speed')
 if all(history.values()):
  fig,axes=plt.subplots(1,2,figsize=(11,4),sharey=True)
  for ax,m,l in zip(axes,models,labels):
   rows=history[m];ax.plot([int(r['epoch']) for r in rows],[float(r['train_loss']) for r in rows],label='Train');ax.plot([int(r['epoch']) for r in rows],[float(r['val_loss']) for r in rows],label='Validation');ax.set_title(l);ax.set_xlabel('Epoch');ax.set_ylabel('Loss');ax.legend()
  fig.suptitle('Training history from supplied logs');save(fig,'training_loss')
  fig,ax=plt.subplots(figsize=(8,5))
  for m,c,l in zip(models,colors,labels):ax.plot([int(r['epoch']) for r in history[m]],[float(r['epoch_time_s']) for r in history[m]],label=l,color=c)
  ax.set_title('Logged epoch duration (GPU hardware not verified)');ax.set_xlabel('Epoch');ax.set_ylabel('Seconds');ax.legend();save(fig,'epoch_time')
 print('COMPARISON_COMPLETE',json.dumps({'bootstrap':boot,'training':config},ensure_ascii=True),flush=True)
if __name__=='__main__':main()
