"""Replay the selected beam-5 path and export real decoder attention on CPU."""
import argparse, hashlib, json, math, pathlib, subprocess
import numpy as np
import sentencepiece as spm
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from src.data.dataloader import IWSLT15Dataset, collate_fn
from src.decoding.beam_search import beam_search
from src.models.lstm_seq2seq import Seq2SeqLSTM
from src.models.transformer import Transformer

ROOT=pathlib.Path(__file__).resolve().parents[2]
EXPECTED={'lstm':'c2f9b4e1c385cfef0962d1b0a79c4c89aa9eb0020c2ce458db90ef547d78111f','transformer':'df423866cb83336bc1336dd406d1213c494995472fb4834ebfd609d3f7851d25'}

def sha(path):
 h=hashlib.sha256()
 with open(path,'rb') as f:
  for b in iter(lambda:f.read(4194304),b''):h.update(b)
 return h.hexdigest()

def validate_attention(a):
 if not np.isfinite(a).all() or (a < -1e-7).any():raise ValueError('invalid attention values')
 if not np.allclose(a.sum(axis=-1),1,atol=2e-5):raise ValueError('attention rows do not sum to one')

def replay(model, src, ids, kind):
 """Row t is attention used to predict ids[t], with previous token BOS/ids[t-1]."""
 inputs=torch.tensor([[2]+ids[:-1]],dtype=torch.long,device=src[0].device)
 if kind=='lstm':_,attention=model(*src,inputs,return_attention=True);return attention[0]
 _,attention=model(src[0],inputs,return_attn=True);return attention[0]

def fig_heat(a, xs, ys, title, path, vmax=None):
 fig,ax=plt.subplots(figsize=(max(8,0.30*len(xs)+3),max(5,0.24*len(ys)+2)))
 im=ax.imshow(a,aspect='auto',interpolation='nearest',vmin=0,vmax=vmax or float(a.max()) or 1,cmap='viridis')
 ax.set_xticks(range(len(xs)),xs,rotation=90,fontsize=6);ax.set_yticks(range(len(ys)),ys,fontsize=6)
 ax.set_xlabel('Source SentencePiece tokens (includes EOS)');ax.set_ylabel('Generated SentencePiece tokens (includes EOS if generated)');ax.set_title(title);fig.colorbar(im,ax=ax,label='Attention weight');fig.tight_layout()
 fig.savefig(str(path)+'.png',dpi=300);fig.savefig(str(path)+'.pdf');plt.close(fig)

def fig_heads(attn, xs, ys, sentence_id, path):
 """Four original heads with identical color scale and explicit source/target axes."""
 vmax=float(attn.max())
 fig,axes=plt.subplots(2,2,figsize=(max(18,len(xs)*0.60),max(14,len(ys)*0.52)))
 for head,ax in enumerate(axes.flat):
  im=ax.imshow(attn[head],aspect='auto',interpolation='nearest',vmin=0,vmax=vmax,cmap='viridis')
  ax.set_title(f'Head {head+1}');ax.set_xticks(range(len(xs)),xs,rotation=90,fontsize=6);ax.set_yticks(range(len(ys)),ys,fontsize=6)
  ax.set_xlabel('Source SentencePiece tokens');ax.set_ylabel('Generated SentencePiece tokens')
 fig.subplots_adjust(left=.08,right=.88,bottom=.11,top=.91,wspace=.24,hspace=.38)
 cax=fig.add_axes([.91,.25,.015,.5]);fig.colorbar(im,cax=cax,label='Attention weight')
 fig.suptitle(f'Last decoder layer cross-attention — test #{sentence_id}')
 fig.savefig(str(path)+'.png',dpi=300,bbox_inches='tight');fig.savefig(str(path)+'.pdf',bbox_inches='tight');plt.close(fig)

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--lstm',required=True,type=pathlib.Path);p.add_argument('--transformer',required=True,type=pathlib.Path);p.add_argument('--a1-results',required=True,type=pathlib.Path);p.add_argument('--output',required=True,type=pathlib.Path);p.add_argument('--device',default='cpu',choices=['cpu']);args=p.parse_args()
 if args.output.exists() and any(args.output.iterdir()):raise SystemExit('Output exists and is not empty; refuse overwrite')
 args.output.mkdir(parents=True,exist_ok=True);torch.set_num_threads(2)
 expected={line.split(None,1)[1].strip():line.split(None,1)[0] for line in (ROOT/'src/data/SHA256SUMS').read_text().splitlines()}
 for rel in ['processed/test.en','processed/test.vi','tokenizer/spm_envi_bpe_8000.model']:
  raw=(ROOT/'src/data'/rel).read_bytes(); normalized=raw.replace(b'\r\n',b'\n') if rel.startswith('processed/') else raw
  if hashlib.sha256(normalized).hexdigest()!=expected[rel]:raise ValueError('dataset/tokenizer SHA mismatch: '+rel)
 data=IWSLT15Dataset('test');sp=data.tokenizer;sources=(ROOT/'src/data/processed/test.en').read_text(encoding='utf8').splitlines(); refs=(ROOT/'src/data/processed/test.vi').read_text(encoding='utf8').splitlines()
 rules=[('short',6,10,22),('medium',11,15,35),('long',31,34,65)]
 selected=[(name,next(i for i,s in enumerate(sources) if lo<=len(s.split())<=hi and len(data[i]['src_ids'])<=cap)) for name,lo,hi,cap in rules]
 git=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(); result={'source_git_sha':git,'selection_rule':'first test sentence in whitespace-length range and SentencePiece source-token cap, source includes EOS','examples':[],'checkpoint':{},'device':'cpu','precision':'fp32','decoding':'M3 beam=5 alpha=1 max=source_tokens_including_EOS+50','method':'replay decoder inputs [BOS] + hypothesis[:-1]; attention row t predicts hypothesis[t]; retain EOS; no renormalization','training_provenance':'TEAM_CONFIRMED via user relay; training hashes unknown'}
 cached={}; preds={kind:(args.a1_results/(kind+'_beam5')/'predictions.vi').read_text(encoding='utf8').splitlines() for kind in EXPECTED}
 for kind,path in [('lstm',args.lstm),('transformer',args.transformer)]:
  h=sha(path)
  if h!=EXPECTED[kind]:raise ValueError('checkpoint SHA mismatch '+kind)
  ck=torch.load(path,map_location='cpu',weights_only=True);model=Seq2SeqLSTM(dropout=ck['args']['dropout'],attention=True) if kind=='lstm' else Transformer(8000,n_layers=3,dropout=ck['args']['dropout']);model.load_state_dict(ck['model'],strict=True);model.eval()
  sd=ck['model']; assert all(torch.isfinite(v).all() for v in sd.values() if v.is_floating_point());params=sum(p.numel() for p in model.parameters());trainable=sum(p.numel() for p in model.parameters() if p.requires_grad)
  result['checkpoint'][kind]={'sha256':h,'epoch':ck['epoch'],'validation_loss':ck['val_loss'],'parameters':params,'trainable_parameters':trainable,'size_bytes':path.stat().st_size,'strict_load':True,'finite':True}
  for name,i in selected:
   batch=collate_fn([data[i]]);src=tuple(batch[k] for k in ('src_ids','src_lengths','src_padding_mask'))
   with torch.inference_mode():
    hyp=beam_search(model,*src,beam_size=5,length_alpha=1.0);n=int(hyp.lengths[0]);ids=hyp.token_ids[0,:n].tolist();attn=replay(model,src,ids,kind).cpu().numpy();again=replay(model,src,ids,kind).cpu().numpy()
   validate_attention(attn);assert np.allclose(attn,again,atol=1e-7);assert attn.shape[-2:]==(len(ids),len(src[0][0])); assert all(0<=t<8000 for t in ids)
   if kind=='transformer': assert attn.shape[0]==4
   xs=[sp.id_to_piece(int(x)) for x in src[0][0]];ys=[sp.id_to_piece(x) for x in ids];text=sp.decode([x for x in ids if x not in (0,2,3)]);match=text==preds[kind][i];sub=args.output/kind;sub.mkdir(exist_ok=True)
   np.savez_compressed(sub/(name+'.npz'),attention=attn,source_ids=src[0][0].numpy(),target_ids=np.asarray(ids,dtype=np.int64))
   meta={'name':name,'sentence_id_1based':i+1,'source':sources[i],'reference':refs[i],'prediction':text,'a1_prediction':preds[kind][i],'matches_a1':match,'source_ids':src[0][0].tolist(),'target_ids':ids,'source_labels':xs,'target_labels':ys,'finished':bool(hyp.finished[0]),'attention_shape':list(attn.shape),'row_sum_max_error':float(np.max(np.abs(attn.sum(-1)-1))),'replay_deterministic':bool(np.allclose(attn,again,atol=1e-7)),'special_tokens':'source EOS and generated EOS included; BOS used as decoder input only','checkpoint_sha256':h,'source_git_sha':git,'decoding':result['decoding']}
   (sub/(name+'.json')).write_text(json.dumps(meta,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
   mean=attn if kind=='lstm' else attn.mean(axis=0);validate_attention(mean);cached[(kind,name)]=(mean,xs,ys)
   fig_heat(mean,xs,ys,f'{kind.upper()} — test #{i+1} — beam 5',sub/(name+'_mean'))
   if kind=='transformer':
    vmax=float(attn.max())
    for head in range(attn.shape[0]):fig_heat(attn[head],xs,ys,f'Transformer head {head+1} — test #{i+1}',sub/(name+f'_head{head+1}'),vmax)
    fig_heads(attn,xs,ys,i+1,sub/(name+'_heads'))
   result['examples'].append({'model':kind,'name':name,'id':i+1,'matches_a1':match,'shape':list(attn.shape),'rows_sum_error':meta['row_sum_max_error'],'finished':meta['finished']});print(kind,name,'id',i+1,'shape',attn.shape,'matches A1',match,flush=True)
  del model,ck
 sub=args.output/'comparison';sub.mkdir(exist_ok=True)
 for name,i in selected:
  a,x1,y1=cached[('lstm',name)];b,x2,y2=cached[('transformer',name)];assert x1==x2
  fig,axes=plt.subplots(1,2,figsize=(max(16,len(x1)*0.65),max(6,max(len(y1),len(y2))*0.22)))
  for ax,(mat,x,y,title) in zip(axes,[(a,x1,y1,'LSTM Luong'),(b,x2,y2,'Transformer mean cross-attention')]):
   im=ax.imshow(mat,aspect='auto',vmin=0,vmax=max(float(a.max()),float(b.max())),cmap='viridis');ax.set_title(title);ax.set_xticks(range(len(x)),x,rotation=90,fontsize=5);ax.set_yticks(range(len(y)),y,fontsize=5);ax.set_xlabel('Source subwords');ax.set_ylabel('Generated subwords')
  fig.colorbar(im,ax=axes.ravel().tolist(),label='Attention weight',shrink=.7);fig.suptitle(f'Test #{i+1} — beam 5 (separate target sequences)');fig.savefig(sub/(name+'.png'),dpi=300,bbox_inches='tight');fig.savefig(sub/(name+'.pdf'),bbox_inches='tight');plt.close(fig)
 result['dataset']={k:sha(ROOT/'src/data'/k) for k in ['processed/test.en','processed/test.vi','tokenizer/spm_envi_bpe_8000.model']}
 (args.output/'selected_examples.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
 print('ATTENTION_EXPORT_COMPLETE',flush=True)
if __name__=='__main__':main()
