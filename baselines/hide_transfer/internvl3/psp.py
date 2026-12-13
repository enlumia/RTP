"""Native HiDe+PSP only; no HSAR or standalone Base answering."""
import datetime as dt
import gc
import hashlib
import json
import os
import re
import sys
import time
import traceback
from pathlib import Path

sys.dont_write_bytecode=True
ROOT=Path(os.environ['RTP_NATIVE_WORKDIR'])
BASE=ROOT.parent/'native'
REL=Path(__file__).resolve().parents[3]
def now():return dt.datetime.now(dt.timezone.utc).isoformat()
def read(p):return [json.loads(l) for l in p.read_text().splitlines() if l.strip()] if p.exists() else []
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def append(p,x):
    with p.open('a') as f:f.write(json.dumps(x,ensure_ascii=False)+'\n');f.flush()
def dump(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')

def main():
    protocol=json.loads((ROOT/'protocol.json').read_text());config=protocol['config']
    assert sha(ROOT/'manifest.json')==protocol['manifest_sha256'] and not protocol['base_model_result']
    for p,h in protocol['source_sha256'].items():assert sha(p)==h,p
    manifest=json.loads((ROOT/'manifest.json').read_text());meta={r['id']:r for r in manifest['rows']}
    fronts={r['id']:r for r in read(ROOT/'frontends.jsonl')};baseline={r['id']:r for r in read(BASE/'results.jsonl')}
    old=read(ROOT/'results.jsonl');assert len(old)==len({r['id'] for r in old});done={r['id'] for r in old}
    obs_cache={(r['id'],r['observation']['entry_idx']):r['observation'] for r in read(ROOT/'observation_rows.jsonl')}
    state=dict(status='loading_model',expected=len(manifest['rows']),completed=len(done),pid=os.getpid(),last_seen=now(),base_answer_calls=0)
    def stage(name,**kw):state.update(status=name,last_seen=now(),**kw);dump(ROOT/'state/progress.json',state)
    from frontend import core,upstream,signature
    sys.path.insert(0,str(REL/'rtp/psp'))
    from psp_selector import select_posterior_sufficient_pruning,option_null_observation_prompt,presence_observation_prompt
    import numpy as np
    import torch
    import transformers
    from PIL import Image
    from transformers import AutoModel,AutoTokenizer
    torch.manual_seed(39328);np.random.seed(39328);stage('loading_model')
    model=AutoModel.from_pretrained(config['model'],torch_dtype=torch.bfloat16,low_cpu_mem_usage=True,use_flash_attn=True,trust_remote_code=True,device_map='cuda:0').eval()
    tok=AutoTokenizer.from_pretrained(config['model'],trust_remote_code=True,use_fast=True)
    append(ROOT/'execution_sessions.jsonl',dict(time=now(),pid=os.getpid(),torch=torch.__version__,transformers=transformers.__version__,gpu=torch.cuda.get_device_name(0),runner_sha256=sha(__file__),protocol_sha256=sha(ROOT/'protocol.json')))
    def score(crop,prompt,symbols):
        # Same released InternVL PSP symbol-likelihood computation; native HiDe pixels/template.
        pixels,_=upstream.load_image(crop,max_num=config['max_tiles_per_view']);pixels=pixels.to(dtype=torch.bfloat16,device=model.device)
        _,input_ids,attention_mask,_=upstream.get_input(model,tok,pixels,'<image>\n'+prompt,{'max_new_tokens':1,'do_sample':False})
        with torch.inference_mode():
            features=model.extract_feature(pixels);embeds=model.language_model.get_input_embeddings()(input_ids)
            selected=input_ids==model.img_context_token_id
            assert int(selected.sum())==features.shape[0]*features.shape[1]
            embeds[selected]=features.reshape(-1,embeds.shape[-1]).to(embeds.device)
            output=model.language_model(inputs_embeds=embeds,attention_mask=attention_mask,use_cache=False,logits_to_keep=1)
            logits=output.logits[0,-1].float();values=[]
            for symbol in symbols:
                token_ids={int(v[0]) for spelling in [symbol,' '+symbol] if len(v:=tok.encode(spelling,add_special_tokens=False))==1}
                assert token_ids
                values.append(torch.logsumexp(logits[sorted(token_ids)],dim=0))
            probabilities=torch.softmax(torch.stack(values),dim=0).detach().cpu().tolist()
        del pixels,input_ids,attention_mask,features,embeds,output,logits,values
        torch.cuda.empty_cache()
        return dict(zip(symbols,map(float,probabilities)))
    for m in manifest['rows']:
        sid=m['id']
        if sid in done:continue
        start=time.perf_counter();front=fronts[sid];base=baseline[sid]
        stage('running',current_id=sid,substage='input');gpu_observations=0;cache_hits=0
        result=dict(id=sid,cell=m['cell'],rgb_cluster=m['rgb_cluster'],gt=m['gt'],category=m['category'],image_sha256=m['image_sha256'],base_answer_calls=0,baseline_answer=base['answer'],original_crop_parity=front.get('original_crop_parity'),roles=front['roles'],component_count=len(front['entries']))
        try:
            assert sha(m['image'])==m['image_sha256'];torch.cuda.reset_peak_memory_stats()
            observations=[];cache={};entries=front['entries'];roles=front['roles']
            if not front['eligible']:
                result.update(status='ok',psp_status='abstained',abstention_reason=front.get('reason','unmapped_components_or_missing_role'),answer=base['answer'],raw=base.get('raw',''),answer_source='paired_HiDe_preserved_input_abstention',selected_indices=list(range(len(entries))),visual_tokens=base.get('visual_tokens'),crop_signature=base.get('crop_signature'),diagnostics=dict(abstained=True),observations=[])
            else:
                with Image.open(m['image']) as source:image=source.convert('RGBA')
                family='option_null' if len(roles)==1 else 'presence'
                if all(n==1 for n in front['role_counts']):
                    selected_indices=list(range(len(entries)));diag=dict(abstained=True,reason='singleton_shortcut')
                else:
                    for j,entry in enumerate(entries):
                        stage('running',substage='PSP_observation',candidate=j+1,candidates=len(entries))
                        entity=roles[entry['entity_pos']]
                        symbols=['A','B','C','D','X'] if family=='option_null' else ['Y','N']
                        prompt=option_null_observation_prompt(entity,m['Text'],symbols) if family=='option_null' else presence_observation_prompt(entity)
                        crop,_=core.compact_evidence_crop(image,[entry['box']]);sig=signature(crop)
                        cache_key=hashlib.sha256(json.dumps([sig,prompt,symbols],ensure_ascii=False).encode()).hexdigest()
                        if (sid,j) in obs_cache:
                            obs=obs_cache[(sid,j)];assert obs['cache_key']==cache_key and obs['box']==entry['box'];cache_hits+=1
                            probs=obs['probabilities']
                        else:
                            if cache_key in cache:probs=cache[cache_key];cache_hits+=1;provenance='identical_crop_prompt_reuse'
                            else:probs=score(crop,prompt,symbols);gpu_observations+=1;provenance='fresh_symbol_forward'
                            valid=1-probs['X'] if family=='option_null' else probs['Y']
                            obs={**entry,'observation_prompt':prompt,'observation_symbols':symbols,'probabilities':probs,'valid_probability':float(valid),'evidence_bayes_factor':float(valid/max(1-valid,1e-12)),'crop_signature':sig,'cache_key':cache_key,'source':provenance}
                            append(ROOT/'observation_rows.jsonl',dict(id=sid,observation=obs));obs_cache[(sid,j)]=obs
                        cache[cache_key]=probs;observations.append(obs)
                    stage('running',substage='PSP_select');selected_indices,diag=select_posterior_sufficient_pruning(len(roles),range(len(entries)),observations)
                chosen=set(selected_indices);crop,boxes=core.compact_evidence_crop(image,[e['box'] for e in entries if e['entry_idx'] in chosen]);sig=signature(crop)
                if sig==base['crop_signature']:
                    raw=base['raw'];answer=base['answer'];source='identical_HiDe_render_reuse';visual_tokens=base['visual_tokens'];layout=base['layout']
                else:
                    stage('running',substage='PSP_final_answer')
                    pixels,layout=core.final_pixel_values(image,crop,config['max_tiles_per_view']);visual_tokens=int(len(pixels)*model.num_image_token)
                    pixels=pixels.to(dtype=torch.bfloat16,device=model.device)
                    with torch.inference_mode():raw=core.native_chat(model,tok,pixels,base['final_prompt'],max_new_tokens=config['final_max_new_tokens'])
                    match=re.search(r'(?:^|\b)([A-D])(?:\b|$)',raw.upper());answer=match.group(1) if match else '';source='fresh_native_HiDe_decoder';del pixels
                result.update(status='ok',psp_status='applied',observation_family=family,answer=answer,raw=raw,answer_source=source,selected_indices=selected_indices,selected_component_count=len(selected_indices),selected_merged_boxes=boxes,crop_signature=sig,visual_tokens=visual_tokens,layout=layout,diagnostics=diag,observations=observations)
                del image,crop
            result.update(gpu_observation_forwards=gpu_observations,observation_reuse_count=cache_hits,elapsed_seconds=time.perf_counter()-start,peak_allocated_mib=torch.cuda.max_memory_allocated()/1024**2)
        except Exception as e:
            result.update(status='error',answer='',raw='',error_type=type(e).__name__,error=str(e),traceback=traceback.format_exc(),gpu_observation_forwards=gpu_observations,observation_reuse_count=cache_hits,elapsed_seconds=time.perf_counter()-start)
            append(ROOT/'failures.jsonl',result);print(json.dumps(dict(id=sid,error=str(e))),flush=True)
        append(ROOT/'results.jsonl',result);done.add(sid)
        stage('running',completed=len(done),last_id=sid,substage='saved',last_seconds=round(time.perf_counter()-start,3))
        append(ROOT/'logs/heartbeat.jsonl',dict(time=now(),completed=len(done),id=sid,status=result['status']))
        print(json.dumps(dict(completed=len(done),expected=len(manifest['rows']),id=sid,status=result['status'],psp_status=result.get('psp_status'),candidates=result['component_count'],selected=result.get('selected_component_count'),observation_forwards=gpu_observations,seconds=round(time.perf_counter()-start,2),base_answer_calls=0)),flush=True)
        gc.collect();torch.cuda.empty_cache()
    stage('gpu_complete',completed=len(done),substage='finished');assert done=={r['id'] for r in manifest['rows']}
    print(f'HiDe+PSP complete: {len(done)} rows',flush=True)

if __name__=='__main__':
    try:main()
    except BaseException as e:
        append(ROOT/'logs/fatal.jsonl',dict(time=now(),error_type=type(e).__name__,error=str(e),traceback=traceback.format_exc()));raise
