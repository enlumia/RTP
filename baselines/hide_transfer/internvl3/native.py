"""HiDe-only runner. No Base QA, RTP localization, or PSP code is imported."""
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
def now():return dt.datetime.now(dt.timezone.utc).isoformat()
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def append(p,x):
    with p.open('a') as f:f.write(json.dumps(x,ensure_ascii=False)+'\n');f.flush()
def dump(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')
def rows(p):return [json.loads(l) for l in p.read_text().splitlines() if l.strip()] if p.exists() else []

def main():
    protocol=json.loads((ROOT/'protocol.json').read_text());config=protocol['config']
    assert sha(ROOT/'manifest.json')==protocol['manifest_sha256']
    assert not protocol['base_model_result'] and protocol['gpu_methods']==['HiDe']
    for p,h in protocol['source_sha256'].items():assert sha(p)==h,p
    manifest=json.loads((ROOT/'manifest.json').read_text())
    existing=rows(ROOT/'results.jsonl');assert len(existing)==len({r['id'] for r in existing})
    done={r['id'] for r in existing}
    status=dict(status='loading_model',expected=len(manifest['rows']),completed=len(done),last_seen=now(),pid=os.getpid(),base_answer_calls=0)
    def stage(name,**kw):
        status.update(status=name,last_seen=now(),**kw);dump(ROOT/'state/progress.json',status)
    sys.path.insert(0,protocol['source_code'])
    import numpy as np
    import torch
    import transformers
    from PIL import Image
    from transformers import AutoModel, AutoTokenizer
    import paper_repro_core as core
    from utiles_internvl import load_image
    torch.manual_seed(39328);np.random.seed(39328)
    model_start=time.perf_counter()
    stage('loading_model')
    model=AutoModel.from_pretrained(config['model'],torch_dtype=torch.bfloat16,low_cpu_mem_usage=True,use_flash_attn=True,trust_remote_code=True,device_map='cuda:0').eval()
    tokenizer=AutoTokenizer.from_pretrained(config['model'],trust_remote_code=True,use_fast=True)
    env=dict(time=now(),pid=os.getpid(),python=sys.version,torch=torch.__version__,transformers=transformers.__version__,gpu=torch.cuda.get_device_name(0),model_load_seconds=time.perf_counter()-model_start,runner_sha256=sha(__file__),protocol_sha256=sha(ROOT/'protocol.json'),base_answer_calls=0)
    append(ROOT/'execution_sessions.jsonl',env);print(json.dumps(env),flush=True)
    device=model.device
    for row in manifest['rows']:
        sid=row['id']
        if sid in done:continue
        stage('running',current_id=sid,substage='input')
        start=time.perf_counter();calls=[];sampledir=ROOT/'artifacts'/('sample_'+sid)
        result=dict(id=sid,cell=row['cell'],rgb_cluster=row['rgb_cluster'],category=row['category'],gt=row['gt'],image=row['image'],image_sha256=row['image_sha256'],status='running',base_answer_calls=0)
        try:
            assert sha(row['image'])==row['image_sha256']
            torch.cuda.empty_cache();torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
            with Image.open(row['image']) as source:image=source.convert('RGBA')
            pixels,blocks=load_image(image,max_num=config['max_tiles_per_view'])
            analysis_blocks=len(pixels);pixels=pixels.to(torch.bfloat16).to(device)
            entity_prompt=core.ENTITY_PROMPT+row['Text'].split('\n')[0]+'\nAnswer: '
            final_prompt='<image>\n'+row['Text']+core.ANSWER_SUFFIX
            times={}
            with torch.inference_mode():
                stage('running',substage='entity');t=time.perf_counter()
                entity=core.native_chat(model,tokenizer,None,entity_prompt,max_new_tokens=config['entity_max_new_tokens']);calls.append('entity_text_only')
                times['entity_seconds']=time.perf_counter()-t
                stage('running',substage='attention');t=time.perf_counter()
                question,attention,img_start,img_end=core.attention_payload(model,tokenizer,pixels,entity,config['selected_layer'])
                maps,boxes=core.attention_to_boxes(model,tokenizer,pixels,[blocks],image,question,attention,img_start,img_end,config['sigma'],config['alpha'])
                torch.cuda.synchronize();times['attention_seconds']=time.perf_counter()-t
                stage('running',substage='compact_crop');t=time.perf_counter()
                crop,saved_boxes=core.compact_evidence_crop(image,boxes)
                artifacts=core.save_artifacts(ROOT/'artifacts',sid,config['sigma'],config['alpha'],maps,saved_boxes,entity)
                crop_signature=hashlib.sha256(str((crop.mode,crop.size)).encode()+crop.tobytes()).hexdigest()
                final_pixels,layout=core.final_pixel_values(image,crop,config['max_tiles_per_view'])
                del pixels,attention,maps
                final_pixels=final_pixels.to(torch.bfloat16).to(device)
                times['crop_seconds']=time.perf_counter()-t
                stage('running',substage='hide_final_answer');t=time.perf_counter()
                raw=core.native_chat(model,tokenizer,final_pixels,final_prompt,max_new_tokens=config['final_max_new_tokens']);calls.append('hide_final_original_plus_crop')
                torch.cuda.synchronize();times['answer_seconds']=time.perf_counter()-t
            assert calls==['entity_text_only','hide_final_original_plus_crop']
            match=re.search(r'(?:^|\b)([A-D])(?:\b|$)',raw.upper())
            answer=match.group(1) if match else ''
            result.update(status='ok',answer=answer,raw=raw,entity=entity,question_sha256=hashlib.sha256(row['Text'].encode()).hexdigest(),final_prompt=final_prompt,final_prompt_sha256=hashlib.sha256(final_prompt.encode()).hexdigest(),entity_prompt_sha256=hashlib.sha256(entity_prompt.encode()).hexdigest(),bounding_boxes=saved_boxes,unmerged_box_count=len(boxes),merged_box_count=len(saved_boxes),artifacts=artifacts,crop_size=list(crop.size),crop_signature=crop_signature,analysis_visual_blocks=analysis_blocks,visual_tokens=int(len(final_pixels)*model.num_image_token),layout=layout,chat_calls=calls,runtime=dict(**times,algorithm_seconds=time.perf_counter()-start,peak_allocated_mib=torch.cuda.max_memory_allocated()/1024**2,peak_reserved_mib=torch.cuda.max_memory_reserved()/1024**2))
            del final_pixels,image,crop
        except Exception as e:
            result.update(status='error',answer='',error_type=type(e).__name__,error=str(e),traceback=traceback.format_exc(),chat_calls=calls,elapsed_seconds=time.perf_counter()-start)
            append(ROOT/'failures.jsonl',result)
            print(json.dumps(dict(id=sid,error=str(e))),flush=True)
        append(ROOT/'results.jsonl',result);done.add(sid)
        stage('running',completed=len(done),last_id=sid,last_seconds=round(time.perf_counter()-start,3),substage='saved')
        append(ROOT/'logs/heartbeat.jsonl',dict(time=now(),completed=len(done),last_id=sid,status=result['status']))
        print(json.dumps(dict(completed=len(done),expected=len(manifest['rows']),id=sid,status=result['status'],answer=result['answer'],seconds=round(time.perf_counter()-start,3),base_answer_calls=0)),flush=True)
        gc.collect();torch.cuda.empty_cache()
    stage('gpu_complete',completed=len(done),substage='finished')
    assert done=={r['id'] for r in manifest['rows']}
    print(f'HiDe complete: {len(done)} rows',flush=True)

if __name__=='__main__':
    try:main()
    except BaseException as e:
        append(ROOT/'logs/fatal.jsonl',dict(time=now(),error_type=type(e).__name__,error=str(e),traceback=traceback.format_exc()))
        raise
