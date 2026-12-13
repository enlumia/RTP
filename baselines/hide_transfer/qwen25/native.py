"""Separate-process native HiDe: preserve original TAD, LPD, prompts and decoder."""
from common import *
import base64,collections,functools,gc,io,traceback
def main():
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--limit',type=int);args=parser.parse_args()
    rows=manifest();out=ROOT/'qwen25_hide';out.mkdir(exist_ok=True)
    source=REL/'baselines/hide/qwen25';sys.path.insert(0,str(source))
    import inference as native
    from modeling_qwen2_5_vl_re_infer import Qwen2_5_VLForConditionalGeneration
    from transformers import AutoProcessor
    import numpy as np,torch,transformers
    from PIL import Image
    torch.manual_seed(39328);np.random.seed(39328)
    model=Qwen2_5_VLForConditionalGeneration.from_pretrained(CONFIG['model'],torch_dtype=torch.bfloat16,attn_implementation='flash_attention_2',device_map='cuda:0').eval()
    processor=AutoProcessor.from_pretrained(CONFIG['model'],use_fast=True,min_pixels=256*28*28,max_pixels=16384*28*28)
    stage={'name':'setup'};forwards=collections.Counter();generations=collections.Counter();measurement={};last_input={};search_input={};timings={}
    forward=model.forward;generate=model.generate
    @functools.wraps(forward)
    def tracked_forward(*args,**kwargs):forwards[stage['name']]+=1;return forward(*args,**kwargs)
    @functools.wraps(generate)
    def tracked_generate(*args,**kwargs):generations[stage['name']]+=1;return generate(*args,**kwargs)
    model.forward=tracked_forward;model.generate=tracked_generate
    get=native.get_inputs
    @functools.wraps(get)
    def capture(*args,**kwargs):
        value=get(*args,**kwargs);inputs=value[3];grid=inputs.get('image_grid_thw');merge=int(processor.image_processor.merge_size)
        measurement.clear();measurement.update(visual_tokens=sum(int(t*h*w//(merge*merge)) for t,h,w in grid.detach().cpu().tolist()) if grid is not None else 0,image_grid_thw=grid.detach().cpu().tolist() if grid is not None else [])
        last_input.clear();last_input.update(input_ids=inputs['input_ids'][0].detach().cpu().tolist(),template_text=value[0])
        return value
    native.get_inputs=capture
    old_out=native.messages2out;old_att=native.messages2att;old_boxes=native.from_img_and_att_get_cropbox
    def wrap_phase(fn,name):
        @functools.wraps(fn)
        def call(*args,**kwargs):
            previous=stage['name'];stage['name']=name;torch.cuda.synchronize();t=time.perf_counter()
            try:return fn(*args,**kwargs)
            finally:torch.cuda.synchronize();timings[name]=timings.get(name,0)+time.perf_counter()-t;stage['name']=previous
        return call
    def output(*args,**kwargs):return wrap_phase(old_out,'final_answer' if generations['entity'] else 'entity')(*args,**kwargs)
    def capture_attention(*args,**kwargs):
        search_input.clear();search_input.update(last_input)
        return wrap_phase(old_att,'attention')(*args,**kwargs)
    native.messages2out=output;native.messages2att=capture_attention
    timed_boxes=wrap_phase(old_boxes,'candidate_and_layout')
    def compatible_boxes_call(*args,**kwargs):
        # The released empty-entity fallback passes qwen_processor as an extra
        # positional argument, although Get_box.from_img_and_att_get_cropbox
        # has no processor parameter. Remove only that redundant argument.
        if len(args)==9 and args[1] is processor:
            args=(args[0],)+args[2:]
        return timed_boxes(*args,**kwargs)
    native.from_img_and_att_get_cropbox=compatible_boxes_call
    # Original renderer unconditionally saves three debug PNGs. Suppress only those
    # side effects; in-memory crops and base64 encoding follow native functions.
    original_save=Image.Image.save
    def save_without_debug(self,fp,*args,**kwargs):
        if isinstance(fp,(str,Path)) and Path(fp).name.startswith('case_SPAR_'):return None
        return original_save(self,fp,*args,**kwargs)
    Image.Image.save=save_without_debug
    dump(out/'environment.json',dict(time_utc=now(),torch=torch.__version__,transformers=transformers.__version__,gpu=torch.cuda.get_device_name(0),model_path=CONFIG['model'],source_code=str(source),native_attention_layer=15,sigma=3,alpha=.7,max_pixels=16384,greedy_max_tokens=1024,entity_prompt='Native once_infer receives the complete normalized MCQ, unchanged from released baseline.',final_prompt='Native suffix preserved; differs from RTP strict-uppercase suffix.',debug_write_suppression='case_SPAR PNG side effects only; CPU pixel parity checked before queue.'))
    done={r['id'] for r in read(out/'results.jsonl')};progress('hide',state='running',completed=len(done),expected=len(rows))
    for row in rows[:args.limit]:
        sid=row['id']
        if sid in done:continue
        guard();assert sha(row['image'])==row['image_sha256'];torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats()
        timings.clear();forwards.clear();generations.clear();measurement.clear();search_input.clear();stage['name']='native_setup'
        progress('hide',state='running',completed=len(done),expected=len(rows),current_id=sid)
        item=dict(id=sid,Text=row['Text'],image=row['image']);messages=[dict(role='user',content=[dict(type='image',image=row['image'])])]
        assert not {'gt','bbox','gt_boxes_raw','geometry_boxes','crop_image'}&set(item)
        result=dict(id=sid,gt=row['gt'],image=row['image'],image_sha256=row['image_sha256'],image_rgb_sha256=row['rgb_cluster'],rgb_cluster=row['rgb_cluster'],cell=row['cell'])
        start=time.perf_counter()
        try:
            values=native.once_infer(model,processor,item,messages,[row['image']],[row['image']],row['Text'],[3],[.7])['3']['0.7']
            torch.cuda.synchronize();elapsed=time.perf_counter()-start
            entity,raw,crop_list,crops,final_messages,words,components,boxes,maps=values
            raw=str(raw[0]);match=__import__('re').search(r'(?:^|\b)([A-D])(?:\b|$)',raw.upper());answer=match.group(1) if match else ''
            payload=[]
            folder=out/'artifacts'/sid;folder.mkdir(parents=True,exist_ok=True)
            for j,crop in enumerate(crops):
                data=base64.b64decode(crop.split(',',1)[1]) if isinstance(crop,str) else None
                if data is not None:
                    path=folder/f'final_crop_{j}.img'
                    if not path.exists():
                        with path.open('xb') as f:f.write(data)
                    with Image.open(io.BytesIO(data)) as im:payload.append(dict(render_signature(im),encoded_sha256=digest(data),path=str(path)))
            arrays={};mapmeta=[]
            for image_idx,tokenmaps in maps.items():
                for tokenidx,entry in tokenmaps.items():
                    name=f'image{image_idx}_token{tokenidx}';arrays[name]=np.asarray(entry[0]);mapmeta.append(dict(image_idx=int(image_idx),token_idx=int(tokenidx),array=name))
            np.savez_compressed(folder/'attention_maps.npz',**arrays)
            dump(folder/'attention_meta.json',dict(maps=mapmeta,entity=entity,words=words,raw_components=components,normalized_merged_boxes=boxes,coordinate_convention='normalized xyxy returned by native compact_and_center; not already pixels.'))
            dump(folder/'attention_input.json',dict(search_input))
            result.update(status='ok',answer=answer,raw=raw,entity=entity,bounding_boxes=boxes,raw_components=components,final_input_measurements=dict(measurement),render_payload=payload,final_prompt=final_messages[-1]['content'][-1]['text'],runtime=dict(end_to_end_seconds=elapsed,phase_seconds=dict(timings),forward_calls=dict(forwards),generation_calls=dict(generations),peak_allocated_mib=torch.cuda.max_memory_allocated()/1024**2),base_answer_calls=0)
            append(out/'results.jsonl',result);done.add(sid);del values,maps,arrays,crops
        except BaseException as e:
            result.update(status='error',error_type=type(e).__name__,error=str(e),traceback=traceback.format_exc());append(out/'failures.jsonl',result);raise
        progress('hide',state='running',completed=len(done),expected=len(rows),current_id=sid,last_seconds=elapsed)
        print(json.dumps(dict(id=sid,completed=len(done),expected=len(rows),seconds=round(elapsed,2))),flush=True);gc.collect()
    if args.limit:
        progress('hide',state='smoke_complete',completed=len(done),expected=len(rows));return
    assert done=={r['id'] for r in rows};progress('hide',state='complete',completed=len(rows),expected=len(rows))
if __name__=='__main__':main()
