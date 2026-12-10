"""Portable bridge to the frozen RTP adapters; one backbone per process."""
from __future__ import annotations
import importlib.util
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'rtp/runtime'),str(ROOT/'rtp/hsar'),str(ROOT/'rtp/psp')]

def load_module(backbone):
    path=ROOT/'rtp/adapters'/backbone/'rtp_runner.py'
    spec=importlib.util.spec_from_file_location('public_rtp_'+backbone,path)
    module=importlib.util.module_from_spec(spec)
    sys.modules[spec.name]=module
    spec.loader.exec_module(module)
    return module

class ModelAPI:
    def __init__(self,backbone,model_path,config):
        import torch
        import numpy as np
        torch.manual_seed(39328);np.random.seed(39328)
        self.backbone=backbone;self.cfg=dict(config,model=str(model_path));self.m=load_module(backbone)
        if backbone=='internvl3':
            self.model,self.tokenizer=self.m.load_model(str(model_path),int(config['vision_microbatch_size']),int(config['language_mlp_chunk_size']),int(config['language_norm_chunk_size']))
            self.model.img_context_token_id=self.tokenizer.convert_tokens_to_ids('<IMG_CONTEXT>')
        else:
            self.model,self.processor=self.m.load_model(str(model_path),int(config['max_pixels']))
            cls=self.m.Qwen25Adapter if backbone=='qwen25' else self.m.Qwen3Adapter
            self.adapter=cls(self.model,self.processor)

    def localize(self,row,out):
        if self.backbone=='internvl3':
            return self.m.localize_sample(self.model,self.tokenizer,row,self.cfg,Path(out))
        from rtp_runtime import localize_sample
        return localize_sample(self.adapter,row,self.cfg,Path(out))

    def observe(self,row,loc,out):
        from rtp_runtime import flatten_candidates,observe_candidates
        records=loc['records']
        if all(len(r['boxes'])==1 for r in records):
            return 'singleton_shortcut',[]
        if self.backbone=='internvl3':
            from PIL import Image
            with Image.open(row['image']) as image:image=image.convert('RGBA')
            return self.m.observe_candidates(self.model,self.tokenizer,row,image,records,flatten_candidates(records),int(self.cfg['max_tiles']),Path(out),loc['localization_signature'],observation_batch_patches=1)
        return observe_candidates(self.adapter,row,records,flatten_candidates(records),self.cfg,Path(out),loc['localization_signature'])

    def answer(self,row,records=None):
        """Same native prompts and final inputs as the transfer experiment."""
        import re
        from PIL import Image
        prompt=str(row.get('Text',row.get('question','')))
        if self.backbone in {'qwen25','qwen3'}:
            if 'return exactly one uppercase option letter' not in prompt.lower():
                prompt+=self.m.ANSWER_INSTRUCTION
        elif 'answer with the option' not in prompt.lower():
            prompt+="\nAnswer with the option's letter from the given choices directly."
        if self.backbone=='internvl3':
            with Image.open(row['image']) as image:original=image.convert('RGBA')
            rendered=[] if records is None else [self.m.lpd_for_records(original,records)]
            raw=self.m.model_chat(self.model,self.tokenizer,[original]+rendered,prompt,int(self.cfg['max_tiles']),1024,pack_images=True)
            match=re.search(r'(?:^|\b)([A-D])(?:\b|$)',raw.upper())
            return (match.group(1) if match else ''),raw
        rendered=[] if records is None else self.adapter.render_records(row['image'],records)
        _,_,_,inputs,_=self.m.get_inputs(self.m.messages([row['image']]+rendered,prompt),self.processor,self.model)
        output,_=self.m.messages2out(self.model,self.processor,inputs,max_new_tokens=int(self.cfg.get('answer_max_new_tokens',1024)),use_cache=True)
        raw=str(output[0] if output else '')
        return self.m.answer_letter(raw),raw
