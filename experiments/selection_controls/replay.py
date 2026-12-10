#!/usr/bin/env python3
"""Replay selector controls. Saved evidence runs on CPU; new answers require a model."""
import argparse,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(Path(__file__).resolve().parent),str(ROOT/'experiments/common'),str(ROOT/'rtp/runtime')]

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',type=Path,required=True,help='JSONL with id, records_full and observations')
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--variants',default='full,odds_top1,odds_top2,global_prefix,role_floor_prefix,shuffle_full')
    p.add_argument('--backbone',choices=['qwen25','qwen3','internvl3'],required=True)
    p.add_argument('--seed',type=int,choices=[39328,20261030,20261031],default=39328)
    p.add_argument('--model-path',type=Path)
    p.add_argument('--config',type=Path,help='Original run config.json, required with model-path')
    p.add_argument('--manifest',type=Path,help='Prepared rows containing Text and image, required for decoding')
    a=p.parse_args()
    from controls import select,VARIANTS
    variants=a.variants.split(',')
    if set(variants)-set(VARIANTS):p.error('Unknown variant')
    api=None;meta={}
    if a.model_path:
        # The manifest supplies the original image/question, not cached answers.
        if not a.config or not a.manifest:p.error('Decoding requires --config and --manifest')
        from model_api import ModelAPI
        api=ModelAPI(a.backbone,a.model_path,json.loads(a.config.read_text()))
        meta={str(r['id']):r for r in json.loads(a.manifest.read_text())['rows']}
    if a.output.exists():raise FileExistsError(a.output)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    from controls import flatten as flatten_candidates
    if api:
        from rtp_runtime import records_from_selection
    with a.output.open('x') as f:
        for line in a.input.open():
            if not line.strip():continue
            r=json.loads(line);records=r['records_full'];entries=flatten_candidates(records)
            for variant in variants:
                chosen=select(variant,records,r['observations'],backbone=a.backbone,sample_id=str(r['id']),seed=a.seed)
                out=dict(id=r['id'],variant=variant,seed=a.seed,selected_indices=chosen,selected_count=len(chosen))
                if api:
                    # Re-decode the changed packet; source answers are not reused.
                    row=meta[str(r['id'])];answer,raw=api.answer(row,records_from_selection(records,entries,chosen))
                    out.update(answer=answer,raw=raw,gt=row['gt'])
                f.write(json.dumps(out)+'\n')
if __name__=='__main__':main()
