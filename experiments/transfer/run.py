#!/usr/bin/env python3
"""Run RTP and fixed-candidate controls on the frozen ZoomBench/TreeBench split."""
import argparse,hashlib,json,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'experiments/common'),str(ROOT/'experiments/selection_controls'),str(ROOT/'rtp/runtime')]

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',choices=['zoom','tree'],required=True)
    p.add_argument('--backbone',choices=['qwen25','internvl3'],required=True)
    p.add_argument('--manifest',type=Path,required=True)
    p.add_argument('--model-path',type=Path,required=True)
    p.add_argument('--output-dir',type=Path,required=True)
    p.add_argument('--ids',help='Comma-separated IDs for an execution check')
    p.add_argument('--variants',default='full,all,mass_top1,odds_top1,odds_top2,odds_threshold,independent')
    args=p.parse_args()
    from controls import select,VARIANTS
    from model_api import ModelAPI
    from rtp_runtime import flatten_candidates,records_from_selection
    variants=args.variants.split(',')
    if set(variants)-set(VARIANTS):p.error('Unknown selector variant')
    config=json.loads((ROOT/'configs/transfer.json').read_text())[args.backbone]
    manifest=json.loads(args.manifest.read_text());rows=manifest['rows']
    expected=json.loads((ROOT/f'configs/{args.dataset}_manifest.json').read_text())['rows']
    expected={str(r['id']):r for r in expected}
    if len(rows)!=len(expected) or {str(r['id']) for r in rows}!=set(expected):raise ValueError('Manifest must contain exactly the frozen IDs')
    for r in rows:
        e=expected[str(r['id'])]
        if r['gt']!=e['gt']:raise ValueError('Ground-truth label differs: '+str(r['id']))
        if hashlib.sha256(r['Text'].encode()).hexdigest()!=e['text_sha256']:raise ValueError('Question/option order differs: '+str(r['id']))
        if hashlib.sha256(Path(r['image']).read_bytes()).hexdigest()!=e['image_sha256']:raise ValueError('Image differs: '+str(r['id']))
    if args.ids:rows=[r for r in rows if str(r['id']) in set(args.ids.split(','))]
    args.output_dir.mkdir(parents=True,exist_ok=True)
    target=args.output_dir/'results.jsonl'
    if target.exists():raise FileExistsError('Use a new output directory')
    (args.output_dir/'config.json').write_text(json.dumps(config,indent=2)+'\n')
    api=ModelAPI(args.backbone,args.model_path,config)
    for row in rows:
        started=time.perf_counter();row=dict(row,group_id=str(row['id']))
        loc=api.localize(row,args.output_dir)
        family,obs=api.observe(row,loc,args.output_dir)
        records=loc['records'];entries=flatten_candidates(records)
        arms={};answer,raw=api.answer(row);arms['base']={'answer':answer,'raw':raw}
        for variant in variants:
            ids=select(variant,records,obs)
            selected=records_from_selection(records,entries,ids)
            answer,raw=api.answer(row,selected)
            arms[variant]=dict(answer=answer,raw=raw,selected_indices=ids)
        value=dict(id=str(row['id']),gt=row['gt'],question=row['Text'],image=row['image'],records_full=records,observations=obs,observation_family=family,selected_indices=select('full',records,obs),arms=arms,wall_seconds=time.perf_counter()-started)
        with target.open('a') as f:f.write(json.dumps(value,ensure_ascii=False)+'\n')
        print(row['id'],{k:v['answer'] for k,v in arms.items()},flush=True)
if __name__=='__main__':main()
