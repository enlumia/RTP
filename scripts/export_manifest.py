#!/usr/bin/env python3
"""Prepare input rows for selector replay using the same main-run data loaders."""
import argparse
import json
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',choices=['vstar','hr4k','hr8k'],required=True)
    p.add_argument('--dataset-path',type=Path,required=True)
    p.add_argument('--workspace-root',type=Path,default=ROOT)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--image-cache-dir',type=Path,help='HR-Bench image extraction directory')
    p.add_argument('--ids',default='all',help='Optional comma-separated sample IDs')
    a=p.parse_args()
    for sub in ['runtime','hsar','psp']:sys.path.insert(0,str(ROOT/'rtp'/sub))
    from rtp_runtime import iter_vstar,iter_hrbench,parse_ids
    if a.output.exists():raise FileExistsError(a.output)
    if not a.dataset_path.is_file():raise FileNotFoundError(a.dataset_path)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    ids=parse_ids(a.ids)
    if a.dataset=='vstar':items=iter_vstar(a.dataset_path,ids,a.workspace_root)
    else:items=iter_hrbench(a.dataset_path,a.image_cache_dir or a.output.parent/'image_cache',ids)
    rows=[]
    for item in items:
        rows.append(dict(id=str(item['id']),Text=item['Text'],image=str(Path(item['image']).resolve()),gt=item['Ground truth'],category=item.get('category',''),group_id=str(item['group_id'])))
    if not rows:raise ValueError('No samples matched the requested IDs')
    if ids is not None and {int(r['id']) for r in rows}!=ids:raise ValueError('Some requested IDs were not found')
    a.output.write_text(json.dumps(dict(dataset=a.dataset,rows=rows),ensure_ascii=False,indent=2)+'\n')
    print('Prepared',len(rows),'rows:',a.output)
if __name__=='__main__':main()
