#!/usr/bin/env python3
"""Prepare the paper's frozen transfer splits from original TreeBench/ZoomBench data."""
import argparse,base64,csv,hashlib,json,re,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]

sys.path.insert(0, str(ROOT / 'experiments/common'))
from transfer_inputs import check_clusters, frozen_rows, rgb_cluster


def split_options(query):
    matches=list(re.finditer(r'(?m)^\s*([A-Z])[.)]\s+',query));options={}
    for j,m in enumerate(matches):
        options[m[1]]=re.split(r'(?im)^\s*Answer with\b',query[m.end():matches[j+1].start() if j+1<len(matches) else None])[0].strip()
    stem=query[:matches[0].start()].strip() if matches else query.strip()
    return stem,options

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',choices=['tree','zoom'],required=True)
    p.add_argument('--source',type=Path,required=True,help='TreeBench.tsv or original ZoomBench test.parquet')
    p.add_argument('--output-dir',type=Path,required=True)
    a=p.parse_args()
    byid=frozen_rows(a.dataset)
    a.output_dir.mkdir(parents=True,exist_ok=True);images=a.output_dir/'images';images.mkdir(exist_ok=True)
    def source_rows():
        if a.dataset=='tree':
            csv.field_size_limit(sys.maxsize)
            with a.source.open() as f:yield from csv.DictReader(f,delimiter='\t')
        else:
            import pyarrow.parquet as pq
            for batch in pq.ParquetFile(a.source).iter_batches(batch_size=8):yield from batch.to_pylist()
    rows={}
    for r in source_rows():
        sid=str(r['index'] if a.dataset=='tree' else r['id'])
        if sid not in byid:continue
        if sid in rows:raise ValueError('Duplicate dataset ID: '+sid)
        if a.dataset=='tree':
            stem=r['question'].strip();options={k:r[k].strip() for k in 'ABCDEFGHIJK' if r.get(k,'').strip()}
            raw=base64.b64decode(r['image']);gt=r['answer'];category=r['category']
        else:
            stem,options=split_options(r['query']);gt=r['response'];category='not_released_per_row'
            image=r['image'];raw=image['bytes'] if isinstance(image,dict) else image
            if isinstance(raw,str):raw=base64.b64decode(raw)
        text=stem+'\n\n'+'\n'.join(f'({k}) {v}' for k,v in options.items())
        if list(options)!=list('ABCD') or gt not in options:raise ValueError('Native option format differs: '+sid)
        e=byid[sid]
        if gt!=e['gt']:raise ValueError('Ground-truth label differs: '+sid)
        if hashlib.sha256(raw).hexdigest()!=e['image_sha256']:raise ValueError('Image bytes differ: '+sid)
        if hashlib.sha256(text.encode()).hexdigest()!=e['text_sha256']:raise ValueError('Question/options differ: '+sid)
        image=images/(sid+'.img')
        if image.exists() and image.read_bytes()!=raw:raise FileExistsError(image)
        image.write_bytes(raw)
        rows[sid]=dict(id=sid,Text=text,gt=gt,category=category,image=str(image.resolve()),rgb_cluster=rgb_cluster(image))
    if set(rows)!=set(byid):raise ValueError('Missing IDs: '+str(sorted(set(byid)-set(rows))))
    check_clusters(a.dataset, rows.values())
    out=a.output_dir/'manifest.json'
    if out.exists():raise FileExistsError(out)
    out.write_text(json.dumps(dict(dataset=a.dataset,rows=[rows[str(r['id'])] for r in byid.values()]),ensure_ascii=False,indent=2)+'\n')
    print('Prepared',len(rows),'verified rows:',out)
if __name__=='__main__':main()
