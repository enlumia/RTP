#!/usr/bin/env python3
"""Reproduce native HiDe and its PSP plug-in on the two reported transfer cells."""
import argparse,hashlib,importlib.util,json,os,subprocess,sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
RELEASE=HERE.parents[1]
def load_module(name,path):
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);sys.modules[name]=m;spec.loader.exec_module(m);return m

def dump(p,obj):
    p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return [json.loads(s) for s in Path(p).read_text().splitlines() if s.strip()]

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cell',choices=['zoom_qwen25','tree_internvl3'],required=True)
    p.add_argument('--manifest',type=Path,required=True)
    p.add_argument('--model-path',type=Path,required=True)
    p.add_argument('--output-dir',type=Path,required=True)
    p.add_argument('--stage',choices=['all','hide','map','psp'],default='all')
    a=p.parse_args()
    if a.stage=='all':
        for stage in ['hide','map','psp']:
            subprocess.run([sys.executable,str(__file__),'--cell',a.cell,'--manifest',str(a.manifest),'--model-path',str(a.model_path),'--output-dir',str(a.output_dir),'--stage',stage],check=True)
        return
    ds,backbone=a.cell.split('_');src=HERE/backbone;out=a.output_dir.resolve();rows=json.loads(a.manifest.read_text())['rows']
    out.mkdir(parents=True,exist_ok=True)
    model_identity={str(p.relative_to(a.model_path)):[p.stat().st_size,p.stat().st_mtime_ns] for p in a.model_path.glob('*.safetensors')}
    identity=dict(cell=a.cell,manifest_sha256=sha(a.manifest),model_path=str(a.model_path.resolve()),weights=model_identity,source_sha256={str(p.relative_to(HERE)):sha(p) for p in HERE.rglob('*.py')})
    identity_path=out/'input_identity.json'
    if identity_path.exists() and json.loads(identity_path.read_text())!=identity:raise ValueError('Existing run has different inputs, checkpoint or sources; use a new output directory')
    dump(identity_path,identity)
    source_hashes={str(p):sha(p) for p in src.rglob('*.py')}

    expected=json.loads((RELEASE/f'configs/{ds}_manifest.json').read_text())['rows'];expected={str(r['id']):r for r in expected}
    if {str(r['id']) for r in rows}!=set(expected) or len(rows)!=len(expected):raise ValueError('Use the complete frozen manifest')
    from PIL import Image
    for r in rows:
        r['id']=str(r['id']);e=expected[r['id']]
        if sha(r['image'])!=e['image_sha256'] or hashlib.sha256(r['Text'].encode()).hexdigest()!=e['text_sha256']:raise ValueError('Input differs: '+r['id'])
        if r['gt']!=e['gt']:raise ValueError('Ground-truth label differs: '+r['id'])
        r['image_sha256']=e['image_sha256']
        with Image.open(r['image']) as im:
            im=im.convert('RGB');r['image_rgb_sha256']=hashlib.sha256(str(im.size).encode()+im.tobytes()).hexdigest()
    os.environ['RTP_NATIVE_MODEL']=str(a.model_path.resolve())
    if backbone=='qwen25':
        out.mkdir(parents=True,exist_ok=True);os.environ['RTP_NATIVE_WORKDIR']=str(out)
        cfg=json.loads((RELEASE/'configs/transfer.json').read_text())['qwen25'];cfg['model']=str(a.model_path.resolve())
        dump(out/'settings.json',cfg);dump(out/'manifest606.json',dict(rows=rows))
        sys.path.insert(0,str(src))
        if a.stage=='hide':
            m=load_module('native_qwen_transfer',src/'native.py');sys.argv=[str(src/'native.py')];m.main()
        elif a.stage=='map':load_module('map_qwen_transfer',src/'frontend.py').main()
        else:
            dump(out/'psp_protocol.json',dict(status='FROZEN',frontend_manifest_sha256=sha(out/'hide_psp_frontend_manifest.json'),manifest606_sha256=sha(out/'manifest606.json'),source_sha256=source_hashes,environment_record='environment.json'))
            load_module('psp_qwen_transfer',src/'psp.py').main()
    else:
        native=out/'native';psp=out/'psp'
        for folder in [native/'state',native/'logs',psp/'state',psp/'logs']:folder.mkdir(parents=True,exist_ok=True)
        cfg=json.loads((src/'config.json').read_text());cfg['model']=str(a.model_path.resolve())
        if a.stage=='hide':
            os.environ['RTP_NATIVE_WORKDIR']=str(native)
            dump(native/'manifest.json',dict(rows=rows))
            dump(native/'protocol.json',dict(config=cfg,manifest_sha256=sha(native/'manifest.json'),base_model_result=False,gpu_methods=['HiDe'],source_sha256=source_hashes,source_code=str(src/'source')))
            load_module('native_internvl_transfer',src/'native.py').main()
        elif a.stage=='map':
            os.environ['RTP_NATIVE_WORKDIR']=str(psp);sys.path.insert(0,str(src))
            front=load_module('frontend',src/'frontend.py')
            from transformers import AutoTokenizer
            tokenizer=AutoTokenizer.from_pretrained(str(a.model_path),trust_remote_code=True,use_fast=True,local_files_only=True)
            template,system=front.get_template_identity()
            with (psp/'frontends.jsonl').open('x') as f:
                for r in read(native/'results.jsonl'):
                    if r['status']!='ok':raise RuntimeError('Native HiDe failed: '+r['id'])
                    f.write(json.dumps(front.reconstruct(r,tokenizer,template,system))+'\n')
            dump(psp/'manifest.json',dict(rows=rows))
            dump(psp/'protocol.json',dict(config=cfg,manifest_sha256=sha(psp/'manifest.json'),base_model_result=False,source_sha256=source_hashes))
        else:
            os.environ['RTP_NATIVE_WORKDIR']=str(psp);sys.path.insert(0,str(src));load_module('frontend',src/'frontend.py')
            load_module('psp_internvl_transfer',src/'psp.py').main()
if __name__=='__main__':main()
