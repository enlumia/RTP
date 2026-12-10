"""Answer-blind reconstruction of native Qwen2.5 HiDe components by entity role."""
from pathlib import Path
import os
import base64,hashlib,json,sys,traceback,collections
from PIL import Image
ROOT=Path(os.environ['RTP_NATIVE_WORKDIR'])
REL=Path(__file__).resolve().parents[3]
HIDE=REL/'baselines/hide/qwen25'
sys.path.insert(0,str(HIDE))
import Get_box
PREFIX='Search the following entities in the images: '

def read(p):return [json.loads(s) for s in Path(p).read_text().splitlines() if s.strip()]
def dump(p,x):
    q=Path(p);tmp=q.with_suffix(q.suffix+'.tmp');tmp.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n');tmp.replace(q)
def sig(im):return hashlib.sha256(str((im.mode,im.size)).encode()+im.tobytes()).hexdigest()
def split_roles(text):
    out=[];start=0
    for i,ch in enumerate(text):
        if ch==',':
            segment=text[start:i];left=len(segment)-len(segment.lstrip());right=len(segment.rstrip())
            if segment.strip():out.append((segment.strip(),start+left,start+right))
            start=i+1
    segment=text[start:];left=len(segment)-len(segment.lstrip());right=len(segment.rstrip())
    if segment.strip():out.append((segment.strip(),start+left,start+right))
    return out

def role_for_token(stream,start,end,entity_start,entity_end,spans):
    hits=[]
    for j,(_,a,b) in enumerate(spans):
        lo=max(start,entity_start+a);hi=min(end,entity_start+b)
        if lo<hi and any(c.isalnum() for c in stream[lo:hi]):hits.append(j)
    if len(hits)==1:return hits[0],'entity_text_overlap'
    if len(hits)>1:return None,'cross_role_token'
    text=stream[start:end]
    if start>=entity_start and end<=entity_end and spans:
        if ',' in text:
            preceding=[j for j,(_,a,b) in enumerate(spans) if entity_start+b<=start]
            return (preceding[-1] if preceding else 0),'delimiter_to_previous_role'
        if text.isspace():
            preceding=[j for j,(_,a,b) in enumerate(spans) if entity_start+b<=start]
            return (preceding[-1] if preceding else 0),'whitespace_to_previous_or_first_role'
    if start>=entity_end and spans and stream[start:end].strip() in {'','\n','\r','\r\n'}:
        return len(spans)-1,'closing_token_to_last_role'
    return None,'unassigned_non_entity_component'

def replay_signature(image_path,boxes):
    # Suppress only native debug PNG side effects; in-memory rendering stays exact.
    old=Image.Image.save
    def save(self,fp,*args,**kwargs):
        if isinstance(fp,(str,Path)) and Path(fp).name.startswith('case_SPAR_'):return None
        return old(self,fp,*args,**kwargs)
    Image.Image.save=save
    try:
        crops,_=Get_box.compact_and_center_with_relative_pos(0,1,str(image_path),boxes)
    finally:Image.Image.save=old
    result=[]
    for encoded in crops or []:
        payload=base64.b64decode(encoded.split(',',1)[1])
        from io import BytesIO
        with Image.open(BytesIO(payload)) as im:result.append(dict(mode=im.mode,size=list(im.size),sha256=hashlib.sha256(im.tobytes()).hexdigest()))
    return result

def reconstruct(row,hide):
    sid=row['id'];metadata_path=ROOT/'qwen25_hide/artifacts'/sid/'attention_meta.json'
    meta=json.loads(metadata_path.read_text());components=hide.get('raw_components') or {};word_map=meta.get('words') or {}
    raw_entity=hide.get('entity')
    # The released runner stores the generated entity sequence as a list whose
    # usual form is one exact comma-delimited string. Preserve that text byte
    # for byte; inserting spaces around commas would break native token-span
    # alignment. If a future output contains multiple strings, the released
    # prompt construction joins those entries with comma-space.
    if isinstance(raw_entity,list):
        entity=(str(raw_entity[0]).strip() if len(raw_entity)==1 else ', '.join(str(x).strip() for x in raw_entity if str(x).strip()))
    else:entity=str(raw_entity or '').strip()
    # The native empty-entity fallback searches the complete supplied question.
    fallback=not entity
    if fallback:
        roles=[str(row['Text'])];spans=[];stream='';offsets={};entity_start=entity_end=0;stream_ok=True
    else:
        spans=split_roles(entity);roles=[x[0] for x in spans]
        token_parts=[];offsets={};cursor=0
        for key,value in sorted(word_map.items(),key=lambda kv:int(kv[0])):
            if str(key)=='-1':continue
            value=str(value);offsets[str(key)]=(cursor,cursor+len(value));token_parts.append(value);cursor+=len(value)
        stream=''.join(token_parts)
        if not stream.startswith(PREFIX):
            # Some tokenizers put a leading whitespace token before the literal prefix.
            pos=stream.find(PREFIX)
        else:pos=0
        if pos<0:stream_ok=False;entity_start=entity_end=0
        else:
            entity_start=pos+len(PREFIX)
            entity_read=stream[entity_start:].split('\n',1)[0].strip()
            stream_ok=(entity_read==entity)
            entity_end=entity_start+len(entity_read)
    entries=[];unassigned=[];mapping={};invalid=[]
    keys=sorted(components,key=lambda z:int(z))
    for key in keys:
        token=str(key)
        if fallback:role=0;reason='native_empty_entity_question_fallback'
        elif token not in offsets:role=None;reason='component_missing_word_span'
        elif not stream_ok:role=None;reason='word_stream_entity_mismatch'
        else:role,reason=role_for_token(stream,*offsets[token],entity_start,entity_end,spans)
        mapping[token]=dict(text=word_map.get(token),entity_pos=role,reason=reason)
        if role is None:unassigned.append(token)
        per_image=components[key]
        for image_key,boxlist in sorted(per_image.items(),key=lambda kv:int(kv[0])):
            if int(image_key)!=0:
                invalid.append(dict(token=token,reason='unexpected_image_index',image_index=image_key));continue
            for bi,box in enumerate(boxlist):
                b=[float(x) for x in box]
                if len(b)!=4 or not (0<=b[0]<b[2]<=1 and 0<=b[1]<b[3]<=1):
                    invalid.append(dict(token=token,box_index=bi,reason='invalid_normalized_xyxy',box=b));continue
                entry=dict(entry_idx=len(entries),entity_pos=role,token_position=int(token),box_idx=bi,box=b)
                entries.append(entry)
    role_counts=[sum(e['entity_pos']==j for e in entries) for j in range(len(roles))]
    missing=[j for j,n in enumerate(role_counts) if n==0]
    all_boxes=[e['box'] for e in entries]
    try:
        rendered=replay_signature(row['image'],all_boxes)
        baseline=hide.get('render_payload') or []
        parity=rendered==[{k:x[k] for k in ['mode','size','sha256']} for x in baseline]
        render_error=None
    except Exception as ex:
        rendered=[];parity=False;render_error=f'{type(ex).__name__}: {ex}'
    eligible=bool(entries) and bool(roles) and stream_ok and not unassigned and not missing and not invalid and parity
    reasons=[]
    if not entries:reasons.append('no_component_boxes')
    if not roles:reasons.append('no_roles')
    if not stream_ok:reasons.append('entity_text_not_reconstructed_exactly')
    if unassigned:reasons.append('unassigned_components')
    if missing:reasons.append('role_without_component')
    if invalid:reasons.append('invalid_component_geometry')
    if not parity:reasons.append('all_component_native_render_mismatch')
    return dict(id=sid,eligible=eligible,reason=';'.join(reasons) if reasons else None,roles=roles,fallback_role=fallback,entries=entries,role_counts=role_counts,role_mapping=mapping,unassigned_component_tokens=unassigned,missing_roles=missing,invalid_components=invalid,entity_reconstruction_exact=stream_ok,full_candidate_crop_parity=parity,rendered_signature=rendered,baseline_signature=[{k:x[k] for k in ['mode','size','sha256']} for x in (hide.get('render_payload') or [])],render_error=render_error)

def main():
    manifest=json.loads((ROOT/'manifest606.json').read_text())['rows'];hide_rows=read(ROOT/'qwen25_hide/results.jsonl')
    assert len(manifest)==len(hide_rows)==606 and len({r['id'] for r in hide_rows})==606
    hides={r['id']:r for r in hide_rows};out=[]
    for i,row in enumerate(manifest,1):
        h=hides[row['id']]
        if h.get('status')!='ok':
            out.append(dict(id=row['id'],eligible=False,reason='HiDe_frontend_execution_error',roles=[],entries=[]));continue
        out.append(reconstruct(row,h))
        if i%25==0:print(json.dumps(dict(audited=i,eligible=sum(r['eligible'] for r in out))),flush=True)
    reasons=collections.Counter(x['reason'] or 'eligible' for x in out)
    hist=collections.Counter(str(len(x.get('roles',[]))) for x in out)
    audit=dict(status='PASS',audit_uses_answers_or_gt=False,n=len(out),eligible=sum(x['eligible'] for x in out),abstained=len(out)-sum(x['eligible'] for x in out),reason_counts=dict(reasons),role_histogram=dict(hist),full_candidate_crop_parity_count=sum(x.get('full_candidate_crop_parity',False) for x in out),mean_candidate_count_eligible=(sum(len(x['entries']) for x in out if x['eligible'])/max(1,sum(x['eligible'] for x in out))),source='Saved native HiDe entity text, per-token words/components, original image and original rendered crop signatures; GT/answer fields are never read.')
    dump(ROOT/'hide_psp_frontend_manifest.json',out);dump(ROOT/'hide_psp_frontend_audit.json',audit)
    print(json.dumps(audit,ensure_ascii=False,indent=2),flush=True)
if __name__=='__main__':main()
