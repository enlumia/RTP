"""CPU reconstruction of saved native HiDe component proposals, before union."""
import hashlib
import json
import re
import sys
from pathlib import Path

import os
import numpy as np
from PIL import Image

CODE=Path(__file__).resolve().parent/'source'
MODEL=Path(os.environ['RTP_NATIVE_MODEL'])
sys.dont_write_bytecode=True
sys.path.insert(0,str(CODE))
import paper_repro_core as core
import utiles_internvl as upstream
from conversation import get_conv_template

PREFIX='Search the following entities in the images: '
def signature(im):return hashlib.sha256(str((im.mode,im.size)).encode()+im.tobytes()).hexdigest()
def spans(query):
    result=[]
    for match in re.finditer(r'[^,]+',query):
        text=match.group(0);left=len(text)-len(text.lstrip());right=len(text.rstrip())
        if text.strip():result.append((text.strip(),match.start()+left,match.start()+right))
    return result

def reconstruct(row,tokenizer,template_name,system_message):
    entity=row['entity'];rolespans=spans(entity);roles=[s[0] for s in rolespans]
    query='<image>\n'+PREFIX+entity
    template=get_conv_template(template_name);template.system_message=system_message
    template.append_message(template.roles[0],query);template.append_message(template.roles[1],None)
    chat=template.get_prompt().replace('<image>','<img>'+'<IMG_CONTEXT>'*(256*row['analysis_visual_blocks'])+'</img>',1)
    encoded=tokenizer(chat,return_offsets_mapping=True)
    input_ids=encoded['input_ids'];offsets=encoded['offset_mapping']
    image_end_positions=[i for i,tok in enumerate(input_ids) if tok==tokenizer.convert_tokens_to_ids('</img>')]
    assert len(image_end_positions)==1
    entity_start=chat.index(PREFIX,offsets[image_end_positions[0]][1])+len(PREFIX)
    assert chat[entity_start:entity_start+len(entity)]==entity
    absolutes=[(name,entity_start+a,entity_start+b) for name,a,b in rolespans]
    meta=json.loads(Path(row['artifacts']['attention_metadata_json']).read_text())
    arrays=np.load(row['artifacts']['attention_maps_npz'])
    entries=[];detail={};unassigned=[];all_boxes=[]
    for info in meta['maps']:
        pos=int(info['token_index']);value=arrays[info['map_name']]
        h,w=value.shape
        boxes=[[x0/w,y0/h,x1/w,y1/h] for x0,y0,x1,y1 in upstream.find_top_n_attended_regions(value,100,.6)[0]]
        if not boxes:continue
        assert 0<=pos<len(input_ids)
        a,b=offsets[pos];text=chat[a:b]
        overlaps=[j for j,(_name,left,right) in enumerate(absolutes) if max(a,left)<min(b,right)]
        role=None;reason='unassigned_nonentity_token'
        if len(overlaps)==1:role=overlaps[0];reason='entity_token_overlap'
        elif not overlaps:
            preceding=[j for j,(_name,_left,right) in enumerate(absolutes) if right<=a]
            delimiter=entity_start<=a and b<=entity_start+len(entity)
            closing=a>=entity_start+len(entity) and text=='<|im_end|>'
            if not preceding and text.isspace() and roles:role=0;reason='leading_whitespace_to_first_entity'
            elif preceding and (delimiter or closing):role=preceding[-1];reason='delimiter_to_preceding_or_final_entity'
        else:reason='ambiguous_entity_boundary'
        detail[str(pos)]=dict(text=text,token_id=input_ids[pos],offset=[a,b],entity_pos=role,attribution=reason)
        for j,box in enumerate(boxes):
            entry=dict(entry_idx=len(entries),entity_pos=role,token_position=pos,box_idx=j,box=box)
            entries.append(entry);all_boxes.append(box)
            if role is None:unassigned.append(entry['entry_idx'])
    arrays.close()
    assert len(entries)==row['unmerged_box_count'],(row['id'],len(entries),row['unmerged_box_count'])
    with Image.open(row['image']) as source:image=source.convert('RGBA')
    full,saved_boxes=core.compact_evidence_crop(image,all_boxes)
    assert signature(full)==row['crop_signature'],row['id']
    assert saved_boxes==row['bounding_boxes'],row['id']
    counts=[sum(e['entity_pos']==j for e in entries) for j in range(len(roles))]
    missing=[j for j,n in enumerate(counts) if n==0]
    return dict(id=row['id'],roles=roles,entries=entries,role_counts=counts,role_mapping=detail,unassigned_indices=unassigned,missing_roles=missing,eligible=bool(entries) and bool(roles) and not missing and not unassigned,original_crop_parity=True,original_crop_signature=signature(full))

def get_template_identity():
    config=json.loads((MODEL/'config.json').read_text());name=config['template']
    import importlib.util
    spec=importlib.util.spec_from_file_location('checkpoint_conversation_defaults',MODEL/'conversation.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return name,module.get_conv_template(name).system_message

