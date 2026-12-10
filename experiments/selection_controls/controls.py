"""Selection controls used in the RTP experiments, on fixed crop observations."""
from __future__ import annotations
import copy
import hashlib
import math
import random
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'rtp/psp'), str(ROOT/'experiments/common')]
from psp_selector import _bayes_factor, _role_curve, select_posterior_sufficient_pruning
from psp_ablation_selectors import select_variant

SHUFFLE_SEEDS = (39328, 20261030, 20261031)
VARIANTS = ('full', 'all', 'mass_top1', 'mass_top2', 'odds_top1', 'odds_top2',
            'odds_threshold', 'independent', 'uniform', 'soft_odds', 'sharp_odds',
            'global_prefix', 'role_floor_prefix', 'shuffle_full')

def flatten(records):
    """Match the candidate IDs used by the main RTP runner."""
    return [dict(entry_idx=i, entity_pos=j, box=b)
            for i, (j, b) in enumerate((j,b) for j,r in enumerate(records) for b in r['boxes'])]

def shuffle_observations(observations, role_count, backbone, sample_id, seed):
    """Permute full score assignments within roles using the experiment's ID hash."""
    # Boxes and roles stay fixed; only score-to-crop assignments are permuted.
    shifted = copy.deepcopy(observations)
    for role in range(role_count):
        positions = [k for k,o in enumerate(observations) if int(o['entity_pos']) == role]
        sources = positions.copy()
        digest = hashlib.sha256(f'{seed}/{backbone}/{sample_id}/{role}'.encode()).hexdigest()
        random.Random(int(digest,16)).shuffle(sources)
        for dst,src in zip(positions,sources):
            for key in ('evidence_bayes_factor','valid_probability','probabilities'):
                if key in observations[src]:
                    shifted[dst][key] = copy.deepcopy(observations[src][key])
    return shifted

def select(variant, records, observations, *, backbone='', sample_id='', seed=39328):
    """Return selected candidate IDs using the same saved evidence for each control."""
    if variant not in VARIANTS:
        raise ValueError(f'Unknown variant: {variant}')
    entries = flatten(records)
    ids = [o['entry_idx'] for o in entries]
    R = len(records)
    if not entries or any(not r['boxes'] for r in records):
        raise ValueError('Each role must have at least one candidate')
    if not observations:
        if any(len(r['boxes']) != 1 for r in records):
            raise ValueError('Missing observations are allowed only for all-singleton packets')
        return ids
    if {int(o['entry_idx']) for o in observations} != set(ids) or len(observations) != len(ids):
        raise ValueError('Observations must cover candidates exactly once')
    if any(int(o['entity_pos']) != entries[int(o['entry_idx'])]['entity_pos'] for o in observations):
        raise ValueError('Observation role does not match the candidate')
    if variant == 'all':
        return ids
    if variant == 'full':
        return select_posterior_sufficient_pruning(R,ids,observations)[0]
    if variant in ('uniform','independent'):
        name = 'uniform_cardinality_prior' if variant=='uniform' else 'independent_roles'
        return select_variant(name,R,ids,observations)[0]
    if variant in ('soft_odds','sharp_odds','shuffle_full'):
        if variant=='shuffle_full':
            rows=shuffle_observations(observations,R,backbone,sample_id,seed)
        else:
            power=.5 if variant=='soft_odds' else 2.
            rows=[dict(o,evidence_bayes_factor=_bayes_factor(o)**power) for o in observations]
        return select_posterior_sufficient_pruning(R,ids,rows)[0]
    ranked=[sorted((o for o in observations if int(o['entity_pos'])==r),
                   key=lambda o:(-_bayes_factor(o),int(o['entry_idx']))) for r in range(R)]
    if variant.startswith('mass_'):
        # HSAR already orders each role's boxes by connected-component mass.
        groups=[[o for o in entries if o['entity_pos']==r] for r in range(R)]
        k=1 if variant.endswith('1') else 2
        return sorted(o['entry_idx'] for g in groups for o in g[:k])
    if variant in ('odds_top1','odds_top2'):
        k=1 if variant.endswith('1') else 2
        return sorted(int(o['entry_idx']) for g in ranked for o in g[:k])
    if variant=='odds_threshold':
        return sorted(int(o['entry_idx']) for g in ranked for o in ([x for x in g if _bayes_factor(x)>=1] or g[:1]))
    # Original odds-until-majority controls: a global prefix, optionally seeded
    # with the highest-odds crop from every role. Feasibility uses Full's curves.
    curves=[[0.]+[p['coverage'] for p in _role_curve(r,observations)] for r in range(R)]
    selected={int(g[0]['entry_idx']) for g in ranked} if variant=='role_floor_prefix' else set()
    counts=[sum(int(o['entry_idx']) in selected for o in g) for g in ranked]
    def feasible():
        return sum(math.log(max(curves[r][counts[r]],1e-300)) for r in range(R)) > math.log(.5)+64*math.ulp(1.)
    for o in sorted(observations,key=lambda o:(-_bayes_factor(o),int(o['entry_idx']))):
        if feasible():
            break
        idx=int(o['entry_idx'])
        if idx not in selected:
            selected.add(idx)
            counts[int(o['entity_pos'])]+=1
    if not feasible():
        raise RuntimeError('The complete packet must be feasible')
    return sorted(selected)
