"""Independent finite-set enumeration checks for the released PSP optimizer."""
import itertools,math,random,sys,unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'rtp/psp'),str(ROOT/'experiments/selection_controls')]
from psp_selector import select_posterior_sufficient_pruning
from controls import select,shuffle_observations

def posterior(weights,chosen):
    # Enumerate latent nonempty witness sets directly, without the ESP/DP code.
    numerator=denominator=0.
    n=len(weights)
    for k in range(1,n+1):
        for witness in itertools.combinations(range(n),k):
            mass=math.prod(weights[i] for i in witness)/(k*(k+1)*math.comb(n,k))
            denominator+=mass
            if set(witness)<=set(chosen):numerator+=mass
    return numerator/denominator

class ExactPSP(unittest.TestCase):
    def test_against_exhaustive_search(self):
        rng=random.Random(39328)
        for case in range(80):
            groups=[[10**rng.uniform(-3,3) for _ in range(rng.randint(1,3))] for _ in range(rng.randint(1,3))]
            obs=[];entries=[];roleids=[]
            for role,g in enumerate(groups):
                ids=[]
                for w in g:
                    idx=len(obs);ids.append(idx);obs.append(dict(entry_idx=idx,entity_pos=role,evidence_bayes_factor=w))
                roleids.append(ids)
            feasible=[]
            for k in range(len(groups),len(obs)+1):
                for packet in itertools.combinations(range(len(obs)),k):
                    coverage=math.prod(posterior(g,[j for j,i in enumerate(ids) if i in packet]) for g,ids in zip(groups,roleids))
                    if coverage>.5+1e-12:feasible.append((k,-coverage,packet))
                if feasible:break
            best=min(feasible)
            selected,diagnostics=select_posterior_sufficient_pruning(len(groups),range(len(obs)),obs)
            self.assertEqual(selected,list(best[2]),case)
            self.assertAlmostEqual(diagnostics['joint_coverage'],-best[1],places=11)

    def test_prefix_and_shuffle(self):
        records=[dict(boxes=[[0,0,2,2]]*3),dict(boxes=[[1,1,3,3]]*2)]
        obs=[dict(entry_idx=i,entity_pos=(0 if i<3 else 1),evidence_bayes_factor=w,valid_probability=w/(w+1)) for i,w in enumerate([8,.01,3,6,.2])]
        full=select('full',records,obs)
        for name in ['global_prefix','role_floor_prefix']:
            self.assertGreaterEqual(len(select(name,records,obs)),len(full))
        shifted=shuffle_observations(obs,2,'internvl3','19',39328)
        for role in range(2):
            self.assertEqual(sorted(o['evidence_bayes_factor'] for o in obs if o['entity_pos']==role),sorted(o['evidence_bayes_factor'] for o in shifted if o['entity_pos']==role))
        self.assertEqual(len(select('shuffle_full',records,obs,backbone='internvl3',sample_id='19')),len(full))

    def test_singleton_shortcut(self):
        self.assertEqual(select('full',[dict(boxes=[[0,0,1,1]])],[]),[0])
        with self.assertRaises(ValueError):select('full',[dict(boxes=[[0,0,1,1],[1,1,2,2]])],[])

    def test_incomplete_observations(self):
        with self.assertRaises(ValueError):
            select_posterior_sufficient_pruning(1,[0,1],[dict(entry_idx=0,entity_pos=0,evidence_bayes_factor=3)])

if __name__=='__main__':unittest.main()
