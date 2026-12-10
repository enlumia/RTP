"""Image-cluster paired bootstrap, exact sign-flips and Holm adjustment."""
import collections
import numpy as np
from scipy.stats import binomtest

def paired(a,b,groups,seed=39328,draws=20000):
    a=np.asarray(a,dtype=int);b=np.asarray(b,dtype=int);unique=sorted(set(groups));idx={v:i for i,v in enumerate(unique)}
    ca=np.zeros(len(unique));cb=ca.copy();cn=ca.copy()
    for x,y,g in zip(a,b,groups):ca[idx[g]]+=x;cb[idx[g]]+=y;cn[idx[g]]+=1
    rng=np.random.default_rng(seed);boot=[];ba=[];bb=[]
    for start in range(0,draws,1000):
        sample=rng.integers(0,len(unique),size=(min(1000,draws-start),len(unique)))
        denom=cn[sample].sum(axis=1);va=ca[sample].sum(axis=1)/denom;vb=cb[sample].sum(axis=1)/denom
        boot.extend(vb-va);ba.extend(va);bb.extend(vb)
    delta=(cb-ca).astype(int);nonzero=[int(x) for x in delta if x]
    # Exact independent sign-flips of whole image/group differences.
    dist={0:1}
    for x in nonzero:
        new=collections.defaultdict(int)
        for s,n in dist.items():new[s+x]+=n;new[s-x]+=n
        dist=dict(new)
    obs=abs(int(delta.sum()));p=sum(n for s,n in dist.items() if abs(s)>=obs)/(2**len(nonzero))
    fix=int(((a==0)&(b==1)).sum());reg=int(((a==1)&(b==0)).sum())
    result={'rows':len(a),'clusters':len(unique),'a_correct':int(a.sum()),'b_correct':int(b.sum()),'fix':fix,'regression':reg,'delta_pp':float(100*(b-a).mean()),'paired_cluster_bootstrap_ci95_pp':[float(x*100) for x in np.quantile(boot,[.025,.975])],'a_cluster_bootstrap_ci95_percent':[float(x*100) for x in np.quantile(ba,[.025,.975])],'b_cluster_bootstrap_ci95_percent':[float(x*100) for x in np.quantile(bb,[.025,.975])],'exact_cluster_signflip_p':float(p),'discordant_cluster_sums':nonzero}
    if len(unique)==len(a):result['exact_mcnemar_p']=float(binomtest(fix,fix+reg,.5).pvalue) if fix+reg else 1.
    return result

def holm(values):
    order=sorted(range(len(values)),key=lambda i:values[i]);ans=[0.]*len(values);running=0
    for rank,i in enumerate(order):running=max(running,min(1.,(len(values)-rank)*values[i]));ans[i]=running
    return ans

