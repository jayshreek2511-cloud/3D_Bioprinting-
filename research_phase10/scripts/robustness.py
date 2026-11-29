"""Summarize paired latency bounds and controlled release/simulator sensitivities."""
from collections import defaultdict
from policies import *
from scipy.special import softmax

def latency_results():
    grouped=defaultdict(list); lookup=defaultdict(dict); escalations=defaultdict(int)
    for r in rows('results/timing_trials.csv'):
        key=(r['budget'],r['panel'],r['policy'])
        v=float(r['ms'])
        grouped[key].append(v)
        escalations[key]+=int(r['routed'])
        lookup[key][r['image_id'],int(r['repeat'])]=v
    res={}
    for key,v in grouped.items():
        qq=np.quantile(v,[.5,.95,.99])
        res['/'.join(key)]=dict(n=len(v),second_pass_rate=escalations[key]/len(v),
                               mean=float(np.mean(v)),median=float(qq[0]),p95=float(qq[1]),p99=float(qq[2]))
    probes={}
    for name in ('balanced','natural_proxy'):
        c=lookup['full',name,'R18/entropy/20/replace'];b=lookup['full',name,'Swin']
        assert c.keys()==b.keys()
        ids=sorted({k for k,_ in c})
        x=np.array([[c[k,i] for i in range(3)] for k in ids]);y=np.array([[b[k,i] for i in range(3)] for k in ids])
        boot=np.random.default_rng(105).integers(0,len(x),(2000,len(x)))
        bx=x[boot].reshape(len(boot),-1);by=y[boot].reshape(len(boot),-1)
        mr=bx.mean(1)/by.mean(1)
        qr=np.quantile(bx,.95,axis=1)/np.quantile(by,.95,axis=1)
        probes[name]=dict(mean_ratio=float(x.mean()/y.mean()),mean_ratio_upper95=float(np.quantile(mr,.95)),
                          p95_ratio=float(np.quantile(x,.95)/np.quantile(y,.95)),
                          p95_ratio_upper95=float(np.quantile(qr,.95)))
    save('results/latency_statistics.json',dict(by_policy=res,primary=probes))

def main():
    latency_results()
    lock=load('configs/lock.json')
    rec=load('results/policies.json')
    configs=load('configs/simulation_roster.json')
    states=defaultdict(dict)
    for i,r in enumerate(configs):states[r['geometry_id']][r['appearance_id']]=i
    assert len(states)==107
    pairs=[]
    for budget in ('100000','full'):
        for s in (51,52):
            v=rec[f'{budget}/{s}']
            temp0=v['temperature']; pp={}
            for a in MODELS:
                rr,z=open_logits(lock['selected'][budget][f'{a}_{s}'],'simulation')
                assert [r['image_id'] for r in rr]==[r['image_id'] for r in configs]
                pp[a]=softmax(z/temp0[a],axis=1)
            cut=v['policies']['R18/entropy/20/replace']['cutoff']
            pp['cascade']=np.where((uncertainty(pp['R18'],'entropy')>=cut)[:,None],pp['Swin'],pp['R18'])
            for model,p in pp.items():
                for group,items in states.items():
                    b=items['base'];m=configs[b]
                    for view in ('held_palette','zoom'):
                        alt=items[view]
                        assert configs[alt]['nominal_class']==m['nominal_class']
                        pairs.append(dict(budget=budget,seed=s,model=model,geometry=group,bake=m['bake_id'],pattern=m['pattern'],view=view,
                               **intervention(p[b],p[alt],LABELS.index(m['nominal_class']))))
    tab('results/simulator_pairs.csv',pairs)
    groups=defaultdict(list)
    for record in pairs:
        groups[record['budget'],record['model'],record['pattern'],record['view']].append(record)
    save('results/simulation_summary.json',[dict(budget=b,model=m,pattern=p,view=v,n=len(x),
          **{k:float(np.mean([r[k] for r in x])) for k in ('flip','js','base_agreement','agreement','conf_delta')})
          for (b,m,p,v),x in groups.items()])

if __name__=='__main__':main()
