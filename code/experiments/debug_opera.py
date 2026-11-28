import sys, time, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import numpy as np, warnings
warnings.filterwarnings('ignore')
from cdhd.data import make_dataset
from cdhd.metrics import count_accuracy
from cdhd.methods import opera as O
d=int(sys.argv[1]); g=sys.argv[2] if len(sys.argv)>2 else 'ER'; cs=int(sys.argv[3]) if len(sys.argv)>3 else 40
B,W,X=make_dataset(d,2,g,1000,seed=100)
alpha=float(sys.argv[4]) if len(sys.argv)>4 else None
t=time.time(); A,Wt=O.estimate_moral_graph(X,alpha=alpha); 
sk=((B+B.T)>0); moral=sk.copy()
for j in range(d):
    pa=np.flatnonzero(B[:,j]); 
    for a in pa:
        for b in pa:
            if a!=b: moral[a,b]=True
print('moral: est edges',np.triu(A,1).sum(),'true moral',np.triu(moral,1).sum(),'skel recall',(A*sk).sum()/sk.sum(),'moral recall',(A*moral).sum()/moral.sum(), 'prec', (A*moral).sum()/A.sum(), round(time.time()-t,2))
cores=O.partition(A,Wt,cs); subs=[(c,O.expand(c,A,Wt,int(2.5*cs))) for c in cores]
print('clusters',[len(c) for c in cores],[len(s) for _,s in subs])
# fraction of true edges covered with >=1 core endpoint and both in sub
cov=0
E=list(zip(*np.nonzero(B)))
for i,j in E:
    if any(((i in c) or (j in c)) and (i in s) and (j in s) for c,s in subs): cov+=1
print('edge coverage',cov/len(E))
t=time.time()
Ws=[O.local_dagma(X[:,s],A[np.ix_(s,s)],0.02,0.3) for c,s in subs]
print('local time',round(time.time()-t,1))
votes={}
for (c,s),Wl in zip(subs,Ws):
    core=set(c.tolist())
    for a,b in zip(*np.nonzero(Wl)):
        i,j=int(s[a]),int(s[b])
        if i in core or j in core: votes[(i,j)]=votes.get((i,j),0)+abs(Wl[a,b])
Cm=O.reconcile(d,votes)
print('merged',count_accuracy(B,Cm!=0))
order=O._topo_order(Cm,d)
W0=O.regress_on_order(X,order,A,0.3); print('regress (no swap)',count_accuracy(B,W0!=0))
for mode in ['nv','ev']:
    t=time.time(); sc=O._BIC(X,mode=mode); order2=O.refine_order(list(order),A,sc); print('swap time',round(time.time()-t,1))
    W1=O.regress_on_order(X,order2,A,0.3); print('regress (swap %s)'%mode,count_accuracy(B,W1!=0))
# oracle: true order
from cdhd.data import topological_order
Wo=O.regress_on_order(X,topological_order(B),A,0.3); print('oracle order',count_accuracy(B,Wo!=0))
rng=np.random.default_rng(0)
for name,o in [('var-order',list(np.argsort(X.var(0)))),('random',list(rng.permutation(d)))]:
    t=time.time(); sc=O._BIC(X,mode='ev'); o2=O.refine_order(list(o),A,sc); 
    W1=O.regress_on_order(X,o2,A,0.3); print('init',name,round(time.time()-t,1),count_accuracy(B,W1!=0))
