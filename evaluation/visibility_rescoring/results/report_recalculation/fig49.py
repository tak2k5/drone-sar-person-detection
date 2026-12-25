import tinh53 as t, json, sys
from collections import defaultdict
S={'B-V1':['Lp2tnd'],'B-V2':['Ld4v','Ld4s1v']}
n=sys.argv[1]; g,d=t.he(S[n],'test','nomad'); o={}
for x in (10,30,50,70,90): o[x]=t.bang(g,d,t.nid(g,(x,)),tuple(range(10,101,10)),'vis_raw')
json.dump(o,open(f'kq_fig49_{n}.json','w')); print(n)
