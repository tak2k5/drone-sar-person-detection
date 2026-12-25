import tinh53 as t, sys, json, fa26_common as C
S={'B-V1':['Lp2tnd'],'B-V2t':['Ld4v','Ld4s1v'],'B-V2v':['Ld4','Ld4s1'],'B-V3':t.V3}
def f(a):
    part,ds,h=a.split(':'); x=t.he(S[h],part,ds); C.round=lambda x,n=0:x; r=t.bang(*x); return a,{k[1:-5]:v[:2] for k,v in r.items() if 'dung' in k}
a,r=f(sys.argv[1]); print(a,{k:' / '.join(f'{x:.1f}' for x in v) for k,v in r.items()},{k:[round(x,3) for x in v] for k,v in r.items()},flush=True)
