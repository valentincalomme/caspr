"""Design check: which positions does the attention need?

Characters, phrases, segments and zero-length placeholders in one sequence, in random array order.
The only positional information comes from rotary attention, on: start and end, start only, middle only, or nothing.
Usage: python positions.py 750
"""
import torch,torch.nn as nn,torch.nn.functional as F,sys,time
torch.set_num_threads(2)
A,LB=20,8
def batch(B,L,g):
    C=torch.randint(0,A,(B,L),generator=g)
    NP,NS,NZ=5,3,3
    s=[];e=[]
    # phrases: cut L into NP equal slots, random interval inside each -> gaps and varying lengths
    slot=L//NP
    ln=torch.randint(1,slot,(B,NP),generator=g); off=(torch.rand(B,NP,generator=g)*(slot-ln+1)).long()
    ps=torch.arange(NP)*slot+off; pe=ps+ln
    cuts=torch.stack([torch.randperm(L-1,generator=g)[:NS-1].sort().values+1 for _ in range(B)])
    ss=torch.cat([torch.zeros(B,1).long(),cuts],1); se=torch.cat([cuts,torch.full((B,1),L)],1)
    zs=torch.randint(0,L,(B,NZ),generator=g)
    pl=torch.randint(0,LB,(B,NP),generator=g); sl=torch.randint(0,LB,(B,NS),generator=g)
    pos=torch.arange(L).expand(B,L)
    st=torch.cat([pos,ps,ss,zs],1); en=torch.cat([pos+1,pe,se,zs],1)
    ids=torch.cat([C,A+pl,A+LB+sl,torch.full((B,NZ),A+2*LB)],1)
    inP=(pos[:,:,None]>=ps[:,None])&(pos[:,:,None]<pe[:,None]); yP=torch.where(inP.any(2),pl.gather(1,inP.float().argmax(2)),LB)
    inS=(pos[:,:,None]>=ss[:,None])&(pos[:,:,None]<se[:,None]); yS=sl.gather(1,inS.float().argmax(2))
    yN=torch.cat([C[:,1:],torch.full((B,1),-100)],1); yZ=C.gather(1,zs)
    pad=lambda y,a,b:torch.cat([torch.full((B,a),-100),y,torch.full((B,b),-100)],1)
    Y=torch.stack([pad(yP,0,NP+NS+NZ),pad(yS,0,NP+NS+NZ),pad(yN,0,NP+NS+NZ),pad(yZ,L+NP+NS,0)],2)
    perm=torch.rand(ids.shape,generator=g).argsort(1); t=lambda x:x.gather(1,perm)
    return t(ids),t(st).float(),t(en).float(),Y.gather(1,perm[:,:,None].expand_as(Y))
def angles(kind,s,e,k):
    w=lambda n:10000.0**(-torch.arange(n)/n)
    if kind=='start+end': return torch.cat([s[...,None]*w(k//2),e[...,None]*w(k//2)],-1)
    p={'start':s,'midpoint':(s+e)/2,'none':s*0}[kind]; return p[...,None]*w(k)
def rot(x,a):
    a=a[:,None]; u,v=x.chunk(2,-1); return torch.cat([u*a.cos()-v*a.sin(),u*a.sin()+v*a.cos()],-1)
class Block(nn.Module):
    def __init__(s,d,h):
        super().__init__(); s.h=h; s.q=nn.Linear(d,3*d); s.o=nn.Linear(d,d); s.a=nn.LayerNorm(d); s.b=nn.LayerNorm(d); s.f=nn.Sequential(nn.Linear(d,4*d),nn.GELU(),nn.Linear(4*d,d))
    def forward(s,x,a):
        B,T,D=x.shape; q,k,v=s.q(s.a(x)).view(B,T,3,s.h,-1).permute(2,0,3,1,4)
        y=F.scaled_dot_product_attention(rot(q,a),rot(k,a),v).transpose(1,2).reshape(B,T,D)
        x=x+s.o(y); return x+s.f(s.b(x))
class M(nn.Module):
    def __init__(s,kind,d=96,h=4,n=2):
        super().__init__(); s.kind=kind; s.k=d//h//2; s.E=nn.Embedding(A+2*LB+1,d); s.B=nn.ModuleList(Block(d,h) for _ in range(n)); s.n=nn.LayerNorm(d)
        s.H=nn.ModuleList([nn.Linear(d,LB+1),nn.Linear(d,LB),nn.Linear(d,A),nn.Linear(d,A)])
    def forward(s,i,a,b):
        x=s.E(i); an=angles(s.kind,a,b,s.k)
        for l in s.B: x=l(x,an)
        return [h(s.n(x)) for h in s.H]
print('chance-ish; tasks: phrase | segment | next char | char after placeholder')
STEPS=int(sys.argv[1])
for kind in ['start+end','start','midpoint','none']:
  for seed in (0,1):
    torch.manual_seed(seed); g=torch.Generator().manual_seed(seed); m=M(kind); o=torch.optim.AdamW(m.parameters(),2e-3); t=time.time()
    sch=torch.optim.lr_scheduler.OneCycleLR(o,2e-3,total_steps=STEPS)
    for _ in range(STEPS):
        i,a,b,Y=batch(48,60,g); L=sum(F.cross_entropy(p.flatten(0,1),Y[...,j].flatten(),ignore_index=-100) for j,p in enumerate(m(i,a,b)))
        o.zero_grad(); L.backward(); nn.utils.clip_grad_norm_(m.parameters(),1); o.step(); sch.step()
    m.eval(); res=[]
    with torch.no_grad():
        for Ln in (60,100):
            ge=torch.Generator().manual_seed(99); i,a,b,Y=batch(400,Ln,ge); P=m(i,a,b)
            res.append([round(((p.argmax(-1)==Y[...,j])[Y[...,j]>=0]).float().mean().item()*100,1) for j,p in enumerate(P)])
    print(kind,seed,'len60',res[0],'len100',res[1],f'{time.time()-t:.0f}s',flush=True)
