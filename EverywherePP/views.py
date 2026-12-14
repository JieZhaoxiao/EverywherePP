"""Image-specific window selection used in the TransferAttack adapter."""
import torch
from .cfm import masks


class Views:
    def __init__(self,cfg,batch,seed,ranks):
        self.cfg=cfg;self.b=len(batch);self.n=cfg['N'];self.steps=0;self.history=[]
        self.region=masks(4,224,'cell' if cfg['variant']=='everywhere' else 'window')
        self.region=self.region[:,None].expand(-1,self.b,-1,-1,-1)
        self.rng=torch.Generator().manual_seed(seed)
        weight=[];self.fallback=[]
        for i,row in enumerate(batch):
            rank=ranks[row['filename']]
            s=torch.zeros(16,dtype=torch.float64)
            if rank is None:self.fallback.append(i)
            else:s[torch.tensor(rank)]=torch.arange(15,-1,-1,dtype=torch.float64)/15
            weight.append(torch.softmax(s/2,dim=0))
        self.weights=torch.stack(weight);self.chosen=None
    def select(self,step):
        proposal=torch.randperm(16)[:self.n]
        chosen=(proposal[None].repeat(self.b,1) if self.cfg['variant']=='everywhere'
                else torch.multinomial(self.weights,self.n,replacement=False,generator=self.rng))
        for i in self.fallback:chosen[i]=proposal
        self.chosen=chosen.T.cuda();self.steps+=1;self.history.append(chosen.tolist())
    def expand(self,x):
        if not self.n:return x
        m=self.region[self.chosen,torch.arange(self.b,device=x.device)[None]]
        mu=x.new_tensor([.485,.456,.406])[None,:,None,None]
        return torch.cat([x,*[x*z+(1-z)*mu for z in m]])
    def one(self,x,k):
        if k==0:return x
        m=self.region[self.chosen[k-1],torch.arange(self.b,device=x.device)]
        return x*m+(1-m)*x.new_tensor([.485,.456,.406])[None,:,None,None]
    def indices(self):
        b=self.b;peer=torch.arange(b,device='cuda:0')
        return torch.cat([peer,*[(cell+1)*b+peer for cell in self.chosen]])
    def bank(self,x):
        mu=x.new_tensor([.485,.456,.406])[None,:,None,None]
        return torch.cat([x,*[x*m+(1-m)*mu for m in self.region]])
