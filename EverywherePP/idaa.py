"""IDAA view composition from the original three-panel benchmark."""
import torch


def idaa(a,x,labels,v):
    x=x.clone().detach().to(a.device);src=labels[0].to(a.device);tgt=labels[1].to(a.device)
    # Preserve vendor's argument convention verbatim; changing it is a baseline repair.
    ub,lb=a.get_bound(x);delta=a.init_delta_and_normal_distribute(x)
    n=a.num_scale+1;b=len(x);m=torch.zeros_like(delta);velocity=torch.zeros_like(delta)
    for step in range(a.epoch):
        v.select(step);total=None
        # Exact gradient sum across local branches before native augmentation normalization.
        # Sequential graphs avoid storing110 images' activations simultaneously.
        for view in range(10):
            dd=delta.repeat(n,1,1,1)
            rt=a.compute_perturbation(dd,lb.repeat(n,1,1,1),ub.repeat(n,1,1,1))
            raw=x.repeat(n,1,1,1)+rt
            branches=torch.cat([v.one(z,view) for z in raw.reshape(n,b,*x.shape[1:])])
            transformed=[a.op[k%len(a.op)](branches[k:k+1]) for k in range(len(branches))]
            logits=a.get_logits(a.local_mix(torch.cat(transformed)))
            loss=a.get_loss(logits,src,tgt)
            grad=torch.autograd.grad(loss,dd)[0]
            total=grad if total is None else total+grad
        norm=total.abs().mean((1,2,3),keepdim=True)
        grad=(total/(norm+1e-8)).reshape(n,b,*delta.shape[1:]).mean(0)
        delta,m,velocity=a.update_delta(delta,grad,m,velocity,a.alpha)
    return a.compute_perturbation(delta,lb,ub).detach()
