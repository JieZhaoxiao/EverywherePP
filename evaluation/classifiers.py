"""Image classifiers with the experiment's resize-only preprocessing."""
import importlib.util
from pathlib import Path
import torch
import torchvision
from .registry import HERE, GROUPS, check_hash, resolve
from .compat import adapt_checkpoint_keys, retain_matching_swin_buffers


class CanonicalLogits(torch.nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, x):
        output = self.net(x).reshape(len(x), -1)
        if output.shape[1] != 1001:
            raise ValueError('Expected 1001 logits including the background class')
        return output[:, 1:]


def defense(meta):
    if not meta['path']:
        raise FileNotFoundError('Provide the original .npy checkpoint in --weights. See evaluation/README.md.')
    path = HERE/'defense'/meta['source']
    check_hash(path,meta['source_sha256'])
    spec = importlib.util.spec_from_file_location(path.stem,path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    net = module.KitModel(meta['path'],aux_logits=False).eval()
    module._weights_dict.clear()
    return CanonicalLogits(net)


def load_net(name, meta):
    if name in GROUPS['EnsembleAdv']:
        return defense(meta)
    kwargs = meta.get('construct_kwargs', {})
    if name in GROUPS['CNN']:
        if not meta['path']:
            enum, revision = meta['weights_id'].split('.')
            weights = getattr(getattr(torchvision.models,enum),revision)
            net = getattr(torchvision.models,name)(weights=weights)
            if name=='inception_v3':
                net.transform_input = False
            return net
        net = getattr(torchvision.models,name)(weights=None,**kwargs)
    else:
        import timm
        timm.layers.set_fused_attn(False)
        if not meta['path']:
            tag = meta.get('tagged_model') or {
                'vit_base_patch16_224':'vit_base_patch16_224.augreg_in21k_ft_in1k',
                'swin_tiny_patch4_window7_224':'swin_tiny_patch4_window7_224.ms_in1k',
                'pit_b_224':'pit_b_224.in1k',
                'cait_s24_224':'cait_s24_224.fb_dist_in1k',
                'visformer_small':'visformer_small.in1k',
                'levit_256':'levit_256.fb_dist_in1k',
            }.get(name)
            return timm.create_model(tag,pretrained=True)
        net = timm.create_model(name,pretrained=False,**kwargs)
    path = Path(meta['path'])
    if path.suffix == '.safetensors':
        from safetensors.torch import load_file
        state = load_file(str(path))
        extras = set(state)-set(net.state_dict())
        if name=='beit_base_patch16_224' and extras:
            from timm.models.beit import checkpoint_filter_fn
            if len(extras)!=12 or not all(k.endswith('.attn.relative_position_index') and
                                           torch.equal(state[k],net.get_buffer(k)) for k in extras):
                raise ValueError('Unexpected BEiT checkpoint buffers')
            filtered = checkpoint_filter_fn(state,net)
            if not all(torch.equal(v,state[k]) for k,v in filtered.items()):
                raise ValueError('BEiT filter changed a parameter')
            state=filtered
    else:
        state=torch.load(path,map_location='cpu',weights_only=True)
    retain_matching_swin_buffers(net,state,name,torch)
    state,_ = adapt_checkpoint_keys(state,net.state_dict(),name)
    net.load_state_dict(state,strict=True)
    return net


def classifier(name, device, weights=None):
    meta = resolve(name,weights)
    pre = meta['preprocess']
    net = load_net(name,meta)
    size = pre['size']
    if isinstance(size,int):
        size=[size,size]
    layers=[]
    if size != [224,224]:
        mode = getattr(torchvision.transforms.InterpolationMode,pre['interpolation'].upper())
        layers.append(torchvision.transforms.Resize(size,interpolation=mode,antialias=pre['antialias']))
    layers.extend([torchvision.transforms.Normalize(pre['mean'],pre['std']),net])
    return torch.nn.Sequential(*layers).to(device).eval().requires_grad_(False)
