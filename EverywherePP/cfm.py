"""CFM with the original and weighted window variants for the bundled panels."""
import numpy as np
import torch
import torch.nn.functional as F
import scipy.stats as st


def masks(grid, side=299, geometry="window"):
    result = torch.zeros(grid * grid, 1, side, side, device='cuda:0')
    size = round((2 if geometry=="window" else 1) * side / grid)
    for k in range(grid * grid):
        cy, cx = (k // grid + .5) * side / grid, (k % grid + .5) * side / grid
        top = max(0, min(side - size, round(cy - size / 2)))
        left = max(0, min(side - size, round(cx - size / 2)))
        result[k, :, top:top + size, left:left + size] = 1
    return result


def di(x):
    side = x.shape[-1]
    rnd = int(np.random.randint(side - 29, side))
    rem = side - rnd
    top, left = int(np.random.randint(0, rem)), int(np.random.randint(0, rem))
    return (F.pad(F.interpolate(x, (rnd, rnd), mode='nearest'),
                  (left, rem - left, top, rem - top)) if np.random.rand() <= .7 else x)


class CFM:
    """Same-view clean donors, shuffled only over images in the batch."""
    def __init__(self, model, side):
        self.side = side
        self.record = True
        self.outputs, self.handles = {}, []
        self.indices = None
        for key, module in enumerate(model.modules()):
            if isinstance(module, (torch.nn.Conv2d, torch.nn.Linear)):
                self.handles.append(module.register_forward_hook(self.hook(key)))

    def hook(self, key):
        def f(module, inputs, output):
            # At 299 RN50 has maps 150,75,38,19,10: this selects the same
            # stages as the accepted engine's threshold56 and author divisor4.
            if not isinstance(module, torch.nn.Linear) and output.shape[-1] > self.side // 4:
                return
            if self.record:
                self.outputs[key] = output.detach().clone()
            elif key in self.outputs and torch.rand(1).item() <= .1:
                donor = self.outputs[key][self.indices]
                ratio = torch.rand(output.shape[:2], device=output.device) * .75
                ratio = ratio.reshape(*output.shape[:2], *([1] * (output.ndim - 2)))
                return (1 - ratio) * output + ratio * donor
        return f

    def close(self):
        for handle in self.handles:
            handle.remove()
        self.outputs.clear()


def attack(model, x, targets, cfg, rankings, seed):
    b = len(x)
    grid, n, temperature = cfg['M'], cfg['N'], cfg['temperature']
    side, updates = cfg['side'], cfg['updates']
    region = masks(grid, side, cfg.get("geometry","window")) if n else torch.empty(0, 1, side, side, device=x.device)
    mean = x.new_tensor([.485, .456, .406])[None, :, None, None]
    weights, fixed, fallback = [], [], []
    if n:
        for column, rank in enumerate(rankings):
            if rank is None:
                weights.append(torch.ones(grid * grid, dtype=torch.float64) / (grid * grid))
                fixed.append(list(range(n)))
                fallback.append(column)
            else:
                s = torch.empty(grid * grid, dtype=torch.float64)
                s[torch.tensor(rank)] = torch.arange(grid * grid - 1, -1, -1, dtype=torch.float64) / (grid * grid - 1)
                weights.append(torch.softmax(s / temperature, dim=0) if temperature else torch.ones_like(s))
                fixed.append(rank[:n])
        weights = torch.stack(weights)
    generator = torch.Generator(device='cpu').manual_seed(seed)
    counts = torch.zeros(b, grid * grid, dtype=torch.int64)
    history, costs = [], dict(gradient_calls=0, cache_forward_calls=1,
                              cache_forward_images=b * (1 + len(region)), base_forward_images=0)
    gauss = st.norm.pdf(np.linspace(-3, 3, 5))
    kernel = np.outer(gauss, gauss)
    kernel /= kernel.sum()
    kernel = x.new_tensor(kernel)[None, None].repeat(3, 1, 1, 1)
    cfm = CFM(model, side)
    try:
        with torch.no_grad():
            bank = torch.cat([x, *[x * mask + (1 - mask) * mean for mask in region]])
            model(bank)
            del bank
        cfm.record = False
        delta, momentum = torch.zeros_like(x), torch.zeros_like(x)
        for step in range(1, updates + 1):
            delta = delta.detach().requires_grad_(True)
            adv = x + delta
            if n:
                proposal = torch.randperm(grid * grid)[:n]
                chosen = (torch.multinomial(weights, n, replacement=False, generator=generator)
                          if temperature else torch.tensor(fixed, dtype=torch.long))
                if cfg.get("sampling")=="uniform":
                    chosen=torch.multinomial(torch.ones_like(weights),n,replacement=False,generator=generator)
                if cfg.get("sampling")=="original_random":
                    chosen=proposal[None].expand(b,-1).clone()
                for column in fallback:
                    chosen[column] = proposal
                counts.scatter_add_(1, chosen, torch.ones_like(chosen))
                history.append(chosen.tolist())
                selected = chosen.T.to(x.device)
                local_masks = region[selected]
                local = adv[None] * local_masks + (1 - local_masks) * mean
                views = torch.cat([adv, *local])
            else:
                selected = torch.empty(0, b, dtype=torch.long, device=x.device)
                views = adv
            peer = torch.randperm(b, device=x.device)
            cfm.indices = torch.cat([peer, *[(cell + 1) * b + peer for cell in selected]])
            output = model(di(views))
            score = output.gather(1, targets.repeat(n + 1)[:, None])[:, 0].sum()
            gradient = torch.autograd.grad(score, delta)[0]
            gradient = F.conv2d(gradient, kernel, padding=2, groups=3)
            momentum = momentum + gradient / gradient.abs().sum((1, 2, 3), keepdim=True).clamp_min(1e-20)
            delta = (delta.detach() + (2 / 255) * momentum.sign()).clamp(-16 / 255, 16 / 255)
            delta = (x + delta).clamp(0, 1) - x
            costs['gradient_calls'] += 1
            costs['base_forward_images'] += b * (n + 1)
        assert costs['gradient_calls'] == updates
        assert len(history) == (updates if n else 0)
        assert torch.isfinite(delta).all() and delta.abs().max() <= 16 / 255 + 2e-6
        return delta.detach(), dict(steps=history, counts=counts.tolist(), seed=seed,
                                   fallback_columns=fallback, costs=costs)
    finally:
        cfm.close()
