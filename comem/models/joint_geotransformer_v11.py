"""Independent full history-GeoTransformer finetuning; sealed V1 is untouched."""
import torch
from torch import nn
from comem.models.memory_geotransformer_v1 import MemoryGeoTransformerV1


class JointMemoryGeoTransformerV11(MemoryGeoTransformerV1):
    def __init__(self, template, *, train_transformer=True, **kwargs):
        super().__init__(template, **kwargs)
        self.train_transformer = bool(train_transformer)
        self.frozen.requires_grad_(self.train_transformer)

    def train(self, mode=True):
        # V1 deliberately overrides train() to freeze this copy. This new
        # class explicitly changes that policy for its own deep copy only.
        nn.Module.train(self, mode)
        self.frozen.train(mode and self.train_transformer)
        return self


@torch.no_grad()
def reactivate_dormant_keys(model, *, seed=42, threshold=1e-20):
    """Reinitialize only dormant K/P and geometric projections; never Q or V.

    Official CS checkpoint Q/K/P and geometric projections can be~1e-41.
    Their products give zero usable geometric gradient. Keeping Q untouched
    while restoring K/P/E preserves initial uniform attention to numerical
    precision and enables Q first, then geometric gradients on later steps.
    Every arm must receive the exact same initialization and pass real replay.
    """
    def dormant(module):
        return all(float(p.abs().max())<threshold for p in module.parameters())
    layers=[]
    for layer in model.frozen.transformer.layers:
        attention=layer.attention.attention
        if dormant(attention.proj_q) and dormant(attention.proj_k):
            layers.append(attention)
    if not layers:return []
    device=next(model.parameters()).device
    devices=[device.index if device.index is not None else torch.cuda.current_device()] if device.type=='cuda' else []
    changed=[]
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(seed)
        def reset(name,module):
            if not dormant(module):return
            nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:nn.init.zeros_(module.bias)
            changed.append(name)
        reset('embedding.proj_d',model.frozen.embedding.proj_d)
        reset('embedding.proj_a',model.frozen.embedding.proj_a)
        for i,layer in enumerate(model.frozen.transformer.layers):
            attention=layer.attention.attention
            if attention not in layers:continue
            reset(f'layers.{i}.proj_k',attention.proj_k)
            if hasattr(attention,'proj_p'):reset(f'layers.{i}.proj_p',attention.proj_p)
    return changed
