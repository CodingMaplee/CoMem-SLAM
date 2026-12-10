"""Keep full Top-20 padding while bounding Samford GPU octrees to two candidates."""

import copy

import torch
from torch.nn import functional as F

from dataset.dataset_utils import create_batch
from misc.torch_utils import to_device
from models import hotformerloc_metric_loc_reranking as model_module


@torch.no_grad()
def bounded_msgv(base, params, query, references, report, save, chunk_size=2):
    rows = [query, *references]
    # Original full-pool octree is needed only for node counts/padding, not GPU neighbours.
    full = create_batch([r['input_points'] for r in rows], params.model_params.quantizer, params)
    lengths = {d: int(full['octree'].batch_nnum_nempty[d].max()) for d in base.depth_rerank}
    original_pad = model_module.split_and_pad_data
    original_forward = type(base).rerank_inference

    def padded(tree, data, depth, *args, **kwargs):
        value = original_pad(tree, data, depth, *args, **kwargs)
        if isinstance(value, tuple):
            features, mask = value
            count = lengths[depth]-features.shape[1]
            return (F.pad(features, (0, 0, 0, count), value=kwargs.get('fill_value', 0.)),
                    F.pad(mask, (0, count), value=True))
        return F.pad(value, (0, 0, 0, lengths[depth]-value.shape[1]), value=kwargs.get('fill_value', 0.))

    def run(indices):
        chosen = [0, *indices]
        small = create_batch([rows[i]['input_points'] for i in chosen], params.model_params.quantizer, params)
        for d in base.depth_rerank:
            if small['octree'].batch_nnum_nempty[d].tolist() != full['octree'].batch_nnum_nempty[d][chosen].tolist():
                raise ValueError('Candidate chunk changed octree nodes')
        small = to_device(small, 'cuda', construct_octree_neigh=True)
        scales = None if query['shift_and_scale'] is None else torch.cat([rows[i]['shift_and_scale'] for i in chosen]).cuda()
        value = original_forward(base, model_out={'local': to_device([rows[i]['local'] for i in chosen], 'cuda')},
                                 shift_and_scale=scales, batch=small)['scores']
        return value.detach().cpu()

    scores = []
    try:
        model_module.split_and_pad_data = padded
        if not report.get('two_vs_one_checked'):
            pair = run([1, 2])
            solos = torch.cat([run([1]), run([2])], dim=1)
            delta = float((pair-solos).abs().max())
            if not torch.allclose(pair, solos, atol=1e-5, rtol=1e-5):
                raise ValueError('MSGV chunk sizes differ')
            report.update(two_vs_one_checked=True, two_vs_one_max_delta=delta)
        for i in range(1, len(rows), chunk_size):
            scores.append(run(list(range(i, min(i+chunk_size, len(rows))))))
    finally:
        model_module.split_and_pad_data = original_pad
    combined = torch.cat(scores, dim=1)
    if not report.get('full_cpu_checked'):
        # True full-pool original CPU execution, without padding monkeypatches.
        cpu = copy.deepcopy(base).cpu().eval()
        scales = None if query['shift_and_scale'] is None else torch.cat([r['shift_and_scale'] for r in rows])
        expected = type(cpu).rerank_inference(cpu, model_out={'local': [r['local'] for r in rows]},
                                             shift_and_scale=scales, batch=full)['scores'].cpu()
        delta = float((expected-combined).abs().max())
        same_order = torch.equal(expected.argsort(dim=1, descending=True), combined.argsort(dim=1, descending=True))
        if not torch.allclose(expected, combined, atol=1e-5, rtol=1e-5) or not same_order:
            raise ValueError('Bounded Samford MSGV differs from original full Top-20')
        report.update(full_cpu_checked=True, full_cpu_max_delta=delta, full_top20_order_identical=same_order,
                      implementation='CPU full-pool octree for unchanged padding; GPU original MSGV on two candidates')
        del cpu
    save()
    return combined[0, :, 0]
