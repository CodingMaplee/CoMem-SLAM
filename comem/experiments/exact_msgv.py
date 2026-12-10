"""Original complete-pool MSGV on CPU, without chunking or tolerance exceptions."""

import copy

import torch

from dataset.dataset_utils import create_batch


class ExactFullPoolMSGV:
    def __init__(self, base, params):
        self.model = copy.deepcopy(base).cpu().eval().requires_grad_(False)
        self.params = params

    @torch.no_grad()
    def scores(self, query, references):
        rows = [query, *references]
        batch = create_batch([r['input_points'] for r in rows], self.params.model_params.quantizer, self.params)
        scales = None if query['shift_and_scale'] is None else torch.cat([r['shift_and_scale'] for r in rows])
        return type(self.model).rerank_inference(self.model,
            model_out={'local': [r['local'] for r in rows]}, shift_and_scale=scales, batch=batch)['scores'][0, :, 0].cpu()
