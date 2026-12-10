"""Original Wild-Places features with Cartesian inputs for exact batch reconstruction."""

from pathlib import Path

import torch

from comem.evaluation.candidates import FrozenCloudCache
from comem.training.coarse import sha256_file
from dataset.dataset_utils import make_eval_dataset
from misc.torch_utils import to_device
from models.octree import get_octant_centroids_from_points


class WildCloudCache(FrozenCloudCache):
    """Keep pre-quantizer input, so the cylindrical conversion occurs exactly once."""

    @torch.no_grad()
    def encode(self, dataset_root, file):
        path = self.path(dataset_root, file)
        if path.exists():
            row = torch.load(path, map_location='cpu', weights_only=True)
            if row['provenance'] != self.provenance or row['file'] != file or row.get('input_points_coordinates') != 'normalized-cartesian-before-quantizer':
                raise ValueError('Incompatible Wild cylindrical cache')
            if path not in self._verified:
                if sha256_file(Path(dataset_root) / file) != row['source_sha256']:
                    raise ValueError('Wild source cloud changed')
                self._verified.add(path)
            return row
        self.params.dataset_folder = str(dataset_root)
        dataset = make_eval_dataset(self.params, {0: {'query': file}})
        item = dataset[0]
        cartesian = item[0].detach().clone().cpu()
        device = next(self.base.parameters()).device
        observed = to_device(self.collate([item]), device, construct_octree_neigh=True)
        encoded = self.base.hotformerloc_global(observed['batch'])
        points = {}
        for depth in encoded['local']:
            xyz = get_octant_centroids_from_points(observed['batch']['points'], depth, self.base.quantizer)
            if observed['shift_and_scale'] is not None:
                xyz = self.base.batch_unnormalize(xyz, observed['shift_and_scale'], observed['batch']['octree'], depth)
            points[depth] = xyz.cpu()
        row = {'file': file, 'provenance': self.provenance,
            'source_sha256': sha256_file(Path(dataset_root) / file),
            'global': encoded['global'][0].cpu(), 'local': {d: f.cpu() for d, f in encoded['local'].items()},
            'features': self.base.coarse_feat_decoder[0](encoded['local'][self.base.depth_coarse[0]]).cpu(),
            'points': points, 'input_points': cartesian,
            'input_points_coordinates': 'normalized-cartesian-before-quantizer',
            'shift_and_scale': None if observed['shift_and_scale'] is None else observed['shift_and_scale'].cpu()}
        if not all(torch.isfinite(value).all() for value in [row['global'], row['features'], cartesian, *points.values()]):
            raise ValueError('Nonfinite Wild feature cache')
        temporary = path.with_suffix('.pt.tmp')
        torch.save(row, temporary)
        temporary.replace(path)
        self._verified.add(path)
        return row
