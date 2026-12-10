"""Explicit working-backend selection without editing frozen experiments."""

import hashlib
import json
from pathlib import Path


PROJECT = Path(__file__).resolve().parents[2]
PROFILE = PROJECT/'config/hotfloc/active-backend.json'
CONTAINER_PROJECT = '/workspace/Multi-Agent-SLAM'


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024**2), b''):
            digest.update(chunk)
    return digest.hexdigest()


def load_profile(path=PROFILE, *, project=PROJECT, verify_hashes=True):
    profile = json.loads(Path(path).read_text())
    if profile['selected_profile'] != 'geotransformer-memory-v1-retained':
        raise ValueError('Unsupported working backend')
    if profile['primary_method'] != 'memory-42' or profile['report_methods'] != ['memory-42', 'memory-43', 'memory-44']:
        raise ValueError('Restore the predeclared primary seed and all repeat reports')
    if profile['correspondence_confidence_v2_enabled'] or profile['pose_aware_v2_training_enabled']:
        raise ValueError('Archived V2 additions must not enter the active V1 backend')
    if verify_hashes:
        for name, digest in profile['numerical_sources_sha256'].items():
            if sha256(Path(project)/name) != digest:
                raise ValueError('Selected numerical source changed: '+name)
        for entry in profile['checkpoints'].values():
            if sha256(Path(project)/entry['path']) != entry['sha256']:
                raise ValueError('Selected adapter checkpoint changed: '+entry['path'])
    return profile


def benchmark_arguments(scene, *, query_run=None, reference_run=None, limit=None):
    if limit is not None and limit <= 0:
        raise ValueError('Positive query limit required')
    if scene in ('qcat', 'samford', 'riverside', 'dcc'):
        script, args = 'run-hotfloc-backend-full-v1.py', ['run', '--scene', scene]
    elif scene in ('cs-karawatha-local', 'cs-venman-local'):
        script = 'run-hotfloc-forest-full-gallery-v1.py'
        args = ['run', '--scene', 'Karawatha' if scene == 'cs-karawatha-local' else 'Venman']
    elif scene in ('wild-karawatha', 'wild-venman'):
        prefix = 'K-' if scene == 'wild-karawatha' else 'V-'
        allowed = [prefix+f'{i:02}' for i in range(1, 5)]
        if query_run not in allowed or reference_run not in allowed or query_run == reference_run:
            raise ValueError('Distinct original query/reference records required for Wild')
        script = 'run-hotfloc-wild-backend-v1.py'
        args = ['run', '--scene', 'Karawatha' if prefix == 'K-' else 'Venman',
                '--query-run', query_run, '--reference-run', reference_run]
    else:
        raise ValueError('Scene is not part of the completed active benchmark')
    if query_run is not None and not scene.startswith('wild-') or reference_run is not None and not scene.startswith('wild-'):
        raise ValueError('Record arguments are only valid for Wild')
    if limit is not None:
        args += ['--limit', str(limit)]
    return [f'{CONTAINER_PROJECT}/scripts/launch-hotfloc-cuda-v1.py',
            f'{CONTAINER_PROJECT}/scripts/{script}', *args]


def docker_command(arguments):
    return ['docker', 'exec', '-e', 'PYTHONDONTWRITEBYTECODE=1',
        '-e', 'CUBLAS_WORKSPACE_CONFIG=:4096:8', '-e', 'OMP_NUM_THREADS=4', '-e', 'OPENBLAS_NUM_THREADS=1',
        '-e', 'PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128,garbage_collection_threshold:0.7',
        'hotfloc_dev', 'python', *arguments]


def cached_prediction(profile, scene, query=None, *, project=PROJECT):
    folder = Path(project)/profile['benchmark_output']/scene
    if query is None:
        path = next(iter(sorted((folder/'registration').glob('*.json'))), None)
        if path is None:
            raise ValueError('No completed cached queries for this scene')
    else:
        name = Path(query).name
        for suffix in ('.json', '.pcd', '.pt'):
            if name.endswith(suffix):
                name = name[:-len(suffix)]
                break
        path = folder/'registration'/(name+'.json')
    row = json.loads(path.read_text())
    if row['plan_sha256'] != sha256(folder/'plan.json'):
        raise ValueError('Cached prediction belongs to a different frozen plan')
    method = profile['primary_method']
    return {'selected_profile': profile['selected_profile'], 'method': method, 'cached_replay_only': True,
            'id': row['id'], 'reference': row['reference'], 'prediction': row['predictions'][method],
            'prediction_file': str(path), 'prediction_sha256': sha256(path)}
