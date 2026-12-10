"""Reject stale experimental artifacts rather than silently reusing different runs."""


def _require(actual, expected, description):
    if actual != expected:
        raise ValueError(f'Stale {description}; preserve existing results and select a new output directory')


def validate_prediction_cache(result, evidence_hash, checkpoint_hashes, query_ids,
                              inference_sources=None):
    _require(result.get('cache_sha256'), evidence_hash, 'prediction data cache')
    for arm,digest in checkpoint_hashes.items():
        _require(result.get('checkpoint_metadata',{}).get(arm,{}).get('sha256'), digest,
                 f'{arm} prediction checkpoint')
    _require([r['id'] for r in result.get('per_query',[])],list(query_ids),'prediction query order')
    if inference_sources is not None and 'inference_source_sha256' in result:
        _require(result['inference_source_sha256'],inference_sources,'prediction implementation')


def validate_training_cache(summary, expected_metadata):
    metadata=summary.get('metadata',{})
    for name,value in expected_metadata.items():
        _require(metadata.get(name),value,f'training setting {name}')


def validate_evidence_cache(report, provenance, source_key, source_hash):
    _require(report.get('provenance'),provenance,'frozen encoder provenance')
    _require(report.get(source_key),source_hash,'candidate evidence source')
