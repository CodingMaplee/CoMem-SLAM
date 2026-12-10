"""Bounded single-file downloads from the public CSIRO collection API."""

from concurrent.futures import ThreadPoolExecutor
import hashlib
import os
from pathlib import Path
from threading import Lock, local
import time

import requests


class CSIROClient:
    def __init__(self, *, max_download_bytes=512 * 1024**2, use_system_proxy=False):
        self.max_download_bytes = max_download_bytes
        self.transferred_bytes = 0
        self.use_system_proxy = use_system_proxy
        self.session = requests.Session()
        self.session.trust_env = use_system_proxy
        self._lock = Lock()
        self._download_local = local()

    def folder(self, collection, path, *, page=1, size=200, query=''):
        response = self.session.get(
            f'https://data.csiro.au/dap/api/v2/collections/{collection}/folders/contents',
            params={'folder': path.strip('/'), 'page': page, 'size': size,
                    'sb': 'filename', 'so': 'ASC', 'q': query}, timeout=(15, 60))
        response.raise_for_status()
        return response.json()

    def find_file(self, collection, folder, filename):
        listing = self.folder(collection, folder, query=filename)
        for item in listing['items']:
            if item['type'] == 'FILE' and item['file']['filename'] == filename:
                return {**item['file'], 'collection_id': collection}
        raise FileNotFoundError(f'{collection}/{folder}/{filename}')

    def file_at_indices(self, collection, folder, indices):
        result = {}
        page_size = 200
        for page in sorted({index // page_size + 1 for index in indices}):
            listing = self.folder(collection, folder, page=page, size=page_size)
            files = [item['file'] for item in listing['items'] if item['type'] == 'FILE']
            for index in indices:
                offset = index - (page - 1) * page_size
                if 0 <= offset < len(files):
                    result[index] = {**files[offset], 'collection_id': collection}
        if set(result) != set(indices):
            raise ValueError('Incomplete ordered file listing')
        return result

    def download(self, item, destination, *, expected_sha256=None):
        destination = Path(destination)
        destination.parent.mkdir(parents=True, exist_ok=True)
        expected_size = item['fileSize']
        url = f"https://data.csiro.au/dap/ws/v2/collections/{item['collection_id']}/data/{item['id']}"
        cached = destination.exists() and destination.stat().st_size == expected_size
        if cached:
            digest = hashlib.sha256(destination.read_bytes()).hexdigest()
            cached = expected_sha256 is None or digest == expected_sha256
        if not cached:
            temporary = destination.with_name(destination.name + '.part')
            session = getattr(self._download_local, 'session', None)
            if session is None:
                session = requests.Session()
                session.trust_env = self.use_system_proxy
                self._download_local.session = session
            digest_state = hashlib.sha256()
            count = 0
            with session.get(url, stream=True, timeout=(15, 90)) as response:
                response.raise_for_status()
                with temporary.open('wb') as output:
                    for chunk in response.iter_content(128 * 1024):
                        with self._lock:
                            self.transferred_bytes += len(chunk)
                            if self.transferred_bytes > self.max_download_bytes:
                                raise RuntimeError('Download byte budget exceeded')
                        count += len(chunk)
                        if count > expected_size:
                            raise IOError('Server returned more bytes than the declared file')
                        output.write(chunk)
                        digest_state.update(chunk)
            digest = digest_state.hexdigest()
            if count != expected_size:
                raise IOError('Incomplete file download')
            if expected_sha256 is not None and digest != expected_sha256:
                raise IOError('File does not match official SHA256')
            temporary.replace(destination)
        return {'collection_id': item['collection_id'], 'file_id': item['id'],
                'source_path': item['path'], 'source_url': url,
                'local_file': str(destination), 'bytes': expected_size, 'sha256': digest,
                'official_sha256_verified': expected_sha256 is not None,
                'cached': cached}

    def download_many(self, jobs, *, workers=2):
        workers = int(os.environ.get('COMEM_DOWNLOAD_WORKERS', workers))
        if not 1 <= workers <= 16:
            raise ValueError('Download workers must be between 1 and 16')
        remaining = sum(item['fileSize'] for item, destination, _ in jobs
                        if not Path(destination).exists())
        if remaining + self.transferred_bytes > self.max_download_bytes:
            raise RuntimeError(f'Planned downloads exceed byte budget: {remaining} bytes')
        def run(job):
            item, destination, digest = job
            # Retry the failed file before propagating: a whole-batch retry cancels queued
            # futures and makes a single intermittent connection stall a large collection.
            for attempt in range(4):
                try:
                    return self.download(item, destination, expected_sha256=digest)
                except requests.RequestException as error:
                    retriable=isinstance(error,(requests.ConnectionError,requests.Timeout,
                        requests.exceptions.ChunkedEncodingError,requests.exceptions.ContentDecodingError))
                    if isinstance(error,requests.HTTPError) and error.response is not None:
                        retriable=error.response.status_code==429 or error.response.status_code>=500
                    if not retriable or attempt==3:
                        raise
                    print(f"Retry file {item['filename']} ({attempt+1}/3): {type(error).__name__}",flush=True)
                    time.sleep(2*(attempt+1))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            return list(pool.map(run, jobs))
