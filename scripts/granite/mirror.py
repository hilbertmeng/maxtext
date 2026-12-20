"""Mirror a pinned HF dataset to GCS, checking HF digests and GCS checksums."""
import concurrent.futures as futures
import hashlib
import json
import os
import random
import subprocess
import threading
import time
from pathlib import Path

import google.cloud.storage as storage
import google.oauth2.credentials
from google.api_core.exceptions import PreconditionFailed
import requests

DATASET = 'allenai/dolma3_dolmino_mix-100B-1125'
REV = 'f23aa129fda8335ba9760057bcc1f0c02f3d068b'
PREFIX = 'datasets/' + DATASET.split('/')[-1] + '/'
BUCKET = 'newproject-1-data-xm4d5'
TREE = f'https://huggingface.co/api/datasets/{DATASET}/tree/{REV}'
ROOT = f'https://huggingface.co/datasets/{DATASET}/resolve/{REV}/'
local = threading.local()
lock = threading.Lock()
refresh = 0
client = None
next_download = 0.


def bucket():
    global client, refresh
    with lock:
        if time.monotonic() > refresh:
            if os.environ.get('GCE'):
                client = storage.Client(project='newproject-1-451205')
                refresh = float("inf")
                return client.bucket(BUCKET)
            token = subprocess.check_output(['gcloud', 'auth', 'print-access-token'], text=True).strip()
            client = storage.Client(project='newproject-1-451205',
                                    credentials=google.oauth2.credentials.Credentials(token))
            refresh = time.monotonic() + 300
        return client.bucket(BUCKET)


def get(url):
    global next_download
    if not hasattr(local, 'session'):
        local.session = requests.Session()
    for attempt in range(12):
        if url.startswith(ROOT):
            with lock:
                t = max(time.monotonic(), next_download)
                next_download = t + 0.105
            time.sleep(max(0, t - time.monotonic()))
        try:
            r = local.session.get(url, timeout=(15, 180))
            if r.status_code == 429:
                time.sleep(int(r.headers.get('retry-after', 65)) + random.random())
                continue
            r.raise_for_status()
            return r
        except requests.RequestException as error:
            print('retry', url, type(error).__name__, flush=True)
            time.sleep(min(90, 2**attempt))
    raise RuntimeError(url)


def files(directory):
    url = TREE + directory
    while url:
        r = get(url)
        for obj in r.json():
            if obj['type'] == 'directory':
                if directory:
                    yield from files('/' + obj['path'])
                continue
            yield (obj['path'], obj['size'], obj.get('lfs', {}).get('oid', obj['oid']))
        url = r.links.get('next', {}).get('url')


def manifest():
    path = Path('source.json')
    if not path.exists():
        dirs = [o['path'] for o in get(TREE + '/data').json()]
        rows = list(files(''))
        with futures.ThreadPoolExecutor(8) as pool:
            for group in pool.map(lambda d: list(files('/' + d)), dirs):
                rows.extend(group)
        assert len(rows) == len(set(row[0] for row in rows))
        random.Random(1125).shuffle(rows)
        path.with_suffix('.tmp').write_text(json.dumps(rows))
        path.with_suffix('.tmp').rename(path)
    return json.loads(path.read_text())


def transfer(row):
    path, size, digest = row
    data = get(ROOT + path).content
    actual = (hashlib.sha256(data) if len(digest) == 64 else
              hashlib.sha1(f'blob {size}\0'.encode() + data)).hexdigest()
    if len(data) != size or digest != actual:
        raise ValueError(path)
    blob = bucket().blob(PREFIX + path)
    blob.metadata = {'hf_revision': REV, 'hf_digest': digest}
    try:
        blob.upload_from_string(data, if_generation_match=0, checksum='crc32c')
    except PreconditionFailed:
        blob.reload()
        if blob.size != size or (blob.metadata or {}).get('hf_digest') != digest:
            raise ValueError('existing object conflicts with ' + path)
    if digest in cache and not Path("raw", digest).exists():
        part = Path('raw', digest + '.' + str(threading.get_ident()))
        part.write_bytes(data)
        part.rename(Path('raw', digest))
    return row


cache = set()


def main():
    rows = manifest()
    if os.environ.get('CACHE'):
        Path("raw").mkdir(exist_ok=True)
        cache.update(h for p, _, h in rows[:12500] if p.startswith('data/'))
    print('source', len(rows), sum(s for _, s, _ in rows), flush=True)
    done = Path('verified.jsonl')
    seen = {tuple(json.loads(line)) for line in done.open()} if done.exists() else set()
    with futures.ThreadPoolExecutor(32) as pool, done.open('a') as log:
        pending = iter(r for r in rows if tuple(r) not in seen)
        jobs = {}
        while True:
            while len(jobs) < 64:
                row = next(pending, None)
                if row is None:
                    break
                jobs[pool.submit(transfer, row)] = row
            if not jobs:
                break
            for task in futures.wait(jobs, return_when=futures.FIRST_COMPLETED).done:
                row = jobs.pop(task)
                try:
                    task.result()
                except Exception as error:
                    print('failed', row[0], type(error).__name__, str(error)[:150], flush=True)
                    if not seen:
                        raise
                    continue
                print(json.dumps(row), file=log, flush=True)
                seen.add(tuple(row))
                if len(seen) % 500 == 0:
                    print('verified', len(seen), time.ctime(), flush=True)
    if len(seen) != len(rows):
        raise RuntimeError('incomplete, rerun to retry missing files')
    remote = {b.name[len(PREFIX):]: b.size for b in bucket().list_blobs(prefix=PREFIX)}
    assert all(remote.get(p) == s for p, s, _ in rows)
    print('MIRROR_OK', len(rows), flush=True)


if __name__ == '__main__':
    main()
