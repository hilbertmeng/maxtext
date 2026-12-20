"""Deterministic single-ingredient raw-shard sample -> Granite packed TFRecords.

Run alongside mirror.py on the data VM, with CACHE=1 for the mirror.
Requires tokenizers==0.21.4, orjson, zstandard, xxhash, tfrecord, numpy.
"""
from concurrent.futures import ProcessPoolExecutor
import hashlib
import io
import json
import os
from pathlib import Path
import struct
import time

import google_crc32c
import numpy as np
import orjson
import tokenizers
import xxhash
import zstandard
from tfrecord import example_pb2

from mirror import bucket, manifest, PREFIX, REV

DEST = 'datasets/granite31-dolmino1125-i1-seed1125-v1/'
T, B, STEPS, EVAL = 4096, 64, 38147, 1024
os.environ['TOKENIZERS_PARALLELISM'] = 'false'
TOKENIZER = tokenizers.Tokenizer.from_file('tokenizer.json')
assert TOKENIZER.get_vocab_size() == 49152
assert TOKENIZER.token_to_id('<|endoftext|>') == 0


def encode(row):
    path, size, digest = row
    raw = Path('raw', digest)
    final = Path('tokens', digest)
    if final.exists():
        return
    if not raw.exists():
        bucket().blob(PREFIX + path).download_to_filename(str(raw), checksum='crc32c')
    assert raw.stat().st_size == size and hashlib.file_digest(raw.open('rb'), 'sha256').hexdigest() == digest
    tmp = final.with_suffix('.tmp')
    with raw.open('rb') as f, tmp.open('wb') as out:
        with io.BufferedReader(zstandard.ZstdDecompressor().stream_reader(f, read_across_frames=True)) as stream:
            for line in stream:
                doc = orjson.loads(line)['text']
                if not doc.strip():
                    continue
                key = xxhash.xxh3_128_digest(doc.strip().encode())
                ids = TOKENIZER.encode(doc, add_special_tokens=False).ids
                if ids[-1:] != [0]:
                    ids.append(0)
                out.write(key + struct.pack('<I', len(ids)))
                out.write(np.asarray(ids, dtype='<u2').tobytes())
    tmp.rename(final)


def encode_sample(sample):
    waiting = {row[2]: row for row in sample}
    with ProcessPoolExecutor(12) as pool:
        while waiting:
            ready = {json.loads(l)[2] for l in Path('verified.jsonl').read_text().splitlines() if l.endswith(']')}
            batch = [waiting.pop(k) for k in list(waiting) if k in ready]
            if batch:
                list(pool.map(encode, batch))
                print('tokenized', len(sample)-len(waiting), 'of', len(sample), flush=True)
            else:
                time.sleep(10)


def sample_streams(sample):
    # File order comes from the seeded source permutation, never network completion.
    seen = set()
    lengths = np.zeros(2, dtype=np.int64)
    files = [open(f'ids-{j}', 'wb') for j in range(2)]
    for path, _, digest in sample:
        assert path.startswith('data/ingredient1-')
        with Path('tokens', digest).open('rb') as f:
            while key := f.read(16):
                length, = struct.unpack('<I', f.read(4))
                ids = f.read(2*length)
                assert len(ids) == 2*length
                if key in seen:
                    continue
                seen.add(key)
                val = int(int.from_bytes(key[:2], 'little') < 128)
                files[val].write(ids)
                lengths[val] += length
    for f in files:
        f.close()
    print('unique docs', len(seen), 'token counts', lengths.tolist(), flush=True)
    return lengths.tolist()


def masked_crc(data):
    c = google_crc32c.value(data)
    return struct.pack('<I', (((c >> 15) | (c << 17)) + 0xa282ead8) & 0xffffffff)


def record(row):
    msg = example_pb2.Example()
    msg.features.feature['input_ids'].int64_list.value.extend(row.tolist())
    data = msg.SerializeToString()
    size = struct.pack('<Q', len(data))
    return size + masked_crc(size) + data + masked_crc(data)


def upload(task):
    val, start, choices = task
    path = ('validation/' if val else '') + 'pile.tfrecord.b' + str(start)
    array = np.memmap(f'ids-{val}', mode='r', dtype='<u2')
    out = Path(f'part-{val}-{start}')
    with out.open('wb') as f:
        for j in choices:
            row = array[j*T:j*T+T+1]
            assert len(row) == T+1 and row.max() < 49152
            f.write(record(row))
    blob = bucket().blob(DEST+path)
    import base64
    checksum = google_crc32c.Checksum()
    with out.open('rb') as f:
        for block in iter(lambda: f.read(8<<20), b''):
            checksum.update(block)
    from google.api_core.exceptions import PreconditionFailed
    try:
        blob.upload_from_filename(str(out), checksum='crc32c', if_generation_match=0)
    except PreconditionFailed:
        pass
    blob.reload()
    assert blob.size == out.stat().st_size and blob.crc32c == base64.b64encode(checksum.digest()).decode()
    out.unlink()
    return dict(name=path, records=len(choices), crc32c=blob.crc32c, size=blob.size)


def main():
    Path('tokens').mkdir(exist_ok=True)
    sample = {}
    for row in manifest():
        if row[0].startswith('data/ingredient1-'):
            sample.setdefault(row[2], row)
        if len(sample) == 9600:
            break
    sample = list(sample.values())
    encode_sample(sample)
    lengths = sample_streams(sample)
    jobs = []
    rng = np.random.default_rng(1125)
    for val, n in enumerate((STEPS*B, EVAL)):
        count = (lengths[val]-1)//T
        assert count >= n, (count, n)
        selection = rng.permutation(count)[:n]
        for offset in range(0, n, B*256):
            jobs.append((val, offset//B, selection[offset:offset+B*256]))
    with ProcessPoolExecutor(10) as pool:
        shards = list(pool.map(upload, jobs))
    meta = dict(revision=REV, sources=sample, lengths=lengths, shards=shards, steps=STEPS,
                train_records=STEPS*B, validation_records=EVAL, seq_length=T, seed=1125,
                tokenizer_sha256=hashlib.sha256(Path('tokenizer.json').read_bytes()).hexdigest(),
                script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    Path('manifest.json').write_text(json.dumps(meta))
    bucket().blob(DEST+'manifest.json').upload_from_filename('manifest.json', if_generation_match=0)
    print('PACK_OK', len(shards), STEPS*B*T)


if __name__ == '__main__':
    main()
