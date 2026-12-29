"""Serve multimodal Qwen4-35B-A3B on Kaggle dual T4 GPUs via NInfer v3 presets."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path
import secrets
import signal
import tempfile
import subprocess
import sys
import threading
import time

from .common import (
    DEFAULT_SERVED_MODEL_NAME,
    config_path,
    default_cache_dir,
    enforce_context,
    enforce_sm75_kv,
    ensure_private_dir,
    event,
    read_json,
    redact_args,
    request_json,
    sha256_file,
    write_json,
    write_private_text,
)
from .engines import attach_dflash2_q8_0, build_engine, create_server, download_model_bundle, environment
from .engines.base import has_non_sm75_gpu
from .tunnel import CloudflareTunnel


FAST_SM75_ENV = {
    'NINFER_GDN_TWO_STAGE': '1',
    'NINFER_PROMPT_FAST': '1',
    'NINFER_PROMPT_PV_F16': '1',
    'NINFER_SMALLT_PV_F16': '1',
    'NINFER_QSA_TOP_BLOCKS': '256',
    'NINFER_HC_DP4A': '1',
}

FAST_SM75_EXTRA_ARGS = [
    '--qsa-indexer-dtype', 'int8',
    '--experts-per-token', '6',
    '--expert-token-alpha',
]

PRESETS = {
    'quality': {
        'model': 'llamacpp-qwen4-re-q4km',
        'split': 'tensor',
        'tensor_split': '50,50',
        'tensor_split_by_ctx': {65536: '50,50', 131072: '50,50', 262144: '50,50'},
        'spec_type': 'mtp',
        'draft': 3,
        'draft_min_p': 0.0,
        'lookup_ngram': 0,
        'lookup_draft_tokens': 7,
        'tp_prompt_partials': 'bf16',
        'ubatch_by_ctx': {65536: 1024, 131072: 1024, 262144: 512},
        'kv_by_ctx': {65536: 'int8', 131072: 'int8', 262144: 'int8'},
        'load_mode': 'none',
        'lazy_mode': 'off',
        'flash_attn': 'on',
        'fit': 'off',
        'spec_draft_ubatch': 128,
        'warmup': True,
        'extra_args': [],
        'env': {},
    },
    'quality-ornith': {
        'model': 'llamacpp-ornith-coder-iq3m',
        'split': 'tensor',
        'tensor_split': '50,50',
        'tensor_split_by_ctx': {65536: '50,50', 131072: '50,50', 262144: '50,50'},
        'spec_type': 'mtp',
        'draft': 3,
        'draft_min_p': 0.0,
        'lookup_ngram': 0,
        'lookup_draft_tokens': 7,
        'tp_prompt_partials': 'bf16',
        'ubatch_by_ctx': {65536: 1024, 131072: 1024, 262144: 512},
        'kv_by_ctx': {65536: 'int8', 131072: 'int8', 262144: 'int8'},
        'load_mode': 'none',
        'lazy_mode': 'off',
        'flash_attn': 'on',
        'fit': 'off',
        'spec_draft_ubatch': 128,
        'warmup': True,
        'extra_args': [],
        'env': {},
    },
    'quality-ornith-iq4xs': {
        'model': 'llamacpp-ornith-coder-iq4xs',
        'split': 'tensor',
        'tensor_split': '50,50',
        'tensor_split_by_ctx': {65536: '50,50', 131072: '50,50', 262144: '50,50'},
        'spec_type': 'mtp',
        'draft': 3,
        'draft_min_p': 0.0,
        'lookup_ngram': 0,
        'lookup_draft_tokens': 7,
        'tp_prompt_partials': 'bf16',
        'ubatch_by_ctx': {65536: 1024, 131072: 1024, 262144: 512},
        'kv_by_ctx': {65536: 'int8', 131072: 'int8', 262144: 'int8'},
        'load_mode': 'none',
        'lazy_mode': 'off',
        'flash_attn': 'on',
        'fit': 'off',
        'spec_draft_ubatch': 128,
        'warmup': True,
        'extra_args': [],
        'env': {},
    },
    'fast': {
        'model': 'ninfer-iq2s',
        'split': 'tensor',
        'tensor_split': '50,50',
        'spec_type': 'dflash2',
        'draft': 7,
        'draft_min_p': 0.65,
        'lookup_ngram': 0,
        'lookup_draft_tokens': 7,
        'tp_prompt_partials': 'bf16',
        'ubatch_by_ctx': {65536: 2048, 131072: 2048, 262144: 2048},
        'kv_by_ctx': {65536: 'rk4v4', 131072: 'rk4v4', 262144: 'rk4v4'},
        'extra_args': FAST_SM75_EXTRA_ARGS,
        'env': FAST_SM75_ENV,
    },
    'quality-ninfer': {
        'model': 'ninfer-q4km',
        'split': 'tensor',
        'tensor_split': '48,52',
        'tensor_split_by_ctx': {65536: '48,52', 131072: '48,52', 262144: '48,52'},
        'spec_type': 'dflash2',
        'draft': 7,
        'draft_min_p': 0.65,
        'lookup_ngram': 0,
        'lookup_draft_tokens': 7,
        'tp_prompt_partials': 'bf16',
        'ubatch_by_ctx': {65536: 2048, 131072: 2048, 262144: 1024},
        'kv_by_ctx': {65536: 'int8', 131072: 'rk8v4', 262144: 'rk4v4'},
        'extra_args': FAST_SM75_EXTRA_ARGS,
        'env': FAST_SM75_ENV,
    },
    'quality-swift': {
        'model': 'ninfer-swift-q4',
        'split': 'tensor',
        'tensor_split': '48,52',
        'tensor_split_by_ctx': {65536: '48,52', 131072: '48,52', 262144: '48,52'},
        'spec_type': 'mtp',
        'draft': 2,
        'draft_min_p': 0.5,
        'lookup_ngram': 0,
        'lookup_draft_tokens': 7,
        'tp_prompt_partials': 'bf16',
        'ubatch_by_ctx': {65536: 2048, 131072: 2048, 262144: 1024},
        'kv_by_ctx': {65536: 'int8', 131072: 'rk8v4', 262144: 'rk4v4'},
        'extra_args': FAST_SM75_EXTRA_ARGS,
        'env': FAST_SM75_ENV,
    },
}


def _select_by_context(table, context, fallback):
    for limit in sorted(table):
        if context <= limit:
            return table[limit]
    return table[max(table)] if table else fallback


def resolve(root, preset='quality', model_id=None, context=65536, split=None, kv=None,
            spec_type=None, draft=None, draft_min_p=None, tensor_split=None,
            ubatch=None, lookup_ngram=None, lookup_draft_tokens=None,
            tp_prompt_partials=None, qsa_top_blocks=None, prefix_reuse=True, vision=True,
            vision_residency='overlay', host='127.0.0.1', port=8080,
            served_model_name=DEFAULT_SERVED_MODEL_NAME, api_key=None, cors=False,
            load_mode=None, lazy_mode=None, batch=None, threads=None, threads_batch=None,
            flash_attn=None, fit=None, spec_draft_n_min=None, spec_draft_p_split=None,
            spec_draft_sampling=None, spec_draft_ubatch=None, draft_kv=None,
            qsa_top_k=None, llama_args=None, warmup=True, devices='0,1',
            expert_residency=None, expert_cache_mib=None, expert_host_mib=None,
            expert_locked_mib=None, ngram_residency=None,
            host_cache_mib=None, media_cache_mib=None, media_live_mib=None):
    enforce_context(context)
    if preset not in PRESETS:
        raise ValueError(f'Unknown preset {preset}; choose from {sorted(PRESETS)}')
    base = PRESETS[preset]
    protocol = read_json(config_path('protocol.json', root))
    models = read_json(config_path('models.json', root))
    chosen_model = model_id or base['model']
    if chosen_model not in models:
        raise ValueError(f'Unknown model {chosen_model}; choose from {sorted(models)}')
    spec = models[chosen_model]
    resolved_kv = kv or _select_by_context(base['kv_by_ctx'], context, 'int8')
    enforce_sm75_kv(resolved_kv)
    device_ids = [part.strip() for part in str(devices).split(',') if part.strip()]
    if not device_ids or any(not part.isdigit() for part in device_ids):
        raise ValueError(f'Invalid CUDA device list: {devices!r}')
    resolved_devices = ','.join(device_ids)
    resolved_split = 'single' if len(device_ids) == 1 else (split or base['split'])
    resolved_spec = spec_type or base['spec_type']
    resolved_draft = base['draft'] if draft is None else int(draft)
    resolved_min_p = base['draft_min_p'] if draft_min_p is None else float(draft_min_p)
    resolved_tsplit = 'auto' if len(device_ids) == 1 else (
        tensor_split
        if tensor_split is not None
        else (
            _select_by_context(base['tensor_split_by_ctx'], context, base['tensor_split'])
            if base.get('tensor_split_by_ctx')
            else base['tensor_split']
        )
    )
    resolved_ubatch = ubatch if ubatch is not None else _select_by_context(base['ubatch_by_ctx'], context, None)
    resolved_lookup = base['lookup_ngram'] if lookup_ngram is None else int(lookup_ngram)
    resolved_lookup_tokens = base['lookup_draft_tokens'] if lookup_draft_tokens is None else int(lookup_draft_tokens)
    resolved_partials = tp_prompt_partials or base['tp_prompt_partials']
    resolved_load_mode = load_mode if load_mode is not None else base.get('load_mode')
    resolved_lazy_mode = lazy_mode if lazy_mode is not None else base.get('lazy_mode')
    resolved_flash = flash_attn if flash_attn is not None else base.get('flash_attn', 'on')
    resolved_fit = fit if fit is not None else base.get('fit', 'off')

    profile = {
        'id': f'serve-{preset}-{chosen_model}-{resolved_kv}-{resolved_spec}d{resolved_draft}',
        'preset': preset,
        'host': host,
        'port': int(port),
        'devices': resolved_devices,
        'served_model_name': served_model_name,
        'split': resolved_split,
        'tensor_split': resolved_tsplit,
        'kv': resolved_kv,
        'spec_type': resolved_spec,
        'draft': resolved_draft,
        'context_tokens': context,
        'vision': bool(vision and spec.get('vision_bundled', True)),
        'vision_residency': vision_residency,
        'tp_prompt_partials': resolved_partials,
        'prefix_reuse': bool(prefix_reuse),
        'flash_attn': str(resolved_flash),
        'fit': str(resolved_fit),
        'warmup': bool(warmup and spec['engine'] == 'llamacpp'),
    }
    if api_key:
        profile['api_key'] = str(api_key)
    if cors:
        profile['cors'] = True
    if resolved_ubatch:
        profile['ubatch'] = resolved_ubatch
    if 'chat_template' in spec:
        template = spec['chat_template']
        if template and template != 'embedded':
            template = str(config_path(template, root))
        profile['chat_template'] = template
    if spec.get('override_tensors'):
        profile['override_tensors'] = list(spec['override_tensors'])
    if resolved_draft > 0:
        profile['draft_min_p'] = resolved_min_p
    if expert_residency:
        if expert_residency not in ('device', 'host', 'disk'):
            raise ValueError(f'Unsupported expert residency: {expert_residency}')
        profile['expert_residency'] = expert_residency
    if expert_cache_mib is not None:
        profile['expert_cache_mib'] = int(expert_cache_mib)
    if expert_host_mib is not None:
        profile['expert_host_mib'] = int(expert_host_mib)
    if expert_locked_mib is not None:
        profile['expert_locked_mib'] = int(expert_locked_mib)
    if ngram_residency:
        if ngram_residency not in ('ram', 'disk'):
            raise ValueError(f'Unsupported ngram residency: {ngram_residency}')
        profile['ngram_residency'] = ngram_residency
    for key, value in (
        ('host_cache_mib', host_cache_mib), ('media_cache_mib', media_cache_mib),
        ('media_live_mib', media_live_mib),
    ):
        if value is not None:
            profile[key] = int(value)
    if resolved_load_mode:
        profile['load_mode'] = str(resolved_load_mode)
    if resolved_lazy_mode:
        profile['lazy_mode'] = str(resolved_lazy_mode)
    for key, value in (
        ('batch', batch), ('threads', threads), ('threads_batch', threads_batch),
        ('spec_draft_n_min', spec_draft_n_min), ('spec_draft_p_split', spec_draft_p_split),
        ('spec_draft_sampling', spec_draft_sampling), ('spec_draft_ubatch', spec_draft_ubatch),
        ('draft_kv', draft_kv),
    ):
        if value is None and key == 'spec_draft_ubatch':
            value = base.get('spec_draft_ubatch')
        if value is not None:
            profile[key] = value
    if resolved_lookup > 0:
        profile['lookup_ngram'] = resolved_lookup
        profile['lookup_draft_tokens'] = resolved_lookup_tokens
    extra_args = list(base.get('extra_args') or [])
    if extra_args:
        profile['extra_args'] = extra_args
    env = dict(base.get('env') or {})
    t4_profile = config_path('t4-device-profile.json', root)
    if (spec['engine'] == 'ninfer' and t4_profile.is_file()
            and 'NINFER_DEVICE_PROFILES' not in os.environ and not has_non_sm75_gpu()):
        env.setdefault('NINFER_DEVICE_PROFILES', str(t4_profile))
    if qsa_top_blocks is not None:
        env['NINFER_QSA_TOP_BLOCKS'] = str(int(qsa_top_blocks))
    if env:
        profile['env'] = env
    merged_llama_args = list(spec.get('llama_args') or [])
    if qsa_top_k is not None:
        merged_llama_args += ['--override-kv', f'qwen4exp.attention.indexer.top_k=int:{int(qsa_top_k)}']
    if llama_args:
        merged_llama_args += [str(x) for x in llama_args]
    if merged_llama_args:
        profile['llama_args'] = merged_llama_args
    return spec['engine'], spec, profile, protocol


def _assemble_llamacpp_parts(spec, root, target_dir):
    pin = spec['model']
    count = int(spec.get('kaggle_parts') or 0)
    names = [f"{pin['file']}.part-{i:02d}-of-{count:02d}" for i in range(count)]
    paths = [root / name for name in names]
    found_sizes = []
    for path in paths:
        if not path.is_file():
            raise RuntimeError(f'Missing dataset asset {path}. Retry with --no-dataset.')
        found_sizes.append(path.stat().st_size)
    if sum(found_sizes) != pin['size']:
        raise RuntimeError(f'Truncated dataset parts under {root}: {sum(found_sizes)} != {pin["size"]}')
    target_dir = Path(target_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    target = target_dir / pin['file']
    if target.is_file() and target.stat().st_size == pin['size']:
        return target
    temporary = target_dir / f'.{pin["file"]}.{os.getpid()}.assembling'
    offsets = []
    offset = 0
    for size in found_sizes:
        offsets.append(offset)
        offset += size
    with temporary.open('wb') as handle:
        handle.truncate(pin['size'])
    fd = os.open(temporary, os.O_RDWR)
    progress = [0] * count
    lock = threading.Lock()
    started = time.monotonic()
    stop_report = threading.Event()

    def report():
        last_time, last_bytes = started, 0
        while not stop_report.wait(10):
            now = time.monotonic()
            done = sum(progress)
            rate = max(0.0, (done - last_bytes) / max(0.001, now - last_time) / 1e6)
            event('assemble_progress', file=pin['file'], assembled_bytes=done,
                  total_bytes=pin['size'], percent=round(done * 100.0 / pin['size'], 1),
                  rate_mbps=round(rate, 1), elapsed_s=round(now - started, 1))
            last_time, last_bytes = now, done

    def copy_part(index, path, base):
        position = base
        with path.open('rb') as src:
            while True:
                chunk = src.read(8 << 20)
                if not chunk:
                    break
                written = 0
                while written < len(chunk):
                    n = os.pwrite(fd, chunk[written:], position + written)
                    written += n
                position += len(chunk)
                with lock:
                    progress[index] += len(chunk)

    reporter = threading.Thread(target=report, daemon=True)
    reporter.start()
    try:
        with ThreadPoolExecutor(max_workers=min(count, 32)) as pool:
            futs = [pool.submit(copy_part, i, path, offsets[i]) for i, path in enumerate(paths)]
            for fut in futs:
                fut.result()
        os.close(fd)
        fd = -1
        if temporary.stat().st_size != pin['size']:
            raise RuntimeError('Reassembled GGUF size mismatch')
        temporary.replace(target)
    finally:
        stop_report.set()
        reporter.join(timeout=1)
        if fd >= 0:
            os.close(fd)
        temporary.unlink(missing_ok=True)
    event('assemble_complete', file=pin['file'], bytes=pin['size'],
          elapsed_s=round(time.monotonic() - started, 1))
    return target


def _stage_mounted_llamacpp_model(source, target_dir):
    """Copy a mounted gcsfuse GGUF to local scratch with parallel independent reads."""
    source = Path(source)
    target_dir = Path(target_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    target = target_dir / source.name
    total = source.stat().st_size
    if target.is_file() and target.stat().st_size == total:
        return target
    temporary = target_dir / f'.{source.name}.{os.getpid()}.staging'
    with temporary.open('wb') as handle:
        handle.truncate(total)
    fd = os.open(temporary, os.O_RDWR)
    chunk = 64 << 20
    ranges = [(offset, min(chunk, total - offset)) for offset in range(0, total, chunk)]
    progress = [0] * len(ranges)
    lock = threading.Lock()
    started = time.monotonic()
    stop_report = threading.Event()

    def report():
        last_time, last_bytes = started, 0
        while not stop_report.wait(10):
            now = time.monotonic()
            done = sum(progress)
            rate = max(0.0, (done - last_bytes) / max(0.001, now - last_time) / 1e6)
            event('stage_progress', file=source.name, downloaded_bytes=done,
                  total_bytes=total, percent=round(done * 100.0 / total, 1),
                  rate_mbps=round(rate, 1), elapsed_s=round(now - started, 1))
            last_time, last_bytes = now, done

    def copy_chunk(index, offset, length):
        try:
            with source.open('rb', buffering=0) as src:
                src.seek(offset)
                data = src.read(length)
            if len(data) != length:
                raise RuntimeError(f'Short read from mounted dataset at {offset}')
            written = 0
            while written < length:
                n = os.pwrite(fd, data[written:], offset + written)
                written += n
            with lock:
                progress[index] = length
        except OSError:
            raise

    reporter = threading.Thread(target=report, daemon=True)
    reporter.start()
    try:
        with ThreadPoolExecutor(max_workers=min(32, len(ranges))) as pool:
            futures = [pool.submit(copy_chunk, i, off, ln) for i, (off, ln) in enumerate(ranges)]
            for fut in futures:
                fut.result()
        os.close(fd)
        fd = -1
        if temporary.stat().st_size != total:
            raise RuntimeError('Staged GGUF size mismatch')
        temporary.replace(target)
    finally:
        stop_report.set()
        reporter.join(timeout=1)
        if fd >= 0:
            os.close(fd)
        temporary.unlink(missing_ok=True)
    event('stage_complete', file=source.name, bytes=total,
          elapsed_s=round(time.monotonic() - started, 1))
    return target


def _mounted_dataset_root(dataset, inputs=Path('/kaggle/input')):
    override = os.environ.get('KINFER_DATASET_ROOT')
    if override:
        override_ref = os.environ.get('KINFER_DATASET_REF')
        wanted_ref = '/'.join(str(dataset).split('/')[:2])
        if not override_ref or override_ref == wanted_ref:
            return Path(override)
    owner, slug = str(dataset).split('/')[:2]
    root = Path(inputs) / 'datasets' / owner / slug
    if not root.is_dir():
        root = Path(inputs) / slug
    return root


def mounted_bundle(spec, dataset, attach, inputs=Path('/kaggle/input'), target_dir=None):
    """Resolve only the requested dataset under legacy and owner-qualified Kaggle mounts."""
    if spec.get('engine') == 'llamacpp':
        root = _mounted_dataset_root(dataset, inputs)
        if not root.is_dir():
            return None
        pin = spec['model']
        if spec.get('kaggle_parts'):
            if target_dir is None:
                raise RuntimeError('Dataset has split parts; target_dir is required to reassemble')
            path = _assemble_llamacpp_parts(spec, root, target_dir)
        else:
            path = root / pin['file']
            if not path.is_file() or path.stat().st_size != pin['size']:
                raise RuntimeError(f'Missing or truncated dataset asset {path}. Retry with --no-dataset.')
        event('dataset_mounted', dataset=dataset, model=pin['file'])
        return {'model': path, 'engram': None, 'mmproj': None}
    if spec.get('engine') != 'ninfer' or 'engram' not in spec:
        return None
    root = _mounted_dataset_root(dataset, inputs)
    if not root.is_dir():
        return None
    model = spec['attached_model'] if attach else spec['model']
    bundle = {'mmproj': None}
    for role, pin in [('model', model), ('engram', spec['engram'])]:
        path = root / pin['file']
        if not path.is_file() or path.stat().st_size != pin['size']:
            raise RuntimeError(f'Missing or truncated dataset asset {path}. Retry with --no-dataset.')
        bundle[role] = path
    event('dataset_mounted', dataset=dataset, model=model['file'])
    return bundle


def _buffer_mounted_model(profile, model, directory):
    """Reuse the verifier's page cache for NInfer's otherwise direct model reads."""
    source = Path(__file__).with_name('engines') / 'mounted_model.c'
    library = Path(directory) / 'mounted_model.so'
    try:
        subprocess.run(['cc', '-O2', '-fopenmp', '-shared', '-fPIC', '-o', str(library), str(source)],
                       check=True, timeout=15)
    except (OSError, subprocess.SubprocessError):
        event('model_buffering_unavailable')
        return False
    env = profile.setdefault('env', {})
    preload = env.get('LD_PRELOAD', os.environ.get('LD_PRELOAD', ''))
    env['LD_PRELOAD'] = f'{library} {preload}'.strip()
    env['KINFER_MOUNTED_MODEL'] = str(model)
    return True


def _mounted_sha256(path, workers, chunk=8 << 20):
    """SHA-256 of ordered binary chunk digests. Only digests wait for earlier reads."""
    def read(offset):
        with path.open('rb', buffering=0) as handle:
            handle.seek(offset)
            return hashlib.sha256(handle.read(chunk)).digest()

    root = hashlib.sha256()
    with ThreadPoolExecutor(max_workers=workers) as readers:
        for digest in readers.map(read, range(0, path.stat().st_size, chunk)):
            root.update(digest)
    return root.hexdigest()


def _verify_bundle(bundle, model, engram, roots, marker=None, cancel=None):
    # Follow NInfer's load order to avoid evicting model pages with Engram.
    for role, pin in (('model', model), ('engram', engram)):
        if role == 'engram' and marker is not None:
            deadline = time.monotonic() + 180
            while not marker.exists() and time.monotonic() < deadline:
                if cancel.wait(0.1):
                    raise InterruptedError('Cancelled during dataset verification')
        path = bundle[role]
        root = roots.get(pin['sha256'])
        digest = _mounted_sha256(path, 80) if root else sha256_file(path)
        if digest != (root or pin['sha256']):
            raise RuntimeError(f"SHA-256 mismatch for {pin['file']}")
        event('weight_verified', file=pin['file'])


def _prefetch_bundle(bundle, marker=None, cancel=None, workers=80, chunk=8 << 20):
    """Zero-hash parallel page-cache warmer for immutable version-pinned Kaggle datasets."""
    def warm(path):
        if not isinstance(path, Path) or not path.is_file():
            return
        size = path.stat().st_size
        if size <= 0:
            return

        def touch(offset):
            if cancel is not None and cancel.is_set():
                return
            try:
                # Open a separate handle per chunk: Kaggle's gcsfuse serializes concurrent
                # preads on a shared fd and tears down HTTP range streams on offset jumps.
                with path.open('rb', buffering=0) as handle:
                    handle.seek(offset)
                    handle.read(chunk)
            except OSError:
                pass

        readers = ThreadPoolExecutor(max_workers=workers)
        try:
            for _ in readers.map(touch, range(0, size, chunk)):
                if cancel is not None and cancel.is_set():
                    break
        finally:
            readers.shutdown(wait=False, cancel_futures=True)

    warm(bundle['model'])
    if cancel is not None and cancel.is_set():
        return
    if marker is not None:
        deadline = time.monotonic() + 180
        while not marker.exists() and time.monotonic() < deadline:
            if cancel is not None and cancel.wait(0.05):
                return
    if cancel is not None and cancel.is_set():
        return
    warm(bundle['engram'])


def warmup_server(server, profile, timeout=180):
    """Send one tiny completion so CUDA graphs and lazy model paths are hot before traffic."""
    if not profile.get('warmup', True):
        return None
    body = {
        'model': profile.get('served_model_name', DEFAULT_SERVED_MODEL_NAME),
        'messages': [{'role': 'user', 'content': 'Reply with OK.'}],
        'max_tokens': 8,
        'temperature': 0.0,
        'cache_prompt': False,
        'stream': False,
        'chat_template_kwargs': {'enable_thinking': False, 'reasoning_effort': 'off'},
    }
    started = time.monotonic()
    ok = False
    error = None
    try:
        headers = server.auth_headers() if hasattr(server, 'auth_headers') else {}
        request_json(server.base + '/v1/chat/completions', body, timeout=timeout, headers=headers)
        ok = True
    except Exception as exc:
        error = str(exc)[:300]
    elapsed = round(time.monotonic() - started, 3)
    event('server_warmup', engine=getattr(server, 'engine', 'unknown'), profile=profile.get('id'),
          elapsed_s=elapsed, ok=ok, **({'error': error} if error else {}))
    return ok


def main(*, kaggle=False):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--preset', choices=sorted(PRESETS), default='quality',
                   help='quality (Qwen4-35B-A3B-RE Q4_K_M GGUF via llama.cpp), quality-ninfer (UD-Q4_K_M NInfer SM75 fork), or fast (legacy GSQ-RCO-IQ2_S NInfer preset)')
    p.add_argument('--model', help='Override model key from configs/models.json')
    p.add_argument('--root', type=Path, default=None, help='Optional repo root override for configs')
    p.add_argument('--context', type=int, default=65536)
    p.add_argument('--split', choices=['layer', 'tensor'])
    p.add_argument('--tensor-split', help='Device ratio, e.g. 44,56 or auto')
    p.add_argument('--kv', help='KV cache dtype (fp16, int8, k8v4, rk8v4, rk4v4, rk4v4-e8)')
    p.add_argument('--load-mode', choices=['auto', 'none', 'mmap', 'mlock', 'mmap+mlock', 'dio'],
                   help='llama.cpp model load mode')
    p.add_argument('--lazy-mode', choices=['auto', 'on', 'off'],
                   help='llama.cpp lazy tensor loading (off keeps PLE resident in host RAM)')
    p.add_argument('--flash-attn', choices=['auto', 'on', 'off'], help='llama.cpp flash attention mode')
    p.add_argument('--fit', choices=['on', 'off'], help='llama.cpp --fit setting')
    p.add_argument('--spec', choices=['none', 'mtp', 'dflash2'])
    p.add_argument('--draft', type=int)
    p.add_argument('--draft-min-p', type=float)
    p.add_argument('--draft-kv', choices=['fp16', 'int8', 'q8_0'], help='MTP draft KV cache dtype')
    p.add_argument('--spec-draft-n-min', type=int)
    p.add_argument('--spec-draft-p-split', type=float)
    p.add_argument('--spec-draft-sampling', choices=['greedy', 'probabilistic'])
    p.add_argument('--spec-draft-ubatch', type=int)
    p.add_argument('--batch', '--batch-size', dest='batch', type=int)
    p.add_argument('--ubatch', type=int)
    p.add_argument('--threads', type=int)
    p.add_argument('--threads-batch', type=int)
    p.add_argument('--qsa-top-k', type=int, help='llama.cpp Qwen4 QSA indexer top_k override')
    p.add_argument('--llama-arg', action='append', default=[], help='Extra llama.cpp argument (repeatable)')
    p.add_argument('--no-warmup', action='store_true', help='Skip post-load warmup completion')
    p.add_argument('--lookup-ngram', type=int, help='0 disables context lookup; e.g. 8 for copy/edit tasks')
    p.add_argument('--lookup-draft-tokens', type=int, help='Draft length for context lookup (default 7)')
    p.add_argument('--tp-prompt-partials', choices=['bf16', 'fp32'], help='TP prompt partial dtype (default bf16)')
    p.add_argument('--qsa-top-blocks', type=int, help='SM75 fork QSA top blocks (64..512, default 512; 256 boosts 64K-256K speed)')
    p.add_argument('--no-prefix-reuse', action='store_true', help='Disable KV prefix reuse across turns')
    p.add_argument('--vision-residency', choices=['overlay', 'resident', 'cpu'], default='overlay')
    p.add_argument('--no-vision', action='store_true')
    p.add_argument('--devices', default='0,1', help='CUDA devices, e.g. 0,1 on Kaggle T4 x2 or 0 on Colab')
    p.add_argument('--expert-residency', choices=['device', 'host', 'disk'],
                   help='MoE expert placement; use host on a GPU smaller than the model (e.g. Colab T4) to fill VRAM and host RAM before disk')
    p.add_argument('--expert-cache-mib', type=int, help='GPU expert cache size for host/disk residency')
    p.add_argument('--expert-host-mib', type=int, help='Pinned host expert memory cap in MiB')
    p.add_argument('--expert-locked-mib', type=int, help='Locked host expert memory cap in MiB')
    p.add_argument('--ngram-residency', choices=['ram', 'disk'],
                   help='n-gram table in host RAM (default) or read from its file')
    p.add_argument('--host-cache-mib', type=int, help='NInfer host context-cache budget in MiB (default 8192)')
    p.add_argument('--media-cache-mib', type=int, help='NInfer retained media cache in MiB (default 1024)')
    p.add_argument('--media-live-mib', type=int, help='NInfer live media buffer in MiB (default 2048)')
    p.add_argument('--host', default='127.0.0.1', help='Bind host (default 127.0.0.1)')
    p.add_argument('--port', type=int, default=8080, help='Bind port (default 8080; 0 picks a free port)')
    p.add_argument('--served-model-name', default=DEFAULT_SERVED_MODEL_NAME,
                   help=f'OpenAI API model name (default {DEFAULT_SERVED_MODEL_NAME})')
    p.add_argument('--api-key', default=None, help='Bearer/x-api-key required for /v1/* requests (or KINFER_API_KEY env)')
    p.add_argument('--cors', action='store_true', help='Send permissive CORS headers (opt-in for browser UIs)')
    p.add_argument('--tunnel', action='store_true', help='Expose the server via Cloudflare Quick Tunnel')
    p.add_argument('--max-hours', type=float, default=0.0, help='Optional graceful shutdown timer in hours (e.g. 8.5 on Kaggle)')
    p.add_argument('--build-sm75-fork', action='store_true', help='Build our patched SM75 NInfer v3 fork from source if not prebuilt')
    p.add_argument('--scratch', type=Path, default=None)
    p.add_argument('--output', type=Path, default=None)
    p.add_argument('--binary', type=Path)
    p.add_argument('--dataset', action='store_true', help='Use the mounted Kaggle serving dataset')
    p.add_argument('--verify-mounted', action='store_true', help='Run full SHA-256 verification on mounted Kaggle dataset files')
    p.add_argument('--dry-run', action='store_true')
    args = p.parse_args()

    if args.scratch is None:
        args.scratch = Path('/tmp/kinfer-serve') if kaggle else ensure_private_dir(default_cache_dir() / 'serve')
    if args.output is None:
        args.output = Path('/kaggle/working/kinfer-serve-out') if kaggle else ensure_private_dir(default_cache_dir() / 'serve-out')

    tunnel_enabled = bool(args.tunnel)
    non_loopback = str(args.host).strip().lower() not in ('127.0.0.1', 'localhost', '::1')

    env_api_key = os.environ.pop('KINFER_API_KEY', None)
    api_key = args.api_key or env_api_key
    generated_key = False
    if (tunnel_enabled or non_loopback) and not api_key and not args.dry_run:
        api_key = f'sk-kinfer-{secrets.token_urlsafe(24)}'
        generated_key = True
    cors = bool(args.cors)

    engine, spec, profile, protocol = resolve(
        args.root, preset=args.preset, model_id=args.model, context=args.context,
        split=args.split, kv=args.kv, spec_type=args.spec, draft=args.draft,
        draft_min_p=args.draft_min_p, tensor_split=args.tensor_split, ubatch=args.ubatch,
        lookup_ngram=args.lookup_ngram, lookup_draft_tokens=args.lookup_draft_tokens,
        tp_prompt_partials=args.tp_prompt_partials, qsa_top_blocks=args.qsa_top_blocks,
        prefix_reuse=not args.no_prefix_reuse,
        vision=not args.no_vision, vision_residency=args.vision_residency,
        host=args.host, port=args.port, served_model_name=args.served_model_name,
        api_key=api_key, cors=cors, load_mode=args.load_mode, lazy_mode=args.lazy_mode,
        batch=args.batch, threads=args.threads, threads_batch=args.threads_batch,
        flash_attn=args.flash_attn, fit=args.fit, spec_draft_n_min=args.spec_draft_n_min,
        spec_draft_p_split=args.spec_draft_p_split, spec_draft_sampling=args.spec_draft_sampling,
        spec_draft_ubatch=args.spec_draft_ubatch, draft_kv=args.draft_kv,
        qsa_top_k=args.qsa_top_k, llama_args=args.llama_arg, warmup=not args.no_warmup,
        devices=args.devices, expert_residency=args.expert_residency,
        expert_cache_mib=args.expert_cache_mib, expert_host_mib=args.expert_host_mib,
        expert_locked_mib=args.expert_locked_mib, ngram_residency=args.ngram_residency,
        host_cache_mib=args.host_cache_mib, media_cache_mib=args.media_cache_mib,
        media_live_mib=args.media_live_mib,
    )
    if args.binary:
        binary = args.binary.resolve()
    elif engine == 'llamacpp':
        binary = args.scratch.resolve() / 'runtime-llamacpp/extracted/llama-server'
    else:
        binary = args.scratch.resolve() / 'runtime-ninfer-prebuilt/extracted/ninfer-serve'
    needs_dflash2_attach = bool(
        profile.get('spec_type') == 'dflash2' and not spec.get('dflash2_bundled') and spec.get('dflash2_source')
    )
    dataset_ref = protocol['serve_dataset'] if engine == 'ninfer' else spec.get('kaggle_dataset')
    if args.dry_run:
        base_model = args.scratch / 'models' / spec['model']['file']
        model_path = (
            args.scratch / 'models-dflash2' / f'{base_model.stem}-dflash2-q8_0.ninfer'
            if needs_dflash2_attach else base_model
        )
        dummy_bundle = {
            'model': model_path,
            'engram': args.scratch / 'models' / spec['engram']['file'] if 'engram' in spec else None,
            'mmproj': None,
        }
        if args.dataset and dataset_ref:
            owner, slug = dataset_ref.split('/')[:2]
            mount = Path('/kaggle/input/datasets') / owner / slug
            model = spec['attached_model'] if needs_dflash2_attach else spec['model']
            dummy_bundle['model'] = mount / model['file']
            if 'engram' in spec:
                dummy_bundle['engram'] = mount / spec['engram']['file']
            if not args.binary and not args.build_sm75_fork and engine == 'ninfer':
                binary = args.scratch.resolve() / 'runtime-ninfer/build/apps/ninfer-serve'
        server = create_server(engine, binary, dummy_bundle, profile, protocol, args.output)
        safe_profile = {k: ('***' if k == 'api_key' and v else v) for k, v in profile.items()}
        print(json.dumps({
            'engine': engine, 'preset': args.preset, 'model': args.model or PRESETS[args.preset]['model'],
            'attach_dflash2_q8_0': needs_dflash2_attach and not args.dataset, 'tunnel': tunnel_enabled,
            'build_sm75_fork': bool(args.build_sm75_fork),
            'profile': safe_profile, 'command': redact_args(server.args),
            'endpoint': server.base + '/v1/chat/completions',
        }, indent=2))
        return

    with ExitStack() as stack:
        bundle = (
            mounted_bundle(spec, dataset_ref, needs_dflash2_attach,
                           target_dir=args.scratch / 'models')
            if args.dataset and dataset_ref else None
        )
        mounted = bundle is not None
        tunnel = None
        connection = None
        pool = None
        if tunnel_enabled or mounted or kaggle:
            pool = ThreadPoolExecutor(max_workers=5)
            if tunnel_enabled:
                tunnel = CloudflareTunnel(f'http://127.0.0.1:{args.port}', args.scratch, args.output)
                stack.callback(tunnel.close)
            stack.enter_context(pool)
        if tunnel and kaggle and args.port and args.host == '127.0.0.1':
            connection = pool.submit(tunnel.connect)
        if not kaggle:
            environment(args.output, require_dual_t4=True)

        # Overlap GGUF staging, runtime unpack and tunnel connection.
        stage_fut = None
        if (mounted and engine == 'llamacpp'
                and str(bundle.get('model', '')).startswith('/kaggle/input/')):
            stage_args = (bundle['model'], args.scratch / 'models')
            if pool is not None:
                stage_fut = pool.submit(_stage_mounted_llamacpp_model, *stage_args)
            else:
                bundle = {**bundle, 'model': _stage_mounted_llamacpp_model(*stage_args)}
        build_fut = None
        if not args.binary:
            if pool is not None:
                build_fut = pool.submit(
                    build_engine, engine, protocol, args.scratch, args.output,
                    build_sm75_fork=bool(args.build_sm75_fork), root=args.root,
                )
            else:
                binary = build_engine(
                    engine, protocol, args.scratch, args.output,
                    build_sm75_fork=bool(args.build_sm75_fork), root=args.root,
                )
        if stage_fut is not None:
            bundle = {**bundle, 'model': stage_fut.result()}
        cache = None
        buf_fut = None
        if mounted and kaggle and not args.binary and engine == 'ninfer':
            cache = stack.enter_context(tempfile.TemporaryDirectory(prefix='kinfer-io-'))
            buf_fut = pool.submit(_buffer_mounted_model, profile, bundle['model'], cache)
        if build_fut is not None:
            binary = build_fut.result()
        if not mounted:
            if args.dataset and not kaggle:
                raise RuntimeError('Serving dataset is not mounted')
            if kaggle:
                # Kaggle can accept a push but omit an unavailable dataset source.
                event('serve_download_fallback', missing_dataset=args.dataset)
                packages = [f"huggingface_hub=={protocol['packages']['huggingface_hub']}"]
                if needs_dflash2_attach:
                    packages += ['safetensors>=0.4,<1', 'gguf>=0.10,<1']
                subprocess.run([sys.executable, '-m', 'pip', 'install', '--disable-pip-version-check',
                                *packages], check=True)
            bundle = download_model_bundle(spec, args.scratch, args.output)
        if needs_dflash2_attach and not mounted:
            attached = attach_dflash2_q8_0(
                bundle['model'], spec['dflash2_source'],
                protocol['runtime_pins']['ninfer'], args.scratch, args.output,
            )
            bundle = {**bundle, 'model': attached}

        safe_profile = {k: ('***' if k == 'api_key' and v else v) for k, v in profile.items()}
        write_json(args.output / 'serving-manifest.json', {
            'engine': engine, 'preset': args.preset, 'profile': safe_profile,
            'tunnel': tunnel_enabled, 'auth_required': bool(api_key),
        })
        stopped = threading.Event()
        prev = {s: signal.signal(s, lambda *_: stopped.set()) for s in (signal.SIGINT, signal.SIGTERM)}
        deadline = (time.monotonic() + args.max_hours * 3600.0) if args.max_hours > 0 else None
        try:
            marker = None
            prefetch_stop = threading.Event()
            if buf_fut is not None:
                if buf_fut.result():
                    marker = Path(cache) / 'engram.start'
                    env = profile['env']
                    env['KINFER_MOUNTED_ENGRAM'] = str(bundle['engram'])
                    env['KINFER_ENGRAM_START'] = str(marker)
                    env.setdefault('CUDA_MODULE_LOADING', 'LAZY')
                    env.setdefault('OMP_WAIT_POLICY', 'PASSIVE')
                elif bundle.get('engram') is not None:
                    # Without the reader, NInfer opens the remote table in random
                    # mode. Keep the previous local Engram path in that case.
                    import shutil
                    table = Path(cache) / bundle['engram'].name
                    shutil.copyfile(bundle['engram'], table)
                    bundle['engram'] = table
            check = None
            if mounted and engine == 'ninfer':
                model = spec['attached_model'] if needs_dflash2_attach else spec['model']
                if args.verify_mounted or not kaggle:
                    check = pool.submit(_verify_bundle, bundle, model, spec['engram'],
                                        protocol.get('chunk_sha256_8mib', {}), marker, stopped)
                    stack.callback(stopped.set)
                else:
                    # Version-pinned Kaggle dataset: mounted_bundle already verified exact sizes;
                    # warm page cache without burning vCPUs on 37 GiB SHA-256 or blocking readiness.
                    pool.submit(_prefetch_bundle, bundle, marker, prefetch_stop)
                    stack.callback(prefetch_stop.set)
            server = create_server(engine, binary, bundle, profile, protocol, args.output)
            if tunnel and connection is None:
                def start_tunnel(base):
                    nonlocal connection
                    tunnel.target_url = base
                    connection = pool.submit(tunnel.connect)

                server.on_started = start_tunnel
            stack.enter_context(server)
            prefetch_stop.set()
            if check is not None:
                check.result()
            warmup_server(server, profile)
            event('serving_ready', engine=engine, preset=args.preset,
                  model=profile['served_model_name'], context=args.context,
                  vision=not args.no_vision, auth_required=bool(api_key),
                  endpoint=server.base + '/v1/chat/completions')
            if generated_key:
                key_notice = {'note': 'Session API key generated; pass --api-key or KINFER_API_KEY to supply your own.'}
                if not kaggle:
                    key_file = write_private_text(args.output / 'api-key.txt', api_key + '\n')
                    key_notice['key_file'] = str(key_file)
                event('generated_api_key_notice', **key_notice)
            if tunnel:
                connection.result()
                tunnel.verify()
                tunnel_url = str(tunnel.url or '').rstrip('/')
                if tunnel_url:
                    import shlex
                    attach_command = (
                        f"kinfer attach --url {shlex.quote(tunnel_url)}"
                        + (f" --api-key {shlex.quote(str(api_key))}" if api_key else '')
                        + f" --model {shlex.quote(str(profile['served_model_name']))}"
                        + f" --context {int(args.context)} --preset {shlex.quote(str(args.preset))}"
                    )
                    event('interactive_attach', url=tunnel_url, base_url=tunnel_url + '/v1',
                          api_key=api_key or '', model=profile['served_model_name'],
                          context=int(args.context), preset=args.preset,
                          command=attach_command)
                    print('\n' + '=' * 78, flush=True)
                    print('KINFER IS LIVE. COPY THIS COMMAND INTO YOUR LOCAL TERMINAL:', flush=True)
                    print(attach_command, flush=True)
                    print('=' * 78 + '\n', flush=True)
            while not stopped.wait(2):
                if server.process.poll() is not None:
                    raise RuntimeError('Inference server exited; inspect server log')
                if tunnel is not None:
                    tunnel.ensure_alive()
                if deadline is not None and time.monotonic() >= deadline:
                    event('max_hours_reached', max_hours=args.max_hours)
                    break
        finally:
            for s, handler in prev.items():
                signal.signal(s, handler)
            if not kaggle:
                try:
                    from .clients import suspend_connected_clients
                    suspend_connected_clients()
                except Exception:
                    pass


if __name__ == '__main__':
    main()
