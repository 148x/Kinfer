"""llama.cpp CUDA runtime and managed dual-T4 server for raw GGUF checkpoints."""
from .. import __version__
import os
from pathlib import Path
import shutil
import tarfile
import tempfile
import time
import urllib.request

from ..common import DEFAULT_SERVED_MODEL_NAME, event, sha256_file, write_json
from .base import BaseServer


QWEN4_CHAT_TEMPLATE = Path(__file__).resolve().parent.parent / 'configs' / 'qwen4-chat-template.jinja'


def _extract_verified_archive(archive_file, staged_dir, label):
    """Extract a SHA-pinned release archive, allowing only symlinks that stay inside it."""
    staged_dir = Path(staged_dir)
    staged_dir.mkdir(parents=True, exist_ok=True)
    root = staged_dir.resolve()
    with tarfile.open(archive_file, 'r:*') as archive:
        for member in archive:
            name = member.name
            if not name or '\x00' in name or name.startswith(('/', '\\')):
                raise RuntimeError(f'Unexpected archive member in {label}: {name}')
            rel = Path(name.replace('\\', '/'))
            if rel.is_absolute() or '..' in rel.parts:
                raise RuntimeError(f'Unexpected archive member in {label}: {name}')
            dest = (staged_dir / rel).resolve()
            if dest != root and root not in dest.parents:
                raise RuntimeError(f'Unexpected archive member in {label}: {name}')
            if member.isdir():
                dest.mkdir(parents=True, exist_ok=True)
                continue
            if member.issym():
                link_target = Path(member.linkname)
                resolved = (dest.parent / link_target).resolve()
                if resolved != root and root not in resolved.parents:
                    raise RuntimeError(f'Unsafe symlink in {label}: {name} -> {member.linkname}')
                dest.parent.mkdir(parents=True, exist_ok=True)
                if dest.exists() or dest.is_symlink():
                    dest.unlink()
                os.symlink(member.linkname, dest)
                continue
            if member.isfile():
                dest.parent.mkdir(parents=True, exist_ok=True)
                src = archive.extractfile(member)
                if src is None:
                    raise RuntimeError(f'Unable to extract archive member in {label}: {name}')
                with src, dest.open('wb') as dst:
                    shutil.copyfileobj(src, dst, length=1024 * 1024)
                if os.name != 'nt':
                    dest.chmod(member.mode & 0o777)
                continue
            if member.islnk():
                target = Path(member.linkname.replace('\\', '/'))
                if target.is_absolute() or '..' in target.parts:
                    raise RuntimeError(f'Unsafe hardlink in {label}: {name} -> {member.linkname}')
                source = (staged_dir / target).resolve()
                if (source != root and root not in source.parents) or not source.is_file():
                    raise RuntimeError(f'Unsafe hardlink in {label}: {name} -> {member.linkname}')
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source, dest)
                continue
            raise RuntimeError(f'Unexpected archive member in {label}: {name}')


def _download(url, path, expected_sha256, output, label):
    path = Path(path)
    if path.is_file() and sha256_file(path) == expected_sha256:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f'{label}-', suffix='.part', dir=str(path.parent))
    tmp = Path(tmp_name)
    try:
        event('llamacpp_download_start', label=label, url=url)
        req = urllib.request.Request(url, headers={'User-Agent': f'kinfer/{__version__}'})
        with os.fdopen(fd, 'wb') as dst:
            fd = -1
            with urllib.request.urlopen(req, timeout=600) as resp:
                total = int(resp.headers.get('Content-Length') or 0)
                written = 0
                last_report = time.monotonic()
                last_bytes = 0
                started = last_report
                while True:
                    chunk = resp.read(8 * 1024 * 1024)
                    if not chunk:
                        break
                    dst.write(chunk)
                    written += len(chunk)
                    now = time.monotonic()
                    if now - last_report >= 10:
                        rate = (written - last_bytes) / max(0.001, now - last_report) / 1e6
                        pct = (written * 100.0 / total) if total else 0.0
                        event('download_progress', file=label, downloaded_bytes=written,
                              total_bytes=total, percent=round(pct, 1),
                              rate_mbps=round(rate, 1), elapsed_s=round(now - started, 1))
                        last_report, last_bytes = now, written
        digest = sha256_file(tmp)
        if digest != expected_sha256:
            raise RuntimeError(f'{label} SHA-256 mismatch: got {digest}, expected {expected_sha256}')
        tmp.replace(path)
    except BaseException:
        if fd >= 0:
            os.close(fd)
        tmp.unlink(missing_ok=True)
        raise
    event('llamacpp_download_complete', label=label, bytes=path.stat().st_size)
    return path


def build_llamacpp(protocol, scratch, output, root=None):
    """Download, verify, and extract the pinned llama.cpp CUDA server runtime."""
    pin = protocol['runtime_pins']['llamacpp']
    scratch, output = Path(scratch), Path(output)
    install_dir = scratch / 'runtime-llamacpp'
    extracted = install_dir / 'extracted'
    if extracted.exists():
        hits = sorted(extracted.rglob('llama-server'))
        if hits:
            return hits[0]
    install_dir.mkdir(parents=True, exist_ok=True)
    binary_archive = _download(
        pin['binary_url'], install_dir / 'llama-server.tar.gz', pin['binary_sha256'], output, 'llama-server',
    )
    cudart_archive = _download(
        pin['cudart_url'], install_dir / 'cudart.tar.gz', pin['cudart_sha256'], output, 'cudart',
    )
    staging = Path(tempfile.mkdtemp(prefix='extracted-', dir=str(install_dir)))
    try:
        _extract_verified_archive(binary_archive, staging, binary_archive.name)
        _extract_verified_archive(cudart_archive, staging, cudart_archive.name)
        if extracted.exists():
            shutil.rmtree(extracted)
        staging.replace(extracted)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    hits = [p for p in sorted(extracted.rglob('llama-server')) if p.is_file()]
    if not hits:
        raise RuntimeError('llama-server binary not found inside llama.cpp release archive')
    binary = hits[0]
    write_json(output / 'runtime-llamacpp.json', {
        'source': pin, 'tag': pin.get('tag'), 'cuda_architecture': 75,
        'binary_sha256': sha256_file(binary), 'binary': str(binary),
    })
    event('llamacpp_ready', tag=pin.get('tag'), binary=str(binary))
    return binary


class LlamaServer(BaseServer):
    """llama-server with the GGUF model on dual T4s and the PLE table kept in host RAM."""

    def __init__(self, binary, bundle, profile, protocol, output):
        super().__init__('llamacpp', binary, bundle, profile, protocol, output)
        host = str(profile.get('host', '127.0.0.1'))
        port = int(profile.get('port', 8080)) or 8080
        probe_host = '127.0.0.1' if host in ('0.0.0.0', '::', '') else host
        self.base = f'http://{probe_host}:{port}'
        split = str(profile.get('split_mode') or profile.get('split') or 'layer')
        if split == 'single':
            split = 'none'
        tensor_split = str(profile.get('tensor_split', '50,50'))
        args = [
            str(self.binary),
            '--model', str(bundle['model']),
            '--alias', str(profile.get('served_model_name', DEFAULT_SERVED_MODEL_NAME)),
            '--host', host,
            '--port', str(port),
            '--ctx-size', str(self.context_tokens),
            '--parallel', '1',
            '--gpu-layers', '99',
            '--split-mode', split,
            '--flash-attn', str(profile.get('flash_attn', 'on')),
            '--fit', str(profile.get('fit', 'off')),
            '--jinja',
            '--no-webui',
        ]
        if split != 'none' and tensor_split.lower() != 'auto':
            args += ['--tensor-split', tensor_split]
        for override in profile.get('override_tensors', []):
            args += ['--override-tensor', str(override)]
        chat_template = profile.get('chat_template', 'qwen4')
        if chat_template == 'qwen4':
            args += ['--chat-template-file', str(QWEN4_CHAT_TEMPLATE)]
        elif chat_template and chat_template != 'embedded':
            args += ['--chat-template-file', str(Path(chat_template))]
        if profile.get('vision') and bundle.get('mmproj'):
            args += ['--mmproj', str(bundle['mmproj'])]
        cache_reuse = 256 if profile.get('prefix_reuse', True) else 0
        args += ['--cache-reuse', str(cache_reuse)]
        args += self._load_mode_args(profile)
        args += self._lazy_mode_args(profile)
        args += self._kv_args(profile)
        args += self._speculative_args(profile)
        if profile.get('batch'):
            args += ['--batch-size', str(profile['batch'])]
        if profile.get('ubatch'):
            args += ['--ubatch-size', str(profile['ubatch'])]
        if profile.get('threads'):
            args += ['--threads', str(profile['threads'])]
        if profile.get('threads_batch'):
            args += ['--threads-batch', str(profile['threads_batch'])]
        if profile.get('api_key'):
            args += ['--api-key', str(profile['api_key'])]
        if profile.get('cors'):
            args += ['--cors-origins', '*']
        if profile.get('llama_args'):
            args += [str(x) for x in profile['llama_args']]
        self.args = args

    @staticmethod
    def _load_mode_args(profile):
        mode = str(profile.get('load_mode') or '').lower()
        if not mode:
            return []
        if mode not in ('auto', 'none', 'mmap', 'mlock', 'mmap+mlock', 'dio'):
            raise ValueError(f'llama.cpp load_mode must be auto, none, mmap, mlock, mmap+mlock, or dio, got {mode}')
        return ['--load-mode', mode]

    @staticmethod
    def _lazy_mode_args(profile):
        mode = str(profile.get('lazy_mode') or '').lower()
        if not mode:
            return []
        if mode not in ('auto', 'on', 'off'):
            raise ValueError(f'llama.cpp lazy_mode must be auto, on, or off, got {mode}')
        return ['--lazy-mode', mode]

    @staticmethod
    def _kv_args(profile):
        dtype = str(profile.get('kv') or 'fp16').lower()
        if dtype in ('fp16', 'f16'):
            return []
        if dtype in ('int8', 'q8_0'):
            return ['--cache-type-k', 'q8_0', '--cache-type-v', 'q8_0']
        raise ValueError(f'llama.cpp KV cache supports fp16 or int8, got {dtype}')

    @staticmethod
    def _speculative_args(profile):
        spec_type = str(profile.get('spec_type') or 'none')
        if spec_type == 'none':
            return []
        if spec_type != 'mtp':
            raise ValueError(f'llama.cpp supports spec_type none or mtp, got {spec_type}')
        draft = int(profile.get('draft') or 0)
        if draft <= 0:
            return []
        args = ['--spec-type', 'draft-mtp', '--spec-draft-n-max', str(draft)]
        min_p = float(profile.get('draft_min_p') or 0.0)
        if min_p > 0:
            args += ['--spec-draft-p-min', str(min_p)]
        if profile.get('spec_draft_n_min') is not None:
            args += ['--spec-draft-n-min', str(int(profile['spec_draft_n_min']))]
        if profile.get('spec_draft_p_split') is not None:
            args += ['--spec-draft-p-split', str(float(profile['spec_draft_p_split']))]
        if profile.get('spec_draft_sampling'):
            sampling = str(profile['spec_draft_sampling'])
            if sampling not in ('greedy', 'probabilistic'):
                raise ValueError(f'llama.cpp draft sampling must be greedy or probabilistic, got {sampling}')
            args += ['--spec-draft-sampling', sampling]
        if profile.get('spec_draft_ubatch'):
            args += ['--spec-draft-n-ubatch', str(int(profile['spec_draft_ubatch']))]
        draft_kv = str(profile.get('draft_kv') or '').lower()
        if draft_kv in ('int8', 'q8_0'):
            args += ['--spec-draft-type-k', 'q8_0', '--spec-draft-type-v', 'q8_0']
        elif draft_kv and draft_kv not in ('fp16', 'f16'):
            raise ValueError(f'llama.cpp draft KV cache supports fp16 or int8, got {draft_kv}')
        return args

    def build_env(self):
        env = super().build_env()
        roots = {self.binary.parent, self.binary.parent.parent}
        lib_dirs = []
        for root in roots:
            if not root.is_dir():
                continue
            for item in root.rglob('*.so*'):
                if item.is_file():
                    lib_dirs.append(str(item.parent))
        existing = env.get('LD_LIBRARY_PATH', '')
        parts = list(dict.fromkeys([*lib_dirs, *([existing] if existing else [])]))
        env['LD_LIBRARY_PATH'] = ':'.join(parts)
        return env
