"""Create private, self-contained Kaggle scripts from Kinfer v2 source (no credentials)."""
import argparse
import base64
import hashlib
import io
import json
from pathlib import Path
import zipfile

from .common import DEFAULT_SERVED_MODEL_NAME, PACKAGE_DIR, config_dir, config_path, enforce_context, read_json, write_json


def _zip_kinfer_source(root=None, job_override=None):
    buf = io.BytesIO()
    cfg_root = config_dir(root)
    pkg_root = PACKAGE_DIR
    with zipfile.ZipFile(buf, 'w', compression=zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(pkg_root.rglob('*')):
            if not path.is_file() or '__pycache__' in path.parts:
                continue
            rel_in_pkg = path.relative_to(pkg_root)
            if rel_in_pkg.parts and rel_in_pkg.parts[0] == 'configs':
                continue
            archive.write(path, (Path('src/kinfer') / rel_in_pkg).as_posix())
        for path in sorted(cfg_root.rglob('*')):
            if not path.is_file() or '__pycache__' in path.parts:
                continue
            rel_in_cfg = path.relative_to(cfg_root)
            arc_rel = Path('src/kinfer/configs') / rel_in_cfg
            if job_override is not None and rel_in_cfg == Path('jobs.json'):
                job_id, job = job_override
                info = zipfile.ZipInfo.from_file(path, arc_rel.as_posix())
                info.compress_type = zipfile.ZIP_DEFLATED
                archive.writestr(info, json.dumps({job_id: job}, indent=2) + '\n')
            else:
                archive.write(path, arc_rel.as_posix())
    payload = buf.getvalue()
    return payload, base64.b64encode(payload).decode('ascii'), hashlib.sha256(payload).hexdigest()


def package_serve(root, account, owner, slug, title, destination, preset='quality', context=65536,
                  served_model_name=DEFAULT_SERVED_MODEL_NAME, api_key='', max_hours=8.5, qsa_top_blocks=None,
                  extra_serve_args=None, kernel_sources=None, build_sm75_fork=False, use_dataset=True):
    """Package a private Kaggle dual-T4 serving kernel running kinfer.serve --tunnel."""
    destination = Path(destination)
    enforce_context(context)
    protocol = read_json(config_path('protocol.json', root))
    from .serve import PRESETS as SERVE_PRESETS
    models = read_json(config_path('models.json', root))
    preset_model = (SERVE_PRESETS.get(preset) or {}).get('model')
    preset_spec = models.get(preset_model) or {}
    engine = preset_spec.get('engine', 'ninfer')
    _, encoded, digest = _zip_kinfer_source(root)
    serve_argv = [
        'kinfer.serve',
        '--root', '/tmp/kinfer-source',
        '--preset', preset,
        '--context', str(context),
        '--served-model-name', served_model_name,
        '--host', '127.0.0.1',
        '--port', '8080',
        '--tunnel',
        '--max-hours', str(max_hours),
        '--scratch', '/tmp/kinfer-serve',
        '--output', '/kaggle/working/kinfer-serve-out',
    ]
    if qsa_top_blocks is not None:
        serve_argv += ['--qsa-top-blocks', str(int(qsa_top_blocks))]
    if build_sm75_fork:
        serve_argv += ['--build-sm75-fork']
    if extra_serve_args:
        serve_argv += list(extra_serve_args)

    if preset_spec.get('dataset_bundled') is False:
        dataset = None
    elif engine == 'ninfer':
        dataset = protocol.get('serve_dataset') if use_dataset and not kernel_sources else None
    else:
        dataset = preset_spec.get('kaggle_dataset') if use_dataset and not kernel_sources else None
    if dataset:
        serve_argv.append('--dataset')

    destination.mkdir(parents=True, exist_ok=True)
    script = f'''# Generated Kinfer v2 private Kaggle serving script.
import base64, hashlib, io, os, pathlib, sys, zipfile
payload = base64.b64decode({encoded!r})
assert hashlib.sha256(payload).hexdigest() == {digest!r}
root = pathlib.Path('/tmp/kinfer-source')
root.mkdir(parents=True, exist_ok=True)
zipfile.ZipFile(io.BytesIO(payload)).extractall(root)
output = pathlib.Path('/kaggle/working/kinfer-serve-out')
output.mkdir(parents=True, exist_ok=True)
os.environ['HF_HUB_DISABLE_TELEMETRY'] = '1'
os.environ['HF_HUB_DOWNLOAD_TIMEOUT'] = '60'
os.environ['TOKENIZERS_PARALLELISM'] = 'false'
os.environ['KINFER_API_KEY'] = {api_key!r}
sys.path.insert(0, str(root / 'src'))
sys.argv = {serve_argv!r}
from kinfer.serve import main
main(kaggle=True)
'''
    (destination / 'serve_kernel.py').write_text(script, encoding='utf-8')
    metadata = {
        'id': f'{owner}/{slug}',
        'title': title,
        'code_file': 'serve_kernel.py',
        'language': 'python',
        'kernel_type': 'script',
        'is_private': True,
        'enable_gpu': True,
        'enable_internet': True,
        'machine_shape': 'NvidiaTeslaT4',
        'dataset_sources': [dataset] if dataset else [],
        'competition_sources': [],
        'kernel_sources': list(kernel_sources or []),
        'model_sources': [],
    }
    write_json(destination / 'kernel-metadata.json', metadata)
    write_json(destination / 'bundle-manifest.json', {
        'sha256': digest, 'mode': 'serve', 'preset': preset, 'context': context,
        'account': str(account), 'metadata': metadata,
    })
    return metadata


def manual_notebook_code(root=None, preset='quality', context=131072,
                         served_model_name=DEFAULT_SERVED_MODEL_NAME, max_hours=0.0,
                         clone_url='https://github.com/148x/Kinfer.git'):
    """Return a paste-ready Kaggle notebook cell that serves interactively and prints `kinfer attach`."""
    enforce_context(context)
    protocol = read_json(config_path('protocol.json', root))
    from .serve import PRESETS as SERVE_PRESETS
    models = read_json(config_path('models.json', root))
    preset_model = (SERVE_PRESETS.get(preset) or {}).get('model')
    if not preset_model or preset_model not in models:
        raise ValueError(f'Unknown serve preset: {preset}')
    spec = models[preset_model]
    engine = spec.get('engine', 'ninfer')
    dataset_ref = protocol.get('serve_dataset') if engine == 'ninfer' else spec.get('kaggle_dataset')
    if spec.get('dataset_bundled') is False:
        dataset_ref = None
    dataset_slug = '/'.join(str(dataset_ref).split('/')[:2]) if dataset_ref else ''
    serve_argv = [
        'kinfer.serve', '--root', '/tmp/kinfer-source', '--preset', preset,
        '--context', str(int(context)), '--served-model-name', served_model_name,
        '--host', '127.0.0.1', '--port', '0', '--tunnel',
        '--scratch', '/tmp/kinfer-serve', '--output', '/kaggle/working/kinfer-serve-out',
    ]
    if max_hours and float(max_hours) > 0:
        serve_argv += ['--max-hours', str(float(max_hours))]
    if dataset_ref:
        serve_argv += ['--dataset']
    return f'''# Kinfer manual interactive server for Kaggle notebook editor.
# GPU: T4 x2 · Internet: On · Add Input dataset: {dataset_slug or 'none'}
import os, pathlib, shutil, subprocess, sys

DATASET = {dataset_slug!r}
if not pathlib.Path('/kaggle/input').exists():
    raise RuntimeError('Open this notebook in Kaggle editor with GPU T4 x2 and Internet enabled.')
if DATASET:
    owner, slug = DATASET.split('/')[:2]
    mount_ok = (
        (pathlib.Path('/kaggle/input/datasets') / owner / slug).is_dir()
        or (pathlib.Path('/kaggle/input') / slug).is_dir()
    )
    if not mount_ok:
        try:
            import kagglehub
        except ImportError:
            subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'kagglehub'], check=True)
            import kagglehub
        print(f'Dataset not mounted; downloading {{DATASET}} via kagglehub...', flush=True)
        try:
            dataset_root = pathlib.Path(kagglehub.dataset_download(DATASET))
        except Exception as exc:
            raise RuntimeError(f'Could not download dataset {{DATASET}}: {{exc}}') from exc
        os.environ['KINFER_DATASET_ROOT'] = str(dataset_root)
        os.environ['KINFER_DATASET_REF'] = DATASET
        print(f'Using downloaded dataset at {{dataset_root}}', flush=True)

root = pathlib.Path('/tmp/kinfer-source')
if not (root / 'src/kinfer/serve.py').is_file():
    shutil.rmtree(root, ignore_errors=True)
    subprocess.run(['git', 'clone', '--depth', '1', {clone_url!r}, str(root)], check=True)
else:
    subprocess.run(['git', '-C', str(root), 'pull', '--ff-only'], check=True)

out = pathlib.Path('/kaggle/working/kinfer-serve-out')
out.mkdir(parents=True, exist_ok=True)
# Clear stale child processes from an earlier cell run so the new server can bind and use GPU.
import time
for stale in ('llama-server', 'cloudflared'):
    subprocess.run(['pkill', '-f', stale], check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
time.sleep(1)
os.environ['HF_HUB_DISABLE_TELEMETRY'] = '1'
os.environ['TOKENIZERS_PARALLELISM'] = 'false'
os.environ.pop('KINFER_API_KEY', None)
sys.path.insert(0, str(root / 'src'))
sys.argv = {serve_argv!r}
from kinfer.serve import main
main(kaggle=True)
'''


def colab_notebook_code(root=None, preset='quality', context=65536,
                        served_model_name=DEFAULT_SERVED_MODEL_NAME, max_hours=0.0,
                        clone_url='https://github.com/148x/Kinfer.git'):
    """Return a paste-ready Google Colab cell that serves on GPU 0 and prints `kinfer attach`."""
    enforce_context(context)
    from .serve import PRESETS as SERVE_PRESETS
    models = read_json(config_path('models.json', root))
    preset_model = (SERVE_PRESETS.get(preset) or {}).get('model')
    if not preset_model or preset_model not in models:
        raise ValueError(f'Unknown serve preset: {preset}')
    spec = models[preset_model]
    engine = spec.get('engine', 'ninfer')
    serve_argv = [
        'kinfer.serve', '--root', '/tmp/kinfer-source', '--preset', preset,
        '--context', str(int(context)), '--served-model-name', served_model_name,
        '--host', '127.0.0.1', '--port', '0', '--devices', '0', '--tunnel',
        '--scratch', '/tmp/kinfer-serve', '--output', '/content/kinfer-serve-out',
    ]
    if max_hours and float(max_hours) > 0:
        serve_argv += ['--max-hours', str(float(max_hours))]
    minimum_mib = int((spec.get('model', {}).get('size') or 0) / (1024 ** 2))
    return f'''# Kinfer manual interactive server for Google Colab.
# GPU: A100 40GB recommended; L4 24GB works at 64K context; free T4 16GB uses disk expert offload.
import os, pathlib, re, shutil, subprocess, sys, time

gpu = subprocess.run(
    ['nvidia-smi', '--query-gpu=name,memory.total', '--format=csv,noheader'],
    capture_output=True, text=True,
)
gpu_lines = [line.strip() for line in gpu.stdout.splitlines() if line.strip()]
if gpu.returncode != 0 or not gpu_lines:
    raise RuntimeError('No GPU detected. In Colab choose Runtime -> Change runtime type -> GPU.')
print('GPU:', '; '.join(gpu_lines), flush=True)
vram_mib = [int(value) for value in re.findall(r'(\\d+)\\s*MiB', gpu.stdout)]
minimum_mib = {minimum_mib}
engine = {engine!r}
small_gpu = bool(vram_mib) and max(vram_mib) < minimum_mib
if small_gpu and engine != 'ninfer':
    raise RuntimeError(
        f"GPU has {{max(vram_mib)}} MiB VRAM; preset {preset!r} needs about {{minimum_mib}} MiB. "
        "Use Colab Pro A100 40GB or L4 24GB, or choose an NInfer preset."
    )
if small_gpu:
    print(
        f'VRAM {{max(vram_mib)}} MiB < model {{minimum_mib}} MiB: routing MoE experts through disk. '
        'This works on a free T4 but decodes much slower than Kaggle T4 x2.',
        flush=True,
    )

root = pathlib.Path('/tmp/kinfer-source')
if not (root / 'src/kinfer/serve.py').is_file():
    shutil.rmtree(root, ignore_errors=True)
    subprocess.run(['git', 'clone', '--depth', '1', {clone_url!r}, str(root)], check=True)
else:
    subprocess.run(['git', '-C', str(root), 'pull', '--ff-only'], check=True)

out = pathlib.Path('/content/kinfer-serve-out')
out.mkdir(parents=True, exist_ok=True)
# Clear stale child processes from an earlier cell run so the new server can bind and use GPU.
for stale in ('ninfer-serve', 'llama-server', 'cloudflared'):
    subprocess.run(['pkill', '-f', stale], check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
time.sleep(1)
os.environ['HF_HUB_DISABLE_TELEMETRY'] = '1'
os.environ['HF_HUB_DOWNLOAD_TIMEOUT'] = '60'
os.environ['TOKENIZERS_PARALLELISM'] = 'false'
os.environ.pop('KINFER_API_KEY', None)
sys.path.insert(0, str(root / 'src'))
for module_name in [name for name in sys.modules if name == 'kinfer' or name.startswith('kinfer.')]:
    del sys.modules[module_name]
import importlib
importlib.invalidate_caches()
sys.path_importer_cache.pop(str(root / 'src'), None)
sys.argv = {serve_argv!r}
if small_gpu:
    sys.argv += [
        '--expert-residency', 'disk', '--ngram-residency', 'disk',
        '--no-prefix-reuse', '--media-cache-mib', '0', '--media-live-mib', '512',
    ]
from kinfer.serve import main
main(kaggle=True)
'''


def package_notebook(root=None, destination='kinfer-manual.ipynb', preset='quality',
                     context=131072, served_model_name=DEFAULT_SERVED_MODEL_NAME, max_hours=0.0,
                     platform='kaggle'):
    """Write an interactive Kaggle or Google Colab notebook that prints a `kinfer attach` command."""
    destination = Path(destination)
    if platform not in ('kaggle', 'colab'):
        raise ValueError(f'Unknown notebook platform: {platform}')
    if platform == 'colab':
        code = colab_notebook_code(root, preset=preset, context=context,
                                   served_model_name=served_model_name, max_hours=max_hours)
        dataset_slug = ''
        markdown = f'''# Kinfer manual server for Google Colab ({preset})

1. Open <https://colab.research.google.com/> and import this notebook.
2. Set **Runtime -> Change runtime type -> GPU**. Use **A100 40GB** (recommended) or **L4 24GB** with `64K` context. Free `T4` (`16 GB`) enables disk expert offload automatically (slower). TPU is not supported.
3. Click **Run All**. Wait until the output prints `COPY THIS COMMAND INTO YOUR LOCAL TERMINAL`.
4. Copy that `kinfer attach ...` command into your local terminal. It saves the live session and syncs OpenCode.
5. Keep this Colab tab open while using the model. The model downloads fresh each runtime because `/tmp` resets.
'''
    else:
        code = manual_notebook_code(root, preset=preset, context=context,
                                    served_model_name=served_model_name, max_hours=max_hours)
        protocol = read_json(config_path('protocol.json', root))
        from .serve import PRESETS as SERVE_PRESETS
        models = read_json(config_path('models.json', root))
        preset_model = (SERVE_PRESETS.get(preset) or {}).get('model')
        spec = models.get(preset_model) or {}
        engine = spec.get('engine', 'ninfer')
        dataset_ref = protocol.get('serve_dataset') if engine == 'ninfer' else spec.get('kaggle_dataset')
        if spec.get('dataset_bundled') is False:
            dataset_ref = None
        dataset_slug = '/'.join(str(dataset_ref).split('/')[:2]) if dataset_ref else ''
        markdown = f'''# Kinfer manual server ({preset})

1. Set **Accelerator** to `GPU T4 x2` and turn **Internet** on.
2. Add the private dataset `{dataset_slug}` as notebook input (**Add Input**).
3. Click **Run All**. Wait until the output prints `COPY THIS COMMAND INTO YOUR LOCAL TERMINAL`.
4. Copy that `kinfer attach ...` command into your local terminal. It saves the live session and syncs OpenCode.
5. Keep this Kaggle notebook session running while using the model.
'''
    notebook = {
        'cells': [
            {
                'cell_type': 'markdown',
                'metadata': {},
                'source': markdown.splitlines(keepends=True),
            },
            {
                'cell_type': 'code',
                'execution_count': None,
                'metadata': {},
                'outputs': [],
                'source': code.splitlines(keepends=True),
            },
        ],
        'metadata': {
            'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
            'language_info': {'name': 'python', 'version': '3.11'},
        },
        'nbformat': 4,
        'nbformat_minor': 5,
    }
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(notebook, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    return {'destination': str(destination), 'preset': preset, 'context': context,
            'dataset': dataset_slug or None, 'platform': platform, 'code': code}


def package(root, job_id, destination, slug_override=None, title_override=None):
    destination = Path(destination)
    protocol = read_json(config_path('protocol.json', root))
    enforce_context(protocol['context_tokens'])
    job = dict(read_json(config_path('jobs.json', root))[job_id])
    if slug_override:
        job['slug'] = slug_override
    if title_override:
        job['title'] = title_override

    _, encoded, digest = _zip_kinfer_source(root, job_override=(job_id, job))

    destination.mkdir(parents=True, exist_ok=True)
    script = f'''# Generated from Kinfer v2 source. No credentials are embedded.
import base64, hashlib, io, json, os, pathlib, subprocess, sys, time, zipfile
os.environ['KINF_EXPERIMENT_STARTED'] = str(time.time())
payload = base64.b64decode({encoded!r})
assert hashlib.sha256(payload).hexdigest() == {digest!r}
root = pathlib.Path('/tmp/kinfer-source')
root.mkdir(parents=True, exist_ok=True)
zipfile.ZipFile(io.BytesIO(payload)).extractall(root)
output = pathlib.Path('/kaggle/working/kinfer-results')
output.mkdir(parents=True, exist_ok=True)
(output / 'source-bundle.sha256').write_text({digest!r} + '\\n')
protocol = json.loads((root / 'src/kinfer/configs/protocol.json').read_text())
job = json.loads((root / 'src/kinfer/configs/jobs.json').read_text())[{job_id!r}]
os.environ['HF_HUB_DISABLE_TELEMETRY'] = '1'
os.environ['HF_HUB_DOWNLOAD_TIMEOUT'] = '60'
os.environ['TOKENIZERS_PARALLELISM'] = 'false'
print(json.dumps({{'event': 'install_start', 'job': {job_id!r}, 'engine': job['engine']}}), flush=True)
packages = [f"{{name}}=={{version}}" for name, version in protocol['packages'].items()
            if name != 'evalplus' or job.get('quality', False)]
if job.get('attach_dflash2', False) or job.get('attach_dflash2_gguf', False):
    packages += ['safetensors>=0.4,<1', 'gguf>=0.10,<1']
if job.get('quality', False):
    packages += ['pyarrow>=15,<22', 'nltk>=3.9,<4', 'langdetect>=1.0.9,<2', 'immutabledict>=4,<5', 'absl-py>=2,<3', 'fire>=0.6,<1']
with (output / 'installation.log').open('w') as log:
    res = subprocess.run([sys.executable, '-m', 'pip', 'install', '--disable-pip-version-check', *packages],
                         stdout=log, stderr=subprocess.STDOUT)
if res.returncode:
    print((output / 'installation.log').read_text()[-10000:], flush=True)
    raise RuntimeError('Dependency installation failed')
sys.path.insert(0, str(root / 'src'))
sys.argv = ['kinfer.run', '--root', str(root), '--job', {job_id!r}, '--output', str(output)]
from kinfer.run import main
main()
'''
    (destination / 'experiment.py').write_text(script, encoding='utf-8')
    metadata = {
        'id': f"{job['owner']}/{job['slug']}",
        'title': job['title'],
        'code_file': 'experiment.py',
        'language': 'python',
        'kernel_type': 'script',
        'is_private': True,
        'enable_gpu': True,
        'enable_internet': True,
        'machine_shape': 'NvidiaTeslaT4',
        'dataset_sources': list(job.get('dataset_sources', [])),
        'competition_sources': [],
        'kernel_sources': list(job.get('kernel_sources', [])),
        'model_sources': [],
    }
    write_json(destination / 'kernel-metadata.json', metadata)
    write_json(destination / 'bundle-manifest.json', {
        'sha256': digest, 'job': job_id, 'account': job['account'], 'metadata': metadata,
    })
    return metadata


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('job')
    p.add_argument('--root', type=Path, default=Path.cwd())
    p.add_argument('--destination', type=Path)
    p.add_argument('--slug', help='Optional slug override')
    args = p.parse_args()
    dest = args.destination or (args.root / 'scratch/remote' / args.job)
    print(json.dumps(package(args.root, args.job, dest, slug_override=args.slug), indent=2))


if __name__ == '__main__':
    main()
