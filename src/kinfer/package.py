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


def _interactive_cell_code(platform, preset, context,
                           served_model_name=DEFAULT_SERVED_MODEL_NAME, max_hours=0.0,
                           clone_url='https://github.com/148x/Kinfer.git'):
    enforce_context(context)
    from .serve import PRESETS as SERVE_PRESETS
    if preset not in SERVE_PRESETS:
        raise ValueError(f'Unknown serve preset: {preset}')
    if platform not in ('kaggle', 'colab'):
        raise ValueError(f'Unknown notebook platform: {platform}')
    if platform == 'colab':
        platform_label = 'Google Colab'
        platform_note = '# GPU: A100 40GB recommended; L4 24GB works at 64K; free T4 fills VRAM and host RAM, then spills experts to disk.'
    else:
        platform_label = 'Kaggle'
        platform_note = '# Kaggle: GPU T4 x2 and Internet on; the serving dataset mounts or downloads automatically.'
    return f'''# Kinfer permanent interactive server bootstrap for {platform_label}.
{platform_note}
# This cell pulls the latest Kinfer launcher on every run, so it never needs to be replaced.
# Edit only the variables below if you want another preset or context length.
import os, pathlib, shutil, subprocess, sys

KINFER_PLATFORM = {platform!r}
KINFER_PRESET = {preset!r}
KINFER_CONTEXT = {int(context)}
KINFER_MAX_HOURS = {float(max_hours)}
KINFER_CLONE_URL = {clone_url!r}

ROOT = pathlib.Path('/tmp/kinfer-source')
if not (ROOT / 'src/kinfer/interactive.py').is_file():
    shutil.rmtree(ROOT, ignore_errors=True)
    subprocess.run(['git', 'clone', '--depth', '1', KINFER_CLONE_URL, str(ROOT)], check=True)
else:
    updated = subprocess.run(['git', '-C', str(ROOT), 'pull', '--ff-only'])
    if updated.returncode != 0:
        shutil.rmtree(ROOT, ignore_errors=True)
        subprocess.run(['git', 'clone', '--depth', '1', KINFER_CLONE_URL, str(ROOT)], check=True)

env = os.environ.copy()
env['PYTHONPATH'] = str(ROOT / 'src') + ((os.pathsep + env['PYTHONPATH']) if env.get('PYTHONPATH') else '')
COMMAND = [
    sys.executable, '-m', 'kinfer.interactive',
    '--platform', KINFER_PLATFORM,
    '--preset', KINFER_PRESET,
    '--context', str(KINFER_CONTEXT),
    '--served-model-name', {served_model_name!r},
]
if KINFER_MAX_HOURS > 0:
    COMMAND += ['--max-hours', str(KINFER_MAX_HOURS)]
try:
    status = subprocess.call(COMMAND, env=env)
except KeyboardInterrupt:
    status = 130
if status:
    raise RuntimeError(f'Kinfer interactive server exited with status {{status}}')
'''


def manual_notebook_code(root=None, preset='quality', context=131072,
                         served_model_name=DEFAULT_SERVED_MODEL_NAME, max_hours=0.0,
                         clone_url='https://github.com/148x/Kinfer.git'):
    """Return a paste-ready permanent Kaggle notebook cell that serves interactively."""
    return _interactive_cell_code('kaggle', preset, context, served_model_name, max_hours, clone_url)


def colab_notebook_code(root=None, preset='quality', context=65536,
                        served_model_name=DEFAULT_SERVED_MODEL_NAME, max_hours=0.0,
                        clone_url='https://github.com/148x/Kinfer.git'):
    """Return a paste-ready permanent Google Colab cell that serves on GPU 0."""
    return _interactive_cell_code('colab', preset, context, served_model_name, max_hours, clone_url)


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
2. Set **Runtime -> Change runtime type -> GPU**. Use **A100 40GB** (recommended) or **L4 24GB** with `64K` context. Free `T4` (`16 GB`) fills GPU VRAM and host RAM first, then spills overflow experts to disk automatically (slower). TPU is not supported.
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
