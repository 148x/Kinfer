"""Stable interactive server entrypoint used by permanent Kaggle and Colab cells."""
import argparse
import importlib
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

from .common import DEFAULT_SERVED_MODEL_NAME, config_path, enforce_context, read_json
from .serve import PRESETS


def repo_root():
    candidate = Path(__file__).resolve().parents[2]
    if (candidate / 'src/kinfer/configs/protocol.json').is_file():
        return candidate
    return None


def read_preset(repo, preset):
    models = read_json(config_path('models.json', repo))
    model_key = PRESETS[preset]['model']
    return models[model_key]


def _base_serve_argv(repo, preset, context, served_model_name, max_hours, platform, devices):
    output = '/content/kinfer-serve-out' if platform == 'colab' else '/kaggle/working/kinfer-serve-out'
    argv = [
        '--root', str(repo) if repo else '/tmp/kinfer-source',
        '--preset', preset,
        '--context', str(int(context)),
        '--served-model-name', served_model_name,
        '--host', '127.0.0.1',
        '--port', '0',
        '--devices', devices,
        '--tunnel',
        '--scratch', '/tmp/kinfer-serve',
        '--output', output,
    ]
    if max_hours and float(max_hours) > 0:
        argv += ['--max-hours', str(float(max_hours))]
    return argv


def _default_host_expert_mib():
    """Cap pinned host experts to leave host RAM free on small-GPU runtimes."""
    total_mib = None
    try:
        for line in Path('/proc/meminfo').read_text(encoding='utf-8').splitlines():
            if line.startswith('MemTotal:'):
                total_mib = int(line.split()[1]) // 1024
                break
    except OSError:
        pass
    if total_mib:
        return max(1024, min(8192, total_mib - 5120))
    return 4096


def colab_serve_argv(repo, preset, context, served_model_name=DEFAULT_SERVED_MODEL_NAME,
                     max_hours=0.0, gpu_stdout=None):
    enforce_context(context)
    if gpu_stdout is None:
        result = subprocess.run(
            ['nvidia-smi', '--query-gpu=name,memory.total', '--format=csv,noheader'],
            capture_output=True, text=True,
        )
        gpu_stdout = result.stdout
        if result.returncode != 0:
            raise RuntimeError('No GPU detected. In Colab choose Runtime -> Change runtime type -> GPU.')
    gpu_lines = [line.strip() for line in gpu_stdout.splitlines() if line.strip()]
    if not gpu_lines:
        raise RuntimeError('No GPU detected. In Colab choose Runtime -> Change runtime type -> GPU.')
    print('GPU:', '; '.join(gpu_lines), flush=True)
    vram_mib = [int(value) for value in re.findall(r'(\d+)\s*MiB', gpu_stdout)]
    spec = read_preset(repo, preset)
    engine = spec.get('engine', 'ninfer')
    minimum_mib = int((spec.get('model', {}).get('size') or 0) / (1024 ** 2))
    small_gpu = bool(vram_mib) and max(vram_mib) < minimum_mib
    if small_gpu and engine != 'ninfer':
        raise RuntimeError(
            f"GPU has {max(vram_mib)} MiB VRAM; preset {preset!r} needs about {minimum_mib} MiB. "
            "Use Colab Pro A100 40GB or L4 24GB, or choose an NInfer preset."
        )
    if small_gpu:
        host_mib = _default_host_expert_mib()
        print(
            f'VRAM {max(vram_mib)} MiB < model {minimum_mib} MiB: filling GPU VRAM and '
            f'{host_mib} MiB pinned host RAM before falling back to disk for MoE experts. '
            'This works on a free T4 but decodes much slower than Kaggle T4 x2.',
            flush=True,
        )
    argv = _base_serve_argv(repo, preset, context, served_model_name, max_hours, 'colab', '0')
    if small_gpu:
        argv += [
            '--expert-residency', 'host', '--ngram-residency', 'disk',
            '--expert-host-mib', str(host_mib), '--expert-locked-mib', '0',
            '--no-prefix-reuse', '--media-cache-mib', '0', '--media-live-mib', '512',
        ]
    elif engine == 'llamacpp':
        if vram_mib and max(vram_mib) - minimum_mib < 2048:
            raise RuntimeError(
                f"GPU has {max(vram_mib)} MiB VRAM; preset {preset!r} needs about {minimum_mib} MiB "
                "plus 2048 MiB headroom for KV cache and compute buffers. "
                "Use quality-ornith (IQ3_M) on a free T4, or Colab Pro."
            )
        # Let llama.cpp size the GPU MoE cache and keep overflow experts in host RAM first.
        argv += ['--llama-arg=--moe-cache-fit']
        if spec.get('mmproj') and vram_mib and max(vram_mib) - minimum_mib < 5120:
            # Keep the vision projector on the CPU when VRAM headroom is tight.
            argv += ['--llama-arg=--no-mmproj-offload']
    return argv


def kaggle_serve_argv(repo, preset, context, served_model_name=DEFAULT_SERVED_MODEL_NAME,
                      max_hours=0.0):
    enforce_context(context)
    spec = read_preset(repo, preset)
    protocol = read_json(config_path('protocol.json', repo))
    engine = spec.get('engine', 'ninfer')
    dataset_ref = protocol.get('serve_dataset') if engine == 'ninfer' else spec.get('kaggle_dataset')
    if spec.get('dataset_bundled') is False:
        dataset_ref = None
    if dataset_ref and len(str(dataset_ref).split('/')) < 2:
        raise ValueError(f'Invalid Kaggle dataset reference: {dataset_ref!r}')
    argv = _base_serve_argv(repo, preset, context, served_model_name, max_hours, 'kaggle', '0,1')
    if dataset_ref:
        argv.append('--dataset')
    return argv, dataset_ref


def ensure_kaggle_dataset(dataset_ref):
    if not dataset_ref:
        return None
    from .serve import _mounted_dataset_root
    root = _mounted_dataset_root(dataset_ref)
    if root.is_dir():
        return root
    try:
        import kagglehub
    except ImportError:
        subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'kagglehub'], check=True)
        kagglehub = importlib.import_module('kagglehub')
    print(f'Dataset not mounted; downloading {dataset_ref} via kagglehub...', flush=True)
    try:
        dataset_root = Path(kagglehub.dataset_download(dataset_ref))
    except Exception as exc:
        raise RuntimeError(f'Could not download dataset {dataset_ref}: {exc}') from exc
    os.environ['KINFER_DATASET_ROOT'] = str(dataset_root)
    os.environ['KINFER_DATASET_REF'] = dataset_ref
    print(f'Using downloaded dataset at {dataset_root}', flush=True)
    return dataset_root


def _cleanup_stale_processes():
    # Clear children from an earlier run in the same notebook kernel.
    for stale in ('ninfer-serve', 'llama-server', 'cloudflared'):
        subprocess.run(['pkill', '-f', stale], check=False,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    time.sleep(1)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--platform', choices=['kaggle', 'colab'], required=True)
    parser.add_argument('--preset', choices=sorted(PRESETS), default='quality-swift')
    parser.add_argument('--context', type=int, default=65536)
    parser.add_argument('--served-model-name', default=DEFAULT_SERVED_MODEL_NAME)
    parser.add_argument('--max-hours', type=float, default=0.0)
    args = parser.parse_args(argv)
    enforce_context(args.context)
    repo = repo_root()
    if args.platform == 'kaggle' and not Path('/kaggle/input').exists():
        raise RuntimeError('Run this cell in Kaggle with GPU T4 x2 and Internet enabled.')

    _cleanup_stale_processes()
    os.environ['HF_HUB_DISABLE_TELEMETRY'] = '1'
    os.environ['HF_HUB_DOWNLOAD_TIMEOUT'] = '60'
    os.environ['TOKENIZERS_PARALLELISM'] = 'false'
    os.environ.pop('KINFER_API_KEY', None)

    if args.platform == 'colab':
        serve_argv = colab_serve_argv(
            repo, args.preset, args.context, args.served_model_name, args.max_hours,
        )
    else:
        serve_argv, dataset_ref = kaggle_serve_argv(
            repo, args.preset, args.context, args.served_model_name, args.max_hours,
        )
        ensure_kaggle_dataset(dataset_ref)

    output = Path('/content/kinfer-serve-out' if args.platform == 'colab'
                  else '/kaggle/working/kinfer-serve-out')
    output.mkdir(parents=True, exist_ok=True)
    sys.argv = ['kinfer-serve', *serve_argv]
    from .serve import main as serve_main
    serve_main(kaggle=True)


if __name__ == '__main__':
    main()
