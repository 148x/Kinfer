"""Sweep Qwen4 quality-serving llama.cpp flags inside one dual-T4 Kaggle session."""
import argparse
import copy
import json
import secrets
import time
from pathlib import Path

from .bench import quick_benchmark
from .common import ensure_private_dir, event, read_json, write_json
from .engines import build_engine, create_server
from .engines.base import environment
from .serve import (
    _stage_mounted_llamacpp_model,
    mounted_bundle,
    resolve,
    warmup_server,
)


# Keep each arm single-change from the new resident baseline, except the documented baseline.
SWEEP_CONFIGS = {
    'baseline_auto_mmap': {
        'load_mode': 'auto', 'lazy_mode': 'auto', 'spec_draft_ubatch': None,
        'ubatch': 512, 'spec_type': 'mtp', 'draft': 3, 'draft_min_p': 0.0, 'kv': 'int8',
    },
    'resident_none_off': {
        'load_mode': 'none', 'lazy_mode': 'off', 'spec_draft_ubatch': 128,
        'ubatch': 512, 'spec_type': 'mtp', 'draft': 3, 'draft_min_p': 0.0, 'kv': 'int8',
    },
    'auto_ub1024': {
        'load_mode': 'auto', 'lazy_mode': 'auto', 'spec_draft_ubatch': None,
        'ubatch': 1024, 'spec_type': 'mtp', 'draft': 3, 'draft_min_p': 0.0, 'kv': 'int8',
    },
    'auto_ub1024_nospec': {
        'load_mode': 'auto', 'lazy_mode': 'auto', 'spec_draft_ubatch': None,
        'ubatch': 1024, 'spec_type': 'none', 'kv': 'int8',
    },
    'resident_ub1024_nospec': {
        'load_mode': 'none', 'lazy_mode': 'off', 'spec_draft_ubatch': 128,
        'ubatch': 1024, 'spec_type': 'none', 'kv': 'int8',
    },
    'resident_ub1024_mtp4_p03': {
        'load_mode': 'none', 'lazy_mode': 'off', 'spec_draft_ubatch': 128,
        'ubatch': 1024, 'spec_type': 'mtp', 'draft': 4, 'draft_min_p': 0.3, 'kv': 'int8',
    },
    'resident_ub1024': {
        'load_mode': 'none', 'lazy_mode': 'off', 'spec_draft_ubatch': 128,
        'ubatch': 1024, 'spec_type': 'mtp', 'draft': 3, 'draft_min_p': 0.0, 'kv': 'int8',
    },
    'resident_ub2048': {
        'load_mode': 'none', 'lazy_mode': 'off', 'spec_draft_ubatch': 128,
        'ubatch': 2048, 'spec_type': 'mtp', 'draft': 3, 'draft_min_p': 0.0, 'kv': 'int8',
    },
    'resident_nospec': {
        'load_mode': 'none', 'lazy_mode': 'off', 'spec_draft_ubatch': 128,
        'ubatch': 512, 'spec_type': 'none', 'kv': 'int8',
    },
    'resident_mtp4_p03': {
        'load_mode': 'none', 'lazy_mode': 'off', 'spec_draft_ubatch': 128,
        'ubatch': 512, 'spec_type': 'mtp', 'draft': 4, 'draft_min_p': 0.3, 'kv': 'int8',
    },
    'resident_mtp5_p05': {
        'load_mode': 'none', 'lazy_mode': 'off', 'spec_draft_ubatch': 128,
        'ubatch': 512, 'spec_type': 'mtp', 'draft': 5, 'draft_min_p': 0.5, 'kv': 'int8',
    },
    'resident_mtp4_prob': {
        'load_mode': 'none', 'lazy_mode': 'off', 'spec_draft_ubatch': 128,
        'ubatch': 512, 'spec_type': 'mtp', 'draft': 4, 'draft_min_p': 0.3,
        'spec_draft_sampling': 'probabilistic', 'kv': 'int8',
    },
    'resident_f16kv': {
        'load_mode': 'none', 'lazy_mode': 'off', 'spec_draft_ubatch': 128,
        'ubatch': 512, 'spec_type': 'mtp', 'draft': 3, 'draft_min_p': 0.0, 'kv': 'fp16',
    },
    'resident_qsa1024': {
        'load_mode': 'none', 'lazy_mode': 'off', 'spec_draft_ubatch': 128,
        'ubatch': 512, 'spec_type': 'mtp', 'draft': 3, 'draft_min_p': 0.0, 'kv': 'int8',
        'qsa_top_k': 1024,
    },
    'resident_layer_split': {
        'load_mode': 'none', 'lazy_mode': 'off', 'spec_draft_ubatch': 128,
        'ubatch': 512, 'spec_type': 'mtp', 'draft': 3, 'draft_min_p': 0.0, 'kv': 'int8',
        'split': 'layer',
    },
    'resident_split_4852': {
        'load_mode': 'none', 'lazy_mode': 'off', 'spec_draft_ubatch': 128,
        'ubatch': 512, 'spec_type': 'mtp', 'draft': 3, 'draft_min_p': 0.0, 'kv': 'int8',
        'tensor_split': '48,52',
    },
    'resident_threads4': {
        'load_mode': 'none', 'lazy_mode': 'off', 'spec_draft_ubatch': 128,
        'ubatch': 512, 'spec_type': 'mtp', 'draft': 3, 'draft_min_p': 0.0, 'kv': 'int8',
        'threads': 4, 'threads_batch': 4,
    },
}


def _model_path(spec, scratch, explicit=None):
    if explicit:
        path = Path(explicit).expanduser().resolve()
        if not path.is_file():
            raise RuntimeError(f'Model file not found: {path}')
        return path
    pin = spec['model']
    target = Path(scratch) / 'models' / pin['file']
    if target.is_file() and target.stat().st_size == pin['size']:
        event('sweep_model_cached', path=str(target))
        return target
    dataset_ref = spec.get('kaggle_dataset')
    if not dataset_ref:
        raise RuntimeError('No model file cached and no kaggle_dataset configured; pass --model')
    bundle = mounted_bundle(spec, dataset_ref, False, target_dir=Path(scratch) / 'models')
    if not bundle:
        raise RuntimeError(
            'Model file is not staged and Kaggle dataset is not mounted. '
            'Add the dataset as Kaggle notebook input or pass --model.'
        )
    source = Path(bundle['model'])
    if str(source).startswith('/kaggle/input/'):
        return _stage_mounted_llamacpp_model(source, Path(scratch) / 'models')
    return source


def _profile_for(base, name, overrides, api_key):
    profile = copy.deepcopy(base)
    profile['id'] = f'sweep-{name}'
    profile['api_key'] = api_key
    profile['warmup'] = False  # measured explicitly around warmup_server()
    profile.pop('qsa_top_k', None)
    qsa_top_k = overrides.get('qsa_top_k')
    for key, value in overrides.items():
        if key == 'qsa_top_k':
            continue
        if value is None:
            profile.pop(key, None)
        else:
            profile[key] = value
    if qsa_top_k is not None:
        profile['llama_args'] = list(profile.get('llama_args') or []) + [
            '--override-kv', f'qwen4exp.attention.indexer.top_k=int:{int(qsa_top_k)}',
        ]
    return profile


def _read_telemetry(output, profile_id):
    path = Path(output) / f'{profile_id}.telemetry-summary.json'
    if path.is_file():
        try:
            return read_json(path)
        except Exception:
            pass
    return None


def run_sweep(root=None, configs=None, context=131072, tokens=256, timeout=300,
              scratch=None, output=None, model=None, repeats=1):
    root = Path(root).resolve() if root else Path(__file__).resolve().parents[2]
    scratch = Path(scratch or '/tmp/kinfer-serve')
    output = Path(output or '/kaggle/working/kinfer-sweep-out')
    ensure_private_dir(output)
    ensure_private_dir(scratch)
    scratch.mkdir(parents=True, exist_ok=True)
    output.mkdir(parents=True, exist_ok=True)

    environment(output, require_dual_t4=True)
    _, spec, base_profile, protocol = resolve(
        root, preset='quality', context=context, warmup=False,
    )
    binary = build_engine('llamacpp', protocol, scratch, output, root=root)
    model_path = _model_path(spec, scratch, explicit=model)
    bundle = {'model': model_path, 'engram': None, 'mmproj': None}
    api_key = f'sk-kinfer-sweep-{secrets.token_urlsafe(18)}'

    names = list(SWEEP_CONFIGS) if not configs else [
        name.strip() for name in str(configs).split(',') if name.strip()
    ]
    unknown = [name for name in names if name not in SWEEP_CONFIGS]
    if unknown:
        raise ValueError(f'Unknown sweep configs: {unknown}; choose from {sorted(SWEEP_CONFIGS)}')

    results = []
    results_path = output / 'sweep-results.json'
    for name in names:
        overrides = SWEEP_CONFIGS[name]
        profile = _profile_for(base_profile, name, overrides, api_key)
        record = {
            'config': name,
            'overrides': {k: v for k, v in overrides.items() if k != 'api_key'},
            'context': context,
            'status': 'running',
            'model': str(model_path),
            'load_mode': profile.get('load_mode'),
            'lazy_mode': profile.get('lazy_mode'),
            'kv': profile.get('kv'),
            'ubatch': profile.get('ubatch'),
            'spec_type': profile.get('spec_type'),
            'draft': profile.get('draft'),
            'draft_min_p': profile.get('draft_min_p'),
        }
        event('sweep_config_start', config=name, **{
            k: record[k] for k in ('load_mode', 'lazy_mode', 'kv', 'ubatch', 'spec_type', 'draft', 'draft_min_p')
        })
        started = time.monotonic()
        try:
            with create_server('llamacpp', binary, bundle, profile, protocol, output) as server:
                record['load_s'] = round(time.monotonic() - started, 3)
                w_started = time.monotonic()
                record['warmup_ok'] = warmup_server(server, {**profile, 'warmup': True}, timeout=timeout)
                record['warmup_s'] = round(time.monotonic() - w_started, 3)
                reports = []
                for _ in range(max(1, int(repeats))):
                    reports.append(quick_benchmark(
                        server.base, api_key=api_key,
                        model=profile['served_model_name'],
                        max_tokens=int(tokens), timeout=timeout,
                    ))
                record['benchmarks'] = reports
                record['bench'] = reports[-1]
                record['harmonics'] = [r.get('harmonic_tps') for r in reports]
                record['mats'] = [r.get('mat') for r in reports]
                record['status'] = 'ok'
        except Exception as exc:
            record['status'] = 'failed'
            record['error'] = str(exc)[-2000:]
            record['elapsed_s'] = round(time.monotonic() - started, 3)
        record['telemetry'] = _read_telemetry(output, profile['id'])
        results.append(record)
        write_json(results_path, {'root': str(root), 'results': results})
        bench = record.get('bench') or {}
        event('sweep_config_complete', config=name, status=record['status'],
              load_s=record.get('load_s'), warmup_s=record.get('warmup_s'),
              harmonic_tps=bench.get('harmonic_tps'), harmonics=record.get('harmonics'),
              mat=bench.get('mat'), error=(record.get('error') or '')[:200])
        print(json.dumps({
            'config': name, 'status': record['status'],
            'load_s': record.get('load_s'), 'warmup_s': record.get('warmup_s'),
            'harmonic_tps': bench.get('harmonic_tps'), 'harmonics': record.get('harmonics'),
            'mat': bench.get('mat'), 'mats': record.get('mats'),
            'error': (record.get('error') or '')[:300] or None,
        }), flush=True)

    print(f'\nSWEEP_RESULTS={results_path}', flush=True)
    for record in results:
        bench = record.get('bench') or {}
        telemetry = record.get('telemetry') or {}
        print(
            f"{record['config']:24s} {record['status']:7s} "
            f"load={str(record.get('load_s')):>7s}s warm={str(record.get('warmup_s')):>6s}s "
            f"tps={str(record.get('harmonics') or bench.get('harmonic_tps')):>18s} "
            f"mat={str(record.get('mats') or bench.get('mat')):>12s} "
            f"ram={telemetry.get('peak_ram_mib')} vram={telemetry.get('peak_vram_mib')}"
        )
    return {'results_file': str(results_path), 'results': results}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=None)
    p.add_argument('--configs', help=f"Comma list; default all: {','.join(SWEEP_CONFIGS)}")
    p.add_argument('--context', type=int, default=131072)
    p.add_argument('--tokens', type=int, default=256)
    p.add_argument('--timeout', type=int, default=300)
    p.add_argument('--repeats', type=int, default=1, help='Benchmark repeats per loaded server')
    p.add_argument('--scratch', type=Path, default=Path('/tmp/kinfer-serve'))
    p.add_argument('--output', type=Path, default=Path('/kaggle/working/kinfer-sweep-out'))
    p.add_argument('--model', help='Optional path to an already local GGUF')
    args = p.parse_args(argv)
    run_sweep(
        root=args.root, configs=args.configs, context=args.context,
        tokens=args.tokens, timeout=args.timeout, scratch=args.scratch,
        output=args.output, model=args.model, repeats=args.repeats,
    )


if __name__ == '__main__':
    main()
