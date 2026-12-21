"""TITAN: rank completed combined screening results; never approve production."""
import argparse
import csv
import json
import math
from pathlib import Path
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / 'outputs/profiling/optimization_comparison'
MODELS = {'convnext_tiny', 'convnext_small', 'swin_tiny', 'swin_small'}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def key(row):
    return (row['candidate_id'], int(row['batch_size']), row['comparison'])


def positive(value):
    return math.isfinite(float(value)) and float(value) > 0


def select(path):
    s = json.loads(path.read_text(encoding='utf-8-sig'))
    require(s['status'] == 'completed' and not s['failures'] and s['planned_trials'] == s['successful_trials'], 'Incomplete validation')
    q = read_csv(Path(s['queue']))
    require({r['model_name'] for r in q} == MODELS, 'Queue must cover all four models')
    require(len(q) == s['candidate_count'] == len({r['candidate_id'] for r in q}), 'Queue count mismatch')
    configs = {r['candidate_id']: r for r in q}
    metrics = s['metrics']
    expected = {(r['candidate_id'], int(r['batch_size']), 'candidate') for r in q}
    for model in MODELS:
        b = configs[model + '_baseline']
        expected.update((b['candidate_id'], int(r['batch_size']), 'same_batch') for r in q if r['model_name'] == model and int(r['batch_size']) != int(b['batch_size']))
    require(len(metrics) == len(expected) and {key(r) for r in metrics} == expected, 'Missing or duplicate metric groups')
    trials = read_csv(path.parent / 'combined_trials.csv')
    require(len(trials) == s['planned_trials'] and {key(t) for t in trials} == expected, 'Trial inventory mismatch')
    require(len(trials) % len(expected) == 0, 'Unequal repeat count')
    repeats = len(trials) // len(expected)
    require(repeats >= 3, 'At least three repeats required')
    from statistics import median
    for r in metrics:
        group = [t for t in trials if key(t) == key(r)]
        require(len(group) == repeats == r['successful_repeats'] and r['eligible'] is True, 'Incomplete group: '+str(key(r)))
        require(len({t['repeat'] for t in group}) == repeats, 'Duplicate repeats')
        for t in group:
            require(t['status'] == 'passed' and int(t['successful_updates']) >= 3 and math.isfinite(float(t['mean_loss'])), 'Failed stability check')
            require(all(positive(t[k]) for k in ('images_per_second','peak_allocated_mib','peak_reserved_mib')), 'Invalid trial metrics')
            require(float(t['minimum_sampled_free_vram_mib']) >= 512, 'VRAM safety failure')
            require(configs[t['candidate_id']]['pin_memory'].lower() != 'true' or t['actually_pinned'].lower() == 'true', 'Pinning failed')
        for field, value in [('images_per_second', median(float(t['images_per_second']) for t in group)), ('peak_allocated_mib', max(float(t['peak_allocated_mib']) for t in group)), ('peak_reserved_mib', max(float(t['peak_reserved_mib']) for t in group)), ('minimum_sampled_free_vram_mib', min(float(t['minimum_sampled_free_vram_mib']) for t in group))]:
            require(math.isclose(float(r[field]), value, rel_tol=1e-8), 'Aggregate mismatch: '+field)
    ranked, recommendations = [], {}
    for model in sorted(MODELS):
        rows = [dict(r) for r in metrics if r['model_name'] == model and r['comparison'] == 'candidate']
        baseline = next(r for r in rows if r['candidate_id'] == model+'_baseline')
        for r in rows:
            ref = next(x for x in metrics if x['candidate_id'] == baseline['candidate_id'] and x['batch_size'] == r['batch_size'])
            r['baseline_speedup'] = r['images_per_second']/baseline['images_per_second']
            r['same_batch_speedup'] = r['images_per_second']/ref['images_per_second']
            r['images_per_second_per_gib'] = r['images_per_second']*1024/r['peak_allocated_mib']
            r['pareto_optimal'] = not any(x['images_per_second'] >= r['images_per_second'] and x['peak_allocated_mib'] <= r['peak_allocated_mib'] and (x['images_per_second'] > r['images_per_second'] or x['peak_allocated_mib'] < r['peak_allocated_mib']) for x in rows)
            r['configuration'] = configs[r['candidate_id']]
        fastest = max(rows, key=lambda r:(r['images_per_second'], -r['peak_allocated_mib']))
        memory = min(rows, key=lambda r:(r['peak_allocated_mib'], -r['images_per_second']))
        balanced = min((r for r in rows if r['images_per_second'] >= .95*fastest['images_per_second']), key=lambda r:(r['peak_allocated_mib'], -r['images_per_second']))
        recommendations[model] = dict(baseline=baseline, performance=fastest, memory_efficient=memory, balanced=balanced, performance_gain_at_least_5_pct=fastest['baseline_speedup'] >= 1.05)
        ranked.extend(sorted(rows,key=lambda r:-r['images_per_second']))
    return dict(status='completed', source=str(path), repeats=repeats, candidate_count=len(q), production_approved=False, thermal_verification='Inherited trial safety checks; independent temperature audit not available in aggregate metrics.', recommendations=recommendations), ranked


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--report', type=Path)
    args = p.parse_args()
    paths = [args.report] if args.report else sorted((BASE/'combined_validation').glob('*/combined_validation_summary.json'), key=lambda x:x.stat().st_mtime, reverse=True)
    for path in paths:
        try:
            summary, rows = select(path)
            break
        except (ValueError, KeyError, OSError, StopIteration, TypeError) as exc:
            print(f'Rejected {path}: {exc}')
    else:
        raise SystemExit('No complete eligible four-model validation report found.')
    out = BASE/'final_selection'/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
    out.mkdir(parents=True)
    (out/'final_optimization_summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False), encoding='utf-8')
    flat = [{k:v for k,v in r.items() if k != 'configuration'} for r in rows]
    with (out/'ranked_candidates.csv').open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(flat[0])); w.writeheader(); w.writerows(flat)
    for model, profiles in summary['recommendations'].items():
        print('\n'+model)
        for name in ('performance','memory_efficient','balanced'):
            r = profiles[name]
            print(f"  {name}: {r['candidate_id']} | {r['images_per_second']:.2f} img/s | {r['peak_allocated_mib']:.2f} MiB | {r['baseline_speedup']:.2f}x")
    print('\nProduction approved: FALSE\nOutput:', out)


if __name__ == '__main__':
    main()
