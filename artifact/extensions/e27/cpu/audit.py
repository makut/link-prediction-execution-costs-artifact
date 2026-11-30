"""Recompute paired E27 CPU summaries from each retained case/repetition."""
import argparse
import hashlib
import json
import math
import statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent


def audit(path):
    data = json.loads(path.read_text())
    assert data['status'] == 'PASS'
    dataset = data['dataset']
    assert dataset in ('citation2','friendster')
    cohort = HERE/(dataset+'_cases.json')
    assert hashlib.sha256(cohort.read_bytes()).hexdigest() == data['cohort_file_sha256']
    cases = json.loads(cohort.read_text())['cases']
    assert len(cases) == len(data['records']) == data['ordered_sets'] == 128
    assert (data['warmup_sweeps'],data['measured_sweeps']) == (1,4)
    arms = ('native64','native_compact')
    source = data['records']
    for i,(case,r) in enumerate(zip(cases,source)):
        assert r['archive_record_index'] == case['archive_record_index'] and r['node_set_sha256'] == case['node_set_sha256']
        assert r['order'] == [list(arms if (i+s)%2 == 0 else reversed(arms)) for s in range(1,5)]
        for arm in arms:
            assert len(r[arm]) == 4
            for q in r[arm]:
                assert 0 < q['call_seconds'] <= q['edge_seconds'] <= q['edge_drnl_seconds']
    out = {}
    for metric in ('call_seconds','edge_seconds','edge_drnl_seconds'):
        totals = {a:math.fsum(statistics.median(y[metric] for y in x[a]) for x in source) for a in arms}
        ratio = totals['native_compact']/totals['native64']
        sweeps = {a:[math.fsum(x[a][j][metric] for x in source) for j in range(4)] for a in arms}
        saved = data['summary'][metric]
        for a in arms:
            assert math.isclose(totals[a], saved[a],rel_tol=1e-12)
            assert all(math.isclose(x,y,rel_tol=1e-12) for x,y in zip(sweeps[a],saved['sweep_sum_seconds'][a]))
        assert math.isclose(ratio,saved['ratio_compact_over_native64'],rel_tol=1e-12)
        sweep_ratios = [a/b for a,b in zip(sweeps['native_compact'],sweeps['native64'])]
        out[metric] = {'sum_case_median_seconds':totals, 'compact_over_64':ratio, 'sweep_ratios':sweep_ratios}
    return {'dataset':dataset,'report_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'summaries':out}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('reports',nargs='+',type=Path)
    args=parser.parse_args()
    print(json.dumps([audit(p) for p in args.reports], indent=2))
