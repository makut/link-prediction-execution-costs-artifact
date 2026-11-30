"""Extract frozen inputs and archived output fingerprints, with no timing-dependent filtering."""
from pathlib import Path
import argparse
import hashlib
import json
import numpy as np

OUT = Path(__file__).resolve().parent
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--friendster-records', type=Path, required=True, help='Root of the extracted E20 public result bundle')
parser.add_argument('--citation2-records', type=Path, required=True, help='Root of the extracted E22 recorded bundle')
parser.add_argument('--e26-pins', type=Path, required=True, help='Path to the E26 packet/pins directory')
parser.add_argument('--output-dir', type=Path, default=OUT)
args = parser.parse_args()
PROTOCOL = {
    'friendster': (args.friendster_records, 'sources/records/friendster_exact_int32.json', 'ea6187fe6ccae1c157b98e89831c8d614cee0d1469c47bb252ca4df19ec99e66'),
    'citation2': (args.citation2_records, 'results/cohort/citation2_exact_int32.json', '4c6093e6ac941a5b6d03c3e40cb82005e63df39188cfe07574c1957fd446d7eb')
}

def read(path):
    return json.loads(path.read_bytes())

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

for dataset, (root, archive_path, expected_plan) in PROTOCOL.items():
    plan_path = root/'results/native/replay_plan.json'
    raw_path = root/'results/native/persistent_touched_reset.json'
    source = root/archive_path
    assert sha(plan_path) == expected_plan
    plan, raw, archive = map(read, (plan_path, raw_path, source))
    assert raw['replay_plan_sha256'] == expected_plan
    assert sha(source) == plan['archive']['sha256'] == raw['archive_sha256']
    assert len(plan['selected']) == len(raw['records']) == 128
    cases = []
    for rec, old in zip(plan['selected'], raw['records']):
        idx = rec['archive_record_index']
        assert old['archive_record_index'] == idx
        original = archive['records'][idx]
        assert all(original[k] == val for k,val in rec.items() if k != 'archive_record_index')
        assert old['exact_edges'] and old['exact_drnl'] and old['exact_ordered_rows_cols_and_original_eids']
        nodes = original['nodes']
        assert hashlib.sha256(np.asarray(nodes, dtype='<i8').tobytes()).hexdigest() == rec['node_set_sha256']
        cases.append(dict(rec, nodes=nodes, root_positions=old['root_positions'], ordered_sha256=old['ordered_output_sha256']))
    graph = read(args.e26_pins/(dataset+'_graph_expected.json'))
    native = read(args.e26_pins/(dataset+'_native_expected.json'))
    value = dict(graph=graph,native=native,dataset=dataset,archive_sha256=sha(source),plan_sha256=sha(plan_path),
                 archived_native_outputs_sha256=sha(raw_path), cases=cases)
    (args.output_dir/(dataset+'_cases.json')).write_text(json.dumps(value, separators=(',',':'))+'\n')
