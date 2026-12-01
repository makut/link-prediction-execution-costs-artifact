"""Verify an E28 package using only Python's standard library and local inputs."""
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import subprocess
import sys
import tarfile
import tempfile


E27_SHA = '08f2d1f3a8251f23233c0106357b809a4a5da401a29ca49a3dee29845409bae0'
E27_BYTES = 1291189
PACKET_SHA = '4d22203195b3c70f23086ad449722ca3b56d848a7f233f52af0a4c3176f26750'
REFERENCE_SHA = 'b2db20462d4d7d768ef43389138022e9ff9daf005a6c37c35b26c0fe1dad49a4'
RUNNER_SHA = 'e8a8887fd54d0d0c3eec7244ea8ad5e2114c750ce8b02b59706202ace9cbe70d'
PLAN_SHA = '79048fc7ec3fc59a30ff54766c10e8ae920e9e3bbc441faa28c5abb5a6980e6b'


def need(condition, message):
    if not condition:
        raise ValueError(message)


def canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def identity(data):
    return {'bytes':len(data), 'sha256':hashlib.sha256(data).hexdigest()}


def scientific_projection(value):
    if isinstance(value,dict):
        return {k:scientific_projection(v) for k,v in value.items()
                if k not in ('raw_report_sha256','raw_exit_sha256')}
    if isinstance(value,list):
        return [scientific_projection(v) for v in value]
    return value


def checked_file(root, name):
    relative = PurePosixPath(name)
    need(not relative.is_absolute() and '..' not in relative.parts and str(relative) == name,
         'Unsafe member path: ' + name)
    path = root / name
    need(path.is_file() and not path.is_symlink() and path.resolve().is_relative_to(root),
         'Missing or unsafe file: ' + name)
    need(path.stat().st_size <= 16 * 2**20, 'Oversized package member: ' + name)
    return path.read_bytes()


def e27_reference(archive, reference):
    """Cross-check all public Friendster reports without extracting the archive."""
    need(identity(archive) == {'bytes':E27_BYTES, 'sha256':E27_SHA}, 'E27 dependency differs')
    need(hashlib.sha256(canonical(reference)).hexdigest() == REFERENCE_SHA,
         'Consumer reference projection differs')
    import io
    members = {}
    total = 0
    with tarfile.open(fileobj=io.BytesIO(archive), mode='r:gz') as bundle:
        for member in bundle:
            p = PurePosixPath(member.name)
            need(not p.is_absolute() and '..' not in p.parts and not member.issym() and not member.islnk(),
                 'Unsafe dependency member')
            need(member.name not in members and member.isfile(), 'Non-file or duplicate dependency member')
            total += member.size
            need(0 <= member.size <= 16 * 2**20 and total <= 64 * 2**20, 'Oversized dependency')
            members[member.name] = bundle.extractfile(member).read()
    manifest_name = 'e27/app/packet_final/SOURCE_MANIFEST.json'
    need(identity(members[manifest_name])['sha256'] == PACKET_SHA, 'E27 source manifest differs')
    source_manifest = json.loads(members[manifest_name])
    need(len(source_manifest['files']) == 55, 'Unexpected E27 source count')
    for name, expected in source_manifest['files'].items():
        need(identity(members['e27/app/packet_final/' + name]) == expected,
             'E27 packet source differs: ' + name)
    reports = {}
    by_horizon = {'short320':0, 'long6400':0}
    for name, data in members.items():
        if '/friendster/' not in name or not name.endswith('/report.json'):
            continue
        report = json.loads(data)
        h = report['config']['horizon']
        model = {k:v for k,v in report['model'].items() if k != 'final_state_sha256_descriptive_only'}
        observed = dict(model=model, semantic_input_prefixes=report['semantic_input_prefixes'],
                        excluded_warmup_prefix_audits=report['excluded_warmup_prefix_audits'])
        need(observed == reference['horizons'][h], 'E27 consumer reference differs: ' + name)
        reports[name] = identity(data)
        by_horizon[h] += 1
    need(by_horizon == {'short320':18, 'long6400':9}, 'Incomplete E27 Friendster reference')
    return {'archive':{'bytes':E27_BYTES, 'sha256':E27_SHA},
            'packet_manifest_sha256':PACKET_SHA, 'friendster_reports':reports}


def verify(root, expected_manifest, sources_only=False, allow_partial=False):
    root = root.resolve()
    manifest_data = checked_file(root, 'MANIFEST.json')
    need(identity(manifest_data)['sha256'] == expected_manifest, 'Manifest differs from supplied release receipt')
    manifest = json.loads(manifest_data)
    need(manifest.get('schema') == 1 and manifest.get('experiment') == 'e28', 'Unknown manifest')
    found = set()
    for p in root.rglob('*'):
        need(not p.is_symlink(), 'Symlink in package')
        if p.is_file():
            found.add(p.relative_to(root).as_posix())
    need(found == set(manifest['files']) | {'MANIFEST.json'}, 'Missing or unaccounted package files')
    for name, expected in manifest['files'].items():
        need(identity(checked_file(root,name)) == expected, 'Member checksum differs: ' + name)
    for name, expected in [('runner/run_block.py',RUNNER_SHA), ('runner/FROZEN_PLAN.json',PLAN_SHA)]:
        need(identity(checked_file(root,name))['sha256'] == expected, 'Frozen source differs: ' + name)
    reference = json.loads(checked_file(root,'audit/friendster_reference.json'))
    dependency = e27_reference(checked_file(root,'dependencies/e27_mixed_native_v0.9.0.tgz'), reference)
    saved_dependency = json.loads(checked_file(root,'dependencies/E27_DEPENDENCY.json'))
    need(saved_dependency['verified_content'] == dependency, 'Dependency receipt differs')
    status = json.loads(checked_file(root,'BUILD_STATUS.json'))
    if sources_only:
        return dict(status='PASS_SOURCES_ONLY', collection_status=status['status'])
    need(status['status'] in ('PASS_COMPLETE_24','PASS_PARTIAL_BLOCKS'), 'Experimental records are not packaged')
    blocks = status['blocks']
    need(blocks == sorted(set(blocks)) and set(blocks) <= {1,2,3} and blocks, 'Invalid block set')
    if not allow_partial:
        need(status['status'] == 'PASS_COMPLETE_24' and blocks == [1,2,3], 'Full three-block collection required')
    with tempfile.TemporaryDirectory(prefix='e28-verify-') as tmp:
        out = Path(tmp)/'aggregate.json'
        command = [sys.executable,'-B',str(root/'audit/audit.py'),
                   '--results',str(root/'results'), '--allocations',str(root/'allocations'),
                   '--runner',str(root/'runner'), '--reference-json',str(root/'audit/friendster_reference.json'),
                   '--out',str(out), '--blocks',*[str(b) for b in blocks]]
        subprocess.run(command,check=True,stdout=subprocess.DEVNULL)
        need(out.read_bytes() == checked_file(root,'results/aggregate.json'), 'Recomputed aggregate differs')
        result = json.loads(out.read_bytes())
    need(result['status'] == status['status'], 'Collection status differs')
    need(result['primary_count'] == len(blocks)*8 and result['excluded_qualification_count'] == len(blocks)*4,
         'Application matrix differs')
    projection = json.loads(checked_file(root,'PROJECTION_CHECK.json'))
    need(projection['status'] == 'PASS' and projection['blocks'] == blocks,
         'Missing private/public aggregate comparison receipt')
    need(projection['scientific_aggregate_projection_sha256'] ==
         hashlib.sha256(canonical(scientific_projection(result))).hexdigest(), 'Projection comparison digest differs')
    return dict(status=result['status'],primary=result['primary_count'],
                excluded_qualifications=result['excluded_qualification_count'])


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path(__file__).resolve().parent)
    p.add_argument('--manifest-sha256',required=True,help='Expected SHA-256 from an independent release receipt')
    p.add_argument('--sources-only',action='store_true')
    p.add_argument('--allow-partial',action='store_true')
    a = p.parse_args()
    print(json.dumps(verify(a.root,a.manifest_sha256,a.sources_only,a.allow_partial),sort_keys=True))
