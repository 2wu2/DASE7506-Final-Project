"""Package the completed experiment, excluding private credentials and caches."""
import hashlib
import argparse
import json
from pathlib import Path
import zipfile


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--name',default='DASE7506_Completed_Experiments.zip')
    args=parser.parse_args()
    assert Path(args.name).name==args.name and args.name.endswith('.zip')
    root=Path(__file__).resolve().parents[1]
    verification=json.loads((root/'results/cloud_v3_verification.json').read_text())
    assert verification['verified'] and verification['independent_unique_outputs']>0
    if (root/'results/reasoning_v1/status.json').exists():
        assert json.loads((root/'results/reasoning_v1/status.json').read_text())['state']=='completed'
        assert json.loads((root/'results/reasoning_v1/tables/verification.json').read_text())['verified']
    if (root/'results/optimization_v2/status.json').exists():
        previous_state=json.loads((root/'results/optimization_v2/status.json').read_text())['state']
        assert previous_state in {'completed','stopped_protocol_gate'}
        if previous_state=='completed':
            assert json.loads((root/'results/optimization_v2/tables/verification.json').read_text())['verified']
        else:
            assert (root/'results/optimization_v3/status.json').exists()
    if (root/'results/optimization_v3/status.json').exists():
        assert json.loads((root/'results/optimization_v3/status.json').read_text())['state']=='completed'
        assert json.loads((root/'results/optimization_v3/tables/verification.json').read_text())['verified']
    if (root/'results/recovery_stress_v1/status.json').exists():
        assert json.loads((root/'results/recovery_stress_v1/status.json').read_text())['state']=='completed'
        assert json.loads((root/'results/recovery_stress_v1/tables/verification.json').read_text())['verified']
    if (root/'results/intent_sft_v1/status.json').exists():
        assert json.loads((root/'results/intent_sft_v1/status.json').read_text())['state']=='completed'
        assert json.loads((root/'results/intent_sft_v1/tables/verification.json').read_text())['verified']
        diagnostic=root/'results/intent_sft_v1/historical_diagnostic'
        if diagnostic.exists():
            assert json.loads((diagnostic/'status.json').read_text())['state']=='completed'
            assert json.loads((diagnostic/'verified_summary.json').read_text())['verified']
    transfer=root/'results/transfer_audit_v1'
    if transfer.exists():
        assert (transfer/'status.json').exists(),'Transfer audit still incomplete.'
        assert json.loads((transfer/'status.json').read_text())['state']=='completed'
        verified_transfer=json.loads((transfer/'tables/verification.json').read_text())
        assert verified_transfer['verified'] and verified_transfer['fresh_coffee_independently_reexecuted']
    allowed_dirs={'configs','data','experiment','external_benchmarks','licenses',
                  'results','scripts','tests','cloud_assets','checkpoints'}
    formal={'clean_sft_v2_seed7506','round2_gold_sft_seed7506',
            'round2_unfiltered_synthetic_seed7506','round2_verified_synthetic_seed7506',
            'round3_hard_replay_seed7506','intent_ordinary_seed7506','intent_paired_seed7506'}
    files=[]
    for path in sorted(root.rglob('*')):
        if not path.is_file():continue
        rel=path.relative_to(root)
        if len(rel.parts)>1 and rel.parts[0] not in allowed_dirs:continue
        if any(p in {'__pycache__','.pytest_cache','.git'} for p in rel.parts):continue
        if rel.parts[0]=='checkpoints' and (len(rel.parts)!=3 or rel.parts[1] not in formal):continue
        if path.suffix in {'.pyc','.pem','.key'} or path.name.startswith('.env'):continue
        files.append((path,rel.as_posix()))
    manifest={name:hashlib.sha256(path.read_bytes()).hexdigest() for path,name in files}
    destination=root.parent/args.name
    with zipfile.ZipFile(destination,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as archive:
        for path,name in files:archive.write(path,'DASE7506_Experiment/'+name)
        archive.writestr('DASE7506_Experiment/PACKAGE_SHA256.json',json.dumps(manifest,indent=2))
    with zipfile.ZipFile(destination) as archive:
        assert archive.testzip() is None
        for name,expected in manifest.items():
            assert hashlib.sha256(archive.read('DASE7506_Experiment/'+name)).hexdigest()==expected
    sha=hashlib.sha256(destination.read_bytes()).hexdigest()
    destination.with_suffix('.zip.sha256').write_text(sha+'  '+destination.name+'\n')
    print(json.dumps({'archive':str(destination),'files':len(files),'bytes':destination.stat().st_size,'sha256':sha},indent=2))


if __name__=='__main__':main()
