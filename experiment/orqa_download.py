"""Restore ORQA author files at the checked-in immutable revision and hashes."""
import hashlib
import json
from pathlib import Path
import urllib.request
from .orqa import ROOT


def main():
    manifest=json.loads((ROOT/'source_manifest.json').read_text(encoding='utf-8'))
    for name,record in manifest['files'].items():
        path=ROOT/name
        assert not Path(name).is_absolute() and '..' not in Path(name).parts
        if path.exists():
            assert hashlib.sha256(path.read_bytes()).hexdigest()==record['sha256'],name
            continue
        url='https://raw.githubusercontent.com/nl4opt/ORQA/'+manifest['revision']+'/'+name
        request=urllib.request.Request(url,headers={'User-Agent':'DASE7506-reproducible-research'})
        data=urllib.request.urlopen(request,timeout=60).read()
        assert len(data)==record['bytes'] and hashlib.sha256(data).hexdigest()==record['sha256'],name
        path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(data)
        print('Verified '+name,flush=True)
    print('Pinned ORQA files verified. Evaluation only; no training performed.')


if __name__=='__main__':main()
