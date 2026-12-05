"""Download official Qwen files, verifying pinned Hugging Face LFS hashes.

ModelScope is used only as a transport fallback. Every weight must match the
immutable HF revision's SHA-256. No alternate model or unchecked mirror is used.
"""
import argparse
import concurrent.futures
import hashlib
import json
import shutil
import time
from pathlib import Path
import requests
from .io import write_json


def fetch_file(info, output, model_id, revision, source):
    name=info["rfilename"];path=output/name;path.parent.mkdir(parents=True,exist_ok=True)
    expected_hash=info.get("lfs",{}).get("sha256")
    expected_size=info.get("lfs",{}).get("size") or info.get("size")
    if path.exists():
        if expected_hash and hashlib.file_digest(path.open("rb"),"sha256").hexdigest()==expected_hash:
            return {"name":name,"sha256":expected_hash,"cached":True}
        if not expected_hash and expected_size==path.stat().st_size:
            return {"name":name,"cached":True}
    part=path.with_suffix(path.suffix+".partial")
    # Config/tokenizer files ALWAYS come from the pinned HF revision.
    if expected_hash and source=="modelscope":
        url=f"https://modelscope.cn/models/{model_id}/resolve/master/{name}"
    else:url=f"https://huggingface.co/{model_id}/resolve/{revision}/{name}"
    for attempt in range(6):
        offset=part.stat().st_size if part.exists() else 0
        try:
            # Cache-busting is required because some proxies cache byte ranges.
            transport_url=url+(f"?download=true&offset={offset}&attempt={attempt}" if source=="modelscope" and expected_hash else "?download=true")
            headers={"Range":f"bytes={offset}-"} if offset else {}
            with requests.get(transport_url,headers=headers,stream=True,timeout=(20,90)) as response:
                response.raise_for_status()
                if offset and response.status_code!=206:offset=0
                mode="ab" if offset else "wb"
                logged=offset
                with part.open(mode) as stream:
                    for chunk in response.iter_content(1024*1024):
                        stream.write(chunk);offset+=len(chunk)
                        if offset-logged>=256*1024*1024:
                            print(f"{name}: {offset/1024**3:.2f} GiB",flush=True);logged=offset
            if expected_size is not None and part.stat().st_size!=expected_size:
                raise ValueError(f"Size mismatch for {name}: {part.stat().st_size} != {expected_size}")
            actual_hash=hashlib.file_digest(part.open("rb"),"sha256").hexdigest()
            if expected_hash and actual_hash!=expected_hash:
                raise ValueError(f"SHA-256 mismatch for {name}; refuse to load")
            part.replace(path)
            print(f"Verified {name}",flush=True)
            return {"name":name,"sha256":actual_hash,"bytes":path.stat().st_size,"source":url}
        except (requests.RequestException,OSError,ValueError) as exc:
            print(f"Retry {name} ({attempt+1}/6): {type(exc).__name__}: {exc}",flush=True)
            if "SHA-256 mismatch" in str(exc):raise
            time.sleep(min(2**attempt,10))
    raise RuntimeError(f"Could not download {name}")


def main():
    p=argparse.ArgumentParser();p.add_argument("--config",default="configs/pilot.json")
    p.add_argument("--output",required=True);p.add_argument("--source",choices=["huggingface","modelscope"],default="huggingface")
    p.add_argument("--workers",type=int,default=4)
    p.add_argument("--metadata-file",help="Previously saved official HF metadata for the same immutable revision; useful for offline metadata access.")
    a=p.parse_args()
    cfg=json.loads(Path(a.config).read_text(encoding="utf-8"))
    out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
    from filelock import FileLock
    # Serialize prefetch/bootstrap processes targeting the same model directory.
    with FileLock(str(out/".download.lock")):
        perform_download(a,cfg,out)


def perform_download(a,cfg,out):
    api=f"https://huggingface.co/api/models/{cfg['model_id']}/revision/{cfg['revision']}?blobs=true"
    if a.metadata_file:
        metadata=json.loads(Path(a.metadata_file).read_text(encoding="utf-8"))
    else:
        r=requests.get(api,timeout=45);r.raise_for_status();metadata=r.json()
    if metadata["sha"]!=cfg["revision"]:raise ValueError("Unexpected source revision")
    if metadata.get("id",metadata.get("modelId"))!=cfg["model_id"]:raise ValueError("Unexpected source model")
    files=[x for x in metadata["siblings"] if x["rfilename"] not in {".gitattributes","README.md"}]
    write_json(out/"source_metadata.json",metadata)
    results=[]
    with concurrent.futures.ThreadPoolExecutor(max_workers=a.workers) as executor:
        futures=[executor.submit(fetch_file,x,out,cfg["model_id"],cfg["revision"],a.source) for x in files]
        for future in concurrent.futures.as_completed(futures):results.append(future.result())
    write_json(out/"verified_download.json",{"model_id":cfg["model_id"],"revision":cfg["revision"],"files":results})
    print("All model files verified",flush=True)


if __name__=="__main__":main()
