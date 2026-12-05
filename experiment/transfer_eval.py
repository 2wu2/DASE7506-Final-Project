"""One frozen event model on fresh canonical/rewritten supply notices."""
import argparse
import hashlib
import json
from pathlib import Path
from .io import read_jsonl,write_json,digest
from . import optimization_v2_run as engine


def main():
    p=argparse.ArgumentParser();p.add_argument('--model-name',required=True);p.add_argument('--adapter');a=p.parse_args()
    from .model import load,environment
    from .batch_inference import generate_batch
    import torch
    config=json.loads(Path('configs/strong_prompt.json').read_text());torch.manual_seed(7506)
    root=Path('results/transfer_audit_v1');engine.ROOT=root
    model,tokenizer=load(config['model_id'],config['revision'],config['quantized'],a.adapter)
    for style in ['canonical','paraphrase']:
        name=f'wording_{a.model_name}_{style}';folder=root/name
        if folder.exists() and any(folder.iterdir()):raise FileExistsError('Preserve previous transfer run.')
        cases=read_jsonl(f'data/transfer_wording_v1/{style}.jsonl')
        write_json(folder/'run.json',{'model_name':a.model_name,'adapter':a.adapter,'style':style,'n':len(cases),'data_sha256':digest(cases),
            'adapter_sha256':hashlib.sha256((Path(a.adapter)/'adapter_model.safetensors').read_bytes()).hexdigest() if a.adapter else None,
            'config':config,'environment':environment(),'method':'calculator','batch_size':8,'max_new_tokens':384,'max_repairs':1})
        engine.event_run(model,tokenizer,cases,'calculator',name,generate_batch)


if __name__=='__main__':main()
