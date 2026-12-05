"""Evaluate one frozen model on the predeclared event-SFT dev/test split."""
import argparse
import hashlib
import json
from pathlib import Path
from .io import read_jsonl,write_json,digest
from . import optimization_v2_run as engine


def main():
    p=argparse.ArgumentParser();p.add_argument('--model-name',required=True);p.add_argument('--adapter')
    p.add_argument('--split',choices=['dev','test'],required=True);a=p.parse_args()
    root=Path('results/intent_sft_v1');folder=root/f'{a.split}_{a.model_name}'
    if folder.exists() and any(folder.iterdir()):raise FileExistsError('Do not overwrite an evaluation.')
    if a.split=='test':assert (root/'selection.json').exists(),'Freeze selection before using test.'
    config=json.loads(Path('configs/strong_prompt.json').read_text())
    rows=read_jsonl(f'data/intent_sft_v1/{a.split}.jsonl')
    manifest=json.loads(Path('data/intent_sft_v1/manifest.json').read_text())
    assert digest(rows)==manifest['sha256'][a.split]
    from .model import load,environment
    from .batch_inference import generate_batch
    import torch
    torch.manual_seed(7506)
    write_json(folder/'run.json',{'model_name':a.model_name,'adapter':a.adapter,'split':a.split,'data_sha256':digest(rows),
        'adapter_sha256':hashlib.sha256((Path(a.adapter)/'adapter_model.safetensors').read_bytes()).hexdigest() if a.adapter else None,
        'config':config,'environment':environment(),'method':'calculator','max_new_tokens':384,'batch_size':8,'max_repairs':1})
    model,tokenizer=load(config['model_id'],config['revision'],config['quantized'],a.adapter)
    engine.ROOT=root
    engine.event_run(model,tokenizer,rows,'calculator',f'{a.split}_{a.model_name}',generate_batch)


if __name__=='__main__':main()
