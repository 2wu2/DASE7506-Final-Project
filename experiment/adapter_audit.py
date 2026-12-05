"""Check that saved round-2 adapters actually affect model logits."""
import json
from pathlib import Path
from .io import read_jsonl,write_json
from .prompts import messages


def main():
    import gc
    import torch
    from .model import load
    config=json.loads(Path('configs/strong_prompt.json').read_text())
    case=read_jsonl('data/hard_v1/train.jsonl')[0]
    report={}
    for arm in ['unfiltered_synthetic','verified_synthetic','gold_sft']:
        adapter=f'checkpoints/round2_{arm}_seed7506'
        model,tokenizer=load(config['model_id'],config['revision'],True,adapter)
        inputs=tokenizer.apply_chat_template(messages(case,prompt_version='v2'),
            tokenize=True,add_generation_prompt=True,return_tensors='pt',return_dict=True)
        inputs={k:v.to(model.device) for k,v in inputs.items()}
        with torch.inference_mode():
            adapted=model(**inputs).logits[0,-1].float().cpu()
            with model.disable_adapter():
                base=model(**inputs).logits[0,-1].float().cpu()
        diff=adapted-base
        report[arm]={'adapter':adapter,'active_adapters':model.active_adapters,
            'logits_exactly_equal':bool(torch.equal(adapted,base)),
            'max_abs_logit_difference':float(diff.abs().max()),
            'mean_abs_logit_difference':float(diff.abs().mean()),
            'same_next_token_argmax':bool(adapted.argmax()==base.argmax()),
            'probe_case':case['id'],'note':'Influence diagnostic, not performance evaluation.'}
        write_json('results/round2/adapter_effect_audit.json',report)
        print(json.dumps(report[arm]),flush=True)
        del model,tokenizer,inputs,adapted,base,diff
        gc.collect();torch.cuda.empty_cache()


if __name__=='__main__':main()
