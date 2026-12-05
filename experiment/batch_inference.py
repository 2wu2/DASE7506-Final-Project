"""Batched greedy decoding. Per-case seconds allocate shared batch wall time.

Allocated seconds are for cost aggregation, not individual response latency.
Output tokens exclude padding after the first EOS. Raw batch wall time is kept.
"""
import time


def generate_batch(model,tokenizer,conversations,max_new_tokens=384):
    import torch
    previous=tokenizer.padding_side;tokenizer.padding_side='left'
    try:
        inputs=tokenizer.apply_chat_template(conversations,tokenize=True,add_generation_prompt=True,
            padding=True,return_tensors='pt',return_dict=True)
    finally:tokenizer.padding_side=previous
    inputs={k:v.to(model.device) for k,v in inputs.items()}
    torch.cuda.synchronize();start=time.perf_counter()
    with torch.inference_mode():
        output=model.generate(**inputs,max_new_tokens=max_new_tokens,do_sample=False,
            pad_token_id=tokenizer.pad_token_id,use_cache=True)
    torch.cuda.synchronize();seconds=time.perf_counter()-start
    width=inputs['input_ids'].shape[-1];batch=len(conversations);results=[]
    eos=getattr(model.generation_config,'eos_token_id',None)
    eos_ids=set(eos if isinstance(eos,list) else [eos])|{tokenizer.eos_token_id}
    for i in range(batch):
        ids=output[i,width:].tolist()
        count=next((j+1 for j,token in enumerate(ids) if token in eos_ids),len(ids))
        raw=tokenizer.decode(ids,skip_special_tokens=True)
        results.append((raw,{'seconds':seconds/batch,'batch_wall_seconds':seconds,'batch_size':batch,
            'seconds_definition':'equal share of batch generation wall time, not per-request latency',
            'input_tokens':int(inputs['attention_mask'][i].sum()),'output_tokens':count,
            'allocated_output_slots':len(ids)}))
    return results
