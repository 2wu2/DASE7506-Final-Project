"""Completion-only supervised LoRA/QLoRA training. No test data are consumed.

Use --max-steps for compatibility smoke tests only, never report such runs as
final research findings. save_pretrained writes the trained adapter checkpoint.
"""
import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from .io import digest, read_jsonl, write_json
from .prompts import messages


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--config",default="configs/pilot.json")
    p.add_argument("--data",default="data/train.jsonl")
    p.add_argument("--output",required=True)
    p.add_argument("--max-steps",type=int,default=-1)
    p.add_argument("--limit",type=int)
    p.add_argument("--seed",type=int,default=7506)
    p.add_argument("--epochs",type=float,default=2)
    p.add_argument("--max-length",type=int,default=1536)
    p.add_argument("--learning-rate",type=float,default=1e-4)
    p.add_argument("--frozen-io-bf16",action="store_true",help="Keep frozen embedding/output matrices in BF16 to reduce memory; norms stay FP32.")
    p.add_argument("--warmup-ratio",type=float,default=0.0)
    p.add_argument("--checkpoint-steps",type=int,default=0)
    p.add_argument("--interface",choices=["patch","event"],default="patch")
    p.add_argument("--micro-batch-size",type=int,default=1)
    p.add_argument("--gradient-accumulation",type=int,default=8)
    args=p.parse_args()
    import torch
    from torch.utils.data import Dataset
    from transformers import Trainer,TrainingArguments,TrainerCallback,set_seed
    from peft import LoraConfig,get_peft_model,prepare_model_for_kbit_training
    from .model import load,environment
    config=json.loads(Path(args.config).read_text(encoding="utf-8"))
    rows=read_jsonl(args.data)
    if args.limit:rows=rows[:args.limit]
    for row in rows:
        if not row["family_id"].startswith("train-"):
            raise ValueError("Training input must contain only train families.")
        if args.interface=='event':
            from .event_tool import compile_events
            from .evaluation import normalized
            patch,_=compile_events(row['initial'],row['training_target'])
            if normalized(patch)!=normalized(row['reference']):
                raise ValueError('Event training target disagrees with verified reference.')
    out=Path(args.output)
    if out.exists() and any(out.iterdir()):raise FileExistsError("Use a fresh checkpoint directory.")
    set_seed(args.seed)
    model,tokenizer=load(config["model_id"],config["revision"],config["quantized"])
    if config["quantized"]:
        model=prepare_model_for_kbit_training(model,use_gradient_checkpointing=True)
    else:model.gradient_checkpointing_enable()
    io_precision=[]
    if args.frozen_io_bf16:
        for name,module in [("input_embeddings",model.get_input_embeddings()),("output_embeddings",model.get_output_embeddings())]:
            if module is None:continue
            if any(p.requires_grad for p in module.parameters()):
                raise ValueError("BF16 memory optimization applies only to frozen IO modules.")
            module.to(dtype=torch.bfloat16)
            io_precision.append({"module":name,"parameters":sum(p.numel() for p in module.parameters()),"dtype":"bfloat16"})
    model=get_peft_model(model,LoraConfig(r=8,lora_alpha=16,lora_dropout=0.05,
        target_modules=["q_proj","v_proj"],task_type="CAUSAL_LM"))
    model.config.use_cache=False
    features=[]
    for row in rows:
        target=row.get("training_target",row["reference"])
        answer=json.dumps(target,separators=(",",":"))
        if args.interface=='event':
            from .event_tool import conversation
            context=conversation(row,'calculator')
        else:context=messages(row,prompt_version=config.get("prompt_version","v1"))
        prompt=tokenizer.apply_chat_template(context,tokenize=False,add_generation_prompt=True)
        full=prompt+answer+tokenizer.eos_token
        ids=tokenizer(full,add_special_tokens=False)["input_ids"]
        prefix=tokenizer(prompt,add_special_tokens=False)["input_ids"]
        if args.interface=='event':
            # Generation starts after an already-tokenized prompt. Tokenize the
            # continuation separately so BPE boundary merges cannot mask labels.
            ids=prefix+tokenizer(answer+tokenizer.eos_token,add_special_tokens=False)['input_ids']
        if len(ids)>args.max_length:
            raise ValueError(f"{row['id']} length={len(ids)} exceeds --max-length; do not silently truncate labels.")
        features.append({"input_ids":ids,"attention_mask":[1]*len(ids),"labels":[-100]*len(prefix)+ids[len(prefix):]})
    class Examples(Dataset):
        def __len__(self):return len(features)
        def __getitem__(self,i):return features[i]
    def collate(batch):
        length=max(len(x["input_ids"]) for x in batch)
        return {k:torch.tensor([x[k]+[(-100 if k=="labels" else tokenizer.pad_token_id if k=="input_ids" else 0)]*(length-len(x[k])) for x in batch]) for k in ["input_ids","attention_mask","labels"]}
    settings=TrainingArguments(output_dir=str(out),per_device_train_batch_size=args.micro_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation,learning_rate=args.learning_rate,
        num_train_epochs=args.epochs,max_steps=args.max_steps,logging_steps=1,
        save_strategy="steps" if args.checkpoint_steps else "no",save_steps=max(1,args.checkpoint_steps),
        save_total_limit=2,warmup_ratio=args.warmup_ratio,report_to="none",bf16=True,fp16=False,
        gradient_checkpointing=True,optim="adamw_torch",seed=args.seed,
        dataloader_num_workers=0,remove_unused_columns=False)
    class Progress(TrainerCallback):
        def record(self,state,phase,logs=None):
            write_json(out/"training_progress.json",{
                "phase":phase,"step":state.global_step,"total_steps":state.max_steps,
                "epoch":state.epoch,"last_metrics":logs or {},
                "updated_utc":datetime.now(timezone.utc).isoformat()})
        def on_train_begin(self,args,state,control,**kwargs):self.record(state,"training")
        def on_log(self,args,state,control,logs=None,**kwargs):self.record(state,"training",logs)
        def on_train_end(self,args,state,control,**kwargs):self.record(state,"training_finished_checkpoint_pending")
    trainer=Trainer(model=model,args=settings,train_dataset=Examples(),data_collator=collate,callbacks=[Progress()])
    result=trainer.train()
    model.save_pretrained(out);tokenizer.save_pretrained(out)
    write_json(out/"training_manifest.json",{
        "purpose":"compatibility_smoke_test" if args.max_steps>0 else "research_training",
        "data_sha256":digest(rows),"n":len(rows),"base_model":config,
        "arguments":vars(args),"frozen_io_precision":io_precision,"environment":environment(),"metrics":result.metrics,
        "max_input_tokens":max(len(x["input_ids"]) for x in features),
        "total_training_tokens":sum(len(x['input_ids']) for x in features),
        "peak_gpu_memory_bytes":torch.cuda.max_memory_allocated()})
    write_json(out/"training_progress.json",{"phase":"checkpoint_saved", "step":trainer.state.global_step,
        "total_steps":trainer.state.max_steps,"updated_utc":datetime.now(timezone.utc).isoformat()})
    print(json.dumps(result.metrics),flush=True)


if __name__=="__main__": main()
