import json
import platform
import time
import os
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig


def load(model_id, revision, quantized=True, adapter=None):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available. Use a CUDA-enabled PyTorch build and GPU.")
    local_path=os.environ.get("EXPERIMENT_MODEL_PATH")
    source=model_id
    if local_path:
        manifest=json.loads((Path(local_path)/"verified_download.json").read_text(encoding="utf-8"))
        if manifest["model_id"]!=model_id or manifest["revision"]!=revision:
            raise ValueError("Local model manifest does not match the pinned config.")
        source=local_path
    tokenizer = AutoTokenizer.from_pretrained(source, revision=revision,local_files_only=bool(local_path))
    tokenizer.pad_token = tokenizer.eos_token
    options = dict(revision=revision, device_map={"":0}, dtype=torch.bfloat16,
                   attn_implementation="sdpa")
    if quantized:
        options["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16)
    model = AutoModelForCausalLM.from_pretrained(source,local_files_only=bool(local_path), **options)
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter)
    model.eval()
    return model,tokenizer


def generate(model, tokenizer, messages, max_new_tokens=384):
    inputs = tokenizer.apply_chat_template(messages, tokenize=True,
        add_generation_prompt=True, return_tensors="pt", return_dict=True)
    inputs = {k:v.to(model.device) for k,v in inputs.items()}
    start=time.perf_counter()
    with torch.inference_mode():
        output=model.generate(**inputs, max_new_tokens=max_new_tokens,
            do_sample=False, pad_token_id=tokenizer.pad_token_id, use_cache=True)
    torch.cuda.synchronize()
    generated=output[0,inputs["input_ids"].shape[-1]:]
    return tokenizer.decode(generated,skip_special_tokens=True),{
        "seconds":time.perf_counter()-start,
        "input_tokens":inputs["input_ids"].shape[-1], "output_tokens":len(generated)}


def environment():
    import importlib.metadata
    packages={}
    for name in ["torch","transformers","peft","bitsandbytes","accelerate","scipy","numpy"]:
        try: packages[name]=importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError: pass
    return {"python":platform.python_version(),"platform":platform.platform(),
            "packages":packages,"cuda":torch.version.cuda,
            "gpu":torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "memory_bytes":torch.cuda.get_device_properties(0).total_memory if torch.cuda.is_available() else None}
