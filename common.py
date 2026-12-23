import json
import random
from pathlib import Path

import config as cfg


def read(path):
    with open(path, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    if not rows or len({r["id"] for r in rows}) != len(rows):
        raise ValueError(f"Empty or duplicate IDs in {path}")
    return rows


def save(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(data, encoding="utf-8")
    tmp.replace(path)


def write_rows(path, rows):
    save(path, "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))


def train_rows():
    return random.Random(cfg.SEED).sample(read("data/train.jsonl"), cfg.N)


def prompt(tokenizer, row):
    messages = [{"role": "user", "content": cfg.INSTRUCTION + "\n\n" + row["question"]}]
    return tokenizer.apply_chat_template(messages, tokenize=False,
                                         add_generation_prompt=True, enable_thinking=False)


def load(adapter="none"):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

    if torch.cuda.device_count() != 1:
        raise RuntimeError("Select exactly one GPU with CUDA_VISIBLE_DEVICES")
    set_seed(cfg.SEED)
    tok = AutoTokenizer.from_pretrained(cfg.MODEL, padding_side="left")
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(cfg.MODEL, dtype=torch.float32).cuda()
    if adapter != "none":
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter)
    return model, tok


def generate(model, tok, rows, copies=1):
    """Yield groups of (decoded text, generated length excluding EOS and padding)."""
    import torch

    model.eval()
    sampling = cfg.SAMPLING if copies > 1 else {}
    stride = max(1, cfg.BATCH // copies)
    for start in range(0, len(rows), stride):
        batch = rows[start:start + stride]
        inputs = tok([prompt(tok, r) for r in batch], padding=True,
                     add_special_tokens=False, return_tensors="pt").to("cuda")
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
            ids = model.generate(**inputs, max_new_tokens=cfg.LIMIT, do_sample=copies > 1,
                                 num_beams=1, num_return_sequences=copies,
                                 pad_token_id=tok.pad_token_id, **sampling)
        ids = ids[:, inputs.input_ids.shape[1]:].tolist()
        texts = tok.batch_decode(ids, skip_special_tokens=True)
        special = set(tok.all_special_ids)
        for i, row in enumerate(batch):
            group = range(i * copies, (i + 1) * copies)
            yield row, [(texts[j], sum(t not in special for t in ids[j])) for j in group]
        print(f"{start + len(batch)}/{len(rows)}", flush=True)
