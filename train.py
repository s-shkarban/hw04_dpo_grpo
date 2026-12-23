"""Run one experiment per process to release GPU memory between methods."""
import argparse
import json
from time import perf_counter

import config as cfg
from collect_pairs import pair
from common import load, prompt, read, save, train_rows
from score import is_correct


def reward(completions, answer, **kwargs):
    # Plain string prompts produce plain string completions in TRL.
    return [float(is_correct(text, ref)) for text, ref in zip(completions, answer, strict=True)]


def verified_pairs(tok, rows):
    samples = read("runs/samples.jsonl")
    expected = []
    for row, sample in zip(rows, samples, strict=True):
        if row["id"] != sample["id"] or len(sample["texts"]) != cfg.GROUP:
            raise ValueError("Rebuild samples with the current config")
        result = pair(sample["texts"], row["answer"])
        if result:
            expected.append(dict(id=row["id"], prompt=prompt(tok, row), **result))
    if expected != read("runs/pairs.jsonl"):
        raise ValueError("Pairs differ from training samples")
    return [{k: p[k] for k in ("prompt", "chosen", "rejected")} for p in expected]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("name", choices=[*cfg.BETAS, "grpo"])
    name = parser.parse_args().name
    import torch
    from datasets import Dataset
    from peft import LoraConfig
    from trl import DPOConfig, DPOTrainer, GRPOConfig, GRPOTrainer

    model, tok = load()
    rows = train_rows()
    options = dict(output_dir=f"runs/{name}", seed=cfg.SEED, data_seed=cfg.SEED,
                   fp16=True, bf16=False, gradient_checkpointing=True,
                   gradient_checkpointing_kwargs={"use_reentrant": False},
                   logging_steps=1, save_strategy="no", report_to="none",
                   per_device_train_batch_size=1, num_train_epochs=1)
    common = dict(model=model, processing_class=tok, peft_config=LoraConfig(**cfg.LORA))
    observed = []

    if name == "grpo":
        def math_reward(completions, answer, **kwargs):
            values = reward(completions, answer)
            observed.extend(values)
            return values

        data = [dict(prompt=prompt(tok, r), answer=r["answer"]) for r in rows]
        args = GRPOConfig(**options, learning_rate=5e-6, gradient_accumulation_steps=8,
                          max_steps=cfg.BUDGET // 8, num_generations=cfg.GROUP,
                          max_completion_length=cfg.LIMIT, beta=0.0, **cfg.SAMPLING)
        trainer = GRPOTrainer(**common, args=args, train_dataset=Dataset.from_list(data),
                              reward_funcs=math_reward)
    else:
        data = verified_pairs(tok, rows)
        args = DPOConfig(**options, learning_rate=1e-5, gradient_accumulation_steps=4,
                         beta=cfg.BETAS[name], max_length=None)
        trainer = DPOTrainer(**common, args=args, train_dataset=Dataset.from_list(data))

    torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    trainer.train()
    torch.cuda.synchronize()
    minutes = (perf_counter() - start) / 60
    trainer.save_model(f"adapters/{name}")
    if name == "grpo":
        if len(observed) != cfg.BUDGET or trainer.state.global_step * 8 != len(observed):
            raise RuntimeError(f"Unexpected GRPO generation count: {len(observed)}")
        curve = [sum(observed[i:i+8]) / 8 for i in range(0, len(observed), 8)]
        save("runs/rewards.json", json.dumps(curve))
    stats = dict(train_minutes=minutes, gpu=torch.cuda.get_device_name(),
                 peak_gib=torch.cuda.max_memory_allocated() / 2**30,
                 generations=len(observed) if observed else cfg.BUDGET,
                 steps=trainer.state.global_step, beta=args.beta, torch=torch.__version__)
    save(f"runs/{name}.json", json.dumps(stats))
    print(stats)


if __name__ == "__main__":
    main()
