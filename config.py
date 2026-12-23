"""Общие настройки для одной T4."""
MODEL = "Qwen/Qwen3.5-0.8B"
SEED = 42
N = 500
GROUP = 4
BUDGET = N * GROUP
LIMIT = 256
BATCH = 16
SAMPLING = dict(temperature=0.8, top_p=0.95, top_k=0)
BETAS = {"dpo": 0.1, "dpo_ablation": 0.3}
LORA = dict(r=8, lora_alpha=16, lora_dropout=0.0,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
            task_type="CAUSAL_LM")
INSTRUCTION = (
    "Solve the math problem in English. Show concise calculations, one per line. "
    "End with a separate line: #### <number>. Use digits, no units after ####."
)
if not (0 < N <= 1000 and 2 <= GROUP <= 4 and BUDGET % 8 == 0 and 0 < LIMIT <= 256):
    raise ValueError("Check training budget and GRPO batch size")
