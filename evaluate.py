"""Aggregate completed runs and prepare examples for manual error analysis."""
import csv
import json
from pathlib import Path

import config as cfg
from common import read, save
from score import compare, extract_answer, score


def stats(name):
    return json.loads(Path(f"runs/{name}.json").read_text(encoding="utf-8"))


def checked(path, refs):
    rows = read(path)
    if {r["id"] for r in rows} != {r["id"] for r in refs}:
        raise ValueError(f"Wrong IDs in {path}")
    for r in rows:
        if not isinstance(r["text"], str) or r["answer"] != extract_answer(r["text"]):
            raise ValueError(f"Invalid prediction {r['id']}")
    return rows


def plot():
    import matplotlib.pyplot as plt

    values = stats("rewards")
    if len(values) * 8 != cfg.BUDGET:
        raise ValueError("Incomplete reward log")
    smooth = [sum(values[max(0, i-19):i+1]) / min(i+1, 20) for i in range(len(values))]
    fig, ax = plt.subplots(figsize=(9, 4))
    x = range(1, len(values) + 1)
    ax.plot(x, values, alpha=.35, label="8 completions")
    ax.plot(x, smooth, label="Trailing mean (20 steps)")
    ax.set(xlabel="GRPO optimizer step", ylabel="Mean binary reward", ylim=(-.03, 1.03))
    ax.legend()
    fig.tight_layout()
    fig.savefig("reward_curve.png", dpi=160)
    plt.close(fig)


def main():
    dev = read("data/dev.jsonl")
    test = read("data/test_inputs.jsonl")
    runs, diagnostics, review = [], {}, []
    collection = stats("collection")
    if collection["generations"] != cfg.BUDGET:
        raise ValueError("Unexpected DPO collection budget")
    for name in ("base", *cfg.BETAS, "grpo"):
        preds = checked(f"runs/dev_answers_{name}.jsonl", dev)
        result = score(preds, dev)
        if name == "base":
            base = result
            run = dict(generations=0, train_minutes=0)
        else:
            run = stats(name)
            if run["generations"] != cfg.BUDGET:
                raise ValueError(name)
        runs.append(dict(name=name, method=name.split("_")[0], generations=run["generations"],
                         train_minutes=run["train_minutes"], dev_accuracy=result["accuracy"],
                         mean_answer_tokens=stats("dev_" + name)["mean_answer_tokens"]))
        bare = [r["id"] for r in preds if r["answer"] is not None
                and not r["text"].partition("####")[0].strip()]
        repeated = [r["id"] for r in preds if r["text"].count("####") > 1]
        info = dict(**compare(result, base), dev_format=result["answer_share"],
                    bare=bare, bare_correct=sum(result["correct"][i] for i in bare),
                    repeated=repeated, resources=run)
        path = Path(f"test_answers_{name}.jsonl")
        if name in ("base", "dpo", "grpo") and path.exists():
            answers = checked(path, test)
            info["test_format"] = sum(r["answer"] is not None for r in answers) / len(test)
            if name != "base" and info["test_format"] < .95:
                print("WARNING: below 95% format coverage", name)
        diagnostics[name] = info
        by_id = {r["id"]: r["text"] for r in preds}
        errors = [r for r in dev if not result["correct"][r["id"]]]
        # Include both numerical mistakes and missing markers when available.
        errors.sort(key=lambda r: extract_answer(by_id[r["id"]]) is None)
        for r in errors[:4] + errors[4:][-1:]:
            review.append(dict(model=name, **r, prediction=by_id[r["id"]]))
        print(runs[-1], "p =", info["p_value"])
    with open("experiments.csv", "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=runs[0])
        writer.writeheader()
        writer.writerows(runs)
    save("runs/diagnostics.json", json.dumps(diagnostics, indent=2))
    save("runs/review.json", json.dumps(review, ensure_ascii=False, indent=2))
    plot()


if __name__ == "__main__":
    main()
