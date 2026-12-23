"""Greedy inference with the same template for all three models."""
import argparse
import json
from time import perf_counter

from common import generate, load, read, save, write_rows
from score import extract_answer


def main():
    parser = argparse.ArgumentParser()
    for arg in ("adapter", "input", "output"):
        parser.add_argument("--" + arg, required=True)
    parser.add_argument("--stats")
    args = parser.parse_args()
    rows = read(args.input)
    model, tok = load(args.adapter)
    start = perf_counter()
    answers, lengths = [], []
    for row, [(text, length)] in generate(model, tok, rows):
        answers.append(dict(id=row["id"], text=text, answer=extract_answer(text)))
        lengths.append(length)
    write_rows(args.output, answers)
    if args.stats:
        save(args.stats, json.dumps(dict(mean_answer_tokens=sum(lengths) / len(rows),
                                         seconds=perf_counter() - start)))


if __name__ == "__main__":
    main()
