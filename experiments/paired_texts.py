"""Offline lexical analysis of the paired experiment."""
import csv
from itertools import combinations
import json
from pathlib import Path
import re
import sys
import numpy as np


def terms(text):
    return set(re.findall(r"[a-z]+", text.lower()))


def jaccard(x, y):
    return len(x & y) / len(x | y)


def summarize(root):
    def load(name):
        return json.loads((root / name).read_text())

    old = [[step["opinions"][str(i)] for i in range(6)] for step in load("lightning.json")["steps"]]
    new = [old[0]]
    for t in (1, 2):
        responses = [load(f"step{t}_agent{i}.json") for i in range(6)]
        for response in responses:
            prompt = response["request"]["messages"][0]["content"]
            if not all(text in prompt for text in new[-1]):
                raise ValueError(f"Unexpected previous opinions in step {t}")
        new.append([response["response"] for response in responses])

    with (root / "lexical.csv").open("w", newline="") as fp:
        writer = csv.writer(fp)
        writer.writerow(["model", "step", "mean_pair_jaccard", "verbatim_repeats", "mean_words",
                         "mentions_immediate_feedback"])
        for name, trajectory in (("Super VL", new), ("Lightning", old)):
            for step, texts in enumerate(trajectory):
                pairs = combinations(map(terms, texts), 2)
                repeats = sum(a == b for a, b in zip(texts, trajectory[step-1])) if step else None
                writer.writerow([name, step, np.mean([jaccard(x,y) for x,y in pairs]), repeats,
                                 np.mean([len(s.split()) for s in texts]),
                                 sum("immediate feedback" in s.lower() for s in texts)])


if __name__ == "__main__":
    summarize(Path(sys.argv[1]))
