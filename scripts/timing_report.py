"""Validate a matched simulator run and summarize synchronized cycle counts."""
import json
from pathlib import Path
import re
import sys


def summarize(directory):
    runs = {}
    classes = set()
    for name in ("inference", "gemmx", "ig_n16", "shap_n16"):
        log = (Path(directory) / f"resnet8_{name}_s1.log").read_text()
        cycles = re.findall(r"\[E2E\] ([1-9]\d*) cycles", log)
        predictions = re.findall(r"check class OK \(got (\d) expected (\d)\)", log)
        checks = ["attr"] if "n16" in name else ["logits", "add3"]
        if name == "gemmx":
            checks.append("cam")
        if ("FAIL" in log or len(cycles) != 1 or len(predictions) != 1
                or predictions[0][0] != predictions[0][1]
                or any(not re.search(rf"check {item}\s+OK \(0/[1-9]\d* bytes differ\)", log)
                       for item in checks)):
            raise ValueError(f"Missing, duplicate or failed checks for {name}")
        classes.add(predictions[0][0])
        count = int(cycles[0])
        ratio = count / runs["inference"]["cycles"] if runs else 1.0
        runs[name] = dict(cycles=count, total_ratio=ratio, overhead_pct=100 * (ratio - 1))
    if len(classes) != 1:
        raise ValueError("Runs explained different classes")
    return dict(sample=1, predicted=int(classes.pop()), runs=runs)


if __name__ == "__main__":
    print(json.dumps(summarize(sys.argv[1]), indent=2))
