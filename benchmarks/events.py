"""Score a reviewed, prompt-specific checklist against clips from motion.py."""

import argparse
import hashlib
import json
from pathlib import Path


def score(flow, reviews):
    """Give one point per observed event. Evidence uses inclusive one-based frames."""
    criteria, evidence = reviews["criteria"], reviews["evidence"]
    if not criteria or any(not str(v).strip() for v in criteria.values()):
        raise ValueError("Describe each observable event")
    rows = []
    for item in flow["files"]:
        sha = item["sha256"]
        spans = evidence.get(sha, {})
        if spans.keys() != criteria.keys():
            raise ValueError(f"Review every event for {item['file']}")
        metrics = flow["by_sha256"][sha]
        frames = (
            1 + len(metrics["speed_px"]["values"]) + int(sha in flow.get("first_post_frames", {}))
        )
        points = 0
        for name, span in spans.items():
            if span is None:
                continue
            if not (
                isinstance(span, list)
                and len(span) == 2
                and all(type(n) is int for n in span)
                and 1 <= span[0] <= span[1] <= frames
            ):
                raise ValueError(f"Invalid frame range for {item['file']} event {name}")
            points += 1
        rows.append({**item, "points": points, "possible": len(criteria), "frames": spans})
    return {"criteria": criteria, "fps": flow["fps"], "runs": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("flow", type=Path, help="Motion report stored beside its MP4s")
    parser.add_argument("reviews", type=Path, help="Criteria and frame evidence by SHA-256")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    flow = json.loads(args.flow.read_text())
    for row in flow["files"]:
        path = args.flow.parent / Path(row["file"]).name
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != row["sha256"]:
                raise ValueError(f"Clip changed since flow measurement: {path}")
    report = score(flow, json.loads(args.reviews.read_text()))
    with args.output.open("x") as stream:
        json.dump(report, stream, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
