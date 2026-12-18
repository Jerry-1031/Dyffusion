from __future__ import annotations

import argparse
import csv
import hashlib
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from dyffusion.rhythm_data import read_manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate a blinded A/B full-song quality pack.")
    parser.add_argument(
        "--listening-set", type=Path, default=Path("outputs/quality/listening_set.json")
    )
    parser.add_argument(
        "--manifest", type=Path, default=Path("D:/Dyffusion/processed/v2_ms/rhythm_manifest.csv")
    )
    parser.add_argument(
        "--checkpoint-a", type=Path, default=Path("D:/Dyffusion/runs/sparse_decoder_v2/checkpoint_0001000.pt")
    )
    parser.add_argument(
        "--checkpoint-b", type=Path, default=Path("D:/Dyffusion/runs/sparse_decoder_v11_decoder_level_conditioned/checkpoint_0000500.pt")
    )
    parser.add_argument("--label-a", default="v2")
    parser.add_argument("--label-b", default="v11")
    parser.add_argument("--seed", type=int, default=20260717)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs/quality/blind_v11_vs_v2")
    )
    return parser.parse_args()


def assignment(cid: str, seed: int, labels: tuple[str, str]) -> dict[str, str]:
    digest = hashlib.sha256(f"{seed}:{cid}".encode()).digest()
    return {"A": labels[0], "B": labels[1]} if digest[0] % 2 == 0 else {"A": labels[1], "B": labels[0]}


def main() -> int:
    args = parse_args()
    listening = json.loads(args.listening_set.read_text(encoding="utf-8"))
    items = listening["items"][: args.limit or None]
    by_cid = {row["cid"]: row for row in read_manifest(args.manifest)}
    checkpoints = {args.label_a: args.checkpoint_a, args.label_b: args.checkpoint_b}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    private_dir = args.output_dir / "_private"
    private_dir.mkdir(exist_ok=True)
    assignments = {}
    public_rows = []
    jobs = []
    for index, item in enumerate(items, 1):
        cid = item["cid"]
        row = by_cid[cid]
        blind_id = f"Q{index:03d}"
        mapping = assignment(cid, args.seed, (args.label_a, args.label_b))
        assignments[blind_id] = {"cid": cid, **mapping}
        chart_dir = args.output_dir / blind_id
        chart_dir.mkdir(exist_ok=True)
        for candidate in ("A", "B"):
            output_xml = chart_dir / f"{candidate}.xml"
            output_json = private_dir / f"{blind_id}_{candidate}.json"
            if output_xml.exists() and output_json.exists():
                continue
            jobs.append(
                (
                    blind_id,
                    candidate,
                    [
                        str(Path("D:/Dyffusion/venv/Scripts/python.exe")),
                        "scripts/generate_full_song.py",
                        str(checkpoints[mapping[candidate]]),
                        "--split",
                        row["split"],
                        "--cid",
                        cid,
                        "--no-reference",
                        "--count-calibration",
                        "configs/full_song_planner_count_calibration.json",
                        "--count-prior",
                        "configs/full_song_count_prior.json",
                        "--output-json",
                        str(output_json),
                        "--output-xml",
                        str(output_xml),
                    ],
                )
            )
        public_rows.append(
            {
                "blind_id": blind_id,
                "music_title": item["music_title"],
                "evaluation_group": item["evaluation_group"],
                "difficulty": item["difficulty"],
                "difficulty_value": item["difficulty_value"],
                "variable_candidate": item["variable_candidate"],
                "candidate_a": f"{blind_id}/A.xml",
                "candidate_b": f"{blind_id}/B.xml",
            }
        )

    def run(job: tuple[str, str, list[str]]) -> tuple[str, str]:
        blind_id, candidate, command = job
        completed = subprocess.run(command, check=True, capture_output=True, text=True)
        return blind_id, candidate

    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {executor.submit(run, job): job for job in jobs}
        for future in as_completed(futures):
            blind_id, candidate = future.result()
            print(json.dumps({"complete": blind_id, "candidate": candidate}), flush=True)

    with (args.output_dir / "manifest.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=public_rows[0].keys())
        writer.writeheader()
        writer.writerows(public_rows)
    (private_dir / "assignments.json").write_text(
        json.dumps(
            {
                "seed": args.seed,
                "checkpoints": {label: str(path.resolve()) for label, path in checkpoints.items()},
                "assignments": assignments,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"charts": len(items), "generated_jobs": len(jobs)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
