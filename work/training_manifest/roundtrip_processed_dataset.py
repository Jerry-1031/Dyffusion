from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

from build_training_dataset import parse_xml
from dyffusion.chart_xml import write_chart_xml
from dyffusion.rhythm_data import read_events


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Serialize and reparse every canonical event chart.")
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path(r"D:\Dyffusion\processed\v1\train_manifest.csv"),
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path(r"D:\Dyffusion\processed\v1\roundtrip_xml"),
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=Path(r"D:\Dyffusion\processed\v1\roundtrip_report.json"),
    )
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--cid", action="append", default=[])
    return parser.parse_args()


def event_key(event: dict[str, object]) -> tuple[object, ...]:
    def comparable(value: object) -> float:
        return round(float(value), 9)

    return (
        event["side"],
        event["type"],
        comparable(event["time_raw"]),
        comparable(event["position"]),
        comparable(event["width"]),
        comparable(event.get("duration_raw", -1.0)),
    )


def events_match(expected: list[dict[str, object]], actual: list[dict[str, object]]) -> bool:
    if len(expected) != len(actual):
        return False
    expected_keys = sorted(event_key(event) for event in expected)
    actual_keys = sorted(event_key(event) for event in actual)
    for left, right in zip(expected_keys, actual_keys):
        if left[:2] != right[:2]:
            return False
        if any(not math.isclose(a, b, abs_tol=1e-9) for a, b in zip(left[2:], right[2:])):
            return False
    return True


def first_event_mismatch(
    expected: list[dict[str, object]], actual: list[dict[str, object]]
) -> dict[str, object] | None:
    expected_keys = sorted(event_key(event) for event in expected)
    actual_keys = sorted(event_key(event) for event in actual)
    for index, (left, right) in enumerate(zip(expected_keys, actual_keys)):
        if left[:2] != right[:2] or any(
            not math.isclose(a, b, abs_tol=1e-9) for a, b in zip(left[2:], right[2:])
        ):
            return {"index": index, "expected": left, "actual": right}
    if len(expected_keys) != len(actual_keys):
        return {"expected_count": len(expected_keys), "actual_count": len(actual_keys)}
    return None


def main() -> int:
    args = parse_args()
    with args.manifest.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if args.cid:
        selected = set(args.cid)
        rows = [row for row in rows if row["cid"] in selected]
    if args.limit:
        rows = rows[: args.limit]
    failures = []
    for index, row in enumerate(rows, start=1):
        payload = read_events(Path(row["events_path"]))
        output_path = args.output_root / row["cid"][:2] / f"{row['cid']}.xml"
        try:
            write_chart_xml(payload, output_path)
            parsed = parse_xml(output_path)
            context = payload["chart_context"]
            context_ok = (
                parsed.context.get("left_region") == context["left_region"]
                and parsed.context.get("right_region") == context["right_region"]
                and math.isclose(parsed.context.get("bar_per_min"), context["bar_per_min"], abs_tol=1e-9)
                and math.isclose(parsed.context.get("time_offset"), context["time_offset"], abs_tol=1e-9)
            )
            if parsed.errors or not context_ok or not events_match(payload["events"], parsed.events):
                failures.append(
                    {
                        "cid": row["cid"],
                        "output_path": str(output_path),
                        "parser_errors": parsed.errors,
                        "context_ok": context_ok,
                        "expected_events": len(payload["events"]),
                        "actual_events": len(parsed.events),
                        "first_event_mismatch": first_event_mismatch(payload["events"], parsed.events),
                    }
                )
        except Exception as error:
            failures.append({"cid": row["cid"], "output_path": str(output_path), "error": repr(error)})
        if index % 250 == 0:
            print(json.dumps({"processed": index, "failures": len(failures)}), flush=True)
    report = {
        "manifest": str(args.manifest.resolve()),
        "output_root": str(args.output_root.resolve()),
        "charts": len(rows),
        "failures": failures,
        "ok": not failures,
    }
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"charts": len(rows), "failure_count": len(failures), "ok": not failures}))
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
