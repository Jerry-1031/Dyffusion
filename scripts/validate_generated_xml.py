from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "work" / "training_manifest"))

from build_training_dataset import parse_xml  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Validate generated XML with the original cleaning-stage parser."
    )
    parser.add_argument("xml", nargs="+", type=Path)
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    rows = []
    for path in args.xml:
        parsed = parse_xml(path)
        rows.append(
            {
                "path": str(path.resolve()),
                "semantic_events": len(parsed.events),
                "errors": parsed.errors,
                "warnings": parsed.warnings,
            }
        )
    report = {
        "files": len(rows),
        "error_count": sum(len(row["errors"]) for row in rows),
        "warning_count": sum(len(row["warnings"]) for row in rows),
        "ok": all(not row["errors"] for row in rows),
        "results": rows,
    }
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
    print(json.dumps(report, ensure_ascii=False))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
