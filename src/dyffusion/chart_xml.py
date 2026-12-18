from __future__ import annotations

import math
from pathlib import Path
from typing import Any
from xml.etree import ElementTree as ET


SIDE_CONTAINER = {"front": "m_notes", "left": "m_notesLeft", "right": "m_notesRight"}
SIDE_ORDER = {"front": 0, "left": 1, "right": 2}
TYPE_XML = {"tap": "NORMAL", "hold": "HOLD", "chain": "CHAIN"}
TYPE_ORDER = {"tap": 0, "hold": 1, "chain": 2}
REGION_ALLOWED_TYPES = {
    "PAD": {"tap", "hold"},
    "MIXER": {"chain"},
    "MULTI": {"tap", "hold", "chain"},
}


def _number(value: float | int) -> str:
    numeric = float(value)
    if not math.isfinite(numeric):
        raise ValueError(f"XML numeric value must be finite, got {value!r}")
    text = f"{numeric:.12f}".rstrip("0").rstrip(".")
    return "0" if text in {"", "-0"} else text


def _event_time(event: dict[str, Any], context: dict[str, Any]) -> float:
    if "source_time_raw" in event:
        return float(event["source_time_raw"])
    if "time_raw" in event:
        return float(event["time_raw"])
    if "time_ms" in event:
        bpm = float(context.get("base_bpm", context.get("bpm")))
        return float(event["time_ms"]) / 1000.0 * bpm / 240.0 + float(
            context["time_offset"]
        )
    return (float(event["tick_48"]) + float(event.get("tick_residual_48", 0.0))) / 192.0


def _hold_duration(event: dict[str, Any], context: dict[str, Any]) -> float:
    if "source_duration_raw" in event:
        return float(event["source_duration_raw"])
    if "duration_raw" in event:
        return float(event["duration_raw"])
    if "duration_ms" in event:
        bpm = float(context.get("base_bpm", context.get("bpm")))
        return float(event["duration_ms"]) / 1000.0 * bpm / 240.0
    return (
        float(event["duration_ticks_48"]) + float(event.get("duration_residual_48", 0.0))
    ) / 192.0


def _add_text(parent: ET.Element, tag: str, value: str | float | int) -> ET.Element:
    child = ET.SubElement(parent, tag)
    child.text = _number(value) if isinstance(value, (float, int)) else value
    return child


def _add_asset(
    parent: ET.Element,
    note_id: int,
    note_type: str,
    time: float,
    position: float,
    width: float,
    sub_id: int = -1,
) -> None:
    asset = ET.SubElement(parent, "CMapNoteAsset")
    _add_text(asset, "m_id", note_id)
    _add_text(asset, "m_type", note_type)
    _add_text(asset, "m_time", time)
    _add_text(asset, "m_position", position)
    _add_text(asset, "m_width", width)
    _add_text(asset, "m_subId", sub_id)
    _add_text(asset, "status", "Perfect")


def build_chart_tree(payload: dict[str, Any]) -> ET.ElementTree:
    context = payload["chart_context"]
    left_region = str(context["left_region"]).upper()
    right_region = str(context["right_region"]).upper()
    if left_region not in REGION_ALLOWED_TYPES or right_region not in REGION_ALLOWED_TYPES:
        raise ValueError(f"Unknown side Region: left={left_region!r}, right={right_region!r}")

    root = ET.Element(
        "CMap",
        {
            "xmlns:xsd": "http://www.w3.org/2001/XMLSchema",
            "xmlns:xsi": "http://www.w3.org/2001/XMLSchema-instance",
        },
    )
    _add_text(root, "m_path", str(context.get("map_path", "")))
    _add_text(root, "m_barPerMin", float(context["bar_per_min"]))
    _add_text(root, "m_timeOffset", float(context["time_offset"]))
    _add_text(root, "m_leftRegion", left_region)
    _add_text(root, "m_rightRegion", right_region)
    _add_text(root, "m_mapID", str(context.get("map_id", "")))

    events_by_side = {side: [] for side in SIDE_CONTAINER}
    for event in payload["events"]:
        side = event["side"]
        event_type = event["type"]
        if side not in events_by_side or event_type not in TYPE_XML:
            raise ValueError(f"Unknown event side/type: {side!r}/{event_type!r}")
        if side in {"left", "right"}:
            region = left_region if side == "left" else right_region
            if event_type not in REGION_ALLOWED_TYPES[region]:
                raise ValueError(f"{side} Region {region} disallows {event_type}")
        events_by_side[side].append(event)

    for side, container_tag in SIDE_CONTAINER.items():
        outer = ET.SubElement(root, container_tag)
        notes = ET.SubElement(outer, "m_notes")
        ordered = sorted(
            events_by_side[side],
            key=lambda event: (
                _event_time(event, context),
                float(event["position"]),
                TYPE_ORDER[event["type"]],
                float(event["width"]),
                _hold_duration(event, context) if event["type"] == "hold" else -1.0,
            ),
        )
        note_id = 0
        for event in ordered:
            event_type = event["type"]
            time = _event_time(event, context)
            position = float(event["position"])
            width = float(event["width"])
            if event_type == "hold":
                duration = _hold_duration(event, context)
                if duration < 0:
                    raise ValueError(f"Hold duration must be non-negative, got {duration}")
                _add_asset(notes, note_id, "HOLD", time, position, width, note_id + 1)
                _add_asset(notes, note_id + 1, "SUB", time + duration, position, width)
                note_id += 2
            else:
                _add_asset(notes, note_id, TYPE_XML[event_type], time, position, width)
                note_id += 1
    ET.indent(root, space="  ")
    return ET.ElementTree(root)


def write_chart_xml(payload: dict[str, Any], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    build_chart_tree(payload).write(output_path, encoding="utf-8", xml_declaration=True)
