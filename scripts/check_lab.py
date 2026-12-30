#!/usr/bin/env python3
"""Validate the lab registry and referenced research report files."""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

def validate(root):
    state = json.loads((root / "LAB_STATE.json").read_text(encoding="utf-8"))
    assert state.get("schema_version") == 1, "unsupported schema_version"
    assert state.get("lab_status") in {"initialized", "active", "paused"}, "invalid lab_status"
    assert isinstance(state.get("next_action"), str) and state["next_action"].strip(), "missing next_action"
    experiments = state.get("experiments")
    assert isinstance(experiments, list), "experiments must be a list"
    seen = set()
    for entry in experiments:
        ident = entry.get("id", "")
        assert re.fullmatch(r"[0-9]{8}-[a-z0-9]+(?:-[a-z0-9]+)*", ident), f"invalid ID: {ident}"
        assert ident not in seen, f"duplicate ID: {ident}"
        seen.add(ident)
        assert entry.get("status") in {"planned", "in_progress", "completed", "failed", "blocked"}, f"{ident}: invalid status"
        expected = f"experiments/{ident}/report.md"
        assert entry.get("report") == expected, f"{ident}: report path mismatch"
        path = root / expected
        assert path.is_file() and path.resolve().is_relative_to(root.resolve()), f"{ident}: missing or unsafe report"
        assert path.read_text(encoding="utf-8").strip(), f"{ident}: empty report"
        assert isinstance(entry.get("next_action"), str), f"{ident}: missing next_action"
    return len(experiments)

if __name__ == "__main__":
    try:
        print(f"Lab registry validated: {validate(ROOT)} experiments")
    except (ValueError, OSError, KeyError, AssertionError, TypeError) as exc:
        print(f"Validation failed: {exc}", file=sys.stderr)
        sys.exit(1)
