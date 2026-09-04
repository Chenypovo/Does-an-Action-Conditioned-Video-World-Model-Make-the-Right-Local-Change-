#!/usr/bin/env python3
"""Render the CPU-only Stack A relative-rotation forensic figure."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    payload = json.loads(args.input.read_text(encoding="utf-8"))
    rows = payload["per_frame"]
    frame = np.asarray([row["frame"] for row in rows], dtype=int)
    relative_deg = np.asarray([row["relative_rotation_drift_deg"] for row in rows])
    red_deg = np.degrees([row["red_world_rotation_drift_rad"] for row in rows])
    eef_deg = np.degrees([row["active_eef_world_rotation_drift_rad"] for row in rows])
    impulse = np.asarray([row["red_green_max_impulse_norm"] for row in rows])
    gripper = np.asarray([row["active_gripper_drift"] for row in rows])
    translation_mm = 1000.0 * np.asarray([row["target_eef_translation_drift_m"] for row in rows])

    fig, axes = plt.subplots(2, 1, figsize=(12.5, 8.2), sharex=True, constrained_layout=True)
    top, bottom = axes
    top.axvspan(21, 27, color="#ef4444", alpha=0.13, label="red-green contact (21-27)")
    top.axvspan(32, 140, color="#3b82f6", alpha=0.09, label="terminal hold (32-140)")
    top.axhline(1.0, color="#b91c1c", linestyle="--", linewidth=1.5, label="frozen 1 deg gate")
    top.plot(frame, relative_deg, color="#111827", linewidth=2.2, label="target-active EEF relative")
    top.plot(frame, red_deg, color="#dc2626", linewidth=1.25, alpha=0.9, label="red world rotation")
    top.plot(frame, eef_deg, color="#2563eb", linewidth=1.25, alpha=0.9, label="active EEF world rotation")
    peak = int(np.argmax(relative_deg))
    top.scatter([peak], [relative_deg[peak]], color="#111827", s=35, zorder=5)
    top.annotate(
        f"peak f{peak}: {relative_deg[peak]:.3f} deg",
        xy=(peak, relative_deg[peak]),
        xytext=(peak + 8, relative_deg[peak] - 0.45),
        arrowprops={"arrowstyle": "->", "color": "#374151"},
    )
    top.set_ylabel("rotation drift (degrees)")
    top.set_title("Stack A: contact-triggered relative rotation persists through terminal hold")
    top.grid(alpha=0.2)
    top.legend(loc="upper right", ncol=2, fontsize=8.7)

    bottom.axvspan(21, 27, color="#ef4444", alpha=0.13)
    bottom.axvspan(32, 140, color="#3b82f6", alpha=0.09)
    bottom.plot(frame, impulse, color="#dc2626", linewidth=1.8, label="red-green max impulse")
    bottom.plot(frame, gripper, color="#7c3aed", linewidth=1.4, label="active gripper abs drift")
    bottom.plot(frame, translation_mm, color="#059669", linewidth=1.4, label="target-EEF translation drift (mm)")
    bottom.set_xlabel("local sampled frame")
    bottom.set_ylabel("aligned evidence (native units; translation in mm)")
    bottom.grid(alpha=0.2)
    bottom.legend(loc="upper right", fontsize=8.7)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=180)
    plt.close(fig)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
