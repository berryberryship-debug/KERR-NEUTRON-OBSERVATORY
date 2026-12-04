
#!/usr/bin/env python3
"""
KERR NEUTRON OBSERVATORY
Script 07 — Optical visibility and last recoverable signal.

Purpose
-------
Aggregate previously computed photon-transfer events and determine,
for each exterior receiver, the last detectable signal emitted by
probe B before its independently established horizon-crossing event.

This script does NOT:
- integrate photon trajectories;
- calculate redshift;
- derive probe B's proper time;
- establish the physical detector threshold;
- infer escape from a coordinate-radius threshold.

All physical inputs must come from upstream calculations.

Input
-----
JSON file, default:
    config/optical_detection_events.json

Output
------
JSON report, default:
    results/optical_visibility.json
"""

from __future__ import annotations

import argparse
import json
import math
import sys

from dataclasses import dataclass
from pathlib import Path
from typing import Any


ALLOWED_RECEIVERS = {"probe_A", "observer_C"}

ALLOWED_PROPAGATION_STATUS = {
    "ESCAPED_TO_RECEIVER",
    "CAPTURED_BY_HORIZON",
    "NOT_REACHED",
    "UNRESOLVED",
}


class VisibilityError(ValueError):
    """Raised when optical visibility input is invalid."""


def finite_number(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise VisibilityError(f"{name}: expected a number.")

    result = float(value)

    if not math.isfinite(result):
        raise VisibilityError(f"{name}: value must be finite.")

    return result


@dataclass(frozen=True)
class DetectionEvent:
    event_id: str
    receiver: str
    emission_proper_time_s: float
    detection_proper_time_s: float
    received_power_w: float
    detection_threshold_w: float
    propagation_status: str

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "DetectionEvent":
        if not isinstance(data, dict):
            raise VisibilityError("Each event must be a JSON object.")

        required = (
            "event_id",
            "receiver",
            "emission_proper_time_s",
            "detection_proper_time_s",
            "received_power_w",
            "detection_threshold_w",
            "propagation_status",
        )

        missing = [key for key in required if key not in data]

        if missing:
            raise VisibilityError(
                f"Event is missing required fields: {missing}"
            )

        event_id = data["event_id"]
        receiver = data["receiver"]
        status = data["propagation_status"]

        if not isinstance(event_id, str) or not event_id.strip():
            raise VisibilityError("event_id must be a non-empty string.")

        if receiver not in ALLOWED_RECEIVERS:
            raise VisibilityError(
                f"Unsupported receiver: {receiver!r}"
            )

        if status not in ALLOWED_PROPAGATION_STATUS:
            raise VisibilityError(
                f"Unsupported propagation status: {status!r}"
            )

        emission_time = finite_number(
            data["emission_proper_time_s"],
            "emission_proper_time_s",
        )

        detection_time = finite_number(
            data["detection_proper_time_s"],
            "detection_proper_time_s",
        )

        received_power = finite_number(
            data["received_power_w"],
            "received_power_w",
        )

        threshold = finite_number(
            data["detection_threshold_w"],
            "detection_threshold_w",
        )

        if emission_time < 0:
            raise VisibilityError(
                "Emission proper time cannot be negative."
            )

        if detection_time < 0:
            raise VisibilityError(
                "Detection proper time cannot be negative."
            )

        if received_power < 0:
            raise VisibilityError(
                "Received power cannot be negative."
            )

        if threshold < 0:
            raise VisibilityError(
                "Detection threshold cannot be negative."
            )

        return cls(
            event_id=event_id,
            receiver=receiver,
            emission_proper_time_s=emission_time,
            detection_proper_time_s=detection_time,
            received_power_w=received_power,
            detection_threshold_w=threshold,
            propagation_status=status,
        )


def is_detectable(event: DetectionEvent) -> bool:
    """
    A signal is recoverable only if:
    1. Its propagation reached the specified receiver.
    2. Its received power meets the detector threshold.
    """
    return (
        event.propagation_status == "ESCAPED_TO_RECEIVER"
        and event.received_power_w >= event.detection_threshold_w
    )


def analyze_receiver(
    receiver: str,
    events: list[DetectionEvent],
    horizon_crossing_proper_time_s: float,
) -> dict[str, Any]:

    receiver_events = [
        event for event in events
        if event.receiver == receiver
    ]

    eligible = []
    excluded_after_horizon = []
    excluded_not_detectable = []

    for event in receiver_events:

        if (
            event.emission_proper_time_s
            >= horizon_crossing_proper_time_s
        ):
            excluded_after_horizon.append(event.event_id)
            continue

        if is_detectable(event):
            eligible.append(event)
        else:
            excluded_not_detectable.append(event.event_id)

    eligible.sort(
        key=lambda event: event.emission_proper_time_s
    )

    last_event = eligible[-1] if eligible else None

    return {
        "receiver": receiver,
        "total_events": len(receiver_events),
        "recoverable_events": len(eligible),
        "excluded_after_horizon": excluded_after_horizon,
        "excluded_not_detectable": excluded_not_detectable,
        "last_recoverable_signal": (
            None
            if last_event is None
            else {
                "event_id": last_event.event_id,
                "emission_proper_time_s": (
                    last_event.emission_proper_time_s
                ),
                "detection_proper_time_s": (
                    last_event.detection_proper_time_s
                ),
                "received_power_w": last_event.received_power_w,
                "detection_threshold_w": (
                    last_event.detection_threshold_w
                ),
            }
        ),
    }


def analyze(data: dict[str, Any]) -> dict[str, Any]:

    if not isinstance(data, dict):
        raise VisibilityError("Input root must be a JSON object.")

    if "horizon_crossing_proper_time_s" not in data:
        raise VisibilityError(
            "Missing horizon_crossing_proper_time_s."
        )

    if "events" not in data or not isinstance(data["events"], list):
        raise VisibilityError("'events' must be a JSON array.")

    horizon_time = finite_number(
        data["horizon_crossing_proper_time_s"],
        "horizon_crossing_proper_time_s",
    )

    if horizon_time <= 0:
        raise VisibilityError(
            "Horizon crossing proper time must be positive."
        )

    events = [
        DetectionEvent.from_dict(item)
        for item in data["events"]
    ]

    identifiers = [event.event_id for event in events]

    if len(identifiers) != len(set(identifiers)):
        raise VisibilityError("Duplicate event_id detected.")

    return {
        "model": "KERR_NEUTRON_OBSERVATORY",
        "script": "07_optical_visibility.py",
        "status": "AGGREGATION_ONLY",
        "horizon_crossing_proper_time_s": horizon_time,
        "receivers": {
            receiver: analyze_receiver(
                receiver,
                events,
                horizon_time,
            )
            for receiver in sorted(ALLOWED_RECEIVERS)
        },
        "limitations": [
            "The horizon-crossing proper time is an upstream input.",
            "Propagation status is not independently verified here.",
            "Received power and detector threshold are upstream inputs.",
            "No photon trajectory or redshift is calculated here.",
            "The result depends on the supplied event sampling.",
            "No continuous-time last-signal limit is inferred.",
        ],
    }


def main() -> int:

    parser = argparse.ArgumentParser(
        description="Analyze optical visibility for probes A and C."
    )

    parser.add_argument(
        "--input",
        type=Path,
        default=Path("config/optical_detection_events.json"),
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/optical_visibility.json"),
    )

    args = parser.parse_args()

    if not args.input.is_file():
        print(
            f"ERROR: input file not found: {args.input}",
            file=sys.stderr,
        )
        return 2

    try:
        with args.input.open("r", encoding="utf-8") as handle:
            input_data = json.load(handle)

        report = analyze(input_data)

        args.output.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        with args.output.open("w", encoding="utf-8") as handle:
            json.dump(
                report,
                handle,
                indent=2,
                ensure_ascii=False,
                allow_nan=False,
            )

        print(f"Report written to: {args.output}")
        print("Status: AGGREGATION_ONLY")

        for receiver, result in report["receivers"].items():
            last = result["last_recoverable_signal"]

            if last is None:
                print(f"{receiver}: no recoverable signal.")
            else:
                print(
                    f"{receiver}: last sampled recoverable signal "
                    f"= {last['event_id']} "
                    f"at B proper time "
                    f"{last['emission_proper_time_s']:.9g} s"
                )

        return 0

    except (OSError, json.JSONDecodeError, VisibilityError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
