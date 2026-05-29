"""Rule-based recommendation generation for maintenance teams."""

from __future__ import annotations

from typing import List

from .schemas import RiskLevel


class RecommendationEngine:
    def generate(self, failure_type: str, risk_level: RiskLevel, root_cause: str, keywords: List[str]) -> str:
        urgency = {
            RiskLevel.LOW: "during the next scheduled inspection",
            RiskLevel.MEDIUM: "within the next maintenance window",
            RiskLevel.HIGH: "immediately",
        }[risk_level]

        root = root_cause.lower()
        if "cooling" in root:
            return f"Inspect the cooling system {urgency} and verify fans, coolant flow, and thermal sensors."
        if "bearing" in root or "misalignment" in root:
            return f"Inspect motor bearings and alignment {urgency}. Lubricate or replace worn components."
        if "hydraulic" in root or "pressure" in root:
            return f"Check hydraulic pressure, hoses, and leakage points {urgency}. Replace damaged seals or lines."
        if "electrical" in root or "sensor" in root:
            return f"Test the electrical circuit, wiring, and sensor calibration {urgency}. Replace faulty modules if needed."
        if failure_type == "UNKNOWN":
            return f"Collect additional inspection data and monitor the asset closely {urgency}."

        if "vibration" in keywords:
            return f"Inspect bearings, couplings, and motor alignment {urgency}."
        return f"Perform a targeted inspection and schedule corrective maintenance {urgency}."
