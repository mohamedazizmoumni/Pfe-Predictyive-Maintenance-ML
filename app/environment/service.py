"""Threshold-based environmental risk analysis.

Not a trained model - a simple, explainable rule set, kept in sync with the
Java-side fallback in EnvironmentAnalysisClient so risk level doesn't change
depending on whether this service happens to be reachable.
"""

from __future__ import annotations

from environment.schemas import EnvironmentAnalysisResponse, EnvironmentRiskLevel

CRITICAL_TEMP = 40.0
CRITICAL_HUMIDITY = 80.0
WARNING_TEMP = 35.0
WARNING_HUMIDITY = 70.0


class EnvironmentAnalyzer:
    def analyze(self, temperature: float, humidity: float) -> EnvironmentAnalysisResponse:
        if temperature > CRITICAL_TEMP or humidity > CRITICAL_HUMIDITY:
            return EnvironmentAnalysisResponse(
                riskLevel=EnvironmentRiskLevel.CRITICAL,
                recommendations=[
                    "High temperature and/or humidity detected",
                    "Inspect cooling and ventilation systems",
                ],
            )

        if temperature > WARNING_TEMP or humidity > WARNING_HUMIDITY:
            return EnvironmentAnalysisResponse(
                riskLevel=EnvironmentRiskLevel.WARNING,
                recommendations=["Elevated temperature/humidity - monitor conditions"],
            )

        return EnvironmentAnalysisResponse(
            riskLevel=EnvironmentRiskLevel.NORMAL,
            recommendations=["Environmental conditions within normal range"],
        )


environment_analyzer = EnvironmentAnalyzer()
