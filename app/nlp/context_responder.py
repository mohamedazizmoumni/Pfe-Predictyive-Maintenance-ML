"""
Context-aware response generator.

Produces the `message` field — the AI assistant's chat reply.
Works correctly even when machineContext has no sensors / health score.
Falls back to status-driven reasoning when no diagnostic signal is found.
"""

from __future__ import annotations

from typing import Dict, List, Optional

from .schemas import FailureType, MachineContext, QueryIntent, RiskLevel


# ── constants ────────────────────────────────────────────────────────────────

_RISK_URGENCY: Dict[RiskLevel, str] = {
    RiskLevel.LOW:    "no immediate action is required",
    RiskLevel.MEDIUM: "maintenance should be scheduled soon",
    RiskLevel.HIGH:   "immediate intervention is required",
}

_RISK_URGENCY_SHORT: Dict[RiskLevel, str] = {
    RiskLevel.LOW:    "during the next scheduled inspection",
    RiskLevel.MEDIUM: "within the next maintenance window",
    RiskLevel.HIGH:   "immediately",
}

_FAILURE_LABEL: Dict[FailureType, str] = {
    FailureType.OVERHEATING:        "Overheating",
    FailureType.VIBRATION:          "Abnormal Vibration",
    FailureType.ELECTRICAL_FAILURE: "Electrical Fault",
    FailureType.HYDRAULIC_FAILURE:  "Hydraulic Issue",
    FailureType.SENSOR_FAILURE:     "Sensor Anomaly",
    FailureType.UNKNOWN:            "Unspecified Issue",
}

_FAILURE_DETAIL: Dict[FailureType, str] = {
    FailureType.OVERHEATING:
        "The machine is showing signs of thermal stress. Cooling capacity may be compromised.",
    FailureType.VIBRATION:
        "Mechanical vibration beyond normal operating parameters has been detected.",
    FailureType.ELECTRICAL_FAILURE:
        "An electrical anomaly has been detected. Power stability or wiring integrity may be affected.",
    FailureType.HYDRAULIC_FAILURE:
        "The hydraulic circuit is reporting pressure irregularities or fluid loss.",
    FailureType.SENSOR_FAILURE:
        "One or more sensors are reporting inconsistent or unreliable data.",
    FailureType.UNKNOWN:
        "No specific failure pattern was identified from the available information.",
}

# Maps machine status string → human explanation + implied risk boost
_STATUS_MEANING: Dict[str, tuple[str, RiskLevel]] = {
    "FAULTY":       ("currently in a FAULTY state, meaning a confirmed fault has been logged", RiskLevel.HIGH),
    "FAULT":        ("currently in a FAULTY state, meaning a confirmed fault has been logged", RiskLevel.HIGH),
    "ERROR":        ("reporting an ERROR condition", RiskLevel.HIGH),
    "STOPPED":      ("stopped — production is halted", RiskLevel.MEDIUM),
    "MAINTENANCE":  ("under scheduled maintenance and temporarily offline", RiskLevel.MEDIUM),
    "IDLE":         ("currently idle — not producing", RiskLevel.LOW),
    "ACTIVE":       ("operating normally", RiskLevel.LOW),
    "RUNNING":      ("running normally", RiskLevel.LOW),
    "OK":           ("in good operational condition", RiskLevel.LOW),
    "DEGRADED":     ("operating in a degraded mode — performance is reduced", RiskLevel.MEDIUM),
    "WARNING":      ("showing a WARNING condition — attention recommended", RiskLevel.MEDIUM),
}


# ── helpers ──────────────────────────────────────────────────────────────────

def _label(ctx: Optional[MachineContext]) -> str:
    """Human-readable machine identifier."""
    if ctx is None:
        return "the machine"
    parts = []
    if ctx.machineName:
        parts.append(ctx.machineName)
    if ctx.zone:
        parts.append(f"({ctx.zone})")
    return " ".join(parts) if parts else "the machine"


def _status_info(ctx: Optional[MachineContext]) -> tuple[str, Optional[RiskLevel]]:
    """Return (status_string, implied_risk_or_None)."""
    if ctx is None or not ctx.status:
        return "", None
    raw = ctx.status.upper().strip()
    for key, (meaning, risk) in _STATUS_MEANING.items():
        if key in raw:
            return meaning, risk
    return f"in '{ctx.status}' state", None


def _health_line(ctx: Optional[MachineContext]) -> str:
    if ctx is None or ctx.healthScore is None:
        return ""
    s = ctx.healthScore
    cond = "critical" if s < 40 else "poor" if s < 60 else "fair" if s < 80 else "good"
    return f"Health score: **{s:.0f}%** ({cond} condition)."


def _sensor_lines(ctx: Optional[MachineContext]) -> List[str]:
    if ctx is None or not ctx.sensors:
        return []
    return [
        f"- {k.replace('_', ' ').title()}: **{v}**"
        for k, v in ctx.sensors.items()
    ]


def _alerts_line(ctx: Optional[MachineContext]) -> str:
    if ctx is None or not ctx.activeAlerts:
        return ""
    if len(ctx.activeAlerts) == 1:
        return f"Active alert: **{ctx.activeAlerts[0]}**."
    return "Active alerts: " + ", ".join(f"**{a}**" for a in ctx.activeAlerts) + "."


def _effective_risk(
    declared_risk: RiskLevel,
    ctx: Optional[MachineContext],
    failure_type: FailureType,
) -> RiskLevel:
    """
    Elevate risk level when machine status or failure type implies higher urgency,
    even if the classifier returned LOW.
    """
    _, implied = _status_info(ctx)
    if implied is not None:
        order = [RiskLevel.LOW, RiskLevel.MEDIUM, RiskLevel.HIGH]
        return order[max(order.index(declared_risk), order.index(implied))]
    return declared_risk


# ── main class ───────────────────────────────────────────────────────────────

class ContextResponder:
    """Generates the `message` field of NLPAnalyzeResponse."""

    def generate(
        self,
        intent: QueryIntent,
        text: str,
        failure_type: FailureType,
        risk_level: RiskLevel,
        root_cause: str,
        recommendation: str,
        confidence: float,
        keywords: List[str],
        machine_context: Optional[MachineContext] = None,
    ) -> str:

        ctx    = machine_context
        m      = _label(ctx)
        role   = (ctx.role or "TECHNICIAN").upper() if ctx else "TECHNICIAN"
        risk   = _effective_risk(risk_level, ctx, failure_type)

        if intent in (QueryIntent.STATUS, QueryIntent.UNKNOWN):
            return self._full_status(m, role, failure_type, risk, root_cause,
                                     recommendation, confidence, ctx)

        if intent == QueryIntent.MACHINE_INFO:
            return self._machine_info(text, m, ctx)

        if intent == QueryIntent.QUESTION:
            return self._answer_question(text, m, failure_type, risk,
                                         root_cause, recommendation, ctx)

        if intent == QueryIntent.COMMAND:
            return self._handle_command(text, m, risk, recommendation)

        # DIAGNOSTIC
        return self._diagnostic_response(m, failure_type, risk, root_cause,
                                         recommendation, confidence, ctx)

    # ── full status / rapport ────────────────────────────────────────────────

    def _full_status(
        self,
        machine: str,
        role: str,
        failure_type: FailureType,
        risk: RiskLevel,
        root_cause: str,
        recommendation: str,
        confidence: float,
        ctx: Optional[MachineContext],
    ) -> str:
        lines: List[str] = [f"**Machine Status Report — {machine}**\n"]

        # ── Machine identity & status ────────────────────────────────────
        status_meaning, _ = _status_info(ctx)
        if status_meaning:
            lines.append(f"**Operational Status:** {machine} is {status_meaning}.")

        health = _health_line(ctx)
        if health:
            lines.append(f"**{health}**")

        # ── Sensor data ──────────────────────────────────────────────────
        sensor_lines = _sensor_lines(ctx)
        if sensor_lines:
            lines.append("\n**Live Sensor Readings:**")
            lines.extend(sensor_lines)

        # ── Active alerts ────────────────────────────────────────────────
        alerts = _alerts_line(ctx)
        if alerts:
            lines.append(f"\n⚠ **{alerts}**")

        # ── Diagnosis section ────────────────────────────────────────────
        lines.append("\n**AI Diagnostic Analysis:**")

        if failure_type != FailureType.UNKNOWN:
            label   = _FAILURE_LABEL[failure_type]
            detail  = _FAILURE_DETAIL[failure_type]
            conf_pct = round(confidence * 100)
            lines.append(f"- **Issue Detected:** {label} ({conf_pct}% confidence)")
            lines.append(f"- {detail}")
            lines.append(f"- **Root Cause:** {root_cause}")
        else:
            # No failure in text — but machine may still be FAULTY
            if ctx and ctx.status and ctx.status.upper() in ("FAULTY", "FAULT", "ERROR"):
                lines.append(
                    f"- The machine is marked **{ctx.status.upper()}** in the system. "
                    f"A fault has been recorded but no specific failure type was provided in your message."
                )
                lines.append(
                    "- To get a more precise diagnosis, describe the symptoms you observe — "
                    "for example: unusual sounds, temperatures, error codes, or abnormal behavior."
                )
            else:
                lines.append(
                    "- No specific failure pattern was identified from the available information."
                )
                lines.append(
                    "- **To improve the diagnosis**, describe the symptoms in your next message — "
                    "for example: temperatures, sounds, pressures, or error codes."
                )

        # ── Risk and action ──────────────────────────────────────────────
        lines.append(f"\n**Risk Level:** {risk.value}")
        urgency = _RISK_URGENCY[risk]
        lines.append(f"**Assessment:** {urgency.capitalize()}.")
        lines.append(f"\n**Recommended Action:** {recommendation}")

        # ── Last maintenance ─────────────────────────────────────────────
        if ctx and ctx.lastMaintenance:
            lines.append(f"\n**Last Maintenance:** {ctx.lastMaintenance}")

        # ── Role-specific footer ─────────────────────────────────────────
        if role == "OPERATOR":
            lines.append(
                "\nIf symptoms worsen, contact your maintenance technician immediately."
            )
        else:
            lines.append(
                "\nUse the buttons below to **Create Ticket**, "
                "**Schedule Maintenance**, or **Notify Team**."
            )

        return "\n".join(lines)

    # ── machine info / "what does it do" ────────────────────────────────────

    def _machine_info(
        self,
        question: str,
        machine: str,
        ctx: Optional[MachineContext],
    ) -> str:
        """Answer questions about what the machine is / what it does."""
        lines: List[str] = []

        # Derive machine type from name/model
        name = (ctx.machineName or machine) if ctx else machine
        zone = ctx.zone if ctx else None
        name_lower = name.lower()

        # Infer machine type from its name
        if any(w in name_lower for w in ["press", "presse", "hp-", "imm-"]):
            machine_type = "hydraulic press"
            function_desc = (
                "A hydraulic press uses hydraulic force to compress, stamp, mould, "
                "or assemble materials and components. It applies controlled high-pressure "
                "force to perform operations such as metal forming, plastic injection moulding, "
                "or part assembly."
            )
            key_systems = [
                "Hydraulic circuit (pump, cylinders, valves, accumulators)",
                "Press ram / platen — the moving force element",
                "Control system (PLC, pressure sensors, position encoders)",
                "Safety guards and emergency stops",
                "Cooling system for hydraulic fluid temperature control",
            ]
            common_failures = [
                "Hydraulic pressure loss or leakage",
                "Overheating of hydraulic fluid",
                "Cylinder seal wear",
                "Control / sensor faults",
            ]
        elif any(w in name_lower for w in ["conveyor", "belt", "line"]):
            machine_type = "conveyor system"
            function_desc = (
                "A conveyor system transports materials or parts between production stages. "
                "It uses a continuous belt, chain, or roller mechanism driven by one or more "
                "motors to move items at controlled speed."
            )
            key_systems = [
                "Drive motor and gearbox",
                "Belt or chain and tensioning mechanism",
                "Speed sensors and encoders",
                "Safety stops and guards",
            ]
            common_failures = [
                "Belt slippage or misalignment",
                "Motor overload or failure",
                "Bearing wear on rollers",
                "Speed sensor dropout",
            ]
        elif any(w in name_lower for w in ["pump", "pompe"]):
            machine_type = "industrial pump"
            function_desc = (
                "An industrial pump moves fluid (oil, water, coolant, or process fluid) "
                "through the system at the required flow rate and pressure."
            )
            key_systems = [
                "Impeller or piston mechanism",
                "Pressure and flow sensors",
                "Seals and gaskets",
                "Drive motor",
            ]
            common_failures = [
                "Cavitation due to low inlet pressure",
                "Seal leakage",
                "Motor overload",
                "Clogged inlet filter",
            ]
        elif any(w in name_lower for w in ["compressor", "compress"]):
            machine_type = "air/gas compressor"
            function_desc = (
                "A compressor pressurises air or gas for use in pneumatic systems, "
                "tools, or industrial processes."
            )
            key_systems = [
                "Compression stage (pistons or screws)",
                "Drive motor",
                "Pressure relief valves",
                "Air dryer and filters",
            ]
            common_failures = [
                "Overheating due to poor ventilation",
                "Pressure relief valve failure",
                "Oil contamination in air output",
                "Bearing wear",
            ]
        else:
            # Generic industrial machine
            machine_type = "industrial machine"
            function_desc = (
                f"{name} is an industrial machine used in the {zone or 'production'} area. "
                "Without a more specific model name or type, I can provide a general overview. "
                "To get a detailed description, check the machine's documentation or nameplate."
            )
            key_systems = [
                "Drive system (motor, gearbox, or hydraulics)",
                "Control system (PLC or relay logic)",
                "Sensors (temperature, pressure, speed, position)",
                "Safety and interlock systems",
            ]
            common_failures = [
                "Mechanical wear (bearings, seals, belts)",
                "Electrical / control faults",
                "Sensor drift or failure",
                "Overheating",
            ]

        lines.append(f"**About {name}**\n")
        lines.append(f"**Machine Type:** {machine_type.title()}")
        if zone:
            lines.append(f"**Location:** {zone}")
        lines.append(f"\n**Function:**\n{function_desc}")
        lines.append(f"\n**Key Systems:**")
        for s in key_systems:
            lines.append(f"- {s}")
        lines.append(f"\n**Common Failure Modes:**")
        for f in common_failures:
            lines.append(f"- {f}")

        # Append current health if available
        health = _health_line(ctx)
        alerts = _alerts_line(ctx)
        if health or alerts:
            lines.append("\n**Current Status:**")
            if health:
                lines.append(f"- {health}")
            if alerts:
                lines.append(f"- ⚠ {alerts}")

        lines.append(
            "\nTo diagnose a specific issue, describe the symptoms you are observing "
            "(sounds, temperatures, pressures, error codes) and I will analyse them."
        )
        return "\n".join(lines)

    # ── specific question answering ──────────────────────────────────────────

    def _answer_question(
        self,
        question: str,
        machine: str,
        failure_type: FailureType,
        risk: RiskLevel,
        root_cause: str,
        recommendation: str,
        ctx: Optional[MachineContext],
    ) -> str:
        q = question.lower()
        lines: List[str] = []

        # ── Sensor value questions ───────────────────────────────────────
        _sensor_map = {
            "temperature": ["temperature", "temp", "heat", "hot", "°c", "degrees", "thermal"],
            "pressure":    ["pressure", "psi", "bar", "hydraulic pressure"],
            "vibration":   ["vibration", "vibrating", "shake", "shaking", "vibrate"],
            "speed":       ["speed", "rpm", "rotation", "rotational"],
            "voltage":     ["voltage", "volt"],
            "current":     ["current", "ampere", "amp"],
            "flow":        ["flow", "flow rate"],
        }

        answered = False

        if ctx and ctx.sensors:
            for sensor_name, synonyms in _sensor_map.items():
                if any(syn in q for syn in synonyms):
                    # exact key
                    val = ctx.sensors.get(sensor_name) or ctx.sensors.get(sensor_name.upper())
                    if val is None:
                        # fuzzy: any key containing sensor_name
                        for k, v in ctx.sensors.items():
                            if sensor_name in k.lower():
                                val = v
                                break
                    if val is not None:
                        lines.append(
                            f"The current **{sensor_name}** reading for {machine} is **{val}**."
                        )
                        answered = True
                        break

            if not answered:
                # fuzzy match any sensor key against question words
                for k, v in ctx.sensors.items():
                    if any(w in q for w in k.lower().split("_")):
                        lines.append(
                            f"The current **{k.replace('_', ' ')}** for {machine} is **{v}**."
                        )
                        answered = True
                        break

        # ── Non-sensor specific questions ────────────────────────────────
        if not answered:
            if any(w in q for w in ["alarm", "alert", "warning"]):
                al = _alerts_line(ctx)
                lines.append(
                    f"Yes, {machine} has active alerts: {al}" if al
                    else f"There are no active alerts for {machine} at this time."
                )
                answered = True

            elif any(w in q for w in ["health", "score", "condition"]):
                h = _health_line(ctx)
                lines.append(
                    f"The health score of {machine} is {h}" if h
                    else f"No health score data is available for {machine}."
                )
                answered = True

            elif any(w in q for w in [
                "status", "state", "going on", "ok", "fine", "working",
                "running", "wrong", "problem", "issue", "matter", "talk",
            ]):
                # Redirect to full status for all "how is it / what is wrong" questions
                return self._full_status(
                    machine, "TECHNICIAN", failure_type, risk,
                    root_cause, recommendation, 0.0, ctx,
                )

            elif any(w in q for w in ["action", "recommend", "fix", "repair", "next step",
                                       "what should", "what to do", "how to fix"]):
                lines.append(f"**Recommended action for {machine}:** {recommendation}")
                lines.append(
                    f"Risk level is **{risk.value}** — {_RISK_URGENCY[risk]}."
                )
                answered = True

            elif any(w in q for w in [
                "how long", "when will", "time before", "time until",
                "how much longer", "will it fail", "before it fail",
                "before it breaks", "when will it fail", "eta",
            ]):
                lines.append(self._time_to_failure(machine, risk, ctx))
                answered = True

            elif any(w in q for w in ["maintenance", "last maintenance", "when"]):
                if ctx and ctx.lastMaintenance:
                    lines.append(f"Last maintenance recorded for {machine}: **{ctx.lastMaintenance}**.")
                else:
                    lines.append(f"No last maintenance date is available for {machine}.")
                answered = True

        # ── No sensor data fallback ──────────────────────────────────────
        if not answered:
            if ctx and ctx.sensors:
                lines.append(
                    f"No specific reading found for that query. "
                    f"Here are all available sensor readings for {machine}:"
                )
                lines.extend(_sensor_lines(ctx))
            else:
                lines.append(
                    f"No live sensor data is available for {machine} right now. "
                    f"Ensure the machine context includes sensor readings."
                )
                if failure_type != FailureType.UNKNOWN:
                    lines.append(
                        f"Based on reported symptoms: **{_FAILURE_LABEL[failure_type]}** detected. "
                        f"{root_cause}."
                    )

        # ── Append risk warning for high/medium ──────────────────────────
        if risk in (RiskLevel.HIGH, RiskLevel.MEDIUM) and not any(
            "action" in line.lower() or "recommend" in line.lower() for line in lines
        ):
            lines.append(f"\n⚠ **{risk.value} risk** — {recommendation}")

        return "\n".join(lines)

    # ── predictive / time-to-failure question ────────────────────────────────

    def _time_to_failure(
        self,
        machine: str,
        risk: RiskLevel,
        ctx: Optional[MachineContext],
    ) -> str:
        """Best-effort qualitative ETA, reasoned from health score + risk level.

        There is no time-series/RUL model behind this — it's a heuristic
        mapped from the current health score, so always caveat it as such.
        """
        health = ctx.healthScore if ctx else None

        if health is None:
            return (
                f"I can't give a precise time-to-failure estimate — that requires "
                f"historical sensor trend data that isn't available for {machine}.\n"
                f"Based on the current risk level (**{risk.value}**), {_RISK_URGENCY[risk]}."
            )

        cond = "critical" if health < 40 else "poor" if health < 60 else "fair" if health < 80 else "good"
        lines = [
            f"I don't have a precise countdown — that would require historical sensor "
            f"trend data I don't have access to for {machine}. Based on its current "
            f"**health score of {health:.0f}% ({cond})** and **{risk.value}** risk level, "
            f"here's my best estimate:"
        ]
        if health < 20:
            lines.append("- Failure risk is severe — could occur within **hours to a few days** if left unaddressed.")
        elif health < 40:
            lines.append("- Health is critical — realistically **days to 1-2 weeks** without intervention.")
        elif health < 60:
            lines.append("- Health is degraded — likely **within a few weeks** if the current trend continues.")
        elif health < 80:
            lines.append("- Health is fair — no imminent failure expected; keep it on your normal inspection cycle.")
        else:
            lines.append("- Health is good — no failure indicators at this time.")
        lines.append(f"\n**Recommendation:** {_RISK_URGENCY[risk].capitalize()}.")
        return "\n".join(lines)

    # ── command handling ─────────────────────────────────────────────────────

    def _handle_command(
        self,
        text: str,
        machine: str,
        risk: RiskLevel,
        recommendation: str,
    ) -> str:
        t = text.lower()
        priority = {RiskLevel.HIGH: "HIGH", RiskLevel.MEDIUM: "MEDIUM", RiskLevel.LOW: "LOW"}[risk]

        if "ticket" in t or "task" in t:
            return (
                f"To create a maintenance ticket for {machine}, use the **Create Ticket** button below.\n"
                f"The ticket will be pre-filled with **{priority} priority**.\n\n"
                f"Suggested description: {recommendation}"
            )
        if "schedule" in t or "maintenance" in t:
            return (
                f"To schedule maintenance for {machine}, use the **Schedule Maintenance** button below.\n"
                f"Suggested action: {recommendation}"
            )
        if "notify" in t or "team" in t or "alert" in t:
            return (
                f"To notify the maintenance team about {machine}, use the **Notify Team** button below."
            )
        return (
            f"Use the action buttons below to manage {machine}:\n"
            f"**Create Ticket** · **Schedule Maintenance** · **Notify Team**"
        )

    # ── diagnostic response ──────────────────────────────────────────────────

    def _diagnostic_response(
        self,
        machine: str,
        failure_type: FailureType,
        risk: RiskLevel,
        root_cause: str,
        recommendation: str,
        confidence: float,
        ctx: Optional[MachineContext],
    ) -> str:
        conf_pct = round(confidence * 100)
        lines: List[str] = []

        if failure_type == FailureType.UNKNOWN:
            lines.append(
                f"The description provided for {machine} does not contain enough specific "
                f"failure indicators for a confident diagnosis."
            )
            lines.append(
                "\n**To improve the diagnosis**, include details such as:\n"
                "- Specific sounds (grinding, rattling, humming)\n"
                "- Temperature or pressure readings\n"
                "- Error codes or alarm descriptions\n"
                "- When the issue started and under what conditions"
            )
        else:
            label  = _FAILURE_LABEL[failure_type]
            detail = _FAILURE_DETAIL[failure_type]
            urgency = _RISK_URGENCY_SHORT[risk]
            lines.append(
                f"**{label}** detected on {machine} "
                f"({conf_pct}% confidence, **{risk.value}** risk)."
            )
            lines.append(f"\n{detail}")
            lines.append(f"\n**Root Cause:** {root_cause}")
            lines.append(f"**Action:** {recommendation}")

        # Append context data if available
        health = _health_line(ctx)
        sensors = _sensor_lines(ctx)
        alerts = _alerts_line(ctx)

        if health or sensors or alerts:
            lines.append("\n**Machine Context:**")
            if health:
                lines.append(f"- {health}")
            if alerts:
                lines.append(f"- ⚠ {alerts}")
            lines.extend(sensors)

        return "\n".join(lines)
