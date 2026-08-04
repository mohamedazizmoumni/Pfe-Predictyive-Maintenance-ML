"""
Intent detection for the maintenance AI chat.

Classifies user input into:
  - STATUS     -> any request for machine state / rapport / "talk to me"
  - QUESTION   -> specific data question (sensor reading, alert, health)
  - COMMAND    -> action request (create ticket, schedule, notify)
  - DIAGNOSTIC -> symptom / failure report
  - UNKNOWN    -> cannot determine

Typo-tolerant: each token is fuzzy-matched against known intent keywords,
so "stus", "satuts", "raport", "vibrasion" all resolve correctly.
"""

from __future__ import annotations

import re
from difflib import SequenceMatcher
from typing import Set
from .schemas import QueryIntent


# ---------------------------------------------------------------------------
# Typo correction
# ---------------------------------------------------------------------------

# Hard-coded common typos (fastest path)
_TYPO_MAP: dict[str, str] = {
    # status / state
    "stus": "status", "satuts": "status", "statuss": "status",
    "satus": "status", "sttaus": "status", "statut": "status",
    "statu": "status", "stats": "status", "stauts": "status",
    "sate": "state",   "stte": "state",   "satate": "state",
    # rapport / report
    "raport": "report",  "repport": "report", "raprot": "report",
    "reprot": "report",  "raprort": "report", "repor":  "report",
    "rapor":  "report",  "rapoort": "report",
    # machine
    "machien": "machine", "machne": "machine", "amchine": "machine",
    "machin":  "machine",
    # temperature
    "temprature": "temperature", "temperture":   "temperature",
    "temprture":  "temperature", "temerature":   "temperature",
    "temeprature": "temperature",
    # pressure
    "presure": "pressure", "preesure": "pressure", "pressur": "pressure",
    "presser": "pressure",
    # vibration
    "vibrasion": "vibration", "vibartion": "vibration",
    "vibrtion":  "vibration", "vibation":  "vibration",
    # diagnosis
    "diagnoze":  "diagnosis", "diagnose":  "diagnosis",
    "diagnsis":  "diagnosis", "diagnsosis": "diagnosis",
    # alarm / alert
    "alrm": "alarm", "alram": "alarm", "alerm": "alarm",
    "alart": "alert", "allert": "alert",
    # ticket
    "tiket": "ticket", "ticked": "ticket", "tickt": "ticket",
    # fault
    "fautly": "faulty", "falut": "fault", "falt": "fault",
    # maintenance
    "maintanence":  "maintenance", "maintanance": "maintenance",
    "maintenace":   "maintenance", "mantenance":  "maintenance",
    "maintenence":  "maintenance",
}

# Target vocabulary for fuzzy fallback
_FUZZY_TARGETS: Set[str] = {
    "status", "state", "situation", "condition", "rapport",
    "report", "overview", "summary", "update", "health",
    "describe", "description", "analysis",
    "temperature", "pressure", "vibration", "speed", "voltage",
    "current", "flow", "alarm", "alert", "sensor", "reading",
    "overheating", "vibration", "hydraulic", "leak", "fault",
    "failure", "smoke", "noise", "malfunction", "error",
}

_FUZZY_THRESHOLD = 0.72


def _correct_token(token: str) -> str:
    """Return the corrected form of a possibly misspelt token."""
    if token in _TYPO_MAP:
        return _TYPO_MAP[token]
    best_ratio = 0.0
    best = token
    for target in _FUZZY_TARGETS:
        r = SequenceMatcher(None, token, target).ratio()
        if r > best_ratio:
            best_ratio = r
            best = target
    return best if best_ratio >= _FUZZY_THRESHOLD else token


def _normalise(text: str) -> str:
    """Lowercase, strip punctuation, correct each token."""
    cleaned = re.sub(r"[^\w\s]", " ", text.lower()).strip()
    return " ".join(_correct_token(t) for t in cleaned.split())


# ---------------------------------------------------------------------------
# Phrase lists  (applied to the *corrected* normalised string)
# ---------------------------------------------------------------------------

_STATUS_PHRASES = [
    "full report", "full rapport", "full status", "full analysis",
    "give me a report", "give me a rapport", "give me a status",
    "give me a full", "generate a report", "overall status",
    "machine summary", "performance report", "health report", "health check",
    "system status", "current status", "current state",
    "describe the state", "describe the machine", "describe state",
    "describe this machine", "description of",
    "what is the state", "state of the machine",
    "what is the status", "status of the machine",
    "the status", "machine status", "what status", "on the machine",
    "diagnose the machine", "run a diagnosis", "run diagnosis",
    "analyse the machine", "analyze the machine",
    "talk to me", "tell me about", "tell me everything",
    "whats going on", "what is going on",
    "how is the machine", "how is it doing", "how is this machine",
    "is the machine ok", "is it ok", "is it fine", "is everything ok",
    "is it running", "is it working",
    "give me an overview", "give me an update",
    "update on the machine", "overview of the machine",
    "etat de la machine", "rapport complet", "donnez moi",
]

_STATUS_SIGNAL_WORDS: Set[str] = {
    "status", "state", "rapport", "report", "summary",
    "overview", "situation", "condition", "describe", "analysis",
}

_QUESTION_PHRASES = [
    "what is the temperature", "current temperature", "temperature reading",
    "what is the pressure", "current pressure", "pressure reading",
    "what is the vibration", "vibration level",
    "what is the speed", "current speed", "rpm",
    "what is the voltage", "voltage reading",
    "what is the current", "ampere",
    "what is the health", "health score",
    "any alarm", "any alert", "any warning", "active alarm", "active alert",
    "is there an alarm", "is there an alert",
    "last maintenance", "when was the last",
    "what sensor", "sensor reading",
    "how long", "uptime",
]

# "What does the machine do / what is its purpose / what is it used for"
# → MACHINE_INFO intent (handled separately in context_responder)
_MACHINE_INFO_PHRASES = [
    "what does the machine do",
    "what does this machine do",
    "what is the machine used for",
    "what is this machine used for",
    "what is this machine",
    "what kind of machine",
    "what type of machine",
    "what is the purpose",
    "what does it do",
    "how does it work",
    "how does the machine work",
    "what is the function",
    "what does the press do",
    "what does this press do",
    "explain the machine",
    "describe what the machine does",
    "tell me what the machine does",
    "what is the role of this machine",
    "what is the machine for",
]

_QUESTION_STARTERS = (
    r"^(what|which|who|when|where|why|how|is|are|was|were|does|do|did"
    r"|can|could|will|would|should|has|have|had)\b"
)

_COMMAND_PHRASES = [
    "create a ticket", "open a ticket", "raise a ticket", "create ticket",
    "schedule maintenance", "schedule a maintenance", "schedule an inspection",
    "notify team", "notify the team", "send alert", "send notification",
    "escalate", "assign to", "create task",
]

_DIAGNOSTIC_PHRASES = [
    "overheating", "overheat", "overheated",
    "vibration", "vibrating", "vibrates",
    "hydraulic", "pressure drop", "pressure unstable", "pressure loss",
    "electrical fault", "voltage drop", "short circuit", "power failure",
    "sensor failure", "sensor drift", "sensor fault",
    "bearing wear", "bearing noise",
    "smoke", "burnt", "burning smell",
    "abnormal noise", "unusual noise",
    "abnormal", "unusual behavior",
    "not working", "broken", "failed", "failure", "fault",
    "leakage", "oil leak", "fluid leak",
    "temperature spike", "high temperature", "elevated temperature",
    "cooling fan", "fan failure",
    "production slowdown", "throughput drop",
    "motor fault", "motor failure", "motor noise",
    "malfunction", "error code", "fault detected", "fault code",
    "alarm triggered", "warning triggered",
    "stopped unexpectedly", "machine stopped",
]


# ---------------------------------------------------------------------------
# Detector
# ---------------------------------------------------------------------------

class IntentDetector:
    """Typo-tolerant rule-based intent classifier."""

    def detect(self, text: str) -> QueryIntent:
        raw = text.lower().strip()       # original (for fallback)
        n   = _normalise(text)           # typo-corrected

        # COMMAND
        for phrase in _COMMAND_PHRASES:
            if phrase in n or phrase in raw:
                return QueryIntent.COMMAND

        # MACHINE_INFO — "what does the machine do / what is it used for"
        for phrase in _MACHINE_INFO_PHRASES:
            if phrase in n or phrase in raw:
                return QueryIntent.MACHINE_INFO

        # STATUS — phrase match on corrected text
        for phrase in _STATUS_PHRASES:
            if phrase in n or phrase in raw:
                return QueryIntent.STATUS

        # STATUS — single corrected token is a status signal word
        if set(n.split()) & _STATUS_SIGNAL_WORDS:
            return QueryIntent.STATUS

        # QUESTION — ends with ?
        if raw.rstrip().endswith("?"):
            if any(w in n for w in ["status", "state", "going on", "ok",
                                     "fine", "working", "running", "doing"]):
                return QueryIntent.STATUS
            return QueryIntent.QUESTION

        # QUESTION — specific data phrases
        for phrase in _QUESTION_PHRASES:
            if phrase in n or phrase in raw:
                return QueryIntent.QUESTION

        # QUESTION/STATUS — starts with question word
        if re.match(_QUESTION_STARTERS, n) or re.match(_QUESTION_STARTERS, raw):
            if any(w in n or w in raw for w in [
                "wrong", "happened", "issue", "problem", "matter",
                "status", "state", "going on", "situation",
            ]):
                return QueryIntent.STATUS
            return QueryIntent.QUESTION

        # DIAGNOSTIC — symptom keywords
        for phrase in _DIAGNOSTIC_PHRASES:
            if phrase in n or phrase in raw:
                return QueryIntent.DIAGNOSTIC

        # Fallback by length
        wc = len(raw.split())
        if wc <= 2:
            return QueryIntent.UNKNOWN
        if wc >= 5:
            return QueryIntent.DIAGNOSTIC
        return QueryIntent.UNKNOWN
