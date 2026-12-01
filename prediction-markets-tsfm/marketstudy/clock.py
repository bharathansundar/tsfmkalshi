"""Recover a scheduled observation date from the public contract rule."""

import re
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

EASTERN = ZoneInfo("America/New_York")
DATE = r"([A-Za-z]{3,9}) (\d{1,2}),? (20\d\d)"
FIXED = re.compile(
    r"\b(on|for|week of) " + DATE + r"(?: at (\d{1,2})(?::(\d{2}))?\s*(am|pm)\s*ET)?", re.I
)


def maturity(rule, expected):
    """Return Unix seconds. An undated/ambiguous or first-passage rule is ineligible."""
    if re.search(
        r"\b(before|by|first to|at any time)\b\s+(?:the end|[A-Z][a-z]{2,8} \d|issuance)",
        rule,
        re.I,
    ):
        return None
    match = FIXED.search(rule)
    if not match:
        return None
    kind, month, day, year, hour, minute, ampm = match.groups()
    try:
        date = datetime.strptime(f"{month[:3]} {day} {year}", "%b %d %Y").replace(tzinfo=EASTERN)
    except ValueError:
        return None
    if hour:
        return date.replace(
            hour=int(hour) % 12 + 12 * (ampm.lower() == "pm"), minute=int(minute or 0)
        ).timestamp()
    if kind.lower() in ("for", "week of"):
        return (date + timedelta(days=7 if kind.lower() == "week of" else 1)).timestamp()
    # The rule names an observation day without a clock time. Use the posted
    # expected expiry only if it independently agrees with that local date.
    if expected:
        scheduled = datetime.fromisoformat(expected).astimezone(EASTERN)
        if scheduled.date() == date.date():
            return scheduled.timestamp()
    return None
