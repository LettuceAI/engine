"""Maps real UTC time into the character's temporal context.

Handles era-appropriate time perception, behavioral shifts based on time of day,
and contextual descriptions of what the character might be doing.

Time format is driven by the character's `time_format` field. If not set,
it falls back to inferring from `era` using broad historical categories.
"""

from __future__ import annotations

from datetime import datetime, timezone
from dataclasses import dataclass

from .character import Character, TimeBehavior


@dataclass
class TimeContext:
    real_time: datetime
    character_time_str: str  # How the character would say the time
    period: str  # early_morning, morning, afternoon, evening, night
    behavior_note: str  # What the character would be doing
    day_context: str  # Day of week, season awareness
    full_text: str  # Complete time context block for the prompt


def _get_period(hour: int) -> str:
    if 0 <= hour < 6:
        return "early_morning"
    elif 6 <= hour < 12:
        return "morning"
    elif 12 <= hour < 18:
        return "afternoon"
    elif 18 <= hour < 22:
        return "evening"
    else:
        return "night"


def _get_season(month: int) -> str:
    if month in (12, 1, 2):
        return "winter"
    elif month in (3, 4, 5):
        return "spring"
    elif month in (6, 7, 8):
        return "summer"
    else:
        return "autumn"


def _resolve_time_format(character: Character) -> str:
    """Determine which time format to use.

    Priority: explicit time_format > inferred from era > modern default.
    """
    if character.time_format:
        return character.time_format.lower().strip()

    # Infer from era as a loose fallback — uses broad historical buckets only
    era = character.era.lower()

    if any(w in era for w in ("victorian", "19th century", "1800s", "regency", "edwardian")):
        return "victorian"

    if any(w in era for w in ("medieval", "ancient", "roman", "greek", "dark ages", "renaissance")):
        return "medieval"

    return "modern"


def _format_time(dt: datetime, fmt: str) -> str:
    """Format a datetime according to the resolved time format."""
    if fmt == "24h":
        return dt.strftime("%H%M hours")

    if fmt == "victorian":
        hour = dt.hour
        if hour < 6:
            return "the small hours of the night"
        period = "morning" if hour < 12 else ("afternoon" if hour < 17 else "evening")
        h = hour % 12 or 12
        m = dt.minute
        if m == 0:
            return f"{h} o'clock in the {period}"
        elif m == 30:
            return f"half past {h} in the {period}"
        elif m == 15:
            return f"a quarter past {h} in the {period}"
        elif m == 45:
            nh = (h % 12) + 1
            return f"a quarter to {nh} in the {period}"
        else:
            return f"{m} minutes past {h} in the {period}"

    if fmt == "medieval":
        hour = dt.hour
        if hour < 6:
            return "deep in the night"
        elif hour < 9:
            return "early morning, shortly after dawn"
        elif hour < 12:
            return "mid-morning"
        elif hour < 14:
            return "midday"
        elif hour < 17:
            return "afternoon"
        elif hour < 20:
            return "evening, the sun lowering"
        else:
            return "night has fallen"

    if fmt == "narrative":
        # Vague, literary — good for dreamlike / fantastical characters
        hour = dt.hour
        if hour < 5:
            return "the dead of night"
        elif hour < 8:
            return "early morning"
        elif hour < 12:
            return "late morning"
        elif hour < 14:
            return "around midday"
        elif hour < 17:
            return "the afternoon"
        elif hour < 20:
            return "evening"
        else:
            return "nighttime"

    # "modern" or anything else — standard 12-hour clock
    return dt.strftime("%-I:%M %p").lower()


def _get_day_context(dt: datetime, fmt: str) -> str:
    day_name = dt.strftime("%A")
    season = _get_season(dt.month)

    if fmt in ("medieval", "narrative"):
        return f"It is {season}."

    return f"It is {day_name}, {season}."


def _get_behavior_for_period(period: str, behavior: TimeBehavior) -> str:
    return getattr(behavior, period, "") or ""


def build_time_context(character: Character, now: datetime | None = None) -> TimeContext:
    """Build the full time context for a character at the current moment."""
    if now is None:
        now = datetime.now(timezone.utc)

    fmt = _resolve_time_format(character)
    period = _get_period(now.hour)
    time_str = _format_time(now, fmt)
    day_ctx = _get_day_context(now, fmt)
    behavior = _get_behavior_for_period(period, character.time_behaviors)

    lines = [f"It is {time_str}.", day_ctx]
    if behavior:
        lines.append(behavior)

    # Add natural time-of-day flavor only when the character has no custom behavior set
    if period == "early_morning" and not behavior:
        lines.append("It is very late — or very early, depending on how you look at it.")
    elif period == "night" and not behavior:
        lines.append("It is getting late.")

    full_text = " ".join(line for line in lines if line)

    return TimeContext(
        real_time=now,
        character_time_str=time_str,
        period=period,
        behavior_note=behavior,
        day_context=day_ctx,
        full_text=full_text,
    )
