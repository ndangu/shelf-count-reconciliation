"""Per-item snapshot audit rules and recommended actions.

Reading the day (per DPCI and date):
- Order: by time; same-minute photos go system-first (lower on-floor,
  then lower fit), since the higher number is the correction typed
  after seeing the lower one.
- backstocked: how much "in back" rose during the day. You only
  backstock when the shelf is full -> a work log, not an error.
- system floor: on floor at the last snapshot before any correction.
- real floor: a number a person set (breakout "Salesfloor N", a typed
  count, or an Item Info on-floor that rose while on hand did not).
- unlocated: on hand - on floor - in back on the first Item Info
  screen, when the floor is 0 and the gap is above 0.

Rules:
1. Counts do not add up: floor + back > on hand (system on hand too
   low), or in back > on hand on one screen (recount).
2. Backstocked while the system showed room on the shelf: the real
   signal that on-floor or capacity is wrong.
3. Capacity was wrong (fit changed that day), or more fit than capacity.
4. Possible premature scan-in: unlocated units on a delivery day;
   can_scan=no confirms it.
5. Excess backstock (in back >= fit), then fill, skipped when rule 2
   already showed the "room" is not real.
6. Stale count: last audit 30+ days ago -> medium, 90+ -> high.

- Every flag carries its evidence (values, photos, time) and exactly
  one action; flags sort by severity, then oldest audit.
- Scan-in timing: a U-boat scanned in before it's pushed counts stock
  still on it -> pull lists send people to the back for units not
  needed. Only that first step shows on screen, so a person reviews
  these flags.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd


NUM = [
    "fit",
    "fit2",
    "on_floor",
    "on_hand",
    "in_back",
    "salesfloor",
    "backroom",
    "counted",
    "audit_days",
]
SEVERITY = {"high": 0, "medium": 1, "normal": 2, "info": 3}


@dataclass
class Flag:
    """One problem with an item on one day: its evidence and one action."""

    dpci: str
    item: str
    kind: str
    severity: str
    evidence: str
    action: str
    units: int | None = None
    photos: list = field(default_factory=list)
    audit_days: int | None = None

    def row(self):
        """Convert the flag to a CSV row."""
        return {
            "dpci": self.dpci,
            "item": self.item,
            "flag": self.kind,
            "severity": self.severity,
            "units": self.units,
            "evidence": self.evidence,
            "action": self.action,
            "audit_days": self.audit_days,
            "photos": " ".join(self.photos),
        }


def load(df: pd.DataFrame) -> pd.DataFrame:
    """Clean the snapshot table: drop skipped rows and rows without a DPCI."""
    df = df.copy()
    if "skip" in df:
        df = df[df.skip.isna() | (df.skip == "")]
    df = df[df.dpci.notna() & (df.dpci != "")]
    for c in NUM:
        df[c] = pd.to_numeric(df.get(c), errors="coerce")
    df["time"] = df.get("time").fillna("")
    return df


def _ordered(g: pd.DataFrame) -> pd.DataFrame:
    """Sort snapshots by time; same-minute photos go system-first."""
    g = g.assign(
        _t=g.time.replace("", "99:99"),
        _floor=g.on_floor.fillna(g.salesfloor).fillna(-1),
        _fit=g.fit.fillna(-1),
    )
    return g.sort_values(["_t", "_floor", "_fit"], kind="stable")


@dataclass
class Day:
    """One item's snapshots on one day, and what they add up to."""

    dpci: str
    item: str
    date: str
    snaps: pd.DataFrame
    backstocked: int = 0
    first_back: float | None = None
    last_back: float | None = None
    system_fit: float | None = None
    system_floor: float | None = None
    system_on_hand: float | None = None
    real_floor: float | None = None
    real_fit: float | None = None
    real_source: str = ""
    audit_days: float | None = None
    delivered_today: bool | None = None
    corrections: list = field(default_factory=list)
    unlocated: float | None = None
    unlocated_photo: str = ""
    can_scan: str = ""
    back_times: tuple = ("", "")


def summarize_day(dpci, date, g: pd.DataFrame) -> Day:
    """Read one item's day: backstocked, system and real floor, unlocated."""
    g = _ordered(g)
    item = next((i for i in g.item if isinstance(i, str) and i), dpci)
    d = Day(dpci, item, date, g)
    hist = g[g.screen == "history"]
    if hist.audit_days.notna().any():
        d.audit_days = hist.audit_days.dropna().iloc[-1]
    if "delivery_date" in g and hist.delivery_date.notna().any():
        d.delivered_today = hist.delivery_date.dropna().iloc[-1] == date
    if "can_scan" in g:
        d.can_scan = next(
            (str(v).lower() for v in g.can_scan if isinstance(v, str) and v),
            "",
        )

    # in back over the day: item Info "N in back", or a breakout's backroom
    # total
    backs = [
        (r.time, r.in_back if pd.notna(r.in_back) else r.backroom)
        for r in g.itertuples()
        if pd.notna(r.in_back) or pd.notna(r.backroom)
    ]
    if backs:
        d.first_back, d.last_back = backs[0][1], backs[-1][1]
        d.backstocked = int(max(0, max(b for _, b in backs) - d.first_back))
        d.back_times = (backs[0][0], backs[-1][0])

    info = g[g.screen == "info"]
    prev = None
    for r in g.itertuples():
        if r.screen == "info" and pd.notna(r.on_floor):
            if prev is not None:
                rose = r.on_floor > prev.on_floor and r.on_hand == prev.on_hand
                if r.fit != prev.fit and r.on_hand == prev.on_hand:
                    d.corrections.append(
                        ("capacity", prev.fit, r.fit, r.time, r.file)
                    )
                if rose:
                    d.corrections.append(
                        ("on floor", prev.on_floor, r.on_floor, r.time, r.file)
                    )
                    d.real_floor, d.real_source = (
                        r.on_floor,
                        f"you set on floor to {int(r.on_floor)}",
                    )
            if d.real_floor is None or not d.corrections:
                # last snapshot the system produced on its own (before any
                # correction)
                d.system_fit, d.system_floor, d.system_on_hand = (
                    r.fit,
                    r.on_floor,
                    r.on_hand,
                )
            prev = r
        elif r.screen == "breakout" and pd.notna(r.salesfloor):
            d.real_floor, d.real_source = (
                r.salesfloor,
                f"breakout salesfloor {int(r.salesfloor)}",
            )
            if (
                pd.notna(r.fit)
                and d.system_fit is not None
                and r.fit != d.system_fit
            ):
                d.corrections.append(
                    ("capacity", d.system_fit, r.fit, r.time, r.file)
                )
            d.real_fit = r.fit
            if pd.notna(r.on_hand):
                d.system_on_hand = r.on_hand
        elif r.screen == "count" and pd.notna(r.counted):
            d.real_floor, d.real_source = (
                r.counted,
                f"you counted {int(r.counted)}",
            )
    if d.system_fit is None and pd.notna(g.fit).any():
        d.system_fit = g.fit.dropna().iloc[0]
    if not info.empty:
        last = info.iloc[-1]
        if d.system_on_hand is None:
            d.system_on_hand = last.on_hand
        if d.real_fit is None:
            d.real_fit = last.fit
        first = info.iloc[0]
        if (
            pd.notna(first.on_hand)
            and pd.notna(first.on_floor)
            and pd.notna(first.in_back)
        ):
            gap = first.on_hand - first.on_floor - first.in_back
            if gap > 0 and first.on_floor == 0:
                d.unlocated, d.unlocated_photo = gap, first.file
    return d


def flags_for(
    d: Day, delivered_today_default: bool | None = None
) -> list[Flag]:
    """Return every flag one item's day raises.

    Args:
        d: the summarized day.
        delivered_today_default: whether a delivery came today, when the
            photos do not say; None if unknown.
    """
    out = []
    photos = list(d.snaps.file)
    mk = lambda kind, sev, ev, act, units=None: out.append(  # noqa: E731
        Flag(d.dpci, d.item, kind, sev, ev, act, units, photos, d.audit_days)
    )
    back = d.last_back if d.last_back is not None else 0

    # 1. the counts do not add up: what is on the floor + in back exceeds on
    # hand.
    # uses the floor you set when there is one, otherwise the system's own
    # latest floor.
    info = d.snaps[d.snaps.screen == "info"]
    floor_now, source = d.real_floor, d.real_source
    if (
        floor_now is None
        and not info.empty
        and pd.notna(info.iloc[-1].on_floor)
    ):
        floor_now, source = (
            info.iloc[-1].on_floor,
            f"{int(info.iloc[-1].on_floor)} on floor",
        )
    if floor_now is not None and d.system_on_hand is not None:
        missing = int(floor_now + back - d.system_on_hand)
        if missing > 0:
            mk(
                "system on hand too low",
                "high",
                f"{source} + {int(back)} in back = {int(floor_now + back)}, "
                f"but the system says {int(d.system_on_hand)} on hand",
                "Adjust on hand (audit the item) so ordering and district "
                "numbers see the real stock",
                missing,
            )
    for r in d.snaps.itertuples():
        if (
            pd.notna(r.in_back)
            and pd.notna(r.on_hand)
            and r.in_back > r.on_hand
        ):
            mk(
                "in back exceeds on hand",
                "high",
                f"{int(r.in_back)} in back > {int(r.on_hand)} on hand at "
                f"{r.time}",
                "Recount: this can't be true",
                None,
            )
            break

    # 2. backstocked while the system said there was room
    room = None
    if d.system_fit is not None and d.system_floor is not None:
        room = int(d.system_fit - d.system_floor)
    if d.backstocked > 0 and room is not None and room > 0:
        mk(
            "backstocked with room on shelf",
            "high",
            f"you backstocked {d.backstocked} (shelf was full), but the "
            f"system had "
            f"{int(d.system_floor)} on floor of {int(d.system_fit)} fit, "
            f"room for {room}",
            "Check the shelf: the system's on-floor count or capacity is "
            "wrong",
            d.backstocked,
        )

    # 3. capacity evidence (the system's own numbers are used for the first
    # check above; this one needs a number you set or counted)
    caps = [c for c in d.corrections if c[0] == "capacity"]
    if caps:
        old, new = caps[0][1], caps[-1][2]
        mk(
            "capacity was wrong",
            "medium",
            f"fit changed {int(old)} -> {int(new)} the same day",
            f"Confirm {int(new)} against the planogram so it sticks",
            None,
        )
    if (
        d.real_floor is not None
        and d.system_fit is not None
        and d.real_floor > max(d.system_fit, d.real_fit or 0)
    ):
        mk(
            "more fits than capacity",
            "medium",
            f"{d.real_source}, but capacity is {int(d.system_fit)}",
            f"Raise capacity to at least {int(d.real_floor)} (that many "
            f"physically fit)",
            int(d.real_floor),
        )

    # 4. possible premature scan-in
    delivered = (
        d.delivered_today
        if d.delivered_today is not None
        else delivered_today_default
    )
    if d.unlocated and delivered:
        sev, act = (
            "high",
            (
                "Check whether a U-boat was scanned in before it was pushed. "
                "Until it is "
                "pushed, counts and pull lists for this item are off (extra, "
                "unneeded pulls)"
            ),
        )
        if d.can_scan == "no":
            sev, act = (
                "high",
                (
                    "Confirmed: the U-boat couldn't be scanned, so someone "
                    "scanned it in before "
                    "pushing. Push it, then re-check counts before pulling"
                ),
            )
        unlocated_time = (
            d.snaps[d.snaps.file == d.unlocated_photo].time.iloc[0]
            or "first look"
        )
        mk(
            "possible premature scan-in",
            sev,
            "delivered today, but at "
            f"{unlocated_time} "
            f"the system showed 0 on floor and {int(d.first_back or 0)} in "
            f"back, yet "
            f"{int(d.unlocated + (d.first_back or 0))} on hand: "
            f"{int(d.unlocated)} units aren't anywhere",
            act,
            int(d.unlocated),
        )

    # 5. excess backstock / 6. fill
    fit = d.real_fit if d.real_fit is not None else d.system_fit
    if fit and back >= fit:
        mk(
            "excess backstock",
            "medium",
            f"{int(back)} in back is a full shelf or more ({int(fit)} fit)",
            "Review the order quantity / capacity for this item",
            int(back),
        )
    floor = d.real_floor if d.real_floor is not None else d.system_floor
    if fit and floor is not None and back > 0 and floor < fit:
        units = int(min(fit - floor, back))
        if any(f.kind == "backstocked with room on shelf" for f in out):
            pass  # the "room" is not real; the shelf check comes first
        else:
            mk(
                "fill",
                "normal",
                f"{int(floor)} of {int(fit)} on floor, {int(back)} in back",
                f"Fill {units}",
                units,
            )

    # 7. stale count raises priority on everything above
    if d.audit_days is not None and d.audit_days >= 30:
        sev = "high" if d.audit_days >= 90 else "medium"
        mk(
            "stale count",
            sev,
            f"last audit {int(d.audit_days)} days ago",
            "Audit this item next"
            if sev == "high"
            else "Audit when convenient",
            None,
        )
    return out


def run(df: pd.DataFrame, delivered_today_default: bool | None = None):
    """Summarize every (date, DPCI) group and collect their flags.

    Returns:
        (days, flags).
    """
    df = load(df)
    days, flags = [], []
    for (date, dpci), g in df.groupby(["date", "dpci"], sort=True):
        d = summarize_day(dpci, date, g)
        days.append(d)
        flags += flags_for(d, delivered_today_default)
    flags.sort(
        key=lambda f: (
            SEVERITY[f.severity],
            -(f.audit_days or 0),
            f.kind,
            f.item,
        )
    )
    return days, flags


def totals(days, flags) -> dict:
    """Return the headline counts for the report."""
    by = lambda k: [f for f in flags if f.kind == k]  # noqa: E731
    return {
        "items": len({d.dpci for d in days}),
        "items_flagged": len(
            {f.dpci for f in flags if f.kind != "stale count"}
            | {
                f.dpci
                for f in flags
                if f.kind == "stale count" and f.severity == "high"
            }
        ),
        "units_missing_from_on_hand": sum(
            f.units or 0 for f in by("system on hand too low")
        ),
        "units_backstocked": sum(d.backstocked for d in days),
        "units_to_fill": sum(f.units or 0 for f in by("fill")),
        "items_audit_90_plus": len(
            {d.dpci for d in days if (d.audit_days or 0) >= 90}
        ),
        "possible_premature_scan_ins": len(by("possible premature scan-in")),
    }
