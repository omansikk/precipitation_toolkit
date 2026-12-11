"""Lossless projection onto the bounded native sectional solver interface."""
from dataclasses import dataclass

from .schema import PHASES, RATES, STATE, clock, event_key, number

ZERO = (0.,) * len(STATE)
CAPABILITIES = {
    "regime": "fed_batch", "reactor": "stirred_tank", "clock": "feed_start",
    "temperature_K": 333.15, "composition": (.8, .1, .1),
    "cutoff": "constant feed from time zero then zero",
    "phases": ("pre_sample", "withdrawal", "diagnostic_cutoff", "post_sample", "end"),
    "seed": "empty", "overflow": False, "time_uncertainty": False,
    "maximum_end_s": 86400, "maximum_events": 200,
}


class ScheduleError(ValueError):
    def __init__(self, category, detail):
        super().__init__(detail)
        self.category = category


def require(condition, detail, category="unsupported_capability"):
    if not condition:
        raise ScheduleError(category, detail)


def fields(record, names):
    missing = [key for key in names if record[key] == ""]
    require(not missing, f"{record['id']}: missing {', '.join(missing)}", "missing_forcing")
    return tuple(number(record[key]) for key in names)


@dataclass(frozen=True)
class Schedule:
    run_id: str
    initial: tuple
    feed: tuple
    pH: float
    cutoff: float
    end: float
    events: tuple
    table: tuple
    keys: tuple


def project(data, run_id):
    """Call after canonical validation. No timestamps or inputs are interpolated."""
    run = next(r for r in data["runs"] if r["id"] == run_id)
    get = lambda table: [r for r in data[table] if r["run_id"] == run_id]
    initial, segments, events = (get(t) for t in ("initial", "segments", "events"))
    require(initial and segments and events, "Initial charge, forcing segments and events required", "missing_forcing")
    require(len(initial) == 1 and len(segments) == 2, "One initial charge and exactly feed/hold segments required")
    require(all(run[c] for c in ("regime", "reactor", "clock_origin")), "Reactor, regime and clock origin required", "missing_forcing")
    require((run["regime"], run["reactor"], run["clock_origin"]) ==
            ("fed_batch", "stirred_tank", "feed_start"), "Require stirred_tank/fed_batch with feed_start clock")
    require(fields(run, ("ni_fraction", "mn_fraction", "co_fraction")) == (.8, .1, .1),
            "Native composition fixed at 0.8/0.1/0.1")
    require(fields(run, ("seed_mass_kg",)) == (0.,) and not run["seed_psd_id"], "Native initial population is empty")
    for record in [run, *initial, *segments, *events]:
        require(record["role"] in {"forcing", "assumption"} and record["source_id"] and record["locator"],
                f"{record['id']}: require explicit forcing or assumption lineage", "missing_forcing")

    z = fields(initial[0], STATE)
    suspension, = fields(initial[0], ("suspension_m3",))
    require(min(z) >= 0 and min(z[-2:]) > 0 and suspension == z[-2],
            "Empty state requires positive liquid and solvent, and suspension equals liquid")
    require(all(s["start_hex"] and s["stop_hex"] for s in segments), "Segment clocks required", "missing_forcing")
    feed, hold = sorted(segments, key=lambda s: clock(s["start_hex"]))
    cutoff, end = clock(feed["stop_hex"]), clock(hold["stop_hex"])
    require(clock(feed["start_hex"]) == 0 and clock(hold["start_hex"]) == cutoff
            and 0 < cutoff < end <= CAPABILITIES["maximum_end_s"], "Require contiguous feed and hold, ending by 24 h")
    rates = fields(feed, RATES)
    require(min(rates) >= 0 and rates[-2] > 0 and rates[-1] > 0 and fields(hold, RATES) == ZERO,
            "Feed needs positive liquid and solvent rates, followed by zero rates")
    require(all(abs(a - f*sum(rates[:3])) <= 1e-12*sum(rates[:3])
                for a, f in zip(rates[:3], (.8, .1, .1), strict=True)),
            "Metal feed must match native composition")
    require(rates[4] >= 0 and abs(rates[4] - sum(rates[:3])) <= 1e-12*sum(rates[:3]),
            "Native feed uses formal metal sulfates")
    pH, temperature, overflow = fields(feed, ("pH", "temperature_K", "overflow_m3_s"))
    require(temperature == 333.15 and 10.4 <= pH <= 11 and overflow == 0 and
            fields(hold, ("pH", "temperature_K", "overflow_m3_s")) == (pH, temperature, 0.),
            "Require fixed 333.15 K, fixed pH 10.4–11, and explicitly zero overflow")
    require(len(events) <= CAPABILITIES["maximum_events"], "Event count exceeds bounded adapter limit")
    require(all(e["time_hex"] and e["order"] for e in events), "Exact clocks and phase order required", "missing_forcing")
    require(not any(e["time_uncertainty_s"] for e in events), "Uncertain clocks are intake-only")
    events.sort(key=lambda e: (clock(e["time_hex"]), PHASES[e["phase"]]))
    by_time = {}
    for e in events:
        t = clock(e["time_hex"])
        require(0 < t <= end and e["phase"] in CAPABILITIES["phases"], "Unsupported event clock or phase")
        phases = by_time.setdefault(t, {})
        require(e["phase"] not in phases, "Duplicate phase")
        phases[e["phase"]] = e

    require([t for t, p in by_time.items() if "end" in p] == [end], "Exactly one End on hold-end clock")
    require([t for t, p in by_time.items() if "diagnostic_cutoff" in p] == [cutoff],
            "Exactly one separate diagnostic cutoff on feed-stop clock")
    require(set(by_time[end]) == {"end"}, "The terminal clock is reserved for End")
    table, keys = [], []
    previous, conservative_liquid = 0., z[-2]
    checkpoints = set(range(0, int(end)+1, 900)) | set(by_time)
    # Each row integrates the interval since the preceding row, then reports, then draws.
    for t in sorted(checkpoints):
        p = by_time.get(t, {})
        active = rates if previous < cutoff else ZERO
        conservative_liquid += active[-2]*(t-previous)
        previous = t
        pre = p.get("pre_sample") or p.get("end")
        draw = 0.
        if "withdrawal" in p:
            draw, = fields(p["withdrawal"], ("draw_m3",))
            require(pre is not None and 0 < draw < conservative_liquid,
                    "Require matching pre-sample and draw below conservative liquid bound")
            require(pre["sample_id"] == p["withdrawal"]["sample_id"], "Draw sample ID must match pre-sample")
            conservative_liquid -= draw

        table.append((t, draw, len(keys) if pre else -1, *active))
        if pre:
            keys.append(event_key(pre))

        if "post_sample" in p:
            post = p["post_sample"]
            require(draw > 0 and post["sample_id"] == pre["sample_id"], "Post-sample requires matching draw")
            table.append((t, 0., len(keys), *ZERO))
            keys.append(event_key(post))

    return Schedule(run_id, z, rates, pH, cutoff, end, tuple(events), tuple(table), tuple(keys))
