"""Cumulative M1 spend ledger (PLAN_M1 §8 B3 + audit note): ONE file on the Mac, re-checked before every launch.
Every boot is an entry; an open entry counts its full reservation until it is closed with the measured uptime.
usage: python ledger.py remaining | open --instance ID --price P --reserve USD --note TXT | close --uptime-s S | show
"""
import argparse, datetime as dt, json, os, sys

PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ledger.json")


def load():
    return json.load(open(PATH)) if os.path.exists(PATH) else {"cap_usd": 60.0, "entries": []}


def save(L):
    tmp = PATH + ".tmp"; json.dump(L, open(tmp, "w"), indent=1); os.replace(tmp, PATH)


def spent(L):
    return sum(e["actual_usd"] if e.get("actual_usd") is not None else e["reserved_usd"] for e in L["entries"])


def main():
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("remaining"); sub.add_parser("show")
    o = sub.add_parser("open"); o.add_argument("--instance", required=True); o.add_argument("--price", type=float, required=True)
    o.add_argument("--reserve", type=float, required=True); o.add_argument("--note", default="")
    c = sub.add_parser("close"); c.add_argument("--uptime-s", type=float, required=True); c.add_argument("--margin-s", type=float, default=300)
    c.add_argument("--instance", default=None)
    rz = sub.add_parser("raise"); rz.add_argument("--instance", required=True); rz.add_argument("--to", type=float, required=True)
    a = ap.parse_args(); L = load()
    if a.cmd == "remaining":
        print(f"{L['cap_usd'] - spent(L):.2f}")
    elif a.cmd == "show":
        print(json.dumps(L, indent=1)); print(f"spent {spent(L):.2f} / cap {L['cap_usd']:.2f}")
    elif a.cmd == "open":
        if any(e.get("actual_usd") is None and e["instance"] == a.instance for e in L["entries"]):
            sys.exit(f"ledger already has an open entry for {a.instance}: close it first")
        if a.reserve > L["cap_usd"] - spent(L) + 1e-9:
            sys.exit(f"reservation {a.reserve:.2f} exceeds remaining {L['cap_usd'] - spent(L):.2f}")
        L["entries"].append({"opened_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), "instance": a.instance,
                             "price_per_h": a.price, "reserved_usd": round(a.reserve, 2), "actual_usd": None, "note": a.note})
        save(L); print(f"opened; remaining after reservation {L['cap_usd'] - spent(L):.2f}")
    elif a.cmd == "raise":
        e = next((e for e in reversed(L["entries"]) if e.get("actual_usd") is None and e["instance"] == a.instance), None)
        if e is None: sys.exit("no open entry for " + a.instance)
        extra = a.to - e["reserved_usd"]
        if extra > L["cap_usd"] - spent(L) + 1e-9: sys.exit(f"raise by {extra:.2f} exceeds remaining {L['cap_usd'] - spent(L):.2f}")
        e["reserved_usd"] = round(max(e["reserved_usd"], a.to), 2); save(L); print(f"{a.instance} reserved {e['reserved_usd']}")
    elif a.cmd == "close":
        e = next((e for e in reversed(L["entries"]) if e.get("actual_usd") is None and (a.instance is None or e["instance"] == a.instance)), None)
        if e is None: sys.exit("no open entry")
        # uptime at fetch + margin for the tail until shutdown; never above the reservation the watcher enforces
        e["uptime_s"] = a.uptime_s
        e["actual_usd"] = round(min(e["reserved_usd"], (a.uptime_s + a.margin_s) / 3600 * e["price_per_h"]), 2)
        e["closed_utc"] = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
        save(L); print(f"closed at ${e['actual_usd']}; spent {spent(L):.2f}, remaining {L['cap_usd'] - spent(L):.2f}")


if __name__ == "__main__":
    main()
