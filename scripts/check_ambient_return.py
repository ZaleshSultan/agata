"""Read a single return from the private journal. This tool never supplies sensor events."""

import argparse
import json
import re
import time

from ambient.ipc import directory, owner_id
from ambient.store import Store
from telegram_agata.settings import load_settings
from telegram_agata.state import home


def stage(e):
    return {"type": e.type, "at": e.at}


def matches_rule(rule):
    if not rule or rule["repeat"] or not rule["conditions"].get("after_room_absence"):
        return False
    queries = [
        re.sub(r"\s+[-–—]\s+", " — ", a["query"].strip().casefold())
        for a in rule["actions"]
        if a["type"] == "play_youtube"
    ]
    return queries in (["монеточка — монополия"], ["монеточку — монополия"])


def request_proof(events, prior, request, rule, inward, entered):
    proof = {
        "stages": [*prior, stage(request)],
        "observed": False,
        "rule_id": rule["id"],
        "status": rule["status"],
    }
    if rule["status"] in {"cancelled", "expired", "paused"}:
        return proof
    crossings = [e for e in inward if e.at >= request.at]
    if not crossings:
        return proof
    # The confirmed event identifies the particular crossing even after an unrelated
    # entry or an earlier unconfirmed candidate at this camera.
    by_time = {e.at: e for e in crossings}
    returned = next(
        (
            e
            for e in entered
            if e.data.get("crossed_at") in by_time and e.data["crossed_at"] <= e.at
        ),
        None,
    )
    if returned is None:
        proof["stages"].append(stage(crossings[-1]))
        return proof
    proof["stages"].extend(
        [stage(by_time[returned.data["crossed_at"]]), stage(returned)]
    )
    proof["evidence"] = returned.data.get("evidence", [])
    last = rule.get("last_result") or {}
    completed = [
        e
        for e in events
        if e.type == "automation.completed"
        and e.at >= returned.at
        and e.data.get("event_id") == returned.id
        and e.data.get("rule_id") == rule["id"]
    ]
    actions = last.get("actions") or []
    if (
        len(completed) != 1
        or rule["status"] != "completed"
        or last.get("event_id") != returned.id
        or [a.get("type") for a in actions]
        != ["stop_observation", "greet", "play_youtube"]
        or not all(a.get("ok") is True for a in actions)
    ):
        return proof
    position = actions[2].get("position_seconds")
    if (
        actions[0].get("reason") == "observation_stopped"
        and actions[1].get("reason") == "greeting_spoken"
        and actions[2].get("reason") in {"verified", "playback_verified_audio_unknown"}
        and type(position) in (int, float)
        and position > 0
    ):
        proof["stages"].append(stage(completed[0]))
        proof.update(observed=True, playback_seconds=position)
    return proof


def baseline_proof(events, rules):
    baseline = events[0]
    prior = [stage(baseline)]
    camera = baseline.data.get("camera")
    crossings = [
        e for e in events if e.type == "presence.entry_crossed" and e.source == camera
    ]
    outward = {e.at: e for e in crossings if e.data.get("direction") == "out"}
    left = next(
        (
            e
            for e in events
            if e.type == "owner.left_room"
            and e.data.get("absence_scope") == "room"
            and e.data.get("camera") == camera
            and e.data.get("return_id")
            and e.data.get("crossed_at") in outward
            and e.data["crossed_at"] <= e.at
        ),
        None,
    )
    if left is None:
        if outward:
            prior.append(stage(outward[max(outward)]))
        return {"stages": prior, "observed": False}
    prior.extend([stage(outward[left.data["crossed_at"]]), stage(left)])
    cycle = left.data["return_id"]
    # A new absence ends this trial even if no new baseline was requested. Raw
    # crossing events carry no return_id, so bound them before reporting progress.
    next_absence = next(
        (
            e.at
            for e in events
            if e.at >= left.at
            and e.type in {"owner.left_room", "owner.left_home"}
            and e.data.get("return_id") not in {None, cycle}
        ),
        float("inf"),
    )
    inward = [
        e
        for e in crossings
        if e.data.get("direction") == "in" and left.at <= e.at < next_absence
    ]
    entered = [
        e
        for e in events
        if e.type == "owner.entered_room"
        and left.at <= e.at < next_absence
        and e.data.get("camera") == camera
        and e.data.get("return_id") == cycle
        and e.data.get("phone_at")
    ]
    proofs = []
    for request in events:
        if (
            request.type != "ambient.rule_requested"
            or request.source != "telegram"
            or not left.at <= request.at < next_absence
            or request.data.get("return_id") != cycle
        ):
            continue
        rule = rules.get(request.data.get("rule_id"))
        if matches_rule(rule):
            proofs.append(request_proof(events, prior, request, rule, inward, entered))
    return max(
        proofs,
        key=lambda p: (
            p["observed"],
            p["status"] not in {"cancelled", "expired", "paused"},
            len(p["stages"]),
            p["stages"][-1]["at"],
        ),
        default={"stages": prior, "observed": False},
    )


def inspect_return(store, owner, since):
    events = store.events(since, 10000)
    starts = [
        i for i, e in enumerate(events) if e.type == "presence.baseline_confirmed"
    ]
    if not starts:
        return {"stages": [], "observed": False}
    with store.db() as db:
        rules = {r["id"]: r for r in store.rules(db, str(owner))}
    ends = [*starts[1:], len(events)]
    trials = [
        baseline_proof(events[start:end], rules)
        for start, end in zip(starts, ends, strict=True)
    ]
    latest = trials[-1]
    previous = [
        {"rule_id": p["rule_id"], "completed_at": p["stages"][-1]["at"]}
        for p in trials[:-1]
        if p["observed"]
    ]
    if previous:
        latest["earlier_completed"] = previous
    return latest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--since",
        type=float,
        required=True,
        help="Unix time immediately before the owner's trial",
    )
    parser.add_argument(
        "--wait", type=int, default=0, choices=range(901), metavar="SECONDS"
    )
    args = parser.parse_args()
    load_settings()
    owner = owner_id()
    try:
        store = Store(directory(home(), owner), read_only=True)
    except (OSError, RuntimeError, ValueError) as exc:
        parser.exit(2, f"Локальный журнал недоступен ({exc}).\n")
    deadline = time.monotonic() + args.wait
    previous = None
    while True:
        result = inspect_return(store, owner, args.since)
        if result != previous:
            print(json.dumps(result, ensure_ascii=False), flush=True)
            previous = result
        if result["observed"] or time.monotonic() >= deadline:
            break
        time.sleep(1)
