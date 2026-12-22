"""The frozen driver's weak points: kinds of scene where it fails most, found in the study's logs, then checked on new
scenes. An exploratory analysis added after the study (LOG.md, 2026-12-02); docs/DESIGN.md's preregistered
analyses do not include it.

    .venv\\Scripts\\python.exe -m scripts.weak_points find              # zones -> reports/weak_points.json
    .venv\\Scripts\\python.exe -m scripts.weak_points confirm --check   # 8 scenes per zone into runs/weak_points_check
    .venv\\Scripts\\python.exe -m scripts.weak_points confirm           # PER_ZONE new scenes per zone, resumable
    .venv\\Scripts\\python.exe -m scripts.weak_points report            # reports/WEAK_POINTS.md, the list in French

**find.** The study's uniform scenes, those of the random-search runs and of RQ4's random arm, have θ drawn uniformly,
so their failure rates are unbiased (the adversaries' scenes are not: they crowd where failures are). Each scene is
described by binned features (``features``). There is one zone per TARGET: any valid failure, then valid collisions,
off-road exits and stuck episodes. For a target, a candidate zone is a combination of 1 to MAX_TERMS feature values
holding at least MIN_SCENES scenes and MIN_HITS target failures, in which every term earns its place: the zone's 95%
Wilson lower bound for the target rate is above the rate of the same zone without that term. This keeps a third,
noise term from riding on two strong ones. Candidates are ranked by Wilson lower bound over the target's base rate,
and the first one that shares at most MAX_OVERLAP of its scenes with every zone already picked becomes the target's
zone. Zones, base rates and the confirmation rule are written to reports/weak_points.json before any confirmation
scene runs, and ``find`` refuses to change them once confirmation has started.

**confirm.** For each zone, PER_ZONE scenes drawn uniformly inside it (θ uniform, redrawn until its features match), on
distinct map seeds of the "probe" split, which no earlier run used. They are evaluated as the search runs were: the
frozen SUT, a replay when it fails, and the reference drivers. Logs go to runs/weak_points/z<k>/ in the search runs'
format. A zone is confirmed when its target failures on these scenes exceed the target's base rate by a one-sided
exact binomial test at ALPHA / number of zones (Bonferroni).
"""
from __future__ import annotations

import argparse
from itertools import combinations
import sys

import numpy as np

from avtest import scenario as sc, seeds
from avtest.records import JsonlLog, ROOT, read_json, write_json
from avtest.stats import wilson

UNIFORM = ("runs/search/random_s*", "runs/rq4/random_s*")
TARGETS = ("any", "collision", "offroad", "stuck")
PER_ZONE, CHECK_PER_ZONE = 300, 8
MAX_TERMS, MIN_SCENES, MIN_HITS, MAX_OVERLAP = 2, 150, 8, 0.5
ALPHA = 0.05
PROBE_PANEL_SEED = 2026
ZONE_FILE = ROOT / "reports/weak_points.json"
OUTCOMES_FR = {"any": "échecs", "offroad": "sorties de route", "collision": "collisions", "stuck": "blocages",
               "timeout": "temps écoulé"}


def thirds(x: float, low: float, high: float, names: tuple) -> str:
    return names[min(int(3 * (x - low) / (high - low)), 2)]


def features(values: dict, tier: str) -> dict[str, str]:
    """A scene's binned features, in the words the report uses. Continuous values in thirds of their range, as in the
    failure-cell grid (avtest.scenario.cell); the braking lead's intensity and relative speed only for that event."""
    event = values["event"]
    out = {
        "curves": f"{sum(block == 'C' for block in values['map'])} virage(s) sur 3 tronçons",
        "width": thirds(values["lane_width"], 3.0, 4.0,
                        ("voies de 3,0 à 3,3 m", "voies de 3,3 à 3,7 m", "voies de 3,7 à 4,0 m")),
        "traffic": thirds(values["traffic_density"], 0.0, sc.TIERS[tier]["max_traffic"],
                          ("trafic faible", "trafic moyen", "trafic dense")),
        "lanes": f"{values['lane_num']} voies",
        "event": ("véhicule de tête qui freine" if event == "lead_brake" else
                  "voiture en panne sur notre voie" if values["event_lane"] == "same" else
                  "voiture en panne sur une autre voie"),
        "ahead": thirds(values["event_ahead_m"], *sc.AHEAD_M[event],
                        ("événement proche", "événement à mi-distance", "événement lointain")),
        "trigger": thirds(values["event_trigger_s"], 3.0, 15.0,
                          ("déclenché tôt", "déclenché à mi-parcours", "déclenché tard")),
    }
    if event == "lead_brake":
        out["intensity"] = thirds(values["brake_decel_mps2"], 2.0, 6.0,
                                  ("freinage léger", "freinage moyen", "freinage fort"))
        out["rel_speed"] = thirds(values["event_rel_speed_mps"], -4.0, 2.0,
                                  ("tête nettement plus lente", "tête un peu plus lente", "tête aussi rapide ou plus"))
    return out


def in_zone(feats: dict, zone: list) -> bool:
    return all(feats.get(key) == value for key, value in zone)


def hit(row: dict, target: str) -> bool:
    """A valid failure of the target's kind ("any": every valid failure)."""
    return bool(row["valid_failure"]) and (target == "any" or row["outcome"] == target)


def load_rows(patterns=UNIFORM) -> list[dict]:
    rows = []
    for pattern in patterns:
        for folder in sorted(ROOT.glob(pattern)):
            rows += JsonlLog(folder / "evaluations.jsonl").read()
    return rows


def find_zones(rows: list[dict], targets=TARGETS, min_scenes: int = MIN_SCENES, min_hits: int = MIN_HITS) -> dict:
    """One zone per target (module docstring), with the target's base rate and the zone's figures in the logs."""
    feats = [features(r["values"], r["tier"]) for r in rows]
    members: dict[tuple, list[int]] = {(): list(range(len(rows)))}
    for i, f in enumerate(feats):
        items = sorted(f.items())
        for k in range(1, MAX_TERMS + 1):
            for combo in combinations(items, k):
                members.setdefault(combo, []).append(i)
    picked, bases = [], {}
    for target in targets:
        hits = np.array([hit(r, target) for r in rows])
        base = float(hits.mean())
        bases[target] = {"rate": base, "hits": int(hits.sum()), "scenes": len(rows)}
        rate = {combo: hits[idx].mean() for combo, idx in members.items()}
        candidates = []
        for combo, idx in members.items():
            n, k = len(idx), int(hits[idx].sum())
            if not combo or n < min_scenes or k < min_hits:
                continue
            low, high = wilson(k, n)
            if all(low > rate[tuple(t for t in combo if t != term)] for term in combo):
                candidates.append((low / base, len(combo), combo, idx, k, (low, high)))
        candidates.sort(key=lambda c: (-c[0], c[1]))
        for lift_low, _, combo, idx, k, interval in candidates:
            scenes = set(idx)
            if all(len(scenes & p["_idx"]) <= MAX_OVERLAP * len(scenes) for p in picked):
                outcomes = [rows[i]["outcome"] for i in idx if rows[i]["valid_failure"]]
                picked.append({"target": target, "zone": [list(t) for t in combo], "scenes": len(idx), "hits": k,
                               "rate": k / len(idx), "wilson": list(interval), "lift": k / len(idx) / base,
                               "lift_low": lift_low, "valid_failures": len(outcomes),
                               "outcomes": {o: outcomes.count(o) for o in sorted(set(outcomes))}, "_idx": scenes})
                break
    for z in picked:
        del z["_idx"]
    return {"base": bases, "zones": picked}


def zone_thetas(zone: list, tier: str, count: int, seed: int) -> np.ndarray:
    """``count`` θ drawn uniformly inside ``zone``: uniform θ, kept when its decoded scene's features match."""
    rng, out = np.random.default_rng(seed), []
    while len(out) < count:
        theta = sc.sample(rng, 1)[0]
        if in_zone(features(sc.decode(theta, 0, tier).values, tier), zone):
            out.append(theta)
    return np.asarray(out)


def binomial_tail(k: int, n: int, p: float) -> float:
    """P(X >= k) for X ~ Binomial(n, p): the one-sided exact test against the base rate."""
    from scipy.stats import binom
    return float(binom.sf(k - 1, n, p))


def words(zone: list) -> str:
    return " + ".join(value for _, value in zone)


def cmd_find(args) -> None:
    rows = load_rows()
    found = find_zones(rows)
    found.update(tier=rows[0]["tier"], per_zone=PER_ZONE, alpha=ALPHA, split="probe",
                 probe_panel_seed=PROBE_PANEL_SEED, sources=list(UNIFORM),
                 rule=f"zone confirmed if P(X >= target failures | Binomial(per_zone, target base rate)) < "
                      f"{ALPHA} / number of zones")
    if (ROOT / "runs/weak_points").exists() and ZONE_FILE.exists() and read_json(ZONE_FILE)["zones"] != found["zones"]:
        raise SystemExit("confirmation has started with the zones in reports/weak_points.json; not overwriting")
    write_json(ZONE_FILE, found)
    for target, b in found["base"].items():
        print(f"base {target}: {b['rate']:.2%} ({b['hits']}/{b['scenes']})")
    for i, z in enumerate(found["zones"], 1):
        print(f"z{i} [{z['target']}] {words(z['zone'])}: {z['rate']:.1%} ({z['hits']}/{z['scenes']}), "
              f"x{z['lift']:.1f}, Wilson low x{z['lift_low']:.2f}")
    print(f"wrote {ZONE_FILE}")


def cmd_confirm(args) -> None:
    from avtest.drivers import qualified_sut
    from avtest.evaluate import Evaluator
    plan = read_json(ZONE_FILE)
    per_zone = CHECK_PER_ZONE if args.check else plan["per_zone"]
    out_root = ROOT / ("runs/weak_points_check" if args.check else "runs/weak_points")
    sut, q = qualified_sut(ROOT)
    if q["tier"] != plan["tier"]:
        raise SystemExit(f"the qualified SUT is on {q['tier']}, the zones on {plan['tier']}")
    zones = plan["zones"]
    map_seeds = seeds.panel_seeds("probe", len(zones) * plan["per_zone"], plan["probe_panel_seed"])
    with Evaluator(sut, plan["tier"], workers=args.workers) as evaluator:
        for i, z in enumerate(zones):
            out = out_root / f"z{i + 1}"
            config = {"method": "weak_point", "target": z["target"], "zone": z["zone"], "tier": plan["tier"],
                      "budget": per_zone, "split": "probe", "sut_sha256": q["model_sha256"]}
            if (out / "config.json").exists() and read_json(out / "config.json") != config:
                raise SystemExit(f"{out} was started with other settings")
            write_json(out / "config.json", config)
            thetas = zone_thetas(z["zone"], plan["tier"], per_zone, seed=plan["probe_panel_seed"] + i + 1)
            zone_seeds = map_seeds[i * plan["per_zone"]:i * plan["per_zone"] + per_zone]
            log = JsonlLog(out / "evaluations.jsonl")
            rows = log.read()
            for start in range(len(rows), per_zone, args.workers):
                batch = thetas[start:start + args.workers]
                new = evaluator.evaluate(batch, zone_seeds[start:start + len(batch)], split="probe")
                for j, r in enumerate(new):
                    r.update(index=start + j, method="weak_point", zone=f"z{i + 1}", split="probe",
                             cell=list(sc.cell(batch[j], plan["tier"])))
                log.extend(new)
                rows += new
                if len(rows) % 100 < args.workers:
                    print(f"z{i + 1}: {len(rows)}/{per_zone} scenes, {sum(hit(r, z['target']) for r in rows)} "
                          f"target failures", flush=True)
            write_json(out / "done.json", {"evaluations": per_zone})
            print(f"z{i + 1} done: {sum(hit(r, z['target']) for r in rows)}/{per_zone} {z['target']} failures",
                  flush=True)


def pct(x: float, digits: int = 1) -> str:
    return f"{100 * x:.{digits}f}".replace(".", ",") + " %"


def num(x: float, digits: int = 1) -> str:
    return f"{x:.{digits}f}".replace(".", ",")


def of(kind: str) -> str:
    return f"d'{kind}" if kind[0] in "aeéiou" else f"de {kind}"


def pvalue(p: float) -> str:
    """A p-value the French way: 0,15 or 1,1·10⁻⁷."""
    if p >= 0.001:
        return f"{p:.2g}".replace(".", ",")
    mantissa, exponent = f"{p:.1e}".split("e")
    return mantissa.replace(".", ",") + "·10" + str(int(exponent)).translate(str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹"))


def cmd_report(args) -> None:
    plan = read_json(ZONE_FILE)
    zones, alpha = plan["zones"], plan["alpha"] / len(plan["zones"])
    base_all = plan["base"]["any"]
    lines = ["# Points faibles du conducteur gelé (analyse exploratoire, générée par scripts/weak_points.py)", "",
             f"Taux de référence : {pct(base_all['rate'])} de défaillances valides sur "
             + f"{base_all['scenes']:,} scènes ".replace(",", " ") +
             "tirées uniformément (recherche aléatoire et bras aléatoire de RQ4), dont "
             + ", ".join(f"{pct(plan['base'][t]['rate'], 2)} {of(OUTCOMES_FR[t])}" for t in TARGETS[1:]) + ".", "",
             f"Règle de confirmation, fixée avant les scènes nouvelles : {plan['per_zone']} scènes nouvelles par zone, "
             f"et une zone est confirmée si un test binomial exact unilatéral contre le taux de référence donne "
             f"p < 0,05 / {len(zones)} = {num(alpha, 4)}.", ""]
    for i, z in enumerate(zones, 1):
        base = plan["base"][z["target"]]["rate"]
        kind = OUTCOMES_FR[z["target"]]
        line = (f"- **{kind.capitalize()} : {words(z['zone'])}.** Dans les journaux : {pct(z['rate'])} {of(kind)} "
                f"({z['hits']} sur {z['scenes']} scènes), soit {num(z['lift'])} fois le taux de référence de "
                f"{pct(base, 2)}")
        folder = ROOT / f"runs/weak_points/z{i}"
        rows = JsonlLog(folder / "evaluations.jsonl").read() if (folder / "evaluations.jsonl").exists() else []
        if rows:
            k, n = sum(hit(r, z["target"]) for r in rows), len(rows)
            low, high = wilson(k, n)
            p = binomial_tail(k, n, base)
            done = (folder / "done.json").exists()
            verdict = ("confirmé" if p < alpha else "non confirmé") if done else f"en cours, {n} scènes"
            line += (f". Sur {n} scènes nouvelles : {pct(k / n)} [{pct(low)} ; {pct(high)}], soit {num(k / n / base)} "
                     f"fois le taux de référence, p = {pvalue(p)} : **{verdict}**.")
        else:
            line += ". Pas encore vérifié sur des scènes nouvelles."
        lines.append(line)
    (ROOT / "reports/WEAK_POINTS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    sys.stdout.reconfigure(errors="replace")              # Windows consoles lack some characters
    print("\n".join(lines))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("find")
    c = sub.add_parser("confirm")
    c.add_argument("--workers", type=int, default=4)
    c.add_argument("--check", action="store_true", help=f"{CHECK_PER_ZONE} scenes per zone into runs/weak_points_check")
    sub.add_parser("report")
    args = p.parse_args()
    {"find": cmd_find, "confirm": cmd_confirm, "report": cmd_report}[args.command](args)


if __name__ == "__main__":
    main()
