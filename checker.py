"""Checks a produced song against every rule marked `enforced: true` in the SOP files."""
from __future__ import annotations

from collections import defaultdict

from producer import guitar_voicing, note_num


def _enforced(sops: dict) -> set[str]:
    ids = set()
    for doc in sops.values():
        stack = [doc]
        while stack:
            x = stack.pop()
            if isinstance(x, dict):
                if x.get("enforced") is True and "id" in x:
                    ids.add(x["id"])
                stack.extend(x.values())
            elif isinstance(x, list):
                stack.extend(x)
    return ids


def check(song: dict, sops: dict) -> list[dict]:
    notes = song["notes"]
    chords = song["bar_chords"]
    scale = {(song["tonic"] + s) % 12 for s in sops["theory"]["scales"][song["mode"]]}
    by = defaultdict(list)
    for n in notes:
        by[n.part].append(n)
    mel, lh, gtr, drm = by["melody"], by["piano_lh"], by["guitar"], by["drums"]
    res: list[dict] = []

    def rule(rid: str, ok: bool, detail: str = ""):
        res.append({"rule": rid, "ok": bool(ok), "detail": detail})

    pitched = mel + lh + gtr
    bad = [n for n in pitched if n.pitch % 12 not in scale]
    rule("in_key", not bad, f"{len(bad)} notes outside the key" if bad else "all notes in key")
    dims = [i for i, c in enumerate(chords) if c["quality"] == "dim"]
    rule("no_diminished", not dims, f"bars {dims}" if dims else "")
    strong = []  # the melody note sounding on beat 1 or 3 of each bar
    for n in mel:
        for beat in range(int(n.start // 8) * 8, int(n.start + n.dur) + 1, 4):
            if n.start <= beat < n.start + n.dur:
                strong.append((n, beat // 8))
    hits = [n for n, b in strong if n.pitch % 12 in chords[b]["tones"]]
    target = next(r["target"] for r in sops["theory"]["rules"] if r["id"] == "melody_on_chord_tones")
    ratio = len(hits) / len(strong) if strong else 1.0
    rule("melody_on_chord_tones", ratio >= target, f"{ratio:.0%} of melody notes sounding on beats 1/3 (target {target:.0%})")
    gbars = defaultdict(set)
    for n in gtr:
        gbars[n.bar].add(n.pitch % 12)
    off = [b for b, pcs in gbars.items() if not pcs <= set(chords[b]["tones"])]
    rule("chord_change_on_bar", not off, f"bars {off}" if off else "one chord per bar")
    rule("end_on_tonic", chords[-1]["degree"] == 1, chords[-1]["name"])

    rh = sops["piano"]["right_hand"]["range"]
    lo, hi = note_num(rh["low"]), note_num(rh["high"])
    rule("rh_range", all(lo <= n.pitch <= hi for n in mel), f"{rh['low']}-{rh['high']}")
    ov = sum(1 for a, b in zip(sorted(mel, key=lambda n: n.start), sorted(mel, key=lambda n: n.start)[1:]) if a.start + a.dur > b.start)
    rule("rh_one_line", ov == 0, f"{ov} overlapping notes" if ov else "")
    lr = sops["piano"]["left_hand"]["range"]
    rule("lh_range", all(note_num(lr["low"]) <= n.pitch <= note_num(lr["high"]) for n in lh), f"{lr['low']}-{lr['high']}")
    groups = defaultdict(list)
    for n in lh:
        groups[n.start].append(n.pitch)
    muddy = [t for t, ps in groups.items() for a in ps for b in ps if a < b and a < 48 and b - a < 7]
    rule("lh_no_low_thirds", not muddy, f"{len(muddy)} close intervals below C3" if muddy else "")
    roots_bad = [n.bar for n in lh if n.pos == 0 and n.pitch == min(groups[n.start]) and n.pitch % 12 != chords[n.bar]["root"]]
    rule("lh_root_on_one", not roots_bad, f"bars {sorted(set(roots_bad))}" if roots_bad else "")
    rule("lh_below_melody", (max(n.pitch for n in lh) < min(n.pitch for n in mel)) if (mel and lh) else True, "")

    strums = defaultdict(list)
    for n in gtr:
        strums[(n.start, n.extra["strum"])].append(n)
    multi = [k for k, ns in strums.items() if len({n.extra["string"] for n in ns}) != len(ns) or len(ns) > 6]
    rule("gtr_one_note_per_string", not multi, "")
    barres = [n.extra["barre"] for n in gtr] or [0]
    rule("gtr_fret_limit", max(barres) <= 9, f"highest barre fret {max(barres)}")
    spans = [0]
    for b, c in enumerate(chords if gtr else []):
        f = [x[1] for x in guitar_voicing(dict(c, tones=set(c["tones"])), sops) if x[1] > 0]
        spans.append(max(f) - min(f) if f else 0)
    rule("gtr_stretch", max(spans) <= 4, f"widest chord {max(spans)} frets")
    wrong = [n for n in gtr if n.pitch % 12 not in chords[n.bar]["tones"]]
    rule("gtr_chord_tones_only", not wrong, f"{len(wrong)} notes" if wrong else "")

    kit = sops["drums"]["kit"]
    hook_bars = sorted({n.bar for n in drm if n.section == "hook"})
    hits = defaultdict(set)
    for n in drm:
        hits[(n.bar, n.pitch)].add(n.pos)
    no_back = [b for b in hook_bars if not {2, 6} <= hits[(b, kit["snare"])]]
    rule("dr_backbeat", not no_back, f"bars {no_back}" if no_back else "snare on 2 and 4 in every hook bar")
    no_kick = [b for b in hook_bars if 0 not in hits[(b, kit["kick"])]]
    rule("dr_kick_on_one", not no_kick, f"bars {no_kick}" if no_kick else "")
    gaps = []
    for b in hook_bars:
        covered = hits[(b, kit["hihat_closed"])] | hits[(b, kit["crash"])] | hits[(b, kit["snare"])]
        if not set(range(8)) <= covered:
            gaps.append(b)
    rule("dr_steady_hats", not gaps, f"bars {gaps}" if gaps else "")

    # rules about an instrument that isn't in the song are reported as not applicable
    absent = {"lh_": not lh, "gtr_": not gtr, "dr_": not drm, "chord_change_on_bar": not gtr}
    for r in res:
        if any(r["rule"].startswith(k) and gone for k, gone in absent.items()):
            r["ok"], r["detail"], r["skipped"] = True, "instrument not in the song", True
    wanted = _enforced(sops)
    return [r for r in res if r["rule"] in wanted]
