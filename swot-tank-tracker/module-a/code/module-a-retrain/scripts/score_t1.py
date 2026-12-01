r"""T1, the prospective storage test of PROTOCOL-6 (part 1, fixed 5 Nov 2026; amendment 1, 1 Dec 2026), and its
step 1 rule (C1 against I).

Written and tried on development data on 7 Nov 2026; changed on 1 Dec 2026 for amendment 1, after an outside review
(DEV-6.md). Both times before any window pass was measured. As PROTOCOL-6 says:
- reservoirs: run 5's 103 (checked: one areas file each); evaluation dates: passes from 1 Nov 2026 to 31 Jan 2027 on
  the reservoir's main orbit (27, except Tabbowa 19 and Thumpankerny 121; checked), scored only when no radar gap pixel
  lies inside the outline in VV and VH (radar_gap_pixels_both == 0, an exact count);
- curves: fitted once per reservoir on all history passes to 31 Oct 2026 (radar gap at most 5%, storage within 2
  days, as rule 3), on run 5's out-of-fold areas; never refitted. I uses today's line (L0); C1 uses PROTOCOL-CURVE's
  choice (L4c: the hinged line with the upper segment at least as steep as the lower, capped). The history table must
  end by 31 Oct 2026 (checked);
- the truth: the department's status sheets saved by water-data-logger (reservoir-status/major and /medium),
  effective storage against rule 3's capacity. The sheet of a day is the file saved for that day; its day must agree
  with the sheet (a one-date "Update Date" equal to it; a week "Update Date" containing it, with the latest reading
  "Date" equal to it), otherwise the scorer stops. When a reservoir has no usable value that day: the mean of the day
  before and the day after if both exist, else the one that exists, else the date is not scored (status sheets only);
- error at a reservoir: the median absolute error over its scored dates, % of capacity; reservoirs with fewer than 3
  scored dates are left out for every pipeline and named with the reason;
- baselines: seasonal (median history-pass storage within 15 days of the same day of the year, else the median of
  all history-pass storage) and no model (the median history-pass storage);
- step 1: no loss if a one-sided Wilcoxon on (I + 0.5 - C1) > 0 has p < 0.05; a gain (only then) if a one-sided
  Wilcoxon on (I - C1) > 0 has p < 0.05 and the Hodges-Lehmann estimate is at least 0.5;
- reported, not rules: the HL estimate of I - C1 with its exact 95% interval; the share of reservoirs where C1's error
  is below I's; the near-full dates (truth at 85% of capacity or more, pooled); the size classes (under 5, 5 to under
  30, 30 million m3 or more); the final model on the same dates (--final-history and --final-window); the left-out
  reservoirs with their reasons; the scored dates per reservoir; the second orbit is not used by I or C1.
Each run records its inputs (SHA-256), library versions and the code commit; a real run writes to a new folder and
never overwrites one. The scorer stops instead of installing packages (kernel3/retrain.py would install them).
Modes:
    --audit         names, dates and row counts only (safe during the window): checks the day of every saved status
                    sheet, lists the window days with no sheet and run 5's reservoirs with no row; prints no value;
    --check-truth   compares the logger's sheets with storage_daily.csv on the days both hold up to 31 Oct 2026
                    (counts, names and dates only);
    --dev           the trial on development data: history = each reservoir's first quarter, window = its second
                    quarter, truth from storage_daily.csv by the same rule; VV gap only (run 5's areas have no VH
                    column), so this mode uses radar_gap_share == 0;
    --window DIR    the real test, not before Feb 2027: one CSV per reservoir, with run 5's file name and columns plus
                    radar_gap_pixels_both.
    temp\feasibility-check\.venv\Scripts\python.exe -I temp\module-a-retrain\scripts\score_t1.py --dev
"""
import argparse
import csv
import hashlib
import importlib.util
import json
import math
import platform
import re
import subprocess
import sys
from collections import Counter
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TEMP = ROOT.parent
LOGGER = TEMP / "repos/water-data-logger/reservoir-status"
TABS = ("major", "medium")
COLUMNS = ("Reservoir", "Update Date", "Date", "Effective Storage_Acft")
START, END, HISTORY_END = "2026-11-01", "2027-01-31", "2026-10-31"
MARGIN, MIN_DATES = 0.5, 3
N_RESERVOIRS, MAIN_ORBIT, OTHER_ORBITS = 103, "27", {"Tabbowa": "19", "Thumpankerny": "121"}
NEAR_FULL = 85.0
SIZES = ((0.0, 5.0, "under 5"), (5.0, 30.0, "5 to under 30"), (30.0, math.inf, "30 or more"))  # million m3
NEEDED = ("rasterio", "segmentation_models_pytorch", "torch")  # imported by kernel3/retrain.py
MONTHS = {m: i + 1 for i, m in enumerate(("january", "february", "march", "april", "may", "june", "july", "august",
                                           "september", "october", "november", "december"))}
WEEK = re.compile(r"(\d{1,2})(?:st|nd|rd|th) of ([a-z]+) (\d{4}) to (\d{1,2})(?:st|nd|rd|th) of ([a-z]+) (\d{4})",
                  re.I)
sys.stdout.reconfigure(encoding="utf-8")


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def num(s):
    """A finite number from a sheet cell ("12,345.6"), else None."""
    s = (s or "").replace(",", "").strip()
    try:
        v = float(s)
    except ValueError:
        return None
    return v if math.isfinite(v) else None


def mdy(s):
    """m/d/yyyy as a date, else None."""
    try:
        return datetime.strptime((s or "").strip(), "%m/%d/%Y").date()
    except ValueError:
        return None


def week(s):
    """'23rd of November 2026 to 29th of November 2026' as (first day, last day), else None."""
    m = WEEK.fullmatch(" ".join((s or "").split()))
    if not m or m[2].lower() not in MONTHS or m[5].lower() not in MONTHS:
        return None
    try:
        return (date(int(m[3]), MONTHS[m[2].lower()], int(m[1])), date(int(m[6]), MONTHS[m[5].lower()], int(m[4])))
    except ValueError:
        return None


def shape(s):
    """A date field with its digits hidden, for messages."""
    return re.sub(r"\d", "9", (s or "").strip())


def status_day(path, rows):
    """Amendment 1: the day a saved status sheet is for, i.e. its file-name day, checked against the sheet. Raises
    ValueError with the reason (dates and formats only)."""
    try:
        day = date.fromisoformat(path.stem)
    except ValueError:
        raise ValueError(f"{path.name}: the file name is not a day") from None
    named = [r for r in rows if (r.get("Reservoir") or "").strip()]
    if not named:
        raise ValueError(f"{path.name}: no reservoir rows")
    gone = [c for c in COLUMNS if c not in named[0]]
    if gone:
        raise ValueError(f"{path.name}: no column {', '.join(gone)}")
    labels = {(r.get("Update Date") or "").strip() for r in named}
    if len(labels) != 1:
        raise ValueError(f"{path.name}: {len(labels)} different Update Dates ({', '.join(sorted(map(shape, labels)))})")
    label = labels.pop()
    one = mdy(label)
    if one is not None:
        if one != day:
            raise ValueError(f"{path.name}: its Update Date is {one}")
        return day
    wk = week(label)
    if wk is None:
        raise ValueError(f"{path.name}: unknown Update Date format '{shape(label)}'")
    if not wk[0] <= day <= wk[1]:
        raise ValueError(f"{path.name}: outside its Update Date week, {wk[0]} to {wk[1]}")
    reads = [d for d in (mdy(r.get("Date")) for r in named) if d is not None]
    if not reads or max(reads) != day:
        raise ValueError(f"{path.name}: its latest reading Date is {max(reads) if reads else 'missing'}")
    return day


def read_status():
    """Every saved status sheet as (tab, path, rows), by tab and day."""
    out = []
    for tab in TABS:
        for f in sorted((LOGGER / tab).glob("*.csv")):
            with open(f, encoding="utf-8") as fh:
                out.append((tab, f, list(csv.DictReader(fh))))
    return out


def logger_truth(K, sheets):
    """{reservoir: {day: effective storage in million m3}} from the status sheets (amendment 1), and the counts of the
    rows not used. A sheet whose day cannot be confirmed, or a reservoir twice on one day, stops the scorer."""
    out, counts, where = {}, Counter(), {}
    for tab, f, rows in sheets:
        try:
            day = status_day(f, rows)
        except ValueError as e:
            raise SystemExit(f"STOP: {tab}/{e}")
        counts[f"{tab} sheets"] += 1
        for r in rows:
            name = (r.get("Reservoir") or "").strip()
            if not name:
                counts[f"{tab} rows without a name"] += 1
                continue
            if (name, day) in where:
                raise SystemExit(f"STOP: {name} appears twice on {day} ({where[name, day]} and {tab}/{f.name})")
            where[name, day] = f"{tab}/{f.name}"
            v = num(r.get("Effective Storage_Acft"))
            if v is None:
                counts[f"{tab} rows without a usable effective storage"] += 1
                continue
            out.setdefault(name, {})[day] = v * K.ACFT_TO_MCM
            counts[f"{tab} rows used"] += 1
    return out, counts


def no_truth(lt, names):
    """A guard: run 5's reservoirs with no row at all in the logger's sheets (a name spelt differently there would
    otherwise be left out of T1 without a word)."""
    return sorted(n for n in names if not lt.get(n))


def truth_on(s, d):
    """PROTOCOL-6's rule: the day's value; else the mean of the day before and after if both; else the one; else
    None. Returns (value, how)."""
    if d in s:
        return s[d], "same day"
    a, b = s.get(d - timedelta(days=1)), s.get(d + timedelta(days=1))
    if a is not None and b is not None:
        return (a + b) / 2, "mean of the day before and after"
    if a is not None or b is not None:
        return (a if a is not None else b), "one neighbouring day"
    return None, "no truth"


def curves(K, C, L, a, s, cap):
    """I's and C1's curves on the history points: L0, and L4c (L1 where no hinge qualifies, as the curve study)."""
    f0 = K.fit(a, s)
    if f0 is None:
        return None
    fc = L.as_curve(L.hinge_fit(a, s, True))
    return {"I": f0, "C1": C.capped(fc, cap) if fc else C.capped(f0, cap)}


def size_class(cap):
    return next(label for lo, hi, label in SIZES if lo <= cap < hi)


def score(K, C, L, S5, reservoirs):
    """reservoirs: name -> (cap, history points [(date, area, storage)], window points [(date, area, truth or None)],
    final model or None: (history points, {date: area})). Returns the rows, the summary and the left-out reservoirs."""
    rows, left_out, near, near_res = [], [], {"I": [], "C1": []}, set()
    for name, (cap, hist, win, fin) in sorted(reservoirs.items()):
        win = [w for w in win if w[2] is not None]
        if len(hist) < 3:
            left_out.append(f"{name} ({len(hist)} history passes)")
            continue
        if len(win) < MIN_DATES:
            left_out.append(f"{name} ({len(win)} scored dates)")
            continue
        ha, hs = np.array([p[1] for p in hist]), np.array([p[2] for p in hist])
        cv = curves(K, C, L, ha, hs, cap)
        if cv is None:
            left_out.append(f"{name} (no curve)")
            continue
        wa, wt = np.array([w[1] for w in win]), np.array([w[2] for w in win])
        full = 100 * wt / cap >= NEAR_FULL
        r = {"reservoir": name, "history_passes": len(hist), "scored_dates": len(win),
             "near_full_dates": int(full.sum()), "size_class": size_class(cap)}
        for k, f in cv.items():
            r[k] = 100 * float(np.median(np.abs(f(wa) - wt))) / cap
            near[k].extend((100 * (f(wa) - wt) / cap)[full].tolist())
        if full.any():
            near_res.add(name)
        doy = np.array([date.fromisoformat(p[0]).timetuple().tm_yday for p in hist])
        seas = []
        for w in win:
            dd = date.fromisoformat(w[0]).timetuple().tm_yday
            close = hs[np.minimum(np.abs(doy - dd), 365 - np.abs(doy - dd)) <= 15]
            seas.append(np.median(close) if len(close) else np.median(hs))
        r["seasonal"] = 100 * float(np.median(np.abs(np.array(seas) - wt))) / cap
        r["no model"] = 100 * float(np.median(np.abs(np.median(hs) - wt))) / cap
        if fin is not None:  # the final model on the very same dates; reported, not tested
            fh, fw = fin
            gone = [w[0] for w in win if w[0] not in fw]
            if gone:
                raise SystemExit(f"STOP: the final model has no area for {name} on {', '.join(gone)}")
            fv = curves(K, C, L, np.array([p[1] for p in fh]), np.array([p[2] for p in fh]), cap)
            if fv is None:
                raise SystemExit(f"STOP: no final-model curve for {name}")
            fa = np.array([fw[w[0]] for w in win])
            for k, f in fv.items():
                r[f"final {k}"] = 100 * float(np.median(np.abs(f(fa) - wt))) / cap
        rows.append(r)
    i, c = np.array([r["I"] for r in rows]), np.array([r["C1"] for r in rows])
    p_ni = S5.one_sided(i + MARGIN - c)
    p_gain = S5.one_sided(i - c)
    hl = S5.hodges_lehmann(i - c)
    no_loss = p_ni < 0.05
    gain = bool(no_loss and p_gain < 0.05 and hl[0] >= MARGIN)
    summary = {"reservoirs": len(rows), "left_out": len(left_out),
               **{f"median {k}": round(float(np.median([r[k] for r in rows])), 3)
                  for k in ("I", "C1", "seasonal", "no model")},
               "p_no_loss": p_ni, "p_gain": p_gain, "HL_gain": round(hl[0], 3),
               "HL_CI": f"{hl[1]:.3f} to {hl[2]:.3f}", "no_loss": no_loss, "gain": gain,
               "pipeline": "C1" if no_loss else "I",
               "share where C1 is better": round(float(np.mean(c < i)), 3)}
    for k in ("I", "C1"):
        e = np.array(near[k])
        summary[f"near full {k}: median signed error"] = round(float(np.median(e)), 3) if len(e) else "none"
        summary[f"near full {k}: median absolute error"] = round(float(np.median(np.abs(e))), 3) if len(e) else "none"
    summary["near full: dates, reservoirs"] = f"{len(near['I'])}, {len(near_res)}"
    for _, _, label in SIZES:
        sub = [r for r in rows if r["size_class"] == label]
        summary[f"size {label} million m3: reservoirs"] = len(sub)
        for k in ("I", "C1"):
            summary[f"size {label} million m3: median {k}"] = (round(float(np.median([r[k] for r in sub])), 3)
                                                                if sub else "none")
    if rows and "final I" in rows[0]:
        for k in ("I", "C1"):
            summary[f"final model: median {k}"] = round(float(np.median([r[f'final {k}'] for r in rows])), 3)
    summary["second orbit"] = "not used by I or C1"
    return rows, summary, left_out


def history_points(K, C, passes, s, before):
    pts = []
    for r in passes:
        if r["date"] > before or float(r["radar_gap_share"]) > 0.05 or r[C.COL] == "":
            continue
        st = K.nearest(s, date.fromisoformat(r["date"]))
        if st is not None:
            pts.append((r["date"], float(r[C.COL]), st))
    return sorted(pts)


def cohort(C):
    """Run 5's reservoirs, {name: (areas file, history rows, main orbit)}; stops unless they are the protocol's 103,
    one file each, on the protocol's main orbits."""
    out = {}
    for f in sorted(C.RUN5.glob("part*/fold*/areas_passes/*.csv")):
        rows = C.read(f)
        names = {r["tank"] for r in rows}
        if len(names) != 1:
            raise SystemExit(f"STOP: {f.name} holds {len(names)} reservoir names")
        name = names.pop()
        if name in out:
            raise SystemExit(f"STOP: {name} has two areas files")
        orbit = Counter(r["orbit"] for r in rows).most_common(1)[0][0]
        if orbit != OTHER_ORBITS.get(name, MAIN_ORBIT):
            raise SystemExit(f"STOP: {name}'s main orbit is {orbit}")
        out[name] = (f, rows, orbit)
    if len(out) != N_RESERVOIRS:
        raise SystemExit(f"STOP: {len(out)} reservoirs, not {N_RESERVOIRS}")
    return out


def history_last_day(tables):
    """The last day with a storage value in the history table."""
    with open(tables / "storage_daily.csv", encoding="utf-8") as fh:
        return max(r["date"] for r in csv.DictReader(fh) if r["storage_acft"])


def window_points(C, name, wf, orbit, truth, drops, how):
    """A reservoir's window dates: [(date, area, truth or None)]. Counts what is dropped and how the truth was found."""
    pts, seen = [], set()
    for r in C.read(wf):
        if r["tank"] != name:
            raise SystemExit(f"STOP: {wf.name} holds {r['tank']}, not {name}")
        day = date.fromisoformat(r["date"])
        if not START <= day.isoformat() <= END:
            drops["outside the window"] += 1
        elif r["orbit"] != orbit:
            drops["other orbit"] += 1
        elif int(r["radar_gap_pixels_both"]) != 0:
            drops["radar gap"] += 1
        elif r[C.COL] == "":
            drops["no area"] += 1
        elif day in seen:
            raise SystemExit(f"STOP: {name} has two main-orbit passes on {day}")
        else:
            seen.add(day)
            v, h = truth_on(truth, day)
            how[h] += 1
            pts.append((day.isoformat(), float(r[C.COL]), v))
    return pts


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def provenance(path, inputs):
    """What this run used: the command, the code commit, the library versions and every input file's SHA-256."""
    import scipy
    git = lambda *a: subprocess.run(["git", "-C", str(ROOT), *a], capture_output=True, text=True).stdout.strip()
    rel = lambda p: Path(p).resolve().relative_to(TEMP.resolve()).as_posix() if TEMP.resolve() in Path(p).resolve().parents else str(p)
    info = {"command": sys.argv, "when": datetime.now().isoformat(timespec="seconds"), "commit": git("rev-parse", "HEAD"),
            "scripts changed since that commit": bool(git("status", "--porcelain", "--", "scripts", "kernel3")),
            "python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
            "files": {rel(p): sha(p) for p in sorted({Path(p) for p in inputs})}}
    path.write_text(json.dumps(info, indent=1), encoding="utf-8")


def audit(C):
    """Names, dates and row counts only: the day of every saved status sheet, the window days with no sheet, and run
    5's reservoirs with no row in any sheet. No storage value is printed."""
    days, problems, names = {t: {} for t in TABS}, [], set()
    for tab, f, rows in read_status():
        try:
            day = status_day(f, rows)
        except ValueError as e:
            problems.append(f"{tab}/{e}")
            continue
        named = [r for r in rows if (r.get("Reservoir") or "").strip()]
        names.update(r["Reservoir"].strip() for r in named)
        usable = sum(1 for r in named if num(r.get("Effective Storage_Acft")) is not None)
        dup = len(named) - len({r["Reservoir"].strip() for r in named})
        days[tab][day] = (len(rows), len(named), usable, dup)
    last = min(date.today(), date.fromisoformat(END))
    window = [date.fromisoformat(START) + timedelta(days=k) for k in range((last - date.fromisoformat(START)).days + 1)]
    for tab in TABS:
        d = days[tab]
        if not d:
            print(f"{tab}: no sheet with a confirmed day")
            continue
        counts = Counter(v[1:] for v in d.values())
        print(f"{tab}: {len(d)} sheets, {min(d)} to {max(d)}; (named rows, with usable storage, repeated names): "
              + ", ".join(f"{k} on {n} days" for k, n in counts.most_common()))
        print(f"  window days with no sheet: {', '.join(x.isoformat() for x in window if x not in d) or 'none'}")
    run5 = {r["tank"] for f in C.RUN5.glob("part*/fold*/areas_passes/*.csv") for r in C.read(f)[:1]}
    print(f"run 5's {len(run5)} reservoirs with no row in any sheet: {', '.join(sorted(run5 - names)) or 'none'}")
    print("problems:", "; ".join(problems) or "none")


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--audit", action="store_true")
    g.add_argument("--dev", action="store_true")
    g.add_argument("--check-truth", action="store_true")
    g.add_argument("--window", help="folder of window-pass areas, one CSV per reservoir (run 5's file names and columns "
                                    "+ radar_gap_pixels_both)")
    ap.add_argument("--final-history", help="the final model's areas on the history passes, one CSV per reservoir "
                                            "(run 5's file names and columns)")
    ap.add_argument("--final-window", help="the final model's areas on the window passes, as --window")
    ap.add_argument("--out", default=str(ROOT / "runs/t1"))
    args = ap.parse_args()
    if bool(args.final_history) != bool(args.final_window) or (args.final_history and not args.window):
        raise SystemExit("STOP: --final-history and --final-window go together, with --window")
    C = load("curve_study", ROOT / "scripts/curve_study.py")
    if args.audit:
        audit(C)
        return
    missing = [m for m in NEEDED if importlib.util.find_spec(m) is None]
    if missing:
        raise SystemExit(f"STOP: {', '.join(missing)} not installed (kernel3/retrain.py needs them); the scorer "
                         "never installs packages")
    L = load("curve_l4c", ROOT / "scripts/curve_l4c.py")
    S5 = load("score_run5", ROOT / "scripts/score_run5.py")
    K = C.load_kernel()
    tables = ROOT / "kaggle-data/tables"
    if history_last_day(tables) > HISTORY_END:
        raise SystemExit("STOP: the history table goes past 31 Oct 2026; use the frozen copy")
    info, series, _ = K.sheet(tables)
    res = cohort(C)

    if args.check_truth:
        sheets = read_status()
        lt, counts = logger_truth(K, sheets)
        raw = {}
        with open(tables / "storage_daily.csv", encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                if r["reservoir"] and r["storage_acft"] and r["date"] <= HISTORY_END:
                    raw.setdefault(r["reservoir"], {})[date.fromisoformat(r["date"])] = \
                        float(r["storage_acft"]) * K.ACFT_TO_MCM
        same, bad = 0, []
        for n, days in lt.items():
            for d, v in days.items():
                if d in raw.get(n, {}):
                    if abs(raw[n][d] - v) < 1e-6:
                        same += 1
                    else:
                        bad.append(f"{n} {d}")
        print(", ".join(f"{k} {v}" for k, v in counts.items()))
        print(f"days in both the sheets and storage_daily.csv (to {HISTORY_END}): {same} equal, {len(bad)} different")
        for b in bad[:10]:
            print("   different:", b)
        print(f"run 5's {len(res)} reservoirs with no truth in the logger's sheets: {', '.join(no_truth(lt, res)) or 'none'}")
        return

    inputs = [Path(__file__), ROOT / "scripts/curve_study.py", ROOT / "scripts/curve_l4c.py",
              ROOT / "scripts/score_run5.py", ROOT / "kernel3/retrain.py", tables / "storage_daily.csv"]
    inputs += [f for f, _, _ in res.values()]
    drops, how, lt = Counter(), Counter(), None
    if args.dev:
        split_file = ROOT / "kernel6-dev/split_dates.csv"
        split = {r["reservoir"]: r for r in C.read(split_file) if r["later_from"]}
        inputs.append(split_file)
    else:
        sheets = read_status()
        lt, counts = logger_truth(K, sheets)
        inputs += [f for _, f, _ in sheets]
        print(", ".join(f"{k} {v}" for k, v in counts.items()))
    reservoirs = {}
    for name, (f, passes, orbit) in sorted(res.items()):
        cap, s = info[name]["cap"], series.get(name, {})
        fin = None
        if args.dev:
            if name not in split:
                continue
            sp = split[name]
            q1_end = (date.fromisoformat(sp["q2_from"]) - timedelta(days=1)).isoformat()
            hist = history_points(K, C, passes, s, q1_end)
            win = []
            for r in passes:
                if sp["q2_from"] <= r["date"] < sp["later_from"] and r["orbit"] == orbit \
                        and float(r["radar_gap_share"]) == 0 and r[C.COL] != "":
                    v, h = truth_on(s, date.fromisoformat(r["date"]))
                    how[h] += 1
                    win.append((r["date"], float(r[C.COL]), v))
        else:
            hist = history_points(K, C, passes, s, HISTORY_END)
            wf = Path(args.window) / f.name
            if not wf.exists():
                raise SystemExit(f"STOP: no window file for {name} ({f.name})")
            inputs.append(wf)
            win = window_points(C, name, wf, orbit, lt.get(name, {}), drops, how)
            if args.final_history:
                fhf, fwf = Path(args.final_history) / f.name, Path(args.final_window) / f.name
                if not (fhf.exists() and fwf.exists()):
                    raise SystemExit(f"STOP: no final-model file for {name} ({f.name})")
                inputs += [fhf, fwf]
                fw = {r["date"]: float(r[C.COL]) for r in C.read(fwf)
                      if START <= r["date"] <= END and r["orbit"] == orbit and r[C.COL] != ""}
                fin = (history_points(K, C, C.read(fhf), s, HISTORY_END), fw)
        reservoirs[name] = (cap, hist, win, fin)
    print("window dates by truth:", ", ".join(f"{k} {v}" for k, v in how.items()) or "none")
    if drops:
        print("window passes not scored:", ", ".join(f"{k} {v}" for k, v in drops.items()))
    rows, summary, left_out = score(K, C, L, S5, reservoirs)
    if lt is not None:  # the guard: a reservoir with no truth at all is named, not only counted
        missing = no_truth(lt, reservoirs)
        summary["no_truth"] = " ".join(missing) or "none"
        if missing:
            print(f"WARNING: no truth in the logger's sheets for {len(missing)} reservoirs: {', '.join(missing)}")
    if args.dev:
        tag, out = "dev", Path(args.out)
    else:  # a real run never overwrites an earlier one (PROTOCOL-6, D: both results are kept if a bug is found)
        tag, out = "window", Path(args.out) / f"window-{datetime.now():%Y%m%d-%H%M%S}"
        if out.exists():
            raise SystemExit(f"STOP: {out} exists")
    out.mkdir(parents=True, exist_ok=True)
    K.write(out / f"t1_{tag}_reservoirs.csv", [{k: round(v, 3) if isinstance(v, float) else v for k, v in r.items()}
                                              for r in rows])
    K.write(out / f"t1_{tag}_summary.csv", [{"measure": k, "value": v} for k, v in summary.items()]
            + [{"measure": "left out", "value": "; ".join(left_out)}])
    provenance(out / f"t1_{tag}_provenance.json", inputs)
    for k, v in summary.items():
        print(f"{k}: {v}")
    print("left out:", "; ".join(left_out) or "none")


if __name__ == "__main__":
    main()
