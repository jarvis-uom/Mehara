"""Synthetic test of score_t1.py (1 Dec 2026; re-run before February 2027)'s real mode (--window), with made-up logger sheets and window passes.
No real window data is used: the sheets, their storage values and the window areas are all made up here; only the
history (to 30 Oct 2026), run 5's areas and the sheets' reservoir names are real."""
import contextlib
import csv
import importlib.util
import io
import shutil
import sys
from datetime import date, timedelta
from pathlib import Path

T = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("st1", T / "module-a-retrain/scripts/score_t1.py")
st1 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(st1)
BASE = T / "scratch/t1-test-work"  # git-ignored; removed at the end
shutil.rmtree(BASE, ignore_errors=True)
LOG, WIN, OUT = BASE / "logger", BASE / "window", BASE / "out"
C = st1.load("curve_study", st1.ROOT / "scripts/curve_study.py")
res = st1.cohort(C)

names = {}
for tab in ("major", "medium"):  # names only, from a sheet before the window
    with open(T / f"repos/water-data-logger/reservoir-status/{tab}/2026-10-31.csv", encoding="utf-8") as fh:
        names[tab] = [r["Reservoir"].strip() for r in csv.DictReader(fh) if (r["Reservoir"] or "").strip()]
cap = {}
with open(st1.ROOT / "kaggle-data/tables/storage_daily.csv", encoding="utf-8") as fh:
    for r in csv.DictReader(fh):
        if r["reservoir"] and r["capacity_acft"]:
            cap.setdefault(r["reservoir"], float(r["capacity_acft"]))


def ordinal(n):
    return f"{n}{'th' if 10 <= n % 100 <= 20 else {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th')}"


def label(d):
    a = d - timedelta(days=d.weekday())
    b = a + timedelta(days=6)
    return f"{ordinal(a.day)} of {a:%B %Y} to {ordinal(b.day)} of {b:%B %Y}"


def mdy(d):
    return f"{d.month}/{d.day}/{d.year}"


def write_sheets(skip):
    for tab in ("major", "medium"):
        (LOG / tab).mkdir(parents=True, exist_ok=True)
        for k in range(30):
            d = date(2026, 11, 1) + timedelta(days=k)
            if d in skip[tab]:
                continue
            ud = label(d) if tab == "major" and d >= date(2026, 11, 18) else mdy(d)
            rows = [{"Reservoir": "", "Update Date": "", "Date": "", "Effective Storage_Acft": ""}] if tab == "medium" else []
            for i, n in enumerate(names[tab]):
                lag = d - timedelta(days=1) if i % 7 == 3 else d  # some reservoirs' reading date lags
                rows.append({"Reservoir": n, "Update Date": ud, "Date": mdy(lag),
                             "Effective Storage_Acft": f"{cap.get(n, 1000) * (0.5 + 0.01 * (k % 9)):,.1f}"})
            with open(LOG / tab / f"{d}.csv", "w", newline="", encoding="utf-8") as fh:
                w = csv.DictWriter(fh, fieldnames=list(rows[0]))
                w.writeheader()
                w.writerows(rows)


def write_window(folder, skip_name=None):
    folder.mkdir(parents=True, exist_ok=True)
    for name, (f, passes, orbit) in res.items():
        if name == skip_name:
            continue
        areas = sorted(float(p[C.COL]) for p in passes if p[C.COL] != "")
        a = areas[len(areas) // 2]
        rows = []
        for day, orb, gap in (("2026-10-30", orbit, 0), ("2026-11-03", orbit, 0), ("2026-11-09", orbit, 5),
                              ("2026-11-10", "999", 0), ("2026-11-15", orbit, 0), ("2026-11-19", orbit, 0),
                              ("2026-11-21", orbit, 0), ("2026-11-24", orbit, 0), ("2026-11-27", orbit, 0)):
            r = dict(passes[0])
            r.update({"date": day, "orbit": orb, C.COL: f"{a:.2f}", "radar_gap_pixels_both": gap})
            rows.append(r)
        with open(folder / f.name, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)


class Buf(io.StringIO):
    def reconfigure(self, **kw):
        pass


def run(*args):
    sys.argv = ["score_t1.py", *args]
    buf = Buf()
    try:
        with contextlib.redirect_stdout(buf):
            st1.main()
        return "ok", buf.getvalue()
    except SystemExit as e:
        return f"stopped: {e}", buf.getvalue()


st1.LOGGER = LOG
gaps = {"major": {date(2026, 11, d) for d in (18, 19, 20, 21, 24)}, "medium": {date(2026, 11, d) for d in (18, 19, 20, 21)}}
write_sheets(gaps)
write_window(WIN)
shutil.copytree(WIN, BASE / "final-window")
hist = BASE / "final-history"
hist.mkdir()
for name, (f, _, _) in res.items():
    shutil.copy(f, hist / f.name)

status, out = run("--window", str(WIN), "--out", str(OUT), "--final-history", str(hist), "--final-window",
                  str(BASE / "final-window"))
print("1. real mode on made-up data:", status)
keep = ("major sheets", "window dates", "window passes", "reservoirs:", "left_out", "median I", "median C1",
        "final model", "no_truth", "left out", "share where", "near full:")
print("\n".join("   " + l for l in out.splitlines() if l.startswith(keep)))
folders = sorted(p.name for p in OUT.iterdir())
print("   output folders:", folders, "| files:", sorted(p.name for p in (OUT / folders[0]).iterdir()))

status, _ = run("--window", str(WIN), "--out", str(OUT))
print("2. second real run:", status, "| folders now:", len(list(OUT.iterdir())))

bad = LOG / "major" / "2026-11-26.csv"
shutil.copy(LOG / "major" / "2026-11-23.csv", bad)  # a stale sheet saved under a later day
status, _ = run("--window", str(WIN), "--out", str(OUT))
print("3. a sheet whose latest reading Date is not its day:", status)
write_sheets(gaps)

shutil.rmtree(WIN)
write_window(WIN, skip_name="Tabbowa")
status, _ = run("--window", str(WIN), "--out", str(OUT))
print("4. a reservoir with no window file:", status)

shutil.rmtree(BASE)
print("work folder removed")
