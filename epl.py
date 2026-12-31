#!/usr/bin/env python3
"""Fetch data, predict Premier League fixtures, score past picks, build site/index.html."""
import csv, io, json, math, os, urllib.request
from datetime import datetime, timedelta, timezone
from html import escape

NOW = datetime.now(timezone.utc)
SEASON = NOW.year - (NOW.month < 7)
FPL = "https://fantasy.premierleague.com/api/"
NAMES = {"Man Utd": "Man United", "Spurs": "Tottenham"}  # FPL name -> football-data name

def get(url):
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (personal EPL script)"})
    return urllib.request.urlopen(req, timeout=60).read().decode("utf-8-sig", "replace")

def when(s):
    return datetime.fromisoformat(s.replace("Z", "+00:00"))

def load():
    boot = json.loads(get(FPL + "bootstrap-static/"))
    team = {t["id"]: NAMES.get(t["name"], t["name"]) for t in boot["teams"]}
    fixtures = [dict(f, h=team[f["team_h"]], a=team[f["team_a"]],
                     ko=when(f["kickoff_time"]) if f["kickoff_time"] else None)
                for f in json.loads(get(FPL + "fixtures/"))]
    matches = {}
    for y in range(SEASON - 3, SEASON + 1):
        url = f"https://www.football-data.co.uk/mmz4281/{y%100:02d}{(y+1)%100:02d}/E0.csv"
        for r in csv.DictReader(io.StringIO(get(url))):
            if not r.get("FTHG"):
                continue
            d, m, yr = map(int, r["Date"].split("/"))
            t = datetime(yr + 2000 if yr < 100 else yr, m, d, 12, tzinfo=timezone.utc)
            matches[(y, r["HomeTeam"], r["AwayTeam"])] = dict(
                t=t, h=r["HomeTeam"], a=r["AwayTeam"], x=int(r["FTHG"]), y=int(r["FTAG"]),
                hs=int(r["HST"]) if r.get("HST") else None, as_=int(r["AST"]) if r.get("AST") else None)
    for f in fixtures:  # results not yet in the CSV
        if f["finished_provisional"] and f["ko"]:
            matches.setdefault((SEASON, f["h"], f["a"]), dict(
                t=f["ko"], h=f["h"], a=f["a"], x=f["team_h_score"], y=f["team_a_score"], hs=None, as_=None))
    alerts = [f'{team[p["team"]]}: {p["web_name"]}, {p["news"]}' for p in boot["elements"]
              if p["status"] in "isd" and p["news"] and float(p["selected_by_percent"]) >= 3]
    return fixtures, sorted(matches.values(), key=lambda m: m["t"]), alerts

def strengths(train, now, kx, ky):
    data = [(m["h"], m["a"], .5 ** ((now - m["t"]).days / 240), m[kx], m[ky]) for m in train if m[kx] is not None]
    W = sum(d[2] for d in data)
    H, A = sum(d[2] * d[3] for d in data) / W, sum(d[2] * d[4] for d in data) / W
    T = {t: {"att": 1, "def": 1, "n": 0} for d in data for t in d[:2]}
    for d in data:
        T[d[0]]["n"] += 1
        T[d[1]]["n"] += 1
    prior = 1.5 * (H + A)
    for _ in range(25):
        for p in ("att", "def"):
            N = {t: prior for t in T}
            D = dict(N)
            for h, a, w, x, y in data:
                if p == "att":
                    N[h] += w * x; D[h] += w * H * T[a]["def"]; N[a] += w * y; D[a] += w * A * T[h]["def"]
                else:
                    N[a] += w * x; D[a] += w * H * T[h]["att"]; N[h] += w * y; D[h] += w * A * T[a]["att"]
            for t in T:
                T[t][p] = N[t] / D[t]
    return T, H, A

def tau(i, j, l, m, r):
    return {(0, 0): 1 - l * m * r, (0, 1): 1 + l * r, (1, 0): 1 + m * r, (1, 1): 1 - r}.get((i, j), 1)

def lam(s, h, a, c=1):
    T, H, A = s
    return c * H * T[h]["att"] * T[a]["def"], c * A * T[a]["att"] * T[h]["def"]

def fit(train, now):
    g = strengths(train, now, "x", "y")
    s = strengths(train, now, "hs", "as_")
    shot = [m for m in train if m["hs"] is not None]
    conv = sum(m["x"] + m["y"] for m in shot) / sum(m["hs"] + m["as_"] for m in shot)
    def ll(r):
        return sum(.5 ** ((now - m["t"]).days / 240) * math.log(max(1e-9, tau(m["x"], m["y"], *lam(g, m["h"], m["a"]), r)))
                   for m in train)
    rho = max((i / 50 for i in range(-10, 6)), key=ll)
    elo = {}
    for m in train:
        h, a = elo.get(m["h"], 1500), elo.get(m["a"], 1500)
        c = 20 * ((m["x"] > m["y"]) + .5 * (m["x"] == m["y"]) - 1 / (1 + 10 ** ((a - h - 60) / 400)))
        elo[m["h"]], elo[m["a"]] = h + c, a - c
    return g, s, conv, rho, elo

def side(i, j):
    return 0 if i > j else 1 if i == j else 2

def predict(F, h, a, w, e):
    g, s, conv, rho, elo = F
    l, m = lam(g, h, a)
    if h in s[0] and a in s[0]:
        l2, m2 = lam(s, h, a, conv)
        l, m = (1 - w) * l + w * l2, (1 - w) * m + w * m2
    ph = [math.exp(-l) * l ** i / math.factorial(i) for i in range(11)]
    pa = [math.exp(-m) * m ** i / math.factorial(i) for i in range(11)]
    c = {(i, j): ph[i] * pa[j] * tau(i, j, l, m, rho) for i in range(11) for j in range(11)}
    total = sum(c.values())
    p = [sum(v for k, v in c.items() if side(*k) == o) / total for o in range(3)]
    x = 1 / (1 + 10 ** ((elo[a] - elo[h] - 60) / 400))
    d = 1.08 * x * (1 - x)
    el = [max(.02, x - d / 2), d, max(.02, 1 - x - d / 2)]
    q = [(1 - e) * p[o] + e * el[o] / sum(el) for o in range(3)]
    c = {k: v / total * q[side(*k)] / p[side(*k)] for k, v in c.items()}
    prob = lambda f: sum(v for k, v in c.items() if f(*k))
    return dict(p=q, xg=[l, m], top=sorted(c.items(), key=lambda kv: -kv[1])[:5], mk={
        **{f"Over {n}.5": prob(lambda i, j: i + j > n) for n in range(4)},
        "Under 2.5": prob(lambda i, j: i + j < 3), "BTTS yes": prob(lambda i, j: i and j),
        "BTTS no": prob(lambda i, j: not (i and j)), "Home scores": prob(lambda i, j: i > 0),
        "Away scores": prob(lambda i, j: j > 0)})

def backtest(matches):
    rows, F, at = [], None, None
    grid = [(w, e) for w in (0, .25, .5) for e in (0, .2, .4)]
    for m in matches[-380:]:
        if not at or (m["t"] - at).days >= 7:
            at = m["t"]
            F = fit([x for x in matches if x["t"] < at], at)
        if m["h"] in F[0][0] and m["a"] in F[0][0]:
            rows.append((side(m["x"], m["y"]), [predict(F, m["h"], m["a"], *g)["p"] for g in grid]))
    half = len(rows) // 2
    loss = lambda part, k: -sum(math.log(v[k][o]) for o, v in part) / len(part)
    k = min(range(9), key=lambda k: loss(rows[:half], k))
    test = rows[half:]
    acc = sum(v[k].index(max(v[k])) == o for o, v in test) / len(test)
    brier = sum(sum((v[k][i] - (i == o)) ** 2 for i in range(3)) for o, v in test) / len(test)
    return grid[k], f"{len(test)} unseen matches: 1X2 accuracy {acc:.1%}, Brier {brier:.3f}, log loss {loss(test, k):.3f}"

def conf(p):
    return "Very High" if p >= .75 else "High" if p >= .65 else "Medium" if p >= .55 else "Low"

def local(t):
    return f'<time datetime="{t.isoformat()}">{t:%d %b %H:%M} UTC</time>' if t else "Date to be confirmed"

def main():
    fixtures, matches, alerts = load()
    (w, e), test_note = backtest(matches)
    F = fit(matches, NOW)
    try:
        with open("history.json") as fh:
            hist = json.load(fh)
    except FileNotFoundError:
        hist = {}
    live = [f["event"] for f in fixtures if f["event"] and f["ko"] and not f["finished_provisional"]
            and f["ko"] > NOW - timedelta(hours=3)]
    gw = min(live, default=38)
    preds = {}
    for f in fixtures:
        key = f"{SEASON}|{f['h']}|{f['a']}"
        known = all(t in F[0][0] and F[0][0][t]["n"] >= 5 for t in (f["h"], f["a"]))
        if f["ko"] and f["ko"] > NOW and f["event"] in (gw, gw + 1) and known:
            r = preds[key] = predict(F, f["h"], f["a"], w, e)
            if f["ko"] - NOW <= timedelta(hours=48):  # last update before kickoff is the final pick
                hist[key] = dict(made=NOW.isoformat(), p=r["p"], score=list(r["top"][0][0]),
                                 over=r["mk"]["Over 2.5"], btts=r["mk"]["BTTS yes"])
        if f["finished_provisional"] and key in hist:
            hist[key]["result"] = [f["team_h_score"], f["team_a_score"]]
    with open("history.json", "w") as fh:
        json.dump(hist, fh, indent=1)

    def card(f):
        key = f"{SEASON}|{f['h']}|{f['a']}"
        r, old = preds.get(key), hist.get(key)
        out = f"<article><h3>{escape(f['h'])} v {escape(f['a'])}</h3><p>{local(f['ko'])}</p>"
        if f["team_h_score"] is not None:
            out += f"<p><b>{'Full time' if f['finished_provisional'] else 'In play at last update'}: {f['team_h_score']}-{f['team_a_score']}</b></p>"
        if r:
            p = r["p"]
            out += (f"<p>Home {p[0]:.1%}, draw {p[1]:.1%}, away {p[2]:.1%}. Confidence: {conf(max(p))}</p><ol>"
                    + "".join(f"<li>{i}-{j}: {v:.1%}</li>" for (i, j), v in r["top"])
                    + f"</ol><details><summary>Match analysis</summary><p>Model expected goals {r['xg'][0]:.2f} to {r['xg'][1]:.2f}</p><p>"
                    + ", ".join(f"{k} {v:.1%}" for k, v in r["mk"].items()) + "</p></details>")
        elif old:
            out += f"<p>Saved pick: {old['score'][0]}-{old['score'][1]}</p>"
        else:
            out += "<p>No prediction for this match.</p>"
        return out + "</article>"

    best = []
    for f in fixtures:
        r = preds.get(f"{SEASON}|{f['h']}|{f['a']}")
        if r and f["event"] == gw:
            opts = [*zip(("Home win", "Draw", "Away win"), r["p"]),
                    *((k, r["mk"][k]) for k in ("Over 2.5", "Under 2.5", "BTTS yes", "BTTS no"))]
            k, v = max(opts, key=lambda o: o[1])
            best.append((v, f"{f['h']} v {f['a']}: {k} {v:.1%}"))
    done = sorted((h for h in hist.values() if "result" in h), key=lambda h: h["made"])
    def rate(rows, test):
        return f"{sum(map(test, rows)) / len(rows):.1%}" if rows else "no data yet"
    one = lambda h: h["p"].index(max(h["p"])) == side(*h["result"])
    perf = [f"Settled picks: {len(done)}", f"Exact score: {rate(done, lambda h: h['score'] == h['result'])}",
            f"1X2: {rate(done, one)} (last 50: {rate(done[-50:], one)})",
            f"Over/under 2.5: {rate(done, lambda h: (h['over'] > .5) == (sum(h['result']) > 2))}",
            f"BTTS: {rate(done, lambda h: (h['btts'] > .5) == (min(h['result']) > 0))}"]
    for lo in (0, .45, .55, .65):
        group = [h for h in done if lo <= max(h["p"]) < {0: .45, .45: .55, .55: .65, .65: 1.01}[lo]]
        if group:
            perf.append(f"Calibration, picks from {lo:.0%}: predicted {sum(max(h['p']) for h in group) / len(group):.1%}, happened {rate(group, one)}")
    ul = lambda xs: "<ul>" + "".join(f"<li>{escape(x)}</li>" for x in xs) + "</ul>"
    body = f"<h1>Premier League {SEASON}/{(SEASON + 1) % 100:02d}</h1><p>Updated {local(NOW)}</p>"
    body += "<h2>Strongest selections</h2>" + ul([s for _, s in sorted(best, reverse=True)[:3]])
    for n, label in ((gw, "Current"), (gw + 1, "Next"), (gw - 1, "Previous")):
        body += f"<h2>{label}: Matchweek {n}</h2>" + "".join(card(f) for f in fixtures if f["event"] == n)
    body += "<h2>Postponed or unscheduled</h2>" + ul([f"{f['h']} v {f['a']}" for f in fixtures if not f["ko"] or not f["event"]])
    body += "<h2>Injury and suspension alerts (not used by the model)</h2>" + ul(alerts)
    body += "<h2>Performance</h2>" + ul(perf) + f"<p>Backtest on {escape(test_note)}. Data: FPL feed and football-data.co.uk.</p>"
    os.makedirs("site", exist_ok=True)
    with open("site/index.html", "w", encoding="utf-8") as fh:
        fh.write('<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
                 '<meta http-equiv="refresh" content="900"><title>EPL predictions</title><style>'
                 ':root{color-scheme:light dark}body{font:16px/1.5 system-ui;max-width:760px;margin:auto;padding:16px}'
                 'article{border:1px solid #8886;border-radius:8px;padding:0 14px;margin:12px 0}h1,h2{color:#168a57}</style>'
                 + body + '<script>for(const t of document.querySelectorAll("time"))t.textContent=new Date(t.dateTime)'
                 '.toLocaleString([], {dateStyle:"medium",timeStyle:"short"})</script>')

if __name__ == "__main__":
    main()
