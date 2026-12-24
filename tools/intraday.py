"""장중 시세 — 한국거래소 전 종목 현재가(20분 지연)를 10분마다 live 브랜치의 quick.json 으로 올린다('Wake 장중 시세' 워크플로).

GitHub 예약 실행은 몇 시간씩 늦게 시작되고 대부분 건너뛰어져서(2026년 11월부터 하루 3번꼴), 새벽부터 여러 번 걸어 두고 먼저 시작한 하나가
장이 끝날 때까지 맡는다. gate: 장 시작까지 기다릴지 끝낼지 / loop HH:MM: 그 시각까지 10분마다 올리기 / once [YYYYMMDD]: 한 번만
"""
import json, os, subprocess, sys, time, urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
KST = timezone(timedelta(hours=9))
OPEN, CLOSE, EVERY = (9, 1), (15, 52), 600


def at(h, m):
    return datetime.now(KST).replace(hour=h, minute=m, second=0, microsecond=0)


def done(go, why):
    print("이어감" if go else "끝", "·", why, flush=True)
    if os.environ.get("GITHUB_OUTPUT"):
        with open(os.environ["GITHUB_OUTPUT"], "a") as f:
            f.write(f"go={int(go)}\n")
    raise SystemExit(0)


def gate():
    now = datetime.now(KST)
    if now.weekday() >= 5 or now > at(*CLOSE):
        done(False, "장이 끝났거나 주말")
    if at(*OPEN) - now > timedelta(hours=5, minutes=40):
        done(False, "장 시작까지 너무 멀음")
    r = urllib.request.Request(f"https://api.github.com/repos/{os.environ['GITHUB_REPOSITORY']}/actions/workflows/intraday.yml/runs?status=in_progress&per_page=20",
                               headers={"Authorization": f"Bearer {os.environ['GH_TOKEN']}", "Accept": "application/vnd.github+json"})
    if any(x["id"] < int(os.environ["GITHUB_RUN_ID"]) for x in json.load(urllib.request.urlopen(r, timeout=30))["workflow_runs"]):
        done(False, "먼저 시작한 실행이 맡고 있음")
    while datetime.now(KST) < at(*OPEN):
        time.sleep(min(300, max(1, (at(*OPEN) - datetime.now(KST)).total_seconds())))
    done(True, "장 시작")


def snapshot(day=None):
    """전 종목 현재가 한 번. 오늘 시세가 없으면(휴장일·개장 직후) None. day(YYYYMMDD)를 주면 그날 종가(시험용)."""
    import universe
    stock = universe.krx()
    now = datetime.now(KST) if day is None else datetime.strptime(day, "%Y%m%d").replace(hour=15, minute=50, tzinfo=KST)
    day = now.strftime("%Y%m%d")
    u = universe.krx_listing(day)
    if u.empty or u.Close.fillna(0).sum() == 0 or u.Volume.fillna(0).sum() == 0:
        return None
    out = {"t": now.isoformat(timespec="minutes"), "day": now.strftime("%Y-%m-%d"), "close": now.hour * 60 + now.minute >= 15 * 60 + 50,
           "p": {r.Code: [float(r.Close), round(float(r.ChangePct), 2)] for r in u.itertuples() if r.Close > 0}, "idx": {}}
    for nm, t in (("KOSPI", "1001"), ("KOSDAQ", "2001")):
        try:
            df = stock.get_index_ohlcv(day, day, t)
            if len(df):
                o = df.get("등락률")
                out["idx"][nm] = [float(df["종가"].iloc[-1]), round(float(o.iloc[-1]), 2) if o is not None else None]
        except Exception as e:
            print("지수 실패", nm, str(e)[:80])
    return out


def push(q):
    """live 브랜치를 한 파일짜리 새 커밋으로 바꿔 올린다(기록이 쌓이지 않게)."""
    d = ROOT / "live"
    d.mkdir(exist_ok=True)
    (d / "quick.json").write_text(json.dumps(q, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    g = lambda *a, **k: subprocess.run(["git", *a], cwd=ROOT, check=True, capture_output=True, text=True, **k).stdout.strip()
    b = g("hash-object", "-w", "live/quick.json")
    t = g("mktree", input=f"100644 blob {b}\tquick.json\n")
    c = g("-c", "user.name=wake-bot", "-c", "user.email=wake-bot@users.noreply.github.com", "commit-tree", t, "-m", f"장중 시세 {q['t']}")
    g("push", "-f", "origin", f"{c}:refs/heads/live")


def loop(h, m):
    miss = 0
    while True:
        t0 = time.time()
        try:
            q = snapshot()
            if q:
                push(q)
                miss = 0
                print(q["t"], len(q["p"]), "종목", q["idx"], flush=True)
            else:
                miss += 1
                print("오늘 시세 없음", miss, flush=True)
        except Exception as e:
            print("실패", repr(e)[:200], flush=True)
        now = datetime.now(KST)
        if miss >= 4 and now > at(9, 50):
            done(False, "휴장일")
        if now >= at(h, m):
            done(True, f"{h}:{m:02d}까지 마침")
        time.sleep(max(5, min(EVERY - (time.time() - t0), (at(h, m) - now).total_seconds() + 1)))


if __name__ == "__main__":
    a = sys.argv[1:] or ["once"]
    if a[0] == "gate":
        gate()
    elif a[0] == "loop":
        loop(*map(int, a[1].split(":")))
    else:
        q = snapshot(a[1] if len(a) > 1 else None)
        if q:
            push(q)
        print(q["t"] if q else "오늘 시세 없음")
