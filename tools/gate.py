"""갱신 문지기 — GitHub 예약 실행은 몇 시간씩 늦게 시작되는 일이 잦다(2026년 11월부터 7~14시간). 그래서 하루에 여러 번 일찍 걸어 두고,
장 마감 자료가 나오는 시각(16:07)과 투자자별 매매가 확정되는 시각(20:20)에 맞춰 기다렸다가 한 번씩만 갱신한다.
- 지금 올라가 있는 자료가 마지막 목표 시각보다 먼저 만들어진 것이면: 바로 실행
- 이미 있으면: 다음 목표 시각까지 5시간 40분 안이면 기다렸다 실행, 아니면 끝
- 먼저 시작해 기다리거나 만드는 중인 실행이 있으면: 끝
결과: GITHUB_OUTPUT 에 go=1/0"""
import json, os, time, urllib.request
from datetime import datetime, timedelta, timezone

KST = timezone(timedelta(hours=9))
TARGETS = ((16, 7), (20, 20))
MAX_WAIT = timedelta(hours=5, minutes=40)
REPO, RUN, TOKEN = os.environ["GITHUB_REPOSITORY"], int(os.environ["GITHUB_RUN_ID"]), os.environ["GH_TOKEN"]


def out(go, why):
    print("실행" if go else "건너뜀", "·", why, flush=True)
    with open(os.environ["GITHUB_OUTPUT"], "a") as f:
        f.write(f"go={int(go)}\n")
    raise SystemExit(0)


def runs(q):
    r = urllib.request.Request(f"https://api.github.com/repos/{REPO}/actions/workflows/update.yml/runs?per_page=50&{q}",
                               headers={"Authorization": f"Bearer {TOKEN}", "Accept": "application/vnd.github+json"})
    return json.load(urllib.request.urlopen(r, timeout=30))["workflow_runs"]


def site_began():
    """지금 올라가 있는 사이트의 자료를 모으기 시작한 시각."""
    o, r = REPO.split("/")
    try:
        d = json.load(urllib.request.urlopen(f"https://{o}.github.io/{r}/data/meta.json?t={int(time.time())}", timeout=30))
        return datetime.strptime(d["began"], "%Y-%m-%d %H:%M").replace(tzinfo=KST)
    except Exception as e:
        print("사이트 확인 실패", str(e)[:80])
        return None


def last_target(now):
    """지금까지 지난 목표 시각 중 가장 늦은 것(평일만)."""
    d = now
    for _ in range(8):
        if d.weekday() < 5:
            for h, m in reversed(TARGETS):
                t = d.replace(hour=h, minute=m, second=0, microsecond=0)
                if t <= now:
                    return t
        d = (d - timedelta(days=1)).replace(hour=23, minute=59)
    return now


def next_target(now):
    d = now
    for _ in range(8):
        if d.weekday() < 5:
            for h, m in TARGETS:
                t = d.replace(hour=h, minute=m, second=0, microsecond=0)
                if t > now:
                    return t
        d = (d + timedelta(days=1)).replace(hour=0, minute=0)
    return now + timedelta(days=9)


def main():
    if os.environ.get("EVENT") != "schedule":
        out(True, "직접 실행")
    now = datetime.now(KST)
    if any(r["id"] < RUN for st in ("in_progress", "queued") for r in runs(f"status={st}")):
        out(False, "먼저 시작한 실행이 기다리거나 만드는 중")
    t0 = last_target(now)
    if not site_began() or site_began() < t0 - timedelta(minutes=5):
        out(True, f"{t0:%m-%d %H:%M} 갱신이 아직 없음")
    t1 = next_target(now)
    if t1 - now > MAX_WAIT:
        out(False, f"{t0:%m-%d %H:%M} 갱신 완료, 다음 {t1:%m-%d %H:%M}까지 멀음")
    print(f"{t1:%m-%d %H:%M}까지 기다림", flush=True)
    while datetime.now(KST) < t1:
        time.sleep(min(300, max(1, (t1 - datetime.now(KST)).total_seconds())))
    out(True, "목표 시각")


if __name__ == "__main__":
    main()
