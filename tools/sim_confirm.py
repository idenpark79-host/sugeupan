"""확인 시험: 코너스 RSI만 더하거나 rsi2 대신 쓸 때, 종목당 비중을 줄일 때. 결과: research/confirm.json
채택: 최대 낙폭 -20% 이내에서 두 반쪽 샤프가 모두 지금 규칙(당시 시총 기준)보다 낮지 않은 것 중 연수익 최대."""
import sim_books as B, json
cur = B.cur; R = {}
for nm, k in {"now": cur, "now+crsi": cur | {"crsi"}, "crsi for rsi2": (cur - {"rsi2"}) | {"crsi"}, "crsi+dip": {"crsi", "dip"}, "crsi": {"crsi"}, "crsi+rsi30": {"crsi", "rsi30"}}.items():
    for per in (.04, .05, .07):
        for al in (False, True):
            x = B.go(k, {"per": per, "slots": 5}, al); key = f"{nm} | {'항상' if al else '월별'} | {per}"; R[key] = x
            print("확인", key, [[x[h][q] for q in ("cagr", "mdd", "sharpe", "n", "win", "avg")] for h in ("all", "h1", "h2")], x["wins"], flush=True)
json.dump(R, open(B.S.OUT / "confirm.json", "w"), ensure_ascii=False, indent=1, default=float)
