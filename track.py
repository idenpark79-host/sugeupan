"""추천 성적 누적 — 매일 1주·1개월 추천을 기록하고, 이후 실제 시세로 채점

규칙(백테스트와 동일): 추천 다음 거래일 시가에 매수 → 목표가 도달 시 익절, 손절가 이탈 시 손절,
기간(1주=5거래일, 1개월=20거래일)이 지나면 종가에 정리. 비용 0.25% 차감. 같은 날 둘 다 닿으면 손절로 처리.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from rebound import RSI_EXIT

COLS = ["date", "code", "name", "rank", "prob", "exp", "src", "ref", "target", "stop",
        "status", "entry", "exit_date", "exit", "ret", "days", "h"]
OBJ = ("exit_date", "status", "src", "name", "date", "code")


def _obj(df):
    for c in OBJ:
        df[c] = df[c].astype(object)
    return df


def load(path: Path) -> pd.DataFrame:
    if path.exists():
        df = pd.read_csv(path, dtype={"code": str, "date": str, "exit_date": str}).reindex(columns=COLS)
    else:
        df = pd.DataFrame(columns=COLS)
    df["h"] = pd.to_numeric(df["h"], errors="coerce").fillna(20).astype(int)     # 예전 기록은 1개월
    return _obj(df)


def add_today(tr: pd.DataFrame, date: str, picks: list, h: int, n: int = 10) -> pd.DataFrame:
    if len(tr) and ((tr.date == date) & (tr.h == h)).any():
        return tr                                        # 같은 날 재실행 시 중복 기록 방지
    rows = [{"date": date, "code": p["code"], "name": p["name"], "rank": i, "prob": round(p["prob"], 4),
             "exp": round(p.get("exp", np.nan), 5), "src": p.get("grade", ""),
             "ref": p["close"], "target": round(p["target"]), "stop": round(p["stop"]),
             "status": "open", "h": h} for i, p in enumerate(picks[:n], 1)]
    if not rows:
        return tr
    return _obj(pd.concat([tr, pd.DataFrame(rows, columns=COLS)], ignore_index=True))


def _rule_of(src):
    if str(src) == "wash":                                   # 급락 반등(rebound.py): 2일 RSI가 RSI_EXIT를 넘은 다음 날 시가, 최대 15거래일
        import rebound
        return ("rsi2", rebound.HMAX)
    try:
        import setups
        sx = setups.SETUPS.get(str(src))
        if not sx:
            return None
        r = setups.RULES[sx["rule"]]
        if str(src) in setups.POLICY.get("rev_keys", ()):                # 운용 정책: 반등형 최대 보유일
            r = (r[0], setups.POLICY.get("hmax_rev", r[1])) + tuple(r[2:])
        return r
    except Exception:
        return None


def _rsi2(c):
    import rebound
    return rebound.rsi(c.to_frame(), 2).iloc[:, 0]


def update(tr: pd.DataFrame, prices: dict, cost: float = 0.0025) -> pd.DataFrame:
    tr = _obj(tr.copy())
    for i, r in tr[tr.status == "open"].iterrows():
        df = prices.get(r.code)
        if df is None:
            continue
        H = int(r.h) if pd.notna(r.h) else 20
        after = df[df.index > pd.Timestamp(r.date)]
        if after.empty:
            continue
        entry = float(after.Open.iloc[0])
        if not entry > 0:
            continue
        tr.at[i, "entry"] = entry
        done = None
        rule = _rule_of(r.src)
        if rule:                                   # 매매 기법 추천: 백테스트와 같은 규칙(종가 기준 손절·이평선 청산, 다음 날 시가 매도)
            kind, hmax = rule[0], rule[1]
            cl = df.Close.astype(float)
            mav = {"ma5": cl.rolling(5).mean(), "ma10": cl.rolling(10).mean(), "ma20": cl.rolling(20).mean(), "rsi2": _rsi2(cl)}.get(kind)
            seq = after.iloc[:hmax]
            for k, (t, row) in enumerate(seq.iterrows(), 1):
                hit_s = row.Close <= r.stop
                hit_t = False
                if mav is not None and pd.notna(mav.get(t)):
                    hit_t = mav[t] > RSI_EXIT if kind == "rsi2" else row.Close > mav[t] if kind == "ma5" else row.Close < mav[t]
                if hit_s or hit_t:
                    nxt = after.iloc[k] if k < len(after) else None
                    if nxt is None:
                        break                      # 다음 날 시가가 아직 없음 → 진행 중
                    done = (after.index[k], float(nxt.Open), k + 1)
                    break
            if done is None and len(after) >= hmax:
                done = (after.index[hmax - 1], float(after.Close.iloc[hmax - 1]), hmax)
            H = hmax
        for k, (t, row) in enumerate(after.iloc[:H].iterrows() if not rule else [], 1):
            if row.Low <= r.stop:
                done = (t, min(row.Open, r.stop) if k > 1 else min(entry, r.stop), k)
                break
            if row.High >= r.target:
                done = (t, max(row.Open, r.target) if k > 1 else max(entry, r.target), k)
                break
        if done is None and len(after) >= H:
            done = (after.index[H - 1], float(after.Close.iloc[H - 1]), H)
        if done:
            t, px, k = done
            ret = float(px) / entry - 1 - cost
            tr.at[i, "status"] = "win" if ret > 0 else "loss"
            tr.at[i, "exit_date"] = t.strftime("%Y-%m-%d")
            tr.at[i, "exit"] = float(px)
            tr.at[i, "ret"] = ret
            tr.at[i, "days"] = k
        else:
            tr.at[i, "ret"] = float(after.Close.iloc[-1]) / entry - 1        # 진행 중: 현재 평가 수익
            tr.at[i, "days"] = len(after)
    return tr


def _summary(tr: pd.DataFrame) -> dict:
    closed = tr[tr.status.isin(["win", "loss"])]
    opened = tr[tr.status == "open"]
    s = {"total": int(len(tr)), "closed": int(len(closed)), "open": int(len(opened)),
         "days": int(tr.date.nunique()) if len(tr) else 0, "since": tr.date.min() if len(tr) else None}
    if len(closed):
        s.update(win=float((closed.ret > 0).mean()), avg=float(closed.ret.mean()),
                 expected=float(pd.to_numeric(closed.prob).mean()),
                 expectedAvg=float(pd.to_numeric(closed.exp).mean()) if closed.exp.notna().any() else None,
                 best=float(closed.ret.max()), worst=float(closed.ret.min()))
        m = closed.assign(m=closed.date.str[:7]).groupby("m")
        s["monthly"] = [[k, float(g.ret.mean()), float((g.ret > 0).mean()), int(len(g))] for k, g in m]

    def rows(df):
        return [[r.date, r.code, r.name, int(r.rank), round(float(r.prob) * 100, 1), r.ref, r.target, r.stop,
                 r.status, None if pd.isna(r.entry) else float(r.entry),
                 None if pd.isna(r.ret) else round(float(r.ret) * 100, 2),
                 None if pd.isna(r.days) else int(r.days), None if pd.isna(r.exit_date) else r.exit_date,
                 None if pd.isna(r.exp) else round(float(r.exp) * 100, 2)]
                for r in df.itertuples()]
    s["openRows"] = rows(opened.sort_values(["date", "rank"], ascending=[False, True]).head(40))
    s["closedRows"] = rows(closed.sort_values("exit_date", ascending=False).head(40))
    return s


def summary(tr: pd.DataFrame) -> dict:
    return {"h": {str(h): _summary(tr[tr.h == h]) for h in (5, 10, 15, 20, 60)}}


def history(tr: pd.DataFrame, prices: dict, kospi: pd.Series | None = None, days: int = 120) -> dict:
    """추천 날짜별: 추천 종목이 이후 실제로 어떻게 움직였는지(추천일 종가 대비 매일 종가 %), 같은 기간 코스피."""
    if not len(tr):
        return {"dates": [], "rows": {}, "kospi": {}}
    dates = sorted(tr.date.unique(), reverse=True)[:days]
    out, kp = {}, {}
    for d in dates:
        rows = []
        for r in tr[tr.date == d].sort_values(["h", "rank"]).itertuples():
            df = prices.get(r.code)
            path, hi, lo, now = [], None, None, None
            if df is not None and len(df):
                after = df[df.index > pd.Timestamp(d)].iloc[:max(int(r.h), 60)]
                if len(after):
                    path = [round((float(c) / float(r.ref) - 1) * 100, 2) for c in after.Close]
                    hi = round((float(after.High.iloc[:int(r.h)].max()) / float(r.ref) - 1) * 100, 2)
                    lo = round((float(after.Low.iloc[:int(r.h)].min()) / float(r.ref) - 1) * 100, 2)
                    now = float(after.Close.iloc[-1])
            rows.append([r.code, r.name, int(r.h), int(r.rank), float(r.ref), float(r.target), float(r.stop), r.status,
                         None if pd.isna(r.ret) else round(float(r.ret) * 100, 2), None if pd.isna(r.exit_date) else r.exit_date,
                         path, hi, lo, now])
        out[d] = rows
        if kospi is not None and len(kospi):
            k = kospi[kospi.index > pd.Timestamp(d)].iloc[:60]
            base = kospi[kospi.index <= pd.Timestamp(d)]
            if len(k) and len(base):
                kp[d] = [round((float(v) / float(base.iloc[-1]) - 1) * 100, 2) for v in k]
    return {"dates": dates, "rows": out, "kospi": kp,
            "cols": ["code", "name", "h", "rank", "ref", "target", "stop", "status", "ret", "exit", "path", "hi", "lo", "now"]}


def exit_signals(tr: pd.DataFrame, prices: dict, lookback_days: int = 120) -> dict:
    """최근 매매 기법 추천 종목마다, 그 기법의 매도 규칙이 오늘 종가까지 발동했는지 계산한다 (주문 도우미의 매도 근거).
    매도 규칙은 백테스트와 같다: 종가가 손절가 이하, 5일선 회복(반등형) / 10·20일선 이탈(추세형), 또는 최대 보유일 경과.
    결과: {code: {"reason", "since"(발동일), "setup", "date"(추천일), "stop"}} — 계좌 정보는 없음(공개 데이터)."""
    out = {}
    if tr is None or not len(tr):
        return out
    tr = tr.copy()
    tr["date"] = tr["date"].astype(str)
    cut = (pd.Timestamp.today() - pd.Timedelta(days=lookback_days)).strftime("%Y-%m-%d")
    rows = tr[(tr.date >= cut)].sort_values("date")
    for _, r in rows.iterrows():
        rule = _rule_of(r.src)
        df = prices.get(str(r.code))
        if not rule or df is None or not len(df):
            continue
        kind, hmax = rule[0], rule[1]
        cl = df.Close.astype(float)
        after = df[df.index > pd.Timestamp(r.date)]
        if not len(after):
            continue
        mav = {"ma5": cl.rolling(5).mean(), "ma10": cl.rolling(10).mean(), "ma20": cl.rolling(20).mean(), "rsi2": _rsi2(cl)}.get(kind)
        reason, since = None, None
        for k, (t, row) in enumerate(after.iloc[:hmax].iterrows(), 1):
            if pd.notna(r.stop) and row.Close <= float(r.stop):
                reason, since = "손절가 이하 종가", t
                break
            if mav is not None and pd.notna(mav.get(t)):
                if kind == "rsi2" and mav[t] > RSI_EXIT:
                    reason, since = "단기 반등", t
                    break
                if kind == "ma5" and row.Close > mav[t]:
                    reason, since = "5일선 회복", t
                    break
                if kind in ("ma10", "ma20") and row.Close < mav[t]:
                    reason, since = ("10일선 이탈" if kind == "ma10" else "20일선 이탈"), t
                    break
        if reason is None and len(after) >= hmax:
            reason, since = f"최대 보유 {hmax}거래일 경과", after.index[hmax - 1]
        out[str(r.code)] = {"reason": reason, "since": str(pd.Timestamp(since).date()) if since is not None else None,
                            "setup": str(r.src), "date": str(r.date), "stop": None if pd.isna(r.stop) else round(float(r.stop))}
    return out
