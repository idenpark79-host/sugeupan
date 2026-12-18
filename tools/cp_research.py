"""차트 교육 채널에서 다루는 한국식 차트 매매 기법(기준봉·기준가·세력가·돌파·눌림목·추세)을 규칙으로 옮겨
10년 실데이터로 검증한다. 손절은 '기준 이탈'(구조 손절, 최대 −10%)과 ATR 손절을 비교한다.
결과: research/cp.json"""
from __future__ import annotations
import json, os, sys, time
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import site_build as sb, setups as SX

OUT = Path("research"); OUT.mkdir(exist_ok=True)
t0 = time.time()
log = lambda *a: print(f"[{time.time() - t0:6.0f}s]", *a, flush=True)
src = sb.Source(bool(os.environ.get("DEMO")))
lst = src.listing()
u = lst[(lst.Marcap >= 1e11) & lst.Code.str.endswith("0") & ~lst.Name.str.contains("스팩|리츠")].sort_values("Marcap", ascending=False)
codes = list(u.Code)[:300] if os.environ.get("DEMO") else list(u.Code)
pr = src.scan_prices(codes, 10)
pr = {c: d[["Open", "High", "Low", "Close", "Volume"]] for c, d in pr.items()}
P = SX._panel(pr, dict(zip(lst.Code, lst.Marcap)), None)
X = SX._signals(P)
C, O, H, L, V = P["C"], P["O"], P["H"], P["L"], P["V"]
idx = C.index
nd = len(idx)
ma, atr, amt20 = X["ma"], X["atr"], X["amt20"]
ma120 = C.rolling(120, min_periods=120).mean()
vol20 = V.rolling(20, min_periods=15).mean()
ret1 = C.pct_change()
body = (C - O) / O
liq = amt20 >= 3e9
yang = C > O
log("패널", C.shape)


# ── 기준봉: 거래량 3배 이상 + 7% 이상 장대양봉 (몸통 5% 이상)
kb = (ret1 >= .07) & (body >= .05) & (V >= vol20.shift(1) * 3) & liq
kb_o = O.where(kb).ffill(limit=20).shift(1)
kb_c = C.where(kb).ffill(limit=20).shift(1)
kb_v = V.where(kb).ffill(limit=20).shift(1)
kb_mid = (kb_o + kb_c) / 2
kb_any = kb.rolling(20, min_periods=1).max().shift(1).fillna(0).astype(bool)
kb_age3 = ~kb.rolling(3, min_periods=1).max().fillna(0).astype(bool)  # 기준봉 뒤 최소 3일

# ── 세력가: 최근 60일 안의 대량거래(거래량 5배 이상) 봉의 평균가 (고+저+종)/3
big = (V >= vol20.shift(1) * 5) & liq
tp = (H + L + C) / 3
fp = tp.where(big).ffill(limit=60).shift(5)          # 5일 이상 지난 대량거래만
big_recent = big.rolling(5, min_periods=1).max().fillna(0).astype(bool)

# ── 돌파: 60일 최고가 돌파 + 거래량 2배
hi60p = H.rolling(60, min_periods=50).max().shift(1)
brk = (C > hi60p) & (V >= vol20.shift(1) * 2) & yang & liq
brk_lv = hi60p.where(brk).ffill(limit=15).shift(3)   # 3~15일 전 돌파
brk_any = brk.rolling(13, min_periods=1).max().shift(3).fillna(0).astype(bool)
hi_since = H.rolling(15, min_periods=1).max()

# ── 박스권: 직전 40일 고저 폭 25% 이내
hi40p, lo40p = H.rolling(40, min_periods=35).max().shift(1), L.rolling(40, min_periods=35).min().shift(1)
box = (hi40p / lo40p - 1) <= .25

# ── 정배열
up = (ma[5] > ma[20]) & (ma[20] > ma[60]) & (ma[20] > ma[20].shift(5))
down3 = (ret1 < 0) & (ret1.shift(1) < 0)

# ── 급등: 최근 10일 안에 5일 수익 +30%
surge = (C / C.shift(5) - 1 >= .30).rolling(10, min_periods=1).max().fillna(0).astype(bool)
peak10 = H.rolling(10, min_periods=1).max()

lw = (np.minimum(O, C) - L)
hammer = (lw >= 2 * (C - O).abs()) & (lw >= (H - L) * .5)
lo20p = L.rolling(20, min_periods=15).min().shift(1)

S, STOP = {}, {}
S["kb_mid"] = liq & kb_any & kb_age3 & (L <= kb_mid * 1.01) & (C >= kb_mid) & yang & (V < kb_v * .5)
STOP["kb_mid"] = kb_o * .99                     # 기준봉 시가 이탈 시 손절
S["kb_open"] = liq & kb_any & kb_age3 & (L <= kb_o * 1.01) & (C >= kb_o) & yang & (V < kb_v * .5)
STOP["kb_open"] = kb_o * .97
S["force"] = liq & ~big_recent & fp.notna() & (L <= fp * 1.02) & (C >= fp) & yang & (C > ma[60])
STOP["force"] = fp * .97                         # 세력가 이탈 시 손절
S["retest"] = liq & brk_any & brk_lv.notna() & (L <= brk_lv * 1.02) & (C >= brk_lv) & yang & (hi_since > brk_lv * 1.05)
STOP["retest"] = brk_lv * .97                    # 돌파선 아래로 다시 들어오면 손절
S["box"] = liq & box & (C > hi40p) & (V >= vol20.shift(1) * 2) & yang
STOP["box"] = hi40p * .97
S["brk60"] = brk
STOP["brk60"] = hi60p * .97
S["ma20pull"] = liq & up & (L <= ma[20] * 1.02) & (C > ma[20]) & yang & (V <= vol20) & down3.shift(1).fillna(False)
STOP["ma20pull"] = ma[20] * .97
S["ma5pull"] = liq & up & (L <= ma[5]) & (C > ma[5]) & yang & (V <= vol20) & (C / ma[20] < 1.12)
STOP["ma5pull"] = ma[10] * .98
S["surge_pull"] = liq & surge & (C <= peak10 * .88) & (C >= peak10 * .72) & (L <= ma[10] * 1.02) & (C > ma[10]) & yang
STOP["surge_pull"] = ma[20] * .98
S["hammer"] = liq & (C > ma[60]) & (L <= lo20p) & hammer
STOP["hammer"] = L * .99
S["golden"] = liq & (ma[5] > ma[20]) & (ma[5].shift(1) <= ma[20].shift(1)) & (ma[20] > ma[60]) & (V >= vol20)
STOP["golden"] = ma[60] * .98
S["_base"] = X["S"]["_base"]
# 기존 운영 기법 비교
for k in ("dip", "rsi2", "pull", "high52"):
    S["op_" + k] = X["S"][k]
log("신호 정의 완료")

reg, years = X["regime"], idx.year.values
Cn, On, Ln = C.values.astype(float), O.values.astype(float), L.values.astype(float)
ma5n, ma10n, ma20n = ma[5].values, ma[10].values, ma[20].values
atrn = atr.values


def exits(d, c, kind, hmax, stop_px=None, ks=2.5, cap=.10):
    e = On[np.minimum(d + 1, nd - 1), c]
    a = np.nan_to_num(atrn[d, c], nan=np.nanmedian(atrn))
    st = e - ks * a if stop_px is None else np.where(np.isfinite(stop_px), stop_px, e - ks * a)
    st = np.maximum(np.minimum(st, e * .995), e * (1 - cap))
    w = np.minimum(d[:, None] + np.arange(1, hmax + 1)[None, :], nd - 1)
    cl, op = Cn[w, c[:, None]], On[w, c[:, None]]
    hs = cl <= st[:, None]
    if kind == "ma5":
        ht = cl > ma5n[w, c[:, None]]
    elif kind == "ma10":
        ht = cl < ma10n[w, c[:, None]]
    elif kind == "ma20":
        ht = cl < ma20n[w, c[:, None]]
    elif kind.startswith("t"):                     # 목표 수익률 (종가 기준)
        ht = cl >= e[:, None] * (1 + float(kind[1:]) / 100)
    else:
        ht = np.zeros_like(hs)
    B = hmax + 1
    fs = np.where(hs.any(1), hs.argmax(1), B)
    ft = np.where(ht.any(1), ht.argmax(1), B)
    r = np.arange(len(d))
    nxt = lambda k: np.where(k + 1 < hmax, op[r, np.minimum(k + 1, hmax - 1)], cl[r, np.minimum(k, hmax - 1)])
    stopped = (fs < B) & (fs <= ft)
    hit = (ft < B) & ~stopped
    px = np.where(stopped, nxt(fs), np.where(hit, nxt(ft), cl[:, -1]))
    days = np.where(stopped, fs + 2, np.where(hit, ft + 2, hmax))
    return px / e - 1 - SX.COST, np.minimum(days, hmax)


EX = {"5일선 회복 매도(10일)": ("ma5", 10), "10일 보유": ("hold", 10), "20일 보유": ("hold", 20),
      "10일선 이탈 매도(30일)": ("ma10", 30), "20일선 이탈 매도(60일)": ("ma20", 60), "+10% 익절(20일)": ("t10", 20), "+7% 익절(15일)": ("t7", 15)}


def stat(r, dy):
    s = SX._stat(r, dy)
    if s:
        s["med"] = round(float(np.median(r)) * 100, 2)
    return s


res = {"asof": str(idx[-1].date()), "regime_now": str(reg[-1]), "setups": {}}
for key, sig in S.items():
    m = sig.fillna(False).values.copy()
    today = int(m[-1].sum())
    tl = [P["codes"][j] for j in np.flatnonzero(m[-1])]
    m[:250] = False
    m[nd - 61:] = False
    d, c = np.nonzero(m)
    if len(d) < 40:
        res["setups"][key] = {"n": int(len(d)), "today": today}
        continue
    if key != "_base":
        df = pd.DataFrame({"d": d, "c": c, "a": amt20.values[d, c]}).sort_values(["d", "a"], ascending=[True, False]).groupby("d").head(20)
        d, c = df.d.values, df.c.values
    sp = STOP[key].values[d, c] if key in STOP else None
    out = {"n": int(len(d)), "today": today, "today_list": tl[:30], "rules": {}}
    for rn, (kind, hm) in EX.items():
        for sname, spx in (("ATR", None), ("구조", sp)):
            if sname == "구조" and spx is None:
                continue
            r, dy = exits(d, c, kind, hm, spx)
            ok = np.isfinite(r)
            rg = reg[d]
            st = {"all": stat(r[ok], dy[ok])}
            for g in ("on", "mid", "off"):
                st[g] = stat(r[ok & (rg == g)], dy[ok & (rg == g)])
            st["recent"] = stat(r[ok & (years[d] >= years[-1] - 1)], dy[ok & (years[d] >= years[-1] - 1)])
            yy = {}
            for y in np.unique(years[d]):
                s_ = stat(r[ok & (years[d] == y)], dy[ok & (years[d] == y)])
                if s_:
                    yy[str(y)] = s_["avg"]
            st["years"] = yy
            out["rules"][f"{rn}|{sname}"] = st
    res["setups"][key] = out
    a = out["rules"].get("10일 보유|ATR", {}).get("all")
    log(key, out["n"], "today", today, a)
json.dump(res, open(OUT / "cp.json", "w"), ensure_ascii=False, indent=1)
log("끝")
