"""Edwards & Magee 『Technical Analysis of Stock Trends』의 대표 규칙을 한국 주식 10년 데이터로 검증.
- 패턴: 원형 바닥(접시), 휴면 바닥, 섬꼴 반전, 대칭 삼각형, 삼중 바닥, 측정(급진) 갭
- 청산: Magee의 '기준점(basing point)' 추적 손절 — 최근 확인된 단기 저점 아래 3%로 손절선을 끌어올림
결과: research/em.json"""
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
idx, cols = C.index, C.columns
nd, nc = C.shape
ma, atr, amt20 = X["ma"], X["atr"], X["amt20"]
vol20 = V.rolling(20, min_periods=15).mean()
liq = amt20 >= 3e9
yang = C > O
log("패널", C.shape)
S = {}

# 원형 바닥(접시): 90~120일 전 왼쪽 테두리, 가운데 바닥이 25% 이상 아래, 20일선 상승 전환 → 왼쪽 테두리 거래량 돌파
rim = H.rolling(30, min_periods=25).max().shift(90)
bot = L.rolling(70, min_periods=60).min().shift(20)
S["e_saucer"] = liq & (bot <= rim * .75) & (ma[20] > ma[20].shift(10)) & (C > rim) & ~(C.shift(1) > rim.shift(1)) & (V >= vol20 * 1.5)
# 휴면 바닥: 60일 폭 20% 이내 + 거래 위축(60일 평균 거래량이 1년 평균의 70% 미만) → 거래량 3배로 60일 고점 돌파
rng60 = H.rolling(60).max().shift(1) / L.rolling(60).min().shift(1) - 1
S["e_dormant"] = liq & (rng60 <= .20) & (V.rolling(60).mean().shift(1) < V.rolling(250, min_periods=200).mean().shift(1) * .7) & \
    (V >= vol20 * 3) & (C > H.rolling(60).max().shift(1))
# 섬꼴 반전(바닥): 2~10일 전 하락 갭 → 오늘 상승 갭으로 섬을 남김
gdn = H < L.shift(1)
gdn_recent = gdn.shift(2).rolling(9, min_periods=1).max().fillna(0).astype(bool)
isl_hi = H.rolling(10).max().shift(1)
S["e_island"] = liq & gdn_recent & (L > H.shift(1)) & (L > isl_hi * .995) & (C < C.shift(15))
# 측정(급진) 갭: 상승 추세 중 10일 +10% 이상 오른 뒤 미체결 상승 갭
S["e_runaway"] = liq & (C > ma[20]) & (ma[20] > ma[60]) & (C.shift(1) / C.shift(11) - 1 >= .10) & (L > H.shift(1)) & (V >= vol20 * 1.5)

# 피벗 패턴: 대칭 삼각형, 삼중 바닥
K = 5
Hn, Ln, Cn, On, Vn = (x.values.astype(float) for x in (H, L, C, O, V))
v20n, liqn = vol20.values, liq.fillna(False).values
tri, trip = np.zeros((nd, nc), bool), np.zeros((nd, nc), bool)
for j in range(nc):
    h, l = Hn[:, j], Ln[:, j]
    if np.isnan(l).all():
        continue
    lmin = pd.Series(l).rolling(2 * K + 1, center=True).min().values
    hmax = pd.Series(h).rolling(2 * K + 1, center=True).max().values
    pl = np.flatnonzero((l == lmin) & np.isfinite(l))
    ph = np.flatnonzero((h == hmax) & np.isfinite(h))
    # 대칭 삼각형: 낮아지는 두 고점 + 높아지는 두 저점 (15~80일) → 고점 연결선 거래량 돌파
    for a, b in zip(ph[:-1], ph[1:]):
        if not (15 <= b - a <= 80) or not (h[b] < h[a] * .98):
            continue
        lows = [p for p in pl if a < p < b + 2 * K]
        if len(lows) < 2 or not (l[lows[-1]] > l[lows[0]] * 1.02):
            continue
        slope = (h[b] - h[a]) / (b - a)
        for t in range(b + K, min(b + K + 25, nd)):
            line = h[b] + slope * (t - b)
            if Cn[t, j] > line and Vn[t, j] >= v20n[t, j] * 1.5 and liqn[t, j]:
                tri[t, j] = True
                break
            if Cn[t, j] < l[lows[-1]]:
                break
    # 삼중 바닥: 4% 안의 세 저점 (각 8~60일 간격) → 그 사이 최고점 거래량 돌파
    for a, b, c in zip(pl[:-2], pl[1:-1], pl[2:]):
        if not (8 <= b - a <= 60 and 8 <= c - b <= 60):
            continue
        lo3 = [l[a], l[b], l[c]]
        if max(lo3) / min(lo3) - 1 > .04:
            continue
        top = np.nanmax(h[a:c + 1])
        for t in range(c + K, min(c + K + 30, nd)):
            if Cn[t, j] > top and Vn[t, j] >= v20n[t, j] * 1.5 and liqn[t, j]:
                trip[t, j] = True
                break
            if Cn[t, j] < min(lo3) * .95:
                break
S["e_sym_tri"] = pd.DataFrame(tri, index=idx, columns=cols)
S["e_triple"] = pd.DataFrame(trip, index=idx, columns=cols)
S["_base"] = X["S"]["_base"]
for k in ("high52", "flag", "gap", "tri", "rs", "dip"):
    if k in X["S"]:
        S["op_" + k] = X["S"][k]
log("신호", {k: int(np.asarray(v.fillna(False) if isinstance(v, pd.DataFrame) else v).sum()) for k, v in S.items()})

# 기준점(basing point): 앞뒤 3봉 중 가장 낮은 저가, 3봉 뒤에 확인됨
lmin3 = L.rolling(7, center=True).min()
bp = L.where(L == lmin3).shift(3).ffill().values          # t 시점에 확인된 최근 기준점
reg, years = X["regime"], idx.year.values
ma5n, ma20n = ma[5].values, ma[20].values
atrn = atr.values


def exits(d, c, kind, hmax, ks=2.5, cap=.10):
    e = On[np.minimum(d + 1, nd - 1), c]
    a = np.nan_to_num(atrn[d, c], nan=np.nanmedian(atrn))
    st0 = np.maximum(e - ks * a, e * (1 - cap))
    wv = np.minimum(d[:, None] + np.arange(1, hmax + 1)[None, :], nd - 1)
    cl, op = Cn[wv, c[:, None]], On[wv, c[:, None]]
    if kind == "basing":
        b_ = bp[wv, c[:, None]] * .97
        b_ = np.where(np.isfinite(b_), b_, -np.inf)
        trail = np.maximum.accumulate(np.maximum(b_, st0[:, None]), axis=1)
        hs = cl <= trail
        ht = np.zeros_like(hs)
    else:
        hs = cl <= st0[:, None]
        if kind == "ma5":
            ht = cl > ma5n[wv, c[:, None]]
        elif kind == "ma20":
            ht = cl < ma20n[wv, c[:, None]]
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


EX = {"mr5": ("ma5", 10), "h20": ("hold", 20), "tr20": ("ma20", 60), "basing": ("basing", 60)}


def stat(r, dy):
    s = SX._stat(r, dy)
    if s:
        s["med"] = round(float(np.median(r)) * 100, 2)
    return s


res = {"asof": str(idx[-1].date()), "regime_now": str(reg[-1]), "setups": {}}
for key, sg in S.items():
    m = sg.fillna(False).values.astype(bool).copy()
    today = int(m[-1].sum())
    tl = [cols[j] for j in np.flatnonzero(m[-1])]
    m[:250] = False
    m[nd - 61:] = False
    d, c = np.nonzero(m)
    if len(d) < 40:
        res["setups"][key] = {"n": int(len(d)), "today": today}
        log(key, "표본 부족", len(d))
        continue
    if key != "_base":
        df = pd.DataFrame({"d": d, "c": c, "a": amt20.values[d, c]}).sort_values(["d", "a"], ascending=[True, False]).groupby("d").head(20)
        d, c = df.d.values, df.c.values
    out = {"n": int(len(d)), "today": today, "today_list": tl[:30], "rules": {}}
    for rn, (kind, hm) in EX.items():
        r, dy = exits(d, c, kind, hm)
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
        out["rules"][f"{rn}|ATR"] = st
    res["setups"][key] = out
    log(key, out["n"], "today", today, {k: (v["all"] or {}).get("avg") for k, v in out["rules"].items()})
json.dump(res, open(OUT / "em.json", "w"), ensure_ascii=False, indent=1)
log("끝")
