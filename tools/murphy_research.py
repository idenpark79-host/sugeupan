"""John J. Murphy 『Technical Analysis of the Financial Markets』의 대표 규칙을 한국 주식 10년 데이터로 검증.
- 돌파 필터(3% 침투·2일 규칙), 4주 규칙(돈키언), 이동평균 교차(4-9-18, 50/200, 200일선), 오실레이터(RSI 다이버전스, 스토캐스틱, MACD)
- 패턴(이중 바닥, 역헤드앤숄더, 상승 삼각형, 깃발, 돌파 갭, 키 리버설)과 측정 목표치(패턴 높이만큼)
- 되돌림(38.2~61.8%), 볼린저 수축 돌파, 상대강도·OBV 선행
결과: research/murphy.json"""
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
mav = lambda n: C.rolling(n, min_periods=n).mean()
ma4, ma9, ma18, ma50 = mav(4), mav(9), mav(18), mav(50)
vol20 = V.rolling(20, min_periods=15).mean()
liq = amt20 >= 3e9
yang = C > O
ret1 = C.pct_change()
log("패널", C.shape)

S, STOP, TGT = {}, {}, {}
nanf = lambda: pd.DataFrame(np.nan, index=idx, columns=cols)

# ── 돌파 필터 ───────────────────────────────────────────────
hi60p = H.rolling(60, min_periods=50).max().shift(1)
lvl = hi60p.shift(1)                                    # 어제 기준 저항선
S["m_brk_2day"] = liq & (C.shift(1) > lvl) & (C > lvl) & (C >= lvl * 1.03) & ~((C.shift(2) > lvl.shift(1)))   # 2일 연속 종가 돌파 + 3% 침투
STOP["m_brk_2day"] = lvl * .97
S["m_brk_plain"] = liq & (C > hi60p) & ~(C.shift(1) > hi60p.shift(1))   # 필터 없는 첫 돌파 (비교용)
STOP["m_brk_plain"] = hi60p * .97
hi20p = H.rolling(20, min_periods=18).max().shift(1)
S["m_4week"] = liq & (C > hi20p) & ~(C.shift(1) > hi20p.shift(1))      # 4주 규칙: 4주 최고가 돌파
STOP["m_4week"] = None

# ── 이동평균 ────────────────────────────────────────────────
up3 = (ma4 > ma9) & (ma9 > ma18)
S["m_4918"] = liq & up3 & ~up3.shift(1).fillna(False)
S["m_gc50200"] = liq & (ma50 > ma[200]) & (ma50.shift(1) <= ma[200].shift(1))
S["m_ma200x"] = liq & (C > ma[200]) & (C.shift(1) <= ma[200].shift(1)) & (ma[200] > ma[200].shift(20))

# ── 오실레이터 ──────────────────────────────────────────────
rsi14 = SX._rsi(C, 14)
lo_prev = L.rolling(40, min_periods=30).min().shift(20)        # 20~60일 전 저점
rsi_prev = rsi14.rolling(40, min_periods=30).min().shift(20)
S["m_rsi_div"] = liq & (L <= L.rolling(20, min_periods=15).min()) & (L < lo_prev) & (rsi14 > rsi_prev + 5) & (rsi14 < 40) & yang
STOP["m_rsi_div"] = L * .98
S["m_rsi30_up"] = liq & (C > ma[200]) & (rsi14 > 30) & (rsi14.shift(1) <= 30)
ll14, hh14 = L.rolling(14).min(), H.rolling(14).max()
k_fast = 100 * (C - ll14) / (hh14 - ll14).replace(0, np.nan)
ks = k_fast.rolling(3).mean(); ds = ks.rolling(3).mean()
S["m_stoch"] = liq & (C > ma[200]) & (ks > ds) & (ks.shift(1) <= ds.shift(1)) & (ds < 20)
e12, e26 = C.ewm(span=12, adjust=False).mean(), C.ewm(span=26, adjust=False).mean()
macd = e12 - e26; sig = macd.ewm(span=9, adjust=False).mean()
S["m_macd_low"] = liq & (C > ma[200]) & (macd > sig) & (macd.shift(1) <= sig.shift(1)) & (macd < 0)
S["m_macd_zero"] = liq & (macd > 0) & (macd.shift(1) <= 0) & (macd > sig)

# ── 볼린저 수축 후 돌파 ──────────────────────────────────────
sd20 = C.rolling(20).std()
bw = 4 * sd20 / ma[20]
S["m_bb_squeeze"] = liq & (bw.shift(1) <= bw.rolling(120, min_periods=100).min().shift(1) * 1.15) & (C > ma[20] + 2 * sd20) & (V >= vol20 * 1.5)
STOP["m_bb_squeeze"] = ma[20] * .98

# ── 되돌림 (상승폭의 38.2~61.8%) ────────────────────────────
hh30 = H.rolling(28, min_periods=20).max().shift(3)
ll_b = L.rolling(60, min_periods=40).min().shift(30)
adv = hh30 / ll_b - 1
rt = (hh30 - L) / (hh30 - ll_b)
S["m_retrace"] = liq & (adv >= .25) & (rt >= .382) & (rt <= .618) & (C > H.shift(1)) & yang
STOP["m_retrace"] = hh30 - .786 * (hh30 - ll_b)
TGT["m_retrace"] = hh30

# ── 돌파 갭 · 키 리버설 ──────────────────────────────────────
base20 = (H.rolling(20).max().shift(1) / L.rolling(20).min().shift(1) - 1) <= .15
S["m_gap_brk"] = liq & base20 & (O > H.shift(1) * 1.01) & (L > H.shift(1)) & (C > H.rolling(20).max().shift(1)) & (V >= vol20 * 2)
STOP["m_gap_brk"] = H.shift(1) * .98
S["m_key_rev"] = liq & (L < L.rolling(20).min().shift(1)) & (C > H.shift(1)) & (V > vol20)
STOP["m_key_rev"] = L * .98

# ── 상대강도·OBV 선행 ────────────────────────────────────────
w = np.nan_to_num(P["cap"])
r_ = (ret1.fillna(0) * w).sum(axis=1) / (C.notna() * w).sum(axis=1).replace(0, np.nan)
kos = (1 + r_.fillna(0)).cumprod()
rs = C.div(kos, axis=0)
S["m_rs_lead"] = liq & (rs >= rs.rolling(60, min_periods=50).max().shift(1)) & (C < C.rolling(60).max().shift(1) * .97) & (C > ma[60])
obv = (np.sign(C.diff()).fillna(0) * V).cumsum()
S["m_obv_lead"] = liq & (obv >= obv.rolling(60, min_periods=50).max().shift(1)) & (C < C.rolling(60).max().shift(1) * .97) & (C > ma[60])

# ── 깃발 (깃대 10일 +15% 뒤 5~10일 횡보, 거래 감소, 상단 돌파) ─
pole = C.shift(10) / C.shift(20) - 1
hiF, loF = H.rolling(10).max().shift(1), L.rolling(10).min().shift(1)
vF, vP = V.rolling(10).mean().shift(1), V.rolling(10).mean().shift(11)
S["m_flag"] = liq & (pole >= .15) & (loF >= C.shift(20) + .5 * (C.shift(10) - C.shift(20))) & (vF < vP) & (C > hiF) & (V >= vol20)
STOP["m_flag"] = loF * .98
TGT["m_flag"] = hiF + (C.shift(10) - C.shift(20))
log("벡터 신호 완료")

# ── 피벗 기반 패턴: 이중 바닥 · 역헤드앤숄더 · 상승 삼각형 ─────
K = 5
Hn, Ln, Cn, On, Vn = (x.values.astype(float) for x in (H, L, C, O, V))
v20n = vol20.values
liqn = liq.fillna(False).values
for k_ in ("m_dbl_bottom", "m_inv_hs", "m_asc_tri"):
    S[k_] = np.zeros((nd, nc), bool); STOP[k_] = np.full((nd, nc), np.nan); TGT[k_] = np.full((nd, nc), np.nan)


def first_break(j, start, end, level, vmul):
    for t in range(start, min(end, nd)):
        if Cn[t, j] > level and Vn[t, j] >= v20n[t, j] * vmul and liqn[t, j]:
            return t
        if Cn[t, j] < level * .85:          # 패턴 무너짐
            return None
    return None


for j in range(nc):
    l, h = Ln[:, j], Hn[:, j]
    if np.isnan(l).all():
        continue
    lmin = pd.Series(l).rolling(2 * K + 1, center=True).min().values
    hmax = pd.Series(h).rolling(2 * K + 1, center=True).max().values
    pl = np.flatnonzero((l == lmin) & np.isfinite(l))
    ph = np.flatnonzero((h == hmax) & np.isfinite(h))
    # 이중 바닥: 3% 안의 두 저점(10~60일 간격), 가운데 고점이 8% 이상 위 → 가운데 고점 돌파
    for a, b in zip(pl[:-1], pl[1:]):
        if not (10 <= b - a <= 60) or abs(l[b] / l[a] - 1) > .03:
            continue
        mid = np.nanmax(h[a:b + 1])
        lo = min(l[a], l[b])
        if mid < max(l[a], l[b]) * 1.08:
            continue
        t = first_break(j, b + K, b + K + 30, mid, 1.5)
        if t is not None:
            S["m_dbl_bottom"][t, j] = True; STOP["m_dbl_bottom"][t, j] = lo * .98; TGT["m_dbl_bottom"][t, j] = mid + (mid - lo)
    # 역헤드앤숄더: 세 저점, 가운데가 5% 이상 낮고 양 어깨 6% 이내 → 목선 돌파
    for a, b, c in zip(pl[:-2], pl[1:-1], pl[2:]):
        if not (5 <= b - a <= 40 and 5 <= c - b <= 40):
            continue
        if l[b] > min(l[a], l[c]) * .95 or abs(l[a] / l[c] - 1) > .06:
            continue
        neck = max(np.nanmax(h[a:b + 1]), np.nanmax(h[b:c + 1]))
        t = first_break(j, c + K, c + K + 30, neck, 1.3)
        if t is not None:
            S["m_inv_hs"][t, j] = True; STOP["m_inv_hs"][t, j] = l[c] * .98; TGT["m_inv_hs"][t, j] = neck + (neck - l[b])
    # 상승 삼각형: 2% 안의 평평한 두 고점(10~60일 간격) + 그 사이·뒤 저점이 높아짐 → 상단 돌파
    for a, b in zip(ph[:-1], ph[1:]):
        if not (10 <= b - a <= 60) or abs(h[b] / h[a] - 1) > .02:
            continue
        lows = [p for p in pl if a < p < b + K * 2]
        if len(lows) < 2 or not all(l[x] < l[y] for x, y in zip(lows[:-1], lows[1:])):
            continue
        top = max(h[a], h[b])
        base = np.nanmin(l[a:b + 1])
        t = first_break(j, b + K, b + K + 20, top, 1.5)
        if t is not None:
            S["m_asc_tri"][t, j] = True; STOP["m_asc_tri"][t, j] = l[lows[-1]] * .98; TGT["m_asc_tri"][t, j] = top + (top - base)
for k_ in ("m_dbl_bottom", "m_inv_hs", "m_asc_tri"):
    S[k_] = pd.DataFrame(S[k_], index=idx, columns=cols)
    STOP[k_] = pd.DataFrame(STOP[k_], index=idx, columns=cols)
    TGT[k_] = pd.DataFrame(TGT[k_], index=idx, columns=cols)
S["_base"] = X["S"]["_base"]
for k in ("dip", "high52"):
    S["op_" + k] = X["S"][k]
log("패턴 신호 완료", {k: int(v.values.sum()) for k, v in S.items()})

# ── 청산 ────────────────────────────────────────────────────
reg, years = X["regime"], idx.year.values
ma5n, ma10n, ma20n = ma[5].values, ma[10].values, ma[20].values
lo10p = L.rolling(10).min().shift(1).values
atrn = atr.values


def exits(d, c, kind, hmax, stop_px=None, tgt=None, ks=2.5, cap=.10):
    e = On[np.minimum(d + 1, nd - 1), c]
    a = np.nan_to_num(atrn[d, c], nan=np.nanmedian(atrn))
    st = e - ks * a if stop_px is None else np.where(np.isfinite(stop_px), stop_px, e - ks * a)
    st = np.maximum(np.minimum(st, e * .995), e * (1 - cap))
    wv = np.minimum(d[:, None] + np.arange(1, hmax + 1)[None, :], nd - 1)
    cl, op = Cn[wv, c[:, None]], On[wv, c[:, None]]
    hs = cl <= st[:, None]
    if kind == "ma5":
        ht = cl > ma5n[wv, c[:, None]]
    elif kind == "ma20":
        ht = cl < ma20n[wv, c[:, None]]
    elif kind == "lo10":
        ht = cl < lo10p[wv, c[:, None]]
    elif kind == "tgt":
        tt = np.where(np.isfinite(tgt), tgt, e * 1.15)
        ht = cl >= tt[:, None]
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


EX = {"mr5": ("ma5", 10), "h20": ("hold", 20), "tr20": ("ma20", 60), "lo10": ("lo10", 60), "tgt": ("tgt", 40)}


def stat(r, dy):
    s = SX._stat(r, dy)
    if s:
        s["med"] = round(float(np.median(r)) * 100, 2)
    return s


res = {"asof": str(idx[-1].date()), "regime_now": str(reg[-1]), "setups": {}}
for key, sg in S.items():
    m = sg.fillna(False).values.astype(bool).copy() if isinstance(sg, pd.DataFrame) else sg.copy()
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
    sp = STOP.get(key)
    sp = sp.values[d, c] if isinstance(sp, pd.DataFrame) else None
    tg = TGT.get(key)
    tg = tg.values[d, c] if isinstance(tg, pd.DataFrame) else None
    out = {"n": int(len(d)), "today": today, "today_list": tl[:30], "rules": {}}
    for rn, (kind, hm) in EX.items():
        if rn == "tgt" and tg is None and key != "_base":
            continue
        tg_ = tg if tg is not None else np.full(len(d), np.nan)
        for sname, spx in (("ATR", None), ("구조", sp)):
            if sname == "구조" and spx is None:
                continue
            r, dy = exits(d, c, kind, hm, spx, tg_)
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
    log(key, out["n"], "today", today, {k: (v["all"] or {}).get("avg") for k, v in out["rules"].items()})
# 기준(무작위)에는 tgt 규칙이 없으므로 +15% 목표로 대체
json.dump(res, open(OUT / "murphy.json", "w"), ensure_ascii=False, indent=1)
log("끝")
