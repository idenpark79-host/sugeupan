"""William O'Neil 『How to Make Money in Stocks』(4판)과 Thomas Bulkowski 『Encyclopedia of Chart Patterns』(2판)의
대표 규칙을 한국 주식 10년 데이터로 검증.
O'Neil: 컵앤핸들(피벗 돌파·거래량 +40%·피벗 5% 이내), 평평한 바닥, 하이 타이트 플래그, RS 80 이상(L),
        매도 규칙(−8% 손절·+20% 익절·3주 안 +20%면 8주 보유), 시장 방향(M: 분산일·팔로스루)
Bulkowski: 상승 돌파 순위 상위 패턴 — 파이프 바닥(주봉), 세 개의 상승 골짜기, 이브&이브 이중 바닥
결과: research/book3.json"""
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
ma50 = C.rolling(50, min_periods=50).mean()
vol50 = V.rolling(50, min_periods=40).mean().shift(1)
liq = amt20 >= 3e9
log("패널", C.shape)
Hn, Ln, Cn, On, Vn = (x.values.astype(float) for x in (H, L, C, O, V))
v50n, ma50n, liqn = vol50.values, ma50.values, liq.fillna(False).values
S = {}

# ── O'Neil: RS 등급 (최근 분기 가중 12개월 수익률의 백분위) ───────────
r3, r6, r9, r12 = (C / C.shift(n) - 1 for n in (63, 126, 189, 252))
rsraw = .4 * r3 + .2 * r6 + .2 * r9 + .2 * r12
rsr = rsraw.where(liq).rank(axis=1, pct=True) * 99

# ── O'Neil: 컵앤핸들 ────────────────────────────────────────────
cwh = np.zeros((nd, nc), bool)
hi25p = H.rolling(25, min_periods=20).max().shift(1).values
cand = (Cn > hi25p) & (Vn >= v50n * 1.4) & liqn
for j in range(nc):
    h, l, c, v = Hn[:, j], Ln[:, j], Cn[:, j], Vn[:, j]
    for t in np.flatnonzero(cand[:, j]):
      try:
        if t < 300:
            continue
        ih = t - 25 + int(np.nanargmax(h[t - 25:t]))      # 핸들 고점 = 피벗
        hl = t - ih
        if hl < 5:
            continue
        piv = h[ih]
        if c[t] > piv * 1.05:                            # 피벗 5% 넘게 위면 추격 매수 — 제외
            continue
        a0, a1 = max(ih - 250, 0), ih - 35
        if a1 <= a0:
            continue
        iL = a0 + int(np.nanargmax(h[a0:a1]))            # 컵 왼쪽 고점
        Lp = h[iL]
        if not (Lp * .9 <= piv <= Lp * 1.05):
            continue
        seg = l[iL:ih]
        ib = iL + int(np.nanargmin(seg)); low = l[ib]
        depth = 1 - low / Lp
        if not (.12 <= depth <= .35):
            continue
        clen = ih - iL
        if not (.2 <= (ib - iL) / clen <= .8):           # V자가 아닌 U자 (바닥이 가운데 쪽)
            continue
        pre = np.nanmin(l[max(iL - 120, 0):iL]) if iL > 0 else np.nan
        if not (Lp / pre >= 1.3):                         # 컵 이전 30% 이상 상승
            continue
        hlow = np.nanmin(l[ih:t])
        if hlow < low + .5 * (Lp - low) or (piv - hlow) / piv > .15 or hlow < ma50n[t - 1, j] * .97:
            continue                                      # 핸들은 컵 위쪽 절반·하락 15% 이내·50일선 위
        if np.nanmean(v[ih:t]) >= v50n[t, j]:             # 핸들에서 거래 감소
            continue
        cwh[t, j] = True
      except ValueError:                                  # 상장 전 구간(전부 NaN) 등
        continue
S["o_cwh"] = pd.DataFrame(cwh, index=idx, columns=cols)
log("컵앤핸들", int(cwh.sum()))

# ── O'Neil: 평평한 바닥 (20% 이상 오른 뒤 30일 폭 15% 이내 → 거래량 40% 증가 돌파) ──
hi30p, lo30p = H.rolling(30).max().shift(1), L.rolling(30).min().shift(1)
flat = (hi30p / lo30p - 1 <= .15) & (C.shift(30) / L.rolling(60).min().shift(30) >= 1.2)
S["o_flat"] = liq & flat & (C > hi30p) & ~(C.shift(1) > hi30p.shift(1)) & (V >= vol50 * 1.4) & (C <= hi30p * 1.05)
# ── O'Neil·Bulkowski: 하이 타이트 플래그 (8주 안에 2배 → 10~25일 깃발, 고점 대비 25% 이내 → 고점 돌파) ──
pk = H.rolling(16, min_periods=16).max().shift(10)        # 10~25일 전 고점
S["o_htf"] = liq & (pk >= H.rolling(9).max().shift(1)) & (pk / L.rolling(40).min().shift(15) >= 2.0) & \
    (L.rolling(25).min().shift(1) >= pk * .75) & (C > pk) & ~(C.shift(1) > pk.shift(1))
# ── O'Neil L: 52주 신고가 돌파 + RS 80 이상 / 미만
S["o_high52_rs80"] = X["S"]["high52"] & (rsr >= 80)
S["o_high52_rslow"] = X["S"]["high52"] & (rsr < 80)
S["o_cwh_rs80"] = S["o_cwh"] & (rsr >= 80)
log("벡터 패턴 완료")

# ── Bulkowski: 세 개의 상승 골짜기 · 이브&이브 이중 바닥 (일봉 피벗) ─────
K = 5
rv3, eve = np.zeros((nd, nc), bool), np.zeros((nd, nc), bool)
for j in range(nc):
    h, l, c, v = Hn[:, j], Ln[:, j], Cn[:, j], Vn[:, j]
    if np.isnan(l).all():
        continue
    lmin = pd.Series(l).rolling(2 * K + 1, center=True).min().values
    pl = np.flatnonzero((l == lmin) & np.isfinite(l))
    for a, b, e in zip(pl[:-2], pl[1:-1], pl[2:]):
        if 8 <= b - a <= 60 and 8 <= e - b <= 60 and l[b] > l[a] * 1.01 and l[e] > l[b] * 1.01:
            top = np.nanmax(h[a:e + 1])
            for t in range(e + K, min(e + K + 30, nd)):
                if c[t] > top and liqn[t, j]:
                    rv3[t, j] = True; break
                if c[t] < l[e]:
                    break

    def wide(i):                       # 이브: 바닥 근처(3%)에 머문 날이 11일 중 5일 이상인 둥근 바닥
        w_ = l[max(i - 5, 0):i + 6]
        return np.sum(w_ <= l[i] * 1.03) >= 5
    for a, b in zip(pl[:-1], pl[1:]):
        if 20 <= b - a <= 90 and abs(l[b] / l[a] - 1) <= .03 and wide(a) and wide(b):
            top = np.nanmax(h[a:b + 1])
            if top < max(l[a], l[b]) * 1.10:
                continue
            for t in range(b + K, min(b + K + 40, nd)):
                if c[t] > top and liqn[t, j]:
                    eve[t, j] = True; break
                if c[t] < min(l[a], l[b]) * .97:
                    break
S["b_3rv"] = pd.DataFrame(rv3, index=idx, columns=cols)
S["b_eve"] = pd.DataFrame(eve, index=idx, columns=cols)
log("3RV·이브", int(rv3.sum()), int(eve.sum()))

# ── Bulkowski: 파이프 바닥 (주봉) ─────────────────────────────────
pipe = np.zeros((nd, nc), bool)
for j, code in enumerate(cols):
    d = pd.DataFrame({"h": H[code], "l": L[code], "c": C[code], "v": V[code]}).dropna()
    if len(d) < 300:
        continue
    w = d.resample("W-FRI").agg({"h": "max", "l": "min", "c": "last", "v": "sum"}).dropna()
    wh, wl = w.h.values, w.l.values
    rngw = pd.Series(wh - wl).rolling(52, min_periods=30).median().values
    for i in range(53, len(w) - 1):
        a, b = i - 1, i                                   # 나란한 두 주봉
        if abs(wl[a] / wl[b] - 1) > .03:
            continue
        ov = min(wh[a], wh[b]) - max(wl[a], wl[b])
        if ov < .5 * min(wh[a] - wl[a], wh[b] - wl[b]):  # 가격 겹침이 큼
            continue
        side = min(wl[a - 1], wl[b + 1])
        if side - max(wl[a], wl[b]) < 1.0 * rngw[b]:      # 앞뒤 주보다 크게 아래로 튄 두 꼬리
            continue
        top = max(wh[a], wh[b])
        end = w.index[b]
        after = d[(d.index > end)].iloc[:20]
        hit = after.index[after.c > top]
        if len(hit):
            t = idx.get_loc(hit[0])
            if liqn[t, j]:
                pipe[t, j] = True
S["b_pipe"] = pd.DataFrame(pipe, index=idx, columns=cols)
S["_base"] = X["S"]["_base"]
for k in ("high52", "flag", "saucer", "dip"):
    if k in X["S"]:
        S["op_" + k] = X["S"][k]
log("파이프", int(pipe.sum()))

# ── O'Neil M: 시장 방향 (분산일·팔로스루) — 시가총액 가중 지수와 전체 거래대금 ──
w_ = np.nan_to_num(P["cap"])
ret1 = C.pct_change()
ir = (ret1.fillna(0) * w_).sum(axis=1) / (C.notna() * w_).sum(axis=1).replace(0, np.nan)
ix = (1 + ir.fillna(0)).cumprod()
tv = (C * V).sum(axis=1)
dist = ((ir < -.002) & (tv > tv.shift(1))).astype(int)
dcount = dist.rolling(25).sum()
state = np.zeros(nd, bool)       # True = 확인된 상승 추세
up, low_i, rally_day = False, None, 0
ixv, irv, tvv, dcv = ix.values, ir.values, tv.values, dcount.values
for t in range(60, nd):
    if up:
        if dcv[t] >= 5 or (low_i is not None and ixv[t] < ixv[low_i]):
            up, rally_day, low_i = False, 0, t
    else:
        if low_i is None or ixv[t] < ixv[low_i]:
            low_i, rally_day = t, 0                        # 새 저점 → 반등 시도 재시작
        else:
            rally_day += 1
            if rally_day >= 3 and irv[t] >= .017 and tvv[t] > tvv[t - 1]:
                up, low_i = True, t                        # 팔로스루 데이
    state[t] = up
mstate = np.where(state, "m_up", "m_dn")
log("M 상승 추세 비율", round(float(state[250:].mean()), 3))

# ── 청산 ──────────────────────────────────────────────────────
reg, years = X["regime"], idx.year.values
ma5n, ma20n = ma[5].values, ma[20].values
atrn = atr.values


def exits(d, c, kind, hmax, ks=2.5, cap=.10):
    e = On[np.minimum(d + 1, nd - 1), c]
    a = np.nan_to_num(atrn[d, c], nan=np.nanmedian(atrn))
    wv = np.minimum(d[:, None] + np.arange(1, hmax + 1)[None, :], nd - 1)
    cl, op = Cn[wv, c[:, None]], On[wv, c[:, None]]
    r = np.arange(len(d))
    if kind == "oneil":                                  # −8% 손절, +20% 익절, 단 3주 안에 +20%면 8주(40일) 보유
        g = cl / e[:, None] - 1
        stop = g <= -.08
        t20 = g >= .20
        fs = np.where(stop.any(1), stop.argmax(1), hmax + 1)
        ft = np.where(t20.any(1), t20.argmax(1), hmax + 1)
        fast = ft <= 14
        ft = np.where(fast, np.maximum(ft, 39), ft)       # 빠른 급등은 40일째까지 보유
        B = hmax + 1
        stopped = (fs < B) & (fs <= ft)
        hit = (ft < B) & ~stopped
        nxt = lambda k: np.where(k + 1 < hmax, op[r, np.minimum(k + 1, hmax - 1)], cl[r, np.minimum(k, hmax - 1)])
        px = np.where(stopped, nxt(fs), np.where(hit, nxt(np.minimum(ft, hmax - 1)), cl[:, -1]))
        days = np.where(stopped, fs + 2, np.where(hit, ft + 2, hmax))
        return px / e - 1 - SX.COST, np.minimum(days, hmax)
    st0 = np.maximum(e - ks * a, e * (1 - cap))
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
    nxt = lambda k: np.where(k + 1 < hmax, op[r, np.minimum(k + 1, hmax - 1)], cl[r, np.minimum(k, hmax - 1)])
    stopped = (fs < B) & (fs <= ft)
    hit = (ft < B) & ~stopped
    px = np.where(stopped, nxt(fs), np.where(hit, nxt(ft), cl[:, -1]))
    days = np.where(stopped, fs + 2, np.where(hit, ft + 2, hmax))
    return px / e - 1 - SX.COST, np.minimum(days, hmax)


EX = {"mr5": ("ma5", 10), "h20": ("hold", 20), "tr20": ("ma20", 60), "oneil": ("oneil", 60)}


def stat(r, dy):
    s = SX._stat(r, dy)
    if s:
        s["med"] = round(float(np.median(r)) * 100, 2)
    return s


res = {"asof": str(idx[-1].date()), "regime_now": str(reg[-1]), "m_now": str(mstate[-1]), "m_share": round(float(state[250:].mean()), 3),
       "dist_now": int(dcv[-1]) if np.isfinite(dcv[-1]) else None, "setups": {}}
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
        rg, ms = reg[d], mstate[d]
        st = {"all": stat(r[ok], dy[ok])}
        for g in ("on", "mid", "off"):
            st[g] = stat(r[ok & (rg == g)], dy[ok & (rg == g)])
        for g in ("m_up", "m_dn"):
            st[g] = stat(r[ok & (ms == g)], dy[ok & (ms == g)])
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
json.dump(res, open(OUT / "book3.json", "w"), ensure_ascii=False, indent=1)
log("끝")
