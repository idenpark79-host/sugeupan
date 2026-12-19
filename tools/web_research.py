"""널리 알려진 매매 기법을 한국 주식 10년 데이터로 검증 (2차).
- Larry Williams 변동성 돌파(k=0.5, 이동평균 필터·노이즈 필터), 다음 날 시가 매도
- Mark Minervini 추세 템플릿(8조건) + 변동성 수축(VCP) 돌파
- Stan Weinstein 2단계 진입(30주선 돌파)
- Nicolas Darvas 박스 돌파
- 터틀(Richard Dennis) 55일 돌파 / 20일 저가 이탈 청산
- Toby Crabel NR7 돌파
- Larry Connors 더블 7 (200일선 위 7일 최저 종가 매수 → 7일 최고 종가 매도)
- Kristjan Kullamägi 에피소딕 피벗(10% 이상 갭·거래량 폭발)
결과: research/web.json"""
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
ma50, ma150 = mav(50), mav(150)
vol20 = V.rolling(20, min_periods=15).mean()
liq = amt20 >= 3e9
yang = C > O
rsr = SX.rs_rating(C, liq) if hasattr(SX, "rs_rating") else C.pct_change(250).rank(axis=1, pct=True) * 99
log("패널", C.shape)
Cn, On, Hn, Ln = (x.values.astype(float) for x in (C, O, H, L))
S, VB = {}, {}

# ── Larry Williams 변동성 돌파: 오늘 시가 + 0.5 × 전날 고저폭을 장중에 넘으면 매수, 다음 날 시가 매도 ──
rngp = (H - L).shift(1)
for name, k_, filt in (("w_vb", .5, liq),
                       ("w_vb_ma", .5, liq & (C.shift(1) > ma[5].shift(1)) & (C.shift(1) > ma[20].shift(1))),
                       ("w_vb_noise", None, liq & (C.shift(1) > ma[20].shift(1)))):
    if k_ is None:                                     # 노이즈 비율(1 − |종가−시가|/고저폭)의 20일 평균을 k로
        noise = (1 - (C - O).abs() / (H - L).replace(0, np.nan)).rolling(20, min_periods=15).mean().shift(1)
        kk = noise.clip(.3, .8)
    else:
        kk = k_
    entry = O + kk * rngp
    hit = filt & (H >= entry) & rngp.notna()
    S[name] = hit
    VB[name] = np.maximum(entry, O).values            # 시가가 이미 위면 시가에 체결

# ── Minervini 추세 템플릿 ──
lo52, hi52 = L.rolling(250, min_periods=200).min(), H.rolling(250, min_periods=200).max()
tt = (C > ma150) & (C > ma[200]) & (ma150 > ma[200]) & (ma[200] > ma[200].shift(21)) & (ma50 > ma150) & (C > ma50) & \
     (C >= lo52 * 1.3) & (C >= hi52 * .75) & (rsr >= 70)
S["w_tt_first"] = liq & tt & ~tt.shift(1).fillna(False)
rng10 = H.rolling(10).max().shift(1) / L.rolling(10).min().shift(1) - 1
rng30 = H.rolling(20).max().shift(11) / L.rolling(20).min().shift(11) - 1
S["w_vcp"] = liq & tt & (rng10 <= .10) & (rng10 < rng30 * .6) & (C > H.rolling(10).max().shift(1)) & (V >= vol20 * 1.5)
# ── Weinstein 2단계: 30주선(150일) 아래에 오래 있다가, 평평/상승하는 30주선 위로 거래량 2배 + 60일 고점 돌파 ──
below = (C < ma150).astype(float).rolling(60).mean().shift(1)
S["w_stage2"] = liq & (below >= .6) & (C > ma150) & (ma150 >= ma150.shift(20) * .99) & (C > H.rolling(60).max().shift(1)) & (V >= vol20 * 2)
# ── Darvas 박스: 최근 20일 안에 52주 신고가를 낸 종목이 10일 폭 12% 박스를 거래량 1.5배로 상향 돌파 ──
newhi = (H >= hi52.shift(1)).rolling(20).max().fillna(0).astype(bool)
S["w_darvas"] = liq & newhi & (rng10 <= .12) & (C > H.rolling(10).max().shift(1)) & (V >= vol20 * 1.5)
# ── 터틀 55일 돌파 ──
hi55 = H.rolling(55, min_periods=50).max().shift(1)
S["w_turtle55"] = liq & (C > hi55) & ~(C.shift(1) > hi55.shift(1))
# ── NR7 + 돌파: 어제가 7일 중 가장 좁은 봉, 오늘 어제 고가 위 종가 (50일선 위) ──
r_ = H - L
nr7 = r_ <= r_.rolling(7).min()
S["w_nr7"] = liq & nr7.shift(1).fillna(False) & (C > H.shift(1)) & (C > ma50)
# ── Connors 더블 7 ──
S["w_double7"] = liq & (C > ma[200]) & (C <= C.rolling(7).min())
# ── 에피소딕 피벗: 10% 이상 갭 상승 + 거래량 3배, 양봉, 50일선 대비 30% 넘게 뜨지 않은 상태 ──
S["w_ep"] = liq & (O >= C.shift(1) * 1.10) & (V >= vol20.shift(1) * 3) & yang & (C.shift(1) < ma50.shift(1) * 1.3)
S["_base"] = X["S"]["_base"]
for k in ("high52", "dip", "flag"):
    if k in X["S"]:
        S["op_" + k] = X["S"][k]
log("신호", {k: int(v.fillna(False).values.sum()) for k, v in S.items()})

reg, years = X["regime"], idx.year.values
ma5n, ma20n = ma[5].values, ma[20].values
lo20p = L.rolling(20).min().shift(1).values
hi7c = C.rolling(7).max().values
atrn = atr.values


def exits(d, c, kind, hmax, ks=2.5, cap=.10):
    e = On[np.minimum(d + 1, nd - 1), c]
    a = np.nan_to_num(atrn[d, c], nan=np.nanmedian(atrn))
    st0 = np.maximum(e - ks * a, e * (1 - cap))
    wv = np.minimum(d[:, None] + np.arange(1, hmax + 1)[None, :], nd - 1)
    cl, op = Cn[wv, c[:, None]], On[wv, c[:, None]]
    hs = cl <= st0[:, None]
    if kind == "ma5":
        ht = cl > ma5n[wv, c[:, None]]
    elif kind == "ma20":
        ht = cl < ma20n[wv, c[:, None]]
    elif kind == "lo20":
        ht = cl < lo20p[wv, c[:, None]]
    elif kind == "hi7":
        ht = cl >= hi7c[wv, c[:, None]]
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


EX = {"mr5": ("ma5", 10), "h20": ("hold", 20), "tr20": ("ma20", 60), "lo20": ("lo20", 60), "hi7": ("hi7", 10)}


def stat(r, dy):
    s = SX._stat(r, dy)
    if s:
        s["med"] = round(float(np.median(r)) * 100, 2)
    return s


def pack(r, dy, d):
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
    return st


res = {"asof": str(idx[-1].date()), "regime_now": str(reg[-1]), "setups": {}}
# 변동성 돌파의 무작위 비교: 아무 날이나 시가에 사서 다음 날 시가에 판 경우
mrand = X["S"]["_base"].fillna(False).values.copy(); mrand[:250] = False; mrand[nd - 2:] = False
d0, c0 = np.nonzero(mrand)
rr = On[d0 + 1, c0] / On[d0, c0] - 1 - SX.COST
res["vb_base"] = pack(rr, np.ones(len(rr)), d0)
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
    if key in VB:                                       # 당일 돌파 가격에 사서 다음 날 시가에 매도
        ent = VB[key][d, c]
        r = On[d + 1, c] / ent - 1 - SX.COST
        out["rules"]["vb|next_open"] = pack(r, np.ones(len(r)), d)
    for rn, (kind, hm) in EX.items():
        r, dy = exits(d, c, kind, hm)
        out["rules"][f"{rn}|ATR"] = pack(r, dy, d)
    res["setups"][key] = out
    log(key, out["n"], "today", today, {k: (v["all"] or {}).get("avg") for k, v in out["rules"].items()})
json.dump(res, open(OUT / "web.json", "w"), ensure_ascii=False, indent=1)
log("끝")
