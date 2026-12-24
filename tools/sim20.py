"""20년(2007~2026) 모의투자 재연 — 시대·국면·대외 변수별 성적과 국면 적응 규칙 검증 (Claude × ChatGPT 공동 설계).

검증 설계 (결과를 보기 전에 고정)
- 데이터: 지금 상장 종목(시총 1,000억 이상) + 2005년 이후 상장폐지 종목(KRX 연도별 종목 목록으로 복원), 22년치 시세
- 기법 채택: 매달 첫 거래일에 그 전에 매도까지 끝난 신호만으로 다시 판정 (사이트와 같은 기준)
- 봉인 구간: 2007~2016 — 기법을 만들 때 보지 않은 기간. 개선 규칙은 2017~2026 성적만 보고 자동으로 고르고, 봉인 구간은 마지막에 한 번 본다
- 체결 현실화(모든 안 공통): 하한가·상한가에 묶인 날은 사고팔 수 없음, 상장폐지·장기 거래정지는 마지막 종가로 정리
- 국면: 코스피 60거래일 수익률 > +5% 상승장, < -5% 하락장, 그 사이 횡보장 (그날까지의 데이터)
- 대외 변수(FRED, 미국 날짜 기준 한국 다음 날 장 시작 전에 알 수 있는 값만): VIX, 나스닥, 원/달러, 미국 10년물, Baa 회사채 스프레드, WTI
결과: research/sim20.json"""
from __future__ import annotations
import io, json, os, sys, time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import site_build as sb, setups as SX, universe
import data as rawdata

OUT = Path("research"); OUT.mkdir(exist_ok=True)
t0 = time.time()
log = lambda *a: print(f"[{time.time() - t0:6.0f}s]", *a, flush=True)
DEMO = bool(os.environ.get("DEMO"))
YEARS = int(os.environ.get("SIM_YEARS", 22))
ADOPT_DAYS = int(float(os.environ.get("ADOPT_YEARS", 10)) * 245)      # 사이트는 10년치 시세로 채택을 판정하므로 같은 길이의 창
CAP = 10_000_000
BUY_C, SELL_C, ETF_C = .0005, .0025, .0005
HOLD = ("2007-01-01", "2016-12-31")          # 봉인 구간
DESIGN = ("2017-01-01", "2026-12-31")        # 규칙 고르는 구간
G = ("on", "mid", "off")
REV = {"dip", "rsi2", "rsi30", "crsi"}
MOM = {"high52", "rs", "darvas", "stage2"}
PAT = {"gap", "flag", "tri", "saucer", "pipe"}
FAM = {"all": lambda k: True, "rev": lambda k: k in REV or k == "pull", "trend": lambda k: k in MOM or k in PAT,
       "no_mom": lambda k: k not in MOM, "no_pat": lambda k: k not in PAT,
       "rev_only": lambda k: k in REV, "dip_rsi2": lambda k: k in ("dip", "rsi2"), "rev_mom": lambda k: k in REV or k == "pull" or k in MOM}
ERAS = [("2007-01", "2007-10", "상승", "중국 고성장·조선·철강 호황"), ("2007-11", "2009-02", "하락", "서브프라임·리먼·환율 급등"),
        ("2009-03", "2011-04", "상승", "양적완화·중국 부양·차화정"), ("2011-05", "2011-12", "하락", "유럽 재정위기·미국 신용등급 강등"),
        ("2012-01", "2014-12", "횡보", "중국 둔화·수출 정체(박스피)"), ("2015-01", "2015-07", "상승", "유동성·바이오·중소형주"),
        ("2015-08", "2016-02", "하락", "위안화 절하·중국 증시 충격"), ("2016-03", "2018-01", "상승", "글로벌 회복·반도체 호황"),
        ("2018-02", "2018-12", "하락", "미중 무역분쟁·미국 긴축"), ("2019-01", "2019-12", "횡보", "무역 갈등·반도체 감익"),
        ("2020-01", "2020-03", "하락", "코로나 폭락"), ("2020-04", "2021-06", "상승", "초저금리·개인 자금 유입"),
        ("2021-07", "2022-09", "하락", "인플레이션·전쟁·급격한 긴축"), ("2022-10", "2023-12", "상승", "긴축 정점 기대·2차전지·AI"),
        ("2024-01", "2024-12", "하락", "내수 부진·반도체 차별화·정치 불안"), ("2025-01", "2026-12", "상승", "AI 반도체·기업가치 재평가")]

# ── 1. 시세: 지금 상장 + 상장폐지 ──────────────────────────────
src = sb.Source(DEMO)
lst = src.listing()
MINCAP = float(os.environ.get("MINCAP", 0))              # 지금 시총으로 거르면 살아남은 종목만 보게 되므로 0
u = lst[(lst.Marcap >= MINCAP) & lst.Code.str.endswith("0") & ~lst.Name.str.contains("스팩|리츠")].sort_values("Marcap", ascending=False)
codes = list(u.Code)[:300] if DEMO else list(u.Code)
names = dict(zip(lst.Code, lst.Name))
universe.CACHE = ROOT / "cache20"
pr = universe.fetch_all(codes, YEARS, DEMO)
log("상장 종목 시세", len(pr), "/", len(codes))
delisted_n = 0
DL_MKT = {}
if not DEMO:
    try:
        k = src.k
        now_all = set(lst.Code)
        seen = {}
        for y in range(2005, 2026):
            for mk in ("KOSPI", "KOSDAQ"):
                try:
                    d = k.get_nearest_business_day_in_a_week(f"{y}1228")
                    seen.update({c_: mk for c_ in k.get_market_ticker_list(d, market=mk)})
                except Exception as e:
                    log("종목 목록 실패", y, mk, str(e)[:80])
        gone = sorted(c for c in set(seen) - now_all if c.endswith("0"))
        DL_MKT.update(seen)
        log("과거 목록에만 있는 종목(상장폐지·변경)", len(gone))
        start = (pd.Timestamp.today() - pd.DateOffset(years=YEARS)).strftime("%Y%m%d")
        end = pd.Timestamp.today().strftime("%Y%m%d")

        DLC = universe.CACHE / "delisted"
        DLC.mkdir(parents=True, exist_ok=True)
        nmf = DLC / "_names.json"
        dl_names = json.load(open(nmf)) if nmf.exists() else {}

        def one(c):
            f = DLC / f"{c}.csv"
            if f.exists():
                df = pd.read_csv(f, index_col=0, parse_dates=True)
                return c, (df if len(df) >= 260 else None), dl_names.get(c)
            df = k.get_market_ohlcv(start, end, c, adjusted=True)
            if df is None or len(df) == 0:
                pd.DataFrame(columns=["Open", "High", "Low", "Close", "Volume"]).to_csv(f)
                return c, None, None
            df = df.rename(columns={"시가": "Open", "고가": "High", "저가": "Low", "종가": "Close", "거래량": "Volume"})
            df.index = pd.to_datetime(df.index)
            df = df[["Open", "High", "Low", "Close", "Volume"]].astype(float)
            df.to_csv(f)
            try:
                nm = k.get_market_ticker_name(c)
            except Exception:
                nm = None
            return c, (df if len(df) >= 260 else None), nm

        t1 = time.time()
        with ThreadPoolExecutor(max_workers=4) as ex:
            futs = [ex.submit(one, c) for c in gone]
            for i, fu in enumerate(as_completed(futs)):
                try:
                    c, df, nm = fu.result()
                except Exception:
                    continue
                if isinstance(nm, str) and nm:
                    dl_names[c] = nm
                if df is not None:
                    nm = nm if isinstance(nm, str) and nm else f"폐지{c}"
                    if any(w in nm for w in ("스팩", "리츠", "ETN", "인프라")):
                        continue
                    pr[c] = df
                    names[c] = nm + " (상장폐지)"
                    delisted_n += 1
                if i % 200 == 0:
                    log("  상장폐지 시세", i, "/", len(gone), "· 받은 것", delisted_n)
                if time.time() - t1 > 3600:
                    log("  상장폐지 시세 시간 초과로 중단")
                    break
        json.dump(dl_names, open(nmf, "w"), ensure_ascii=False)
    except Exception as e:
        log("상장폐지 종목 복원 실패", str(e)[:200])
log("상장폐지 종목 포함", delisted_n)
pr = {c: d[["Open", "High", "Low", "Close", "Volume"]] for c, d in pr.items() if d is not None and len(d) > 260}
pr = {c: d for c, d in pr.items() if (d.Close * d.Volume).rolling(20).mean().max() >= 3e9}     # 한 번도 거래대금 기준을 못 넘은 종목은 제외(메모리)
log("패널 종목", len(pr))
P = SX._panel(pr, dict(zip(lst.Code, lst.Marcap)), None)
if not DEMO:                                             # 월말 실제 시가총액(KRX) → 다음 월말까지 주가 비율로 연장
    CPD = universe.CACHE / "capm"; CPD.mkdir(parents=True, exist_ok=True)
    _ix = P["C"].index
    _me = [t for t in range(len(_ix) - 1) if _ix[t].month != _ix[t + 1].month]

    rat = pd.DataFrame(np.nan, index=_ix, columns=P["C"].columns)
    _okm, _fail = 0, 0
    for t in _me:                                        # KRX에 무리가 가지 않게 한 건씩 천천히. 연속 실패하면 쉬었다가 다시 로그인
        f = CPD / f"{_ix[t]:%Y%m%d}.pkl"
        d_ = pd.read_pickle(f) if f.exists() else None
        while d_ is None and _fail < 4:
            try:
                time.sleep(2)
                d_ = src.k.get_market_cap(f"{_ix[t]:%Y%m%d}", market="ALL")["시가총액"]
                if len(d_) < 1000 or not d_.sum() > 0:
                    raise ValueError("빈 자료")
                d_.to_pickle(f)
            except Exception as e:
                d_, _fail = None, _fail + 1
                log("시총 실패", _fail, _ix[t].date(), str(e)[:60])
                time.sleep(90)
                from pykrx.website.comm.auth import build_krx_session, set_auth_session
                set_auth_session(build_krx_session(os.environ.get("KRX_ID"), os.environ.get("KRX_PW")))
        if d_ is not None:
            _okm += 1
            rat.iloc[t] = (d_.reindex(P["C"].columns).astype(float) / P["C"].ffill().iloc[t]).values
    log("월말 시가총액", _okm, "/", len(_me))
    assert _okm > len(_me) * .9
    P["capT"] = P["C"] * rat.ffill()
X = SX._signals(P)
C, O, H, L = P["C"], P["O"], P["H"], P["L"]
Cv, Ov, Hv, Lv = (x.values for x in (C, O, H, L))
idx, cols = C.index, list(C.columns)
nd = len(idx)
ma, atr, reg = X["ma"], X["atr"].values, X["regime"]
MA = {k_: ma[k_].values for k_ in (5, 10, 20)}
amt20 = X["amt20"].values
years = idx.year.values
j_of = {c: j for j, c in enumerate(cols)}
dl_cols = np.array([" (상장폐지)" in names.get(c, "") for c in cols])
_mk_now = dict(zip(lst.Code, lst.Market)) if "Market" in lst.columns else {}
MKT = np.array([str(_mk_now.get(c) or DL_MKT.get(c) or "") for c in cols])
IS_KQ = np.array(["KOSDAQ" in m_ for m_ in MKT])
log("패널", idx[0].date(), "~", idx[-1].date(), nd, "일 ·", len(cols), "종목 · 상장폐지", int(dl_cols.sum()))
_tax = np.select([idx < pd.Timestamp("2019-06-03"), idx < pd.Timestamp("2021-01-01"), idx < pd.Timestamp("2023-01-01"),
                  idx < pd.Timestamp("2024-01-01"), idx < pd.Timestamp("2025-01-01"), idx < pd.Timestamp("2026-01-01")],
                 [.0030, .0025, .0023, .0020, .0018, .0015], .0020)
SELL_T = _tax + .0005                                    # 연도별 매도 비용 (세금 + 수수료·슬리피지)
_CD = {2004: 3.79, 2005: 3.65, 2006: 4.48, 2007: 5.16, 2008: 5.49, 2009: 2.63, 2010: 2.67, 2011: 3.44, 2012: 3.30, 2013: 2.72, 2014: 2.49,
       2015: 1.77, 2016: 1.49, 2017: 1.44, 2018: 1.68, 2019: 1.70, 2020: .92, 2021: .85, 2022: 2.55, 2023: 3.70, 2024: 3.50, 2025: 2.75, 2026: 2.85}
CASH_D = np.array([(max(0.0, _CD.get(y, 2.5) - .10) / 100) / 245 for y in idx.year])   # 남는 현금을 CD금리 ETF에 둘 때 하루 이자
SHORT_BAN = np.zeros(len(idx), bool)                     # 공매도 전면 금지 기간
for a_, b_ in (("2008-10-01", "2009-05-31"), ("2011-08-10", "2011-11-09"), ("2020-03-16", "2021-05-02"), ("2023-11-06", "2025-03-30")):
    SHORT_BAN |= (idx >= pd.Timestamp(a_)) & (idx <= pd.Timestamp(b_))
prevC = np.vstack([np.full(len(cols), np.nan), Cv[:-1]])
lim_pct = np.where(idx < pd.Timestamp("2015-06-15"), .14, .29)[:, None]
LOCK_DN = (Hv == Lv) & (Cv / prevC - 1 <= -lim_pct)        # 하한가에 묶임: 팔 수 없음
LOCK_UP = (Hv == Lv) & (Cv / prevC - 1 >= lim_pct)         # 상한가에 묶임: 살 수 없음
last_valid = pd.DataFrame(Cv).ffill().values

# ── 2. 지수·대외 변수 ──────────────────────────────────────────
def fred(sid):
    if DEMO:
        r_ = np.random.default_rng(abs(hash(sid)) % 2 ** 32)
        base_ = {"VIXCLS": 18, "NASDAQCOM": 3000, "DEXKOUS": 1150, "DGS10": 3, "BAA10Y": 2.2, "DCOILWTICO": 70}[sid]
        s = pd.Series(base_ * np.exp(np.cumsum(r_.normal(0, .01, 9000))), index=pd.bdate_range("2004-01-01", periods=9000))
        return s
    import requests
    YF = {"VIXCLS": "^VIX", "NASDAQCOM": "^IXIC", "DEXKOUS": "KRW=X", "DGS10": "^TNX", "DCOILWTICO": "CL=F"}
    for a in range(0 if os.environ.get("NO_FRED") else 4):   # FRED: 사람 브라우저처럼 요청, 실패하면 간격을 늘려 재시도
        try:
            time.sleep(3 + 10 * a)
            t = requests.get(f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={sid}", timeout=60,
                             headers={"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 14_0) AppleWebKit/605.1.15 Safari/605.1.15",
                                      "Accept": "text/csv,*/*"}).text
            df = pd.read_csv(io.StringIO(t))
            if df.shape[1] < 2:
                raise ValueError("csv 아님: " + t[:60].replace("\n", " "))
            df = df.iloc[:, :2]
            df.columns = ["d", "v"]
            s = pd.to_numeric(df.v, errors="coerce")
            s.index = pd.to_datetime(df.d)
            s = s.dropna()
            if len(s) > 500:
                return s
        except Exception as e:
            log("FRED 실패", sid, a, str(e)[:100])
    if sid in YF:                                        # 대체: 야후 파이낸스 (같은 지표, ^TNX는 10배 단위 아님 → %)
        try:
            import yfinance as yf
            d_ = yf.download(YF[sid], start="2004-01-01", progress=False, auto_adjust=False)
            s = d_["Close"]
            s = s.iloc[:, 0] if isinstance(s, pd.DataFrame) else s
            s.index = pd.to_datetime(s.index).tz_localize(None)
            s = s.dropna()
            if len(s) > 500:
                log("대체 자료 사용", sid, YF[sid], len(s))
                return s
        except Exception as e:
            log("야후 실패", sid, str(e)[:100])
    return None


kos = None
if not DEMO:
    for nm_, f_ in (("fdr", lambda: __import__("FinanceDataReader").DataReader("KS11", "2004-01-01")["Close"]),
                    ("krx", lambda: src.index("KOSPI", days=YEARS * 366)["Close"])):
        try:
            kos = f_()
            if len(kos) > 3000:
                break
        except Exception as e:
            log("코스피", nm_, "실패", str(e)[:80])
if kos is not None and len(kos) > 1000:
    kos.index = pd.to_datetime(kos.index).tz_localize(None).normalize()
    kos = kos[~kos.index.duplicated()].reindex(idx).ffill().bfill()
else:
    w = np.nan_to_num(P["cap"])
    r_ = (C.pct_change().fillna(0) * w).sum(axis=1) / (C.notna() * w).sum(axis=1).replace(0, np.nan)
    kos = (1 + r_.fillna(0)).cumprod()
    log("코스피 대신 패널 지수")
K = kos.values.astype(float)
kret = np.nan_to_num(np.r_[0, K[1:] / K[:-1] - 1])
r60 = kos / kos.shift(60) - 1
phase_now = np.where(r60 > .05, "up", np.where(r60 < -.05, "down", "side"))
phase_now[r60.isna().values] = "side"
k200 = kos.rolling(200, min_periods=150).mean()
below200 = (kos < k200).values
k200_up = (k200 > k200.shift(20)).values
breadth = ((C > ma[20]).sum(axis=1) / C.notna().sum(axis=1)).values
_k50, _k120 = kos.rolling(50, min_periods=40).mean(), kos.rolling(120, min_periods=100).mean()
_r120 = kos / kos.shift(120) - 1
_b = lambda x: np.nan_to_num(np.asarray(x, dtype=float), nan=0).astype(bool)
IDX_COND = {"phase_up": _b(r60 > .05), "ma200": _b(kos > k200), "ma200_b": _b((kos > k200) & (breadth >= .5)),
            "ma120_m": _b((kos > _k120) & (r60 > 0)), "ma50_200": _b(_k50 > k200), "dual": _b((kos > k200) & (_r120 > 0)),
            "always": np.ones(len(idx), bool)}
ETF_FEE = .0015 / 245                                     # KODEX 200 보수 (배당은 빼고 계산: 코스피 가격지수와 같은 기준)
kvol = np.nan_to_num(pd.Series(kret).rolling(20).std().values * np.sqrt(245), nan=0)
_liq = (pd.DataFrame(amt20).shift(1) >= 3e9).values
_r1 = np.vstack([np.full(len(cols), np.nan), Cv[1:] / Cv[:-1] - 1])
_bad = (_r1 <= -.25) & (np.vstack([_r1[1:], np.full(len(cols), np.nan)]) >= .25)
_bad = _bad | np.vstack([np.zeros(len(cols), bool), _bad[:-1]])
BAD_TICKS = {str(y): int(n) for y, n in pd.Series((_bad & _liq).sum(axis=1), index=idx).groupby(idx.year).sum().items()}
_ok = _liq & np.isfinite(_r1) & ~_bad & (np.abs(_r1) <= .31)
ew_ret = np.nan_to_num(np.nanmean(np.where(_ok, _r1, np.nan), axis=1))   # 거래 가능한 종목 동일가중
_ew = lambda m_: np.nan_to_num(np.nanmean(np.where(_ok & m_[None, :], _r1, np.nan), axis=1))
EW_GROUP = {}
for nm_, m_ in (("listed", ~dl_cols), ("delisted", dl_cols)):
    e_ = pd.Series(_ew(m_), index=idx)
    EW_GROUP[nm_] = {str(y): round((np.prod(1 + v.values) - 1) * 100, 1) for y, v in e_.groupby(idx.year)}
    EW_GROUP[nm_ + "_n"] = {str(y): int(v) for y, v in pd.Series((_ok & m_[None, :]).sum(axis=1), index=idx).groupby(idx.year).mean().round().items()}

MAC = {}
for sid in ("VIXCLS", "NASDAQCOM", "DEXKOUS", "DGS10", "BAA10Y", "DCOILWTICO"):
    s = fred(sid)
    if s is None or len(s) < 500:
        log("대외 변수 없음", sid)
        continue
    s = s[~s.index.duplicated()].sort_index()
    MAC[sid] = s
log("대외 변수", {k_: (str(v.index[0].date()), len(v)) for k_, v in MAC.items()})


def asof_kr(s, lag_days=0):
    """한국 거래일 t의 장 마감 뒤 계획에 쓸 값: 미국 날짜 t 이하의 마지막 값 (한국 t+1 장 시작 전에 공개)."""
    return s.reindex(s.index.union(idx)).ffill().reindex(idx).values


F = {}
if "VIXCLS" in MAC:
    F["vix30"] = asof_kr(MAC["VIXCLS"]) >= 30
if "NASDAQCOM" in MAC:
    nq = MAC["NASDAQCOM"]
    F["nasdaq_m3"] = asof_kr(nq.pct_change()) <= -.03
if "DEXKOUS" in MAC:
    fx = MAC["DEXKOUS"]
    F["krw_weak"] = asof_kr(fx / fx.shift(20) - 1) >= .03
if "DGS10" in MAC:
    y10 = MAC["DGS10"]
    F["rate_up"] = asof_kr(y10 - y10.shift(20)) >= .5
if "BAA10Y" in MAC:
    cs = MAC["BAA10Y"]
    F["credit"] = asof_kr(cs - cs.shift(20)) >= .4
if "DCOILWTICO" in MAC:
    oil = MAC["DCOILWTICO"].where(MAC["DCOILWTICO"] > 0)
    F["oil_up"] = asof_kr(oil / oil.shift(20) - 1) >= .2
F = {k_: np.nan_to_num(v.astype(float), nan=0).astype(bool) for k_, v in F.items()}
FLAB = {"vix30": "VIX 30 이상", "nasdaq_m3": "나스닥 하루 -3% 이하", "krw_weak": "원/달러 20일 +3% 이상", "rate_up": "미국 10년물 20일 +0.5%p 이상",
        "credit": "회사채 스프레드 20일 +0.4%p 이상", "oil_up": "WTI 20일 +20% 이상"}
NOFLAG = np.zeros(nd, bool)
shock = F.get("vix30", NOFLAG) | F.get("nasdaq_m3", NOFLAG)

# 업종 추세 (지금 업종 분류 기준, 상장폐지 종목은 해당 없음)
SECT = None
if not DEMO:
    try:
        sec = {}
        for mk in ("KOSPI", "KOSDAQ"):
            df = src.k.get_market_sector_classifications(src.day, mk)
            col = [c_ for c_ in df.columns if "업종" in c_][0]
            sec.update(df[col].to_dict())
        lab = np.array([sec.get(c, "") for c in cols])
        r60s = (C / C.shift(60) - 1)
        med = {}
        for sname in set(lab) - {""}:
            m_ = lab == sname
            if m_.sum() >= 3:
                med[sname] = r60s.loc[:, m_].median(axis=1)
        if med:
            M = pd.DataFrame(med)
            rk = M.rank(axis=1, pct=True)
            SECT = np.ones(C.shape, bool)
            for sname in M.columns:
                SECT[:, lab == sname] = (rk[sname].values >= .5)[:, None]
            log("업종 추세 계산", len(med), "개 업종")
    except Exception as e:
        log("업종 분류 실패", str(e)[:120])

# ── 3. 신호별 결과와 월별 기법 채택 (사이트와 같은 기준) ─────────────
SIG = {}
for key, sig in X["S"].items():
    if key != "_base" and key not in SX.SETUPS:
        continue
    m = sig.fillna(False).values.copy()
    m[:250] = False
    m[nd - 2:] = False
    d, c = np.nonzero(m)
    if len(d) < 40:
        continue
    if key != "_base":
        df = pd.DataFrame({"d": d, "c": c, "a": amt20[d, c]}).sort_values(["d", "a"], ascending=[True, False]).groupby("d").head(20)
        d, c = df.d.values, df.c.values
    for rule in (list(SX.RULES) if key == "_base" else [SX.SETUPS[key]["rule"]]):
        r, dy = SX._exits(P, X, d, c, rule)
        ok = np.isfinite(r)
        SIG[(key, rule)] = (d[ok], r[ok], dy[ok], reg[d[ok]], years[d[ok]])
log("신호 결과", len(SIG))


def adopt(m0, win=None):
    win = ADOPT_DAYS if win is None else win
    base = {}
    for rule in SX.RULES:
        if ("_base", rule) not in SIG:
            continue
        d, r, dy, rg, yr = SIG[("_base", rule)]
        k_ = (d + dy < m0) & ((d >= m0 - win) if win else True)
        base[rule] = {"all": SX._stat(r[k_], dy[k_]), **{g: SX._stat(r[k_ & (rg == g)], dy[k_ & (rg == g)]) for g in G}}
    res = {}
    for key, s_ in SX.SETUPS.items():
        rule = s_["rule"]
        if (key, rule) not in SIG or rule not in base:
            continue
        d, r, dy, rg, yr = SIG[(key, rule)]
        k_ = (d + dy < m0) & ((d >= m0 - win) if win else True)
        if k_.sum() < 40:
            continue
        st = {"all": SX._stat(r[k_], dy[k_]), **{g: SX._stat(r[k_ & (rg == g)], dy[k_ & (rg == g)]) for g in G}}
        yy = [s["avg"] for y in np.unique(yr[k_]) if (s := SX._stat(r[k_ & (yr == y)], dy[k_ & (yr == y)]))]
        lose = sum(v < 0 for v in yy)
        for g in G:
            s = st[g] if (st[g] and st[g]["n"] >= 60) else st["all"]
            bs = base[rule][g] if (s is st[g] and base[rule][g]) else base[rule]["all"]
            if bs is None or s is None:
                continue
            if (s["avg"] - bs["avg"] >= .3 and s["win"] >= bs["win"] - 5 and (s["pf"] or 0) >= 1.1
                    and (s["pf"] or 0) > (bs["pf"] or 0) and lose <= max(3, len(yy) // 3)):
                res[(key, g)] = round(s["avg"] - bs["avg"], 2)
    return res


d0 = int(np.searchsorted(idx, pd.Timestamp(HOLD[0])))
d0 = max(d0, 300)
d1 = nd - 1
month_first = {}
for t in range(d0 - 1, d1 + 1):
    month_first.setdefault((idx[t].year, idx[t].month), t)
OKM = {ym: adopt(t) for ym, t in month_first.items()}
OKM_EXP = {ym: adopt(t, 0) for ym, t in month_first.items()}
log("기간", idx[d0].date(), "~", idx[d1].date(), "· 월별 채택", len(OKM), "· 첫 달 채택 수", len(OKM[min(OKM)]))
_SV = {k_: v.fillna(False).values for k_, v in X["S"].items() if k_ in SX.SETUPS}
_PICKS = {}


_PICKS_EXP = {}


def picks(t, expand=False):
    cache = _PICKS_EXP if expand else _PICKS
    if t in cache:
        return cache[t]
    g = str(reg[t])
    okg = (OKM_EXP if expand else OKM)[(idx[t].year, idx[t].month)]
    keys = sorted([k_ for (k_, gg) in okg if gg == g], key=lambda k_: -okg[(k_, g)])
    out, seen = [], set()
    for k_ in keys:
        cand = np.flatnonzero(_SV[k_][t])
        if not len(cand):
            continue
        q = X["q"].values[t, cand] if k_ == "dip" else np.zeros(len(cand))
        n_ = 0
        for jj in cand[np.lexsort((-np.nan_to_num(amt20[t, cand]), -np.nan_to_num(q)))]:
            code = cols[jj]
            if code in seen:
                continue
            seen.add(code)
            rule = SX.SETUPS[k_]["rule"]
            kind, hmax, ks, cap = SX.RULES[rule][:4]
            px = Cv[t, jj]
            a = atr[t, jj] if np.isfinite(atr[t, jj]) else px * .03
            stop = max(px - ks * a, px * (1 - cap))
            out.append({"code": code, "j": jj, "setup": k_, "rule": rule, "stop": stop, "stop_pct": stop / px - 1})
            n_ += 1
            if n_ >= 5:
                break
    cache[t] = out[:12]
    return cache[t]


def tick_down(p):
    t = 1 if p < 2000 else 5 if p < 5000 else 10 if p < 20000 else 50 if p < 50000 else 100 if p < 200000 else 500 if p < 500000 else 1000
    return np.floor(p / t) * t


BASE = {"name": "지금 규칙", "per": .10, "slots": 5, "day": .30, "limit": .03}


def run(cfg):
    cfg = {**BASE, **cfg}
    cash, etf, posl, trades = float(CAP), 0.0, [], []
    eqs, invs, etfs = np.full(nd, np.nan), np.full(nd, np.nan), np.full(nd, np.nan)
    p_sells, p_buys = [], []
    park_on = False
    for t in range(d0 - 1, d1 + 1):
        if t >= d0:
            if cfg.get("cash_yield") and cash > 0:
                cash *= 1 + CASH_D[t]
            if park_on:
                etf *= 1 + kret[t] - ETF_FEE
            keep = []
            for p in p_sells:
                j = p["j"]
                if LOCK_DN[t, j] and not p.get("force"):
                    keep.append(p)                       # 하한가에 묶여 못 팖 → 다음 날 다시
                    continue
                if cfg.get("intraday_stop") and p["why"] == "장중 손절":
                    px = p["fill"]
                elif p.get("force"):
                    px = last_valid[t, j]
                else:
                    px = Ov[t, j] if np.isfinite(Ov[t, j]) else last_valid[t, j]
                q = p["qty"] // 2 if p["why"] == "단계 축소" else p["qty"]
                if q < 1:
                    continue
                cash += q * px * (1 - SELL_T[t])
                trades.append({"setup": p["setup"], "bi": p["bi"], "si": t, "ph": p["ph"], "flags": p["flags"],
                               "ret": px * (1 - SELL_T[t]) / (p["px"] * (1 + BUY_C)) - 1, "dl": bool(dl_cols[j]),
                               "pl": q * (px * (1 - SELL_T[t]) - p["px"] * (1 + BUY_C)), "why": p["why"],
                               "entry": p["px"], "stop": p["stop"], "trig": p.get("trig"), "exit": px})
                if p["why"] == "단계 축소":
                    p["qty"] -= q
                    p["halved"] = True
                    continue
                posl.remove(p)
            day_buy = 0.0
            eq_prev = eqs[t - 1] if np.isfinite(eqs[t - 1]) else CAP
            skip = cfg.get("shock") and shock[t - 1 + 1 - 1]          # 전날 밤(미국 날짜 t-1 이하) 충격이면 오늘 신규 매수 중단
            for b in ([] if skip else p_buys):
                j = b["j"]
                o_, l_ = Ov[t, j], Lv[t, j]
                if not np.isfinite(o_) or LOCK_UP[t, j]:
                    continue
                fill = o_ if o_ <= b["lim"] else (b["lim"] if l_ <= b["lim"] else None)
                if fill is None or not np.isfinite(b["amt"]):
                    continue
                qty = int(b["amt"] // fill)
                cost = qty * fill * (1 + BUY_C)
                if cost > cash and etf > 0:
                    need = min(etf, (cost - cash) / (1 - ETF_C))
                    etf -= need
                    cash += need * (1 - ETF_C)
                if qty < 1 or cost > cash or day_buy + qty * fill > cfg["day"] * eq_prev or len(posl) >= b["slots"]:
                    continue
                cash -= cost
                day_buy += qty * fill
                k_s = cfg.get("stop_k", 1.0)                      # 손절 거리 배율
                stop = b["stop"] / (1 + b["stop_pct"]) * (1 + b["stop_pct"] * k_s)
                if cfg.get("stop_fill"):
                    stop = fill * (1 + b["stop_pct"] * k_s)
                if cfg.get("no_stop_rev") and b["setup"] in REV:  # 반등형은 가격 손절 없이 시간·5일선으로만 (재난 대비 -25%)
                    stop = fill * (1 - cfg.get("rev_stop", .25))
                posl.append({**b, "qty": qty, "px": fill, "bi": t, "stop": stop, "nan": 0})
            # 장중 손절: 오늘 저가가 손절가에 닿으면 손절가(시가가 더 낮으면 시가)에 매도, 슬리피지 0.3%
            if cfg.get("intraday_stop"):
                for p in list(posl):
                    j = p["j"]
                    if p["bi"] == t and not np.isfinite(Lv[t, j]):
                        continue
                    if np.isfinite(Lv[t, j]) and Lv[t, j] <= p["stop"] and not LOCK_DN[t, j]:
                        px = min(Ov[t, j], p["stop"]) * (1 - .003)
                        cash += p["qty"] * px * (1 - SELL_T[t])
                        trades.append({"setup": p["setup"], "bi": p["bi"], "si": t, "ph": p["ph"], "flags": p["flags"],
                                       "ret": px * (1 - SELL_T[t]) / (p["px"] * (1 + BUY_C)) - 1, "dl": bool(dl_cols[j]),
                                       "pl": p["qty"] * (px * (1 - SELL_T[t]) - p["px"] * (1 + BUY_C)), "why": "장중 손절"})
                        posl.remove(p)
            p_sells = [p for p in keep if p in posl]
        val = 0.0
        for p in posl:
            c = Cv[t, p["j"]]
            val += p["qty"] * (c if np.isfinite(c) else last_valid[t, p["j"]] if np.isfinite(last_valid[t, p["j"]]) else p["px"])
        eq = cash + etf + val
        eqs[t], invs[t], etfs[t] = eq, val, etf
        # ── 오늘 밤 계획 ──
        ph = phase_now[t]
        planned = {id(p) for p in p_sells}
        for p in posl:
            if id(p) in planned or t >= d1:
                continue
            j = p["j"]
            c = Cv[t, j]
            if not np.isfinite(c):
                p["nan"] += 1
                if p["nan"] >= 5:                        # 상장폐지·장기 거래정지 → 마지막 종가로 정리
                    p["why"], p["force"] = "거래 중단", True
                    p_sells.append(p)
                continue
            p["nan"] = 0
            kind, hmax = SX.RULES[p["rule"]][:2]
            if cfg.get("hmax_rev") and p["setup"] in REV:
                hmax = cfg["hmax_rev"]
            why = None
            held_d = t - p["bi"] + 1
            if c <= p["stop"] and not cfg.get("intraday_stop"):
                why = "손절"
            elif cfg.get("timestop") and held_d == 5 and np.nanmax(Cv[p["bi"]:t + 1, j]) < p["px"] * 1.02 and c <= p["px"] * .95:
                why = "시간 손절"
            elif cfg.get("stage") and not p.get("halved") and c <= p["px"] - .6 * (p["px"] - p["stop"]):
                why = "단계 축소"
            elif kind == "ma5" and c > MA[5][t, j]:
                why = "5일선 회복"
            elif kind == "ma10" and c < MA[10][t, j]:
                why = "10일선 이탈"
            elif kind == "ma20" and c < MA[20][t, j]:
                why = "20일선 이탈"
            elif t - p["bi"] + 1 >= hmax:
                why = "최대 보유일"
            if why:
                p["why"], p["trig"] = why, c
                p_sells.append(p)
        p_buys = []
        if t < d1:
            held = {p["code"] for p in posl}
            slots_max, per_f, cap_f = cfg.get(f"slots_{ph}", cfg["slots"]), cfg.get(f"per_{ph}", cfg["per"]), 1.0   # 국면별 손잡이
            fam_now = cfg.get(f"fam_{ph}", cfg.get("fam"))
            if "idx_on" in cfg:                                   # 지수 ETF 보유 조건 켜짐/꺼짐에 따라 종목 손잡이
                on_ = "on" if IDX_COND[cfg["idx_on"]][t] else "off"
                slots_max, per_f = cfg.get(f"slots_{on_}", cfg["slots"]), cfg.get(f"per_{on_}", cfg["per"])
                fam_now = cfg.get(f"fam_{on_}", cfg.get("fam"))
            if cfg.get("bull") and str(reg[t]) == "on" and k200_up[t] and breadth[t] >= .6:
                slots_max = cfg["bull"]
            if cfg.get("size_phase"):
                slots_max = {"up": 8, "side": 5, "down": 3}[ph]
            if cfg.get("cap200") and below200[t]:
                cap_f = min(cap_f, cfg["cap200"])
            if cfg.get("fx") and F.get("krw_weak", NOFLAG)[t]:
                per_f *= .5
            if cfg.get("macro"):
                if F.get("krw_weak", NOFLAG)[t]:
                    per_f *= .5
                if F.get("oil_up", NOFLAG)[t]:
                    per_f *= .7
                if F.get("credit", NOFLAG)[t]:
                    cap_f = min(cap_f, .2)
            flags = [k_ for k_, v in F.items() if v[t]]
            invested_after = val - sum(p["qty"] * (Cv[t, p["j"]] if np.isfinite(Cv[t, p["j"]]) else 0) for p in p_sells)
            room = max(0.0, cap_f * eq - invested_after)
            slots = slots_max - (len(posl) - len(p_sells))
            if fam_now == "none":
                slots = 0
            if cfg.get("seasonal") and idx[t].month == 12 and idx[t].day >= 15:
                slots = 0                                 # 연말 대주주 양도세 회피 매물 구간엔 신규 매수 쉼
            for pk in picks(t, bool(cfg.get("adopt_expand"))):
                if slots <= 0 or room <= 0:
                    break
                if pk["code"] in held:
                    continue
                if fam_now and not FAM[fam_now](pk["setup"]):
                    continue
                if cfg.get("mkt") == "KOSPI" and IS_KQ[pk["j"]]:
                    continue
                if cfg.get("overheat") and t >= 60 and (Cv[t, pk["j"]] / Cv[t - 60, pk["j"]] > 2.0 or Cv[t, pk["j"]] / Cv[t - 5, pk["j"]] > 1.5):
                    continue                              # 테마 과열(60일 2배·5일 +50%) 종목 제외
                if cfg.get("mom_up") and pk["setup"] in MOM and ph != "up":
                    continue
                if cfg.get("sector") and SECT is not None and pk["setup"] not in REV and not SECT[t, pk["j"]]:
                    continue
                pf = per_f
                if cfg.get("macro") and F.get("rate_up", NOFLAG)[t] and pk["setup"] not in REV:
                    pf *= .5
                amt = pf * eq
                if cfg.get("volsize"):
                    amt = min(amt, cfg["volsize"] * eq / max(.02, -pk["stop_pct"]))
                amt = min(amt, room)
                lim = tick_down(Cv[t, pk["j"]] * (1 + cfg["limit"]))
                if amt // lim < 1:
                    continue
                p_buys.append({**pk, "lim": lim, "amt": amt, "slots": slots_max, "ph": ph, "flags": flags})
                room -= amt
                slots -= 1
            want = bool(cfg.get("park")) and ph == "up" and not (cfg.get("macro") and flags) and not (cfg.get("cap200") and below200[t])
            etf_frac = None
            if "idx_on" in cfg:                                   # 지수 ETF 목표 비중 (조건·변동성 목표)
                etf_frac = cfg["idx_w"] if IDX_COND[cfg["idx_on"]][t] else cfg.get("idx_off_w", 0)
                if cfg.get("idx_vt") and kvol[t] > 0:
                    etf_frac *= min(1.0, cfg["idx_vt"] / kvol[t])
                want = etf_frac > 0
            if "etf_up" in cfg:                                   # 국면별 지수 ETF 목표 비중
                etf_frac = float(cfg.get(f"etf_{ph}", 0) or 0)
                okc = cfg.get("etf_cond", "none") != "breadth200" or (breadth[t] >= .5 and not below200[t])
                want = etf_frac > 0 and okc
            if cfg.get("park_breadth"):
                want = want and breadth[t] >= .5 and not below200[t]
            core = bool(cfg.get("core200")) and etf_frac is None and not want and not below200[t] and breadth[t] >= .5 and ph != "down"
            want = want or core
            reserve = sum(b["amt"] for b in p_buys) * 1.01
            if want:
                tgt = max(0.0, cash + etf - reserve)              # 기본: 남는 현금 전부
                if etf_frac is not None:
                    tgt = min(tgt, etf_frac * eq)
                if core:                                          # 코어: 200일선 위·확산도 50%↑면 순자산 일정 비율을 지수 ETF로
                    tgt = min(tgt, cfg["core200"] * eq)
                if cfg.get("etf_cap"):                            # ChatGPT: min(남는 현금의 50%, 순자산 30%), 주식+ETF 80% 이하
                    tgt = min(tgt * .5, .30 * eq, max(0.0, .8 * eq - val))
                if cfg.get("etf_vol") and kvol[t] > 0:            # ChatGPT: 코스피 20일 변동성 15% 목표
                    tgt *= min(1.0, .15 / kvol[t])
                diff = tgt - etf
                bd_ = cfg.get("band", .02)
                if diff > bd_ * eq:
                    etf += diff * (1 - ETF_C)
                    cash -= diff
                elif diff < -bd_ * eq:
                    cash += -diff * (1 - ETF_C)
                    etf -= -diff
            elif etf > 0:
                cash += etf * (1 - ETF_C)
                etf = 0.0
            park_on = etf > 0
    tr = pd.DataFrame(trades)
    return eqs, invs, etfs, tr


def seg(a_date, b_date):
    a = max(int(np.searchsorted(idx, pd.Timestamp(a_date))), d0)
    b = min(int(np.searchsorted(idx, pd.Timestamp(b_date), side="right")) - 1, d1)
    return a, b


def metrics(eqs, invs, etfs, tr, a, b):
    e = eqs[a - 1:b + 1]
    if b - a < 5 or not np.isfinite(e).all():
        return None
    yrs = (b - a + 1) / 245
    dr = e[1:] / e[:-1] - 1
    out = {"ret": round((e[-1] / e[0] - 1) * 100, 1), "cagr": round(((e[-1] / e[0]) ** (1 / yrs) - 1) * 100, 1),
           "mdd": round(float((e / np.maximum.accumulate(e) - 1).min()) * 100, 1),
           "sharpe": round(float(dr.mean() / dr.std() * np.sqrt(245)), 2) if dr.std() > 0 else None,
           "expo": round(float(np.mean(invs[a:b + 1] / eqs[a:b + 1])) * 100), "etf": round(float(np.mean(etfs[a:b + 1] / eqs[a:b + 1])) * 100)}
    out["calmar"] = round(out["cagr"] / -out["mdd"], 2) if out["mdd"] < 0 else None
    out["kospi"] = round((K[b] / K[a - 1] - 1) * 100, 1)
    if len(tr):
        s = tr[(tr.si >= a) & (tr.si <= b)]
        if len(s):
            out.update({"n": int(len(s)), "win": round(float((s.ret > 0).mean()) * 100, 1), "avg": round(float(s.ret.mean()) * 100, 2),
                        "pf": round(float(s.pl[s.pl > 0].sum() / -s.pl[s.pl < 0].sum()), 2) if (s.pl < 0).any() else None,
                        "stop": round(float(s.why.isin(["손절", "장중 손절"]).mean()) * 100), "dl_n": int(s.dl.sum())})
    return out


def by_phase(eqs, invs, tr, a, b):
    res = {}
    dr = eqs[a:b + 1] / eqs[a - 1:b] - 1
    ph = phase_now[a - 1:b]
    kr = kret[a:b + 1]
    for p in ("up", "side", "down"):
        m = (ph == p) & np.isfinite(dr)
        if m.sum() < 5:
            continue
        x = {"days": int(m.sum()), "ann": round(((np.prod(1 + dr[m])) ** (245 / m.sum()) - 1) * 100, 1),
             "kospi_ann": round(((np.prod(1 + kr[m])) ** (245 / m.sum()) - 1) * 100, 1),
             "expo": round(float(np.mean((invs[a:b + 1] / eqs[a:b + 1])[m])) * 100)}
        if len(tr):
            s = tr[(tr.ph == p) & (tr.si >= a) & (tr.si <= b)]
            if len(s):
                x.update({"n": int(len(s)), "win": round(float((s.ret > 0).mean()) * 100, 1), "avg": round(float(s.ret.mean()) * 100, 2)})
        res[p] = x
    return res


def by_flag(eqs, tr, a, b):
    """대외 변수 경보가 켜진 다음 날들의 성적 vs 꺼진 날들."""
    res = {}
    dr = eqs[a:b + 1] / eqs[a - 1:b] - 1
    kr = kret[a:b + 1]
    for k_, v in F.items():
        on = v[a - 1:b]
        if on.sum() < 20:
            continue
        ann = lambda x: round(((np.prod(1 + x)) ** (245 / max(1, len(x))) - 1) * 100, 1)
        res[k_] = {"lab": FLAB[k_], "days": int(on.sum()), "ann_on": ann(dr[on]), "ann_off": ann(dr[~on]),
                   "kospi_on": ann(kr[on]), "kospi_off": ann(kr[~on])}
        if len(tr):
            s = tr[(tr.si >= a) & (tr.si <= b)]
            f_ = s["flags"].apply(lambda z: k_ in z)
            if f_.sum() >= 10:
                res[k_].update({"n_on": int(f_.sum()), "avg_on": round(float(s.ret[f_].mean()) * 100, 2),
                                "avg_off": round(float(s.ret[~f_].mean()) * 100, 2), "win_on": round(float((s.ret[f_] > 0).mean()) * 100, 1)})
    return res


def by_era(eqs, a_all, b_all):
    out = []
    for s_, e_, ph, why in ERAS:
        a, b = seg(s_ + "-01", (pd.Timestamp(e_ + "-01") + pd.offsets.MonthEnd(0)).strftime("%Y-%m-%d"))
        if b - a < 5 or a < a_all:
            continue
        e = eqs[a - 1:b + 1]
        out.append({"era": f"{s_}~{e_}", "phase": ph, "why": why, "ret": round((e[-1] / e[0] - 1) * 100, 1),
                    "kospi": round((K[b] / K[a - 1] - 1) * 100, 1), "mdd": round(float((e / np.maximum.accumulate(e) - 1).min()) * 100, 1)})
    return out


def boot_sharpe(e1, e2, n=1000, block=20, seed=1):
    """두 전략의 하루 수익률을 같은 날짜 블록으로 다시 뽑아 샤프 차이가 0보다 클 확률."""
    r1, r2 = e1[1:] / e1[:-1] - 1, e2[1:] / e2[:-1] - 1
    T = len(r1)
    rng = np.random.default_rng(seed)
    wins = 0
    for _ in range(n):
        st = rng.integers(0, T - block, T // block + 1)
        ii = (st[:, None] + np.arange(block)[None, :]).ravel()[:T]
        a1, a2 = r1[ii], r2[ii]
        if a2.mean() / a2.std() > a1.mean() / a1.std():
            wins += 1
    return round(wins / n * 100, 1)


if __name__ == "__main__":
    SINGLE = [
        {"key": "park_up", "name": "상승장엔 남는 현금을 코스피 ETF로 (Claude, 10년 결과)", "park": True},
        {"key": "mom_up", "name": "모멘텀 기법(신고가·상대강도·다바스·2단계)은 상승장에서만 (Claude)", "mom_up": True},
        {"key": "size_phase", "name": "국면별 종목 수 상승 8·횡보 5·하락 3 (Claude, 10년 결과)", "size_phase": True},
        {"key": "cap200", "name": "① 코스피 200일선 아래면 주식 총한도 20% (ChatGPT)", "cap200": .2},
        {"key": "bull", "name": "② 강세장(on·200일선 상승·20일선 위 종목 60%↑) 최대 7종목 (ChatGPT)", "bull": 7},
        {"key": "volsize", "name": "③ 변동성 역비중: 순자산 0.8% ÷ 손절 거리 (ChatGPT)", "volsize": .008},
        {"key": "shock", "name": "④ VIX 30↑ 또는 나스닥 -3%↓ 다음 날 신규 매수 중단 (ChatGPT)", "shock": True},
        {"key": "fx", "name": "⑤ 원/달러 20일 +3%↑ 신규 비중 절반 (ChatGPT)", "fx": True},
        {"key": "intraday_stop", "name": "⑥ 장중 손절(손절가 닿으면 바로, 갭 하락은 시가) (ChatGPT)", "intraday_stop": True},
        {"key": "macro", "name": "대외 변수 묶음(원/달러·유가·금리·신용·VIX·나스닥) (ChatGPT B표)", "macro": True, "shock": True},
        {"key": "sector", "name": "업종 추세: 추세형은 업종 60일 수익률 상위 절반만 (트렌드)", "sector": True},
        {"key": "adopt_expand", "name": "참고: 기법 채택에 2005년부터 누적 자료 사용 (사이트는 최근 10년)", "adopt_expand": True},
        # ChatGPT 2차 제안 (10년 결과를 보고 만든 규칙, 20년 결과를 보기 전에 고정)
        {"key": "stage", "name": "단계적 축소: 손절 거리 60% 하락 시 절반 매도 (ChatGPT 2차)", "stage": True},
        {"key": "timestop", "name": "시간 손절: 5일간 +2% 못 가고 5일째 -5% 이하면 정리 (ChatGPT 2차)", "timestop": True},
        {"key": "park_cap", "name": "상승장 ETF + 노출 상한(남는 현금 50%·순자산 30%·총 80%) (ChatGPT 2차)", "park": True, "etf_cap": True},
        {"key": "park_vol", "name": "상승장 ETF + 변동성 목표 15% (ChatGPT 2차)", "park": True, "etf_vol": True},
        {"key": "park_breadth", "name": "상승장 ETF, 20일선 위 종목 50%↑·200일선 위일 때만 (ChatGPT 2차 확산도)", "park": True, "park_breadth": True},
    ]
    GPT_COMBO = {"name": "ChatGPT 추천 묶음: 변동성 역비중 + 노출 제한 ETF(상한·변동성) + 확산도", "volsize": .008, "park": True,
                 "etf_cap": True, "etf_vol": True, "park_breadth": True}
    res = {}
    a_h, b_h = seg(*HOLD)
    a_d, b_d = seg(*DESIGN)
    CURVES = {}


    def evaluate(key, cfg):
        cfg = dict(cfg)
        eqs, invs, etfs, tr = run(cfg)
        r = {"name": cfg.get("name", BASE["name"]), "cfg": {k_: v for k_, v in cfg.items() if k_ != "name"},
             "all": metrics(eqs, invs, etfs, tr, d0, d1), "hold": metrics(eqs, invs, etfs, tr, a_h, b_h), "design": metrics(eqs, invs, etfs, tr, a_d, b_d),
             "phase_hold": by_phase(eqs, invs, tr, a_h, b_h), "phase_design": by_phase(eqs, invs, tr, a_d, b_d),
             "yearly": {str(y): metrics(eqs, invs, etfs, tr, *seg(f"{y}-01-01", f"{y}-12-31")) for y in range(idx[d0].year, idx[d1].year + 1)}}
        CURVES[key] = eqs
        if key in ("base", "combo", "gpt_combo"):
            r["era"] = by_era(eqs, d0, d1)
            # 2024년을 뺀 누적 (특정 연도 의존도)
            yr_r = {y: m["ret"] for y, m in r["yearly"].items() if m}
            r["ex_best_year"] = {"best": max(yr_r, key=yr_r.get), "total_without": round((np.prod([1 + v / 100 for y, v in yr_r.items() if y != max(yr_r, key=yr_r.get)]) - 1) * 100, 1)}
            # 국면 상승→하락 전환 뒤 20·40거래일 성적
            tv = [t for t in range(d0 + 20, d1 - 40) if phase_now[t] == "down" and phase_now[t - 1] != "down" and (phase_now[t - 20:t] == "up").any()]
            r["transition"] = {"n": len(tv), "s20": round(float(np.mean([eqs[t + 20] / eqs[t] - 1 for t in tv])) * 100, 2) if tv else None,
                               "s40": round(float(np.mean([eqs[t + 40] / eqs[t] - 1 for t in tv])) * 100, 2) if tv else None,
                               "k20": round(float(np.mean([K[t + 20] / K[t] - 1 for t in tv])) * 100, 2) if tv else None,
                               "k40": round(float(np.mean([K[t + 40] / K[t] - 1 for t in tv])) * 100, 2) if tv else None}
            if len(tr):
                s3 = tr[tr.why == "손절"].dropna(subset=["trig"])
                if len(s3):
                    r["stop_parts"] = {"n": int(len(s3)), "init": round(float((s3.stop / s3.entry - 1).mean()) * 100, 2),
                                       "overshoot": round(float((s3.trig / s3.stop - 1).mean()) * 100, 2),
                                       "gap": round(float((s3.exit / s3.trig - 1).mean()) * 100, 2), "total": round(float(s3.ret.mean()) * 100, 2)}
                per3 = {"07~13": (2007, 2013), "14~19": (2014, 2019), "20~26": (2020, 2026)}
                sy = idx.year.values[tr.bi.values.astype(int)]
                r["setup_periods"] = {}
                for k_ in sorted(tr.setup.unique()):
                    row = {}
                    for nm_, (y1, y2) in per3.items():
                        g = tr[(tr.setup == k_) & (sy >= y1) & (sy <= y2)]
                        if len(g):
                            top5 = g.ret.sort_values().iloc[:-5] if len(g) > 10 else g.ret
                            row[nm_] = {"n": int(len(g)), "avg": round(float(g.ret.mean()) * 100, 2), "avg_wo_top5": round(float(top5.mean()) * 100, 2)}
                    r["setup_periods"][k_] = row
            r["flags_hold"] = by_flag(eqs, tr, a_h, b_h)
            r["flags_design"] = by_flag(eqs, tr, a_d, b_d)
            r["curve"] = [[str(idx[t].date()), round(float(eqs[t])), round(float(K[t] / K[d0 - 1] * CAP))] for t in range(d0, d1 + 1, 5)]
            if len(tr):
                r["setup_phase"] = {f"{k_}/{p}": {"n": int(len(g)), "win": round(float((g.ret > 0).mean()) * 100, 1), "avg": round(float(g.ret.mean()) * 100, 2)}
                                    for (k_, p), g in tr.groupby(["setup", "ph"])}
                r["why"] = {k_: {"n": int(len(g)), "avg": round(float(g.ret.mean()) * 100, 2)} for k_, g in tr.groupby("why")}
        res[key] = r
        f = lambda m: None if not m else {k_: m.get(k_) for k_ in ("ret", "cagr", "mdd", "sharpe", "calmar", "n", "win")}
        log(key, "\n   봉인", f(r["hold"]), "\n   설계", f(r["design"]))
        return r


    base = evaluate("base", {})
    _ry = {}
    for y in range(idx[d0].year, idx[d1].year + 1):
        a, b = seg(f"{y}-01-01", f"{y}-12-31")
        _ry[str(y)] = {"kospi": round((K[b] / K[a - 1] - 1) * 100, 1), "equal_weight": round((np.prod(1 + ew_ret[a:b + 1]) - 1) * 100, 1)}
    res["base"]["market_by_year"] = _ry
    res["base"]["regime_x_phase"] = pd.crosstab(pd.Series(reg[d0:d1 + 1], name="regime"), pd.Series(phase_now[d0 - 1:d1], name="phase")).to_dict()
    for v in SINGLE:
        v = dict(v)
        evaluate(v.pop("key"), v)
    # 묶음 규칙: 설계 구간(2017~2026)에서 샤프 +0.03 이상, 칼마 비율도 기준 이상인 규칙만 자동 선택 (봉인 구간은 보지 않음)
    bd = base["design"]
    chosen = [v for v in SINGLE if not v["key"].startswith("adopt_") and res[v["key"]]["design"] and (res[v["key"]]["design"]["sharpe"] or 0) >= (bd["sharpe"] or 0) + .03
              and (res[v["key"]]["design"]["calmar"] or -9) >= (bd["calmar"] or -9)]
    combo = {"name": "묶음: " + " + ".join(v["key"] for v in chosen)}
    for v in chosen:
        combo.update({k_: x for k_, x in v.items() if k_ not in ("key", "name")})
    log("묶음에 들어간 규칙", [v["key"] for v in chosen])
    if chosen:
        evaluate("combo", combo)
        for nm_, (a, b) in (("hold", (a_h, b_h)), ("design", (a_d, b_d))):
            res["combo"]["boot_" + nm_] = boot_sharpe(CURVES["base"][a - 1:b + 1], CURVES["combo"][a - 1:b + 1])
        log("부트스트랩: 묶음이 기준보다 샤프가 높을 확률 (봉인/설계)", res["combo"]["boot_hold"], res["combo"]["boot_design"])
    evaluate("gpt_combo", GPT_COMBO)
    for nm_, (a, b) in (("hold", (a_h, b_h)), ("design", (a_d, b_d))):
        res["gpt_combo"]["boot_" + nm_] = boot_sharpe(CURVES["base"][a - 1:b + 1], CURVES["gpt_combo"][a - 1:b + 1])
    out = {"period": [str(idx[d0].date()), str(idx[d1].date())], "hold": HOLD, "design": DESIGN, "stocks": len(cols), "delisted": int(dl_cols.sum()),
           "macro": {k_: [str(v.index[0].date()), str(v.index[-1].date())] for k_, v in MAC.items()}, "sector": SECT is not None,
           "phase_days_hold": pd.Series(phase_now[a_h - 1:b_h]).value_counts().to_dict(), "phase_days_design": pd.Series(phase_now[a_d - 1:b_d]).value_counts().to_dict(),
           "chosen": [v["key"] for v in chosen], "bad_ticks": BAD_TICKS, "adopt_years": ADOPT_DAYS / 245, "variants": res}
    json.dump(out, open(OUT / "sim20.json", "w"), ensure_ascii=False, indent=1, default=str)
    log("끝")
