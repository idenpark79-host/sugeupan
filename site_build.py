"""웹사이트용 데이터 생성 — site/data/*.json

GitHub Actions가 매일 장 마감 후 실행합니다 (한국거래소 통계는 2026-12-25부터 로그인 없이 조회).
  python site_build.py           # 실제 데이터 (KRX 로그인 필요)
  python site_build.py --demo    # 가상 데이터
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

try:
    import ssl
    import certifi
    os.environ.setdefault("SSL_CERT_FILE", certifi.where())
    ssl._create_default_https_context = lambda *a, **k: ssl.create_default_context(cafile=certifi.where())
except ImportError:
    pass

import analysis
import backtest
import commentary
import data as rawdata
import indicators
import model
import patterns
import rating
import shorts
import investors
import themes
import track
import strategy
import universe

OUT = ROOT / "site" / "data"
KST = timezone(timedelta(hours=9))
CFG = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
SITE = {"chart_min_marcap": 0, "flow_min_marcap": 3e11, **CFG.get("site", {})}
INV4 = ["개인", "외국인", "기관합계", "연기금"]
DEMO_REAL = {"005930": "삼성전자", "000660": "SK하이닉스", "005380": "현대차", "000270": "기아",
             "035420": "NAVER", "051910": "LG화학", "006400": "삼성SDI", "068270": "셀트리온",
             "105560": "KB금융", "012330": "현대모비스", "035720": "카카오", "247540": "에코프로비엠",
             "086520": "에코프로", "028300": "HLB", "196170": "알테오젠", "042700": "한미반도체"}


def log(*a):
    print(datetime.now(KST).strftime("%H:%M:%S"), *a, flush=True)


def r1(x):
    return None if x is None or x != x else round(float(x), 1)


def r2(x):
    return None if x is None or x != x else round(float(x), 2)


def _clean(o):
    """JSON에 못 넣는 값(NaN·무한대) → null."""
    if isinstance(o, float):
        return o if o == o and o not in (float("inf"), float("-inf")) else None
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    return o


def dump(name, obj):
    p = OUT / name
    p.parent.mkdir(parents=True, exist_ok=True)
    try:
        s = json.dumps(obj, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    except ValueError:
        s = json.dumps(_clean(obj), ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    p.write_text(s, encoding="utf-8")


def _retry(fn, label, n=4):
    for a in range(n):
        try:
            r = fn()
            if r is not None and len(r):
                return r
            raise RuntimeError("빈 자료")
        except Exception as e:
            log(f"  {label} 실패 {a + 1}/{n}", str(e)[:80])
            if a == n - 1:
                raise
            time.sleep(5 * (a + 1))


def pmap(fn, items, workers, label):
    out, done = {}, 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(fn, it): it for it in items}
        for fu in as_completed(futs):
            done += 1
            try:
                out[futs[fu]] = fu.result()
            except Exception:
                pass
            if done % 100 == 0 or done == len(items):
                log(f"  {label} {done}/{len(items)}")
    return out


# ── 원천 데이터 ───────────────────────────────────────────────
class Source:
    def __init__(self, demo: bool):
        self.demo = demo
        if not demo:
            for wait in (0, 120, 300, 600):                    # 거래소 로그인이 잠시 막히면 쉬었다가 다시
                time.sleep(wait)
                try:
                    stock = universe.krx()
                    break
                except Exception as e:
                    log("거래소 접속 실패, 다시 시도", str(e)[:80])
            else:
                raise RuntimeError("거래소에 접속하지 못했습니다")
            self.k = stock
            self.day = stock.get_nearest_business_day_in_a_week()

    # 전 종목 시세·지표
    def listing(self) -> pd.DataFrame:
        if self.demo:
            u = universe.get_universe(0, ["KOSPI", "KOSDAQ"], demo=True)
            r = np.random.default_rng(3)
            real = pd.DataFrame({"Code": list(DEMO_REAL), "Name": list(DEMO_REAL.values()),
                                 "Market": ["KOSPI"] * 10 + ["KOSPI", "KOSDAQ", "KOSDAQ", "KOSDAQ", "KOSDAQ", "KOSPI"],
                                 "Marcap": r.uniform(2e13, 4e14, len(DEMO_REAL))})
            small = pd.DataFrame({"Code": [f"8{i:05d}" for i in range(140)],
                                  "Name": [f"데모소형{i + 1:03d}" for i in range(140)],
                                  "Market": r.choice(["KOSPI", "KOSDAQ"], 140), "Marcap": r.uniform(3e10, 9e11, 140)})
            u = pd.concat([real, u, small], ignore_index=True)
            rows = []
            for c in u.Code:
                h = rawdata.demo_series(c, 2520)
                a, b = h.iloc[-1], h.iloc[-2]
                rows.append((a.Open, a.High, a.Low, a.Close, a.Close - b.Close, (a.Close / b.Close - 1) * 100,
                             a.Volume, a.Volume * a.Close))
            u[["Open", "High", "Low", "Close", "Change", "ChangePct", "Volume", "Amount"]] = rows
            u["PER"] = r.uniform(4, 40, len(u))
            u["PBR"] = r.uniform(0.3, 5, len(u))
            u["DIV"] = r.uniform(0, 5, len(u))
            u["FRG"] = r.uniform(1, 55, len(u))
            self.day = pd.Timestamp.today().strftime("%Y%m%d")
            return u
        u = universe.krx_listing(self.day)
        try:
            f = self.k.get_market_fundamental(self.day, market="ALL")
            f.index = f.index.astype(str)
            u = u.join(f[[c for c in ("PER", "PBR", "DIV", "BPS", "EPS", "DPS") if c in f.columns]], on="Code")
        except Exception as e:
            log("투자지표 실패", e)
        try:
            fr = self.k.get_exhaustion_rates_of_foreign_investment(self.day, "ALL")
            fr.index = fr.index.astype(str)
            u = u.join(fr[["지분율"]].rename(columns={"지분율": "FRG"}), on="Code")
        except Exception as e:
            log("외국인 지분율 실패", e)
        return u

    def sectors(self, lst: pd.DataFrame) -> dict:
        if self.demo:
            names = ["전기·전자", "운송장비·부품", "화학", "제약", "금융", "IT 서비스", "유통", "기계·장비", "건설", "음식료·담배", "철강·금속", "통신"]
            r = np.random.default_rng(11)
            fixed = {"005930": "전기·전자", "000660": "전기·전자", "005380": "운송장비·부품", "000270": "운송장비·부품",
                     "035420": "IT 서비스", "035720": "IT 서비스", "051910": "화학", "006400": "전기·전자",
                     "068270": "제약", "105560": "금융", "012330": "운송장비·부품", "247540": "전기·전자",
                     "086520": "화학", "028300": "제약", "196170": "제약", "042700": "기계·장비"}
            return {c: fixed.get(c, names[r.integers(len(names))]) for c in lst.Code}
        out = {}
        for mk in ("KOSPI", "KOSDAQ"):
            try:
                df = self.k.get_market_sector_classifications(self.day, mk)
                out.update({str(c): str(v) for c, v in zip(df.index, df["업종명"])})
            except Exception as e:
                log("업종 분류 실패", mk, e)
        return out

    def index(self, name: str, days=400) -> pd.DataFrame:
        sym = {"KOSPI": "^KS11", "KOSDAQ": "^KQ11", "S&P 500": "^GSPC", "NASDAQ": "^IXIC", "원/달러": "KRW=X"}[name]
        if self.demo:
            return rawdata.demo_series(sym, 270)
        if name in ("KOSPI", "KOSDAQ"):
            try:
                end = pd.Timestamp(self.day)
                df = self.k.get_index_ohlcv((end - pd.Timedelta(days=days)).strftime("%Y%m%d"), self.day,
                                            "1001" if name == "KOSPI" else "2001")
                df = df.rename(columns={"시가": "Open", "고가": "High", "저가": "Low", "종가": "Close", "거래량": "Volume"})
                df.index = pd.to_datetime(df.index)
                return df[["Open", "High", "Low", "Close", "Volume"]].astype(float)
            except Exception:
                pass
        return rawdata.fetch(sym, "1y")

    def flow(self, target: str, days: int) -> pd.DataFrame:
        if self.demo:
            idx = pd.bdate_range(end=pd.Timestamp.today().normalize(), periods=int(days / 365 * 252))
            if target in ("KOSPI", "KOSDAQ"):
                r = np.random.default_rng(len(target))
                s = 3e11
                frg = r.normal(0, s, len(idx)) + np.sin(np.arange(len(idx)) / 9) * s * .6
                pen = r.normal(0, s * .25, len(idx)) + np.cos(np.arange(len(idx)) / 13) * s * .2
                inst = pen + r.normal(0, s * .5, len(idx))
                return pd.DataFrame({"개인": -(frg + inst), "외국인": frg, "기관합계": inst, "연기금": pen}, index=idx)
            return universe._demo_flow(target, idx)
        end = pd.Timestamp(self.day)
        df = self.k.get_market_trading_value_by_date((end - pd.Timedelta(days=days)).strftime("%Y%m%d"),
                                                     self.day, target, detail=True)
        return universe.normalize_flow(df)

    # 학습용 장기 시세·수급, 지수, 종목 상세 시세
    sample_flow = False

    def scan_prices(self, codes, years):
        return universe.fetch_all(codes, years, self.demo)

    def scan_flows(self, prices, years):
        return universe.fetch_flows(prices, years, self.demo)

    def kospi(self, years):
        return rawdata.demo_series("^KS11", 252 * years) if self.demo else rawdata.fetch("^KS11", f"{years}y")

    def fund_hist(self, years: int = 10) -> dict | None:
        """월말마다 전 종목 BPS·EPS·DPS(한국거래소 투자지표) — 재무 지표 학습용. 미리보기·데모에서는 없음.
        한국거래소 로그인 세션이 오래 지나면 끊기므로 실행 초반(시세·수급 수집 전)에 받는다."""
        self.fund_diag = {"months": 0, "fail": 0}
        if self.demo or self.sample_flow:
            return None
        import time
        CACHE = ROOT / "cache"
        CACHE.mkdir(exist_ok=True)
        end = pd.Timestamp(self.day)
        try:
            ends = pd.date_range(end - pd.DateOffset(years=years), end, freq="BME").tolist() + [end]
        except ValueError:
            ends = pd.date_range(end - pd.DateOffset(years=years), end, freq="BM").tolist() + [end]
        out = {}
        for d in ends:
            df = None
            for back in range(6):                                  # 월말이 휴일이면 하루씩 앞으로
                ds = (d - pd.tseries.offsets.BDay(back)).strftime("%Y%m%d")
                f = CACHE / f"fund_{ds}.csv"
                if f.exists():
                    df = pd.read_csv(f, index_col=0, dtype={0: str})
                else:
                    for k in range(3):
                        try:
                            df = self.k.get_market_fundamental(ds, market="ALL")
                            break
                        except Exception as e:
                            self.fund_diag["err"] = repr(e)[:300]
                            time.sleep(2 + 2 * k)
                    if df is not None and len(df):
                        df.to_csv(f)
                if df is not None and len(df) and df.get("BPS", pd.Series(dtype=float)).abs().sum() > 0:
                    break
                df = None
            if df is None:
                self.fund_diag["fail"] += 1
                continue
            df.index = df.index.astype(str).str.zfill(6)
            out[pd.Timestamp(ds)] = df[[c for c in ("BPS", "EPS", "DPS") if c in df.columns]].astype(float)
        self.fund_diag["months"] = len(out)
        log(f"    재무 지표 {len(out)}개월 (실패 {self.fund_diag['fail']})")
        return out or None

    def hist(self, code):
        if self.demo:
            return rawdata.demo_series(code, 2520)
        import FinanceDataReader as fdr
        start = (pd.Timestamp(self.day) - pd.Timedelta(days=3700)).strftime("%Y-%m-%d")
        return rawdata._normalize(fdr.DataReader(code, start))

    def etf(self, code) -> pd.DataFrame:
        if self.demo:
            return rawdata.demo_series(code, 700)
        import FinanceDataReader as fdr
        return _retry(lambda: rawdata._normalize(fdr.DataReader(code, (pd.Timestamp(self.day) - pd.Timedelta(days=900)).strftime("%Y-%m-%d"))), f"ETF {code}")

    def us(self, sym) -> pd.Series:
        """미국 지수 종가(^VIX, ^IXIC). 받지 못하면 지난번에 받아 둔 값."""
        if self.demo:
            c = rawdata.demo_series(sym, 700).Close
            return c / c.mean() * 18 if sym == "^VIX" else c
        f = ROOT / "cache" / f"us_{sym.strip('^')}.csv"
        try:
            c = _retry(lambda: rawdata.fetch(sym, "2y")["Close"].dropna(), sym)
            f.parent.mkdir(exist_ok=True)
            c.to_csv(f)
            return c
        except Exception:
            return pd.read_csv(f, index_col=0, parse_dates=True).iloc[:, 0]

    def rank(self, market: str, investor: str, start: str) -> pd.DataFrame:
        if self.demo:
            lst = self._lst[self._lst.Market == market]
            r = np.random.default_rng(abs(hash((market, investor, start))) % 2**32)
            v = r.normal(0, 1, len(lst)) * lst.Marcap.values * 3e-4
            return pd.DataFrame({"Code": lst.Code.values, "net": v})
        df = self.k.get_market_net_purchases_of_equities(start, self.day, market, investor)
        return pd.DataFrame({"Code": df.index.astype(str), "net": df["순매수거래대금"].astype(float).values})


# ── 빌드 단계 ────────────────────────────────────────────────
def build_market(src: Source, lst: pd.DataFrame):
    log("지수·시장 수급")
    indices, kospi_dates = [], None
    for name in ["KOSPI", "KOSDAQ", "S&P 500", "NASDAQ", "원/달러"]:
        try:
            h = src.index(name)
            c = h.Close.dropna()
            if name == "KOSPI":
                kospi_dates = c.index
            indices.append({"name": name, "last": r2(c.iloc[-1]), "chg": r2(c.iloc[-1] - c.iloc[-2]),
                            "pct": r2((c.iloc[-1] / c.iloc[-2] - 1) * 100),
                            "spark": [r2(v) for v in c.iloc[-60:]],
                            "y1": r2((c.iloc[-1] / c.iloc[max(-len(c), -250)] - 1) * 100)})
        except Exception as e:
            log("지수 실패", name, e)
    breadth = {}
    for mk in ("KOSPI", "KOSDAQ"):
        m = lst[lst.Market == mk]
        breadth[mk] = {"up": int((m.ChangePct > 0).sum()), "flat": int((m.ChangePct == 0).sum()),
                       "down": int((m.ChangePct < 0).sum()), "amount": r1(m.Amount.sum() / 1e8),
                       "limitUp": int((m.ChangePct >= 29.5).sum()), "limitDown": int((m.ChangePct <= -29.5).sum())}
    flows = {}
    for mk in ("KOSPI", "KOSDAQ"):
        try:
            f = src.flow(mk, 370).iloc[-250:]
            flows[mk] = {"dates": f.index.strftime("%Y-%m-%d").tolist(),
                         **{i: [r1(v / 1e8) for v in f[i]] for i in INV4}}
        except Exception as e:
            log("시장 수급 실패", mk, e)
    dump("market.json", {"indices": indices, "breadth": breadth, "flows": flows})
    return kospi_dates


def build_listing(lst: pd.DataFrame, detail: set, flowset: set, metrics: dict, sectors: dict,
                  views: dict | None = None, ai_today: dict | None = None, rt: dict | None = None):
    log("종목 목록", len(lst))
    rows = []
    views, ai_today = views or {}, ai_today or {}
    TONE = {"상승": 1, "중립": 0, "하락": -1, "긍정적": 1, "부정적": -1, "강세": 1, "약세": -1}
    for r in lst.itertuples():
        mt = metrics.get(r.Code, {})
        vw, ai = views.get(r.Code), ai_today.get(r.Code, {})
        op = (rt or {}).get("ops", {}).get(r.Code)
        if op and not mt:
            mt = {"r1m": op.get("r1m"), "r3m": op.get("r3m")}
        th = ((rt or {}).get("theme_of") or {}).get(r.Code) or themes.theme_of(r.Code, r.Name, sectors.get(r.Code))
        rows.append([r.Code, r.Name, "P" if r.Market == "KOSPI" else "Q", r2(r.Close), r2(r.Change), r2(r.ChangePct),
                     int(r.Volume or 0), r1(r.Amount / 1e8), r1(r.Marcap / 1e8),
                     r2(getattr(r, "PER", None)), r2(getattr(r, "PBR", None)), r2(getattr(r, "DIV", None)),
                     r2(getattr(r, "FRG", None)), (1 if r.Code in detail else 0) + (2 if r.Code in flowset else 0),
                     r2(r.Open), r2(r.High), r2(r.Low), sectors.get(r.Code, "기타")]
                    + [(int(mt[k]) if k in ("align", "nh", "nl") or k.endswith("S") else r2(mt[k]))
                       if mt.get(k) is not None and mt.get(k) == mt.get(k) else None for k in MET_FIELDS]
                    + [TONE.get(vw["tone"]) if vw else None, vw["head"] if vw else None,
                       ai["20"][0] if "20" in ai else None, ai["5"][0] if "5" in ai else None,
                       (vw or {}).get("sg") or None, op["lv"] if op else None, op["score"] if op else None, th])
    dump("stocks.json", {"fields": ["code", "name", "mkt", "price", "chg", "pct", "vol", "amt", "cap", "per", "pbr",
                                    "div", "frg", "has", "open", "high", "low", "sector"] + MET_FIELDS
                         + ["tone", "head", "ai20", "ai5", "sg", "op", "opS", "th"], "rows": rows})


def build_ranks(src: Source, lst: pd.DataFrame, kospi_dates):
    log("투자자별 순매수 순위")
    src._lst = lst
    names = dict(zip(lst.Code, lst.Name))
    price = lst.set_index("Code")
    dates = list(kospi_dates.strftime("%Y%m%d")) if kospi_dates is not None else []
    out = {}
    for mk in ("KOSPI", "KOSDAQ"):
        out[mk] = {}
        for inv in ("외국인", "기관합계", "연기금", "개인"):
            out[mk][inv] = {}
            for n in (1, 5, 20):
                start = dates[-n] if len(dates) >= n else src.day
                try:
                    df = src.rank(mk, inv, start).dropna()
                    df = df[df.Code.isin(names)]
                    df = df.sort_values("net", ascending=False)
                    pick = pd.concat([df.head(30), df.tail(30).iloc[::-1]])
                    out[mk][inv][str(n)] = [[c, names[c], r1(v / 1e8), r2(price.at[c, "ChangePct"])]
                                            for c, v in zip(pick.Code, pick.net)]
                except Exception as e:
                    log("순위 실패", mk, inv, n, e)
                if not (src.demo or src.sample_flow):
                    time.sleep(0.3)
    dump("rank.json", out)


def _tf_bars(h: pd.DataFrame, long: pd.DataFrame | None):
    """주봉(최근 5년)·월봉(전체) — 장기 시세가 있으면 그것으로, 최근분은 일봉으로 이어 붙임."""
    L = h
    if long is not None and len(long) > len(h):
        long = long[long.Close > 0]
        L = pd.concat([long, h[h.index > long.index[-1]]])[["Open", "High", "Low", "Close", "Volume"]]
    L = L.assign(Open=L.Open.where(L.Open > 0, L.Close), High=L.High.where(L.High > 0, L.Close),
                 Low=L.Low.where(L.Low > 0, L.Close))
    out = []
    for rule, n in (("W", 260), ("M", 999)):
        a = L.assign(t=L.index).groupby(L.index.to_period(rule)).agg(
            t=("t", "first"), o=("Open", "first"), h=("High", "max"), l=("Low", "min"), c=("Close", "last"), v=("Volume", "sum"))
        out.append([[t.strftime("%Y-%m-%d"), r2(o), r2(hi), r2(lo), r2(c), int(v)]
                    for t, o, hi, lo, c, v in a.iloc[-n:].itertuples(index=False)])
    return out


def _dump_hist(code: str, d: pd.DataFrame):
    """일봉 전체(최대 10년)를 열 단위 정수 배열로 — 차트에서 '전체'·주봉·월봉을 볼 때만 불러온다."""
    d = d[["Open", "High", "Low", "Close", "Volume"]].dropna()
    small = float(d.Close.median()) < 1000
    q = (lambda x: [round(float(v), 2) for v in x]) if small else (lambda x: [int(round(float(v))) for v in x])
    o = d.Open.where(d.Open > 0, d.Close)
    obj = {"t": [int(t.strftime("%Y%m%d")) for t in d.index], "o": q(o), "h": q(d.High.where(d.High > 0, d.Close)),
           "l": q(d.Low.where(d.Low > 0, d.Close)), "c": q(d.Close), "v": [int(v) for v in d.Volume]}
    p = OUT / "h" / f"{code}.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, separators=(",", ":")), encoding="utf-8")


def build_details(src: Source, lst: pd.DataFrame, detail: list, flowset: set, scan_prices: dict, scan_flows: dict,
                  pstats: dict | None = None, ai_today: dict | None = None, rt: dict | None = None,
                  long_prices: dict | None = None, short_ctx: tuple | None = None):
    log("종목 상세", len(detail), "/ 수급", len(flowset))

    def get_hist(code):                          # 가능한 한 긴 시세(최대 10년) — 차트 '전체' 기간과 주봉·월봉에 사용
        for P in (long_prices or {}, scan_prices):
            if code in P:
                return P[code]
        return src.hist(code)

    hists = pmap(get_hist, detail, 8, "시세")

    want = [c for c in detail if c in flowset and c in hists]
    if src.demo or src.sample_flow:
        flows = {c: scan_flows[c].iloc[-130:] if c in scan_flows else src.flow(c, 190).reindex(hists[c].index[-130:]).fillna(0) for c in want}
    else:
        more = src.scan_flows({c: hists[c] for c in want if c not in scan_flows}, 1.1)          # 추천 학습에 안 쓰는 종목은 최근 1년만
        flows = {c: f.iloc[-130:] for c in want if (f := scan_flows.get(c, more.get(c))) is not None}
    log(f"    수급 {len(flows)}/{len(want)}종목")
    names = dict(zip(lst.Code, lst.Name))
    metrics, views = {}, {}
    ai_today = ai_today or {}
    for code, h in hists.items():
        full = h[h.Close > 0].copy()
        still = (full[["Open", "High", "Low"]] <= 0).any(axis=1)                   # 거래가 없던 날의 시가·고가·저가는 0으로 온다
        for k in ("Open", "High", "Low"):
            full.loc[still, k] = full.loc[still, "Close"]
        h = full.iloc[-330:]
        if len(h) < 30:
            continue
        halt = bool((h.Volume.iloc[-5:] <= 0).all())                               # 거래정지
        d = indicators.add_indicators(h)
        metrics[code] = _metrics(d, flows.get(code))
        sigs = None
        try:
            fl = patterns.flags(d)
            on = patterns.onsets(fl).iloc[-120:]
            rr, kk = np.nonzero(on.values)
            sigs = [[on.index[i].strftime("%Y-%m-%d"), patterns.KEYS[j]] for i, j in zip(rr, kk)]
            vw = commentary.view(d, pstats, flows.get(code), fl)
            vw["sg"] = sorted({int(j) for j in np.flatnonzero(patterns.onsets(fl).iloc[-3:].values.any(axis=0))})   # 최근 3일 신호 (KEYS 순번)
            views[code] = vw
        except Exception as e:
            vw = None
            if not halt and len(h) >= 130:                                          # 멈춘 종목·새로 상장한 종목은 원래 없다
                log("견해 실패", code, e)
        obj = {"ohlcv": [[t.strftime("%Y-%m-%d"), r2(o), r2(hi), r2(lo), r2(c), int(v)]
                         for t, o, hi, lo, c, v in zip(h.index, h.Open, h.High, h.Low, h.Close, h.Volume)]}
        try:
            res = analysis.analyze(code, names.get(code, code), d, {})
            obj["tech"] = {"trend": res.trend, "score": res.score, "align": res.alignment, "rsi": r1(res.rsi),
                           "atr": r2(d.ATR_pct.iloc[-1] * 100),
                           "ret": {k: r2(v) for k, v in res.returns.items()},
                           "signals": [[n, s] for n, s in res.signals]}
        except Exception:
            pass
        try:
            _dump_hist(code, full)
            obj["hist"] = int(len(full))
        except Exception as e:
            log("장기 시세 실패", code, e)
        if short_ctx and code in short_ctx[0]:
            try:
                sa = shorts.analyze(short_ctx[0][code], full, short_ctx[1].get(code), short_ctx[2])
                if sa:
                    obj["short"] = sa
            except Exception as e:
                log("공매도 분석 실패", code, e)
        if code in flows:
            f = flows[code].iloc[-130:]
            obj["flow"] = {"dates": f.index.strftime("%Y-%m-%d").tolist(),
                           **{i: [r2(v / 1e8) for v in f[i]] for i in INV4 + ["투신", "사모", "금융투자", "보험", "은행", "기타법인"] if i in f}}
        if halt:
            q = h.index[h.Volume > 0]
            obj["halt"] = q[-1].strftime("%Y-%m-%d") if len(q) else ""
        if vw:
            obj["view"] = vw
        if sigs:
            obj["sigs"] = sigs
        if code in ai_today:
            obj["ai"] = ai_today[code]
        if rt and code in rt["ops"]:
            obj["op"] = rt["ops"][code]
        dump(f"s/{code}.json", obj)
    return metrics, views


def _streak(x):
    k = 0
    for v in x[::-1]:
        if not v or (k and (v > 0) != (k > 0)):
            break
        k += 1 if v > 0 else -1
    return k


def _metrics(d: pd.DataFrame, f) -> dict:
    """조건 검색·순위용 종목 지표."""
    c = d.Close
    ret = lambda n: (c.iloc[-1] / c.iloc[-1 - n] - 1) * 100 if len(c) > n else None
    hi = c.iloc[-250:].max()
    lo = c.iloc[-250:].min()
    last = d.iloc[-1]
    mas = [last.get(f"MA{n}") for n in (5, 20, 60, 120)]
    align = 1 if all(pd.notna(mas)) and mas == sorted(mas, reverse=True) else -1 if all(pd.notna(mas)) and mas == sorted(mas) else 0
    m = {"r1w": ret(5), "r1m": ret(21), "r3m": ret(63), "r6m": ret(126), "r1y": ret(245),
         "rsi": last.RSI, "hi52": (c.iloc[-1] / hi - 1) * 100, "lo52": (c.iloc[-1] / lo - 1) * 100,
         "volr": last.Volume / last.VOL_MA20 if last.VOL_MA20 else None, "align": align,
         "d20": (c.iloc[-1] / last.MA20 - 1) * 100 if pd.notna(last.MA20) else None,
         "nh": int(d.High.iloc[-1] >= d.High.iloc[-250:].max()), "nl": int(d.Low.iloc[-1] <= d.Low.iloc[-250:].min()),
         "atr": last.ATR_pct * 100}
    if f is not None and len(f):
        for key, col in (("frg", "외국인"), ("inst", "기관합계"), ("pen", "연기금")):
            x = f[col].fillna(0).values
            m[key + "1"], m[key + "5"], m[key + "20"] = x[-1] / 1e8, x[-5:].sum() / 1e8, x[-20:].sum() / 1e8
            m[key + "S"] = _streak(x)
    return m


MET_FIELDS = ["r1w", "r1m", "r3m", "r6m", "r1y", "rsi", "hi52", "lo52", "volr", "align", "d20", "nh", "nl", "atr",
              "frg1", "frg5", "frg20", "frgS", "inst1", "inst5", "inst20", "instS", "pen1", "pen5", "pen20", "penS"]


SHARE = {"title": "Wake · 오늘 살 것과 팔 것",
         "desc": "급락한 날에만 종목을 사고, 평소에는 미국·금·한국 ETF에 나눠 둡니다.",
         "url": "https://idenpark79-host.github.io/sugeupan/"}


def _share_meta():
    """카카오톡·문자·SNS 링크 미리보기(제목·설명·그림)와 홈 화면 아이콘."""
    c = {**SHARE, **CFG.get("share", {})}
    u = c["url"].rstrip("/") + "/"
    e = lambda x: x.replace("&", "&amp;").replace('"', "&quot;")
    return (f'<title>{e(c["title"])}</title><meta name="description" content="{e(c["desc"])}">'
            f'<meta property="og:type" content="website"><meta property="og:site_name" content="Wake">'
            f'<meta property="og:title" content="{e(c["title"])}"><meta property="og:description" content="{e(c["desc"])}">'
            f'<meta property="og:url" content="{u}"><meta property="og:image" content="{u}og.png">'
            f'<meta property="og:image:width" content="1200"><meta property="og:image:height" content="630">'
            f'<meta property="og:locale" content="ko_KR"><meta name="twitter:card" content="summary_large_image">'
            f'<link rel="icon" type="image/png" href="favicon.png"><link rel="apple-touch-icon" href="apple-touch-icon.png">'
            f'<link rel="manifest" href="manifest.webmanifest"><meta name="apple-mobile-web-app-title" content="Wake">'
            f'<meta name="apple-mobile-web-app-capable" content="yes"><meta name="mobile-web-app-capable" content="yes">')


def write_index():
    """app.html(머리말 + 본문)을 완전한 HTML 문서로 감싸 GitHub Pages용 index.html 생성."""
    src = (ROOT / "site" / "app.html").read_text(encoding="utf-8")
    cut = src.index('<div class="app">')
    head = re.sub(r"<title>.*?</title>\s*|<meta name=\"description\"[^>]*>\s*", "", src[:cut])          # 제목·설명은 _share_meta가 넣는다
    (ROOT / "site" / "index.html").write_text(
        '<!doctype html><html lang="ko"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1,viewport-fit=cover">'
        + _share_meta() +
        '<script>try{var t=JSON.parse(localStorage.getItem("wk_theme"));if(t==="light"||t==="dark")document.documentElement.dataset.theme=t}catch(e){}</script>'
        '<link rel="preconnect" href="https://cdn.jsdelivr.net" crossorigin>'
        '<style>:root{padding-top:env(safe-area-inset-top,0px)}body{margin:0}img{max-width:100%}[hidden]{display:none!important}</style>'
        + head + '</head><body>' + src[cut:] + '</body></html>', encoding="utf-8")


def signal_stats(src, lst, sc, pn, scan_prices, years):
    """신호 통계는 추천 모델보다 넓은 종목(기본 시가총액 1,000억 원 이상)으로 계산 — 대형·중형·중소형 구간별."""
    cap = lst.set_index("Code").Marcap
    u = lst[(lst.Marcap >= sc.get("stats_min_marcap", 1e11)) & lst.Code.str.endswith("0") & ~lst.Name.str.contains("스팩|리츠")]
    codes = u.sort_values("Marcap", ascending=False).Code.tolist()
    extra = [c for c in codes if c not in scan_prices]
    log(f"    통계 대상 {len(codes)}종목 (추가 시세 {len(extra)}종목)")
    more = src.scan_prices(extra, years) if extra else {}
    seg = {c: "L" if cap.get(c, 0) >= 1e12 else "M" if cap.get(c, 0) >= 3e11 else "S" for c in codes}

    def frames():
        for c in codes:
            d = pn.frames.get(c) if pn is not None else None
            if d is None:
                d = more.get(c)
                if d is not None:
                    d = d[["Open", "High", "Low", "Close", "Volume"]]
            if d is not None:
                yield c, d
    st = patterns.stats(frames(), seg=seg, log=log, workers=min(4, os.cpu_count() or 1))
    m = st.get("_meta", {})
    log(f"    {m.get('stocks', 0)}종목 · 신호 {m.get('signals', 0)}종 · 발생 {m.get('events', 0):,}건")
    ext = {c: (scan_prices.get(c) if c in scan_prices else more.get(c)) for c in codes}
    return st, {c: d[["Open", "High", "Low", "Close", "Volume"]] for c, d in ext.items() if d is not None}


FUND_DIAG = {}


def build_themes(rt: dict | None, lst: pd.DataFrame, metrics: dict):
    """섹터·테마 동향 — 주도섹터 순위, 대장주, 수급, 투자의견 분포."""
    if not rt:
        dump("themes.json", {"ok": False})
        return
    names = dict(zip(lst.Code, lst.Name))
    ops = rt["ops"]
    rows = []
    for t, x in sorted(rt["themes"].items(), key=lambda z: z[1]["rank"]):
        mem = x["members"]
        dist = [sum(1 for c in mem if ops.get(c, {}).get("lv") == lv) for lv in (2, 1, 0, -1, -2)]
        fl = {k: sum((metrics.get(c) or {}).get(k) or 0 for c in mem) for k in ("frg5", "inst5")}
        has_fl = any((metrics.get(c) or {}).get("frg5") is not None for c in mem)
        rows.append({"name": t, "rank": x["rank"], "rank1w": x["rank1w"], "rank1m": x["rank1m"], "n": x["n"], "cap": r1(x["cap"] / 1e8),
                     **{k: r2(x[k] * 100) for k in ("r1d", "r1w", "r1m", "r3m", "r6m", "r1y", "rel1m", "rel3m", "br20", "br60", "hi", "amtShare")},
                     "amt": r2(x["amt"]), "score": r1(x["score"] * 100), "dist": dist,
                     "flow": {k: r1(v) for k, v in fl.items()} if has_fl else None,
                     "lead": [[c, names.get(c, c)] for c in x["lead"]], "members": mem,
                     "series": x["series"][::2] + ([x["series"][-1]] if len(x["series"]) % 2 == 0 else []), "rankHist": x["scoreHist"]})
    dump("ops.json", {c: [o["lv"], o["score"], o["why"][:2]] for c, o in ops.items()})
    m = rt["meta"]
    dump("themes.json", {"ok": True, "asof": m["asof"], "themes": rows, "market": m["market"][::2] + [m["market"][-1]],
                         "mret": {k: r2(v * 100) for k, v in m["mret"].items()},
                         "val": m["val"], "monthly": m["monthly"], "consist": m["consist"], "dec": m["dec"], "tval": m["tval"],
                         "oos": m["oos"], "n": m["n"], "cut": m["cut"], "fc": m.get("fc"), "fh": m.get("fh"), "value": m.get("value")})
    try:
        (ROOT / "track").mkdir(exist_ok=True)
        (ROOT / "track" / "model.json").write_text(json.dumps({"asof": m.get("asof"), "fund": FUND_DIAG, "val": m.get("val"), "fh": m.get("fh"), "value": m.get("value"),
            "market": (rt.get("picks") or {}).get("market"), "picks": {h: x.get("segs", {}) for h, x in (rt.get("picks") or {}).items() if h not in ("warn", "market")}}, ensure_ascii=False, indent=1), encoding="utf-8")
    except Exception as e:
        log("모델 기록 실패", e)


def build_patterns(pstats: dict | None):
    """차트 패턴 성적표 — 패턴 뒤 1주·1개월 실제 성과 (전 종목 · 10년)."""
    if not pstats:
        dump("patterns.json", {"ok": False})
        return
    rows = []
    for k, n, b, d in patterns.PATTERNS:
        e = pstats.get(k, {})
        sg = {g: [x.get("n", 0), x.get("5"), x.get("20")] for g, x in (e.get("seg") or {}).items()}
        rows.append([k, n, b, d, e.get("n", 0), e.get("5"), e.get("20"), patterns.CAT.get(k, ""), sg])
    dump("patterns.json", {"ok": True, "base": pstats.get("_base"), "meta": pstats.get("_meta"), "segs": patterns.SEG, "rows": rows})


def _ai_today(results: dict) -> dict:
    """종목별 오늘 점수 {코드: {"20": [백분위, 기대수익%, 확률%]}}."""
    out = {}
    for H, r in results.items():
        for code, (p, e, w) in r.today.items():
            b = r.band.get(code)
            out.setdefault(code, {})[str(H)] = [round(p * 100, 1), r2(e * 100), r1(w * 100)] + ([[r2(x * 100) for x in b]] if b else [])
    return out


def _why(p, vw, H):
    """모델 근거가 2개 미만이면 과거 성적이 좋은 현재 패턴, 변동폭 순으로 보충 — 근거 없는 추천은 없게."""
    why = list(p["why"])
    if len(why) < 2 and vw:
        j = 5 if H >= 20 else 4
        for x in vw.get("pats", []):
            st = x[j]
            if x[3] > 0 and st and st[1] is not None and st[1] >= 0.3 and st[3] >= 300:
                why.append(f"{x[1]} 신호 · 과거 {model.HZ.get(H, '')} 초과수익 {st[1]:+.1f}%p")
                if len(why) >= 2:
                    break
    if len(why) < 2:
        why.append(f"일평균 변동폭 {p['atrp'] * 100:.1f}% · 목표가 도달 여력")
    return why[:3]


def sync_rec_views(views: dict, rt: dict | None = None):
    """추천 목록의 기술적 의견을 종목 화면과 같은 데이터(수급 포함)로 맞춤."""
    p = OUT / "rec.json"
    if not p.exists() or not views:
        return
    rec = json.loads(p.read_text(encoding="utf-8"))
    if not rec.get("ok"):
        return
    for h in rec.get("h", {}).values():
        for pk in h.get("picks", []):
            vw = views.get(pk["code"])
            if vw:
                pk["view"] = commentary.lite(vw)
            op = (rt or {}).get("ops", {}).get(pk["code"])
            if op:
                pk["op"] = {k: op[k] for k in ("lv", "lab", "score", "theme")}
    dump("rec.json", rec)


def build_trade(src: Source, lst: pd.DataFrame, px: dict, live: bool) -> dict:
    """급락 반등 신호(rebound.py) → 자산 배분·모의계좌(plan.py). live=False면 저장소의 기록을 건드리지 않는다."""
    import plan, rebound
    log("급락 반등 신호·모의계좌")
    u = lst[lst.Code.str.endswith("0") & ~lst.Name.str.contains("스팩|리츠")]
    names, mk = dict(zip(u.Code, u.Name)), dict(zip(u.Code, u.Market))
    P = rebound.panel({c: px[c] for c in u.Code if c in px}, shares={c: m / p for c, m, p in zip(u.Code, u.Marcap, u.Close) if p > 0})
    kospi = src.index("KOSPI", days=900)["Close"].astype(float)
    X = rebound.features(P, kospi, src.us("^VIX"), src.us("^IXIC"), np.array([mk.get(c) == "KOSDAQ" for c in P["C"].columns]))
    loss = {c for c, e in zip(u.Code, u.EPS) if not e > 0} if "EPS" in u else None       # 적자 기업은 거래소 투자지표에서 EPS가 0
    adm = universe.admin_codes(src.day) if live else None
    log(f"    사지 않는 종목: 적자 {len(loss) if loss is not None else '모름'} · 관리·주의환기 {len(adm) if adm is not None else '모름'}")
    days = rebound.today(X, P, names, mk, days=8, loss=loss, admin=adm)
    etf = {k: src.etf(v[0]) for k, v in plan.ETF.items()}
    # 신호 세기 기록(매수선 = 100)
    T = ROOT / "track"
    sf = T / "signal.csv"
    sig = dict(line.split(",") for line in sf.read_text().split()) if sf.exists() else {}
    for d in days:
        sig.setdefault(d["date"], str(round(max(0.0, d["best"]) / rebound.TH, 1)))
    sig[days[-1]["date"]] = str(round(max(0.0, days[-1]["best"]) / rebound.TH, 1))
    hist = [[k, float(v)] for k, v in sorted(sig.items())][-260:]
    pf = T / "paper.json" if live else OUT / "_paper.json"
    if not live and (T / "paper.json").exists():
        shutil.copy(T / "paper.json", pf)
    A, tg = plan.run(pf, [pd.Timestamp(d["date"]) for d in days], px, etf, kospi, {d["date"]: d["picks"] for d in days}, {d["date"]: d["br"] / 100 for d in days})
    V = plan.view(A, px, etf, tg)
    if live:
        T.mkdir(exist_ok=True)
        pf.write_text(json.dumps(A, ensure_ascii=False, indent=1), encoding="utf-8")
        sf.write_text("\n".join(f"{k},{v}" for k, v in sorted(sig.items())) + "\n")
    else:
        pf.unlink(missing_ok=True)
    rows = {r["code"]: {**r, "sig": round(r["exp"] / rebound.TH, 1)} for r in days[-1]["rows"]}
    for c, r in rows.items():
        r["line"] = round(rebound.sell_line(px[c].Close) or 0)
    buy = [b["code"] for b in V["buy"]]
    more = {b["code"] for b in V["buy"] if b.get("add")}
    held = {h["code"] for h in V["hold"]}
    kr, cd = tg["kr"], plan.ETF["cd"]
    log(f"    신호 {hist[-1][1]} · 살 종목 {[rows[c]['name'] for c in buy]} · 배분 {[(a['k'], a['w']) for a in V['alloc']]}")
    return {"asof": days[-1]["date"], "sig": {"now": hist[-1][1], "th": 100, "hist": hist}, "per": round(rebound.PER * 100, 1), "day": rebound.PER_DAY, "slots": rebound.SLOTS, "rsi": rebound.RSI_EXIT, "hmax": rebound.HMAX,
            "picks": [{**rows[c], "setup": "wash", **({"add": True} if c in more else {})} for c in buy], "near": [r for c, r in rows.items() if c not in buy and c not in held and r["sig"] >= 30][:5],
            "paper": V, "book": {"wash": {"name": "급락 반등"}}, "alloc": V["alloc"],
            "etf": {"on": kr["on"], "code": plan.ETF["kr"][0], "name": plan.ETF["kr"][1], "close": V["alloc"][1]["close"], "r60": kr["r60"], "breadth": kr["breadth"]},
            "cash_etf": {"code": cd[0], "name": cd[1], "close": V["alloc"][-1]["close"]}}


def build_rec(rt: dict | None, lst, src, prices: dict, demo: bool, sx: dict | None = None):
    """추천종목(rec.json: 매매 기법별 신호)과 실제 추천 누적 성적(track.json)."""
    log("추천·누적 성적")
    pk = (rt or {}).get("picks") or ({"market": None} if sx else None)
    if not pk:
        dump("rec.json", {"ok": False})
        dump("track.json", {"h": {}})
        return
    names = dict(zip(lst.Code, lst.Name))
    mkt = pk.get("market")
    pk = {k: v for k, v in pk.items() if k not in ("warn", "market")}
    wn = None
    for h in pk.values():
        for p in h["picks"]:
            p["name"] = names.get(p["code"], p["name"])
            p["close"] = r2(p["close"])
    for p in (wn or {}).get("list", []):
        p["name"] = names.get(p["code"], p["name"])
        p["close"] = r2(p["close"])
    if sx:
        for p in sx["picks"]:
            p["name"] = names.get(p["code"], p["name"])
            op = (rt or {}).get("ops", {}).get(p["code"])
            if op:
                p["op"] = {k: op[k] for k in ("lv", "lab", "score", "theme")}
    asof = (rt or {}).get("meta", {}).get("asof") or (sx or {}).get("asof")
    dump("rec.json", {"ok": True, "asof": asof, "h": {}, "sx": sx, "market": mkt})
    cv = ROOT / "research_static" / "curve20.json"                  # 20년 모의 결과(tools/rebound_study.py가 만든 값)
    if cv.exists():
        shutil.copy(cv, OUT / "curve.json")
    day = pd.Timestamp(src.day).strftime("%Y-%m-%d")
    path = (OUT / "_track_demo.csv") if (demo or src.sample_flow) else (ROOT / "track" / "picks.csv")
    tr = track.load(path)
    need = set(tr[tr.status == "open"].code) - set(prices)
    extra = {}
    if need and not demo and not src.sample_flow:
        import FinanceDataReader as fdr
        start = (pd.Timestamp(day) - pd.Timedelta(days=150)).strftime("%Y-%m-%d")
        for c in need:
            try:
                extra[c] = rawdata._normalize(fdr.DataReader(c, start))
            except Exception:
                pass
    tr = track.update(tr, {**prices, **extra})
    if sx and sx["picks"]:
        import rebound as _rb
        L = [{**p, "prob": 0.7, "exp": p["exp"] / 100, "grade": "wash", "target": p["line"] or p["close"] * 1.05} for p in sx["picks"]]
        tr = track.add_today(tr, sx["asof"], L, h=_rb.HMAX, n=20)
    if not (demo or src.sample_flow):
        path.parent.mkdir(exist_ok=True)
        tr.to_csv(path, index=False)
    else:
        path.unlink(missing_ok=True)
    try:                                   # 주문 도우미용: 최근 추천 종목별 매도 규칙 발동 여부 (공개 데이터, 계좌 정보 없음)
        ex_ = track.exit_signals(tr, {**prices, **extra})
        dump("exits.json", {"asof": day, "by": ex_})
    except Exception as e:
        log("매도 신호 실패", e)
    out = track.summary(tr)
    try:
        kos = src.index("KOSPI", days=500)["Close"]
    except Exception:
        kos = None
    try:
        out["hist"] = track.history(tr, {**prices, **extra}, kos)
    except Exception as e:
        log("추천 이력 실패", e)
    dump("track.json", out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--offline", help="공개 일별 시세(marcap) 폴더 — 로컬 미리보기용")
    ap.add_argument("--no-ai", action="store_true")
    ap.add_argument("--ui", action="store_true", help="자료는 그대로 두고 화면(index.html)만 새로")
    ap.add_argument("--max-detail", type=int, default=0, help="상세 데이터 종목 수 제한 (미리보기용)")
    args = ap.parse_args()
    write_index()
    if args.ui:
        assert (OUT / "meta.json").exists(), "화면 자료가 없습니다"
        return
    t0, began = time.time(), datetime.now(KST)
    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir(parents=True)
    if args.offline:
        sys.path.insert(0, args.offline)
        from offline import OfflineSource
        src = OfflineSource()
    else:
        src = Source(args.demo)
    lst = src.listing()
    try:
        fund = src.fund_hist(10)
        FUND_DIAG.update(getattr(src, "fund_diag", {}))
    except Exception as e:
        FUND_DIAG["err"] = repr(e)[:300]
        log("재무 지표 실패", e)
        fund = None
    lst = lst[lst.Close > 0].reset_index(drop=True)
    kd = build_market(src, lst)
    build_ranks(src, lst, kd)

    results, pn, pstats, scan_prices, scan_flows, rt = {}, None, None, {}, {}, None
    sectors_map = src.sectors(lst)
    ext_prices, short_ctx = {}, None
    if not args.no_ai:
        log("학습용 데이터 수집")
        sc = CFG.get("scan", {})
        try:
            u = lst[lst.Marcap >= sc.get("min_marcap", 1e12)][["Code", "Name", "Market", "Marcap"]]
            u = u[u.Code.str.endswith("0") & ~u.Name.str.contains("스팩|리츠")].sort_values(
                "Marcap", ascending=False).reset_index(drop=True)
            years = sc.get("history_years", 10)
            scan_prices = src.scan_prices(list(u.Code), years)
            scan_flows = src.scan_flows(scan_prices, years)
            kospi = src.kospi(years)
            pn = strategy.build_panel(scan_prices, u, kospi["Close"], scan_flows)
            log("기술적 신호 통계")
            pstats, ext_prices = signal_stats(src, lst, sc, pn, scan_prices, years)
            log("섹터 동향·투자의견")
            try:
                rt = rating.build(ext_prices, dict(zip(lst.Code, lst.Marcap)), dict(zip(lst.Code, lst.Name)), sectors_map, log=log,
                                  flows=None if (src.demo or src.sample_flow) else scan_flows, fund=fund)
            except Exception as e:
                import traceback
                traceback.print_exc()
                log("투자의견 실패", e)
            log("투자 주체별 매매 특성")
            try:
                inv = investors.study(scan_prices, scan_flows, log=log)
                dump("investors.json", {**inv, "sample": bool(src.demo or src.sample_flow)})
            except Exception as e:
                log("투자 주체 분석 실패", e)
            log("공매도")
            try:
                sample = bool(src.demo or src.sample_flow)
                scodes = [c for c in lst[lst.Marcap >= SITE["flow_min_marcap"]].Code if c in ext_prices]
                shares = {c: m / p for c, m, p in zip(lst.Code, lst.Marcap, lst.Close) if p and p > 0}
                sdata = shorts.fetch(scodes, ext_prices, sample, shares, log=log)
                sst = shorts.study(sdata, ext_prices, shares, log=log)
                dump("short.json", {**sst, "sample": sample})
                short_ctx = (sdata, shares, kospi["Close"])
            except Exception as e:
                import traceback
                traceback.print_exc()
                log("공매도 실패", e)
        except Exception as e:
            import traceback
            traceback.print_exc()
            log("AI 스캔 실패", e)
    build_patterns(pstats)
    dump("bt.json", {"ok": False})
    detail = lst[lst.Marcap >= SITE["chart_min_marcap"]].sort_values("Marcap", ascending=False).Code.tolist()
    log("나머지 종목 시세")                              # 신호는 전 종목으로 계산하고, 종목 화면도 같은 시세를 쓴다
    all_px = {**ext_prices, **scan_prices}
    all_px.update({c: d for c, d in pmap(src.hist, [c for c in detail if c not in all_px], 8, "시세").items() if d is not None and len(d)})
    sx = build_trade(src, lst, all_px, not (args.demo or src.sample_flow))
    if ext_prices:
        log("오를 확률·먼저 닿을 확률 학습·검증")
        try:
            import forecast2
            fbys, fmeta = forecast2.build(ext_prices, dict(zip(lst.Code, lst.Marcap)), log=log,
                                          live_path=None if (args.demo or src.sample_flow) else ROOT / "track")
            dump("fc2.json", {"meta": fmeta, "by": fbys})
            if not (args.demo or src.sample_flow):
                (ROOT / "track" / "fc2_diag.json").write_text(json.dumps(
                    {"asof": fmeta.get("asof"), "n": len(fbys), "H": fmeta.get("H"), "cuts": (fmeta.get("barrier") or {}).get("cuts"),
                     "live": {k: v for k, v in (fmeta.get("live") or {}).items() if k != "bins"}}, ensure_ascii=False, indent=1), encoding="utf-8")
        except Exception as e:
            import traceback
            traceback.print_exc()
            log("오를 확률 실패", e)
    build_rec(rt, lst, src, all_px, args.demo, sx)
    ai_today = {c: {"20": [o["score"]]} for c, o in ((rt or {}).get("ops") or {}).items()}   # 퀀트 스코어 = 투자의견 점수

    if args.max_detail:
        keep = (set(detail[:args.max_detail]) | set(DEMO_REAL)
                | {p["code"] for k, h in ((rt or {}).get("picks") or {}).items() if k != "market" for p in (h.get("list", []) if k == "warn" else h["picks"])})
        detail = [c for c in detail if c in keep]
    flowset = set(lst[lst.Marcap >= SITE["flow_min_marcap"]].Code)
    if not (OUT / "investors.json").exists():
        dump("investors.json", {"ok": False})
    if not (OUT / "short.json").exists():
        dump("short.json", {"ok": False})
    metrics, views = build_details(src, lst, detail, flowset, scan_prices, scan_flows, pstats, ai_today, rt, all_px, short_ctx)
    del ext_prices, all_px
    have = {p.stem for p in (OUT / "s").glob("*.json")}
    have_flow = {c for c in have if c in flowset}
    build_listing(lst, have, have_flow, metrics, sectors_map, views, ai_today, rt)
    try:
        build_themes(rt, lst, metrics)
    except Exception as e:
        import traceback
        traceback.print_exc()
        log("섹터 동향 실패", e)
        dump("themes.json", {"ok": False})
    sync_rec_views(views, rt)
    now = datetime.now(KST)
    dump("meta.json", {"updated": now.strftime("%Y-%m-%d %H:%M"), "began": began.strftime("%Y-%m-%d %H:%M"), "asof": pd.Timestamp(src.day).strftime("%Y-%m-%d"),
                       "demo": args.demo, "sampleFlow": bool(src.sample_flow)})
    if not (args.demo or src.sample_flow):                  # 자료가 비면 올리지 않는다(지난 화면을 그대로 둠)
        mk = json.loads((OUT / "market.json").read_text(encoding="utf-8"))
        ix = {x["name"] for x in mk["indices"]}
        if len(lst) < 2000 or len(have) < 2000 or not {"KOSPI", "KOSDAQ"} <= ix or not sx.get("paper"):
            raise SystemExit(f"자료가 모자라 올리지 않습니다: 종목 {len(lst)}, 상세 {len(have)}, 지수 {sorted(ix)}")
    log(f"완료 {time.time() - t0:.0f}초 · {sum(f.stat().st_size for f in OUT.rglob('*.json')) / 1e6:.1f}MB")


if __name__ == "__main__":
    main()
