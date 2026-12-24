"""연구용 자료 묶음을 암호화해 내보낸다(공개 저장소이므로 열쇠 없이는 읽을 수 없게). 결과: research/panel.enc.*, research/panel.key.enc"""
import io, json, lzma, os, subprocess, sys, time
from pathlib import Path
sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1])]
import numpy as np, pandas as pd
import sim20 as S
PUB = """-----BEGIN PUBLIC KEY-----
MIIBojANBgkqhkiG9w0BAQEFAAOCAY8AMIIBigKCAYEAt+92F0XTPdtWFfkuDvTx
09jgDeFIuiptAKyWyP5S5cmo/78GCc7OwtSMIOp46gaMR7GQf0R/c5DEhvAhvLa2
G8k98BB/FxSOMS8yxb5M97W2Jq8c9ylpLBVr8168eLw1IXT121pCJIhnZDmoR47K
RzfSH4t4Oj0tNE4ANj2omoWF0S+DR9LIBpsK1L63WdZ559OeU/GekTSsSXoPt1mN
7Z3kUgpI/pcgWGQ74fKL/jJ05Fe0Ob3L3QU5spc5u4nXQtDo8a4/d6P44uP+1YFX
M1KkrgAQMr0js6TLZgWht6y2g0Qcpx1+48f8+DO3qpjqtwaA8zMvg43XKQWqvKUA
iuWI8BBexbb2QsaMZCccjGQH2LtBvYPWSG3mWAHBN+7omXY8RBlApvlMQrgMjtUC
HoTWxmGTZrsaMneeQaafzXBjcn3yR7k/QgdGoi+zLszqcu8p2stb3sHmSR+tqaNC
O3E7s94tfGUDAUrmWTTC+9EBDy/olYI1gXonk4/K1IlTAgMBAAE=
-----END PUBLIC KEY-----
"""
R = Path("research"); R.mkdir(exist_ok=True)
idx, cols = S.idx, S.cols
A = {}
for k, v in (("C", S.Cv), ("O", S.Ov), ("H", S.Hv), ("L", S.Lv)):
    A[k] = np.where(np.isfinite(v), np.rint(v), 0).astype(np.int32)
A["V"] = np.where(np.isfinite(S.P["V"].values), S.P["V"].values, 0).astype(np.float32)
A["cap"] = np.nan_to_num(S.P["capT"].values / 1e8).astype(np.float32)               # 억 원
A["K"] = S.K.astype(np.float64)
A["idx"] = np.array([f"{d:%Y%m%d}" for d in idx]).astype("U8")
A["cols"] = np.array(cols).astype("U6"); A["kq"] = S.IS_KQ; A["dl"] = S.dl_cols
A["names"] = np.array([S.names.get(c, "") for c in cols]).astype("U40")
# 월말 재무(PBR·PER·배당)
FD = S.universe.CACHE / "fund"
ts, fu = [], []
for f in sorted(FD.glob("*.pkl")):
    d = pd.read_pickle(f); d.index = [str(x).zfill(6) for x in d.index]
    d = d[~d.index.duplicated()]
    m = np.full((len(cols), 5), np.nan, np.float32)
    for q, c in enumerate(("PBR", "PER", "DIV", "BPS", "EPS")):
        if c in d.columns:
            m[:, q] = pd.to_numeric(d[c].reindex(cols), errors="coerce").values
    ts.append(f.stem); fu.append(m)
if fu:
    A["fund_t"] = np.array(ts).astype("U8"); A["fund"] = np.stack(fu)
S.log("재무", len(ts))
# 업종
lab = {}
for mk in ("KOSPI", "KOSDAQ"):
    try:
        d = S.src.k.get_market_sector_classifications(S.src.day, mk)
        c = [x for x in d.columns if "업종" in x][0]
        lab.update({str(a): str(b) for a, b in d[c].items()})
    except Exception as e:
        S.log("업종 실패", str(e)[:80])
A["sector"] = np.array([lab.get(c, "") for c in cols]).astype("U24")
np.savez(R / "panel.npz", **A)
S.log("묶음", {k: v.shape for k, v in A.items()})
# 지수·ETF·해외 자산
import FinanceDataReader as fdr
import yfinance as yf
frames = {}
for s in ("KS11", "KQ11", "KS200", "069500", "229200", "357870", "360750", "133690", "411060", "132030", "305080", "308620", "114260", "148070", "152380",
          "143850", "195930", "241180", "192090", "329200", "273130", "367380", "379800", "381170", "458730", "102110", "261240", "138230"):
    try:
        d = fdr.DataReader(s, "2002-01-01")
        d = d[[c for c in ("Open", "High", "Low", "Close", "Volume") if c in d.columns]].astype(float)
        d.index = pd.to_datetime(d.index).tz_localize(None); frames["kr_" + s] = d
    except Exception as e:
        S.log("국내 실패", s, str(e)[:80])
for s in ("^GSPC", "^SP500TR", "^NDX", "^IXIC", "^SOX", "^XNDX", "SPY", "QQQ", "GC=F", "GLD", "IEF", "TLT", "SHY", "AGG", "EFA", "EEM", "VNQ", "DBC", "KRW=X", "^VIX", "^TNX", "DX-Y.NYB", "CL=F", "^N225", "HYG", "LQD", "EWY", "JPYKRW=X"):
    try:
        d = yf.download(s, start="2002-01-01", progress=False, auto_adjust=False)
        if isinstance(d.columns, pd.MultiIndex):
            d.columns = d.columns.get_level_values(0)
        d = d[[c for c in ("Open", "High", "Low", "Close", "Adj Close", "Volume") if c in d.columns]].astype(float)
        d.index = pd.to_datetime(d.index).tz_localize(None); frames["us_" + s] = d
        time.sleep(1)
    except Exception as e:
        S.log("해외 실패", s, str(e)[:80])
S.log("지수·ETF", {k: (len(v), str(v.index[0].date()) if len(v) else None) for k, v in frames.items()})
pd.to_pickle(frames, R / "frames.pkl")
(R / "pub.pem").write_text(PUB)
sh = lambda c: subprocess.run(c, shell=True, check=True, cwd=R)
sh("tar cf - panel.npz frames.pkl | xz -T0 -6 > panel.txz")
sh("openssl rand -hex 32 > k && openssl enc -aes-256-ctr -pbkdf2 -pass file:k -in panel.txz -out panel.bin")
sh("openssl pkeyutl -encrypt -pubin -inkey pub.pem -in k -out panel.key.enc -pkeyopt rsa_padding_mode:oaep")
sh("split -b 45m -d panel.bin panel.enc. && rm -f k panel.bin panel.txz panel.npz frames.pkl pub.pem && ls -la")
json.dump({"ok": True, "n": len(cols)}, open(R / "panel.json", "w"))
S.log("끝")
