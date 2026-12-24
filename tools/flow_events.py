"""연구: 급락일(flow_days.txt: 5거래일 전, 당일)의 종목별 외국인·기관 순매수(5일·당일, 백만 원)와 외국인 지분율을 모아 암호화해 내보낸다."""
import json, lzma, os, re, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd
from pykrx import stock
sys.path.insert(0, str(Path(__file__).resolve().parent))
ROOT = Path(__file__).resolve().parents[1]
R = Path("research"); R.mkdir(exist_ok=True)
C = Path("cache20/flowev"); C.mkdir(parents=True, exist_ok=True)
PUB = re.search(r'PUB = """(.*?)"""', (ROOT / "tools" / "export_panel.py").read_text(), re.S).group(1)
D = [x.split() for x in (ROOT / "tools" / "flow_days.txt").read_text().split("\n") if x.strip()]
t0, LIMIT = time.time(), float(os.environ.get("MAX_MIN", 235)) * 60
log = lambda *a: print(f"[{time.time() - t0:6.0f}s]", *a, flush=True)


def call(f, *a):
    for k in range(4):
        try:
            d = f(*a)
            if d is not None and len(d):
                return d
        except Exception as e:
            err = str(e)[:80]
        time.sleep(1.5 * (k + 1))
    return None


def one(x):
    a, b = x
    fn = C / f"{b}.pkl"
    if fn.exists():
        return 1
    if time.time() - t0 > LIMIT:
        return 0
    out = {}
    for k, inv in (("f", "외국인"), ("i", "기관합계")):
        for w, s in (("5", a), ("1", b)):
            d = call(stock.get_market_net_purchases_of_equities_by_ticker, s, b, "ALL", inv)
            if d is None:
                return 0
            out[k + w] = (d["순매수거래대금"] / 1e6).round().astype("float64")
    d = call(stock.get_exhaustion_rates_of_foreign_investment_by_ticker, b, "ALL")
    if d is not None:
        out["own"] = (d["지분율"] * 100).round().astype("float64")
    pd.DataFrame(out).to_pickle(fn)
    return 1


D = D[::-1]
if os.environ.get("TEST"):
    D = D[::max(1, len(D) // 12)]
t1 = time.time(); print(one(D[0]), "첫 날 걸린 시간", round(time.time() - t1, 1)); print(pd.read_pickle(C / f"{D[0][1]}.pkl").describe().round(0).to_string())
print(one(D[-1]), D[-1]); print(pd.read_pickle(C / f"{D[-1][1]}.pkl").describe().round(0).to_string())
with ThreadPoolExecutor(4) as ex:
    n = 0
    for k, r in enumerate(ex.map(one, D)):
        n += r
        if k % 100 == 0:
            log(k, "/", len(D), "성공", n)
F = sorted(C.glob("*.pkl"))
days, codes = [f.stem for f in F], sorted(set().union(*[pd.read_pickle(f).index for f in F]))
A = np.zeros((len(F), len(codes), 5), np.int32)
for i, f in enumerate(F):
    d = pd.read_pickle(f).reindex(codes)
    for q, c in enumerate(("f5", "i5", "f1", "i1", "own")):
        if c in d:
            A[i, :, q] = np.where(np.isfinite(d[c].values), d[c].values, -2 ** 31 + 1)
np.savez(R / "flow.npz", A=A, days=np.array(days), codes=np.array([str(c) for c in codes]))
log("묶음", A.shape)
(R / "pub.pem").write_text(PUB)
sh = lambda c: subprocess.run(c, shell=True, check=True, cwd=R)
sh("xz -T0 -6 flow.npz && openssl rand -hex 32 > k && openssl enc -aes-256-ctr -pbkdf2 -pass file:k -in flow.npz.xz -out flow.bin")
sh("openssl pkeyutl -encrypt -pubin -inkey pub.pem -in k -out flow.key.enc -pkeyopt rsa_padding_mode:oaep")
sh("split -b 45m -d flow.bin flow.enc. && rm -f k flow.bin flow.npz.xz pub.pem && ls -la")
json.dump({"ok": True, "days": len(days), "codes": len(codes)}, open(R / "flow.json", "w"))
log("끝")
