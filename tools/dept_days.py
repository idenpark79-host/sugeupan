"""연구: 신호가 뜬 날마다 코스닥 관리종목·투자주의환기종목이 무엇이었는지(거래소 전종목 시세의 소속부). 결과는 암호화해 내보낸다."""
import json, re, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(ROOT)]
import universe
universe.krx()
from pykrx.website.krx.market.core import 전종목시세
R = Path("research"); R.mkdir(exist_ok=True)
D = [x for x in (ROOT / "tools" / "dept_days.txt").read_text().split() if x]
PUB = re.search(r'PUB = """(.*?)"""', (ROOT / "tools" / "export_panel.py").read_text(), re.S).group(1)
t0 = time.time()


def one(d):
    for k in range(4):
        try:
            x = 전종목시세().fetch(d, "KSQ")
            s = x["SECT_TP_NM"].astype(str)
            f = lambda w: sorted(x["ISU_SRT_CD"][s.str.contains(w)].astype(str))
            return d, {"n": len(x), "m": f("관리"), "h": f("환기")}
        except Exception as e:
            err = str(e)[:80]
            time.sleep(2 * (k + 1))
    return d, {"err": err}


print(D[-1], {k: (v if isinstance(v, (int, str)) else len(v)) for k, v in one(D[-1])[1].items()}, round(time.time() - t0, 1), flush=True)
out = {}
with ThreadPoolExecutor(4) as ex:
    for i, (d, v) in enumerate(ex.map(one, D)):
        out[d] = v
        if i % 200 == 0:
            print(i, d, round(time.time() - t0), {k: (x if isinstance(x, (int, str)) else len(x)) for k, x in v.items()}, flush=True)
(R / "dept.json").write_text(json.dumps(out)); (R / "pub.pem").write_text(PUB)
sh = lambda c: subprocess.run(c, shell=True, check=True, cwd=R)
sh("xz -6 dept.json && openssl rand -hex 32 > k && openssl enc -aes-256-ctr -pbkdf2 -pass file:k -in dept.json.xz -out dept.enc")
sh("openssl pkeyutl -encrypt -pubin -inkey pub.pem -in k -out dept.key.enc -pkeyopt rsa_padding_mode:oaep && rm -f k dept.json.xz pub.pem && ls -la")
json.dump({"ok": True, "days": len(out), "err": sum("err" in v for v in out.values())}, open(R / "dept_ok.json", "w"))
print("끝", round(time.time() - t0))
