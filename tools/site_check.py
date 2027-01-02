"""올라간 사이트를 실제 브라우저로 열어 본다: 화면마다 스크립트 오류·가로 넘침·제목을 확인하고 몇 장을 찍어 research/에 남긴다.
사용(연구 실행): script=tools/site_check.py [주소]"""
import asyncio, base64, json, subprocess, sys
from pathlib import Path
try:
    from playwright.async_api import async_playwright
except ImportError:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "playwright"], check=True)
    from playwright.async_api import async_playwright
URL = sys.argv[1] if len(sys.argv) > 1 else "https://idenpark79-host.github.io/sugeupan/"
PAGES = ["home", "ai", "hist", "watch", "flows", "sector", "map", "rank", "screen", "cmp", "edu", "pf", "trade", "set", "stock-005930", "stock-000660", "stock-196170", "stock-080720", "sector-반도체"]
SHOT = {"home", "ai", "hist", "flows", "map", "stock-005930", "stock-080720"}
R = Path("research"); R.mkdir(exist_ok=True)


async def main():
    out, shots = {}, {}
    async with async_playwright() as p:
        b = await p.chromium.launch(channel="chrome")
        for w, th in ((390, "light"), (1280, "light")):
            c = await b.new_context(viewport={"width": w, "height": 844 if w < 600 else 900}, color_scheme=th, device_scale_factor=1.5 if w < 600 else 1)
            for h in PAGES:
                pg = await c.new_page()
                E, F = [], []
                pg.on("pageerror", lambda e: E.append(str(e)[:200]))
                pg.on("console", lambda m: E.append("console " + m.text[:160]) if m.type == "error" else None)
                pg.on("requestfailed", lambda r: F.append(r.url[:140]))
                await pg.goto(f"{URL}#{h}")
                await pg.wait_for_timeout(3500)
                t = await pg.evaluate("[document.documentElement.scrollWidth - innerWidth, (document.querySelector('h1') || {}).textContent || '', (document.querySelector('#view') || document.body).innerText.length, (document.querySelector('#asof') || {}).textContent || '']")
                x = {"over": t[0], "h1": t[1][:60], "len": t[2], "asof": t[3], "err": E[:4], "fail": F[:4]}
                if w < 600:
                    x["text"] = (await pg.evaluate("(document.querySelector('#view') || document.body).innerText"))[:1500]
                if h in SHOT:
                    shots[h if w < 600 else h + "@pc"] = base64.b64encode(await pg.screenshot(type="jpeg", quality=62, full_page=True)).decode()
                out[f"{h}@{w}"] = x
                print(h, w, {k: v for k, v in x.items() if k != "text"}, flush=True)
                await pg.close()
            await c.close()
        await b.close()
    (R / "site_check.json").write_text(json.dumps(out, ensure_ascii=False, indent=0))
    (R / "site_shots.json").write_text(json.dumps(shots))


asyncio.run(main())
