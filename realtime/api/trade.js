// Wake 주문 도우미 (Vercel 서버리스 함수) — 한국투자증권 '모의투자' 계좌 전용, 본인 전용
// · 주문은 사이트에서 본인이 종목마다 승인한 것만 보낸다(이 서버가 스스로 주문을 내는 일은 없음).
// · 실전 계좌 주문 기능은 들어 있지 않다. 모의투자 도메인(openapivts)만 호출한다.
// · 키·계좌번호는 Vercel 환경변수에만 둔다(사이트·GitHub에 넣지 않음).
//
// 환경변수
//   KIS_MOCK_APP_KEY, KIS_MOCK_APP_SECRET : KIS Developers에서 '모의투자'용으로 발급받은 앱키·시크릿
//   KIS_MOCK_ACCOUNT                      : 모의투자 계좌번호 "12345678-01" 형식
//   WAKE_PASS, ALLOW_ORIGIN               : 실시간 시세 중계와 같은 값
//   TRADE_MAX_ORDER (기본 1,000,000원)     : 한 번 주문 최대 금액
//   TRADE_MAX_DAY   (기본 3,000,000원)     : 하루 매수 주문 합계 최대 금액
//   TRADE_MAX_POS   (기본 5)               : 동시에 들고 있을 최대 종목 수
//   TRADE_MAX_ETF   (기본 3,000,000원)     : 하루 지수 ETF(KODEX 200) 매수 최대 금액
//   TRADE_MAX_CASH  (기본 20,000,000원)    : 하루 CD금리 ETF(남는 현금 보관) 매수 최대 금액
const VTS = "https://openapivts.koreainvestment.com:29443";
const SITE = process.env.SITE_URL || "https://idenpark79-host.github.io/sugeupan";
const KEY = () => process.env.KIS_MOCK_APP_KEY, SECRET = () => process.env.KIS_MOCK_APP_SECRET;
const LIM = () => ({
  order: Number(process.env.TRADE_MAX_ORDER || 1000000),
  day: Number(process.env.TRADE_MAX_DAY || 3000000),
  pos: Number(process.env.TRADE_MAX_POS || 5),
  etf: Number(process.env.TRADE_MAX_ETF || 3000000),
  cash: Number(process.env.TRADE_MAX_CASH || 20000000),
});
let TOKEN = null, EXP = 0, PENDING = null;
const sleep = ms => new Promise(r => setTimeout(r, ms));

function acct() {
  const m = String(process.env.KIS_MOCK_ACCOUNT || "").replace(/\s/g, "").match(/^(\d{8})-?(\d{2})$/);
  if (!m) throw new Error("KIS_MOCK_ACCOUNT(모의투자 계좌번호, 12345678-01 형식)가 설정되지 않았습니다");
  return { CANO: m[1], ACNT_PRDT_CD: m[2] };
}

async function token() {
  if (TOKEN && Date.now() < EXP - 10 * 60 * 1000) return TOKEN;      // 접근토큰 24시간 — 재사용(1분에 1번만 발급 가능)
  if (PENDING) return PENDING;
  PENDING = (async () => {
    if (!KEY() || !SECRET()) throw new Error("KIS_MOCK_APP_KEY / KIS_MOCK_APP_SECRET가 설정되지 않았습니다");
    const r = await fetch(`${VTS}/oauth2/tokenP`, {
      method: "POST", headers: { "content-type": "application/json; charset=utf-8" },
      body: JSON.stringify({ grant_type: "client_credentials", appkey: KEY(), appsecret: SECRET() }),
    });
    const j = await r.json();
    if (!j.access_token) throw new Error(j.error_description || j.msg1 || "모의투자 토큰 발급 실패");
    TOKEN = j.access_token; EXP = Date.now() + (Number(j.expires_in) || 86400) * 1000;
    return TOKEN;
  })();
  try { return await PENDING; } finally { PENDING = null; }
}

async function kis(path, trId, { query, body } = {}) {
  const t = await token();
  const h = { "content-type": "application/json; charset=utf-8", authorization: `Bearer ${t}`, appkey: KEY(), appsecret: SECRET(), tr_id: trId, custtype: "P" };
  const url = `${VTS}${path}${query ? "?" + new URLSearchParams(query) : ""}`;
  const r = await fetch(url, body ? { method: "POST", headers: h, body: JSON.stringify(body) } : { headers: h });
  const j = await r.json();
  await sleep(550);                                                  // 모의투자 초당 호출 한도 보호
  if (j.rt_cd !== "0") throw new Error(`${j.msg1 || "요청 실패"} (${j.msg_cd || r.status})`);
  return j;
}

async function balance() {
  const a = acct();
  const j = await kis("/uapi/domestic-stock/v1/trading/inquire-balance", "VTTC8434R", { query: {
    ...a, AFHR_FLPR_YN: "N", OFL_YN: "", INQR_DVSN: "02", UNPR_DVSN: "01", FUND_STTL_ICLD_YN: "N",
    FNCG_AMT_AUTO_RDPT_YN: "N", PRCS_DVSN: "00", CTX_AREA_FK100: "", CTX_AREA_NK100: "" } });
  const hold = (j.output1 || []).filter(x => Number(x.hldg_qty) > 0).map(x => ({
    code: x.pdno, name: x.prdt_name, qty: Number(x.hldg_qty), sellable: Number(x.ord_psbl_qty ?? x.hldg_qty),
    avg: Number(x.pchs_avg_pric), price: Number(x.prpr), value: Number(x.evlu_amt), pl: Number(x.evlu_pfls_amt), plPct: Number(x.evlu_pfls_rt) }));
  const o2 = (j.output2 || [])[0] || {};
  return { hold, cash: Number(o2.dnca_tot_amt || 0), d2: Number(o2.prvs_rcdl_excc_amt || 0), total: Number(o2.tot_evlu_amt || 0), net: Number(o2.nass_amt || 0) };
}

const kstNow = () => new Date(Date.now() + 9 * 3600 * 1000);
const ymd = d => d.toISOString().slice(0, 10).replace(/-/g, "");
function marketOpen() {                                              // 평일 08:30~15:20 (장전 동시호가 포함)
  const d = kstNow(), w = d.getUTCDay(), m = d.getUTCHours() * 60 + d.getUTCMinutes();
  return w >= 1 && w <= 5 && m >= 8 * 60 + 30 && m <= 15 * 60 + 20;
}

async function todayOrders() {
  const a = acct(), d = ymd(kstNow());
  const j = await kis("/uapi/domestic-stock/v1/trading/inquire-daily-ccld", "VTTC0081R", { query: {
    ...a, INQR_STRT_DT: d, INQR_END_DT: d, SLL_BUY_DVSN_CD: "00", PDNO: "", CCLD_DVSN: "00", INQR_DVSN: "00",
    INQR_DVSN_3: "00", ORD_GNO_BRNO: "", ODNO: "", INQR_DVSN_1: "", CTX_AREA_FK100: "", CTX_AREA_NK100: "", EXCG_ID_DVSN_CD: "KRX" } });
  return (j.output1 || []).map(x => ({
    no: x.odno, time: x.ord_tmd, code: x.pdno, name: x.prdt_name, side: x.sll_buy_dvsn_cd === "02" ? "buy" : "sell",
    qty: Number(x.ord_qty), price: Number(x.ord_unpr), filled: Number(x.tot_ccld_qty), avg: Number(x.avg_prvs) }));
}

function tickDown(p) {                                               // 유가증권·코스닥 공통 호가 단위
  const t = p < 2000 ? 1 : p < 5000 ? 5 : p < 20000 ? 10 : p < 50000 ? 50 : p < 200000 ? 100 : p < 500000 ? 500 : 1000;
  return Math.floor(p / t) * t;
}

async function siteJSON(name) {
  const r = await fetch(`${SITE}/data/${name}?t=${Date.now()}`, { cache: "no-store" });
  if (!r.ok) throw new Error(`사이트 데이터(${name})를 읽지 못했습니다`);
  return r.json();
}

// 오늘 낼 주문 계획 (20년 재연으로 고른 규칙)
// ① 보유 종목 중 매도 규칙이 발동한 것 → 전량 시장가 매도
// ② 오늘 추천 중 안 가진 종목 → 종목마다 정한 비중(순자산 5% 이내, 손절 거리 기준 위험 0.6%)으로 전날 종가 +1% 지정가 매수
// ③ 지수 ETF: 사이트가 '담을 때'로 표시하면 남는 현금으로 KODEX 200 매수, 아니면 보유분 전량 매도
// ④ 그래도 남는 현금은 CD금리 ETF에 보관, 매수 대금이 모자라면 CD금리 ETF를 먼저 팔아 마련
async function plan() {
  const [bal, rec, ex] = await Promise.all([balance(), siteJSON("rec.json"), siteJSON("exits.json").catch(() => ({ by: {} }))]);
  const L = LIM(), held = new Map(bal.hold.map(h => [h.code, h]));
  const sells = bal.hold.filter(h => ex.by?.[h.code]?.reason).map(h => ({
    side: "sell", code: h.code, name: h.name, qty: h.sellable, type: "market", price: 0,
    reason: `${ex.by[h.code].reason} (${ex.by[h.code].since})`, amount: h.qty * h.price }));
  const picks = (rec.sx?.picks || []).filter(p => !held.has(p.code));
  const etfCode = rec.sx?.etf?.code || "069500", cashCode = rec.sx?.cash_etf?.code || "357870";
  const notStock = c => c === etfCode || c === cashCode;
  for (let i = sells.length - 1; i >= 0; i--) if (notStock(sells[i].code)) sells.splice(i, 1);   // ETF는 아래에서 따로
  const stockHold = bal.hold.filter(h => !notStock(h.code)).length;
  const slots = Math.max(0, L.pos - (stockHold - sells.length));
  const net = bal.net || bal.total || bal.cash;
  const per = Math.min(L.order, Math.floor(net * 0.05));
  const buys = [];
  for (const p of picks.slice(0, slots)) {
    const px = tickDown(p.close * 1.01);                             // 전날 종가 +1%까지만 (크게 뜬 갭은 추격하지 않음)
    const qty = Math.floor(Math.min(per, net * (p.w || 7) / 100) / px);
    if (qty < 1) continue;
    buys.push({ side: "buy", code: p.code, name: p.name, qty, type: "limit", price: px, amount: qty * px,
      reason: `${(rec.sx.book?.[p.setup]?.name) || p.setup} · 손절 ${p.stop?.toLocaleString?.() ?? p.stop}원`, stop: p.stop, setup: p.setup });
  }
  const E = rec.sx?.etf, eh = held.get(etfCode), Cd = rec.sx?.cash_etf, ch = held.get(cashCode);
  const cdVal = ch ? ch.qty * ch.price : 0;
  let free = (bal.cash || 0) + sells.reduce((s, x) => s + (x.amount || 0), 0) * 0.99 - buys.reduce((s, b) => s + b.amount, 0) * 1.01;
  if (E?.on && E.close > 0) {
    const room = Math.min(L.etf, Math.max(0, free + cdVal));
    const px = tickDown(E.close * 1.01), qty = Math.floor(room / px);
    if (qty > 0) { buys.push({ side: "buy", code: E.code, name: E.name, qty, type: "limit", price: px, amount: qty * px, etf: true,
      reason: `상승장 확인 (코스피 60일 ${E.r60 > 0 ? "+" : ""}${E.r60}%, 20일선 위 종목 ${E.breadth}%)` }); free -= qty * px; }
  } else if (eh && eh.sellable > 0) {
    sells.push({ side: "sell", code: eh.code, name: eh.name, qty: eh.sellable, type: "market", price: 0, etf: true,
      reason: "상승장 조건이 풀려 지수 ETF 정리", amount: eh.qty * eh.price });
    free += eh.qty * eh.price * 0.99;
  }
  if (Cd?.close > 0) {
    const buffer = net * 0.01, cpx = tickDown(Cd.close * 1.002);
    if (free < 0 && ch && ch.sellable > 0) {                         // 매수 대금 마련: CD금리 ETF를 먼저 판다
      const q = Math.min(ch.sellable, Math.ceil(-free / Math.max(1, ch.price)));
      sells.unshift({ side: "sell", code: ch.code, name: ch.name, qty: q, type: "market", price: 0, etf: true, reason: "매수 대금 마련", amount: q * ch.price });
    } else if (free - buffer > cpx) {
      const q = Math.floor(Math.min(L.cash, free - buffer) / cpx);
      if (q > 0) buys.push({ side: "buy", code: Cd.code, name: Cd.name, qty: q, type: "limit", price: cpx, amount: q * cpx, etf: true, reason: "남는 현금 보관 (CD 금리)" });
    }
  }
  return { asof: rec.asof, exitsAsof: ex.asof, sells, buys, balance: bal, limits: L, open: marketOpen(), per, etf: E || null, cash_etf: Cd || null };
}

async function place(list, confirm) {
  if (confirm !== "모의투자 주문") throw new Error("확인 문구가 없습니다");
  if (!marketOpen()) throw new Error("주문은 평일 08:30~15:20에만 보낼 수 있습니다");
  const a = acct(), L = LIM();
  const [bal, rec, done] = await Promise.all([balance(), siteJSON("rec.json"), todayOrders()]);
  const held = new Map(bal.hold.map(h => [h.code, h]));
  const pickSet = new Set((rec.sx?.picks || []).map(p => p.code));
  const E = rec.sx?.etf, Cd = rec.sx?.cash_etf;
  let dayEtf = 0, dayCash = 0;
  let dayBuy = done.filter(o => o.side === "buy").reduce((s, o) => s + o.qty * o.price, 0);
  const out = [];
  for (const o of (list || []).slice(0, 12)) {
    const code = String(o.code || ""), qty = Math.floor(Number(o.qty)), price = Math.floor(Number(o.price) || 0);
    try {
      if (!/^[0-9A-Z]{6}$/.test(code) || !(qty > 0)) throw new Error("종목코드·수량이 올바르지 않습니다");
      if (o.side === "sell") {
        const h = held.get(code);
        if (!h || qty > h.sellable) throw new Error("보유 수량보다 많이 팔 수 없습니다");
      } else if (o.side === "buy" && Cd && code === Cd.code) {
        if (!(price > 0)) throw new Error("매수는 지정가만 가능합니다");
        if (dayCash + qty * price > L.cash) throw new Error(`CD금리 ETF 하루 한도 ${L.cash.toLocaleString()}원 초과`);
        dayCash += qty * price;
      } else if (o.side === "buy" && E?.on && code === E.code) {
        if (!(price > 0)) throw new Error("매수는 지정가만 가능합니다");
        if (dayEtf + qty * price > L.etf) throw new Error(`지수 ETF 하루 한도 ${L.etf.toLocaleString()}원 초과`);
        dayEtf += qty * price;
      } else if (o.side === "buy") {
        if (!pickSet.has(code)) throw new Error("오늘 추천 종목만 살 수 있습니다");
        if (!(price > 0)) throw new Error("매수는 지정가만 가능합니다");
        const amt = qty * price;
        if (amt > L.order) throw new Error(`한 번 주문 한도 ${L.order.toLocaleString()}원 초과`);
        if (dayBuy + amt > L.day) throw new Error(`하루 매수 한도 ${L.day.toLocaleString()}원 초과`);
        if (!held.has(code) && [...held.keys()].filter(c => c !== (E?.code || "069500") && c !== (Cd?.code || "357870")).length >= L.pos) throw new Error(`최대 보유 종목 수 ${L.pos}개 초과`);
      } else throw new Error("매수·매도 구분이 없습니다");
      const sell = o.side === "sell";
      const body = { ...a, PDNO: code, ORD_DVSN: sell ? "01" : "00", ORD_QTY: String(qty), ORD_UNPR: sell ? "0" : String(price),
        EXCG_ID_DVSN_CD: "KRX", SLL_TYPE: sell ? "01" : "", CNDT_PRIC: "" };
      const j = await kis("/uapi/domestic-stock/v1/trading/order-cash", sell ? "VTTC0011U" : "VTTC0012U", { body });
      if (!sell && !(E?.on && code === E.code) && !(Cd && code === Cd.code)) { dayBuy += qty * price; held.set(code, { code, sellable: 0 }); }
      out.push({ code, side: o.side, qty, price, ok: true, no: j.output?.ODNO, time: j.output?.ORD_TMD, msg: j.msg1 });
    } catch (e) {
      out.push({ code, side: o.side, qty, price, ok: false, msg: String(e.message || e) });
    }
  }
  return { results: out };
}

export default async function handler(req, res) {
  const allow = process.env.ALLOW_ORIGIN || "https://idenpark79-host.github.io";
  res.setHeader("Access-Control-Allow-Origin", allow);
  res.setHeader("Access-Control-Allow-Headers", "x-wake-key, content-type");
  res.setHeader("Access-Control-Allow-Methods", "GET, POST, OPTIONS");
  res.setHeader("Vary", "Origin");
  res.setHeader("Cache-Control", "no-store");
  if (req.method === "OPTIONS") return res.status(204).end();
  if (!process.env.WAKE_PASS || req.headers["x-wake-key"] !== process.env.WAKE_PASS) return res.status(401).json({ error: "비밀번호가 맞지 않습니다" });
  try {
    const act = String(req.query.action || "plan");
    if (req.method === "GET" && act === "plan") return res.status(200).json({ mode: "모의투자", ...(await plan()) });
    if (req.method === "GET" && act === "orders") return res.status(200).json({ orders: await todayOrders() });
    if (req.method === "POST" && act === "order") {
      const b = typeof req.body === "string" ? JSON.parse(req.body || "{}") : (req.body || {});
      return res.status(200).json(await place(b.orders, b.confirm));
    }
    return res.status(400).json({ error: "알 수 없는 요청" });
  } catch (e) {
    return res.status(502).json({ error: String(e.message || e) });
  }
}
