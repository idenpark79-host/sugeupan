# Wake 실시간 시세 중계 (본인 전용)

한국투자증권 Open API 키를 숨겨 두고, 비밀번호를 아는 사람(본인)에게만 현재가를 전달하는 작은 서버입니다.
Vercel에 이 `realtime` 폴더만 올리면 됩니다.

환경변수(Vercel → Settings → Environment Variables)
- `KIS_APP_KEY`, `KIS_APP_SECRET` : 한국투자증권 KIS Developers에서 발급받은 앱키·시크릿
- `WAKE_PASS` : 사이트 '실시간 설정'에 입력할 비밀번호(아무 문자열)
- `ALLOW_ORIGIN` : `https://idenpark79-host.github.io`

주소: `https://<프로젝트 이름>.vercel.app/api/quote`

## 주문 도우미 (모의투자 전용) — `api/trade`

사이트의 '주문 도우미' 화면에서 본인이 고른 주문만 한국투자증권 **모의투자** 계좌로 보냅니다.
이 서버가 스스로 주문을 내는 일은 없고, 실전 계좌로 주문하는 기능은 들어 있지 않습니다.

추가 환경변수
- `KIS_MOCK_APP_KEY`, `KIS_MOCK_APP_SECRET` : KIS Developers에서 **모의투자용**으로 발급받은 앱키·시크릿 (실전용과 다름)
- `KIS_MOCK_ACCOUNT` : 모의투자 계좌번호, `12345678-01` 형식
- (선택) `TRADE_MAX_ORDER` 한 번 최대 금액(기본 1,000,000) · `TRADE_MAX_DAY` 하루 매수 합계(기본 3,000,000) · `TRADE_MAX_POS` 최대 보유 종목 수(기본 5)

서버가 지키는 규칙
- `WAKE_PASS`를 아는 사람만, 평일 08:30~15:20에만, 확인 문구가 있는 요청만 주문
- 매수는 그날 사이트 추천 종목만, 전날 종가 +3%까지의 지정가로, 위 한도 안에서
- 매도는 보유 수량까지만, 시장가 (매도 신호는 사이트의 `data/exits.json` — 추천 기법의 매도 규칙과 동일)
