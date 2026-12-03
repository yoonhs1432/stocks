"""리밸런싱 도우미 — 바구니를 동일 비중으로 맞추려면 무엇을 얼마나 사고팔지.

2026-10-20 검증(`research/zm_study.md`):
  - 동일 비중 리밸런싱은 **분기마다**가 세후로 가장 나았다(매주는 비용·양도세만 늘었다).
  - 현금 비중은 공짜 점심이 아니다 — 10%p 마다 연수익 −1.3~1.9%p, 최대 낙폭 −5~7%p.
    그래서 고를 때 보라고 **현금 비중별 과거 성과**를 바구니마다 다시 계산해 보여 준다.
  - 기본 바구니는 여러 종목 레버리지 ETF 의 상관 묶음 대표(아래 DEFAULT_BASKET). 설정에서 바꿀 수 있다.

계좌 밖으로 돈이 나가지 않는다. 주문은 내지 않고 **무엇을 얼마나**만 계산한다.
"""

from __future__ import annotations

import math
import threading
import time
from datetime import date, datetime, timedelta, timezone

import numpy as np
from zoneinfo import ZoneInfo

import insight
import market
import store

KST = timezone(timedelta(hours=9))

# 기본 바구니 (2026-10-21, research/lev_multi.py · lev23_basket.py):
# 토스에서 살 수 있는 미국 레버리지 롱 ETF 중 **단일 종목 ETF 를 뺀** 여러 종목 ETF(+원자재·코인)를 주간 상관으로
# 묶고 묶음마다 대표 하나. 배수는 **기초자산이 감당하는 만큼** — 수익이 최대가 되는 배수 ≈ (수익−이자)/분산이
# S&P 만 3배 근처라 S&P 는 3배(UPRO), 나머지는 2배가 있으면 2배(DDM·UBT·BIB). 중국·리츠는 2배(XPP·URE)가
# 하루 거래 $0.1~0.2M 뿐이라 3배(YINN·DRN) 유지. 한국은 사용자 지정 KORU, MSOX 는 사용자 동의로 제외.
# 2016~ 분기·세후: 현금 0% 연 +18.5%·최대 낙폭 55% (이전 13개 +16.6%·63%).
# 앱은 이 목록을 응답(defaultBasket)으로 받아 '기본' 단추에 쓴다 — 바꿔도 앱을 다시 빌드할 필요 없다.
DEFAULT_BASKET = ["UPRO", "UGL", "DDM", "KORU", "BITX", "UBT", "ERX", "BIB", "NAIL", "YINN",
                  "DRN", "QPUX", "BRZU"]

# 자산군 — 앱의 비중 막대·바구니 섹션 색. 없으면 '기타'
GROUP = {
    "UPRO": "us", "SSO": "us", "DDM": "us", "UDOW": "us", "TQQQ": "us", "SOXL": "us", "SPYU": "us", "FNGU": "us",
    "HIBL": "us", "TARK": "us",
    "KORU": "intl", "YINN": "intl", "BRZU": "intl", "000660": "intl", "005930": "intl", "473460": "intl",
    "BIB": "sector", "LABU": "sector", "NAIL": "sector", "DRN": "sector", "QPUX": "sector", "DPST": "sector",
    "DFEN": "sector", "URAA": "sector", "BNKU": "sector",
    "UGL": "real", "BITX": "real", "BITU": "real", "ERX": "real", "GDXU": "real", "WTIU": "real", "NRGU": "real",
    "UBT": "bond", "TMF": "bond",
}

# 종목 경고 — 바구니 카드에 붙는다
NOTE = {
    "KORU": "기초자산 대비 배수가 과하다(적정 ≈1.1배)", "NAIL": "기초자산 대비 배수가 과하다(적정 ≈0.6배)",
    "YINN": "기초자산 대비 배수가 과하다(적정 ≈0.8배)", "DRN": "배수 과함 · 거래 얇음 — 지정가로",
    "UBT": "거래 얇음 — 지정가로", "BIB": "거래 얇음 — 지정가로", "QPUX": "거래 얇음 — 지정가로",
    "BRZU": "거래 얇음 — 지정가로", "BITX": "변동성 큼(적정 ≈1.5배)",
}

# 종목 설명 — 앱의 주문 목록·설정에 그대로 보인다(서버만 고치면 된다)
DESC = {
    "UPRO": "S&P500 3배 · 미국 대형주 500개 (ProShares UltraPro S&P500)",
    "SSO": "S&P500 2배 (ProShares Ultra S&P500)",
    "UGL": "금 가격 2배 · 주식과 따로 움직이는 편 (ProShares Ultra Gold)",
    "DDM": "다우존스30 2배 · 미국 우량 대형주 30개 (ProShares Ultra Dow30)",
    "UDOW": "다우존스30 3배 (ProShares UltraPro Dow30)",
    "KORU": "MSCI 한국 3배 · 삼성전자·SK하이닉스 비중이 크다 (Direxion)",
    "BITX": "비트코인 2배 · 선물로 추종 (Volatility Shares 2x Bitcoin)",
    "BITU": "비트코인 2배 (ProShares Ultra Bitcoin)",
    "UBT": "미국 20년+ 장기국채 2배 · 금리가 내리면 오른다, 주식 급락 때 완충(2022 처럼 같이 빠질 때도 있다)",
    "TMF": "미국 20년+ 장기국채 3배 (Direxion)",
    "ERX": "미국 에너지 업종 2배 · 엑슨모빌·셰브론 등 (Direxion)",
    "BIB": "나스닥 바이오 2배 · 대형 바이오 중심 (ProShares Ultra Nasdaq Biotechnology)",
    "LABU": "S&P 바이오 3배 · 중소형 바이오 균등 비중 (Direxion)",
    "NAIL": "미국 주택건설·건자재 3배 · 금리에 민감 (Direxion)",
    "YINN": "중국 대형주 50 3배 · 홍콩 상장 (Direxion FTSE China)",
    "DRN": "미국 리츠(부동산) 3배 · 금리에 민감 (Direxion)",
    "QPUX": "양자컴퓨팅 기업 지수 2배 · 아이온큐·리게티 등 (Defiance)",
    "BRZU": "브라질 대형주 2배 · 페트로브라스·발레 등 (Direxion MSCI Brazil)",
    "TQQQ": "나스닥100 3배 (ProShares UltraPro QQQ)",
    "SOXL": "미국 반도체 3배 (Direxion)",
    "DPST": "미국 지역은행 3배 (Direxion)",
    "DFEN": "미국 항공·방산 3배 (Direxion)",
    "GDXU": "금광주 3배 (MicroSectors ETN)",
    "WTIU": "미국 에너지 3배 (MicroSectors ETN) · 거래가 매우 적다",
    "BNKU": "미국 대형은행 3배 (MicroSectors ETN) · 거래가 매우 적다",
}
# fractional — 미국 종목을 소수점(0.01주)으로 주문할지. 기본은 정수 주: 소수점 주문이 안 되는 종목도 있고
# 정수로 맞추는 쪽이 따라 하기 쉽다. 소수점 수량은 어느 쪽이든 같이 내려 준다.
# sellOutside — 바구니 밖 보유도 총액에 넣고 '전량 매도'로 정리할지. 기본은 그대로 둔다(계산에서 뺀다).
# 주기 기본 = 매월 — 간격 1~6개월 비교(research/rebal_interval.py)에서 짧을수록 평균이 조금 높고,
# 분기는 맞추는 달(위상) 운에 크게 흔들렸다(3·6·9·12월만 유독 좋았다).
DEFAULTS = {"basket": DEFAULT_BASKET, "cashPct": 20, "period": "monthly", "lastDone": None, "fractional": False,
            "sellOutside": False}
PERIODS = ("monthly", "quarterly", "yearly")

COST = 0.002              # 매매 금액 대비 비용(수수료·환전·거래세 대략)
MIN_TRADE = 200_000       # 이보다 작은 차이는 건너뛴다
TAX, EXEMPT = 0.22, 2_500_000
CASH_RATE = 0.025
SIM_START = "2016-01-04"
SIM_MIN_BARS = 120
CASH_LEVELS = (0, 10, 20, 30, 40, 50)


# ── 설정 ──

def settings() -> dict:
    cur = store.settings().get("rebalance") or {}
    out = {**DEFAULTS, **cur}
    if out["period"] not in PERIODS:
        out["period"] = "monthly"
    out["cashPct"] = int(max(0, min(80, out.get("cashPct", 20))))
    return out


def save(patch: dict) -> dict:
    cur = settings()
    for k in ("basket", "cashPct", "period", "lastDone", "fractional", "sellOutside"):
        if k in patch:
            cur[k] = patch[k]
    store.put("rebalance", cur)
    kick_table()
    return settings()


# ── 기간 ──

def _period_end(d: date, period: str) -> date:
    """d 가 속한 기간의 마지막 날."""
    if period == "monthly":
        m = d.month
    elif period == "quarterly":
        m = ((d.month - 1) // 3 + 1) * 3
    else:
        m = 12
    nxt = date(d.year + (m // 12), m % 12 + 1, 1)
    return nxt - timedelta(days=1)


def status(s: dict, today: date | None = None) -> dict:
    """지금 맞출 때인가 — 기간이 바뀐 뒤 **첫 미국장 거래일**부터 '맞출 때'.

    백테스트 규칙(기간 말 종가로 판단 → 다음 거래일에 매매)과 같은 날. 말일이 주말·휴장이면 기계적으로
    말일을 대지 않고, 실제로 주문할 수 있는 날(한국 시각으로 그날 밤 미국장)을 알려 준다.
    nextDay = 다음에 맞출 날(이번 기간을 아직 안 맞췄고 거래일 전이면 이번 기간의 그날).
    """
    today = today or datetime.now(KST).date()
    p = s["period"]
    if p == "monthly":
        start = date(today.year, today.month, 1)
    elif p == "quarterly":
        start = date(today.year, (today.month - 1) // 3 * 3 + 1, 1)
    else:
        start = date(today.year, 1, 1)
    prev_end = start - timedelta(days=1)
    this_day = market.first_us_trading_day(start)
    next_day = market.first_us_trading_day(_period_end(today, p) + timedelta(days=1))
    done = date.fromisoformat(s["lastDone"]) if s.get("lastDone") else None
    # '다 맞췄어요'를 깜빡해도 — 바구니 종목을 사고판 날(한국 날짜)을 맞춘 날로 친다(2026-12-03 사용자 요청)
    traded = last_basket_fill(s.get("basket") or [])
    if traded and (done is None or traded > done):
        done = traded
    done_this = done is not None and done > prev_end
    due = not done_this and today >= this_day
    upcoming = this_day if (not done_this and today < this_day) else next_day
    return {"due": due, "periodEnd": prev_end.isoformat(), "nextEnd": upcoming.isoformat(),
            "nextDay": upcoming.isoformat(), "dueDay": this_day.isoformat(),
            "daysLeft": (upcoming - today).days, "lastDone": done.isoformat() if done else None}


def last_basket_fill(basket: list[str]) -> date | None:
    """바구니 종목의 마지막 체결일(한국 날짜). 체결 시각이 없으면 기록된 날짜."""
    best = None
    for tk, fills in store.trades().items():
        if tk not in basket:
            continue
        for f in fills:
            try:
                at = str(f.get("at") or "")
                if at:
                    dt = datetime.fromisoformat(at.replace("Z", "+00:00"))
                    d = dt.astimezone(KST).date() if dt.tzinfo else dt.date()
                else:
                    d = date.fromisoformat(str(f.get("date", ""))[:10])
            except ValueError:
                continue
            if best is None or d > best:
                best = d
    return best


# ── 해외 실현이익(올해) — 체결내역으로 평균단가를 따라가며 ──

def _realized_ytd(rate: float) -> float:
    """올해 해외 종목 매도로 실현한 이익(원화, 추정). 환율은 지금 값을 쓴다."""
    year = datetime.now(KST).year
    total = 0.0
    for tk, fills in store.trades().items():
        if store.is_krw(tk):
            continue
        qty = cost = 0.0
        for f in sorted(fills, key=lambda x: x.get("date", "")):
            q, p = float(f.get("qty") or 0), float(f.get("price") or 0)
            if f.get("type") == "buy":
                qty += q; cost += q * p
            elif qty > 0:
                avg = cost / qty
                q = min(q, qty)
                if str(f.get("date", "")).startswith(str(year)):
                    total += q * (p - avg) * rate
                qty -= q; cost -= q * avg
    return total


# ── 계획 ──

def _floor_qty(q: float, krw: bool) -> float:
    """국내는 정수 주, 미국은 소수점 매매가 되므로 0.01주까지 — 0 쪽으로 자른다."""
    if krw:
        return float(math.trunc(q))
    return math.trunc(q * 100) / 100


def plan(acc: dict, quote) -> dict:
    """acc: /api/account 결과. quote(symbols) → {sym: price(현지 통화)}."""
    s = settings()
    rate = acc.get("rate") or 1400.0
    held = {it["symbol"]: it for it in acc.get("items", [])}
    basket = [t for t in s["basket"] if t]
    missing = [t for t in basket if t not in held]
    q = quote(missing) if missing else {}

    def price_krw(t):
        if t in held and held[t].get("lastPrice"):
            p = held[t]["lastPrice"]
        else:
            p = q.get(t)
        if not p or p != p:
            return None
        return p * (1.0 if store.is_krw(t) else rate)

    priced = [t for t in basket if price_krw(t)]
    outside = [{"ticker": t, "name": it.get("name") or t, "evalKrw": it.get("evalKrw", 0.0),
                "pnlRate": it.get("pnlRate", 0.0)}
               for t, it in held.items() if t not in basket]
    cash = acc.get("cashKrw", 0.0)
    invested = sum(held[t].get("evalKrw", 0.0) for t in priced if t in held)
    outside_krw = sum(o["evalKrw"] for o in outside)
    sell_out = bool(s.get("sellOutside"))
    # 바구니 밖 보유는 기본으로 계산에서 뺀다(그대로 둔다). 정리하기로 했으면 총액에 넣고 전량 매도로 잡는다.
    total = cash + invested + (outside_krw if sell_out else 0.0)
    cash_w = s["cashPct"] / 100
    per = total * (1 - cash_w) / len(priced) if priced else 0.0

    frac = bool(s.get("fractional"))
    rows = []
    for t in priced:
        pk = price_krw(t)
        now = held[t].get("evalKrw", 0.0) if t in held else 0.0
        diff = per - now
        krw = store.is_krw(t)
        have = float((held.get(t) or {}).get("quantity") or 0.0)
        # 정수 주 — 목표에 **가장 가까운** 주식 수(내림이 아니라 반올림). 비싼 종목은 1주가 목표의 수십 % 라
        # 내림만 하면 계속 덜 사게 된다. 팔 때는 가진 수량을 넘지 않게.
        whole = float(round(abs(diff) / pk))
        if diff < 0:
            whole = min(whole, math.floor(have))
        part = _floor_qty(abs(diff) / pk, krw) if not krw else whole
        if diff < 0:
            part = min(part, have)
        use = part if (frac and not krw) else whole
        act = "none"
        if abs(diff) >= MIN_TRADE and use > 0:
            act = "buy" if diff > 0 else "sell"
        native = pk / (1.0 if krw else rate)
        rows.append({
            "ticker": t, "name": (held.get(t) or {}).get("name") or store.name_of(t) or t, "krw": krw,
            "valueKrw": now, "targetKrw": per, "diffKrw": diff,
            "devPct": (now / per - 1) * 100 if per else 0.0,
            "action": act, "qty": use if act != "none" else 0.0, "amountKrw": use * pk if act != "none" else 0.0,
            # 주문 수량 두 가지 — 정수 주와 소수점(미국만). 맞춘 뒤 목표와 얼마나 차이 나는지도
            "qtyWhole": whole, "qtyFrac": part, "priceKrw": pk,
            "price": native, "held": t in held,
            "pnlRate": (held.get(t) or {}).get("pnlRate", 0.0),     # 평가손익률(소수)
            # 아직 안 산 종목은 '새로 담기'일 뿐 이탈이 아니다 — 알림이 매번 울리지 않게
            "extreme": t in held and per > 0 and (now >= 2 * per or now <= 0.5 * per),
        })

    # 반올림으로 매수가 쓸 수 있는 현금을 넘으면, 가장 많이 올림된 종목부터 1주씩 줄인다
    def spare():
        sells_ = sum(r["amountKrw"] for r in rows if r["action"] == "sell")
        buys_ = sum(r["amountKrw"] for r in rows if r["action"] == "buy")
        return cash + sells_ * (1 - COST) - buys_ * (1 + COST)
    guard = 0
    while spare() < 0 and guard < 200:
        guard += 1
        cand = [r for r in rows if r["action"] == "buy" and r["qty"] >= 1]
        if not cand:
            break
        r = max(cand, key=lambda x: x["amountKrw"] - abs(x["diffKrw"]))   # 목표보다 가장 많이 넘친 것
        r["qty"] -= 1
        r["amountKrw"] = r["qty"] * r["priceKrw"]
        if r["qty"] <= 0:
            r["action"], r["qty"], r["amountKrw"] = "none", 0.0, 0.0
    if sell_out:
        for t, it in held.items():
            if t in basket:
                continue
            q = float(it.get("quantity") or 0.0)
            v = it.get("evalKrw", 0.0)
            if q <= 0 or v <= 0:
                continue
            krw = store.is_krw(t)
            rows.append({
                "ticker": t, "name": it.get("name") or t, "krw": krw, "valueKrw": v, "targetKrw": 0.0,
                "diffKrw": -v, "devPct": 100.0, "action": "sell", "qty": q, "amountKrw": v,
                "qtyWhole": q, "qtyFrac": q, "priceKrw": v / q, "price": it.get("lastPrice") or 0.0,
                "held": True, "extreme": False, "outside": True,
            })
    for r in rows:
        r.setdefault("outside", False)
        # 맞춘 뒤 목표와의 차이(+면 목표보다 많이 담김)
        sign = 1 if r["action"] == "buy" else -1 if r["action"] == "sell" else 0
        r["afterGapKrw"] = r["valueKrw"] + sign * r["amountKrw"] - r["targetKrw"]
    rows.sort(key=lambda r: -r["devPct"])

    sells = [r for r in rows if r["action"] == "sell"]
    buys = [r for r in rows if r["action"] == "buy"]
    sell_amt = sum(r["amountKrw"] for r in sells)
    buy_amt = sum(r["amountKrw"] for r in buys)

    # 양도세 — 이번 해외 매도의 이익(지금 평단·지금 환율, 추정)
    planned = 0.0
    for r in sells:
        it = held.get(r["ticker"])
        if it and not r["krw"] and it.get("avgPrice"):
            planned += r["qty"] * (r["price"] - it["avgPrice"]) * rate
    ytd = _realized_ytd(rate)
    tax_before = max(0.0, ytd - EXEMPT) * TAX
    tax_after = max(0.0, ytd + planned - EXEMPT) * TAX

    return {
        "settings": s, "status": status(s),
        "totalKrw": total, "cashKrw": cash, "cashPctNow": cash / total * 100 if total else 0.0,
        "cashPctTarget": s["cashPct"], "perTargetKrw": per,
        "rows": rows, "outside": outside,
        # 홈의 비중 막대 — 계좌 전체 기준(바구니 안·밖·현금)
        "accountTotalKrw": cash + sum(it.get("evalKrw", 0.0) for it in held.values()),
        "basketKrw": invested, "outsideKrw": outside_krw,
        "notes": {t: NOTE[t] for t in basket if t in NOTE},
        "groups": {t: GROUP.get(t, "etc") for t in set(basket) | set(held)},
        "sells": {"count": len(sells), "amountKrw": sell_amt},
        "buys": {"count": len(buys), "amountKrw": buy_amt},
        "costKrw": (sell_amt + buy_amt) * COST,
        "tax": {"realizedYtd": ytd, "afterSells": ytd + planned, "exempt": EXEMPT,
                "thisTrade": tax_after - tax_before, "yearTotal": tax_after},
        "alerts": [r["ticker"] for r in rows if r["extreme"]],
        "devHistory": _safe_dev_history(held, cash, rows, cash_w, sell_out, outside_krw),
        "table": table_for(s),
        "watchlist": store.tickers(),
        "defaultBasket": DEFAULT_BASKET,
        "desc": {t: DESC[t] for t in set(basket) | set(DEFAULT_BASKET) | set(store.tickers()) if DESC.get(t)},
    }


# ── 목표 대비 % 의 지난 흐름 — 홈 '목표 대비 추이' 그래프 ──

def _dev_history(held: dict, cash_now: float, rows: list[dict], cash_w: float, sell_out: bool,
                 outside_krw: float, days: int = 260) -> dict:
    """종목마다 날짜별 목표 대비 %((평가금액 ÷ 목표 금액 − 1) × 100) — 기준일과 상관없는 값.

    지금 보유 수량·현금에서 **체결내역·입금을 거꾸로 되돌려** 그날의 수량·현금을 만든다.
    그날 평가금액 = 수량 × 수정종가 × 환율, 목표 = (현금 + 바구니 평가금액) × (1 − 현금 비중) ÷ 종목 수.
    마지막 점은 지금 계산(rows 의 devPct)으로 맞춘다 — 홈의 '목표 대비' 카드와 같은 숫자.
    (배당·이자·환전 차이는 무시하므로 지난 값은 근사다.)
    """
    basket = [r["ticker"] for r in rows]
    if not basket:
        return {}
    fx = insight._fetch("KRW=X")
    px = {t: insight._fetch(t) for t in basket}
    cal = sorted(set().union(*[set(v) for v in px.values() if v]))[-days:]
    if not cal or not fx:
        return {}
    fx_days = sorted(fx)
    # 종목별 종가를 달력에 맞춰 직전 값으로 채운다
    pf = {}
    for t in basket:
        v, lastp, arr = px[t], None, []
        for d in cal:
            lastp = v.get(d, lastp)
            arr.append(lastp)
        pf[t] = arr

    def fx_at(d: int) -> float:
        import bisect
        i = bisect.bisect_right(fx_days, d) - 1
        return fx[fx_days[max(i, 0)]]

    def eday(iso: str) -> int:
        return (date.fromisoformat(iso[:10]) - date(1970, 1, 1)).days

    ny = ZoneInfo("America/New_York")

    def session_day(f: dict, krw: bool) -> int:
        """체결이 반영되는 거래일 — 미국 종목은 뉴욕 날짜. 한국 날짜로만 적으면 새벽 체결이 하루 밀린다."""
        at = str(f.get("at") or "")
        try:
            dt = datetime.fromisoformat(at.replace("Z", "+00:00"))
            if dt.tzinfo is not None:
                return (dt.astimezone(KST if krw else ny).date() - date(1970, 1, 1)).days
        except ValueError:
            pass
        d = date.fromisoformat(str(f.get("date", ""))[:10])
        if not krw:                       # 시각이 없으면 — 주말 날짜는 금요일 밤 미국장
            while d.weekday() >= 5:
                d -= timedelta(days=1)
        return (d - date(1970, 1, 1)).days

    # 체결·입금 — (날짜, 종목, 수량 변화, 현금 변화)
    events = []
    for tk, fills in store.trades().items():
        krw = store.is_krw(tk)
        for f in fills:
            try:
                d = session_day(f, krw)
            except ValueError:
                continue
            q, p = float(f.get("qty") or 0), float(f.get("price") or 0)
            amt = q * p * (1.0 if krw else fx_at(d))
            buy = f.get("type") == "buy"
            events.append((d, tk, q if buy else -q, -amt if buy else amt))
    for dp in store.deposits():
        try:
            events.append((eday(dp["date"]), None, 0.0, float(dp.get("krw") or 0)))
        except (ValueError, KeyError):
            pass
    events.sort(key=lambda e: e[0], reverse=True)

    qty = {t: float((held.get(t) or {}).get("quantity") or 0.0) for t in basket}
    cash = cash_now
    n = len(basket)
    out = {t: [None] * len(cal) for t in basket}
    # 매매 직전 값 — 그날 가격에 '그날 체결 전' 수량·현금. 매매 점은 이 값에 찍고 선은 여기서 세로로 꺾인다
    # (체결 뒤 종가로만 그리면 −40% 에서 산 것이 0% 에서 산 것처럼 보였다, 2026-12-03 사용자 지적)
    pre = {t: [None] * (len(cal) + 1) for t in basket}

    def devs(price_krw: dict) -> dict | None:
        vals = {t: max(qty[t], 0.0) * price_krw.get(t, 0.0) for t in basket}
        total = cash + sum(vals.values()) + (outside_krw if sell_out else 0.0)
        per = total * (1 - cash_w) / n
        if per <= 0 or sum(vals.values()) <= 0:   # 계좌를 열기 전
            return None
        return {t: round((vals[t] / per - 1) * 100, 1) for t in basket}

    def prices(i: int) -> dict:
        r = fx_at(cal[i])
        return {t: (pf[t][i] or 0.0) * (1.0 if store.is_krw(t) else r) for t in basket}

    today = (datetime.now(ZoneInfo("America/New_York")).date() - date(1970, 1, 1)).days
    live = today > cal[-1]          # 장중 — 오늘 점을 하나 더(지금 가격)
    k = 0
    # 오늘에서 과거로 — 그날 종가 '뒤'에 일어난 일(날짜가 그날보다 뒤)을 되돌린다
    for i in range(len(cal) - 1, -1, -1):
        d = cal[i]
        while k < len(events) and events[k][0] > d:
            _, tk, dq, dc = events[k]
            if tk in qty:
                qty[tk] -= dq
            cash -= dc
            k += 1
        # 지금 상태(= i 날 종가 때) 수량·현금에 다음 점의 가격 → 다음 점의 '매매 직전' 값
        if i + 1 < len(cal):
            nxt = devs(prices(i + 1))
        elif live:
            nxt = devs({rr["ticker"]: float(rr.get("priceKrw") or 0.0) for rr in rows})
        else:
            nxt = None
        if nxt:
            for t in basket:
                pre[t][i + 1] = nxt[t]
        cur = devs(prices(i))
        if cur is None:                   # 계좌를 열기 전 — 그 앞은 비운다
            break
        for t in basket:
            out[t][i] = cur[t]
    # 마지막 점 = 지금 계산(장중이면 오늘 점을 하나 더)
    cal = list(cal)
    if live:
        cal.append(today)
        for t in basket:
            out[t].append(None)
    for rr in rows:
        out[rr["ticker"]][-1] = round(rr["devPct"], 1)
    # 바구니를 다 갖춘 날부터 — 그 앞은 예전 포트폴리오라 −100%·+400% 같은 뜻 없는 값이 나온다
    full = [i for i in range(len(cal)) if all(out[t][i] is not None and out[t][i] > -99 for t in basket)]
    first = full[0] if full else max(len(cal) - 2, 0)
    # 매매 점 — 그 체결이 처음 반영된 날(그 거래일, 휴장이면 다음 거래일)
    days_out = [int(d) for d in cal[first:]]
    marks: dict[str, list] = {t: [] for t in basket}
    for d, tk, dq, _ in events:
        if tk in marks and dq != 0 and days_out and d >= days_out[0]:
            j = next((i for i, x in enumerate(days_out) if x >= d), None)
            if j is not None and not any(m[0] == j and m[1] == (dq > 0) for m in marks[tk]):
                marks[tk].append([j, dq > 0, pre[tk][first + j]])
    return {"days": days_out, "series": {t: v[first:] for t, v in out.items()}, "marks": marks}


def _safe_dev_history(*a) -> dict:
    """흐름 그래프가 실패해도 계획은 내려 준다."""
    try:
        return _dev_history(*a)
    except Exception as e:
        return {"error": str(e)}

# ── 현금 비중별 과거 성과 — 바구니가 바뀌면 백그라운드로 다시 ──

_tab_lock = threading.Lock()
_tab: dict[tuple, dict] = {}
_busy: set[tuple] = set()


def _key(s: dict) -> tuple:
    return tuple(sorted(s["basket"])), s["period"], datetime.now(KST).date().isoformat()


def table_for(s: dict) -> dict | None:
    with _tab_lock:
        hit = _tab.get(_key(s))
    if hit is None:
        kick_table()
    return hit


def kick_table() -> None:
    s = settings()
    k = _key(s)
    with _tab_lock:
        if k in _tab or k in _busy:
            return
        _busy.add(k)

    def go():
        try:
            res = _compute_table(list(s["basket"]), s["period"])
            with _tab_lock:
                _tab[k] = res
        except Exception as e:      # 표가 없어도 계획은 보여 준다
            with _tab_lock:
                _tab[k] = {"error": str(e)}
        finally:
            with _tab_lock:
                _busy.discard(k)

    threading.Thread(target=go, daemon=True).start()


def _compute_table(basket: list[str], period: str) -> dict:
    series = {t: insight._fetch(t) for t in basket}
    series = {t: v for t, v in series.items() if len(v) > SIM_MIN_BARS}
    fx = insight._fetch("KRW=X")
    if not series or not fx:
        return {"error": "시세를 받지 못했습니다"}
    start = int(datetime.fromisoformat(SIM_START).timestamp()) // 86400
    all_days = sorted(set().union(*[set(v) for v in series.values()]))
    days = [d for d in all_days if d >= start]
    cols = list(series)
    us = np.array([not t[:1].isdigit() for t in cols])
    P = np.full((len(days), len(cols)), np.nan)
    B = np.zeros((len(days), len(cols)))
    fx_days = sorted(fx)
    for j, t in enumerate(cols):
        v = series[t]
        last = np.nan
        cnt = sum(1 for d in v if d < start)
        for i, d in enumerate(days):
            if d in v:
                last = v[d]; cnt += 1
            P[i, j] = last
            B[i, j] = cnt
    # 환율(직전 값)
    fxa = np.full(len(days), np.nan)
    k, cur = 0, np.nan
    for i, d in enumerate(days):
        while k < len(fx_days) and fx_days[k] <= d:
            cur = fx[fx_days[k]]; k += 1
        fxa[i] = cur
    P[:, us] = P[:, us] * fxa[:, None]
    live_ok = (B >= SIM_MIN_BARS) & ~np.isnan(P)
    dts = [date(1970, 1, 1) + timedelta(days=d) for d in days]

    def run(per, cash_w):
        return _simulate(P, live_ok, us, dts, per, cash_w)

    cash_rows = []
    for c in CASH_LEVELS:
        r = run(period, c / 100)
        cash_rows.append({"cashPct": c, **r})
    per_rows = [{"period": p, **run(p, settings()["cashPct"] / 100)} for p in PERIODS]
    # 종목 카드용 — 최근 1년 변동성·수익(현지 통화, 일간 수정종가)
    metrics = {}
    for t, v in series.items():
        ds = sorted(v)[-253:]
        ys = np.array([v[d] for d in ds])
        if len(ys) > 60:
            r = np.diff(np.log(ys))
            metrics[t] = {"vol": float(r.std() * math.sqrt(252)), "ret1y": float(ys[-1] / ys[0] - 1),
                          # 타일의 가격 추이 — 최근 1년(약 253거래일) 종가, 첫날 = 1. 앱이 1개월·3개월·1년으로 자른다
                          "spark": [round(float(v / ys[0]), 4) for v in ys],
                          # 홈의 '종목 주가 겹쳐 보기' — 날짜(epoch 일)와 마지막 종가(앱이 지금 가격을 이어 붙인다)
                          "days": [int(d) for d in ds], "last": float(ys[-1])}
    return {"from": dts[0].isoformat(), "to": dts[-1].isoformat(), "tickers": cols,
            "cash": cash_rows, "periods": per_rows, "metrics": metrics}


def _simulate(P, live_ok, us, dts, period, cash_w) -> dict:
    """research/rebalance_study.simulate 와 같은 규칙(분기 등 기간 말 판단 → 다음 날 매매, 세후)."""
    n = P.shape[1]
    qty = np.zeros(n); basis = np.zeros(n)
    cap = 100_000_000.0
    cash = cap
    realized: dict[int, float] = {}; owed: dict[int, float] = {}
    eq = []; pending = None; prev = None
    ends = [i == len(dts) - 1 or _period_end(dts[i], period) != _period_end(dts[i + 1], period)
            for i in range(len(dts))]
    for i, d in enumerate(dts):
        p = P[i]; valid = ~np.isnan(p)
        pv = np.where(valid, p, 0.0)
        if i > 0 and cash > 0:
            cash *= (1 + CASH_RATE) ** (1 / 252)
        if i > 0 and d.month == 1 and dts[i - 1].month == 12:
            owed[d.year - 1] = max(0.0, realized.get(d.year - 1, 0.0) - EXEMPT) * TAX
        if i > 0 and d.month == 5 and dts[i - 1].month != 5:
            due = owed.pop(d.year - 1, 0.0)
            if due > 0 and cash < due:
                val = float(np.sum(qty * pv))
                if val > 0:
                    frac = min(1.0, (due - cash) * 1.01 / val)
                    sq = qty * frac
                    avg = np.where(qty > 0, basis / np.maximum(qty, 1e-12), 0.0)
                    realized[d.year] = realized.get(d.year, 0.0) + float(np.sum(sq * (pv - avg) * us))
                    basis -= sq * avg; qty -= sq
                    cash += float(np.sum(sq * pv)) * (1 - COST)
            cash -= due
        if pending is not None:
            val = cash + float(np.sum(qty * pv))
            want = np.where(valid, val * pending / np.where(valid, p, 1.0), qty)
            dq = want - qty
            big = valid & (np.abs(dq) * pv > val * 0.002)
            s = big & (dq < 0)
            avg = np.where(qty > 0, basis / np.maximum(qty, 1e-12), 0.0)
            sq = np.where(s, -dq, 0.0)
            realized[d.year] = realized.get(d.year, 0.0) + float(np.sum(sq * (pv - avg) * us))
            basis -= sq * avg; qty -= sq
            cash += float(np.sum(sq * pv)) * (1 - COST)
            b = big & (dq > 0)
            bq = np.where(b, dq, 0.0)
            cash -= float(np.sum(bq * pv)) * (1 + COST)
            qty += bq; basis += bq * pv
            pending = None
        val = cash + float(np.sum(qty * pv))
        eq.append(val)
        live = live_ok[i]
        if not live.any() or i == len(dts) - 1:
            continue
        if prev is None or (live != prev).any() or ends[i]:
            pending = np.where(live, (1 - cash_w) / live.sum(), 0.0)
        prev = live
    eqa = np.array(eq)
    pv = np.where(np.isnan(P[-1]), 0.0, P[-1])
    unreal = float(np.sum((qty * pv - basis) * us))
    last = dts[-1].year
    pend_tax = sum(owed.values()) + max(0.0, realized.get(last, 0.0) + unreal - EXEMPT) * TAX
    after = eqa[-1] - pend_tax - float(np.sum(qty * pv)) * COST
    yrs = (dts[-1] - dts[0]).days / 365.25
    mdd = float(np.max(1 - eqa / np.maximum.accumulate(eqa)))
    r = np.diff(eqa) / eqa[:-1]
    return {"cagr": (after / cap) ** (1 / yrs) - 1 if after > 0 else -1.0, "mdd": mdd,
            "worst": cap * (1 - mdd), "sharpe": float(r.mean() / r.std() * math.sqrt(252)) if r.std() > 0 else 0.0}
