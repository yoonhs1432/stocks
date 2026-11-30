"""'진짜 오른 것만 팔기' 가 지금 규칙보다 나은가 — 13종목·매월·현금 20%·비용 0.2%·해외 양도세, 세후.

다른 종목이 떨어져 목표가 낮아진 탓에 '많음' 이 된 종목을 팔지 않으면 어떻게 되나.
  지금 규칙      : 목표보다 많으면 판다(주가가 올랐는지 안 본다)
  평단보다 오름  : 지금가 > 평균단가 일 때만 판다
  지난번보다 오름: 지금가 > 지난번 맞춘 날 가격 일 때만 판다('진짜 올랐나' 에 가장 가깝다)
  안 팔기        : 정기일에는 팔지 않는다
처음·종목 편입 때는 어느 규칙이나 똑같이 맞춘다. 덜 판 만큼 매수를 줄여 현금을 남기거나(기본),
현금을 헐어 다 산다('현금 헐기'). 가격 비교는 모두 원화다.
사용: python -I sell_rule.py <yahoo> <web> <out> [끝나는 날]
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
import rebalance_study as RS

B13 = ["UPRO", "UGL", "DDM", "KORU", "BITX", "UBT", "ERX", "BIB", "NAIL", "YINN", "DRN", "QPUX", "BRZU"]
day = lambda s: int(pd.Timestamp(s).timestamp()) // 86400
END = day(sys.argv[4]) if len(sys.argv) > 4 else None
AVG = lambda p, avg, last: p > avg
LAST = lambda p, avg, last: p > last
NEVER = lambda p, avg, last: False
RULES = [("지금 규칙", {}),
         ("평단보다 오름만", dict(sell_ok=AVG)),
         ("지난번보다 오름만", dict(sell_ok=LAST)),
         ("안 팔기", dict(sell_ok=NEVER)),
         ("평단보다 오름만·현금 헐기", dict(sell_ok=AVG, keep_cash=False)),
         ("지난번보다 오름만·현금 헐기", dict(sell_ok=LAST, keep_cash=False))]


def self_test():
    """손으로 답을 아는 두 종목 — A 는 100 그대로, B 만 100 → 50. 현금 0%·비용 0."""
    cost, RS.COST = RS.COST, 0.0
    cal = [day("2020-01-01") + i for i in range(40)]
    # 숫자로 시작 = 국내(양도세 없음). 2월 초 매매(32일째) 뒤 B 가 두 배로 돌아온다
    krw = pd.DataFrame({"1A": [100.0] * 40, "2B": [100.0] * 20 + [50.0] * 12 + [100.0] * 8}, index=cal)
    bars = pd.DataFrame(1000, index=cal, columns=krw.columns)
    rate, RS.CASH_RATE = RS.CASH_RATE, 0.0
    ends = {n: RS.simulate(cal, krw, bars, "monthly", 0.0, **kw)["final"] / RS.CAPITAL for n, kw in RULES[:4]}
    always = RS.simulate(cal, krw, bars, "monthly", 0.0, sell_ok=lambda *a: True)["final"] / RS.CAPITAL
    # 넘겨받는 값 — A: 100 → 2월 매매 150 → 3월 매매 120. 3월엔 평단 100 보다 높고 지난번 150 보다 낮다
    seen = []
    cal2 = [day("2020-01-01") + i for i in range(70)]
    k2 = pd.DataFrame({"1A": [100.0] * 20 + [150.0] * 15 + [120.0] * 35, "2B": [100.0] * 35 + [50.0] * 35}, index=cal2)
    RS.simulate(cal2, k2, pd.DataFrame(1000, index=cal2, columns=k2.columns), "monthly", 0.0,
                sell_ok=lambda p, avg, last: seen.append((p, round(avg, 6), last)) or True)
    assert (120.0, 100.0, 150.0) in seen, seen
    RS.COST, RS.CASH_RATE = cost, rate
    # 1월 말 판단 → 2월 첫날 매매(B=50). 지금 규칙: 0.75 를 반씩 → A 0.375·B 0.375 → B 두 배 = 1.125
    # 나머지: A 는 100 그대로라 안 팔림, 현금도 없어 못 산다 → A 0.5 + B 0.5 = 1.0
    assert abs(ends["지금 규칙"] - 1.125) < 1e-9, ends
    for n in ("평단보다 오름만", "지난번보다 오름만", "안 팔기"):
        assert abs(ends[n] - 1.0) < 1e-9, (n, ends)
    assert abs(always - ends["지금 규칙"]) < 1e-9, always
    print("자체 시험 통과:", {k: round(v, 4) for k, v in ends.items()}, "항상 허용:", round(always, 4))


def data(start, tickers=B13):
    RS.TICKERS = list(tickers)
    cal, krw, bars = RS.prices(day(start))
    if END:
        cal = [d for d in cal if d <= END]
        krw, bars = krw.loc[cal], bars.loc[cal]
    return cal, krw, bars


def main():
    self_test()
    for st in ("2016-01-04", "2020-01-02", "2022-01-03", "2024-10-01"):
        cal, krw, bars = data(st)
        a, z = (pd.Timestamp(c * 86400, unit="s").date() for c in (cal[0], cal[-1]))
        print(f"\n=== 매월·현금 20% · {a} ~ {z} (세후) ===")
        print(f"{'연수익':>8s} {'낙폭':>5s} {'샤프':>5s} {'매매':>5s} {'막은 매도':>6s} {'현금 평균':>6s} {'현금 최저':>6s}  규칙")
        for name, kw in RULES:
            r = RS.simulate(cal, krw, bars, "monthly", 0.20, **kw)
            print(f"{r['cagr_after']:+8.1%} {r['mdd']:5.0%} {r['sharpe']:5.2f} {r['trades']:5d} {r['blocked']:6d} "
                  f"{r['cash_avg']:8.0%} {r['cash_min']:8.1%}  {name}")

    # 우연인지 — 시작일을 반년씩 옮긴 3년 창, 종목 하나씩 뺀 바구니(2016~). 지금 규칙과의 차이(%p)
    pick = RULES[:4]
    print("\n=== 3년 창(시작 반년 간격) — 지금 규칙 대비 연수익 차이 ===")
    cal, krw, bars = data("2016-01-04")
    diffs, dmdd = {n: [] for n, _ in pick}, {n: [] for n, _ in pick}
    for st in pd.date_range("2016-01-01", "2023-07-01", freq="6MS"):
        lo, hi = day(st), day(st + pd.DateOffset(years=3))
        c = [d for d in cal if lo <= d < hi]
        if not c or c[-1] < hi - 14:
            continue
        res = {n: RS.simulate(c, krw.loc[c], bars.loc[c], "monthly", 0.20, **kw) for n, kw in pick}
        for n, _ in pick:
            diffs[n].append(res[n]["cagr_after"] - res["지금 규칙"]["cagr_after"])
            dmdd[n].append(res[n]["mdd"] - res["지금 규칙"]["mdd"])
    show(diffs, dmdd, pick)
    print("\n=== 종목 하나씩 뺀 바구니(2016~) — 지금 규칙 대비 ===")
    diffs, dmdd = {n: [] for n, _ in pick}, {n: [] for n, _ in pick}
    for out in B13:
        c, k, b = data("2016-01-04", [t for t in B13 if t != out])
        res = {n: RS.simulate(c, k, b, "monthly", 0.20, **kw) for n, kw in pick}
        for n, _ in pick:
            diffs[n].append(res[n]["cagr_after"] - res["지금 규칙"]["cagr_after"])
            dmdd[n].append(res[n]["mdd"] - res["지금 규칙"]["mdd"])
    show(diffs, dmdd, pick)


def show(diffs, dmdd, pick):
    for n, _ in pick[1:]:
        d, m = np.array(diffs[n]) * 100, np.array(dmdd[n]) * 100
        print(f"{n:12s} 연수익 평균 {d.mean():+.1f}%p (최저 {d.min():+.1f} ~ 최고 {d.max():+.1f}), "
              f"나은 횟수 {int((d > 0).sum())}/{len(d)} · 낙폭 평균 {m.mean():+.1f}%p")


if __name__ == "__main__":
    main()
