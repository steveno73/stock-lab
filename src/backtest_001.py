"""任務 001 修正版：0050 / VOO 定期定額 vs 年初一次投入 vs 等回檔。

審查 Codex 原稿後修正的缺陷：
1. VOO 匯率換算方向：TWD=X 為「1 美元兌多少台幣」，台幣價格 = 美元價 * 匯率
   （原稿誤用 price / rate，金額差約匯率平方倍）。
2. MIX 傳入型別不一致：原稿 run_one 對 MIX 有時傳 DataFrame、有時傳 Series，
   且 px 取值邏輯對 Series 會失敗。本版統一資料結構。
3. run_one._peak 函式屬性跨次呼叫污染：本版高點為每次模擬的區域變數。
4. 「最低手續費觸發次數」原稿為假欄位（固定回傳 0/1），本版逐筆實際計數。
5. 月度再平衡未實作：本版 MIX 有「每月再平衡」與「不再平衡」兩版，
   再平衡賣出計入手續費、證交稅（0050）與換匯成本（VOO）。
6. 未扣賣出稅：本版期末市值為扣清算成本（賣出手續費+證交稅/換匯）後金額。
7. 回撤含投入現金流扭曲：原稿以總資產算回撤，每月投入會把回撤「墊」掉。
   本版以時間加權單位淨值（TWR NAV，剔除外部投入）計算最大回撤與最長套牢。

只讀取公開行情，不連接任何券商或交易帳戶，也不會送出訂單。
價格採 Yahoo Finance 調整後收盤價（Adj Close），含配息再投資與分割調整效果。

執行：
    python3 -m venv .venv
    .venv/bin/pip install -r requirements.txt
    .venv/bin/python src/backtest_001.py
產出：reports/backtest-001.md、reports/backtest-001-results.csv、
      reports/backtest-001-nav.png、reports/backtest-001-prices.csv（行情快照）
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yfinance as yf

SEED = 20261222  # 固定種子；本研究為確定性計算，沒有隨機抽樣
START = "2011-01-01"  # 整年起算，使各策略總投入金額完全相等
MONTHLY_AMOUNTS = (1_000, 10_000)
ROOT = Path(__file__).resolve().parent.parent
REPORTS = ROOT / "reports"
PRICE_CACHE = REPORTS / "backtest-001-prices.csv"

# 成本假設（與 AGENTS.md 一致）
TW_FEE_RATE = 0.001425
TW_MIN_FEE = 1.0
TW_ETF_TAX = 0.001  # 賣出 ETF 證交稅 0.1%
FX_COST_RATE = 0.001  # VOO 換匯成本 0.1%（買進與賣出各計一次）
# 美股碎股免佣金；未納入美國股息預扣稅、台灣個人所得稅、買賣價差。


def fee_tw(notional: float) -> float:
    return max(TW_MIN_FEE, notional * TW_FEE_RATE) if notional > 0 else 0.0


def download_prices() -> pd.DataFrame:
    """下載 0050.TW / VOO / TWD=X 調整後收盤價，裁共同交易日。

    回傳欄位：tw（0050 台幣價）、voo_twd（VOO 換算台幣價 = 美元價*匯率）、
    fx（TWD=X，台幣/美元）。下載失敗時退回使用上次快照。
    """
    try:
        raw = yf.download(
            ["0050.TW", "VOO", "TWD=X"],
            start="2010-01-01",
            auto_adjust=False,
            actions=False,
            progress=False,
            threads=False,
        )
        adj = raw["Adj Close"].copy()
        adj = adj[["0050.TW", "VOO", "TWD=X"]]
        if adj.dropna().empty:
            raise RuntimeError("Yahoo Finance 回傳空資料")
        REPORTS.mkdir(exist_ok=True)
        adj.to_csv(PRICE_CACHE, encoding="utf-8")
    except Exception as exc:  # noqa: BLE001 - 明確退回快照並在報告註明
        if not PRICE_CACHE.exists():
            raise
        print(f"下載失敗（{exc}），改用快照 {PRICE_CACHE}")
        adj = pd.read_csv(PRICE_CACHE, index_col=0, parse_dates=True)

    # 資料清洗（Yahoo 已知缺陷，實測發現）：
    # 1) TWD=X 有孤立異常值（如 2011-10-25 的 1.80、2014-12-31 的 3.67），
    #    超出合理區間者視為缺值並向前填補。
    fx_raw = adj["TWD=X"].where(adj["TWD=X"].between(15, 45))
    fx = fx_raw.ffill()  # 僅向前填補，不使用未來資料
    # 2) 0050.TW 調整價在 2014-01-02 有 -75% 斷點：2025 年 1 拆 4 的分割
    #    調整只套用到 2014 年後資料。單日跌幅逾 50% 對 ETF 不可能發生，
    #    視為分割斷點，將斷點前價格按分割比例縮放對齊（保留當日實際漲跌）。
    for col in ("0050.TW", "VOO"):
        s = adj[col].copy()
        clean = s.dropna()
        rets = clean.pct_change()
        for d in rets[rets < -0.5].index:
            ratio = clean.loc[d] / clean.shift(1).loc[d]
            n = round(1 / ratio)
            if n >= 2:
                s.loc[s.index < d] *= 1 / n
                print(f"資料清洗：{col} {d.date()} 分割斷點，之前價格 /{n}")
        adj[col] = s
    df = pd.DataFrame(
        {
            "tw": adj["0050.TW"],
            "voo_usd": adj["VOO"],
            "fx": fx,
        }
    ).dropna(subset=["tw", "voo_usd", "fx"])
    df["voo_twd"] = df["voo_usd"] * df["fx"]  # 修正：乘匯率，不是除
    df = df.loc[START:]
    if len(df) < 250:
        raise RuntimeError("共同交易日資料不足")
    return df


@dataclass
class Portfolio:
    qty_tw: int = 0  # 0050 整股（零股以整股計）
    qty_voo: float = 0.0  # VOO 碎股
    cash_tw: float = 0.0  # 分配給 0050 的台幣現金桶
    cash_voo: float = 0.0  # 分配給 VOO 的台幣現金桶
    min_fee_count: int = 0  # 實際觸發最低手續費次數
    trade_count: int = 0
    total_cost: float = 0.0  # 累計手續費+稅+換匯成本

    def value(self, p_tw: float, p_voo_twd: float) -> float:
        return (
            self.qty_tw * p_tw
            + self.qty_voo * p_voo_twd
            + self.cash_tw
            + self.cash_voo
        )

    def buy_tw(self, price: float) -> None:
        """用 cash_tw 買 0050 整股，計手續費（含最低 NT$1）。"""
        if self.cash_tw <= 0 or price <= 0:
            return
        qty = math.floor(self.cash_tw / (price * (1 + TW_FEE_RATE)))
        while qty > 0 and qty * price + fee_tw(qty * price) > self.cash_tw:
            qty -= 1
        if qty <= 0:
            return
        notional = qty * price
        fee = fee_tw(notional)
        if fee == TW_MIN_FEE and notional * TW_FEE_RATE < TW_MIN_FEE:
            self.min_fee_count += 1
        self.qty_tw += qty
        self.cash_tw -= notional + fee
        self.trade_count += 1
        self.total_cost += fee

    def sell_tw(self, qty: int, price: float) -> None:
        """賣 0050 整股，計手續費與證交稅，所得入 cash_tw。"""
        qty = min(qty, self.qty_tw)
        if qty <= 0 or price <= 0:
            return
        notional = qty * price
        fee = fee_tw(notional)
        tax = notional * TW_ETF_TAX
        if fee == TW_MIN_FEE and notional * TW_FEE_RATE < TW_MIN_FEE:
            self.min_fee_count += 1
        self.qty_tw -= qty
        self.cash_tw += notional - fee - tax
        self.trade_count += 1
        self.total_cost += fee + tax

    def buy_voo(self, price_twd: float) -> None:
        """用 cash_voo 買 VOO 碎股，計換匯成本 0.1%。"""
        if self.cash_voo <= 0 or price_twd <= 0:
            return
        spend = self.cash_voo
        self.qty_voo += spend / (price_twd * (1 + FX_COST_RATE))
        self.total_cost += spend - spend / (1 + FX_COST_RATE)
        self.cash_voo = 0.0
        self.trade_count += 1

    def sell_voo_value(self, target_twd: float, price_twd: float) -> None:
        """賣出約 target_twd 市值的 VOO，計換匯成本，所得入 cash_voo。"""
        if target_twd <= 0 or price_twd <= 0 or self.qty_voo <= 0:
            return
        qty = min(self.qty_voo, target_twd / price_twd)
        gross = qty * price_twd
        proceeds = gross * (1 - FX_COST_RATE)
        self.qty_voo -= qty
        self.cash_voo += proceeds
        self.total_cost += gross - proceeds
        self.trade_count += 1

    def rebalance(self, p_tw: float, p_voo_twd: float) -> None:
        """把持倉市值拉回 50/50（閒置現金桶不列入再平衡目標）。

        賣出計手續費/證交稅/換匯成本；0050 以整股調整，殘差留現金桶。
        """
        v_tw = self.qty_tw * p_tw
        v_voo = self.qty_voo * p_voo_twd
        total = v_tw + v_voo
        if total <= 0:
            return
        target = total / 2
        if v_tw > target:  # 賣 0050、買 VOO
            self.sell_tw(math.floor((v_tw - target) / p_tw), p_tw)
            self.cash_voo += self.cash_tw
            self.cash_tw = 0.0
            self.buy_voo(p_voo_twd)
        elif v_voo > target:  # 賣 VOO、買 0050
            self.sell_voo_value(v_voo - target, p_voo_twd)
            self.cash_tw += self.cash_voo
            self.cash_voo = 0.0
            self.buy_tw(p_tw)

    def liquidation_value(self, p_tw: float, p_voo_twd: float) -> float:
        """期末全部賣出的淨值：扣賣出手續費、證交稅、換匯成本。"""
        tw_net = 0.0
        if self.qty_tw > 0:
            notional = self.qty_tw * p_tw
            tw_net = notional - fee_tw(notional) - notional * TW_ETF_TAX
        voo_net = self.qty_voo * p_voo_twd * (1 - FX_COST_RATE)
        return tw_net + voo_net + self.cash_tw + self.cash_voo


def xirr(cashflows: list[tuple[pd.Timestamp, float]]) -> float:
    """二分法計算資金加權年化報酬（投入為負、期末清算值為正）。"""
    if not cashflows or not any(v < 0 for _, v in cashflows):
        return float("nan")
    t0 = min(d for d, _ in cashflows)

    def npv(rate: float) -> float:
        return sum(
            v / (1 + rate) ** ((d - t0).days / 365.25) for d, v in cashflows
        )

    lo, hi = -0.9999, 10.0
    flo, fhi = npv(lo), npv(hi)
    if not np.isfinite(flo + fhi) or flo * fhi > 0:
        return float("nan")
    for _ in range(200):
        mid = (lo + hi) / 2
        fm = npv(mid)
        if abs(fm) < 1e-7:
            return mid
        if flo * fm <= 0:
            hi, fhi = mid, fm
        else:
            lo, flo = mid, fm
    return (lo + hi) / 2


@dataclass
class Result:
    row: dict
    nav: pd.Series = field(repr=False, default=None)


def run_one(
    df: pd.DataFrame,
    target: str,  # "0050" | "VOO" | "MIX"
    strategy: str,  # "定期定額" | "年初一次投入" | "等回檔"
    monthly: int,
    threshold: float | None = None,
    rebalance_monthly: bool = False,
) -> Result:
    """逐日模擬；所有事件以當日收盤價成交（當下已知資訊，無未來函數）。

    回檔觸發：標的台幣總報酬價格（MIX 用 50/50 正規化指數）自歷史高點
    （含當日）回落達門檻時，投入全部累積現金；未觸發期間現金收益 0。
    回撤/套牢以時間加權單位淨值計算，剔除外部投入的墊高效果。
    """
    # 觸發判斷用的價格序列（台幣計價）
    if target == "0050":
        trigger_px = df["tw"]
    elif target == "VOO":
        trigger_px = df["voo_twd"]
    else:
        trigger_px = 0.5 * df["tw"] / df["tw"].iloc[0] + 0.5 * df[
            "voo_twd"
        ] / df["voo_twd"].iloc[0]

    # 投入事件：每月第一個共同交易日；年初一次投入為每年第一個交易日投入 12 倍
    monthly_days: dict[tuple[int, int], pd.Timestamp] = {}
    for d in df.index:
        monthly_days.setdefault((d.year, d.month), d)
    events: dict[pd.Timestamp, float] = {}
    if strategy == "年初一次投入":
        for (year, month), d in monthly_days.items():
            if month == 1:
                events[d] = monthly * 12
    else:
        for d in monthly_days.values():
            events[d] = float(monthly)
    rebalance_days = set(monthly_days.values())

    pf = Portfolio()
    contributions: list[tuple[pd.Timestamp, float]] = []
    nav = pd.Series(index=df.index, dtype=float)
    nav_level = 1.0
    prev_value = 0.0
    peak_px = -np.inf  # 區域變數，不跨次污染

    for d, row in df.iterrows():
        p_tw, p_voo = float(row["tw"]), float(row["voo_twd"])
        deposit = events.get(d, 0.0)
        if deposit:
            contributions.append((d, -deposit))
            if target == "0050":
                pf.cash_tw += deposit
            elif target == "VOO":
                pf.cash_voo += deposit
            else:
                pf.cash_tw += deposit / 2
                pf.cash_voo += deposit / 2

        # 回檔判斷只用截至當日收盤已知價格
        cur_px = float(trigger_px.loc[d])
        peak_px = max(peak_px, cur_px)
        if strategy == "等回檔":
            should_buy = cur_px <= peak_px * (1 - float(threshold))
        else:
            should_buy = True

        if should_buy:
            if target in ("0050", "MIX"):
                pf.buy_tw(p_tw)
            if target in ("VOO", "MIX"):
                pf.buy_voo(p_voo)

        if (
            target == "MIX"
            and rebalance_monthly
            and d in rebalance_days
            and d != df.index[0]
        ):
            pf.rebalance(p_tw, p_voo)

        value = pf.value(p_tw, p_voo)
        # 時間加權淨值：當日報酬剔除當日外部投入
        if prev_value > 0:
            nav_level *= (value - deposit) / prev_value
        nav.loc[d] = nav_level
        prev_value = value

    last = df.iloc[-1]
    final_net = pf.liquidation_value(float(last["tw"]), float(last["voo_twd"]))
    invested = -sum(v for _, v in contributions)
    mdd = float((nav / nav.cummax() - 1).min())
    # 最長套牢：單位淨值低於先前高點的最長連續交易日數
    underwater = nav < nav.cummax() - 1e-12
    longest, run = 0, 0
    for u in underwater:
        run = run + 1 if u else 0
        longest = max(longest, run)

    row = {
        "標的": target,
        "策略": strategy,
        "回檔門檻": f"{threshold:.0%}" if threshold is not None else "—",
        "再平衡": ("每月" if rebalance_monthly else "不再平衡")
        if target == "MIX"
        else "—",
        "月投入": monthly,
        "起日": df.index[0].date().isoformat(),
        "迄日": df.index[-1].date().isoformat(),
        "總投入": invested,
        "期末市值_扣清算成本": final_net,
        "總報酬率": final_net / invested - 1,
        "年化報酬率_XIRR": xirr(contributions + [(df.index[-1], final_net)]),
        "最大回撤_單位淨值": mdd,
        "最長套牢交易日": longest,
        "交易次數": pf.trade_count,
        "最低手續費觸發次數": pf.min_fee_count,
        "累計交易成本": pf.total_cost,
        "期末閒置現金": pf.cash_tw + pf.cash_voo,
    }
    return Result(row=row, nav=nav)


def md_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = [
        "| " + " | ".join(cols) + " |",
        "| " + " | ".join("---" for _ in cols) + " |",
    ]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
    return "\n".join(lines)


def main() -> None:
    np.random.seed(SEED)
    REPORTS.mkdir(exist_ok=True)
    df = download_prices()
    print(
        f"共同交易日 {len(df)} 天：{df.index[0].date()} ~ {df.index[-1].date()}"
    )

    results: list[Result] = []
    for monthly in MONTHLY_AMOUNTS:
        for target in ("0050", "VOO"):
            results.append(run_one(df, target, "定期定額", monthly))
            results.append(run_one(df, target, "年初一次投入", monthly))
            for thr in (0.05, 0.10):
                results.append(run_one(df, target, "等回檔", monthly, thr))
        for reb in (False, True):
            results.append(
                run_one(df, "MIX", "定期定額", monthly, rebalance_monthly=reb)
            )
            results.append(
                run_one(df, "MIX", "年初一次投入", monthly, rebalance_monthly=reb)
            )
            for thr in (0.05, 0.10):
                results.append(
                    run_one(
                        df, "MIX", "等回檔", monthly, thr, rebalance_monthly=reb
                    )
                )

    out = pd.DataFrame([r.row for r in results])
    csv_path = REPORTS / "backtest-001-results.csv"
    out.to_csv(csv_path, index=False, encoding="utf-8-sig")

    # 淨值曲線圖：月投 NT$10,000，MIX 每月再平衡四策略 + 0050/VOO 定期定額
    fig, ax = plt.subplots(figsize=(10, 5.5))
    for r in results:
        row = r.row
        if row["月投入"] != 10_000:
            continue
        label = None
        if row["標的"] == "MIX" and row["再平衡"] == "每月":
            label = {
                "定期定額": "MIX DCA",
                "年初一次投入": "MIX lump-sum Jan",
            }.get(row["策略"], f"MIX wait {row['回檔門檻']} dip")
        elif row["策略"] == "定期定額" and row["標的"] in ("0050", "VOO"):
            label = f"{row['標的']} DCA"
        if label:
            ax.plot(r.nav.index, r.nav.values, label=label, linewidth=1.2)
    ax.set_yscale("log")
    ax.set_title("Unit NAV (time-weighted, costs included), monthly NT$10,000")
    ax.set_ylabel("NAV (log scale)")
    ax.legend(fontsize=8)
    ax.grid(True, which="both", alpha=0.3)
    fig.tight_layout()
    png_path = REPORTS / "backtest-001-nav.png"
    fig.savefig(png_path, dpi=150)
    plt.close(fig)

    # 報告表格（分金額）
    def fmt(sub: pd.DataFrame) -> pd.DataFrame:
        t = pd.DataFrame(
            {
                "標的": sub["標的"],
                "策略": sub["策略"],
                "門檻": sub["回檔門檻"],
                "再平衡": sub["再平衡"],
                "總投入": sub["總投入"].map(lambda x: f"NT${x:,.0f}"),
                "期末市值*": sub["期末市值_扣清算成本"].map(
                    lambda x: f"NT${x:,.0f}"
                ),
                "總報酬率": sub["總報酬率"].map(lambda x: f"{x:.1%}"),
                "XIRR": sub["年化報酬率_XIRR"].map(lambda x: f"{x:.2%}"),
                "最大回撤": sub["最大回撤_單位淨值"].map(lambda x: f"{x:.1%}"),
                "最長套牢(交易日)": sub["最長套牢交易日"],
                "最低手續費次數": sub["最低手續費觸發次數"],
                "累計成本": sub["累計交易成本"].map(lambda x: f"NT${x:,.0f}"),
            }
        )
        return t

    def pick(monthly, target, strategy, thr="—", reb="—"):
        m = (
            (out["月投入"] == monthly)
            & (out["標的"] == target)
            & (out["策略"] == strategy)
            & (out["回檔門檻"] == thr)
            & (out["再平衡"] == reb)
        )
        return out[m].iloc[0]

    # 白話結論用數字（全部由回測結果計算，不手填）
    mix_dca = pick(10_000, "MIX", "定期定額", reb="每月")
    mix_lump = pick(10_000, "MIX", "年初一次投入", reb="每月")
    mix_wait5 = pick(10_000, "MIX", "等回檔", "5%", "每月")
    mix_wait10 = pick(10_000, "MIX", "等回檔", "10%", "每月")
    best_wait = max(
        (mix_wait5, mix_wait10), key=lambda r: r["期末市值_扣清算成本"]
    )

    report = f"""# 任務 001 回測報告：定期定額 vs 年初一次投入 vs 等回檔

- 行情來源：Yahoo Finance 調整後收盤價（`0050.TW`、`VOO`、`TWD=X`），
  含配息再投資與分割調整；行情快照存 `reports/backtest-001-prices.csv`。
  資料清洗：TWD=X 孤立異常值（1.80、3.67）剔除向前填補；0050 調整價
  2014-01-02 的 -75% 分割斷點（2025 年 1 拆 4 未套用到 2014 年前資料）
  已將斷點前價格除以 4 對齊，否則回撤與績效全被假崩盤扭曲。
- 樣本期間：{df.index[0].date()} ~ {df.index[-1].date()}（兩市場共同交易日
  {len(df)} 天，含 2020 疫情崩盤與 2022 熊市）。所有策略同期間、同總投入。
- 成本：0050 手續費 0.1425%（最低 NT$1）、賣出證交稅 0.1%；
  VOO 碎股免佣、換匯成本 0.1%（買賣各計一次），匯率用歷史 TWD=X。
- 期末市值已扣清算成本（全部賣出的手續費/證交稅/換匯）。
- 最大回撤與最長套牢以**時間加權單位淨值**計算（剔除每月投入的墊高效果），
  反映「帳面感受」而非總資產曲線。
- 等回檔：現金先累積，標的自歷史高點回落達門檻才投入全部現金，
  閒置現金收益 0（保守假設）；判斷只用當日收盤已知價格，無未來函數。
- MIX 為 0050/VOO 各半；「每月再平衡」版每月把持倉拉回 50/50（計交易成本），
  「不再平衡」版僅新投入各半、任由比例漂移。

![單位淨值曲線](backtest-001-nav.png)

## 結果：每月 NT$1,000

{md_table(fmt(out[out["月投入"] == 1_000]))}

## 結果：每月 NT$10,000

{md_table(fmt(out[out["月投入"] == 10_000]))}

## 白話結論三句話

1. 這段期間（{df.index[0].year}–{df.index[-1].year}）MIX 每月再平衡、月投 NT$10,000：
   年初一次投入期末 NT${mix_lump["期末市值_扣清算成本"]:,.0f}（XIRR {mix_lump["年化報酬率_XIRR"]:.2%}），
   定期定額 NT${mix_dca["期末市值_扣清算成本"]:,.0f}（XIRR {mix_dca["年化報酬率_XIRR"]:.2%}），
   一次投入贏在資金更早進場吃複利，但前提是年初就有一整年金額可投。
2. 等回檔（最佳門檻 {best_wait["回檔門檻"]}）期末 NT${best_wait["期末市值_扣清算成本"]:,.0f}，
   與定期定額差距 {best_wait["期末市值_扣清算成本"] / mix_dca["期末市值_扣清算成本"] - 1:+.1%}，
   最大回撤 {best_wait["最大回撤_單位淨值"]:.1%} vs 定期定額 {mix_dca["最大回撤_單位淨值"]:.1%} 幾乎沒差；
   而且單看 0050、VOO 時等回檔 10% 都輸給定期定額，猜低點並沒有穩定優勢，
   省下的買價多半被現金閒置錯過的上漲吃掉。
3. 新手每月領薪水投入，現實選項就是定期定額：不用猜高低、自動執行、
   回撤感受也比一次投入溫和；把力氣花在持續投入與不中斷，比擇時重要。

## 誠實欄（限制）

1. 過去績效不代表未來；樣本是 2011 年後的大多頭，結論對起訖點敏感。
2. 調整後價格把配息視為再投資，但未扣美國股息預扣稅（VOO 配息實際稅負）、
   台灣個人稅務、買賣價差與實際匯差，VOO 報酬因此略為高估。
3. 0050 以整股模擬零股、VOO 以碎股模擬；實際零股成交價與手續費折扣因券商而異。
4. 等回檔策略在觸發日以收盤價成交，實務上需盤中盯價或條件單，成交價會有落差。
5. 僅含現存兩檔 ETF，未做倖存者偏差檢驗；結果以台幣計價，含匯率波動。
6. 本報告為研究模擬，不連接帳戶、不自動下單，不構成個人化投資建議。

## 修正紀錄（相對 Codex 原稿）

- VOO 匯率換算由 price/rate 修正為 price*rate（TWD=X 為台幣/美元）。
- MIX 資料結構統一；移除 run_one._peak 跨次污染。
- 最低手續費次數改為逐筆實際計數（原稿為假欄位）。
- 實作 MIX 每月再平衡（含賣出成本），與不再平衡版對照。
- 期末市值扣清算成本（含證交稅）；回撤改用時間加權單位淨值。
- 起始日改為 2011-01-01 整年起算，各策略總投入完全相等，可直接比較。

原始數據：`reports/backtest-001-results.csv`
"""
    md_path = REPORTS / "backtest-001.md"
    md_path.write_text(report, encoding="utf-8")
    print(f"已輸出：{md_path}")
    print(f"已輸出：{csv_path}")
    print(f"已輸出：{png_path}")
    pd.set_option("display.width", 250)
    print(
        out[
            [
                "標的",
                "策略",
                "回檔門檻",
                "再平衡",
                "月投入",
                "總投入",
                "期末市值_扣清算成本",
                "年化報酬率_XIRR",
                "最大回撤_單位淨值",
                "最長套牢交易日",
                "最低手續費觸發次數",
            ]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
