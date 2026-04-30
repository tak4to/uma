"""ex08: 回収率評価

- 閾値別回収率 (単勝・複勝)
- 本命馬購入シミュレーション
- 馬連ボックス購入シミュレーション
- 閾値別回収率カーブをプロット

Usage:
    uv run python scripts/ex08/evaluate.py
"""

import sys
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

matplotlib.use("Agg")

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

EXP_DIR = Path(__file__).parent
DATA_DIR = Path(__file__).resolve().parents[2] / "data"


def build_payout_lookup(payouts: pd.DataFrame) -> dict:
    """race_id × bet_type × combination → payout の辞書を返す。"""
    lookup: dict = {}
    for _, row in payouts.iterrows():
        key = (row["race_id"], row["bet_type"], row["combination"])
        lookup[key] = float(row["payout"])
    return lookup


def recovery_by_threshold(preds: pd.DataFrame, payouts: dict) -> pd.DataFrame:
    """閾値別の全頭購入回収率を算出する。
    予測確率が閾値以上の馬のみ 単勝/複勝 100円ずつ購入。
    """
    records = []
    for th in np.arange(0.30, 0.81, 0.025):
        bought = preds[preds["pred_prob"] >= th]
        if len(bought) == 0:
            continue
        n_race = bought["race_id"].nunique()
        total_inv_tan = len(bought) * 100
        total_inv_fuku = len(bought) * 100
        pay_tan = 0.0
        pay_fuku = 0.0
        hit_tan = 0
        hit_fuku = 0
        for _, row in bought.iterrows():
            rid = row["race_id"]
            num = str(int(row["馬番"])) if pd.notna(row["馬番"]) else None
            if num is None:
                continue
            if row["着順"] == 1:
                p = payouts.get((rid, "Tansho", num))
                if p:
                    pay_tan += p
                    hit_tan += 1
            if pd.notna(row["着順"]) and row["着順"] <= 3:
                p = payouts.get((rid, "Fukusho", num))
                if p:
                    pay_fuku += p
                    hit_fuku += 1
        records.append({
            "threshold": round(float(th), 3),
            "n_bets": len(bought),
            "n_races": n_race,
            "tansho_hit_rate": hit_tan / len(bought),
            "fukusho_hit_rate": hit_fuku / len(bought),
            "tansho_recovery": pay_tan / total_inv_tan * 100,
            "fukusho_recovery": pay_fuku / total_inv_fuku * 100,
        })
    return pd.DataFrame(records)


def honmei_simulation(preds: pd.DataFrame, payouts: dict) -> dict:
    """本命馬 (各レースの pred_prob 最高) に単勝/複勝 100円購入"""
    inv_tan = 0
    inv_fuku = 0
    pay_tan = 0.0
    pay_fuku = 0.0
    hit_tan = 0
    hit_fuku = 0
    n = 0
    for rid, g in preds.groupby("race_id"):
        top = g.nlargest(1, "pred_prob").iloc[0]
        num = str(int(top["馬番"])) if pd.notna(top["馬番"]) else None
        if num is None:
            continue
        n += 1
        inv_tan += 100
        inv_fuku += 100
        if top["着順"] == 1:
            p = payouts.get((rid, "Tansho", num))
            if p:
                pay_tan += p
                hit_tan += 1
        if pd.notna(top["着順"]) and top["着順"] <= 3:
            p = payouts.get((rid, "Fukusho", num))
            if p:
                pay_fuku += p
                hit_fuku += 1
    return {
        "n_races": n,
        "tansho_hit_rate": hit_tan / n if n else 0.0,
        "fukusho_hit_rate": hit_fuku / n if n else 0.0,
        "tansho_recovery": pay_tan / inv_tan * 100 if inv_tan else 0.0,
        "fukusho_recovery": pay_fuku / inv_fuku * 100 if inv_fuku else 0.0,
        "tansho_invest": inv_tan,
        "tansho_payout": pay_tan,
        "fukusho_invest": inv_fuku,
        "fukusho_payout": pay_fuku,
    }


def umaren_simulation(preds: pd.DataFrame, payouts: dict) -> dict:
    """予測 top2 を馬連で購入 (1点 100円)"""
    inv = 0
    pay = 0.0
    hit = 0
    n = 0
    for rid, g in preds.groupby("race_id"):
        top2 = g.nlargest(2, "pred_prob")
        if len(top2) < 2:
            continue
        nums = [str(int(r["馬番"])) for _, r in top2.iterrows() if pd.notna(r["馬番"])]
        if len(nums) < 2:
            continue
        n += 1
        inv += 100
        a, b = sorted(int(x) for x in nums)
        combo1 = f"{a}-{b}"
        combo2 = f"{b}-{a}"
        p = payouts.get((rid, "Umaren", combo1)) or payouts.get((rid, "Umaren", combo2))
        if p:
            pay += p
            hit += 1
    return {
        "n_races": n,
        "hit_rate": hit / n if n else 0.0,
        "recovery": pay / inv * 100 if inv else 0.0,
        "invest": inv,
        "payout": pay,
    }


def umaren_box_top3(preds: pd.DataFrame, payouts: dict) -> dict:
    """予測 top3 を馬連ボックス購入 (3点 300円)"""
    inv = 0
    pay = 0.0
    hit_races = 0
    n = 0
    for rid, g in preds.groupby("race_id"):
        top3 = g.nlargest(3, "pred_prob")
        if len(top3) < 3:
            continue
        nums = sorted(int(r["馬番"]) for _, r in top3.iterrows() if pd.notna(r["馬番"]))
        if len(nums) < 3:
            continue
        n += 1
        inv += 300
        race_hit = False
        for i in range(3):
            for j in range(i + 1, 3):
                combo = f"{nums[i]}-{nums[j]}"
                combo_rev = f"{nums[j]}-{nums[i]}"
                p = payouts.get((rid, "Umaren", combo)) or payouts.get((rid, "Umaren", combo_rev))
                if p:
                    pay += p
                    race_hit = True
        if race_hit:
            hit_races += 1
    return {
        "n_races": n,
        "race_hit_rate": hit_races / n if n else 0.0,
        "recovery": pay / inv * 100 if inv else 0.0,
        "invest": inv,
        "payout": pay,
    }


def plot_recovery_curve(df: pd.DataFrame, out_path: Path):
    try:
        import japanize_matplotlib  # noqa
    except ImportError:
        pass
    fig, ax1 = plt.subplots(figsize=(11, 6))
    ax2 = ax1.twinx()

    ax1.plot(df["threshold"], df["tansho_recovery"], marker="o", color="tab:blue", label="単勝回収率")
    ax1.plot(df["threshold"], df["fukusho_recovery"], marker="s", color="tab:orange", label="複勝回収率")
    ax1.axhline(100, color="gray", linestyle="--", alpha=0.5)
    ax1.set_xlabel("予測確率の閾値")
    ax1.set_ylabel("回収率 (%)")
    ax1.legend(loc="upper left")
    ax1.grid(alpha=0.3)

    ax2.bar(df["threshold"], df["n_bets"], alpha=0.15, color="gray", width=0.02, label="購入点数")
    ax2.set_ylabel("購入点数", color="gray")
    ax2.legend(loc="upper right")

    ax1.set_title("ex08 閾値別回収率カーブ (2025 G1-G3)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close()


def main():
    preds = pd.read_parquet(EXP_DIR / "test_predictions.parquet")
    payouts_df = pd.read_parquet(DATA_DIR / "race_payouts.parquet")
    # レースの絞り込み (予測対象と払戻の積集合)
    payouts_df = payouts_df[payouts_df["race_id"].isin(preds["race_id"].unique())]

    print("=" * 60)
    print("ex08 回収率評価 (2025 G1-G3)")
    print("=" * 60)
    print(f"  予測対象レース: {preds['race_id'].nunique()}")
    print(f"  払戻データあり: {payouts_df['race_id'].nunique()}")
    print(f"  有効テストレース: {len(set(preds['race_id']) & set(payouts_df['race_id']))}")

    payouts = build_payout_lookup(payouts_df)

    # 1. 閾値別回収率
    print("\n--- 閾値別回収率 (単勝・複勝) ---")
    thresh_df = recovery_by_threshold(preds, payouts)
    print(f"  {'th':>5} {'#bets':>6} {'#races':>7} "
          f"{'単勝的中':>8} {'単勝回収':>8} {'複勝的中':>8} {'複勝回収':>8}")
    for _, row in thresh_df.iterrows():
        print(f"  {row['threshold']:>5.3f} {row['n_bets']:>6.0f} {row['n_races']:>7.0f} "
              f"{row['tansho_hit_rate']:>7.1%} {row['tansho_recovery']:>7.1f}% "
              f"{row['fukusho_hit_rate']:>7.1%} {row['fukusho_recovery']:>7.1f}%")

    # 2. 本命馬購入
    print("\n--- 本命馬購入 (各レース最高確率の1頭) ---")
    honmei = honmei_simulation(preds, payouts)
    print(f"  対象レース数: {honmei['n_races']}")
    print(f"  単勝的中率:   {honmei['tansho_hit_rate']:.1%}")
    print(f"  単勝回収率:   {honmei['tansho_recovery']:.1f}%  (投資 {honmei['tansho_invest']:,} / 回収 {honmei['tansho_payout']:,.0f})")
    print(f"  複勝的中率:   {honmei['fukusho_hit_rate']:.1%}")
    print(f"  複勝回収率:   {honmei['fukusho_recovery']:.1f}%  (投資 {honmei['fukusho_invest']:,} / 回収 {honmei['fukusho_payout']:,.0f})")

    # 3. 馬連 top2
    print("\n--- 馬連 (top2 買い) ---")
    um = umaren_simulation(preds, payouts)
    print(f"  対象レース数: {um['n_races']}")
    print(f"  的中率:       {um['hit_rate']:.1%}")
    print(f"  回収率:       {um['recovery']:.1f}%  (投資 {um['invest']:,} / 回収 {um['payout']:,.0f})")

    # 4. 馬連ボックス top3
    print("\n--- 馬連ボックス (top3 の3点) ---")
    ub = umaren_box_top3(preds, payouts)
    print(f"  対象レース数: {ub['n_races']}")
    print(f"  レース的中率: {ub['race_hit_rate']:.1%}")
    print(f"  回収率:       {ub['recovery']:.1f}%  (投資 {ub['invest']:,} / 回収 {ub['payout']:,.0f})")

    # 5. プロット
    plot_recovery_curve(thresh_df, EXP_DIR / "recovery_curve.png")
    print(f"\n→ 回収率カーブ: {EXP_DIR / 'recovery_curve.png'}")

    # 6. レポート
    report = EXP_DIR / "evaluation_report.txt"
    with open(report, "w") as f:
        f.write("=" * 60 + "\n")
        f.write("ex08 回収率評価レポート\n")
        f.write("=" * 60 + "\n\n")
        f.write(f"予測対象レース数: {preds['race_id'].nunique()}\n")
        f.write(f"払戻データ有効レース数: {len(set(preds['race_id']) & set(payouts_df['race_id']))}\n\n")
        f.write("--- 閾値別回収率 ---\n")
        f.write(thresh_df.to_string(index=False) + "\n\n")
        f.write("--- 本命馬購入 ---\n")
        for k, v in honmei.items():
            f.write(f"  {k}: {v}\n")
        f.write("\n--- 馬連 top2 ---\n")
        for k, v in um.items():
            f.write(f"  {k}: {v}\n")
        f.write("\n--- 馬連ボックス top3 ---\n")
        for k, v in ub.items():
            f.write(f"  {k}: {v}\n")
        # 最大回収率
        best_tan = thresh_df.nlargest(1, "tansho_recovery").iloc[0]
        best_fuku = thresh_df.nlargest(1, "fukusho_recovery").iloc[0]
        f.write("\n--- 最大回収率 ---\n")
        f.write(f"  単勝: th={best_tan['threshold']:.3f}, 回収={best_tan['tansho_recovery']:.1f}%, 点数={best_tan['n_bets']:.0f}\n")
        f.write(f"  複勝: th={best_fuku['threshold']:.3f}, 回収={best_fuku['fukusho_recovery']:.1f}%, 点数={best_fuku['n_bets']:.0f}\n")
    print(f"→ レポート: {report}")
    print("\n完了!")


if __name__ == "__main__":
    main()
