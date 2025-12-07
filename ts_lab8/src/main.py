from pathlib import Path
import pandas as pd
from sklearn.linear_model import LinearRegression
import matplotlib.pyplot as plt

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "output"
PLOTS_DIR = OUTPUT_DIR / "plots"
TABLES_DIR = OUTPUT_DIR / "tables"
FILES_DIR = OUTPUT_DIR / "files"

PLOTS_DIR.mkdir(parents=True, exist_ok=True)
TABLES_DIR.mkdir(parents=True, exist_ok=True)
FILES_DIR.mkdir(parents=True, exist_ok=True)

FILE_PARAMS = DATA_DIR / "Pr_1.xls"


def load_raw_data() -> pd.DataFrame:
    df = pd.read_excel(FILE_PARAMS)
    df.columns = [str(c).strip() for c in df.columns]
    return df


def initial_analysis(df: pd.DataFrame) -> None:
    info_df = pd.DataFrame(
        {"rows": [len(df)], "columns": [len(df.columns)], "na_total": [int(df.isna().sum().sum())]}
    )
    info_df.to_csv(TABLES_DIR / "general_info.csv", index=False)

    df.describe(include="all").transpose().to_csv(TABLES_DIR / "describe_full.csv")

    na_df = df.isna().sum().reset_index()
    na_df.columns = ["column", "na_count"]
    na_df.to_csv(TABLES_DIR / "na_by_column.csv", index=False)


def compute_effectiveness(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    qty_col = "КільКість реалізацій"
    price_col = "Ціна реализації"
    cost_col = "Собівартість одиниці"
    region_col = "Регіон"

    df["sales"] = df[qty_col] * df[price_col]
    df["cost_total"] = df[qty_col] * df[cost_col]
    df["profit"] = df["sales"] - df["cost_total"]

    df.groupby(region_col)[["sales", "profit"]].sum().reset_index().to_csv(
        TABLES_DIR / "effectiveness_by_region.csv", index=False
    )

    return df


def build_profit_trend_model(df: pd.DataFrame) -> pd.DataFrame:
    region_col = "Регіон"
    period_col = "Місяц"

    profit_dyn = df.groupby([region_col, period_col])["profit"].sum().reset_index()
    profit_dyn = profit_dyn.sort_values([region_col, period_col]).copy()

    models = []
    for region, sub in profit_dyn.groupby(region_col):
        sub = sub.reset_index(drop=True)
        sub["t"] = range(len(sub))
        X = sub[["t"]].values
        y = sub["profit"].values

        if len(sub) >= 2:
            lr = LinearRegression()
            lr.fit(X, y)
            a = float(lr.intercept_)
            b = float(lr.coef_[0])
            r2 = float(lr.score(X, y))
        else:
            a = float(sub["profit"].iloc[0])
            b = 0.0
            r2 = 0.0

        models.append(
            {
                region_col: region,
                "a_intercept": a,
                "b_slope": b,
                "r2": r2,
                "n_periods": len(sub),
            }
        )

    pd.DataFrame(models).to_csv(TABLES_DIR / "profit_trend_models.csv", index=False)
    return profit_dyn


def save_outputs(profit_dyn: pd.DataFrame) -> None:
    region_col = "Регіон"
    period_col = "Місяц"

    profit_dyn.to_csv(TABLES_DIR / "profit_dynamics_by_region_period.csv", index=False)

    agg = profit_dyn.groupby(region_col)["profit"].agg(["min", "max", "mean"]).reset_index()
    agg.to_csv(FILES_DIR / "profit_summary_by_region.csv", index=False)

    plt.figure(figsize=(10, 6))
    for region, sub in profit_dyn.groupby(region_col):
        plt.plot(sub[period_col], sub["profit"], marker="o", label=str(region))
    plt.xlabel("Місяц")
    plt.ylabel("Прибуток")
    plt.title("Динаміка зміни прибутку за регіонами")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "profit_dynamics_by_region.png", dpi=150)
    plt.close()


def main() -> None:
    df = load_raw_data()
    initial_analysis(df)
    df_eff = compute_effectiveness(df)
    profit_dyn = build_profit_trend_model(df_eff)
    save_outputs(profit_dyn)


if __name__ == "__main__":
    main()
