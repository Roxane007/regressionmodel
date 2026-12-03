"""Used-car sale price regression and auction buy/pass rules.

Fits a linear regression on 70% of the dealer's past sales, scores it against
the training-set average on the held-out 30%, then applies both decision rules
to the 40 auction lots. The auction lots are never used to fit the model.

Run from the project root:

    .venv/bin/python analysis.py
"""

import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parent / ".mplconfig"))
os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
OUTPUTS = ROOT / "outputs"

RANDOM_STATE = 42
TEST_SIZE = 0.30
RECONDITIONING_COST = 1500
SIGNIFICANCE = 0.05

FEATURE_COLUMNS = [
    "Mileage_K",
    "Age_Years",
    "Horsepower",
    "Accident_Yes",
    "Num_Owners",
]
OUTCOME = "Sale_Price"

FEATURE_MEANING = {
    "Mileage_K": "each additional 1,000 miles on the odometer",
    "Age_Years": "each additional year of age",
    "Horsepower": "each additional horsepower",
    "Accident_Yes": "a vehicle-history accident (versus no accident)",
    "Num_Owners": "each additional previous owner",
}


def load_sales(path: Path) -> pd.DataFrame:
    sales = pd.read_csv(path)
    sales["Accident_Yes"] = (sales["Accident"].str.strip().str.lower() == "yes").astype(int)
    return sales


def load_auction(path: Path) -> pd.DataFrame:
    lots = pd.read_csv(path)
    lots["Accident_Yes"] = (lots["Accident"].str.strip().str.lower() == "yes").astype(int)
    return lots


def fit_ols(train: pd.DataFrame, features: list[str]):
    y = train[OUTCOME]
    x = sm.add_constant(train[features], has_constant="add")
    return sm.OLS(y, x).fit()


def predict(model, frame: pd.DataFrame, features: list[str]) -> np.ndarray:
    x = sm.add_constant(frame[features], has_constant="add")
    x = x.reindex(columns=model.model.exog_names, fill_value=0)
    return np.asarray(model.predict(x))


def r2_score(actual: np.ndarray, predicted: np.ndarray) -> float:
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    ss_res = np.sum((actual - predicted) ** 2)
    ss_tot = np.sum((actual - actual.mean()) ** 2)
    return float(1 - ss_res / ss_tot)


def rmse(actual: np.ndarray, predicted: np.ndarray) -> float:
    return float(np.sqrt(np.mean((np.asarray(actual) - np.asarray(predicted)) ** 2)))


def decision_summary(name: str, buy: np.ndarray, later_sale: np.ndarray, auction_price: np.ndarray) -> dict:
    profit = later_sale - auction_price - RECONDITIONING_COST
    bought_profit = profit[buy]
    return {
        "rule": name,
        "cars_bought": int(buy.sum()),
        "cars_passed": int((~buy).sum()),
        "money_losing_buys": int((bought_profit < 0).sum()),
        "total_profit": float(bought_profit.sum()) if buy.any() else 0.0,
    }


def money(value: float) -> str:
    sign = "-" if value < 0 else ""
    return f"{sign}${abs(value):,.0f}"


def write_report(lines: list[str]) -> None:
    text = "\n".join(lines) + "\n"
    OUTPUTS.mkdir(parents=True, exist_ok=True)
    (OUTPUTS / "results.txt").write_text(text)
    print(text, end="")


def save_fit_chart(actual: np.ndarray, predicted: np.ndarray, baseline: float) -> None:
    OUTPUTS.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7.2, 5.4))
    ax.scatter(actual, predicted, color="#1f4e79", s=36, zorder=3, label="v1 prediction")
    low = min(actual.min(), predicted.min(), baseline) - 1000
    high = max(actual.max(), predicted.max(), baseline) + 1000
    ax.plot([low, high], [low, high], color="#666666", linewidth=1, label="perfect prediction")
    ax.axhline(baseline, color="#c45911", linewidth=1.2, linestyle="--", label="baseline (training average)")
    ax.set_xlim(low, high)
    ax.set_ylim(low, high)
    ax.set_xlabel("Actual sale price ($)")
    ax.set_ylabel("Predicted sale price ($)")
    ax.set_title("Test cars: predicted vs actual sale price")
    ax.legend(frameon=False)
    ax.ticklabel_format(style="plain")
    fig.tight_layout()
    fig.savefig(OUTPUTS / "test_predicted_vs_actual.png", dpi=150)
    plt.close(fig)


def main() -> None:
    sales = load_sales(DATA / "used_car_sales.csv")
    auction = load_auction(DATA / "auction_lots.csv")

    train, test = train_test_split(
        sales,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
    )
    train = train.reset_index(drop=True)
    test = test.reset_index(drop=True)

    full_features = FEATURE_COLUMNS.copy()
    full_model = fit_ols(train, full_features)

    weak = [
        name
        for name in full_features
        if full_model.pvalues[name] >= SIGNIFICANCE
    ]
    reduced_features = [name for name in full_features if name not in weak]
    reduced_model = fit_ols(train, reduced_features) if weak else None

    if reduced_model is not None and reduced_model.rsquared_adj >= full_model.rsquared_adj:
        chosen_name = "reduced"
        chosen_features = reduced_features
        chosen_model = reduced_model
        choice_reason = (
            "The reduced model drops every training feature with p >= "
            f"{SIGNIFICANCE:.2f}. Its adjusted R² is at least as high as the "
            "full model, so those features do not earn their place."
        )
    else:
        chosen_name = "full"
        chosen_features = full_features
        chosen_model = full_model
        if reduced_model is None:
            choice_reason = (
                "Every feature in the full model has p < "
                f"{SIGNIFICANCE:.2f} on the training set, so each one earns its place."
            )
        else:
            choice_reason = (
                "A reduced model was fit without the weak features, but its "
                "adjusted R² is lower than the full model, so the full model is the one to hand over."
            )

    baseline_price = float(train[OUTCOME].mean())
    test_actual = test[OUTCOME].to_numpy(dtype=float)
    test_v1 = predict(chosen_model, test, chosen_features)
    test_baseline = np.full(len(test), baseline_price)

    baseline_test = {
        "r2": r2_score(test_actual, test_baseline),
        "rmse": rmse(test_actual, test_baseline),
    }
    v1_test = {
        "r2": r2_score(test_actual, test_v1),
        "rmse": rmse(test_actual, test_v1),
    }

    auction_v1 = predict(chosen_model, auction, chosen_features)
    auction_price = auction["Auction_Price"].to_numpy(dtype=float)
    later_sale = auction["Later_Sale_Price"].to_numpy(dtype=float)
    buy_v1 = auction_price + RECONDITIONING_COST < auction_v1
    buy_baseline = auction_price + RECONDITIONING_COST < baseline_price
    baseline_decision = decision_summary("baseline", buy_baseline, later_sale, auction_price)
    v1_decision = decision_summary("v1", buy_v1, later_sale, auction_price)

    OUTPUTS.mkdir(parents=True, exist_ok=True)
    lot_decisions = auction[["Lot", "Auction_Price", "Later_Sale_Price"]].copy()
    lot_decisions["Predicted_Sale_Price"] = auction_v1
    lot_decisions["Baseline_Decision"] = np.where(buy_baseline, "buy", "pass")
    lot_decisions["V1_Decision"] = np.where(buy_v1, "buy", "pass")
    lot_decisions["Profit_If_Bought"] = later_sale - auction_price - RECONDITIONING_COST
    lot_decisions.to_csv(OUTPUTS / "auction_decisions.csv", index=False)

    save_fit_chart(test_actual, test_v1, baseline_price)

    lines = [
        "Used car prices: dealer buy decision",
        "",
        "Data",
        f"  Sales file: data/used_car_sales.csv ({len(sales)} cars sold in the last year).",
        f"  Auction file: data/auction_lots.csv ({len(auction)} lots). Not used to fit the model.",
        f"  Split: {len(train)} training cars ({1 - TEST_SIZE:.0%}), {len(test)} test cars ({TEST_SIZE:.0%}).",
        f"  Random split seed: {RANDOM_STATE}.",
        f"  Reconditioning and lot cost: {money(RECONDITIONING_COST)} per car.",
        "",
        "Full training model",
        f"  Outcome: {OUTCOME}",
        f"  Features: {', '.join(full_features)}",
        f"  Adjusted R²: {full_model.rsquared_adj:.4f}",
        f"  R²: {full_model.rsquared:.4f}",
        "  Coefficients (dollars):",
    ]
    for name in ["const", *full_features]:
        lines.append(
            f"    {name:14} {full_model.params[name]:10.2f}   p={full_model.pvalues[name]:.4g}"
        )
    lines += [
        "",
        "What the coefficients mean",
        f"  Intercept: a car with the zero point of every feature is predicted at {money(full_model.params['const'])}.",
        "  Each slope is the change in predicted lot sale price associated with:",
    ]
    for name in full_features:
        direction = "higher" if full_model.params[name] >= 0 else "lower"
        lines.append(
            f"    {name}: {money(full_model.params[name])} {direction} for {FEATURE_MEANING[name]} "
            f"(p={full_model.pvalues[name]:.4g})."
        )
    if weak:
        lines.append(f"  Features that do not clear p < {SIGNIFICANCE:.2f}: {', '.join(weak)}.")
    else:
        lines.append(f"  Every feature clears p < {SIGNIFICANCE:.2f}.")

    lines += ["", "Reduced training model"]
    if reduced_model is None:
        lines.append("  Not fit. No feature failed the p-value screen.")
    else:
        lines.append(f"  Features: {', '.join(reduced_features)}")
        lines.append(f"  Adjusted R²: {reduced_model.rsquared_adj:.4f}")
        lines.append(f"  R²: {reduced_model.rsquared:.4f}")
        lines.append("  Coefficients (dollars):")
        for name in ["const", *reduced_features]:
            lines.append(
                f"    {name:14} {reduced_model.params[name]:10.2f}   p={reduced_model.pvalues[name]:.4g}"
            )

    lines += [
        "",
        "Model handed over as v1",
        f"  Version: {chosen_name}",
        f"  Features: {', '.join(chosen_features)}",
        f"  Training adjusted R²: {chosen_model.rsquared_adj:.4f}",
        f"  Why: {choice_reason}",
        "",
        "Fit on test cars the model never saw",
        f"  Baseline (training average {money(baseline_price)} for every car)",
        f"    R²: {baseline_test['r2']:.4f}",
        f"    Typical error (RMSE): {money(baseline_test['rmse'])}",
        "  v1",
        f"    R²: {v1_test['r2']:.4f}",
        f"    Typical error (RMSE): {money(v1_test['rmse'])}",
        "  Chart: outputs/test_predicted_vs_actual.png",
        "",
        "Auction decision rule",
        "  Buy if auction price + $1,500 is below the predicted sale price; otherwise pass.",
        "  Profit on a purchased car is later sale price - auction price - $1,500.",
        f"  Baseline buys when auction price + $1,500 is below {money(baseline_price)}.",
        "",
        "Auction results (40 lots)",
        (
            f"  Baseline: bought {baseline_decision['cars_bought']}, "
            f"money-losing buys {baseline_decision['money_losing_buys']}, "
            f"total profit {money(baseline_decision['total_profit'])}."
        ),
        (
            f"  v1: bought {v1_decision['cars_bought']}, "
            f"money-losing buys {v1_decision['money_losing_buys']}, "
            f"total profit {money(v1_decision['total_profit'])}."
        ),
        (
            f"  Difference (v1 minus baseline): "
            f"{money(v1_decision['total_profit'] - baseline_decision['total_profit'])}."
        ),
        "  Lot-level decisions: outputs/auction_decisions.csv",
    ]
    write_report(lines)


if __name__ == "__main__":
    main()
