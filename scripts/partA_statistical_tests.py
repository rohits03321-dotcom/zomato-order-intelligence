
import pandas as pd
import numpy as np
from pathlib import Path
from scipy import stats

# ==========================================
# PART A - TASK 8: HYPOTHESIS TESTING
# Training data only
# ==========================================

DATA_PATH = Path("data/train_imputed.csv")
REPORT_PATH = Path("reports/partA_hypothesis_tests.md")

ALPHA = 0.05
RANDOM_SEED = 42

# 1. Load imputed training dataset
df = pd.read_csv(DATA_PATH)

assert len(df) == 9568
assert df[
    ["delivery_time_min", "city", "weather",
     "payment_mode", "cancelled"]
].notna().all().all()

print("TRAINING DATA:", df.shape)
print("Using training data only.")

results = []

def add_result(title, content):
    results.append(f"\n## {title}\n\n{content}\n")


# ==========================================
# TEST 1: WEATHER NORMALITY + COMPARISON
# ==========================================

clear = df.loc[
    df["weather"] == "clear", "delivery_time_min"
].to_numpy()

rain = df.loc[
    df["weather"] == "rain", "delivery_time_min"
].to_numpy()

assert len(clear) >= 500
assert len(rain) >= 500

rng = np.random.default_rng(RANDOM_SEED)

clear_sample = rng.choice(clear, size=500, replace=False)
rain_sample = rng.choice(rain, size=500, replace=False)

shapiro_clear = stats.shapiro(clear_sample)
shapiro_rain = stats.shapiro(rain_sample)

clear_normal = shapiro_clear.pvalue > ALPHA
rain_normal = shapiro_rain.pvalue > ALPHA

if clear_normal and rain_normal:
    test1 = stats.ttest_ind(
        clear, rain, equal_var=True
    )
    test1_name = "Independent two-sample t-test"
    test1_h0 = "Mean delivery time is equal in clear and rain weather."
    test1_h1 = "Mean delivery time differs between clear and rain weather."
else:
    test1 = stats.mannwhitneyu(
        clear, rain, alternative="two-sided"
    )
    test1_name = "Mann-Whitney U test"
    test1_h0 = "Delivery-time distributions are equal for clear and rain weather."
    test1_h1 = "Delivery-time distributions differ between clear and rain weather."

decision1 = (
    "Reject H0."
    if test1.pvalue < ALPHA
    else "Fail to reject H0."
)

business1 = (
    "There is statistically significant evidence of a difference "
    "between clear-weather and rain-weather delivery times."
    if test1.pvalue < ALPHA
    else
    "There is insufficient statistical evidence of a difference "
    "between clear-weather and rain-weather delivery times."
)

print("\nTEST 1: WEATHER COMPARISON")
print("Clear Shapiro p-value:", shapiro_clear.pvalue)
print("Rain Shapiro p-value:", shapiro_rain.pvalue)
print("Selected test:", test1_name)
print("Statistic:", test1.statistic)
print("P-value:", test1.pvalue)

add_result(
    "1. Weather Normality and Delivery-Time Comparison",
    f"""
**Normality check:** Shapiro-Wilk test on random samples of 500 rows
from each weather group.

| Group | Sample size | Shapiro statistic | P-value | Normality decision |
|---|---:|---:|---:|---|
| Clear | 500 | {shapiro_clear.statistic:.6f} | {shapiro_clear.pvalue:.6g} | {"Looks normal (fail to reject normality)" if clear_normal else "Evidence against normality"} |
| Rain | 500 | {shapiro_rain.statistic:.6f} | {shapiro_rain.pvalue:.6g} | {"Looks normal (fail to reject normality)" if rain_normal else "Evidence against normality"} |

**Why this test was selected:** {"Both samples have Shapiro p-values above 0.05, so an independent two-sample t-test was selected." if clear_normal and rain_normal else "At least one sample has a Shapiro p-value at or below 0.05, so the non-parametric Mann-Whitney U test was selected."}

- **H0:** {test1_h0}
- **H1:** {test1_h1}
- **Selected test:** {test1_name}
- **Test statistic:** {test1.statistic:.6f}
- **P-value:** {test1.pvalue:.6g}
- **Significance level:** 0.05
- **Decision:** {decision1}

**Business conclusion:** {business1}
"""
)


# ==========================================
# TEST 2: DELIVERY TIME ACROSS FIVE CITIES
# ==========================================

city_groups = [
    group["delivery_time_min"].to_numpy()
    for _, group in df.groupby("city")
]

assert len(city_groups) == 5

if clear_normal and rain_normal:
    test2 = stats.f_oneway(*city_groups)
    test2_name = "One-way ANOVA"
    test2_h0 = "Mean delivery time is equal across all five cities."
    test2_h1 = "At least one city's mean delivery time differs."
    business2 = (
        "At least one city has a statistically different mean delivery time."
        if test2.pvalue < ALPHA
        else
        "There is insufficient evidence that mean delivery time differs across the five cities."
    )
else:
    test2 = stats.kruskal(*city_groups)
    test2_name = "Kruskal-Wallis test"
    test2_h0 = "Delivery-time distributions are equal across the five cities."
    test2_h1 = "At least one city's delivery-time distribution differs."
    business2 = (
        "At least one city has a statistically different delivery-time distribution."
        if test2.pvalue < ALPHA
        else
        "There is insufficient evidence that delivery-time distributions differ across the five cities."
    )

decision2 = (
    "Reject H0."
    if test2.pvalue < ALPHA
    else "Fail to reject H0."
)

print("\nTEST 2: CITY COMPARISON")
print("Selected test:", test2_name)
print("Statistic:", test2.statistic)
print("P-value:", test2.pvalue)

add_result(
    "2. Delivery-Time Comparison Across Five Cities",
    f"""
- **H0:** {test2_h0}
- **H1:** {test2_h1}
- **Selected test:** {test2_name}
- **Test statistic:** {test2.statistic:.6f}
- **P-value:** {test2.pvalue:.6g}
- **Significance level:** 0.05
- **Decision:** {decision2}

**Business conclusion:** {business2}

The choice between ANOVA and Kruskal-Wallis follows the normality
decision from Test 1, as specified in the assignment.
"""
)


# ==========================================
# TEST 3: PAYMENT MODE AND CANCELLATION
# ==========================================

observed = pd.crosstab(
    df["payment_mode"],
    df["cancelled"]
)

chi2, p_value, dof, expected = stats.chi2_contingency(
    observed
)

expected_df = pd.DataFrame(
    expected,
    index=observed.index,
    columns=observed.columns
)

decision3 = (
    "Reject H0."
    if p_value < ALPHA
    else "Fail to reject H0."
)

business3 = (
    "Payment mode and cancellation are statistically associated."
    if p_value < ALPHA
    else
    "There is insufficient evidence of an association between payment mode and cancellation."
)

print("\nTEST 3: PAYMENT MODE AND CANCELLATION")
print("Chi-square statistic:", chi2)
print("Degrees of freedom:", dof)
print("P-value:", p_value)

add_result(
    "3. Payment Mode and Cancellation Independence",
    f"""
- **H0:** Payment mode and cancellation are independent.
- **H1:** Payment mode and cancellation are associated.
- **Test:** Chi-square test of independence
- **Chi-square statistic:** {chi2:.6f}
- **Degrees of freedom:** {dof}
- **P-value:** {p_value:.6g}
- **Significance level:** 0.05
- **Decision:** {decision3}

**Observed frequency table:**

{observed.to_markdown()}

**Expected frequency table:**

{expected_df.to_markdown(floatfmt=".3f")}

**Business conclusion:** {business3}

A significant association does not prove that payment mode causes
cancellation because other factors may influence both variables.
"""
)


# ==========================================
# TEST 4: 95% CONFIDENCE INTERVAL
# ==========================================

delivery = df["delivery_time_min"]

n = len(delivery)
sample_mean = delivery.mean()
sample_std = delivery.std(ddof=1)

margin_error = 1.96 * sample_std / np.sqrt(n)

ci_lower = sample_mean - margin_error
ci_upper = sample_mean + margin_error

print("\nTEST 4: 95% CONFIDENCE INTERVAL")
print("Sample size:", n)
print("Mean:", sample_mean)
print("Standard deviation:", sample_std)
print("95% CI:", ci_lower, "to", ci_upper)

add_result(
    "4. 95% Confidence Interval and Type I / Type II Errors",
    f"""
- **Sample size (n):** {n}
- **Sample mean:** {sample_mean:.6f} minutes
- **Sample standard deviation (s):** {sample_std:.6f}
- **Margin of error:** {margin_error:.6f}
- **95% confidence interval:** [{ci_lower:.6f}, {ci_upper:.6f}] minutes

**Interpretation:** If we repeatedly took samples and calculated
intervals using this method, approximately 95% of those intervals
would contain the true population mean delivery time.

**Type I error for Test 1:** Concluding that clear and rain weather
have different delivery times when in reality their population
delivery times do not differ.

**Type II error for Test 1:** Failing to detect a real difference
between clear-weather and rain-weather delivery times.
"""
)


# ==========================================
# SAVE FINAL REPORT
# ==========================================

header = """# Part A — Statistical Hypothesis Testing

All statistical tests and estimates below use only
`data/train_imputed.csv`. The held-out test dataset was not used.

**Significance level:** 0.05

"""

REPORT_PATH.parent.mkdir(exist_ok=True)

REPORT_PATH.write_text(
    header + "\n".join(results),
    encoding="utf-8"
)

print("\nSTATISTICAL REPORT SAVED:", REPORT_PATH)
print("\nTASK 8 STATISTICAL TESTING COMPLETED!")
