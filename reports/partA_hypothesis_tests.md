# Part A — Statistical Hypothesis Testing

All statistical tests and estimates below use only
`data/train_imputed.csv`. The held-out test dataset was not used.

**Significance level:** 0.05


## 1. Weather Normality and Delivery-Time Comparison


**Normality check:** Shapiro-Wilk test on random samples of 500 rows
from each weather group.

| Group | Sample size | Shapiro statistic | P-value | Normality decision |
|---|---:|---:|---:|---|
| Clear | 500 | 0.961879 | 4.31397e-10 | Evidence against normality |
| Rain | 500 | 0.976336 | 3.0709e-07 | Evidence against normality |

**Why this test was selected:** At least one sample has a Shapiro p-value at or below 0.05, so the non-parametric Mann-Whitney U test was selected.

- **H0:** Delivery-time distributions are equal for clear and rain weather.
- **H1:** Delivery-time distributions differ between clear and rain weather.
- **Selected test:** Mann-Whitney U test
- **Test statistic:** 5216525.000000
- **P-value:** 3.26992e-65
- **Significance level:** 0.05
- **Decision:** Reject H0.

**Business conclusion:** There is statistically significant evidence of a difference between clear-weather and rain-weather delivery times.



## 2. Delivery-Time Comparison Across Five Cities


- **H0:** Delivery-time distributions are equal across the five cities.
- **H1:** At least one city's delivery-time distribution differs.
- **Selected test:** Kruskal-Wallis test
- **Test statistic:** 2.993592
- **P-value:** 0.558898
- **Significance level:** 0.05
- **Decision:** Fail to reject H0.

**Business conclusion:** There is insufficient evidence that delivery-time distributions differ across the five cities.

The choice between ANOVA and Kruskal-Wallis follows the normality
decision from Test 1, as specified in the assignment.



## 3. Payment Mode and Cancellation Independence


- **H0:** Payment mode and cancellation are independent.
- **H1:** Payment mode and cancellation are associated.
- **Test:** Chi-square test of independence
- **Chi-square statistic:** 182.224912
- **Degrees of freedom:** 3
- **P-value:** 2.91723e-39
- **Significance level:** 0.05
- **Decision:** Reject H0.

**Observed frequency table:**

| payment_mode   |    0 |   1 |
|:---------------|-----:|----:|
| card           | 1841 |  96 |
| cod            | 1574 | 247 |
| upi            | 4653 | 245 |
| wallet         |  874 |  38 |

**Expected frequency table:**

| payment_mode   |        0 |       1 |
|:---------------|---------:|--------:|
| card           | 1810.269 | 126.731 |
| cod            | 1701.858 | 119.142 |
| upi            | 4577.541 | 320.459 |
| wallet         |  852.331 |  59.669 |

**Business conclusion:** Payment mode and cancellation are statistically associated.

A significant association does not prove that payment mode causes
cancellation because other factors may influence both variables.



## 4. 95% Confidence Interval and Type I / Type II Errors


- **Sample size (n):** 9568
- **Sample mean:** 53.916607 minutes
- **Sample standard deviation (s):** 14.557477
- **Margin of error:** 0.291697
- **95% confidence interval:** [53.624911, 54.208304] minutes

**Interpretation:** If we repeatedly took samples and calculated
intervals using this method, approximately 95% of those intervals
would contain the true population mean delivery time.

**Type I error for Test 1:** Concluding that clear and rain weather
have different delivery times when in reality their population
delivery times do not differ.

**Type II error for Test 1:** Failing to detect a real difference
between clear-weather and rain-weather delivery times.
