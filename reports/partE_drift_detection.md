# Part E - Drift Detection

## Method

- Training data is the reference distribution.
- Numeric features use a two-sample KS test and PSI.
- PSI uses 10 reference quantile bins for continuous features.
- Missing numeric values are retained as a separate PSI bin.
- Discrete features use category-based PSI.
- Weather uses categorical PSI, including missing values.
- PSI interpretation: below 0.1 = no significant drift; 0.1 to below 0.2 = moderate drift; 0.2 or above = significant drift.

## Normal comparison: Train vs Test

            comparison         feature  KS statistic  KS p-value      PSI       interpretation
Train vs Test (normal)           items      0.008048    0.999620 0.008884 No significant drift
Train vs Test (normal) order_value_inr      0.013273    0.886114 0.001771 No significant drift
Train vs Test (normal)     distance_km      0.014177    0.847073 0.002610 No significant drift
Train vs Test (normal)   prep_time_min      0.014361    0.832381 0.002428 No significant drift
Train vs Test (normal)      rider_load      0.004769    1.000000 0.000993 No significant drift
Train vs Test (normal)      promo_used      0.008048    0.999620 0.000308 No significant drift
Train vs Test (normal)         weather           NaN         NaN 0.000682 No significant drift

## Artificial drift comparison

- Added 4 km to every non-missing test distance.
- Set weather to heavy_rain for 598 of 2392 test rows (25% selection, seed 42).

                      comparison         feature  KS statistic    KS p-value      PSI       interpretation
Train vs Test (artificial drift)           items      0.008048  9.996197e-01 0.008884 No significant drift
Train vs Test (artificial drift) order_value_inr      0.013273  8.861136e-01 0.001771 No significant drift
Train vs Test (artificial drift)     distance_km      0.617845 3.409053e-321 4.685087    Significant drift
Train vs Test (artificial drift)   prep_time_min      0.014361  8.323813e-01 0.002428 No significant drift
Train vs Test (artificial drift)      rider_load      0.004769  1.000000e+00 0.000993 No significant drift
Train vs Test (artificial drift)      promo_used      0.008048  9.996197e-01 0.000308 No significant drift
Train vs Test (artificial drift)         weather           NaN           NaN 0.390384    Significant drift

## Interpretation

The normal comparison estimates distribution differences between the training and held-out test samples. The artificial comparison checks whether the monitoring method detects deliberately introduced changes in distance and weather.

KS p-values are sensitive to sample size and should be interpreted alongside the KS statistic and PSI rather than used alone.

## Retraining rule

Investigate and monitor a feature when PSI reaches 0.1 or higher. Consider retraining only after significant drift (PSI at least 0.2) is sustained and confirmed with data-quality checks and model performance or business-impact evidence; validate the candidate model before deployment.
