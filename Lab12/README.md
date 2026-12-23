# Lab 12 - Hourly Bicycle Demand Planner

Muhammad Abdullah (235133), CS-402L Data Science Lab

## User and decision
The user is a bicycle rental operator. Every hour they need to decide whether to arrange extra bicycles.

- Estimate: number of rentals in that hour.
- Alert: whether rentals reach 100 or more. I assumed 100 bicycles are available per hour (the scenario in the lab sheet).

A missed shortage costs more than an extra delivery in my view, because customers leave without a bicycle.

## Data
Bike Sharing Dataset (hourly), Hadi Fanaee-T and Joao Gama, Capital Bikeshare, Washington D.C., 2011-2012.
Source: https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset (CC BY 4.0). The file `hour.csv` goes in the project root, next to `train_model.py`.

| Input | Unit |
|---|---|
| Hour | 0 to 23 |
| Day of week, month | category |
| Holiday, working day | 0 or 1 (working day is worked out from day and holiday) |
| Weather | 1 to 4 (clear to heavy rain or snow) |
| Temperature | °C (dataset value x 41, as given in its Readme) |
| Humidity | % (dataset value x 100) |

Target: `cnt`, rentals per hour. I removed `casual` and `registered` because they add up to `cnt`. I also left out the record number, date, year, season (month covers it), feeling temperature (close to temperature) and wind speed (to keep the form short). Weather values are assumed to come from a forecast.

## Pandas findings
- 17379 rows, no missing values, no duplicated rows.
- 22 rows on 2011-03-10 have 0% humidity. This is not believable, so I treated the value as missing and filled it with the training median. The rows are kept because the rental counts are fine.
- Rows before cleaning 17379, after cleaning 17379.
- In training data, hours 1 to 5 almost never reach 100, while 17:00 reaches it 94% of the time. So hour is an important input. It does not rise in a straight line, so I one-hot encoded it.

## Split
The data is in time order, because we want to predict the future.

| Part | Rows | Dates | Below 100 | 100 or more |
|---|---|---|---|---|
| Train (60%) | 10427 | 2011-01-01 to 2012-03-15 | 4884 | 5543 |
| Validation (20%) | 3476 | 2012-03-15 to 2012-08-07 | 1015 | 2461 |
| Test (20%) | 3476 | 2012-08-07 to 2012-12-31 | 1111 | 2365 |

All preprocessing is inside the pipelines and fitted on training rows only.

## Regression

| Model | Validation MAE (rentals) | Test MAE (rentals) |
|---|---|---|
| Always predict training median (110) | 199.60 | 188.70 |
| Linear Regression | 114.57 | 116.55 |

Linear Regression is much better than the baseline, but an average error of about 117 rentals is large compared with a cutoff of 100.

## Classifiers
Primary metric: F2 score. It counts recall more than precision, because missing a shortage is the worse mistake.

| Classifier | Key settings | F2 | Recall | Precision | Trade-off |
|---|---|---|---|---|---|
| Logistic Regression | scaled, max_iter=2000 | 0.912 | 0.899 | 0.969 | Simple, but misses the most alerts |
| Decision Tree | depth 12, min leaf 10 | 0.939 | 0.935 | 0.958 | Fewest misses among the four, more false alerts |
| Random Forest | 200 trees, min leaf 3 | 0.933 | 0.921 | 0.985 | Accurate, larger model |
| SVM | RBF, C=1, scaled | 0.921 | 0.906 | 0.988 | Very few false alerts, more misses, slower |
| Always alert (reference) | no model | 0.924 | 1.000 | 0.708 | Never misses, but about 3 in 10 alerts are wrong |

I chose the **Decision Tree** because it has the highest F2 and recall of the four. Its lead is small. Always alerting also gets a high F2, because most validation hours are busy, but then the alert gives the operator no information.

## Test result (Decision Tree)
F2 0.891, recall 0.877, precision 0.953, accuracy 0.887

| | Predicted below | Predicted alert |
|---|---|---|
| Actually below | 1008 | 103 |
| Actually 100 or more | 291 | 2074 |

291 busy hours were missed. Recall is lower than in validation, so staff should not depend only on the alert.

## Run
Needs Python 3.11 or newer.

    python -m pip install -r requirements.txt
    python train_model.py
    python -m streamlit run app.py

Open the local URL shown in the terminal. Press Ctrl+C to stop.

## Checks
All valid cases use clear weather and no holiday.

| Case | Inputs | Expected | Actual | Direct Python |
|---|---|---|---|---|
| Below cutoff | 3:00, Tuesday, January, 8 °C, 60% | No alert | 0 rentals, no alert | -28.01, class 0 |
| At or above | 17:00, Wednesday, June, 25 °C, 50% | Alert | 377 rentals, alert | 376.73, class 1 |
| Invalid | hour 30, temperature "abc" | Both fields named, no result | Both errors shown, no result | not run |

![Below cutoff](screenshots/1_below_cutoff.png)
![Above cutoff](screenshots/2_above_cutoff.png)
![Invalid input](screenshots/3_invalid_input.png)

## Limitation
Linear Regression can give negative numbers (184 of the test rows). In the first check it gave -28, which the website shows as 0 with a note. So the estimate is weak for quiet night hours and should be checked by the operator. The data is also old and from one city, and does not include special events.

If the estimate and the alert disagree, it is because one model learned the number of rentals and the other learned only whether it reaches 100. The website keeps both and asks the user to check the forecast, local events and bicycles in stock.
