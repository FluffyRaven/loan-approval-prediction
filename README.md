# Loan Approval Prediction (Kaggle Playground S4E10)

I predict `loan_status` for loan applicants from tabular data about the person and the loan, using boosted decision trees (XGBoost), for the [Kaggle Playground Series S4E10](https://www.kaggle.com/competitions/playground-series-s4e10) competition.

## Overview

For the Kaggle Playground Series S4E10 competition, I built a model that predicts `loan_status` for loan applicants from 11 features about the person and the loan. I scored it with ROC AUC. I cleaned the 58,642 rows. After that, I compared logistic regression and XGBoost. XGBoost did better on the validation set. So I chose it as my final model. On my own held-out test set it got an AUC of 0.960, compared to 0.894 for logistic regression. On Kaggle's test set it scored 0.95711. Thus my rank was about 1,505 out of 3,858 (roughly the top 40%), and the top scorer had a score of 0.969.

## Data

- **Type:** one table (CSV). Each row is one loan application. The input is 11 features (7 numerical, 4 categorical) and the output is `loan_status`, which is 0 or 1.
- **Size:** `train.csv` has 58,645 rows and 13 columns (an `id`, 11 features and the target). `test.csv` has 39,098 rows without the target.
- **Split:** I split the labeled data into 70% training, 15% validation and 15% test. The validation set was used to choose between models and the test set was used only once, for the final score.

| Feature | Type | Values |
|---|---|---|
| person_age | numerical | 20 to 123 (one bad value, see below) |
| person_income | numerical | 4,200 to 1,900,000 |
| person_home_ownership | categorical | RENT, MORTGAGE, OWN, OTHER |
| person_emp_length | numerical | 0 to 123 years (two bad values) |
| loan_intent | categorical | EDUCATION, MEDICAL, PERSONAL, VENTURE, DEBTCONSOLIDATION, HOMEIMPROVEMENT |
| loan_grade | categorical, ordered | A (best) to G (worst) |
| loan_amnt | numerical | 500 to 35,000 |
| loan_int_rate | numerical | 5.42% to 23.22% |
| loan_percent_income | numerical | 0 to 0.83 (loan amount divided by income) |
| cb_person_default_on_file | categorical | Y / N (defaulted before?) |
| cb_person_cred_hist_length | numerical | 2 to 30 years |
| loan_status | target | 0 (86%), 1 (14%) |

### Cleaning

There were no missing values and no duplicate rows. Three rows had weird values: one applicant aged 123 and two with 123 years of employment. That's 3 rows out of 58,645, so I just dropped them.

### Visualization

![Feature histograms by class](figures/histograms.png)

`loan_percent_income` and `loan_int_rate` separate the classes best: class 1 is concentrated at high values of both. `person_age` and `cb_person_cred_hist_length` look almost the same for both classes, so they are not that important (at least, to me).

For the categorical features I looked at the fraction of class 1 in each category. The strongest one is `loan_grade`:

| loan_grade | A | B | C | D | E | F | G |
|---|---|---|---|---|---|---|---|
| fraction with loan_status = 1 | 4.9% | 10.2% | 13.5% | 59.3% | 62.5% | 61.1% | 81.8% |
| rows | 20,984 | 20,398 | 11,036 | 5,033 | 1,009 | 149 | 33 |

Home ownership also matters (22% for renters, 6% for mortgages, 1.4% for owners), and so does a past default (30% vs 11.5%). Grade G and home ownership "OTHER" have very few rows (33 and 89), so their percentages aren't reliable.

### Preprocessing

- Dropped `id`, since it's just a row number.
- `loan_grade` has a real order, so I mapped A-G to 0-6.
- `cb_person_default_on_file` became 1 for Y and 0 for N.
- `person_home_ownership` and `loan_intent` have no order, so I one-hot encoded them (one 0/1 column per category). That gives 19 input columns.
- For logistic regression I standardized the numerical features using the training set's mean and standard deviation; XGBoost doesn't need scaling.

## Problem formulation and training

- **Input:** the 19 encoded features. **Output:** the probability that `loan_status = 1`.
- **Metric:** ROC AUC, the same as the competition. I didn't use accuracy, because a model that always predicts 0 would easily be 86% accurate.
- **Models:**
  - Logistic regression (scikit-learn) as a simple baseline.
  - XGBoost with 600 trees, learning rate 0.05, max depth 5, and each tree using a random 80% of the rows and of the columns. I didn't tune these. they are just reasonable starting values.
- The training just took a few seconds on my laptop (Macbook Air M4 base version)

During training XGBoost recorded the AUC on the training and validation sets after every tree:

![XGBoost training curve](figures/training_curve.png)

The validation AUC rises very fast and levels off after about 400 trees. The training AUC keeps going up, so the model fits the training data better than new data, but the validation AUC never drops, so it isn't overfitting badly.

## Results

![ROC curves on the validation set](figures/roc_curves.png)

| Model | Validation AUC | Test AUC |
|---|---|---|
| Logistic regression | 0.897 | 0.894 |
| XGBoost | 0.957 | 0.960 |

| Kaggle (XGBoost) | Score |
|---|---|
| Private leaderboard | 0.95711 (about rank 1,505 of 3,858) |
| Public leaderboard | 0.95795 |
| Top private score | 0.96938 |

XGBoost definitely better than the baseline, and its test AUC is close to its validation AUC.

![XGBoost feature importance](figures/feature_importance.png)

The features XGBoost relies on most are `loan_grade`, renting, and `loan_percent_income`, which seems correct based on the histograms and the tables. I thought that `loan_int_rate` would also rank higher based on the histogram, but apparently the model didn't really rely on it.

## Conclusions

Boosted trees work much better than logistic regression on this data (AUC 0.96 vs 0.89). My untuned XGBoost model got within about 0.012 AUC of the top of the leaderboard.

## Future work

- Tune XGBoost's settings (number of trees, depth, learning rate) instead of using starting values.
- Use early stopping, since the validation AUC stopped improving after about 400 trees.
- Try other boosted-tree libraries, and average several models.

## How to reproduce my results

1. Download the data from the [competition's Data page](https://www.kaggle.com/competitions/playground-series-s4e10/data) and unzip it into a `data/` folder in this repository.
2. Install the packages: `pip install -r requirements.txt` (on a Mac, XGBoost also needs `brew install libomp`).
3. Run `loan_approval.ipynb` from top to bottom. It makes the plots in `figures/` and writes `data/submission.csv` for Kaggle.

## Files

- `loan_approval.ipynb`: the whole project: first look, cleaning, visualization, preprocessing, models, results and the Kaggle submission.
- `figures/`: the plots used in this README, created by the notebook.
- `requirements.txt`: the Python packages needed.
- `data/` (not in the repository): the Kaggle CSV files and my submission.

## Software

Python 3.9, pandas, NumPy, Matplotlib, scikit-learn and XGBoost.

I used Claude (an AI assistant) to help write and debug the code. I also used it to format this readme file (adding the links and converting the data I provided into tables) and add the citations. I checked the results and can explain each step.

## Citations

- Kaggle. Loan Approval Prediction, Playground Series Season 4 Episode 10, 2024. https://www.kaggle.com/competitions/playground-series-s4e10
- Chen and Guestrin. XGBoost: A Scalable Tree Boosting System. KDD 2016.
- Pedregosa et al. Scikit-learn: Machine Learning in Python. JMLR 12, 2011.
