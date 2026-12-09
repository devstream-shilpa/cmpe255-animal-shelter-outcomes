# Who Gets a Second Chance? Outcomes at the Long Beach Animal Shelter, 2017-2024

**CMPE 255 Data Mining, San Jose State University** · Shilpa Suresh Kumar

An end-to-end data mining project on about 30,000 real shelter records: data cleaning, exploratory analysis, six research questions, and a machine learning model that predicts, **on the day an animal arrives**, whether it will leave the shelter alive.

![Key insights at a glance](images/key_insights.png)

## Highlights

- **Health at intake is the strongest signal.** 95% of healthy animals leave alive, compared with 22% of severely ill animals.
- **Adoption tripled after COVID.** Intakes fell 62% from 2017 to 2021, and adoption grew from 10.5% to 34.4% of all outcomes.
- **Caught a data leakage problem.** Two features that are recorded *during* the stay inflated the model's ROC-AUC from 0.873 to 0.912. Removing them gives an honest model.
- **A practical early-warning list.** Reviewing the 20% highest-risk animals at intake would reach 64% of the animals that did not survive.

## Contents

| Path | Description |
|---|---|
| [`notebooks/CMPE255_Project_Shelter_Outcomes.ipynb`](notebooks/CMPE255_Project_Shelter_Outcomes.ipynb) | Full analysis: cleaning, EDA, research questions, machine learning, conclusion |
| [`report/CMPE255_Project_Report_Shelter_Outcomes.pdf`](report/CMPE255_Project_Report_Shelter_Outcomes.pdf) | Final 7-page report written for a non-technical audience |
| [`report/CMPE255_Shelter_Outcomes_Presentation.pptx`](report/CMPE255_Shelter_Outcomes_Presentation.pptx) | Presentation slides |
| [`data/longbeach.csv`](data/longbeach.csv) | Dataset used by the notebook (29,787 records, 22 columns) |
| [`images/`](images) | Charts exported from the notebook |
| [`requirements.txt`](requirements.txt) | Python packages needed to run the notebook |

## Motivation

Every animal that enters a public shelter leaves in one of a few ways: it is adopted, returned to its owner, transferred to a rescue group, or it does not survive. Shelters have limited kennel space, staff and money, so knowing which animals are most at risk, and when the pressure on the shelter peaks, helps them decide where to focus.

This dataset is a good fit for that question because it is recent, comes from a real public agency, and covers the COVID-19 period, which changed how shelters operate.

## Dataset

**Source:** City of Long Beach open data portal, [*Animal Shelter Intakes and Outcomes*](https://data.longbeach.gov/explore/assets/animal-shelter-intakes-and-outcomes/view/), published by Long Beach Animal Care Services.

The city updates this dataset continuously. `data/longbeach.csv` is a fixed copy taken in March 2025 that covers January 2017 to December 2024, so every result in this repository is reproducible.

| | |
|---|---|
| Records | 29,787 shelter stays |
| Columns | 22 |
| Time period | January 2017 to December 2024 |
| Key columns | `animal_type`, `dob`, `intake_date`, `intake_type`, `intake_condition`, `outcome_date`, `outcome_type`, `was_outcome_alive`, `latitude`, `longitude` |
| Target | `was_outcome_alive` (78.9% of animals left alive) |

## Method

### 1. Data cleaning

| Problem found | Rows | Action |
|---|---|---|
| Animals still in the shelter (no outcome yet) | 187 | Removed |
| Records the shelter marked "duplicate", "disposal" or "missing" | 161 | Removed |
| Repeated spaces and typos in categories ("injured  severe", "ill moderatete", "euthenasia") | many | Standardized |
| Date of birth after the intake date | 146 | Age set to missing |
| Coordinates outside the service area (some in New York) | 84 | Location set to missing |
| Redundant columns (`geopoint`, `outcome_is_dead`) | | Dropped |

Rows were removed only when the record did not describe a finished shelter stay. When a single value was invalid, only that value was set to missing so the rest of the record could still be used. **29,439 records (98.8%)** remained.

### 2. Feature engineering

New columns: the binary target `alive`, `days_in_shelter`, `age_years` and `age_group`, `intake_year` and `intake_month`, `condition_group` (16 health conditions grouped by severity), `outcome_group` (18 outcome types grouped into 6 categories), and `sex_simple`.

### 3. Exploratory data analysis

Summary statistics, distributions, animal type counts, a map of where animals were found, and a correlation heatmap. Key observations: the median animal is 1 year old, 27.9% of animals leave on the day they arrive, and length of stay is extremely skewed (skewness 7.65).

| Distributions | Where animals came from |
|---|---|
| ![Distributions](images/distributions.png) | ![Map](images/map.png) |

## Research questions and findings

### Q1. How have intakes and outcomes changed from 2017 to 2024?

![Q1](images/q1_trends.png)

Intakes fell 62% during the pandemic, from 4,808 in 2017 to 1,824 in 2021, and recovered to 4,196 by 2024. Adoption tripled as a share of outcomes, from 10.5% (2017) to 34.4% (2022), while rescue and transfer fell from 48.5% to about 34%. Euthanasia fell from a peak of 23.7% (2018) to 17.1% (2024).

### Q2. Which types of animals are most likely to leave alive, and how?

![Q2](images/q2_species.png)

| Animal type | Left alive |
|---|---|
| Guinea pig | 96.5% |
| Reptile | 92.7% |
| Dog | 92.6% |
| Rabbit | 81.3% |
| Cat | 78.0% |
| Bird | 69.4% |
| Other | 44.9% |
| Wildlife | 32.7% |

Dogs often go home to their owners. Cats almost never do and depend on adoption and rescue groups. Wildlife usually arrives already injured.

### Q3. How much does condition at intake decide the outcome?

![Q3](images/q3_condition.png)

Healthy animals leave alive 95% of the time, severely injured animals 31%, and severely ill animals 22%. The effect is much stronger for cats: a severely ill or injured cat leaves alive 18% of the time, compared with 53% for a dog.

### Q4. Does age matter, and is it the same for cats and dogs?

![Q4](images/q4_age.png)

Dogs stay above 86% at every age. Cats drop from 83.5% (ages 1-3) to about 56% for cats aged 7 and older. Half of senior cats (51.5%) arrive ill or injured, compared with 15.1% of cats under one year.

### Q5. Is there a "kitten season", and how long do animals wait to be adopted?

![Q5](images/q5_kitten_season.png)

Cat intakes triple, from about 72 per month in winter to 223 in May, and stay high until October. In May, over 75% of incoming cats are under 6 months old. Adopted cats wait a median of 36 days, about twice as long as dogs (17 days).

### Q6. Does the way an animal arrives affect its outcome?

![Q6](images/q6_arrival_route.png)

Wildlife intakes have the lowest live-release rate (49.6%). For cats, owner surrender is better than being a stray (40% adopted vs 24%). For dogs it is the opposite: 31% of stray dogs go home to their owner and only 5% are euthanized.

## Machine learning: predicting outcomes at intake

**Goal:** predict, using only information available on the day an animal arrives, whether it will leave the shelter alive.

### Avoiding data leakage

Two columns looked very predictive but are recorded during the stay, not at intake:

- **Spay/neuter status:** 80% of adopted animals are marked spayed or neutered, compared with 6% of euthanized animals, because shelters operate before adoption.
- **Owner-provided name:** 95% of animals returned to their owner have one, because the owner gives the name at pickup.

Both were excluded, along with `days_in_shelter` and all outcome columns. Keeping them would raise ROC-AUC from **0.873 to 0.912**, but that model would not work on a real intake day.

**Features used:** animal type, intake type, intake condition, sex, jurisdiction, age (with an unknown-age flag) and intake month.

### Evaluation setup

- **Time-based split:** trained on 2017-2022 (21,276 animals), tested on 2023-2024 (8,163 animals), to mimic predicting the future from the past.
- **Class imbalance:** about 20% of animals did not survive, so a model that always predicts "alive" is 80% accurate while finding none of the at-risk animals. Models use `class_weight='balanced'` and are judged by **ROC-AUC** and **recall** for the "did not survive" class.

### Results

| Model | Accuracy | ROC-AUC | Recall (did not survive) | Precision (did not survive) |
|---|---|---|---|---|
| Baseline (always "alive") | 0.801 | 0.500 | 0.000 | 0.000 |
| Logistic Regression | 0.785 | 0.860 | 0.775 | 0.476 |
| **Random Forest** | 0.787 | **0.873** | 0.804 | 0.480 |
| Gradient Boosting | 0.772 | 0.870 | 0.805 | 0.460 |

![Confusion matrix and ROC curves](images/ml_confusion_roc.png)

**Feature importance** (permutation importance, drop in ROC-AUC when a feature is shuffled): intake condition dominates (0.185), about five times more than the next feature.

![Feature importance](images/ml_feature_importance.png)

**Practical value:** if staff reviewed the 20% of incoming animals with the highest predicted risk, that group would contain 64% of all animals that did not survive.

## Conclusions

1. COVID-19 cut intakes by more than half, and the shelter came out of it placing far more animals directly in homes.
2. Survival depends above all on an animal's health at arrival, then on species and age.
3. Older cats are the most vulnerable pets, and kitten season triples cat intakes every spring.
4. A model using only intake-day information can identify most at-risk animals, with an honest ROC-AUC of 0.873 on future data.

**Recommendations for the shelter:** recruit foster homes before kitten season starts in April, give senior cats early medical review and targeted adoption promotion, and use an intake risk score to route the highest-risk animals to medical staff on day one.

**Limitations:** the data shows associations, not causes. For example, euthanizing a badly injured wild animal is usually a humane decision, not a failure of the shelter. About 12% of animals have no known age, health condition is based on staff judgment, and results from one shelter may not apply to others.

**Future work:** predict the specific outcome (adoption, rescue or return to owner), predict length of stay to plan kennel space, and add outside data such as weather or local adoption events.

## How to run

The notebook downloads the dataset from this repository automatically, so no manual upload is needed.

**Google Colab:** open the notebook in Colab and choose **Runtime → Run all**.

**Jupyter (local):**

```bash
git clone https://github.com/devstream-shilpa/cmpe255-animal-shelter-outcomes.git
cd cmpe255-animal-shelter-outcomes
pip install -r requirements.txt
jupyter notebook notebooks/CMPE255_Project_Shelter_Outcomes.ipynb
```

Then choose **Kernel → Restart & Run All**. An internet connection is required to download the data. Random Forest and Gradient Boosting results can vary slightly between scikit-learn versions; all other results are deterministic.

**Load the data on its own:**

```python
import pandas as pd
url = 'https://raw.githubusercontent.com/devstream-shilpa/cmpe255-animal-shelter-outcomes/main/data/longbeach.csv'
df = pd.read_csv(url)
```

## Tools

Python, pandas, NumPy, matplotlib, seaborn, scikit-learn (Logistic Regression, Random Forest, HistGradientBoosting, permutation importance), Jupyter / Google Colab.

## Acknowledgments

Data provided by Long Beach Animal Care Services through the City of Long Beach open data portal.
