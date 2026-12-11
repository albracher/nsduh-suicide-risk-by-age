# Who Falls Through the Cracks? Suicide Risk Prediction by Age

This was my final project for AI 380H - Fall 2026. It was a solo "high-risk project," which meant a paper, slides, code, and a recorded presentation.

For this project, I decided to look at suicide risk among U.S. adults. My question: among adults with serious suicidal thoughts, who could a machine learning model have identified, and who would it miss? With that being said, does that change by age?

I'd thought about going back to MIMIC-III, but ended up going with national survey data instead.

## Data

I used the [NSDUH (National Survey on Drug Use and Health) 2021 to 2024 pooled public use file](https://www.samhsa.gov/data/data-we-collect/nsduh-national-survey-drug-use-and-health) from SAMHSA.

* 186,823 adults after filtering
* Outcome: serious thoughts of suicide in the past year
* Age groups: 18 to 25, 26 to 34, 35 to 49, and 50+
* Survey weights used throughout

The data isn't in the repo, but it's public and can be found at the link above. To run it, download the Stata (`.dta`) file and put it in a `data/` folder.

## What'd I do?

Within my notebook, I:

* Trained weighted logistic regression and XGBoost, w/ and w/o a block of mental health features
* Flagged the top 5% of adults by predicted risk and checked who got caught, by age, sex, and race
* Compared one cutoff for everyone vs. a separate cutoff for each age group
* Used SHAP to see what drove the predictions
* Looked at who sought treatment, and who was neither flagged nor treated

## What'd I find?

| Model | Mental health features | ROC AUC | PR AUC |
|---|---|---|---|
| Logistic regression | In | 0.871 | 0.395 |
| Logistic regression | Out | 0.763 | 0.202 |
| XGBoost | In | 0.875 | 0.395 |
| XGBoost | Out | 0.765 | 0.197 |

Both models did about the same. Flagging the top 5% caught 41% of cases.

The model ranked people well within every age group. However, with one cutoff for everyone, it flagged 16.4% of 18 to 25 year olds and only 1.0% of adults 50+. So, it caught 62% of young adult cases but only 13% for 50+. Adults 50+ were about a quarter of all cases, but over a third of the missed ones.

Older adults were also the least likely to seek treatment on their own, so they basically get missed twice.

Giving each age group its own cutoff more than tripled how many 50+ cases got caught (13% to 44%), but then a lot more young adults got missed (62% down to 26%). Neither option is better across the board, so where you put the cutoff ends up being a choice about who to prioritize.

## How to run?

Python 3.11 works for this one.

```bash
pip install pandas numpy pyreadstat scikit-learn xgboost matplotlib
```

Basically, add the data file, then run the notebook top to bottom.

## Files

* `nsduh_hrp_code.ipynb`: the full pipeline
* `paper.pdf`: the report
* `slides.pdf`: the presentation

## Notes/Food for Thought

* The survey is one point in time, so this shows association, not future risk
* Suicidal thoughts are self-reported and probably under-reported
* NSDUH leaves out some groups (people in institutions, unsheltered homeless people, active duty military)
* I set the 5% cutoff on the test set itself. Next time I'd set it on a validation set and use the survey design for confidence intervals.
* The paper builds on Afrose et al., Donnelly et al., and Sarkar et al. Full citations are in the paper.
