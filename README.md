# AI Expense Categorizer

By [Gautam Mishra](https://www.linkedin.com/in/gautam-mishra-pm/) · MCA (AI & ML), Chandigarh University

## What this is

A machine-learning project that classifies expense descriptions into categories. It includes a training notebook (`model.ipynb`), expense datasets (`expenses.csv`, `expense_data_1.csv`, `test_expenses.csv`), saved model/vectorizer artifacts (`model.pkl`, `vectorizer.pkl`), and a Python app (`app.py`) that uses them.

## Why I built it

Manually categorising every expense is the friction that makes people abandon finance apps. If the category can be predicted from the description, logging becomes one step instead of three — a small automation with an outsized effect on whether users keep going. This idea later informed [SpendSmart](https://github.com/gautam7003/spendsmart).

## What I learnt

- Text classification end to end: data, vectorisation, training, saved artifacts, and a runnable app
- Why category quality depends on training-data quality and consistent labels
- That an ML feature needs a fallback: when the model is unsure, the user should be able to correct it easily

## Explore it

Open `model.ipynb` for the training workflow, then run the app:

```bash
python app.py
```
