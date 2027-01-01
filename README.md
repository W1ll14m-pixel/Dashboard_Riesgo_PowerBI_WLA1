# 44% of education loans went bad. There were no education loans

[![pruebas](https://github.com/W1ll14m-pixel/Dashboard_Riesgo_PowerBI_WLA1/actions/workflows/pruebas.yml/badge.svg)](https://github.com/W1ll14m-pixel/Dashboard_Riesgo_PowerBI_WLA1/actions/workflows/pruebas.yml)

![What each code said and what it really is: education was repairs, new car was others, used car was new car](docs/portada.jpg)

1,000 loans from a German bank, cleaned with Python, modelled for Power BI and queried with SQL. And a wrong label table that fooled me, which I found by checking my own result.

**En español:** mil préstamos de un banco alemán, ordenados con Python para Power BI y SQL. La tabla de etiquetas que los acompaña está mal, y mi primera versión repitió el error. Aquí está cómo lo encontré y las cifras corregidas.

## The mistake I found in my own work

I gave each borrower a score with sensible rules: points for paying on time, for money in the account, for a steady job, for owning a home. The first version of this page said that it cut bad loans in half.

Then I checked it. My score ranked borrowers **worse than tossing a coin** (AUC 0.47). People with a spotless history failed 62.5% of the time. People in trouble, 17.1%. Either everything a bank believes is false, or the labels were.

It was the labels. The code table published with this data is wrong in several columns. Ulrike Grömping showed it in 2019, in [South German Credit Data: Correcting a Widely Used Data Set](https://www1.beuth-hochschule.de/FB_II/reports/Report-2019-004.pdf). The "education" loans were for repairs, and the "spotless" borrowers were the ones who had paid late.

With her table and the very same rules, the score works:

| | With the labels as published | With the corrected labels |
|---|---:|---:|
| How well it ranks borrowers (AUC, 0.50 is a coin) | 0.47 | **0.69** |
| Bad loans among scores of 650 or more | 33.5% | **15.6%** |

[`tests/test_codigos.py`](tests/test_codigos.py) compares this data with the counts in her paper, label by label.

## What the data says

| Loans | How many | Went bad |
|---|---:|---:|
| All of them | 1,000 | 30.0% |
| Borrower had paid late before | 40 | 62.5% |
| Had paid back every loan at this bank | 293 | 17.1% |
| No checking account at the bank | 274 | 49.3% |
| Account overdrawn | 269 | 39.0% |
| At least 200 marks, or a year's salary paid in | 394 | 11.7% |
| For repairs | 50 | 44.0% |
| For a used car | 181 | 32.0% |
| For a new car | 103 | 16.5% |
| Up to 12 months | 359 | 21.2% |
| More than 36 months | 87 | 51.7% |

The loans are from 1973 to 1975, and the sample was built with many more bad ones than the bank really had, so 30% is not its real rate. The data can't tell men from women either: one code mixes them.

## What is in here

| File | What it does |
|---|---|
| `etl_pipeline.py` | Turns the codes into words and writes the tables |
| `data/processed/` | One table of loans and four of details (customer, purpose, date, result), ready for Power BI |
| `dax_measures.dax` | The Power BI formulas: default rate, money at risk, expected loss |
| `analisis_riesgo.sql` | Two related tables with six sample loans, and five questions in SQL |

The application dates and the score are made by the script. Everything else comes from the [original data](https://archive.ics.uci.edu/dataset/144/statlog+german+credit+data).

## Run it

```bash
pip install pandas numpy requests pytest
python etl_pipeline.py
python -m pytest
```

---

William Lujan Arispe, Cochabamba, Bolivia. [Portfolio](https://w1ll14m-pixel.github.io/en/) · [LinkedIn](https://www.linkedin.com/in/william-lujan-arispe)
