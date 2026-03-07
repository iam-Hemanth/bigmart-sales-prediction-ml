# BigMart Sales Prediction

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue)](https://www.python.org/)
[![ML](https://img.shields.io/badge/Model-XGBoost-orange)](https://xgboost.readthedocs.io/)
[![Pandas](https://img.shields.io/badge/Library-Pandas-ipp)](https://pandas.pydata.org/)

This is a machine learning project that predicts product sales for BigMart stores.

---

## What this project does

It trains regression models to predict `Item_Outlet_Sales` using product and outlet information.
The full workflow includes preprocessing, feature engineering, model training, tuning, and evaluation.

---

## Dataset

The dataset is in `data/raw/bigmart_train.csv`.

Main inputs include:
- Product details: `Item_Weight`, `Item_Fat_Content`, `Item_Visibility`, `Item_Type`, `Item_MRP`
- Outlet details: `Outlet_Identifier`, `Outlet_Size`, `Outlet_Location_Type`, `Outlet_Type`, `Outlet_Establishment_Year`
- Target: `Item_Outlet_Sales`

---

## Preprocessing and feature engineering

Main steps used in this project:
- Remove duplicate rows
- Fill missing `Outlet_Size` using outlet-type mode
- Replace zero visibility values and create `Item_Visibility_interpolate`
- Standardize `Item_Fat_Content` labels (like `LF` and `low fat` to `Low Fat`)
- Fill missing `Item_Weight` using `Item_Identifier` group mean
- Create `Outlet_Age` from `Outlet_Establishment_Year`

---

## Models tested

- `LinearRegression`
- `DecisionTreeRegressor`
- `RandomForestRegressor`
- `GradientBoostingRegressor`
- `XGBRegressor`

`XGBRegressor` performed best in this setup with test $R^2 \approx 0.61$.

---

## Streamlit app

The project includes a small Streamlit app for interactive predictions.

Run locally:
`streamlit run app.py`

---

## Project structure

```text
bigmart-sales-prediction-ml
│
├── src
│   ├── train_model.py
│   ├── evaluate_model.py
│   ├── data_preprocessing.py
│   └── feature_engineering.py
│
├── models
│   └── bigmart_model.pkl
│
├── notebooks
│   └── bigmart_analysis.ipynb
│
├── app.py
├── config.yaml
├── requirements.txt
└── README.md
```
---
##  Acknowledgments
* This project was inspired by the **Big Mart Sales Prediction** challenge.
* Built using **Scikit-learn**, **XGBoost**, and **Matplotlib/Seaborn** for data visualization.

---
