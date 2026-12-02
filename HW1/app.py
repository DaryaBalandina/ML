import pickle
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st


folder = Path(__file__).parent
with (folder / "ridge.pickle").open("rb") as file:
    model = pickle.load(file)
cars = pd.read_csv(folder / "cars_eda.csv")

st.title("Прогноз цены автомобиля")
prediction, charts, weights = st.tabs(["Прогноз", "EDA", "Коэффициенты"])

with prediction:
    labels = {
        "year": "Год выпуска",
        "km_driven": "Пробег, км",
        "mileage": "Экономичность, км/л или км/кг",
        "engine": "Объём двигателя, см³",
        "max_power": "Мощность, л. с.",
        "fuel": "Топливо",
        "seller_type": "Тип продавца",
        "transmission": "Коробка передач",
        "owner": "Владелец по счёту",
        "seats": "Число мест",
    }
    categories = ["fuel", "seller_type", "transmission", "owner", "seats"]
    car = {}
    with st.form("car"):
        for column, label in labels.items():
            values = cars[column]
            if column in categories:
                options = sorted(values.unique())
                car[column] = st.selectbox(label, options, index=options.index(values.mode()[0]))
            elif column in ["year", "km_driven", "engine"]:
                car[column] = st.number_input(label, min_value=0, value=int(values.median()))
            else:
                car[column] = st.number_input(label, min_value=0.0, value=float(values.median()))
        submitted = st.form_submit_button("Рассчитать цену")

    if submitted:
        row = pd.DataFrame([car])
        for column in categories:
            row[column] = row[column].astype(cars[column].astype("category").dtype)
        row = pd.get_dummies(row, columns=categories, drop_first=True)
        price = model.predict(row[model.feature_names_in_])[0]
        st.metric("Прогноз цены, у.е.", f"{price:,.0f}".replace(",", " "))

with charts:
    st.subheader("Цены в тренировочной выборке")
    fig, ax = plt.subplots()
    ax.hist(cars["selling_price"] / 1_000_000, bins=50)
    ax.set(xlabel="Цена, млн у.е.", ylabel="Число автомобилей")
    st.pyplot(fig)
    plt.close(fig)

    st.caption("Медианная цена — 405 тыс. у.е. Половина автомобилей стоит от 250 до 640 тыс. у.е.")

    st.subheader("Цена и мощность двигателя")
    fig, ax = plt.subplots()
    ax.scatter(cars["max_power"], cars["selling_price"] / 1_000_000, s=8, alpha=0.25)
    ax.set(xlabel="Мощность, л. с.", ylabel="Цена, млн у.е.")
    st.pyplot(fig)
    plt.close(fig)

    st.caption("Более мощные автомобили обычно дороже, хотя при одной и той же мощности цены заметно различаются.")

    st.subheader("Матрица корреляций Пирсона")
    corr = cars.corr(numeric_only=True)
    fig, ax = plt.subplots(figsize=(8, 6))
    heatmap = ax.imshow(corr, vmin=-1, vmax=1, cmap="RdBu_r")
    ax.set_xticks(range(len(corr)), corr.columns, rotation=45, ha="right")
    ax.set_yticks(range(len(corr)), corr.index)
    for i in range(len(corr)):
        for j in range(len(corr)):
            value = corr.iloc[i, j]
            color = "white" if abs(value) > 0.55 else "black"
            ax.text(j, i, f"{value:.2f}", ha="center", va="center", color=color)
    fig.colorbar(heatmap, ax=ax)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)
    st.caption("Среди числовых признаков сильнее всего с ценой связана мощность (r = 0,69). Мощность также связана с объёмом двигателя (r = 0,68).")

with weights:
    st.subheader("Коэффициенты Ridge")
    st.write("Изменение прогноза в деньгах при увеличении признака на одно стандартное отклонение, при прочих равных.")
    coef = pd.Series(model.named_steps["ridge"].coef_, index=model.feature_names_in_)
    fig, ax = plt.subplots(figsize=(8, 7))
    coef.sort_values().plot.barh(ax=ax)
    ax.axvline(0, color="black", linewidth=1)
    ax.set_xlabel("Коэффициент, у.е.")
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)
