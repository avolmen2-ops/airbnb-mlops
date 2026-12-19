import pandas as pd
import streamlit as st
import numpy as np
import matplotlib.pyplot as plt


#задаем название приложения
st.title("Анализ предсказаний стоимости аренды")
st.write("Загрузите базовую и новую выборки с предсказаниями "
    "В каждом CSV должен быть столбец predicted_price.")
#создаем поля для загрузки двух файлов
base_file = st.file_uploader("Загрузите базовую выборку",type="csv")
new_file = st.file_uploader("Загрузите новую выборку",type="csv")
#читаем файлы после загрузки обоих
if base_file is not None and new_file is not None:
    base = pd.read_csv(base_file)
    new = pd.read_csv(new_file)
    st.write("Базовая выборка", base.head())
    st.write("Новая выборка", new.head())

#проверяем, что нужный столбец есть в обоих файлах
    if "predicted_price" not in base.columns or "predicted_price" not in new.columns:
        st.error("В обоих файлах должен быть столбец predicted_price")
        st.stop()
#оставляем числовые и конечные значения предсказаний
    base_prices = pd.to_numeric(base["predicted_price"], errors="coerce")
    new_prices = pd.to_numeric(new["predicted_price"], errors="coerce")
    base_prices = base_prices[np.isfinite(base_prices)].dropna()
    new_prices = new_prices[np.isfinite(new_prices)].dropna()
    if base_prices.empty or new_prices.empty:
        st.error("В каждом файле должно быть хотя бы одно числовое предсказание")
        st.stop()
#показываем число предсказаний и основные статистики
    st.subheader("Статистика предсказаний")
    stats = pd.DataFrame({"Базовая выборка": base_prices.describe(),"Новая выборка": new_prices.describe()})
    st.dataframe(stats)
#строим гистограмму для сравнения распределений
    st.subheader("Распределение предсказаний")
#используем общие границы интервалов для обеих выборок
    bins = np.histogram_bin_edges(np.concatenate([base_prices, new_prices]),bins=30)
    fig, ax = plt.subplots()
    ax.hist(base_prices, bins=bins, alpha=0.5,weights=np.ones(len(base_prices))/len(base_prices),
    label="Базовая выборка")
    ax.hist(new_prices, bins=bins, alpha=0.5,weights=np.ones(len(new_prices))/len(new_prices),
    label="Новая выборка")
    ax.set_xlabel("Предсказанная стоимость")
    ax.set_ylabel("Доля объектов")
    ax.legend()
    st.pyplot(fig)
    plt.close(fig)

    #строим второй график для сравнения разброса
    st.subheader("Сравнение разброса предсказаний")
    fig, ax = plt.subplots()
    ax.boxplot([base_prices, new_prices], tick_labels=["Базовая", "Новая"])
    ax.set_ylabel("Предсказанная стоимость")
    st.pyplot(fig)
    plt.close(fig)