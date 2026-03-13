import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import Perceptron
from sklearn.datasets import load_iris, load_wine
from sklearn.model_selection import train_test_split

st.title("Explorador de Perceptrón")

st.write("Esta aplicación permite experimentar con un perceptrón utilizando distintos datasets.")

# seleccionar dataset
dataset = st.sidebar.selectbox(
    "Seleccione el dataset",
    ["Iris", "Wine"]
)

# ---------------- IRIS ----------------

if dataset == "Iris":

    st.header("Dataset Iris")

    iris = load_iris()

    df = pd.DataFrame(iris.data, columns=iris.feature_names)
    df["target"] = iris.target

    st.subheader("Datos")
    st.dataframe(df)

    st.subheader("Seleccionar variables")

    feature1 = st.selectbox("Variable X", iris.feature_names)
    feature2 = st.selectbox("Variable Y", iris.feature_names, index=1)

    X = df[[feature1, feature2]]
    y = df["target"]

    mask = y != 2
    X = X[mask]
    y = y[mask]

# ---------------- WINE DATASET ----------------

if dataset == "Wine":

    st.header("Dataset Wine")

    wine = load_wine()

    df = pd.DataFrame(wine.data, columns=wine.feature_names)
    df["target"] = wine.target

    st.subheader("Datos")
    st.dataframe(df)

    st.subheader("Seleccionar variables")

    feature1 = st.selectbox("Variable X", wine.feature_names)
    feature2 = st.selectbox("Variable Y", wine.feature_names, index=1)

    X = df[[feature1, feature2]]
    y = df["target"]

    mask = y != 2
    X = X[mask]
    y = y[mask]

# ---------------- ENTRENAR MODELO ----------------

st.subheader("Entrenar perceptrón")

model = Perceptron()
model.fit(X, y)

w = model.coef_[0]
b = model.intercept_

# ---------------- GRAFICO ----------------

fig, ax = plt.subplots()

ax.scatter(X.iloc[:,0], X.iloc[:,1], c=y)

x_vals = np.linspace(X.iloc[:,0].min(), X.iloc[:,0].max(), 100)
y_vals = -(w[0]*x_vals + b)/w[1]

ax.plot(x_vals, y_vals)

ax.set_xlabel(feature1)
ax.set_ylabel(feature2)

ax.set_title("Frontera de decisión del perceptrón")

st.pyplot(fig)

st.subheader("Parámetros del modelo")

st.write("Pesos:", w)
st.write("Bias:", b)