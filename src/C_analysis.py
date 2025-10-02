import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt
from pathlib import Path
import os

FILE_PATH = Path("../data/processed/hh_clean.csv")


def find_optimal_k():
    if not FILE_PATH.exists():
        print("Нет файла hh_clean.csv. Запусти B_preprocess.py")
        return

    df = pd.read_csv(FILE_PATH).dropna(subset=["description_clean"])
    if len(df) < 2:
        print("Недостаточно данных для анализа.")
        return

    X_text = df["description_clean"]
    tfidf = TfidfVectorizer(max_features=5000)  # без stop_words='russian'
    X_vectorized = tfidf.fit_transform(X_text)

    inertia = []
    k_range = range(2, 21)
    for k in k_range:
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
        kmeans.fit(X_vectorized)
        inertia.append(kmeans.inertia_)

    plt.plot(k_range, inertia, marker='o')
    plt.title("Метод локтя для выбора K")
    plt.xlabel("K")
    plt.ylabel("Инерция")
    plt.grid(True)
    plt.show()


if __name__ == '__main__':
    find_optimal_k()
