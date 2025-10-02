import os
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_squared_error

RAW_FILE = os.path.join("data", "raw", "hh_raw.csv")
PROC_FILE = os.path.join("data", "processed", "hh_clean.csv")

def load_or_create_data():
    if os.path.exists(PROC_FILE):
        print(f"Загружаем обработанный файл: {PROC_FILE}")
        return pd.read_csv(PROC_FILE)

    if os.path.exists(RAW_FILE):
        print(f"нет {PROC_FILE}, используем RAW: {RAW_FILE}")
        df = pd.read_csv(RAW_FILE)
        print("Колонки CSV:", df.columns.tolist())
        if "salary_mean" not in df.columns:
            if "salary_from" in df.columns and "salary_to" in df.columns:
                df["salary_mean"] = (df["salary_from"] + df["salary_to"]) / 2
            else:
                raise KeyError("Нет salary_mean и нет salary_from/salary_to")

        os.makedirs(os.path.dirname(PROC_FILE), exist_ok=True)
        df.to_csv(PROC_FILE, index=False)
        print(f"Сохранили обработанный файл: {PROC_FILE}")

        return df

    raise FileNotFoundError("Нет ни RAW, ни PROCESSED файлов!")

def save_results(df: pd.DataFrame):
    os.makedirs("results", exist_ok=True)
    out_file = os.path.join("results", "predicted_salaries.csv")
    df.to_csv(out_file, index=False)
    print(f"Результат сохранён в {out_file}")

def build_and_evaluate_pipeline():
    df = load_or_create_data()
    X = df[["skills", "description"]]
    y_salary = df["salary_mean"]

    print(f"Размерности: X={X.shape}, y={y_salary.shape}")

    preprocessor = ColumnTransformer(
        transformers=[
            ("skills_tfidf", TfidfVectorizer(max_features=500), "skills"),
            ("desc_tfidf", TfidfVectorizer(max_features=1000), "description"),
        ]
    )

    pipeline = Pipeline([
        ("features", preprocessor),
        ("model", LinearRegression())
    ])
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_salary, test_size=0.2, random_state=42
    )

    pipeline.fit(X_train, y_train)

    preds = pipeline.predict(X_test)
    r2 = r2_score(y_test, preds)
    mse = mean_squared_error(y_test, preds)

    print(f"R^2: {r2:.3f}, MSE: {mse:.2f}")

    df["predicted_salary"] = pipeline.predict(X)
    save_results(df)

if __name__ == "__main__":
    build_and_evaluate_pipeline()
