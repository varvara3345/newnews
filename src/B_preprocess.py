import pandas as pd
import re
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
import nltk
from pathlib import Path

nltk.download('stopwords')
nltk.download('punkt')

STOP_WORDS = set(stopwords.words('russian'))


def clean_text(text):
    if pd.isna(text) or not isinstance(text, str):
        return ""
    text = re.sub(r'[^\w\s]', '', text.lower())
    words = word_tokenize(text, language='russian')
    words = [w for w in words if w not in STOP_WORDS and len(w) > 2]
    return " ".join(words)


def parse_salary(salary_str):
    if pd.isna(salary_str) or not isinstance(salary_str, str):
        return None, None
    nums = re.findall(r"\d+", salary_str.replace(" ", ""))
    nums = [int(x) for x in nums]
    if not nums:
        return None, None
    elif len(nums) == 1:
        return nums[0], None
    else:
        return nums[0], nums[1]


def calculate_salary_mean(row):
    f, t = row['salary_from'], row['salary_to']
    if pd.notna(f) and pd.notna(t):
        return (f + t) / 2
    elif pd.notna(f):
        return f
    elif pd.notna(t):
        return t
    return None


def run_preprocess():
    RAW_PATH = Path("../data/raw/hh_raw.csv")
    CLEAN_PATH = Path("../data/processed/hh_clean.csv")

    if not RAW_PATH.exists():
        print("Нет исходного файла. Запусти A_scraper.py")
        return

    df = pd.read_csv(RAW_PATH)
    df['description_clean'] = df['description'].apply(clean_text)
    df[['salary_from', 'salary_to']] = df['salary'].apply(lambda x: pd.Series(parse_salary(x)))
    df['salary_mean'] = df.apply(calculate_salary_mean, axis=1)

    CLEAN_PATH.parent.mkdir(parents=True, exist_ok=True)
    df[['description_clean', 'salary_from', 'salary_to', 'salary_mean', 'name']].to_csv(CLEAN_PATH, index=False)
    print(f"Данные очищены и сохранены в {CLEAN_PATH}")


if __name__ == '__main__':
    run_preprocess()
