import requests
import pandas as pd
import time
import os

BASE_URL = 'https://api.hh.ru/vacancies'
SEARCH_PARAMS = {
    'text': 'Data Scientist OR Аналитик данных',
    'area': 1,  # Москва
    'per_page': 100
}
MAX_PAGES = 20
RAW_DATA_PATH = os.path.join('..', 'data', 'raw', 'hh_raw.csv')


def scrape_vacancies():
    all_vacancies_data = []
    print("Начинаю сбор данных с HH API...")

    for page in range(MAX_PAGES):
        SEARCH_PARAMS['page'] = page
        try:
            response = requests.get(BASE_URL, params=SEARCH_PARAMS)
            response.raise_for_status()
            data = response.json()
            vacancies = data.get('items', [])

            if not vacancies:
                break

            for vacancy in vacancies:
                detail_response = requests.get(vacancy['url'])
                detail_response.raise_for_status()
                detail_data = detail_response.json()

                salary = None
                if detail_data.get('salary'):
                    if detail_data['salary']['from']:
                        salary = f"{detail_data['salary']['from']} - {detail_data['salary'].get('to', '')}"

                all_vacancies_data.append({
                    'id': detail_data['id'],
                    'name': detail_data['name'],
                    'salary': salary,
                    'employer': detail_data['employer']['name'],
                    'area': detail_data['area']['name'],
                    'description': detail_data.get('description', '')
                })

            print(f"Страница {page+1}/{MAX_PAGES}, собрано {len(all_vacancies_data)}")
            time.sleep(0.3)

        except Exception as e:
            print(f"Ошибка на странице {page}: {e}")
            break

    if all_vacancies_data:
        df = pd.DataFrame(all_vacancies_data)
        os.makedirs(os.path.dirname(RAW_DATA_PATH), exist_ok=True)
        df.to_csv(RAW_DATA_PATH, index=False, encoding='utf-8')
        print(f"Сохранено {len(df)} вакансий в {RAW_DATA_PATH}")
    else:
        print("Данные не собраны.")


if __name__ == '__main__':
    scrape_vacancies()
