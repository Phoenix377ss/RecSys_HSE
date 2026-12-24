# Рекомендательная система для e-commerce с объяснением рекомендаций

**Групповой проект · RecSys HSE**

---

## Тема проекта

**Рекомендательная система для e-commerce с объяснением рекомендаций**

### Описание

Пользователи в современном мире хотят видеть не только рекомендации товаров, но и их объяснение. Понимание, почему система предложила именно этот товар, повышает доверие к рекомендациям и ускоряет принятие решения о покупке. В исследовательском поле существует множество статей о внедрении LLM в сферу рекомендательных систем для решения подобных задач.

### Цели проекта

- улучшение качества модели рекомендаций
- улучшение обоснования рекомендаций
- улучшение пользовательского интерфейса

---

## Датасет

Используется [T-ECD](https://huggingface.co/datasets/t-tech/T-ECD) (T-Bank, KDD'26) — открытый датасет e-commerce взаимодействий. Берём домен **Marketplace** (small-версия) + справочник пользователей:

| Файл | Что содержит |
| ---- | ------------ |
| `dataset/small/marketplace/events/*.pq` | ~130 млн событий за 227 дней: `user_id, item_id, action_type, subdomain, os, timestamp` |
| `dataset/small/marketplace/items.pq` | каталог ~2.3 млн товаров: `brand_id, category, subcategory, price, embedding` |
| `dataset/full/users.pq` | ~44 млн пользователей: `socdem_cluster, region` |

Типы действий: `view` (показ, **seen**) → `click` (клик по карточке, **tap**) → `clickout` (уход на внешний сайт); отдельно `like`.
Ключевая величина для рекомендаций — **конверсия seen→tap** = `click / view`.

Скачивание (~3.6 ГБ, кэш HF хранится в `data/.hf_cache`):

```bash
make download          # или: python res_sys/download.py
```

---

## Быстрый старт

```bash
uv venv && uv pip install -r requirements.txt   # или python -m venv .venv && pip install -r requirements.txt
make download
jupyter lab notebooks/
```

Ноутбуки:
- `1_EDA.ipynb` — разведочный анализ (события, пользователи, соцдем-кластеры, товары).
- `2_baseline_top_pop.ipynb` — бейзлайн: top-pop товары по сглаженной конверсии seen→tap в разрезе соцдем-кластеров (`CTR = (clicks + α·CTR_global) / (views + α)`) против ALS (implicit, factors=64, 20 итераций, обучается на кликах train); оценка Recall/Precision/HitRate@20 на последних 7 днях.
- `3_sasrec_baseline.ipynb` — temporal-сплит и SASRec.
- `4_seeds.ipynb` — SASRec на нескольких seed.
- `5_comparison.ipynb` — сравнение ALS, EASE, RDLAE, ItemKNN, LogReg, SASRec, Two-Tower и Top-Pop.
- `6_errors.ipynb` — разбор ошибок SASRec.
- `7_learning_curve.ipynb` — кривая обучения SASRec.
- `8_augmentations.ipynb` — аугментации SASRec.

---

## API рекомендаций

Для запроса по `history` нужны два файла из одного временного сплита.

- Веса `models/ease_temporal/weights.npz`.
- Encoder товаров `models/ease_temporal/item_encoder.json`.

Веса можно пересобрать командой `python -m res_sys.modeling.train ease` из корня репозитория
в окружении моделей при наличии `models/als_temporal_weighted/user_items.npz`.
Для запросов по `user_id` дополнительно нужны эта матрица и правило
`LabelEncodingRule_user_id.replay` из `data/processed/sasrec_temporal/encoder.replay`.

```bash
cd services/api_service
mkdir -p .envs
cp -n env_examples/.env.api_example .envs/.env.api
cp -n env_examples/.env.auth_example .envs/.env.auth
cp -n env_examples/.env.db_example .envs/.env.db
```

Задайте `SECRET_KEY` в `.envs/.env.auth` и `POSTGRES_PASSWORD` в `.envs/.env.db`.
Секрет для JWT можно сгенерировать командой `python3 -c 'import secrets; print(secrets.token_hex(32))'`.
Модель выбирается через `RECOMMENDER_MODEL` в `.envs/.env.api`. Сейчас доступна `ease`, она же используется по умолчанию.
Compose подключает каталоги `models/` и `data/processed/` только для чтения. Загрузчик выбранной модели ищет в них свои артефакты.
Запустите `docker compose up --build -d` из `services/api_service`.
Swagger доступен на [localhost:8000/docs](http://localhost:8000/docs).

```bash
curl -fsS http://localhost:8000/health
curl -fsS http://localhost:8000/auth/register \
  -H 'Content-Type: application/json' \
  -d '{"username":"demo","password":"demo-password-123"}'
TOKEN=$(curl -fsS http://localhost:8000/login \
  --data-urlencode 'username=demo' --data-urlencode 'password=demo-password-123' \
  | python3 -c 'import json, sys; print(json.load(sys.stdin)["access_token"])')
curl -fsS http://localhost:8000/forward \
  -H "Authorization: Bearer $TOKEN" -H 'Content-Type: application/json' \
  -d '{"history":["nfmcg_18106422","nfmcg_8797298"],"top_k":5}'
curl -fsS http://localhost:8000/history -H "Authorization: Bearer $TOKEN"
```

Регистрировать `demo` нужно один раз. Для другого набора весов используйте идентификаторы
из соответствующего каталога модели. Ответ 409 при регистрации намеренно сообщает,
что логин занят (это часть контракта эндпоинта регистрации).
Если товар из `history` есть в каталоге, но вне головы модели (топ-5000 товаров),
он не участвует в расчёте и возвращается в поле `skipped_item_ids` ответа `/forward`.

Из `services/api_service` тесты можно запустить командой `uv run --extra dev pytest`.

---

## Задачи и план работ

### Ресерч

#### Сбор и очистка данных

перебор публичных датасетов

#### Подготовка данных

предобработка, построение портрета пользователя из истории взаимодействий: категории, бренды, ценовой диапазон

#### Бейзлайновые модели

например, TopPop, BayesMean

#### Модели машинного обучения

например, ALS

#### Модели глубинного обучения

например, графовые модели, SASRec

### Сервис

- Сервис с возможностью получить рекомендации с объяснением
- Персональная лента/подборка товаров на главной странице
- Личный кабинет с историей покупок/просмотров и возможностью ведения списка избранного
- Возможность общаться с LLM, чтобы уточнить критерии подбора и получить сравнение товаров

---

## Команда


| ФИО                             | Контакт          |
| ------------------------------- | ---------------- |
| *Зеленин Василий Игоревич*      | *@H47DS0ig*      |
| *Пискунов Сергей Александрович* | *@phoenix377*    |
| *Клоконос Дарья Вячеславовна*   | *@KlokonosDarya* |


---

## Куратор


|             |                  |
| ----------- | ---------------- |
| **ФИО**     | *Хамрин Роман*   |
| **Контакт** | *@roman_khamrin* |


---

## Структура репозитория

```
├── Makefile           <- команды: download, data
├── pyproject.toml     <- метаданные пакета res_sys
├── requirements.txt   <- зависимости
├── data
│   ├── external       <- внешние данные
│   ├── interim        <- промежуточные данные
│   ├── processed      <- подготовленные выборки
│   └── raw            <- исходный дамп T-ECD
│
├── docs               <- документация
├── models             <- чекпоинты
├── notebooks
├── references         <- справочные материалы
├── reports            <- CSV метрик
├── tests
└── res_sys            <- код проекта
    └── modeling       <- обучение, recommend и отчёт
        ├── als
        ├── ease
        ├── itemknn
        ├── logreg
        ├── rdlae
        ├── sasrec
        └── two_tower
```
