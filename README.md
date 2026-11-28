# Сервис персонализированного кешбэка

Система подбора персональных категорий и ставок кешбэка на Q4 с максимизацией прироста трат и выгоды банка в рамках заданного бюджета.

## Архитектура

```text
Браузер (frontend/index.html)
        │
        ▼  HTTP :8080
Go-бэкенд (backend/)
   ├──► PostgreSQL (:5432 в Docker / :5433 на хосте) — таблица users (офферы клиентов)
   └──► ML-сервис на FastAPI (ml/api.py, :8000 в Docker / :8001 на хосте)
           ├── Сегментация клиентов (KMeans, K=5)
           ├── Прогноз базовых трат (Ridge + CatBoost)
           ├── Оценка uplift от ставки кешбэка (Ridge + монотонный CatBoost)
           └── MILP-оптимизация портфеля (SciPy / HiGHS)
```

Фронтенд обращается только к Go-бэкенду (`:8080`), который отдаёт UI, проксирует аналитику и what-if оптимизацию в ML-сервис и синхронизирует итоговый портфель офферов в PostgreSQL.

---

## Требования и подготовка данных

Для запуска всего стека достаточно **Docker Desktop** (Docker Compose v2).

Для локального запуска и переобучения ML без Docker дополнительно потребуются:
- **Python 3.12** (рекомендуется [`uv`](https://docs.astral.sh/uv/), так как для Python 3.15 отсутствуют готовые колёса `catboost`)
- **Go 1.26** (опционально, для запуска `backend` без контейнера)

### Данные (`data/`)

Папка `data/` добавлена в `.gitignore` и должна быть размещена локально перед запуском. Ожидаемые файлы:
- `users.csv`
- `cards.csv`
- `categories.csv`
- `mcc_catalog.csv`
- `offers_log.csv`
- `transactions.csv`
- `offer_rules.json`
- `check_submission.py`

---

## Быстрый запуск через Docker Compose

1. Перейдите в корень репозитория и поднимите все сервисы (`postgres`, `ml`, `app`):

```bash
docker compose up --build -d
```

Для просмотра логов в реальном времени запустите без `-d`:

```bash
docker compose up --build
```

2. Дождитесь готовности контейнеров (`healthy`):
   - **Веб-дашборд и Go API:** `http://127.0.0.1:8080` (или `http://localhost:8080`)
   - **Проверка здоровья Go API:** `GET http://127.0.0.1:8080/health`
   - **ML FastAPI (для прямой отладки):** `http://127.0.0.1:8001` (`ML_EXTERNAL_PORT=8001 → 8000`)
   - **PostgreSQL:** `localhost:5433` (`POSTGRES_EXTERNAL_PORT=5433 → 5432`, БД `cashback`, пользователь `admin`, пароль `secret_pass`)

При старте Go-сервис автоматически применяет SQL-миграции (`goose`) и загружает актуальный `submission.csv` из ML-сервиса в таблицу `users` в PostgreSQL.

3. Остановка сервисов:

```bash
docker compose down
```

Полная остановка с удалением volume базы данных:

```bash
docker compose down -v
```

---

## Локальный запуск ML-пайплайна и разработка без Docker

### 1. Создание Python 3.12 окружения

Через `uv` (рекомендуется):

```bash
uv venv --python 3.12 .venv-ml
uv pip install --python .venv-ml/bin/python -r ml/requirements.txt
```

Или стандартным `venv`:

```bash
python3.12 -m venv .venv-ml
.venv-ml/bin/pip install -r ml/requirements.txt
```

### 2. Обучение моделей и генерация `artifacts/submission.csv`

```bash
.venv-ml/bin/python -m ml.pipeline --data data --out artifacts
```

Основные опциональные параметры:
- `--budget-share 0.0025` — доля бюджета кешбэка от органических трат за 3 месяца 2024 года (по умолчанию `0.0025`);
- `--lambda-weight 0.3` — вес $\lambda$ в целевой функции (штраф за выплаты кешбэка `1 - lambda`, по умолчанию `0.3`);
- `--n-clusters 5` — число поведенческих сегментов KMeans (по умолчанию `5`);
- `--segments <path>` — путь к готовому CSV сегментации (если нужно пропустить KMeans).

Пайплайн сохраняет модели, портреты сегментов, помесячную историю, скоринг Q4, данные дашборда и `submission.csv` в папку `artifacts/`.

### 3. Валидация сабмита

```bash
.venv-ml/bin/python data/check_submission.py artifacts/submission.csv --data data
```

### 4. Локальный запуск ML API и Go-бэкенда без Docker

Запуск ML API (FastAPI):

```bash
.venv-ml/bin/uvicorn ml.api:app --host 0.0.0.0 --port 8000
```

Запуск Go-бэкенда (при запущенных PostgreSQL и ML API):

```bash
cd backend && \
PORT=8080 \
POSTGRES_HOST=localhost \
POSTGRES_PORT=5433 \
POSTGRES_USER=admin \
POSTGRES_PASSWORD=secret_pass \
POSTGRES_DB=cashback \
ML_SERVICE_URL=http://localhost:8000 \
FRONTEND_INDEX=../frontend/index.html \
go run ./cmd
```

---

## Переменные окружения

| Переменная | Назначение | Значение по умолчанию |
|---|---|---|
| `PORT` | HTTP-порт Go-сервиса | `8080` |
| `ML_SERVICE_URL` | URL ML-сервиса для Go-бэкенда | `http://ml:8000` (Compose) / `http://localhost:8000` (локально) |
| `FRONTEND_INDEX` | Путь к `index.html` дашборда | `/app/frontend/index.html` (Compose) |
| `POSTGRES_HOST` | Хост PostgreSQL | `postgres` |
| `POSTGRES_PORT` | Внутренний порт PostgreSQL | `5432` |
| `POSTGRES_EXTERNAL_PORT` | Проброшенный порт PostgreSQL на хосте | `5433` |
| `POSTGRES_USER` | Пользователь PostgreSQL | `admin` |
| `POSTGRES_PASSWORD` | Пароль PostgreSQL | `secret_pass` |
| `POSTGRES_DB` | Имя базы данных | `cashback` |
| `ML_EXTERNAL_PORT` | Проброшенный порт ML API на хосте | `8001` |
| `ML_DATA_DIR` | Каталог с CSV-данными для ML | `/app/data` |
| `ML_ARTIFACTS_DIR` | Каталог с артефактами ML | `/app/artifacts` |

---

## Основные API-эндпоинты (через Go `:8080`)

Полная спецификация описана в [backend/openapi.yaml](backend/openapi.yaml).

- `GET /` — веб-дашборд (`frontend/index.html`)
- `GET /health` — проверка доступности Go-сервиса
- `GET /api/v1/summary` — сводные KPI программы и распределение по категориям
- `GET /api/v1/analytics` — сегменты, помесячная динамика трат и аналитика категорий
- `GET /api/v1/users` — список клиентов с фильтрацией и рекомендациями
- `GET /api/v1/rate-curve` — отклик трат и выгоды от ставки кешбэка
- `GET /api/v1/models` — метрики и статус обученных моделей
- `POST /api/v1/optimize` — what-if перерасчёт портфеля (MILP) под новые параметры слайдеров и фоновая синхронизация в PostgreSQL
- `GET /api/v1/submission` — скачивание актуального `submission.csv` (разделитель `;`)
- `POST /api/v1/retrain` — запуск переобучения ML-пайплайна
- `POST /api/v1/sync-db` — ручная синхронизация текущих офферов в PostgreSQL

---

## Структура репозитория

```text
.
├── docker-compose.yml       # Оркестрация postgres, ml и app
├── backend/                 # Go-бэкенд (API-шлюз, статика дашборда, миграции и БД)
│   ├── cmd/                 # Точка входа (cashback.go)
│   ├── internal/            # config, handlers, usecases, Integrations/ML.go, repository/postgres
│   ├── migrations/          # SQL-миграции goose
│   ├── Dockerfile
│   └── openapi.yaml
├── ml/                      # Python ML-сервис и пайплайн
│   ├── api.py               # FastAPI-приложение
│   ├── pipeline.py          # Полный сквозной пайплайн обучения и скоринга
│   ├── preprocessing/       # Препроцессинг транзакций и сегментация
│   ├── model/               # Модели базовых трат и uplift
│   ├── optimizer/           # MILP-оптимизатор портфеля
│   ├── Dockerfile
│   └── requirements.txt
├── frontend/
│   └── index.html           # Веб-дашборд (без внешних CDN-зависимостей)
├── artifacts/               # Обученные модели, JSON для дашборда и submission.csv
├── notebooks/               # Исследовательские ноутбуки (моделирование и uplift)
└── data/                    # Исходный датасет и check_submission.py (не коммитится)
```

---

## Частые проблемы (Troubleshooting)

- **Конфликт портов на хосте (`5432`, `8000` или `8080` уже занят):**
  В `docker-compose.yml` внешние порты для PostgreSQL и ML уже вынесены на `5433` и `8001`. При необходимости их можно переопределить при запуске:
  ```bash
  POSTGRES_EXTERNAL_PORT=5434 ML_EXTERNAL_PORT=8002 docker compose up -d
  ```
- **В браузере на `http://localhost:8080` открывается старый кэшированный интерфейс / ошибка 404 (старый PWA Service Worker):**
  Откройте дашборд по адресу `http://127.0.0.1:8080` либо очистите кэш сайта в Chrome (`DevTools → Application → Storage → Clear site data`).
- **Ошибка при старте из-за отсутствующих данных или артефактов:**
  Убедитесь, что все исходные CSV-файлы находятся в папке `data/`. Если папка `artifacts/` пуста, выполните `.venv-ml/bin/python -m ml.pipeline --data data --out artifacts`.
