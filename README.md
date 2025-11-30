# MLOps Homework 1 - Wine Quality Prediction

## Цель проекта

Построение минимального MLOps-контура для предсказания качества вина с использованием:
- **DVC** — версионирование данных и пайплайнов
- **MLflow** — логирование экспериментов (параметры, метрики, артефакты)
- **Git** — контроль версий кода

Проект демонстрирует полный цикл воспроизводимого машинного обучения.

## Структура проекта

```
├── data/
│   ├── raw/              # Сырые данные (версионируются через DVC)
│   └── processed/        # Обработанные данные (train/test split)
├── src/
│   ├── prepare.py        # Подготовка данных
│   └── train.py          # Обучение модели
├── models/               # Сохранённые модели
├── dvc.yaml              # Описание пайплайна DVC
├── params.yaml           # Гиперпараметры
├── requirements.txt      # Зависимости Python
└── README.md             # Документация
```

## Как запустить

### 1. Клонирование и настройка окружения

```bash
git clone <URL_репозитория>
cd mlops_hw1_project
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### 2. Получение данных через DVC

```bash
dvc pull
```

### 3. Запуск пайплайна

```bash
dvc repro
```

### 4. Просмотр результатов в MLflow UI

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

Откройте браузер: http://127.0.0.1:5000

## Описание пайплайна

### Стадия 1: `prepare`
- Загружает сырые данные из `data/raw/wine.csv`
- Выполняет разбиение на train/test (80/20)
- Сохраняет результаты в `data/processed/`

### Стадия 2: `train`
- Загружает подготовленные данные
- Обучает модель RandomForestClassifier
- Логирует параметры, метрики и модель в MLflow
- Сохраняет модель в `models/model.pkl`

## Параметры (params.yaml)

| Параметр | Описание | Значение по умолчанию |
|----------|----------|----------------------|
| `prepare.split_ratio` | Доля тестовой выборки | 0.2 |
| `prepare.random_state` | Seed для разбиения | 42 |
| `train.n_estimators` | Количество деревьев | 100 |
| `train.max_depth` | Максимальная глубина | 10 |
| `train.random_state` | Seed для модели | 42 |

## MLflow UI

После запуска `mlflow ui` доступны:
- **Parameters**: все гиперпараметры модели
- **Metrics**: accuracy, precision, recall, f1-score
- **Artifacts**: обученная модель (`model.pkl`), confusion matrix

## Воспроизводимость

Проект гарантирует воспроизводимость результатов через:
1. Фиксированный `random_state` во всех операциях
2. Версионирование данных через DVC
3. Фиксация версий библиотек в `requirements.txt`
4. Декларативный пайплайн в `dvc.yaml`

## Требования

- Python 3.9+
- Git
- DVC
- MLflow
