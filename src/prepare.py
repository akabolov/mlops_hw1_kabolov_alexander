import os
import pandas as pd
import yaml
from sklearn.model_selection import train_test_split


def load_params():
    """Загрузка параметров из params.yaml"""
    with open("params.yaml", "r") as f:
        params = yaml.safe_load(f)
    return params["prepare"]


def load_data(filepath: str) -> pd.DataFrame:
    """Загрузка сырых данных"""
    print(f"Загрузка данных из {filepath}...")

    df = pd.read_csv(filepath)
    print(f"Загружено {len(df)} записей, {len(df.columns)} признаков")
    return df


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Базовая очистка данных"""
    print("Очистка данных...")

    initial_len = len(df)
    df = df.drop_duplicates()
    print(f"  Удалено дубликатов: {initial_len - len(df)}")

    initial_len = len(df)
    df = df.dropna()
    print(f"  Удалено строк с пропусками: {initial_len - len(df)}")

    return df


def split_data(df: pd.DataFrame, split_ratio: float, random_state: int):
    """Разбиение данных на train и test"""
    print(f"Разбиение данных (test_size={split_ratio}, random_state={random_state})...")

    train_df, test_df = train_test_split(
        df,
        test_size=split_ratio,
        random_state=random_state,
        stratify=df["quality"]
    )

    print(f"  Train: {len(train_df)} записей")
    print(f"  Test: {len(test_df)} записей")

    return train_df, test_df


def save_data(train_df: pd.DataFrame, test_df: pd.DataFrame, output_dir: str):
    """Сохранение обработанных данных"""
    os.makedirs(output_dir, exist_ok=True)
    
    train_path = os.path.join(output_dir, "train.csv")
    test_path = os.path.join(output_dir, "test.csv")
    
    train_df.to_csv(train_path, index=False)
    test_df.to_csv(test_path, index=False)
    
    print(f"Данные сохранены:")
    print(f"  Train: {train_path}")
    print(f"  Test: {test_path}")


def main():
    """Основная функция подготовки данных"""

    params = load_params()

    df = load_data("data/raw/wine.csv")

    df = clean_data(df)

    train_df, test_df = split_data(
        df,
        split_ratio=params["split_ratio"],
        random_state=params["random_state"]
    )

    save_data(train_df, test_df, "data/processed")

if __name__ == "__main__":
    main()
