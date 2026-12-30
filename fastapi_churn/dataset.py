"""Загрузка обучающего датасета."""

import csv
from pathlib import Path

import pandas as pd
from pydantic import ValidationError

from schemas import ClassDistribution, DatasetRowChurn, RawDatasetRow

DATA_PATH = Path(__file__).parent / "data" / "churn_dataset.csv"
TARGET = "churn"


class DatasetError(ValueError):
    """Данные сервиса недоступны или непригодны для обработки."""


def load_dataset() -> pd.DataFrame:
    rows = []
    expected = DatasetRowChurn.model_fields
    try:
        with DATA_PATH.open(encoding="utf-8-sig", newline="") as file:
            reader = csv.reader(file, strict=True)
            header = next(reader, [])
            if len(header) != len(expected) or set(header) != set(expected):
                raise DatasetError("Проверьте заголовок CSV и набор колонок.")
            for values in reader:
                if not values:
                    continue
                if len(values) != len(header):
                    raise DatasetError(f"Неверное число полей в строке {reader.line_num}.")
                record = {k: v.strip() or None for k, v in zip(header, values)}
                # В CSV числа записаны строками. В JSON /predict типы строгие.
                schema = RawDatasetRow if None in record.values() else DatasetRowChurn
                try:
                    row = schema.model_validate(record, strict=False)
                except ValidationError as exc:
                    field = exc.errors()[0]["loc"][0]
                    raise DatasetError(
                        f"Недопустимое значение в строке {reader.line_num}, поле {field}."
                    ) from exc
                rows.append(row.model_dump())
    except (OSError, UnicodeError, csv.Error) as exc:
        raise DatasetError("Не удалось прочитать churn_dataset.csv.") from exc

    if not rows:
        raise DatasetError("В датасете нет строк.")
    return pd.DataFrame(rows, columns=header)


def to_rows(df: pd.DataFrame) -> list[RawDatasetRow]:
    clean = df.astype(object).where(df.notna(), None)
    return [RawDatasetRow.model_validate(row) for row in clean.to_dict("records")]


def class_distribution(y: pd.Series) -> ClassDistribution:
    counts = y.value_counts().sort_index()
    shares = counts / counts.sum()
    return ClassDistribution(
        counts={int(label): int(count) for label, count in counts.items()},
        shares={int(label): round(float(share), 4) for label, share in shares.items()},
    )
