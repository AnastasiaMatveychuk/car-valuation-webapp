from __future__ import annotations

import json
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[1]
METRICS_PATH = ROOT_DIR / "artifacts" / "metrics" / "price" / "price_metrics.json"


def _print_metrics(title: str, values: dict[str, float]) -> None:
    print(title)
    print(f"  MAE:   {values['mae']:,.2f} RUB".replace(",", " "))
    print(f"  RMSE:  {values['rmse']:,.2f} RUB".replace(",", " "))
    print(f"  MAPE:  {values['mape'] * 100:.2f} %")
    if "r2" in values:
        print(f"  R2:    {values['r2']:.4f}")


def main() -> None:
    if not METRICS_PATH.exists():
        raise SystemExit("Файл с метриками не найден. Сначала запустите `python ml/train_price_model.py`.")

    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    dataset = metrics["dataset"]
    selected = metrics["selected_baseline_model"]
    print("Оценка модели стоимости")
    print(f"Источник: {dataset['source']}")
    print(f"Область: {dataset['scope']}")
    print(f"Количество объявлений: {dataset['rows_after_scope_filter']}")
    print(f"Выбранный алгоритм: {selected['name']}")
    _print_metrics("\nНеизменяемая тестовая часть реальных объявлений", selected["frozen_test_metrics"])
    interval = metrics.get("prediction_interval", {})
    if interval:
        print(
            f"95% калиброванный диапазон: ±{interval['half_width_rub']:,.0f} RUB "
            f"({interval['calibration_cases']} наблюдений).".replace(",", " ")
        )

    functional = metrics.get("functional_validation")
    if functional:
        print(f"\nСквозная функциональная проверка: {functional['processed_cases']} случаев")
        print(f"Успешно обработано: {functional['successful_cases']}")


if __name__ == "__main__":
    main()
