# Запуск сравнения детекторов в Google Colab

1. В папке `vkr_car_project` на Google Диске должны получиться следующие пути:

   ```text
   vkr_car_project/
   ├── CarDD_release/
   ├── ml/prepare_cardd_yolo.py
   ├── ml/compare_damage_detectors.py
   ├── config/detector_comparison.json
   └── compare_cardd_detectors_colab.ipynb
   ```

   Папка `CarDD_release` должна содержать ранее загруженный набор CarDD. Остальные файлы находятся в этом архиве.
2. Откройте `compare_cardd_detectors_colab.ipynb` в Google Colab.
3. В Colab выберите среду выполнения с GPU: «Среда выполнения» → «Сменить среду выполнения» → «T4 GPU».
4. Выполните все ячейки сверху вниз. Набор CarDD должен остаться в папке `vkr_car_project/CarDD_release`.
5. После завершения скачайте папку `cardd_detector_comparison_output` с Google Диска и передайте её для обновления таблиц и рисунков ВКР.

Ноутбук сначала обучает обе модели и выбирает кандидат только по метрике `mAP@0,5` на валидационной части CarDD. После выбора он однократно рассчитывает итоговые метрики выбранной модели на test split. Для обеих моделей дополнительно измеряется время последовательного инференса после одинакового прогрева на одних и тех же изображениях валидации.

Итоговые файлы: `detector_comparison.csv` с метриками выбора и временем обработки, `detector_per_class_metrics.csv` с метриками по классам, `detector_comparison.json` с полным протоколом, параметрами среды и единственной итоговой оценкой на test split.
