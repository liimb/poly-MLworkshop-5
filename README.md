# Классификация осколков стекла Средиземья

- `notebooks/glass_research.ipynb` - основной рабочий файл.
- `data/lord_of_the_rings.csv` - исходные данные, разделитель `@`.
- `.python-version`, `pyproject.toml`, `uv.lock` - воспроизводимое окружение.

В ноутбуке выполнены предварительный анализ, заполнение пропусков, кодирование
цели и ЛР 3 (разделы 1.6–1.7): IQR/Z-score, Isolation Forest/One-Class SVM,
визуализация PCA и обоснование сохранения найденных редких образцов.
Границы и детекторы обучаются на train; test остаётся для итоговой оценки.
Разделы 2–6 пока содержат только заголовки.

## Запуск

Из папки:

```powershell
uv sync --locked
uv run --locked jupyter lab notebooks/glass_research.ipynb
```

В Jupyter выбрать ядро Python проекта и выполнить **Restart Kernel and Run All Cells**.
Используется Python 3.14.7 и seed 42. 
