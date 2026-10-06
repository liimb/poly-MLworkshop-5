# Классификация осколков стекла Средиземья

- `notebooks/glass_research.ipynb` - основной рабочий файл.
- `data/lord_of_the_rings.csv` - исходные данные, разделитель `@`.
- `.python-version`, `pyproject.toml`, `uv.lock` - воспроизводимое окружение.

## Запуск

Из папки:

```powershell
uv sync --locked
uv run --locked jupyter lab notebooks/glass_research.ipynb
```

В Jupyter выбрать ядро Python проекта и выполнить **Restart Kernel and Run All Cells**.
Используется Python 3.14.7 и seed 42. 
