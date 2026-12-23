# Запуск Qwen3.5-0.8B с LoRA, DPO и GRPO

Шкарбан Степан М05-601б

## Адаптеры LoRA на GitHub Releases

Ссылки для релиза `v1.0` пока шаблонные. При публикации замените `OWNER/REPO` на владельца и имя репозитория в обеих ссылках.

| Метод | Архив | Куда распаковать |
|---|---|---|
| DPO, β = 0.1 | [adapter_dpo.zip](https://github.com/s-shkarban/hw04_dpo_grpo/releases/tag/v1.0/adapter_dpo.zip) | `adapters/dpo/` |
| GRPO | [adapter_grpo.zip](https://github.com/s-shkarban/hw04_dpo_grpo/releases/tag/v1.0/adapter_grpo.zip) | `adapters/grpo/` |

Проект сравнивает базовую модель и два адаптера на математических задачах GSM8K. Для полного эксперимента выберите один способ запуска — [ноутбук Kaggle](hw4.ipynb) или команды Bash ниже. Для получения ответов с готовым адаптером можно сразу перейти к последнему разделу после установки зависимостей.

## Что понадобится

- Одна видимая CUDA GPU. Целевая конфигурация — T4 с 16 ГБ видеопамяти и установленным PyTorch с поддержкой CUDA.
- Доступ в интернет для установки пакетов и загрузки `Qwen/Qwen3.5-0.8B`.
- Исходные данные из материалов задания. Поместите их в папку `data/` рядом со скриптами.

| Файл | Строк | Назначение |
|---|---:|---|
| `data/train.jsonl` | 7 173 | Сбор пар и обучение |
| `data/dev.jsonl` | 300 | Оценка качества и разбор ошибок |
| `data/test_inputs.jsonl` | 1 319 | Финальные предсказания без эталонов |

## Вариант 1. Kaggle

1. Создайте приватный Dataset с файлами проекта. Включите все корневые `.py`, `requirements.txt`, `report.md`, **сам файл `hw4.ipynb`** и папку `data/`. Ноутбук нужен также внутри Dataset для автоматической проверки.
2. Импортируйте `hw4.ipynb` как Kaggle Notebook. Подключите Dataset через **Add Input**, выберите GPU и включите **Internet**. Если доступны две T4, код использует первую.
3. Выполните две первые ячейки с кодом. Первая копирует файлы из `/kaggle/input` в `/kaggle/working/LLM_HW4` и устанавливает зависимости. Вторая запускает тесты и показывает GPU. После перезапуска ядра повторите обе ячейки.
4. Выполните раздел **Сессия 1**. Он оценивает базовую модель, собирает пары и обучает DPO с β = 0.1 и β = 0.3 на одних и тех же парах.
5. Выполните **Сессию 2**, затем сравнение на dev и разбор ошибок. После каждой основной модели запускайте следующую ячейку с предсказаниями на тесте. Для абляции достаточно dev.

### Как продолжить в новой сессии

До завершения сессии сохраните папки `runs/`, `adapters/` и файлы `test_answers_*.jsonl`. После подготовки новой сессии верните их в `/kaggle/working/LLM_HW4/` с прежней структурой. Если у вас остались ответы dev от предыдущей версии, перенесите их в `runs/`. Повторный запуск обучения начинает прогон заново.

Если ячейка подготовки сообщает «Ожидается одна папка», проверьте, что все файлы кода лежат вместе, а три JSONL находятся в одной папке. Отключите дубликаты проекта или данных в Add Input.

## Вариант 2. Терминал Linux или Colab

Выполняйте команды из корня проекта. В Colab сначала перейдите в каталог проекта через `%cd`, затем добавьте `%%bash` первой строкой ячейки с командами. При разделении на несколько Bash-ячеек повторяйте `export CUDA_VISIBLE_DEVICES=0` в каждой.

```bash
export CUDA_VISIBLE_DEVICES=0
python -m pip install -r requirements.txt
python test_project.py

# Первая сессия
python predict.py --adapter none --input data/dev.jsonl --output runs/dev_answers_base.jsonl --stats runs/dev_base.json
python predict.py --adapter none --input data/test_inputs.jsonl --output test_answers_base.jsonl
python score.py --pred runs/dev_answers_base.jsonl --ref data/dev.jsonl
python collect_pairs.py
python train.py dpo
python predict.py --adapter adapters/dpo --input data/dev.jsonl --output runs/dev_answers_dpo.jsonl --stats runs/dev_dpo.json
python predict.py --adapter adapters/dpo --input data/test_inputs.jsonl --output test_answers_dpo.jsonl
python train.py dpo_ablation
python predict.py --adapter adapters/dpo_ablation --input data/dev.jsonl --output runs/dev_answers_dpo_ablation.jsonl --stats runs/dev_dpo_ablation.json

# Вторая сессия после установки зависимостей
python train.py grpo
python predict.py --adapter adapters/grpo --input data/dev.jsonl --output runs/dev_answers_grpo.jsonl --stats runs/dev_grpo.json
python predict.py --adapter adapters/grpo --input data/test_inputs.jsonl --output test_answers_grpo.jsonl
python score.py --pred runs/dev_answers_grpo.jsonl --ref data/dev.jsonl --base runs/dev_answers_base.jsonl
python evaluate.py

```

Сохраняйте параметр `--stats` во всех четырёх запусках на dev. Скрипт `evaluate.py` использует эти файлы для расчёта средней длины ответа. При стандартных настройках [config.py](config.py) каждый метод получает 500 задач × 4 решения. Абляция DPO повторно использует собранные пары.

## Как проверить результаты

| Путь | Что проверить |
|---|---|
| `runs/collection.json`, `runs/pairs.jsonl` | Число генераций, время сбора и полученные пары |
| `adapters/dpo/`, `adapters/grpo/`, `adapters/dpo_ablation/` | Сохранённые адаптеры |
| `experiments.csv` | Четыре строки результатов, включая базу и абляцию |
| `reward_curve.png` | Средняя награда GRPO по шагам |
| `runs/diagnostics.json` | Тест Макнемара, расход памяти и доля ответов с числом |
| `runs/review.json` | Примеры ошибок для ручного разбора в [report.md](report.md) |
| `test_answers_base.jsonl`, `test_answers_dpo.jsonl`, `test_answers_grpo.jsonl` | По 1 319 уникальных ID в каждом файле |

После генерации всех трёх файлов повторно запустите `python evaluate.py`. Проверьте, что для DPO и GRPO значение `test_format` не ниже 0.95. Это доля ответов с числом после `####`. Точность измеряется на dev, поскольку тестовые эталоны закрыты.

## Подготовка релиза после обучения

Выполните эту ячейку в Kaggle после обучения обоих основных адаптеров. Она проверит наличие конфигурации и весов и поместит их прямо в корень каждого ZIP-архива.

```python
from pathlib import Path
from zipfile import ZipFile

root = Path("/kaggle/working/LLM_HW4")
for method in ("dpo", "grpo"):
    folder = root / "adapters" / method
    files = [folder / "adapter_config.json", folder / "adapter_model.safetensors"]
    for path in files:
        if not path.is_file() or not path.stat().st_size:
            raise FileNotFoundError(f"Файл отсутствует или пуст — {path}")
    archive = root / f"adapter_{method}.zip"
    with ZipFile(archive, "w") as output:
        for path in files:
            output.write(path, arcname=path.name)
    print(archive)
```

Скачайте оба архива из Kaggle. В разделе **Releases** репозитория создайте релиз с тегом `v1.0`, прикрепите оба ZIP-файла без переименования и опубликуйте релиз. Проверьте ссылки в начале README. Адаптер абляции `dpo_ablation` для воспроизведения трёх тестовых файлов не требуется.

## Предсказания с готовым адаптером

Скачайте архивы из таблицы в начале README в корень проекта. Поместите `test_inputs.jsonl` в папку `data/`. Для проверки на подмножестве можно указать другой JSONL с полями `id` и `question`. Выполните команды из корня проекта в чистом каталоге без ранее обученных адаптеров.

```bash
export CUDA_VISIBLE_DEVICES=0
python -m pip install -r requirements.txt
python -m zipfile -e adapter_dpo.zip adapters/dpo
python -m zipfile -e adapter_grpo.zip adapters/grpo
python predict.py --adapter adapters/dpo --input data/test_inputs.jsonl --output predictions_dpo.jsonl
python predict.py --adapter adapters/grpo --input data/test_inputs.jsonl --output predictions_grpo.jsonl
```

Вместо `adapters/grpo` можно указать путь к DPO-адаптеру, ID адаптера на Hugging Face Hub или `none` для базовой модели. Скрипт выполняет жадную генерацию до 256 новых токенов. Каждая выходная строка содержит `id`, полный текст `text` и извлечённое число `answer`. При отсутствии числа после маркера поле `answer` равно `null`.
