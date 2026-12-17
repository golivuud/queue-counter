# Подсчёт посетителей и оценка очередей

[Отчёт по практике (PDF)](report.pdf) и [редактируемая версия (Word)](report.docx).

Задание 06 — [итоговая проверка на MOT17 и MOT20](06.md), [подсчёт людей на ShanghaiTech](06.md#shanghaitech) и [демонстрация](06.md#демонстрация).

Задание 05 — [демонстрация без установки](05.md) и [инструкция по локальному запуску](05.md#локальный-запуск).

Учебная НИР. В `01.docx` постановка задачи, в `02.ipynb` анализ данных, в `03.ipynb` базовое решение и проверка, в `04.ipynb` сравнение вариантов трекера. `baseline.py` обрабатывает видео.

## Локальный запуск веб-приложения в WSL

[Скачайте проект](https://github.com/golivuud/queue-counter/archive/refs/heads/main.zip) и распакуйте архив. В терминале из папки с файлом `app.py` выполните

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python app.py
```

После запуска сервера откройте `http://127.0.0.1:8050/` в браузере на том же компьютере и нажмите «Смотреть». Адрес работает только при запущенном сервере. Для просмотра [скриншотов](05.md) запускать сервер не нужно.

## Запуск базового решения в WSL

Положите своё видео в корень проекта под именем `video.mp4`. Выполните из этой же папки:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python baseline.py video.mp4 --output queue.jsonl
```

Настройки, выбранные в 04, можно загрузить параметром `--tracker-config experiment_results/tracker.json`.

Результат записывается в `queue.jsonl`. Зоны задаются параметрами `--waiting x1 y1 x2 y2` и `--service x1 y1 x2 y2` в пикселях. Если известна площадь зоны ожидания, передайте её в м² через `--area`.

Для ноутбуков распакуйте [MOT17](https://motchallenge.net/data/MOT17/) и [MOT20](https://motchallenge.net/data/MOT20/) в `data/`, чтобы были папки `data/MOT17/train` и `data/MOT20/train`. Достаточно файлов `seqinfo.ini`, `gt/gt.txt` и `det/det.txt`. Из [архива ShanghaiTech](https://www.kaggle.com/datasets/tthien/shanghaitech) поместите только папки `part_A` и `part_B` в `data/ShanghaiTech`. Запустите ноутбуки в VS Code с ядром `.venv/bin/python`.
