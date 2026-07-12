# Transcriber

Конвертер аудио/видео в текст с помощью OpenAI Whisper.

Поддерживает множество входных форматов (MP4, MP3, WAV, M4A, OGG, FLAC, WebM, MKV, AVI, MOV) и выходных форматов (SRT, VTT, TXT, JSON, TSV).

## Features

- Множество выходных форматов: SRT, VTT, TXT, JSON, TSV
- Автоопределение GPU (CUDA) — использует видеокарту если доступна
- Батч-обработка — передай директорию, и все файлы будут обработаны
- Два бэкенда: OpenAI Whisper и faster-whisper (~4x быстрее на CPU)
- Автоопределение языка
- Работает на CPU (без видеокарты)

## Requirements

* Python 3.9+
* FFmpeg (обязательно)
* ОС: Windows / Linux / macOS

## Installation

### 1. Установить FFmpeg

#### Windows
```bash
choco install ffmpeg
```
или скачать с https://ffmpeg.org/download.html и добавить в PATH.

#### Linux (Ubuntu / Debian)
```bash
sudo apt update && sudo apt install -y ffmpeg
```

#### macOS
```bash
brew install ffmpeg
```

Проверка:
```bash
ffmpeg -version
```

### 2. Виртуальное окружение

```bash
python -m venv env
```

Активация:

```bash
# Windows (Git Bash / PowerShell)
source env/Scripts/activate

# Linux / macOS
source env/bin/activate
```

### 3. Зависимости

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

## Usage

### Транскрибировать видео в субтитры

```bash
python cli.py input/video.mp4
```

Результат: `output/video.srt`

### Транскрибировать запись митинга и получить чистый текст

```bash
python cli.py input/meeting-2026-07-10.mp4 --format txt
```

Результат: `output/meeting-2026-07-10.txt` — чистый текст без таймкодов, можно сразу скинуть в ChatGPT/Claude для саммари.

### Получить субтитры + текст + JSON одним запуском

```bash
python cli.py input/lecture.mp3 --format srt vtt txt json
```

Результат:
```
output/lecture.srt   — субтитры для видеоплеера
output/lecture.vtt   — субтитры для веб-плеера
output/lecture.txt   — чистый текст
output/lecture.json  — структурированный (сегменты + метаданные)
```

### Выбор модели

```bash
# Быстро, низкое качество (для проверки что всё работает)
python cli.py input/video.mp4 --model tiny

# Баланс скорость/качество (по умолчанию)
python cli.py input/video.mp4 --model small

# Лучшее качество (медленно, требует много RAM)
python cli.py input/video.mp4 --model large
```

Доступные модели: `tiny`, `base`, `small` (по умолчанию), `medium`, `large`

### Принудительно задать язык

```bash
# Если автоопределение ошибается
python cli.py input/video.mp4 --lang ru

# Английский
python cli.py input/podcast.mp3 --lang en
```

### Быстрый бэкенд (faster-whisper)

faster-whisper работает ~4x быстрее оригинального Whisper на CPU и потребляет меньше памяти:

```bash
pip install faster-whisper
python cli.py input/video.mp4 --backend faster-whisper
```

По умолчанию (`--backend auto`) используется faster-whisper если установлен, иначе — OpenAI Whisper.

### Батч-обработка (все файлы в директории)

```bash
# Все аудио/видео в папке input/
python cli.py input/

# С указанием формата и модели
python cli.py input/ --format srt txt --model medium
```

Модель загружается один раз и переиспользуется для всех файлов.

### Выбор выходной директории

```bash
python cli.py input/video.mp4 --output results/subtitles/
```

### Dry-run (посмотреть что будет сделано без запуска)

```bash
python cli.py input/ --dry-run --format srt vtt json
```

Вывод:
```
Would transcribe 3 file(s):

  meeting.mp4
    -> output/meeting.srt
    -> output/meeting.vtt
    -> output/meeting.json
  lecture.mp3
    -> output/lecture.srt
    ...
```

### Все опции

```
python cli.py --help

positional arguments:
  input                 Path to audio/video file, or directory for batch processing

options:
  --model, -m           Whisper model size (default: small)
  --lang, -l            Force language (e.g. ru, en)
  --format, -f          Output format(s): srt, vtt, txt, json, tsv (default: srt)
  --output, -o          Output directory (default: ./output/)
  --backend, -b         Backend: auto, whisper, faster-whisper (default: auto)
  --dry-run             Show what would be done without transcribing
  --verbose, -v         Verbose output
```

## Output Formats

| Формат | Расширение | Описание | Пример использования |
|--------|-----------|----------|---------------------|
| SRT | `.srt` | Субтитры с таймкодами (SubRip) | Видеоплеер, YouTube |
| VTT | `.vtt` | Субтитры для веб (WebVTT) | HTML5 video, браузер |
| TXT | `.txt` | Чистый текст без таймкодов | Копипаста в AI для саммари |
| JSON | `.json` | Структурированный (сегменты + метаданные) | Интеграция с другими системами |
| TSV | `.tsv` | Табличный (start / end / text) | Excel, аналитика |

## Testing

```bash
# Запуск тестов (coverage подключается автоматически через pytest.ini)
pytest -v
```

### Что показывает coverage

- **Stmts** — сколько строк кода в файле
- **Miss** — сколько строк НЕ были выполнены ни одним тестом
- **Cover** — процент покрытия
- **Missing** — номера непокрытых строк (можно сразу открыть и посмотреть)

### Флаги pytest-cov (настроены в pytest.ini)

| Флаг | Что делает |
|------|-----------|
| `--cov=transcriber` | Считать покрытие только для пакета `transcriber/` (без тестов, venv и пр.) |
| `--cov-report=term-missing` | Вывести отчёт в терминал + столбец Missing с номерами непокрытых строк |

### Другие полезные варианты (можно передать вручную)

```bash
# HTML-отчёт — открыть htmlcov/index.html в браузере, кликабельные файлы
pytest -v --cov-report=html

# Упасть если покрытие ниже 90%
pytest -v --cov-fail-under=90

# Без coverage (переопределить pytest.ini)
pytest -v -p no:cov
```
