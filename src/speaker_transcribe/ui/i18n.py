"""Interface translations (English and Russian).

English strings are the keys; `tr` returns the Russian text when the interface
language is RU. The interface language never changes the language a recording
is transcribed in.
"""

from __future__ import annotations

import streamlit as st

RU: dict[str, str] = {
    "Disk": "На диске",
    "Disk and RAM": "Диск и память",
    "Peak RAM on M4 Pro": "Пик ОЗУ на M4 Pro",
    (
        "Approximate disk sizes vary by backend. RAM is the measured peak of one M4 "
        "Pro worker on short clips or full meetings for diarization. A dash means "
        "unmeasured."
    ): (
        "Размеры на диске примерные и зависят от движка. Пик памяти одного процесса "
        "на M4 Pro измерен на коротких фрагментах речи, для диаризации — на полных "
        "встречах. Прочерк означает, что замеров нет."
    ),
    ("MLX repository unavailable? Choose faster-whisper under Computing if installed."): (
        "Репозиторий MLX недоступен? Если установлен faster-whisper, выберите его в "
        "настройках вычислений."
    ),
    "Manage storage": "Управление хранилищем",
    "Model cache": "Кэш моделей",
    "Incomplete downloads": "Незавершённые загрузки",
    "Preview cache": "Кэш предпросмотра",
    "Audio and video previews": "Предпросмотр аудио и видео",
    "No cached files found.": "Кэш пуст.",
    (
        "Sizes include shared files and all cached revisions. Other apps may use "
        "them. Removing a repository removes all its cached variants. Previews "
        "regenerate on demand. Recordings and transcripts stay intact."
    ): (
        "Размеры учитывают общие файлы и все версии. Удаление репозитория затронет "
        "все его локальные варианты, в том числе используемые другими приложениями. "
        "Предпросмотр создаётся заново по запросу. Записи и расшифровки сохранятся."
    ),
    "Wait for downloads and processing to finish.": "Дождитесь окончания загрузки и обработки.",
    "I confirm permanent deletion of the selected files.": "Удалить файлы безвозвратно.",
    "Delete selected": "Удалить выбранное",
    "Cache changed. Reopen storage.": "Содержимое изменилось. Откройте хранилище заново.",
    "Download in progress": "Идёт загрузка",
    "Word timestamps (slower)": "Метки времени слов (медленнее)",
    "Editor tools": "Инструменты редактора",
    "Playback speed": "Скорость воспроизведения",
    "Pause after each line": "Пауза после реплики",
    "All speakers": "Все говорящие",
    "Bookmarks only": "Только закладки",
    "Bookmark": "Закладка",
    "Comment": "Комментарий",
    "Merge speakers": "Объединить говорящих",
    "Keep speaker": "Оставить говорящего",
    "Reassign all lines from": "Переназначить все реплики говорящего",
    "Continuous text": "Сплошной текст",
    "Full screen": "На весь экран",
    "Exit full screen": "Выйти из полноэкранного режима",
    "Keyboard shortcuts": "Горячие клавиши",
    "Back / forward 5 s": "Назад / вперёд на 5 с",
    "Play / pause": "Пуск / пауза",
    "Edit timecodes": "Редактировать таймкоды",
    "Adjust line on waveform": "Границы на волне",
    "Approximate word timing": "Примерное время слов",
    "Model word timing": "Время слов от модели",
    "No matching lines": "Нет подходящих реплик",
    "Previous / next line": "Предыдущая / следующая реплика",
    "Click a word to seek": "Нажмите на слово для перемотки",
    "Full screen unavailable.": "Полноэкранный режим недоступен в этом окне.",
    "Interface and export": "Интерфейс и экспорт",
    "Computing": "Вычисления",
    "Speaker count": "Число говорящих",
    "Custom": "Вручную",
    "Sets speakers and silence filtering for the next run.": (
        "Задаёт число говорящих и фильтр тишины для следующей обработки."
    ),
    "Reference transcript for WER": "Эталон для расчёта WER",
    "Correct text for this selection": "Правильный текст выделенного фрагмента",
    "Compare with": "Сравнить с",
    "WER ignores case and punctuation. Use for languages with word spaces.": (
        "WER не учитывает регистр и пунктуацию. Подходит для языков с пробелами между словами."
    ),
    "Time includes model loading. Repeating a run may be faster.": (
        "Время включает загрузку модели. Повторный запуск может быть быстрее."
    ),
    "Peak RAM, Studio and workers": "Пик памяти Studio и рабочих процессов",
    "Preview speaker changes": "Проверить распределение реплик",
    "I checked the speaker assignments": "Я проверил распределение реплик",
    "Dictionaries": "Словари",
    "Active dictionary": "Активный словарь",
    "Dictionary name": "Название словаря",
    "Terms and rules": "Термины и замены",
    "Save and activate": "Сохранить и включить",
    "Export dictionary": "Скачать словарь",
    "Remove this dictionary": "Удалить этот словарь",
    "Invalid or duplicate rule": "Ошибка или повтор правила",
    "Context prompt": "Контекст распознавания",
    "Translate speech to": "Перевести речь на",
    "Speaker identification model": "Модель определения говорящих",
    "Audio and speakers": ("Аудио и говорящие"),
    "Use pyannote to set a speaker range. Nemotron counts speakers automatically.": (
        "В pyannote можно задать число говорящих. Nemotron определяет его автоматически."
    ),
    "Automatic speaker detection · Up to 8 speakers": ("Автоопределение · до 8 говорящих"),
    "First download": ("Первая загрузка"),
    "Know the exact count? Set both values to the same number.": (
        "Если число говорящих известно, укажите его в обоих полях."
    ),
    "Minimum": ("Минимум"),
    "Maximum": ("Максимум"),
    "Minimum cannot exceed maximum.": ("Минимум не может быть больше максимума."),
    "Token found in settings.": ("Токен найден в настройках."),
    "Without a token, select Nemotron 3 or turn off speaker identification.": (
        "Без токена выберите Nemotron 3 или отключите определение говорящих."
    ),
    "Install the selected engine in Settings.": ("Установите выбранный движок в настройках."),
    "Set up Nemotron 3 in Settings → Identify speakers.": (
        "Настройте Nemotron 3 в разделе «Настройки → Определять говорящих»."
    ),
    "In Settings, enter a Hugging Face token for pyannote or select Nemotron 3.": (
        "В настройках введите токен Hugging Face для pyannote или выберите Nemotron 3."
    ),
    "Transcription only": ("Без разделения по голосам"),
    "Realtime model in file mode. Timestamps follow audio windows.": (
        "Режим обработки файлов. Время реплик соответствует границам фрагментов аудио."
    ),
    "Whisper and Qwen3-ASR use terms as context. All engines support replacements.": (
        "Whisper (MLX и faster-whisper) и Qwen3-ASR используют термины как подсказки. "
        "Замены работают на всех движках."
    ),
    "This engine only applies replacement rules after recognition.": (
        "Для выбранной модели работают только замены после распознавания."
    ),
    "One name or term per line. Use old => new for literal replacements.": (
        "Один термин или имя на строку. Формат замены «ошибка => правильный вариант»."
    ),
    "Plain text or comma-separated names, without instructions or JSON.": (
        "Обычный текст или имена через запятую. Без инструкций и JSON."
    ),
    "Enter a unique name and at least one term.": (
        "Укажите уникальное название и хотя бы один термин."
    ),
    "Selection changed. Select the text again.": "Текст изменился. Выделите его заново.",
    "Estimated from the text. Listen and adjust the audio boundaries in seconds.": (
        "Время оценено по тексту. Прослушайте отрывок и уточните границы в секундах."
    ),
    "Preview edited line": "Реплика после замены",
    "Versions": "Версии",
    "Compare with previous version": "Сравнить с предыдущей версией",
    "Version restored.": "Версия восстановлена.",
    "Saved transcript": "Сохранённая расшифровка",
    "Changes": "Изменения",
    "Added": "Добавлено",
    "Removed": "Удалено",
    "Changed": "Изменено",
    "Before": "Было",
    "Now": "Стало",
    "Timing only": "Только таймкоды",
    "Include timing-only changes": "Показать также изменения только в таймкодах",
    "No differences in text, speakers or timing.": "Текст, спикеры и таймкоды совпадают.",
    "Review": "Проверить",
    "Repeated text": "Повтор текста",
    "Long pause": "Длинная пауза",
    "Dense speech": "Много текста за короткое время",
    "Overlapping lines": "Реплики пересекаются",
    "Empty line": "Пустая реплика",
    "No flags": "Замечаний нет",
    "Save version": "Сохранить версию",
    "Saved versions": "Сохранённые версии",
    "No saved versions yet.": "Сохранённых версий пока нет.",
    "Same text": "Текст совпадает",
    "Restore version": "Восстановить версию",
    "First differences from current text": "Первые отличия от текущего текста",
    "Compare models": "Сравнить модели",
    "Reprocess selection": "Распознать фрагмент",
    "Choose lines up to 3 minutes. Models run one at a time without diarization.": (
        "Выберите реплики длительностью до 3 минут. Модели запускаются по очереди без диаризации."
    ),
    "Choose a shorter range or split the line in the editor.": (
        "Сократите диапазон или разделите реплику в редакторе."
    ),
    "First line": "Первая реплика",
    "Last line": "Последняя реплика",
    "Listen to selection": "Прослушать фрагмент",
    "Download a compatible model in Settings.": "Скачайте подходящую модель в настройках.",
    "Downloaded models": "Загруженные модели",
    "Run selection": "Распознать фрагмент",
    "Replace selection": "Заменить фрагмент",
    "Run on whole recording": "Распознать всю запись",
    "Speakers will be assigned by time overlap. Check the result.": (
        "Говорящие назначаются по пересечению во времени. Проверьте результат."
    ),
    "The current transcript is saved as a version before replacement.": (
        "Перед заменой текущая расшифровка сохранится как отдельная версия."
    ),
    "History": "История",
    "Pin history": "Закрепить историю",
    "Unpin history": "Открепить историю",
    "Download transcript": "Скачать текст",
    "Export options": "Параметры экспорта",
    "Preset": "Пресет",
    "Interview": "Интервью",
    "Meeting": "Совещание",
    "Lecture": "Лекция",
    "Newest first": "Сначала новые",
    "By name": "По названию",
    "Longest first": "Сначала длинные",
    "Sort": "Сортировка",
    "Today": "Сегодня",
    "Media on disk": "На диске",
    "Cancel": "Отмена",
    "Delete": "Удалить",
    "Could not delete recording": "Не удалось удалить запись",
    "Cached previews will be deleted. Your original file is kept.": (
        "Превью и кэш записи удалятся. Исходный файл останется на месте."
    ),
    "Clear history": "Очистить историю",
    "Delete all recordings, transcripts and edits permanently?": (
        "Удалить все записи, расшифровки и правки безвозвратно?"
    ),
    "Delete all": "Удалить всё",
    "Recording title": "Название записи",
    "Rename": "Переименовать",
    "Find in recording": "Поиск в записи",
    "Replace": "Заменить",
    "Replace with": "Заменить на",
    "Replace all": "Заменить всё",
    "Undo": "Отменить",
    "Redo": "Повторить",
    "Split at cursor": "Разделить у курсора",
    "Merge with next": "Объединить со следующей",
    "Split time is approximate.": "Таймкод разделения примерный.",
    "Different speakers. Keep the first speaker?": "Разные говорящие. Оставить первого?",
    "Shared formats": "Общие форматы",
    "Select all": "Выбрать все",
    "Clear selection": "Снять выбор",
    "Changing the shared formats resets individual choices.": (
        "Изменение общих форматов сбросит индивидуальный выбор."
    ),
    "Individual formats": "Форматы отдельных записей",
    "Reset individual choices": "Сбросить индивидуальный выбор",
    "Customize ZIP": "Выбирать состав ZIP",
    "Choose recordings and formats before downloading.": "Выбор записей и форматов для ZIP.",
    "Search recordings": "Поиск по записям",
    "Name or transcript": "Название или текст",
    "Matches": "Найдено",
    "No matches. Try another query.": "Ничего не найдено. Измените запрос.",
    "Configure ZIP": "Собрать ZIP",
    "Archive settings": "Состав архива",
    "Include recordings": "Записи для выгрузки",
    "Choose one or more formats per recording.": "Выберите форматы отдельно для каждой записи.",
    "Select at least one recording.": "Выберите хотя бы одну запись.",
    "Choose a format for each recording.": "Выберите формат для каждой записи.",
    "Download ZIP": "Скачать ZIP",
    "Files in ZIP": "Файлов в ZIP",
    "Hugging Face access for pyannote": ("Доступ Hugging Face для pyannote"),
    "Open the pyannote model page": ("Откройте страницу модели pyannote"),
    "Sign in and accept the model terms.": ("Войдите в аккаунт и примите условия модели."),
    "Create a token": ("Создайте токен"),
    "Use a Read token from the same account.": ("Выберите тип Read в том же аккаунте."),
    "Paste it below and retry processing.": ("Вставьте токен ниже и повторите обработку."),
    "Fine-grained tokens need read access to public gated repositories.": (
        "Для fine-grained токена разрешите чтение публичных репозиториев "
        "с ограниченным доступом, к которым у вас есть доступ."
    ),
    "The token entered here is kept for this session.": (
        "Введённый токен хранится до конца сессии."
    ),
    "Add a token or turn off speaker identification.": (
        "Добавьте токен или выключите определение говорящих."
    ),
    "Settings": "Настройки",
    "Engine": "Движок",
    "Model": "Модель",
    "Language": "Язык записи",
    "Auto-detect": "Определить автоматически",
    "Backend": "Вычисления",
    "Sequential": "Последовательно",
    "2 files": "2 файла одновременно",
    "4 files": "4 файла одновременно",
    "Parallel processing": "Параллельная обработка",
    "Auto considers the model, device and speaker identification.": (
        "Автовыбор учитывает модель, устройство и разделение говорящих."
    ),
    "Concurrent files": "Одновременно файлов",
    "Processed": "Обработано",
    "Hardware": "Оборудование",
    "Set CPU threads": "Задать число потоков CPU",
    "CPU threads per file": "Потоков CPU на файл",
    "Logical CPUs available": "Доступно логических процессоров",
    "Recognition device": "Устройство распознавания",
    "This model uses CPU.": "Эта модель работает на CPU.",
    "Auto": "Автоматически",
    "Identify speakers": "Определять говорящих",
    "Min speakers": "Мин. говорящих",
    "Max speakers": "Макс. говорящих",
    "Audio range": "Фрагмент записи",
    "Whole file": "Весь файл",
    "First N seconds": "Первые N секунд",
    "Time range": "Интервал",
    "Seconds": "Секунды",
    "Start (s)": "Начало (с)",
    "End (s)": "Конец (с)",
    "Advanced settings": "Дополнительные настройки",
    "Recovery for long files": "Если обработка застряла",
    "Try the whole file first": "Сначала обработать файл целиком",
    "Split into chunks when a run stalls": "При зависании разбить на фрагменты",
    "Stall timeout (seconds)": "Таймаут без прогресса (с)",
    "Chunk ladder (minutes)": "Размеры фрагментов (мин)",
    "Fail if some audio stalls at every chunk size": "Ошибка, если фрагмент не обработан",
    "Beam size": "Размер луча",
    "VAD filter (skip silence)": "Пропускать тишину (VAD)",
    "Advanced Whisper parameters": "Параметры Whisper",
    "Temperature": "Температура",
    "Fallback schedule": "Постепенное повышение при сбое",
    "Custom value": "Своё значение",
    "0.0 deterministic": "0.0 · точнее",
    "1.0 creative": "1.0 · свободнее",
    "Condition on previous text": "Учитывать предыдущий текст",
    "Initial prompt": "Подсказка для распознавания",
    "Chunk length (s)": "Длина блока (с)",
    "Compression ratio threshold": "Порог повтора текста",
    "Log probability threshold": "Порог уверенности",
    "No-speech threshold": "Порог тишины",
    "Hallucination silence guard": "Защита от текста на тишине",
    "Silence guard threshold (s)": "Порог защиты (с)",
    "Batch size": "Размер пакета",
    "Upload files": "Загрузить файлы",
    "Add recordings": "Добавить записи",
    "Files in queue": "Файлов в очереди",
    "One settings preset for all files.": "Настройки слева применятся ко всей очереди.",
    "Recordings": "Записи",
    "Lines": "Реплик",
    "No speech": "Нет речи",
    "Reprocess with current settings": "Обработать заново с текущими настройками",
    "Processing this recording…": "Запись обрабатывается…",
    "Processing failed. Previous transcript kept.": (
        "Обработка не удалась. Предыдущая расшифровка сохранена."
    ),
    "Processing finished": "Обработка завершена",
    "Succeeded": "Успешно",
    "Transcript updated": "Расшифровка обновлена",
    "Last updated": "Последнее обновление",
    "Reprocess this recording using the settings on the left.": (
        "Перезапустить эту запись с настройками слева."
    ),
    "The new transcript will appear here. Existing edits will be replaced.": (
        "Новая расшифровка появится здесь. Текущие правки будут заменены."
    ),
    "Start reprocessing": "Начать повторную обработку",
    "Reprocessing failed. The previous transcript and edits are still shown.": (
        "Повторная обработка не удалась. На странице остался прежний текст с правками."
    ),
    "Reprocessing finished. No speech detected. The previous text is in Versions.": (
        "Повторная обработка завершена. Речь не найдена. Прежний текст доступен в разделе «Версии»."
    ),
    "Reprocessing finished. The updated transcript is shown below.": (
        "Повторная обработка завершена. Ниже показан обновлённый текст."
    ),
    "Reprocessing finished. The text is unchanged.": (
        "Повторная обработка завершена. Текст не изменился."
    ),
    "Retry": "Повторить обработку",
    "Remove recording": "Убрать запись",
    "Remove": "Убрать",
    "Delete the local copy, transcript and edits permanently?": (
        "Удалить локальную копию, расшифровку и правки навсегда?"
    ),
    "Export name": "Имя выгрузки",
    "Processing interrupted": "Обработка прервана",
    "Could not save recording": "Не удалось сохранить запись",
    "Saving…": "Сохранение…",
    "Saved locally": "Сохранено на диске",
    "Download all · ZIP": "Скачать всё · ZIP",
    "Cannot save edits. Download before switching files.": (
        "Не удалось сохранить правки. Скачайте результат до переключения."
    ),
    "Off": "Выключено",
    "Skip silence before transcription": "Фильтр тишины перед распознаванием",
    "Keep original timestamps. GigaAM VAD downloads once.": (
        "Таймкоды сохраняются. Модель GigaAM VAD скачивается один раз."
    ),
    "Local path": "Файлы на компьютере",
    "Local files, one path per line": "Пути к файлам, по одному на строку",
    "Check file path and format": "Проверьте путь и формат файла",
    "Audio or video file": "Аудио или видео",
    "Path to an existing file on this machine": "Путь к файлу на этом компьютере",
    "Choose files": "Выбрать файлы",
    "Recordings on this computer": "Записи на компьютере",
    "Folder path": "Путь к папке",
    "Go": "Перейти",
    "There is no such folder.": "Такой папки нет.",
    "Home folder": "Домашняя папка",
    "Movies": "Фильмы",
    "Videos": "Видео",
    "Music": "Музыка",
    "Documents": "Документы",
    "Desktop": "Рабочий стол",
    "Downloads": "Загрузки",
    "Drives": "Диски",
    "Up one level": "На уровень выше",
    "This folder cannot be opened. Is the disk connected?": (
        "Папка не открывается. Подключён ли диск?"
    ),
    "No audio or video in this folder.": "Аудио и видео здесь нет.",
    "Not everything is shown. Type a path above to go further.": (
        "Показано не всё. Чтобы открыть остальное, введите путь выше."
    ),
    "Tick recordings in any folders.": "Отметьте записи, можно в разных папках.",
    "Files selected": "Выбрано файлов",
    "Tick this folder": "Отметить все здесь",
    "Untick this folder": "Снять все здесь",
    "Add files": "Добавить",
    "Permission denied for this folder.": "Нет доступа к этой папке.",
    "File not found.": "Файл не найден.",
    "Transcribe": "Начать обработку",
    "Transcript": "Расшифровка",
    "Working…": "Обработка…",
    "Done": "Готово",
    "Total time": "Общее время",
    "Failed": "Ошибка",
    "Preparing…": "Подготовка…",
    "elapsed": "прошло",
    "left": "осталось",
    "Downloaded and ready": "Скачана и готова к работе",
    "Download model": "Скачать модель",
    "Downloading model…": "Скачивание модели…",
    "Another model is downloading.": "Сейчас скачивается другая модель.",
    "Retry download": "Повторить скачивание",
    "Download required": "Нужно скачать модель",
    "Choose a model, then download it before processing a file.": (
        "Выберите модель и скачайте её до начала обработки файла."
    ),
    "Model download failed": "Не удалось скачать модель",
    "Model is ready": "Модель готова",
    "Install the engine first": "Сначала установите движок",
    "This engine needs an optional package.": "Для этого движка нужен дополнительный пакет.",
    "Installing it removes {engine}: they need different Transformers versions.": (
        "Установка удалит {engine}: им нужны разные версии Transformers."
    ),
    "Install engine": "Установить движок",
    "Installing engine…": "Установка движка…",
    "Engine installation failed": "Не удалось установить движок",
    "Engine installed. Download its model next.": (
        "Движок установлен. Теперь скачайте его модель."
    ),
    "Restart the app to use the installed engine.": (
        "Перезапустите приложение, чтобы использовать установленный движок."
    ),
    "Install from a terminal instead:": "Или установите из терминала:",
    "Run this app from the project environment to install here.": (
        "Запустите приложение из окружения проекта, чтобы установить движок здесь."
    ),
    "Recording language": "Язык записи",
    "Transcription": "Распознавание",
    "Speaker identification": "Определение говорящих",
    "off": "выключено",
    "No token needed": "Токен не нужен",
    "Hugging Face token": "Токен Hugging Face",
    "Ready offline": "Работает без сети",
    "A Hugging Face token is needed once to download the speaker model.": (
        "Чтобы скачать модель для разделения говорящих, один раз потребуется токен Hugging Face."
    ),
    "Which model should I choose?": "Какую модель выбрать?",
    "languages": "языков",
    "No speech detected in the selected fragment.": "В выбранном фрагменте речь не найдена.",
    "Speaker-aware transcription": "Расшифровка с разделением говорящих",
    "Transcribe locally and identify speakers. Your files stay on this machine.": (
        "Распознавайте речь и разделяйте говорящих локально. Файлы остаются на вашем компьютере."
    ),
    "Upload a file, then start transcription. Download the model first.": (
        "Добавьте аудио или видео и запустите обработку. Сначала скачайте выбранную модель."
    ),
    "Add a recording": "Добавьте запись",
    "Source": "Источник",
    "Download the selected model in Settings to start processing.": (
        "Скачайте выбранную модель в настройках, чтобы начать обработку."
    ),
    "Choose the transcription engine. Whisper is the default.": (
        "Выберите движок распознавания. По умолчанию используется Whisper."
    ),
    "MLX uses the Apple Silicon GPU. faster-whisper uses CUDA or CPU.": (
        "MLX использует графику Apple Silicon; faster-whisper — CUDA или процессор."
    ),
    "Automatically assign transcript lines to speakers.": (
        "Автоматически назначать говорящих репликам."
    ),
    "Speaker identification needs the full setup (start with --full).": (
        "Для определения говорящих нужна полная установка (запуск с --full)."
    ),
    "Transcription only; you can edit speaker labels later.": (
        "Только распознавание; говорящих можно назначить позже."
    ),
    "If progress stops, retry the recording in smaller pieces.": (
        "Если обработка остановится, повторить её по небольшим фрагментам."
    ),
    "Click a timestamp to play from there. Edit speakers and lines below.": (
        "Нажмите на время, чтобы перейти к нужному месту. Ниже можно править реплики и говорящих."
    ),
    "Edit speakers and lines below, then download your transcript.": (
        "Исправьте реплики и говорящих, затем скачайте расшифровку."
    ),
    "Paste the token in Settings, or turn off speaker identification.": (
        "Вставьте токен в настройках или отключите определение говорящих."
    ),
    "This step reports time but no live percentage.": (
        "Для этого шага видно время, но нет процента выполнения."
    ),
    "Last run": "Последний запуск",
    # GigaAM version and model picker
    "GigaAM version": "Версия GigaAM",
    "v4 supports Russian and English, Multilingual-v2 supports 21 languages; "
    "both add punctuation and capitals (PyTorch).": (
        "v4 поддерживает русский и английский, Multilingual-v2 — 21 язык; "
        "обе расставляют пунктуацию и заглавные буквы (PyTorch)."
    ),
    "21 languages, auto-detected · punctuation and capitals, RNN-T decoder": (
        "21 язык, определяется автоматически · с пунктуацией и заглавными буквами, декодер RNN-T"
    ),
    "Russian / English · punctuation and capitals, RNN-T decoder": (
        "Русский / английский · с пунктуацией и заглавными буквами, декодер RNN-T"
    ),
    "Russian / English · punctuation and capitals, CTC decoder": (
        "Русский / английский · с пунктуацией и заглавными буквами, декодер CTC"
    ),
    "v3 is newer and more accurate. Its e2e models add punctuation and capitals.": (
        "v3 новее и точнее. Модели e2e расставляют знаки препинания и заглавные буквы."
    ),
    "recommended": "рекомендуется",
    "Russian · punctuation and capitals, RNN-T decoder, best accuracy": (
        "Русский · с пунктуацией и заглавными буквами, декодер RNN-T, лучшая точность"
    ),
    "Russian · punctuation and capitals, CTC decoder, slightly faster": (
        "Русский · с пунктуацией и заглавными буквами, декодер CTC, чуть быстрее"
    ),
    "Russian · lowercase, no punctuation, RNN-T decoder": (
        "Русский · строчные буквы без пунктуации, декодер RNN-T"
    ),
    "Russian · lowercase, no punctuation, CTC decoder": (
        "Русский · строчные буквы без пунктуации, декодер CTC"
    ),
    # Transcript editor (player.js)
    "Speakers:": "Говорящие:",
    "Add speaker": "Добавить говорящего",
    "Speaker": "Говорящий",
    "New speaker…": "Новый говорящий…",
    "New speaker name for this line:": "Имя нового говорящего для этой реплики:",
    "Jump to": "Перейти к",
    "Speaker labels": "Имена говорящих",
    "Include speaker names in the downloaded file": "Добавить имена говорящих в скачанный файл",
    "Preparing audio preview…": "Подготовка аудио…",
    "Audio only · Video format unsupported in this browser.": (
        "Только звук · Браузер не поддерживает формат видео."
    ),
    "Audio preview unavailable.": "Аудиопревью недоступно.",
    "No preview for media over 150 MB: this server doesn't serve static files. "
    "Restart the app so it picks up enableStaticServing from .streamlit/config.toml.": (
        "Нет предпросмотра для файлов больше 150 МБ: сервер не раздаёт статические файлы. "
        "Перезапустите приложение, чтобы применить enableStaticServing из .streamlit/config.toml."
    ),
    (
        "**Speed** is measured in this project on an Apple M4 Pro (8 performance cores, 24 "
        "GB): its CPU for “CPU only”; for “Mac with Apple chip”, whatever the engine runs "
        "on there by default. A four-core laptop can be several times slower. NVIDIA GPUs "
        "were not measured; there every GPU engine is faster than on a Mac."
    ): (
        "**Скорость** измерена в этом проекте на Apple M4 Pro (8 производительных ядер, 24 "
        "ГБ): на его процессоре для «Только процессор»; для «Mac на Apple-чипе» — на том, "
        "на чём движок работает там по умолчанию. Четырёхъядерный ноутбук может быть в "
        "несколько раз медленнее. Видеокарты NVIDIA не измерялись; на них любой GPU-движок "
        "быстрее, чем на Mac."
    ),
    (
        "**Japanese:** measured here on a 24-minute anime episode with background music "
        "against subtitles: Cohere 2.0 34 %, Qwen3-ASR 40 %, Whisper turbo 45–46 % "
        "character errors."
    ): (
        "**Японский:** измерено здесь на 24-минутной серии аниме с музыкой, по субтитрам: "
        "ошибок в символах у Cohere 2.0 — 34 %, у Qwen3-ASR — 40 %, у Whisper turbo — 45–46 "
        "%."
    ),
    (
        "**English:** Hugging Face Open ASR Leaderboard, average WER over seven datasets: "
        "Cohere Transcribe 2.0 4.4 %, Parakeet v3 6.3 %."
    ): (
        "**Английский:** Hugging Face Open ASR Leaderboard, средний WER по семи наборам: "
        "Cohere Transcribe 2.0 — 4,4 %, Parakeet v3 — 6,3 %."
    ),
    ("**Russian and CIS languages:** GigaAM authors' evaluations; the speed is measured here."): (
        "**Русский и языки СНГ:** оценки авторов GigaAM; скорость измерена здесь."
    ),
    ("**Chinese, Cantonese, Korean:** reported by the model authors, not measured here."): (
        "**Китайский, кантонский, корейский:** по данным авторов моделей, здесь не измерялось."
    ),
    "Multilingual recognition with automatic language detection. For slower CPUs, "
    "small is available in Settings.": (
        "Многоязычное распознавание с автоопределением языка. "
        "Для слабых процессоров в настройках доступна модель small."
    ),
    "Accurate and very fast for 25 European languages; detects the language itself.": (
        "Точная и очень быстрая для 25 европейских языков; сама определяет язык."
    ),
    "All languages": "Все языки",
    "Alternative": "Альтернатива",
    "Arabic and Vietnamese": "Арабский и вьетнамский",
    (
        "Best on Japanese in our test: 34 % character errors on an anime "
        "episode with music, against 46 % for Whisper."
    ): (
        "Лучшая на японском в нашем тесте: 34 % ошибок в символах на серии "
        "аниме с музыкой против 46 % у Whisper."
    ),
    "Best pick": "Лучший выбор",
    "Built for Russian and the languages of the CIS; Whisper is weak on most of them.": (
        "Сделана для русского и языков СНГ; Whisper на большинстве из них слаб."
    ),
    "By language": "По языку",
    "CPU only": "Только процессор",
    "Chinese and Cantonese": "Китайский и кантонский",
    "Chinese, Cantonese, Japanese, Korean and English, fast on a CPU.": (
        "Китайский, кантонский, японский, корейский и английский; быстрая на процессоре."
    ),
    "Computer": "Компьютер",
    "Engine languages": "Языки движков",
    "English": "Английский",
    "For recordings that mix languages: detects the language itself.": (
        "Для записей на нескольких языках: сама определяет язык."
    ),
    "For {language}, {engine} is the better choice on this computer: {why}": (
        "Для языка «{language}» на этом компьютере лучше {engine}: {why}"
    ),
    "German, French, Spanish, Italian, Dutch, Polish, Portuguese, Greek": (
        "Немецкий, французский, испанский, итальянский, нидерландский, "
        "польский, португальский, греческий"
    ),
    "Japanese": "Японский",
    "Kazakh, Uzbek, Georgian, Armenian and other CIS languages": (
        "Казахский, узбекский, грузинский, армянский и другие языки СНГ"
    ),
    "Korean": "Корейский",
    "Language of the recording": "Язык записи",
    "Mac with Apple chip": "Mac на Apple-чипе",
    "NVIDIA GPU": "Видеокарта NVIDIA",
    "Not sure / several languages": "Не знаю / несколько языков",
    "Other languages, or not sure": "Другие языки или не знаю",
    "Russian": "Русский",
    "Speed": "Скорость",
    "Speed: × real time, measured on an Apple M4 Pro; — = not measured.": (
        "Скорость: во сколько раз быстрее реального времени, на Apple M4 Pro; — = не измерялось."
    ),
    "Strong on Chinese and Cantonese; 30 languages. Needs a GPU and 10–18 GB of memory.": (
        "Сильна на китайском и кантонском; 30 языков. Нужны GPU и 10–18 ГБ памяти."
    ),
    "Switch to {engine}": "Переключить на {engine}",
    "The most accurate on Russian, with punctuation; the fastest engine here.": (
        "Самая точная на русском, с пунктуацией; самый быстрый движок в приложении."
    ),
    "The most accurate on its 14 languages; on a CPU still faster than real time.": (
        "Самая точная на своих 14 языках; даже на процессоре быстрее реального времени."
    ),
    (
        "The most accurate open model on its 14 languages: 4.4 % English WER on "
        "the Open ASR Leaderboard; best on Japanese anime in our test."
    ): (
        "Самая точная открытая модель на своих 14 языках: 4,4 % WER на "
        "английском в Open ASR Leaderboard; лучшая на японском аниме в нашем "
        "тесте."
    ),
    "This is another computer type; switch back to yours to apply a pick.": (
        "Это другой тип компьютера; чтобы применить выбор, вернитесь к своему."
    ),
    "Twice as fast as Cohere 2.0 and four times smaller, a little less accurate.": (
        "Вдвое быстрее Cohere 2.0 и вчетверо меньше, чуть менее точная."
    ),
    "Ukrainian, Czech, Swedish and other EU languages": (
        "Украинский, чешский, шведский и другие языки ЕС"
    ),
    "Use this": "Использовать",
    "Model guide": "Выбор модели",
    "Very fast, runs well on a CPU; slightly less accurate than Cohere (6.3 % WER).": (
        "Очень быстрая, хорошо работает на процессоре; чуть менее точная, чем Cohere (6,3 % WER)."
    ),
    "Where the numbers come from": "Откуда цифры",
    "about {minutes} min per hour of audio ({times}× real time)": (
        "около {minutes} мин на час аудио (в {times} раз быстрее реального времени)"
    ),
    "speed not measured on this hardware": "скорость на этом железе не измерялась",
    "{size} GB download": "загрузка {size} ГБ",
}


def is_russian() -> bool:
    """True when the interface language selector is set to RU."""
    return st.session_state.get("ui_language", "EN") == "RU"


def tr(label: str) -> str:
    """`label` in the current interface language."""
    return RU.get(label, label) if is_russian() else label


def locale_key(name: str, choices: list | tuple) -> str:
    """Widget key per interface language, carrying the selection across a switch.

    Option labels are translated, so a widget needs a fresh key when the
    language changes; this copies the selected value over to the new key.
    """
    language = st.session_state.get("ui_language", "EN")
    key = f"{name}_{language}"
    other = f"{name}_{'EN' if language == 'RU' else 'RU'}"
    switching = st.session_state.get("_locale_seen") != language
    if (switching or key not in st.session_state) and st.session_state.get(other) in choices:
        st.session_state[key] = st.session_state[other]
    return key


def remember_locale() -> None:
    """Record the language this run rendered in; call at the end of every run."""
    st.session_state["_locale_seen"] = st.session_state.get("ui_language", "EN")


def progress_text(message: str) -> str:
    """Translate pipeline status text without changing engine diagnostics."""
    if not is_russian():
        return message
    prefixes = {
        "Detecting speech": "Поиск речи",
        "Preparing audio": "Подготовка аудио",
        "Loading diarization model (local copy)": "Загрузка модели говорящих (локальная копия)",
        "Downloading diarization model": "Скачивание модели говорящих",
        "Diarizing and transcribing at the same time": (
            "Определение говорящих и распознавание одновременно"
        ),
        "Waiting for diarization to finish": "Ожидание завершения определения говорящих",
        "Diarizing on": "Определение говорящих на",
        "Diarizing:": "Определение говорящих:",
        "Diarizing ·": "Определение говорящих ·",
        "Loading Whisper model": "Загрузка модели Whisper",
        "Loading Parakeet model": "Загрузка модели Parakeet",
        "Loading Qwen3-ASR model": "Загрузка модели Qwen3-ASR",
        "Loading SenseVoice model": "Загрузка модели SenseVoice",
        "Loading GigaAM model": "Загрузка модели GigaAM",
        "Transcribing whole file": "Распознавание всего файла",
        "Transcribing with": "Распознавание через",
        "Transcribing": "Распознавание",
        "Downloading model": "Скачивание модели",
        "Skipping diarization — transcription only": (
            "Определение говорящих пропущено (только распознавание)"
        ),
        "Done": "Готово",
    }
    for source, translated in prefixes.items():
        if message.startswith(source):
            return translated + message[len(source) :]
    return message
