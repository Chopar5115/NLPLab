# Парсер статей с RIA.RU

## Описание

Парсер для сбора статей с сайта ria.ru. Использует XPath для поиска секций со статьями на главной странице.

## Установка

1. Установите необходимые зависимости:
```bash
pip install -r requirements.txt
```

Основные зависимости:
- `requests` - для HTTP запросов
- `beautifulsoup4` - для парсинга HTML
- `lxml` - для работы с XPath

## Использование

### Вариант 1: Запуск через основной скрипт

```bash
python parser.py
```

Выберите опцию `2` для парсинга RIA.RU.

### Вариант 2: Запуск через отдельный скрипт

```bash
python parse_ria_ru.py [количество_статей]
```

Пример:
```bash
python parse_ria_ru.py 50  # спарсит 50 статей
```

### Вариант 3: Использование в коде

```python
from parser import RiaRUParser

# Создаём парсер
parser = RiaRUParser()

# Парсим статьи (до 100 по умолчанию)
articles = parser.parse_all(max_articles=30)

# Результаты сохраняются в файл: ria_ru_corpus.jsonl
```

## Особенности

1. **XPath поиск**: Использует указанный XPath для поиска секций со статьями:
   `/html/body/div[13]/div[2]/div[4]/div/div[1]/div/div/div/div/div/div/div/div/div/div/div[1]/div/div`

2. **Fallback механизм**: Если XPath не работает, автоматически переключается на BeautifulSoup для поиска ссылок.

3. **Фильтрация ссылок**: Ищет ссылки на различные разделы:
   - `/news/`
   - `/society/`
   - `/politics/`
   - `/economy/`
   - `/sport/`

4. **Извлечение данных**: Из каждой статьи извлекается:
   - Заголовок
   - Текст статьи
   - Дата публикации
   - URL
   - Количество слов

## Формат выходных данных

Данные сохраняются в JSONL формат (по одной записи на строку):

```json
{
  "title": "Заголовок статьи",
  "text": "Полный текст статьи...",
  "publication_date": "2024-01-15",
  "url": "https://ria.ru/...",
  "category": "РИА Новости",
  "word_count": 450,
  "source": "ria.ru"
}
```

## Настройка

### Изменение XPath

Если структура сайта изменилась, откройте `parser.py` и найдите класс `RiaRUParser`:

```python
class RiaRUParser:
    def __init__(self):
        # ...
        self.sections_xpath = "/html/body/div[13]/div[2]/div[4]/..."
```

Замените XPath на нужный.

### Ограничение количества статей

```python
parser.parse_all(max_articles=50)  # Обработает только 50 статей
```

### Изменение файла вывода

```python
parser.save_to_jsonl('my_custom_filename.jsonl')
```

## Примеры использования

### Базовое использование

```python
from parser import RiaRUParser

parser = RiaRUParser()
articles = parser.parse_all(max_articles=30)
```

### Извлечение только ссылок

```python
from parser import RiaRUParser

parser = RiaRUParser()
links = parser.get_sections()
print(f"Найдено ссылок: {len(links)}")
for link in links[:5]:
    print(link)
```

### Парсинг конкретной статьи

```python
from parser import RiaRUParser

parser = RiaRUParser()
article = parser.parse_article("https://ria.ru/20240115/news-123456789.html")
if article:
    print(f"Заголовок: {article['title']}")
    print(f"Текст: {article['text'][:100]}...")
```

## Отладка

Включите детальное логирование:

```python
import logging
logging.basicConfig(level=logging.DEBUG)
```

Это покажет подробную информацию о процессе парсинга.

## Примечания

- Парсер добавляет задержку 0.5 секунды между запросами чтобы не блокировать сайт
- Минимальный размер статьи: 100 слов
- Может собирать до 50,000 слов (настраивается)
- Автоматически фильтрует рекламу и служебные элементы

## Troubleshooting

**Проблема**: Не находит статьи
**Решение**: Проверьте актуальность XPath через инструменты разработчика браузера

**Проблема**: Ошибка при парсинге текста
**Решение**: Структура сайта могла измениться, обновите методы `extract_title()` и `extract_text()`

**Проблема**: Слишком много дубликатов
**Решение**: В коде уже есть защита от дубликатов, но можно добавить дополнительную проверку в URL

