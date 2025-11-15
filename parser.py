import requests
from bs4 import BeautifulSoup
import json
import time
import re
from datetime import datetime
from urllib.parse import urljoin
import logging
from lxml import etree

# Настройка логирования
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class RiaRUParser:
    def __init__(self):
        self.base_url = "https://ria.ru"
        self.session = requests.Session()
        self.session.headers.update({
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36'
        })
        self.collected_articles = []
        self.total_words = 0

    def extract_category_from_url(self, url):
        """Извлекает категорию из URL страницы категории"""
        category_map = {
            '/politics/': 'Политика',
            '/world/': 'Мир',
            '/economy/': 'Экономика',
            '/society/': 'Общество',
            '/incidents/': 'Происшествия',
            '/culture/': 'Культура',
            '/science/': 'Наука',
            '/defense_safety/': 'Оборона'
        }
        
        for category_path, category_name in category_map.items():
            if category_path in url:
                return category_name
        
        return 'РИА Новости'  # По умолчанию для главной страницы
    
    def extract_category_from_article_url(self, article_url):
        """Извлекает категорию из URL статьи, если она там есть"""
        category_map = {
            '/politics/': 'Политика',
            '/world/': 'Мир',
            '/economy/': 'Экономика',
            '/society/': 'Общество',
            '/incidents/': 'Происшествия',
            '/culture/': 'Культура',
            '/science/': 'Наука',
            '/defense_safety/': 'Оборона'
        }
        
        for category_path, category_name in category_map.items():
            if category_path in article_url:
                return category_name
        
        return None  # Категория не найдена в URL статьи
    
    def get_sections(self, max_articles=100):
        """Получаем секции со статьями с главной страницы и дополнительных страниц"""
        article_links = []  # Список кортежей (url, category)
        seen_urls = set()
        
        # Список URL для парсинга (главная + дополнительные страницы)
        urls_to_parse = [
            self.base_url,  # Главная страница
            f"{self.base_url}/politics/",  # Политика
            f"{self.base_url}/world/",  # Мир
            f"{self.base_url}/economy/",  # Экономика
            f"{self.base_url}/society/",  # Общество
            f"{self.base_url}/incidents/",  # Происшествия
            f"{self.base_url}/culture/",  # Культура
            f"{self.base_url}/science/",  # Наука
            f"{self.base_url}/defense_safety/",  # Оборона
        ]
        
        # Парсим страницы по очереди, пока не наберем нужное количество
        for page_url in urls_to_parse:
            if len(article_links) >= max_articles:
                break
            
            # Определяем категорию для текущей страницы
            page_category = self.extract_category_from_url(page_url)
                
            try:
                logger.info(f"Загружаем страницу: {page_url} (категория: {page_category})")
                response = self.session.get(page_url, timeout=10)
                
                if response.status_code != 200:
                    logger.warning(f"Страница недоступна: {page_url} ({response.status_code})")
                    continue
                
                # Используем BeautifulSoup для поиска ссылок
                soup = BeautifulSoup(response.content, 'html.parser')
                
                # Ищем все ссылки на странице
                all_links = soup.find_all('a', href=True)
                
                for link in all_links:
                    if len(article_links) >= max_articles:
                        break
                        
                    href = link.get('href')
                    if not href:
                        continue
                    
                    # Преобразуем в полный URL
                    full_url = urljoin(self.base_url, href)
                    
                    # Пропускаем уже добавленные ссылки
                    if full_url in seen_urls:
                        continue
                    
                    # Фильтруем ссылки на статьи - только статьи с датой в URL
                    if (full_url.startswith('https://ria.ru/') and 
                        # Исключаем категории, авторов, теги, видео и т.д.
                        not any(exclude in full_url for exclude in ['/tags/', '/authors/', '/list/', '#', 
                                                                   '/video/', '/photo/', '/infographics/', '/photolents/',
                                                                   '/category/', '/longread/', '/spetsialnaya-voennaya-operatsiya/',
                                                                   '/author_', '/victorina/', '/polls/', '/recipe/',
                                                                   '/tourism/', '/religion/', '/ria-novosti-analitika/', '/nadezhnye-lyudi/']) and
                        # Ссылка должна содержать год или long ID (статьи имеют формат /YYYYMMDD/)
                        re.search(r'/\d{8}/', full_url) and
                        # Должна заканчиваться на .html
                        full_url.endswith('.html')):
                        # Определяем категорию: сначала пытаемся извлечь из URL статьи, если нет - используем категорию страницы
                        article_category = self.extract_category_from_article_url(full_url) or page_category
                        article_links.append((full_url, article_category))
                        seen_urls.add(full_url)
                        
                # Дополнительно ищем статьи через data-атрибуты
                article_elements = soup.find_all('a', href=True, attrs={'data-id': True})
                for elem in article_elements:
                    if len(article_links) >= max_articles:
                        break
                        
                    href = elem.get('href')
                    if href and href.startswith('/'):
                        full_url = urljoin(self.base_url, href)
                        if (full_url not in seen_urls and 
                            full_url.startswith('https://ria.ru/') and
                            full_url.endswith('.html') and
                            re.search(r'/\d{8}/', full_url) and
                            not any(exclude in full_url for exclude in ['/tags/', '/authors/', '/author_', '/video/'])):
                            # Определяем категорию: сначала пытаемся извлечь из URL статьи, если нет - используем категорию страницы
                            article_category = self.extract_category_from_article_url(full_url) or page_category
                            article_links.append((full_url, article_category))
                            seen_urls.add(full_url)
                
                logger.info(f"Всего найдено статей после парсинга {page_url}: {len(article_links)}")
                
                # Небольшая задержка между запросами
                time.sleep(0.5)
                
            except Exception as e:
                logger.error(f"Ошибка при загрузке страницы {page_url}: {e}")
                continue
        
        logger.info(f"Всего найдено статей: {len(article_links)}")
        
        # Если не нашли достаточно статей, пробуем альтернативный метод на главной странице
        if len(article_links) < max_articles:
            try:
                logger.info("Пробуем альтернативный метод поиска на главной странице...")
                response = self.session.get(self.base_url, timeout=10)
                if response.status_code == 200:
                    fallback_links = self.get_articles_fallback(response)
                    for link, category in fallback_links:
                        if len(article_links) >= max_articles:
                            break
                        if link not in seen_urls:
                            article_links.append((link, category))
                            seen_urls.add(link)
            except Exception as e:
                logger.error(f"Ошибка при альтернативном поиске: {e}")
        
        return article_links
    
    def get_articles_fallback(self, response):
        """Альтернативный метод получения статей через BeautifulSoup"""
        soup = BeautifulSoup(response.content, 'html.parser')
        article_links = []  # Список кортежей (url, category)
        
        # Ищем ссылки на новости
        all_links = soup.find_all('a', href=True)
        for link in all_links:
            href = link.get('href')
            if not href:
                continue
                
            full_url = urljoin(self.base_url, href)
            
            # Строгие критерии: только статьи с датой в формате /YYYYMMDD/ и .html
            if (full_url.startswith('https://ria.ru/') and 
                full_url not in [url for url, _ in article_links] and
                full_url.endswith('.html') and
                re.search(r'/\d{8}/', full_url) and
                not any(exclude in full_url for exclude in ['/tags/', '/authors/', '/author_', 
                                                           '/video/', '/photo/', '/list/', '#',
                                                           '/recipe/', '/tourism/', '/religion/'])):
                # Извлекаем категорию из URL статьи, если она там есть, иначе используем дефолтную
                article_category = self.extract_category_from_article_url(full_url) or 'РИА Новости'
                article_links.append((full_url, article_category))
        
        logger.info(f"Fallback нашел: {len(article_links)} ссылок")
        return article_links
    
    def parse_article(self, url, category="РИА Новости"):
        """Парсим статью с ria.ru"""
        try:
            logger.info(f"Парсим статью: {url}")
            response = self.session.get(url, timeout=10)
            
            if response.status_code != 200:
                return None
            
            soup = BeautifulSoup(response.content, 'html.parser')
            
            # Заголовок
            title = self.extract_title(soup)
            if not title or title == "Заголовок не найден":
                logger.warning(f"Не найден заголовок: {url}")
                return None
            
            # Текст
            text = self.extract_text(soup)
            if not text or text == "Текст статьи не найден":
                logger.warning(f"Не найден текст: {url}")
                return None
            
            # Дата
            date = self.extract_date(soup, url)
            
            # Считаем слова
            word_count = len(text.split())
            
            article_data = {
                "title": title,
                "text": text,
                "publication_date": date,
                "url": url,
                "category": category,
                "word_count": word_count,
                "source": "ria.ru"
            }
            
            logger.info(f"✓ {title[:70]}... ({word_count} слов)")
            return article_data
            
        except Exception as e:
            logger.error(f"Ошибка парсинга статьи: {e}")
            return None
    
    def extract_title(self, soup):
        """Извлекаем заголовок статьи"""
        # Ищем h1 с классом article__title
        h1 = soup.find('h1', class_=re.compile(r'headline|title'))
        if h1:
            title = h1.get_text(strip=True)
            if title and len(title) > 5:
                return title
        
        # Пробуем обычный h1
        h1 = soup.find('h1')
        if h1:
            title = h1.get_text(strip=True)
            if title and len(title) > 5:
                return title
        
        # Пробуем div с классом article__title
        title_div = soup.find('div', class_=re.compile(r'article__title|headline'))
        if title_div:
            title = title_div.get_text(strip=True)
            if title and len(title) > 5:
                return title
        
        # Пробуем title страницы
        title_tag = soup.find('title')
        if title_tag:
            title = title_tag.get_text(strip=True)
            clean_title = re.sub(r'\s*[|-]\s*РИА.*$', '', title)
            if len(clean_title) > 5:
                return clean_title
        
        return "Заголовок не найден"
    
    def extract_text(self, soup):
        """Извлекаем текст статьи"""
        # Основной контент статьи
        article_content = soup.find('article') or \
                         soup.find('div', class_=re.compile(r'article__text|article__body')) or \
                         soup.find('div', class_=re.compile(r'content'))
        
        if article_content:
            # Удаляем ненужные элементы
            for elem in article_content.find_all(['script', 'style', 'nav', 'header', 
                                                  'footer', 'aside']):
                elem.decompose()
            
            # Удаляем блоки с рекламой через классы
            for elem in article_content.find_all(class_=re.compile(r'ad|advertisement|promo|social|share|related|rubric|tags|breadcrumb')):
                elem.decompose()
            
            text = article_content.get_text(separator='\n', strip=True)
            text = re.sub(r'\n\s*\n+', '\n\n', text)
            
            if len(text) > 100:
                return text
        
        # Альтернатива: собираем все параграфы
        paragraphs = soup.find_all('p')
        text_parts = []
        
        for p in paragraphs:
            p_text = p.get_text(strip=True)
            # Фильтруем рекламу и короткие тексты
            if (len(p_text) > 20 and 
                not p_text.startswith(('Фото:', 'Источник:', 'Читайте также:', 
                                      'Подпишитесь на', 'Сообщить новость', 'Хотите видеть',
                                      'Теги:', 'Подписаться')) and
                not p_text.lower().startswith(('read', 'subscribe', 'share', 'photo'))):
                text_parts.append(p_text)
        
        if text_parts:
            text = '\n\n'.join(text_parts)
            text = re.sub(r'\n\s*\n+', '\n\n', text)
            if len(text) > 100:
                return text
        
        # Еще один способ: ищем основной текст через div
        text_divs = soup.find_all('div', class_=re.compile(r'text|article-text|article-body'))
        for div in text_divs:
            if div.find('p'):
                text = div.get_text(separator='\n', strip=True)
                text = re.sub(r'\n\s*\n+', '\n\n', text)
                if len(text) > 100:
                    return text
        
        return "Текст статьи не найден"
    
    def extract_date(self, soup, url):
        """Извлекаем дату публикации"""
        # Ищем элемент с датой
        date_elem = soup.find('time')
        if date_elem:
            datetime_str = date_elem.get('datetime')
            if datetime_str:
                try:
                    # Парсим ISO формат
                    date_obj = datetime.fromisoformat(datetime_str.replace('Z', '+00:00'))
                    return date_obj.strftime('%Y-%m-%d')
                except:
                    pass
            
            text_date = date_elem.get_text(strip=True)
            if text_date:
                # Пытаемся распарсить разные форматы
                for fmt in ['%d.%m.%Y', '%Y-%m-%d %H:%M', '%d/%m/%Y']:
                    try:
                        date_obj = datetime.strptime(text_date, fmt)
                        return date_obj.strftime('%Y-%m-%d')
                    except:
                        continue
        
        # Ищем дату в URL
        match = re.search(r'/(\d{4})(\d{2})(\d{2})/', url)
        if match:
            year, month, day = match.groups()
            return f"{year}-{month}-{day}"
        
        return datetime.now().strftime('%Y-%m-%d')
    
    def parse_all(self, max_articles=100, min_words_per_article=20):
        """Парсим статьи с главной страницы и дополнительных страниц"""
        logger.info("=== ЗАПУСК ПАРСЕРА RIA.RU ===")
        
        # Получаем больше ссылок, чем нужно (с запасом на случай, что некоторые не пройдут проверку)
        # Берем в 1.5 раза больше, чтобы компенсировать короткие/невалидные статьи
        links_to_find = int(max_articles * 1.5)
        article_links = self.get_sections(max_articles=links_to_find)
        
        if not article_links:
            logger.error("Не найдено статей")
            return []
        
        logger.info(f"Найдено ссылок: {len(article_links)}, нужно спарсить: {max_articles} статей")
        
        # Парсим каждую статью до достижения нужного количества успешно спарсенных статей
        parsed_count = 0
        seen_urls = set()  # Чтобы не парсить одну и ту же статью дважды
        
        for i, (url, category) in enumerate(article_links, 1):
            # Останавливаемся только когда набрали нужное количество статей
            if parsed_count >= max_articles:
                logger.info(f"Достигнуто указанное количество статей: {parsed_count}")
                break
            
            # Пропускаем уже обработанные URL
            if url in seen_urls:
                continue
            seen_urls.add(url)
            
            article = self.parse_article(url, category=category)
            if article and article['word_count'] > min_words_per_article:  # Минимальный размер статьи
                self.collected_articles.append(article)
                self.total_words += article['word_count']
                parsed_count += 1
            elif article:
                logger.warning(f"Статья слишком короткая ({article['word_count']} слов), пропускаем")
            
            # Задержка чтобы не блокировали
            time.sleep(0.5)
            
            if i % 10 == 0:
                logger.info(f"Прогресс: {i}/{len(article_links)} обработано, {parsed_count} успешно спарсено, {self.total_words} слов")
        
        # Если не набрали нужное количество, пытаемся найти еще ссылки
        if parsed_count < max_articles:
            logger.info(f"Не хватает статей: {parsed_count}/{max_articles}. Ищем дополнительные ссылки...")
            additional_links = self.get_sections(max_articles=max_articles * 2)
            
            for url, category in additional_links:
                if parsed_count >= max_articles:
                    break
                    
                if url in seen_urls:
                    continue
                seen_urls.add(url)
                
                article = self.parse_article(url, category=category)
                if article and article['word_count'] > min_words_per_article:
                    self.collected_articles.append(article)
                    self.total_words += article['word_count']
                    parsed_count += 1
                
                time.sleep(0.5)
        
        # Сохраняем результаты
        if self.collected_articles:
            self.save_to_jsonl('ria_ru_corpus.jsonl')
        else:
            logger.error("Не собрано ни одной статьи!")
        
        return self.collected_articles
    
    def save_to_jsonl(self, filename):
        """Сохраняем в JSONL"""
        with open(filename, 'w', encoding='utf-8') as f:
            for article in self.collected_articles:
                f.write(json.dumps(article, ensure_ascii=False) + '\n')
        
        logger.info(f"Сохранено в {filename}")


# Запуск
if __name__ == "__main__":
    parser = RiaRUParser()
    articles = parser.parse_all(max_articles=50)
    
    print("\n" + "="*60)
    print("ФИНАЛЬНЫЕ РЕЗУЛЬТАТЫ:")
    print("="*60)
    print(f"Всего статей: {len(articles)}")
    print(f"Всего слов: {parser.total_words}")
    print(f"Файл: ria_ru_corpus.jsonl")
    
    if articles:
        print("\nПримеры собранных статей:")
        for i, article in enumerate(articles[:3], 1):
            print(f"\n{i}. {article['title'][:70]}...")
            print(f"   Слов: {article['word_count']}")
            print(f"   URL: {article['url']}")
    else:
        print("\n❌ Не собрано ни одной статьи!")