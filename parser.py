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
        """Получаем секции со статьями с главной страницы и дополнительных страниц с пагинацией"""
        article_links = []  # Список кортежей (url, category)
        seen_urls = set()
        
        # Определяем количество страниц для парсинга в зависимости от требуемого количества статей
        # Для больших объемов (500+) парсим больше страниц и пробуем разные форматы пагинации
        if max_articles >= 500:
            pages_per_category = 15  # Для 500+ статей парсим до 15 страниц
        elif max_articles >= 300:
            pages_per_category = 10
        else:
            pages_per_category = max(1, min(5, (max_articles // 50) + 1))
        
        # Расширенный список базовых URL категорий для сбора большего количества ссылок
        category_urls = [
            self.base_url,  # Главная страница
            f"{self.base_url}/politics/",  # Политика
            f"{self.base_url}/world/",  # Мир
            f"{self.base_url}/economy/",  # Экономика
            f"{self.base_url}/society/",  # Общество
            f"{self.base_url}/incidents/",  # Происшествия
            f"{self.base_url}/culture/",  # Культура
            f"{self.base_url}/science/",  # Наука
            f"{self.base_url}/defense_safety/",  # Оборона
            f"{self.base_url}/sport/",  # Спорт
            f"{self.base_url}/technology/",  # Технологии
            f"{self.base_url}/religion/",  # Религия
            f"{self.base_url}/tourism/",  # Туризм
            f"{self.base_url}/realty/",  # Недвижимость
            f"{self.base_url}/auto/",  # Авто
        ]
        
        # Парсим страницы по очереди, пока не наберем нужное количество
        for base_url in category_urls:
            if len(article_links) >= max_articles:
                break
            
            # Определяем категорию для текущей страницы
            page_category = self.extract_category_from_url(base_url)
            
            # Парсим несколько страниц категории (пагинация)
            for page_num in range(1, pages_per_category + 1):
                if len(article_links) >= max_articles:
                    break
                
                # Формируем URL страницы - пробуем разные форматы пагинации
                if page_num == 1:
                    page_url = base_url
                else:
                    # Пробуем разные форматы пагинации для RIA.ru
                    pagination_formats = [
                        f"{base_url}?page={page_num}",
                        f"{base_url}/page{page_num}/",
                        f"{base_url}/page/{page_num}/",
                        f"{base_url}?p={page_num}",
                    ]
                    page_url = pagination_formats[0]  # Начинаем с первого формата
                
                try:
                    logger.info(f"Загружаем страницу: {page_url} (категория: {page_category}, страница {page_num})")
                    response = self.session.get(page_url, timeout=10)
                    
                    if response.status_code != 200:
                        # Если страница не найдена, пробуем другие форматы пагинации
                        if page_num > 1:
                            # Пробуем альтернативные форматы пагинации
                            pagination_formats = [
                                f"{base_url}/page{page_num}/",
                                f"{base_url}/page/{page_num}/",
                                f"{base_url}?p={page_num}",
                            ]
                            found_alternative = False
                            for alt_url in pagination_formats:
                                try:
                                    alt_response = self.session.get(alt_url, timeout=10)
                                    if alt_response.status_code == 200:
                                        page_url = alt_url
                                        response = alt_response
                                        found_alternative = True
                                        logger.info(f"Найден альтернативный формат: {alt_url}")
                                        break
                                except:
                                    continue
                            
                            if not found_alternative:
                                logger.warning(f"Страница недоступна: {page_url} ({response.status_code}), пропускаем")
                                break  # Прекращаем парсинг этой категории
                        else:
                            logger.warning(f"Страница недоступна: {page_url} ({response.status_code})")
                            continue
                    
                    # Используем BeautifulSoup для поиска ссылок
                    soup = BeautifulSoup(response.content, 'html.parser')
                    
                    # Ищем все ссылки на странице - более агрессивный поиск
                    all_links = soup.find_all('a', href=True)
                    
                    links_found_on_page = 0
                    
                    # Основной поиск по всем ссылкам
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
                                                                       '/ria-novosti-analitika/', '/nadezhnye-lyudi/']) and
                            # Ссылка должна содержать год или long ID (статьи имеют формат /YYYYMMDD/)
                            re.search(r'/\d{8}/', full_url) and
                            # Должна заканчиваться на .html
                            full_url.endswith('.html')):
                            # Определяем категорию: сначала пытаемся извлечь из URL статьи, если нет - используем категорию страницы
                            article_category = self.extract_category_from_article_url(full_url) or page_category
                            article_links.append((full_url, article_category))
                            seen_urls.add(full_url)
                            links_found_on_page += 1
                            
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
                                links_found_on_page += 1
                    
                    # Дополнительный поиск через различные селекторы
                    # Ищем ссылки в статьях и новостных блоках
                    news_blocks = soup.find_all(['div', 'article', 'section'], class_=re.compile(r'news|article|item|card|story|post'))
                    for block in news_blocks:
                        if len(article_links) >= max_articles:
                            break
                        block_links = block.find_all('a', href=True)
                        for link in block_links:
                            if len(article_links) >= max_articles:
                                break
                            href = link.get('href')
                            if not href:
                                continue
                            full_url = urljoin(self.base_url, href)
                            if (full_url not in seen_urls and 
                                full_url.startswith('https://ria.ru/') and
                                full_url.endswith('.html') and
                                re.search(r'/\d{8}/', full_url) and
                                not any(exclude in full_url for exclude in ['/tags/', '/authors/', '/list/', '#', 
                                                                           '/video/', '/photo/', '/infographics/', '/photolents/',
                                                                           '/category/', '/longread/', '/author_', '/victorina/', 
                                                                           '/polls/', '/recipe/', '/ria-novosti-analitika/', '/nadezhnye-lyudi/'])):
                                article_category = self.extract_category_from_article_url(full_url) or page_category
                                article_links.append((full_url, article_category))
                                seen_urls.add(full_url)
                                links_found_on_page += 1
                    
                    # Поиск через data-атрибуты и другие атрибуты
                    for attr in ['data-url', 'data-link', 'data-href', 'href']:
                        elements = soup.find_all(attrs={attr: True})
                        for elem in elements:
                            if len(article_links) >= max_articles:
                                break
                            href = elem.get(attr)
                            if not href or not isinstance(href, str):
                                continue
                            if href.startswith('/'):
                                full_url = urljoin(self.base_url, href)
                            elif href.startswith('https://ria.ru/'):
                                full_url = href
                            else:
                                continue
                            
                            if (full_url not in seen_urls and 
                                full_url.startswith('https://ria.ru/') and
                                full_url.endswith('.html') and
                                re.search(r'/\d{8}/', full_url) and
                                not any(exclude in full_url for exclude in ['/tags/', '/authors/', '/list/', '#', 
                                                                           '/video/', '/photo/', '/infographics/', '/photolents/',
                                                                           '/category/', '/longread/', '/author_', '/victorina/', 
                                                                           '/polls/', '/recipe/', '/ria-novosti-analitika/', '/nadezhnye-lyudi/'])):
                                article_category = self.extract_category_from_article_url(full_url) or page_category
                                article_links.append((full_url, article_category))
                                seen_urls.add(full_url)
                                links_found_on_page += 1
                    
                    logger.info(f"Найдено статей на странице {page_url}: {links_found_on_page}, всего: {len(article_links)}")
                    
                    # Если на странице не нашли новых ссылок, прекращаем парсинг этой категории
                    if links_found_on_page == 0 and page_num > 1:
                        logger.info(f"На странице {page_num} не найдено новых статей, переходим к следующей категории")
                        break
                    
                    # Небольшая задержка между запросами
                    time.sleep(0.5)
                    
                except Exception as e:
                    logger.error(f"Ошибка при загрузке страницы {page_url}: {e}")
                    # Если ошибка на первой странице, продолжаем, иначе прекращаем парсинг категории
                    if page_num > 1:
                        break
                    continue
        
        logger.info(f"Всего найдено статей: {len(article_links)}")
        
        # Если не нашли достаточно статей, пробуем альтернативный метод на всех страницах
        if len(article_links) < max_articles:
            logger.info(f"Найдено только {len(article_links)} ссылок из {max_articles}. Используем альтернативные методы...")
            # Пробуем fallback на всех категориях
            for base_url in category_urls:
                if len(article_links) >= max_articles:
                    break
                try:
                    logger.info(f"Пробуем альтернативный метод поиска на {base_url}...")
                    response = self.session.get(base_url, timeout=10)
                    if response.status_code == 200:
                        fallback_links = self.get_articles_fallback(response)
                        for link, category in fallback_links:
                            if len(article_links) >= max_articles:
                                break
                            if link not in seen_urls:
                                article_links.append((link, category))
                                seen_urls.add(link)
                        time.sleep(0.3)
                except Exception as e:
                    logger.error(f"Ошибка при альтернативном поиске на {base_url}: {e}")
                    continue
        
        return article_links
    
    def get_articles_fallback(self, response):
        """Альтернативный метод получения статей через BeautifulSoup - более агрессивный поиск"""
        soup = BeautifulSoup(response.content, 'html.parser')
        article_links = []  # Список кортежей (url, category)
        seen_urls = set()
        
        # Ищем ссылки на новости - множественные методы поиска
        all_links = soup.find_all('a', href=True)
        for link in all_links:
            href = link.get('href')
            if not href:
                continue
                
            full_url = urljoin(self.base_url, href)
            
            if full_url in seen_urls:
                continue
            
            # Строгие критерии: только статьи с датой в формате /YYYYMMDD/ и .html
            if (full_url.startswith('https://ria.ru/') and 
                full_url.endswith('.html') and
                re.search(r'/\d{8}/', full_url) and
                not any(exclude in full_url for exclude in ['/tags/', '/authors/', '/author_', 
                                                           '/video/', '/photo/', '/list/', '#',
                                                           '/recipe/', '/ria-novosti-analitika/', '/nadezhnye-lyudi/'])):
                # Извлекаем категорию из URL статьи, если она там есть, иначе используем дефолтную
                article_category = self.extract_category_from_article_url(full_url) or 'РИА Новости'
                article_links.append((full_url, article_category))
                seen_urls.add(full_url)
        
        # Дополнительный поиск в скриптах и JSON данных
        scripts = soup.find_all('script', type=re.compile(r'application/json|application/ld\+json'))
        for script in scripts:
            try:
                script_text = script.string
                if script_text:
                    # Ищем URL статей в JSON данных
                    url_matches = re.findall(r'https://ria\.ru/\d{8}/[^"\s]+\.html', script_text)
                    for url in url_matches:
                        if url not in seen_urls and re.search(r'/\d{8}/', url):
                            article_category = self.extract_category_from_article_url(url) or 'РИА Новости'
                            article_links.append((url, article_category))
                            seen_urls.add(url)
            except:
                continue
        
        # Поиск в data-атрибутах всех элементов
        for elem in soup.find_all(attrs={'data-url': True}):
            url = elem.get('data-url')
            if url and url.startswith('https://ria.ru/') and url.endswith('.html') and url not in seen_urls:
                if re.search(r'/\d{8}/', url):
                    article_category = self.extract_category_from_article_url(url) or 'РИА Новости'
                    article_links.append((url, article_category))
                    seen_urls.add(url)
        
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
        # Для больших объемов значительно увеличиваем коэффициент, так как больше ссылок может не пройти валидацию
        if max_articles >= 500:
            multiplier = 4.0  # Для 500+ статей берем в 4 раза больше ссылок (2000 ссылок для 500 статей)
        elif max_articles >= 300:
            multiplier = 3.0  # Для 300+ статей берем в 3 раза больше ссылок
        else:
            multiplier = 2.0  # Для меньших объемов берем в 2 раза больше
        
        links_to_find = int(max_articles * multiplier)
        logger.info(f"Будем искать до {links_to_find} ссылок для получения {max_articles} валидных статей")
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
            # Ищем еще больше ссылок, значительно увеличивая коэффициент
            additional_multiplier = 5.0 if max_articles >= 500 else 4.0
            additional_links = self.get_sections(max_articles=int(max_articles * additional_multiplier))
            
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