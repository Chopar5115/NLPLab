#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Скрипт для парсинга статей с сайта ria.ru
Использует указанный XPath для поиска секций со статьями
"""

import sys
import importlib.util

# Импортируем из локального файла parser.py, избегая конфликта со стандартным модулем parser
spec = importlib.util.spec_from_file_location("ria_parser", "parser.py")
ria_parser = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ria_parser)
RiaRUParser = ria_parser.RiaRUParser

def main():
    print("="*70)
    print("ПАРСЕР СТАТЕЙ С RIA.RU")
    print("="*70)
    print()
    
    # Парсим статьи
    parser = RiaRUParser()
    
    # Можно указать количество статей для парсинга
    max_articles = 30
    if len(sys.argv) > 1:
        try:
            max_articles = int(sys.argv[1])
        except ValueError:
            print("Ошибка: используйте число для количества статей")
            return
    
    print(f"Будет обработано до {max_articles} статей")
    print()
    
    articles = parser.parse_all(max_articles=max_articles)
    
    print("\n" + "="*70)
    print("РЕЗУЛЬТАТЫ ПАРСИНГА")
    print("="*70)
    print(f"Всего статей собрано: {len(articles)}")
    print(f"Всего слов: {parser.total_words:,}")
    print(f"Среднее количество слов на статью: {parser.total_words // len(articles) if articles else 0}")
    print(f"\nФайл сохранён: ria_ru_corpus.jsonl")
    
    if articles:
        print("\nПримеры собранных статей:")
        for i, article in enumerate(articles[:3], 1):
            print(f"\n{i}. {article['title'][:70]}...")
            print(f"   Слов: {article['word_count']}")
            print(f"   URL: {article['url']}")
    
    print("\n" + "="*70)
    print("Парсинг завершён!")
    print("="*70)

if __name__ == "__main__":
    main()

