"""
Скрипт для проверки всех необходимых зависимостей
"""

import sys
import importlib.util

def check_package(package_name, import_name=None, optional=False):
    """Проверяет наличие пакета"""
    if import_name is None:
        import_name = package_name
    
    try:
        spec = importlib.util.find_spec(import_name)
        if spec is not None:
            module = importlib.import_module(import_name)
            version = getattr(module, '__version__', 'unknown')
            status = "[OK]"
            message = f"установлен (версия {version})"
            return True, status, message
        else:
            status = "[!!]" if not optional else "[--]"
            message = "не найден" + (" (опционально)" if optional else "")
            return False, status, message
    except Exception as e:
        status = "[!!]" if not optional else "[--]"
        message = f"ошибка: {str(e)}" + (" (опционально)" if optional else "")
        return False, status, message


def main():
    print("="*80)
    print("ПРОВЕРКА ЗАВИСИМОСТЕЙ ДЛЯ ПРОЕКТА EMBEDDINGS")
    print("="*80)
    print()
    
    # Список обязательных пакетов
    required_packages = [
        ('numpy', 'numpy', False),
        ('pandas', 'pandas', False),
        ('scipy', 'scipy', False),
        ('scikit-learn', 'sklearn', False),
        ('matplotlib', 'matplotlib', False),
        ('seaborn', 'seaborn', False),
        ('gensim', 'gensim', False),
        ('nltk', 'nltk', False),
        ('razdel', 'razdel', False),
        ('pymorphy3', 'pymorphy3', False),
        ('tokenizers', 'tokenizers', False),
    ]
    
    # Список опциональных пакетов
    optional_packages = [
        ('fasttext', 'fasttext', True),
        ('glove-python-binary', 'glove', True),
    ]
    
    all_packages = required_packages + optional_packages
    
    print("ОБЯЗАТЕЛЬНЫЕ ПАКЕТЫ:")
    print("-"*80)
    
    required_ok = []
    for package_name, import_name, optional in required_packages:
        ok, status, message = check_package(package_name, import_name, optional)
        print(f"{status} {package_name:30} {message}")
        required_ok.append(ok)
    
    print()
    print("ОПЦИОНАЛЬНЫЕ ПАКЕТЫ:")
    print("-"*80)
    
    optional_ok = []
    for package_name, import_name, optional in optional_packages:
        ok, status, message = check_package(package_name, import_name, optional)
        print(f"{status} {package_name:30} {message}")
        optional_ok.append(ok)
    
    print()
    print("="*80)
    print("РЕЗУЛЬТАТЫ:")
    print("="*80)
    
    required_count = sum(required_ok)
    optional_count = sum(optional_ok)
    
    print(f"Обязательные пакеты: {required_count}/{len(required_packages)}")
    print(f"Опциональные пакеты: {optional_count}/{len(optional_packages)}")
    
    print()
    
    if all(required_ok):
        print("[OK] Все обязательные зависимости установлены!")
        print()
        
        if all(optional_ok):
            print("[OK] Все опциональные зависимости установлены!")
            print("  Вы можете запустить все эксперименты включая GloVe.")
        else:
            print("[--] Некоторые опциональные зависимости не установлены:")
            for i, (package_name, _, _) in enumerate(optional_packages):
                if not optional_ok[i]:
                    print(f"  - {package_name}")
            print()
            print("  Эксперименты с этими моделями будут пропущены.")
            print(f"  Для установки: pip install {' '.join([p[0] for i, p in enumerate(optional_packages) if not optional_ok[i]])}")
        
        print()
        print("Готово к работе! Следующие шаги:")
        print("  1. python run_quick_test.py       # Быстрый тест")
        print("  2. python run_full_experiment.py  # Полный эксперимент")
        print("  3. python run_visualization.py    # Визуализация")
        
    else:
        print("[!!] Не все обязательные зависимости установлены!")
        print()
        print("Отсутствующие пакеты:")
        for i, (package_name, _, _) in enumerate(required_packages):
            if not required_ok[i]:
                print(f"  - {package_name}")
        
        print()
        print("Для установки всех зависимостей:")
        print("  pip install -r requirements.txt")
        
        print()
        print("Или установите отдельно:")
        missing = [p[0] for i, p in enumerate(required_packages) if not required_ok[i]]
        print(f"  pip install {' '.join(missing)}")
    
    print()
    
    # Проверка корпуса
    print("="*80)
    print("ПРОВЕРКА КОРПУСА:")
    print("="*80)
    
    from pathlib import Path
    corpus_path = Path("ria_ru_corpus_advanced_cleaned.jsonl")
    
    if corpus_path.exists():
        import json
        try:
            # Подсчитываем количество документов
            with open(corpus_path, 'r', encoding='utf-8') as f:
                doc_count = sum(1 for _ in f)
            
            # Проверяем первый документ
            with open(corpus_path, 'r', encoding='utf-8') as f:
                first_doc = json.loads(f.readline())
            
            print(f"[OK] Корпус найден: {corpus_path}")
            print(f"  Документов: {doc_count}")
            print(f"  Пример полей: {list(first_doc.keys())}")
            
        except Exception as e:
            print(f"[--] Корпус найден, но есть проблема с чтением: {e}")
    else:
        print(f"[!!] Корпус не найден: {corpus_path}")
        print("  Убедитесь, что файл ria_ru_corpus_advanced_cleaned.jsonl существует")
    
    print()
    
    # Проверка Python версии
    print("="*80)
    print("ИНФОРМАЦИЯ О СИСТЕМЕ:")
    print("="*80)
    print(f"Python версия: {sys.version}")
    print(f"Python путь: {sys.executable}")
    
    print()


if __name__ == "__main__":
    main()

