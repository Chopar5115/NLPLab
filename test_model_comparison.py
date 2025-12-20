"""
Тестовый скрипт для проверки загрузки и сравнения моделей из папки models
"""

import json
import numpy as np
import pandas as pd
from pathlib import Path
from load_trained_models import TrainedModelLoader

def load_test_data(corpus_path: str = "ria_ru_corpus_with_mood.jsonl", max_samples: int = 100):
    """Загружает тестовые данные из JSONL файла"""
    texts = []
    labels = []
    
    with open(corpus_path, 'r', encoding='utf-8') as f:
        for i, line in enumerate(f):
            if i >= max_samples:
                break
            if line.strip():
                article = json.loads(line.strip())
                text = article.get('text') or article.get('content')
                mood = article.get('mood')
                
                if text and mood:
                    texts.append(text.strip())
                    # Преобразуем mood в бинарную метку
                    labels.append(1 if mood == 'positive' else 0)
    
    return texts, np.array(labels)

def main():
    print("="*80)
    print("ТЕСТИРОВАНИЕ ЗАГРУЗКИ И СРАВНЕНИЯ МОДЕЛЕЙ")
    print("="*80)
    
    loader = TrainedModelLoader(models_dir="models")
    
    # 1. Список доступных моделей
    print("\n[1] Список доступных моделей:")
    print("-" * 80)
    models_by_type = loader.list_available_models()
    
    for model_type, models in models_by_type.items():
        if models:
            print(f"\n{model_type.upper()} модели ({len(models)}):")
            for model_name in models:
                print(f"  - {model_name}")
    
    # 2. Загрузка тестовых данных
    print("\n[2] Загрузка тестовых данных:")
    print("-" * 80)
    
    corpus_path = Path("ria_ru_corpus_with_mood.jsonl")
    if not corpus_path.exists():
        print(f"[WARNING] Файл {corpus_path} не найден. Пропускаем тестирование сравнения.")
        print("\n[INFO] Доступные модели:")
        all_models = loader.list_all_models()
        for model in all_models:
            print(f"  - {model}")
        return
    
    try:
        texts, labels = load_test_data(str(corpus_path), max_samples=50)
        print(f"Загружено {len(texts)} текстов для тестирования")
        print(f"Распределение меток: {np.bincount(labels)}")
    except Exception as e:
        print(f"[ERROR] Ошибка загрузки данных: {e}")
        return
    
    # 3. Тестирование загрузки моделей
    print("\n[3] Тестирование загрузки моделей:")
    print("-" * 80)
    
    test_models = []
    for model_type, models in models_by_type.items():
        if models:
            test_models.append((models[0], model_type))
    
    for model_name, model_type in test_models:
        print(f"\nЗагрузка {model_type} модели: {model_name}")
        try:
            model_data = loader.load_model(model_name)
            print(f"  [OK] Загружена успешно")
            print(f"  [OK] Тип задачи: {model_data['task_type']}")
            print(f"  [OK] Тип модели: {model_data.get('model_type', 'unknown')}")
        except Exception as e:
            print(f"  [ERROR] Ошибка: {e}")
    
    # 4. Сравнение моделей (только для binary задач)
    print("\n[4] Сравнение моделей на тестовых данных:")
    print("-" * 80)
    
    # Фильтруем только binary модели
    binary_models = []
    for model_type, models in models_by_type.items():
        for model_name in models:
            try:
                model_data = loader.load_model(model_name)
                if model_data['task_type'] == 'binary':
                    binary_models.append(model_name)
            except:
                pass
    
    if len(binary_models) >= 1:
        print(f"Найдено {len(binary_models)} binary моделей для сравнения")
        
        # Фильтруем только модели, которые могут работать с текстами напрямую
        # (BERT модели и классические с векторизаторами)
        comparable_models = []
        for model_name in binary_models:
            try:
                model_data = loader.load_model(model_name)
                model_type = model_data.get('model_type', 'unknown')
                
                # BERT модели всегда могут работать с текстами
                if model_type == 'bert':
                    comparable_models.append(model_name)
                # Классические модели могут работать, если есть векторизатор
                elif model_type == 'classical' and model_data.get('vectorizer') is not None:
                    comparable_models.append(model_name)
            except:
                pass
        
        if not comparable_models:
            print("[INFO] Не найдено моделей, которые могут работать с текстами напрямую")
            print("[INFO] Нейронные модели требуют предобработки текстов (word_to_idx)")
        else:
            print(f"Модели для сравнения (работают с текстами): {comparable_models}")
            
            try:
                comparison = loader.compare_models(
                    model_names=comparable_models[:5],  # Сравниваем до 5 моделей
                    texts=texts,
                    labels=labels,
                    return_dataframe=True
                )
                
                print("\n" + "="*80)
                print("РЕЗУЛЬТАТЫ СРАВНЕНИЯ")
                print("="*80)
                
                if isinstance(comparison, pd.DataFrame):
                    print(comparison.to_string(index=False))
                else:
                    # Если это словарь, выводим в читаемом формате
                    df = pd.DataFrame(comparison).T
                    print(df.to_string())
                    
            except Exception as e:
                print(f"[ERROR] Ошибка сравнения моделей: {e}")
                import traceback
                traceback.print_exc()
    else:
        print("[INFO] Не найдено binary моделей для сравнения")
    
    print("\n" + "="*80)
    print("ТЕСТИРОВАНИЕ ЗАВЕРШЕНО")
    print("="*80)

if __name__ == "__main__":
    main()

