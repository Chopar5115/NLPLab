"""
Тестовый скрипт для проверки модуля загрузки обученных моделей
Проверяет работу для всех 3 типов задач классификации
"""

import numpy as np
import json
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, MultiLabelBinarizer

# Импорты модулей
try:
    from classical_vectorizers import ClassicalVectorizers
    from classical_classifiers import ClassicalClassifiers
    from load_trained_models import TrainedModelLoader
    print("[OK] Все модули успешно импортированы")
except ImportError as e:
    print(f"[ERROR] Ошибка импорта: {e}")
    exit(1)


def load_test_data(corpus_path: str = "ria_ru_corpus_with_mood.jsonl", max_samples: int = 500):
    """Загружает тестовые данные из корпуса"""
    texts = []
    moods = []
    categories = []
    
    if not Path(corpus_path).exists():
        print(f"[WARNING] Файл {corpus_path} не найден. Создаю синтетические данные.")
        # Создаем синтетические данные для тестирования
        texts = [f"Текст номер {i} для тестирования классификации." for i in range(max_samples)]
        moods = ['positive' if i % 2 == 0 else 'negative' for i in range(max_samples)]
        categories = ['sport' if i % 3 == 0 else ('politics' if i % 3 == 1 else 'tech') for i in range(max_samples)]
        return texts, moods, categories
    
    with open(corpus_path, 'r', encoding='utf-8') as f:
        for i, line in enumerate(f):
            if i >= max_samples:
                break
            if line.strip():
                try:
                    article = json.loads(line.strip())
                    text_content = article.get('text') or article.get('content') or article.get('body') or article.get('title')
                    if text_content:
                        texts.append(text_content.strip())
                        moods.append(article.get('mood', 'unknown'))
                        categories.append(article.get('category', 'unknown'))
                except:
                    continue
    
    return texts[:max_samples], moods[:max_samples], categories[:max_samples]


def test_binary_classification():
    """Тест бинарной классификации"""
    print("\n" + "="*60)
    print("ТЕСТ 1: БИНАРНАЯ КЛАССИФИКАЦИЯ")
    print("="*60)
    
    # Загрузка данных
    texts, moods, categories = load_test_data(max_samples=200)
    print(f"[INFO] Загружено {len(texts)} текстов")
    
    # Векторизация
    vectorizer = ClassicalVectorizers(texts=texts)
    X, features, _ = vectorizer.tfidf_vectorization(max_features=500)
    print(f"[INFO] Векторизация завершена: {X.shape}")
    
    # Подготовка меток для бинарной классификации
    le = LabelEncoder()
    y = le.fit_transform(moods)
    print(f"[INFO] Метки подготовлены: {len(np.unique(y))} классов")
    
    # Разделение на train/test
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # Обучение модели
    classifier = ClassicalClassifiers(X_train, y_train)
    result = classifier.logistic_regression(
        X_train=X_train, y_train=y_train,
        X_test=X_test, y_test=y_test
    )
    print(f"[INFO] Модель обучена. Accuracy: {result['metrics']['accuracy']:.4f}")
    
    # Сохранение модели
    loader = TrainedModelLoader(models_dir="test_models")
    # Находим имя модели (может быть LogisticRegression_l2_C1.0 и т.д.)
    model_key = [k for k in classifier.models.keys() if 'LogisticRegression' in k][0]
    loader.save_model(
        model=classifier.models[model_key],
        model_name='test_binary_logistic',
        task_type='binary',
        vectorizer=vectorizer,
        label_encoder=le
    )
    
    # Загрузка и оценка модели
    loaded_data = loader.load_model('test_binary_logistic')
    print(f"[INFO] Модель загружена. Тип задачи: {loaded_data['task_type']}")
    
    # Вычисление метрик
    eval_results = loader.evaluate_model(
        'test_binary_logistic',
        X_test.toarray() if hasattr(X_test, 'toarray') else X_test,
        y_test,
        return_proba=True
    )
    
    print("\nМетрики на тестовой выборке:")
    for metric, value in eval_results['metrics'].items():
        if value is not None:
            print(f"  {metric}: {value:.4f}")
    
    # Интерактивная классификация
    test_text = texts[0] if texts else "Пример текста для классификации"
    prediction = loader.predict_text('test_binary_logistic', test_text)
    print(f"\nИнтерактивная классификация:")
    print(f"  Текст: {test_text[:50]}...")
    print(f"  Предсказание: {prediction['prediction']}")
    
    print("[OK] Тест бинарной классификации пройден!")
    return True


def test_multiclass_classification():
    """Тест многоклассовой классификации"""
    print("\n" + "="*60)
    print("ТЕСТ 2: МНОГОКЛАССОВАЯ КЛАССИФИКАЦИЯ")
    print("="*60)
    
    # Загрузка данных
    texts, moods, categories = load_test_data(max_samples=200)
    print(f"[INFO] Загружено {len(texts)} текстов")
    
    # Векторизация
    vectorizer = ClassicalVectorizers(texts=texts)
    X, features, _ = vectorizer.tfidf_vectorization(max_features=500)
    print(f"[INFO] Векторизация завершена: {X.shape}")
    
    # Подготовка меток для многоклассовой классификации
    le = LabelEncoder()
    y = le.fit_transform(categories)
    print(f"[INFO] Метки подготовлены: {len(np.unique(y))} классов")
    
    # Разделение на train/test (без stratify если мало примеров в классе)
    try:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
    except ValueError:
        # Если stratify не работает (мало примеров в классе)
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
    
    # Обучение модели
    classifier = ClassicalClassifiers(X_train, y_train)
    result = classifier.random_forest(
        X_train=X_train, y_train=y_train,
        X_test=X_test, y_test=y_test,
        n_estimators=50
    )
    print(f"[INFO] Модель обучена. Accuracy: {result['metrics']['accuracy']:.4f}")
    
    # Сохранение модели
    loader = TrainedModelLoader(models_dir="test_models")
    # Находим имя модели
    model_key = [k for k in classifier.models.keys() if 'RandomForest' in k][0]
    loader.save_model(
        model=classifier.models[model_key],
        model_name='test_multiclass_rf',
        task_type='multiclass',
        vectorizer=vectorizer,
        label_encoder=le
    )
    
    # Загрузка и оценка модели
    loaded_data = loader.load_model('test_multiclass_rf')
    print(f"[INFO] Модель загружена. Тип задачи: {loaded_data['task_type']}")
    
    # Вычисление метрик
    eval_results = loader.evaluate_model(
        'test_multiclass_rf',
        X_test.toarray() if hasattr(X_test, 'toarray') else X_test,
        y_test,
        return_proba=True
    )
    
    print("\nМетрики на тестовой выборке:")
    for metric, value in eval_results['metrics'].items():
        if value is not None:
            print(f"  {metric}: {value:.4f}")
    
    # Интерактивная классификация
    test_text = texts[0] if texts else "Пример текста для классификации"
    prediction = loader.predict_text('test_multiclass_rf', test_text)
    print(f"\nИнтерактивная классификация:")
    print(f"  Текст: {test_text[:50]}...")
    print(f"  Предсказание: {prediction['prediction']}")
    
    print("[OK] Тест многоклассовой классификации пройден!")
    return True


def test_multilabel_classification():
    """Тест многометочной классификации"""
    print("\n" + "="*60)
    print("ТЕСТ 3: МНОГОМЕТОЧНАЯ КЛАССИФИКАЦИЯ")
    print("="*60)
    
    # Загрузка данных
    texts, moods, categories = load_test_data(max_samples=200)
    print(f"[INFO] Загружено {len(texts)} текстов")
    
    # Векторизация
    vectorizer = ClassicalVectorizers(texts=texts)
    X, features, _ = vectorizer.tfidf_vectorization(max_features=500)
    print(f"[INFO] Векторизация завершена: {X.shape}")
    
    # Подготовка меток для многометочной классификации
    # Комбинируем mood и category в многометочные метки
    unique_moods = sorted(list(set(moods)))
    unique_categories = sorted(list(set(categories)))
    
    multi_labels = []
    for i in range(len(texts)):
        labels_list = []
        labels_list.append(f"mood_{moods[i]}")
        labels_list.append(f"category_{categories[i]}")
        multi_labels.append(labels_list)
    
    mlb = MultiLabelBinarizer()
    y = mlb.fit_transform(multi_labels)
    print(f"[INFO] Метки подготовлены: {y.shape[1]} меток")
    
    # Разделение на train/test
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    # Обучение модели (используем OneVsRest для многометочной классификации)
    from sklearn.multiclass import OneVsRestClassifier
    from sklearn.linear_model import LogisticRegression
    
    model = OneVsRestClassifier(LogisticRegression(max_iter=1000, random_state=42))
    model.fit(X_train.toarray() if hasattr(X_train, 'toarray') else X_train, y_train)
    
    y_pred = model.predict(X_test.toarray() if hasattr(X_test, 'toarray') else X_test)
    y_pred_proba = model.predict_proba(X_test.toarray() if hasattr(X_test, 'toarray') else X_test)
    
    # Вычисление метрик
    from sklearn.metrics import accuracy_score, hamming_loss, jaccard_score, f1_score
    
    metrics = {
        'accuracy': accuracy_score(y_test, y_pred),
        'hamming_loss': hamming_loss(y_test, y_pred),
        'jaccard_score': jaccard_score(y_test, y_pred, average='weighted', zero_division=0),
        'f1': f1_score(y_test, y_pred, average='weighted', zero_division=0)
    }
    
    print(f"[INFO] Модель обучена. Accuracy: {metrics['accuracy']:.4f}")
    
    # Сохранение модели
    loader = TrainedModelLoader(models_dir="test_models")
    loader.save_model(
        model=model,
        model_name='test_multilabel_ovr',
        task_type='multilabel',
        vectorizer=vectorizer,
        label_encoder=mlb
    )
    
    # Загрузка и оценка модели
    loaded_data = loader.load_model('test_multilabel_ovr')
    print(f"[INFO] Модель загружена. Тип задачи: {loaded_data['task_type']}")
    
    # Вычисление метрик
    eval_results = loader.evaluate_model(
        'test_multilabel_ovr',
        X_test.toarray() if hasattr(X_test, 'toarray') else X_test,
        y_test,
        return_proba=True
    )
    
    print("\nМетрики на тестовой выборке:")
    for metric, value in eval_results['metrics'].items():
        if value is not None:
            print(f"  {metric}: {value:.4f}")
    
    # Интерактивная классификация
    test_text = texts[0] if texts else "Пример текста для классификации"
    prediction = loader.predict_text('test_multilabel_ovr', test_text)
    print(f"\nИнтерактивная классификация:")
    print(f"  Текст: {test_text[:50]}...")
    print(f"  Предсказание: {prediction['prediction']}")
    
    print("[OK] Тест многометочной классификации пройден!")
    return True


def main():
    """Запуск всех тестов"""
    print("="*60)
    print("ТЕСТИРОВАНИЕ МОДУЛЯ ЗАГРУЗКИ ОБУЧЕННЫХ МОДЕЛЕЙ")
    print("="*60)
    
    results = []
    
    try:
        # Тест 1: Бинарная классификация
        results.append(("Бинарная классификация", test_binary_classification()))
    except Exception as e:
        print(f"[ERROR] Ошибка в тесте бинарной классификации: {e}")
        import traceback
        traceback.print_exc()
        results.append(("Бинарная классификация", False))
    
    try:
        # Тест 2: Многоклассовая классификация
        results.append(("Многоклассовая классификация", test_multiclass_classification()))
    except Exception as e:
        print(f"[ERROR] Ошибка в тесте многоклассовой классификации: {e}")
        import traceback
        traceback.print_exc()
        results.append(("Многоклассовая классификация", False))
    
    try:
        # Тест 3: Многометочная классификация
        results.append(("Многометочная классификация", test_multilabel_classification()))
    except Exception as e:
        print(f"[ERROR] Ошибка в тесте многометочной классификации: {e}")
        import traceback
        traceback.print_exc()
        results.append(("Многометочная классификация", False))
    
    # Итоги
    print("\n" + "="*60)
    print("ИТОГИ ТЕСТИРОВАНИЯ")
    print("="*60)
    for test_name, passed in results:
        status = "[OK] ПРОЙДЕН" if passed else "[FAIL] ПРОВАЛЕН"
        print(f"{test_name}: {status}")
    
    all_passed = all(result[1] for result in results)
    if all_passed:
        print("\n[SUCCESS] Все тесты пройдены успешно!")
    else:
        print("\n[WARNING] Некоторые тесты провалены. Проверьте ошибки выше.")
    
    return all_passed


if __name__ == "__main__":
    main()

