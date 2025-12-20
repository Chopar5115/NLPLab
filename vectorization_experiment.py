"""
Эксперимент по сравнению методов векторизации текста:
- One-Hot Encoding
- Bag of Words
- TF-IDF
- N-граммные модели (uni-, bi-, tri-)

Метрики:
- Размерность (количество признаков)
- Разреженность (доля ненулевых элементов)
- Семантическая согласованность (косинусное сходство между документами одной темы)
- Вычислительная эффективность (время обработки и потребление памяти)
"""

import json
import time
import tracemalloc
import numpy as np
import pandas as pd
from typing import List, Dict, Tuple, Optional
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from scipy.sparse import issparse, csr_matrix
from classical_vectorizers import ClassicalVectorizers
from collections import defaultdict
import warnings
warnings.filterwarnings('ignore')


class VectorizationExperiment:
    """Класс для проведения эксперимента по сравнению методов векторизации"""
    
    def __init__(self, corpus_path: str = "ria_ru_corpus_advanced_cleaned.jsonl", max_docs: int = 500):
        """
        Инициализация эксперимента
        
        Args:
            corpus_path: Путь к файлу корпуса
            max_docs: Максимальное количество документов для обработки
        """
        self.corpus_path = corpus_path
        self.max_docs = max_docs
        self.texts = []
        self.categories = []
        self.results = []
        
        # Загружаем данные
        self._load_corpus()
        
        # Группируем документы по темам для семантической согласованности
        self._group_documents_by_topic()
    
    def _load_corpus(self):
        """Загрузка корпуса из JSONL файла"""
        print(f"Загрузка корпуса из {self.corpus_path}...")
        
        try:
            with open(self.corpus_path, 'r', encoding='utf-8') as f:
                for i, line in enumerate(f):
                    if i >= self.max_docs:
                        break
                    if line.strip():
                        doc = json.loads(line)
                        text = doc.get('text', '')
                        if text and len(text.strip()) > 50:  # Минимальная длина текста
                            self.texts.append(text)
                            # Используем category или создаем группу на основе ключевых слов
                            category = doc.get('category', 'Unknown')
                            self.categories.append(category)
            
            print(f"Загружено {len(self.texts)} документов")
            
            if not self.texts:
                raise ValueError("Корпус пуст или не содержит текстов")
                
        except FileNotFoundError:
            raise FileNotFoundError(f"Файл корпуса не найден: {self.corpus_path}")
        except json.JSONDecodeError as e:
            raise ValueError(f"Ошибка парсинга JSON: {e}")
    
    def _group_documents_by_topic(self):
        """Группировка документов по темам для оценки семантической согласованности"""
        # Используем простую кластеризацию на основе ключевых слов
        # Для более точной группировки можно использовать LDA или другие методы
        self.topic_groups = defaultdict(list)
        
        # Простая группировка по первым словам текста (упрощенный подход)
        # В реальности лучше использовать кластеризацию или тематическое моделирование
        for idx, text in enumerate(self.texts):
            # Берем первые несколько слов как индикатор темы
            words = text.split()[:5]
            topic_key = ' '.join(words[:3])  # Первые 3 слова как ключ темы
            self.topic_groups[topic_key].append(idx)
        
        # Фильтруем группы с менее чем 2 документами
        self.topic_groups = {k: v for k, v in self.topic_groups.items() if len(v) >= 2}
        
        print(f"Создано {len(self.topic_groups)} групп документов для оценки семантической согласованности")
    
    def _calculate_sparsity(self, matrix) -> float:
        """Вычисление разреженности матрицы"""
        if issparse(matrix):
            nnz = matrix.nnz
            total = matrix.shape[0] * matrix.shape[1]
        else:
            nnz = np.count_nonzero(matrix)
            total = matrix.size
        
        return 1.0 - (nnz / total) if total > 0 else 0.0
    
    def _calculate_semantic_consistency(self, matrix) -> float:
        """Вычисление семантической согласованности (среднее косинусное сходство между документами одной темы)"""
        if len(self.topic_groups) == 0:
            return 0.0
        
        similarities = []
        
        # Конвертируем в dense если нужно (для небольших матриц)
        if issparse(matrix):
            if matrix.shape[1] <= 10000:
                matrix_dense = matrix.toarray()
            else:
                # Для больших матриц используем sparse
                matrix_dense = matrix
        else:
            matrix_dense = matrix
        
        # Вычисляем косинусное сходство для каждой группы
        for topic, doc_indices in self.topic_groups.items():
            if len(doc_indices) < 2:
                continue
            
            # Берем до 10 документов из группы для ускорения
            doc_indices = doc_indices[:10]
            
            if len(doc_indices) < 2:
                continue
            
            # Извлекаем векторы документов группы
            if issparse(matrix_dense):
                group_vectors = matrix_dense[doc_indices]
            else:
                group_vectors = matrix_dense[doc_indices]
            
            # Вычисляем попарное косинусное сходство
            if issparse(group_vectors):
                similarity_matrix = cosine_similarity(group_vectors)
            else:
                similarity_matrix = cosine_similarity(group_vectors)
            
            # Берем верхний треугольник (без диагонали)
            n = len(doc_indices)
            for i in range(n):
                for j in range(i + 1, n):
                    similarities.append(similarity_matrix[i, j])
        
        return np.mean(similarities) if similarities else 0.0
    
    def _get_memory_usage(self) -> float:
        """Получение текущего использования памяти в МБ"""
        current, peak = tracemalloc.get_traced_memory()
        return current / (1024 * 1024)  # Конвертируем в МБ
    
    def _run_vectorization_method(
        self,
        method_name: str,
        ngram_range: Tuple[int, int],
        max_features: Optional[int] = 10000
    ) -> Dict:
        """Запуск одного метода векторизации с измерением метрик"""
        
        print(f"  Тестирую {method_name} с n-граммами {ngram_range}...")
        
        # Начало отслеживания памяти
        tracemalloc.start()
        start_time = time.time()
        
        try:
            # Создаем векторизатор
            vectorizer = ClassicalVectorizers(texts=self.texts)
            
            # Применяем метод векторизации
            if method_name == "One-Hot Encoding":
                matrix, features = vectorizer.one_hot_encoding(
                    ngram_range=ngram_range,
                    max_features=max_features
                )
                stats = vectorizer._analyze_matrix(matrix, method_name, verbose=False)
            elif method_name == "Bag of Words":
                matrix, features, stats = vectorizer.bag_of_words(
                    ngram_range=ngram_range,
                    max_features=max_features,
                    weighting='count'
                )
            elif method_name == "TF-IDF":
                matrix, features, stats = vectorizer.tfidf_vectorization(
                    ngram_range=ngram_range,
                    max_features=max_features,
                    smooth_idf=True,
                    sublinear_tf=False,
                    norm='l2'
                )
            else:
                raise ValueError(f"Неизвестный метод: {method_name}")
            
            # Время обработки
            processing_time = time.time() - start_time
            
            # Использование памяти
            memory_usage = self._get_memory_usage()
            tracemalloc.stop()
            
            # Вычисляем метрики
            n_features = stats['n_features']
            sparsity = stats['sparsity']
            semantic_consistency = self._calculate_semantic_consistency(matrix)
            
            result = {
                'Метод': method_name,
                'N-граммы': f"{ngram_range[0]}-{ngram_range[1]}",
                'Размерность': n_features,
                'Разреженность': round(sparsity, 4),
                'Семантическая согласованность': round(semantic_consistency, 4),
                'Время обработки (сек)': round(processing_time, 4),
                'Память (МБ)': round(memory_usage, 2)
            }
            
            print(f"    [OK] Размерность: {n_features}, Разреженность: {sparsity:.2%}, "
                  f"Согласованность: {semantic_consistency:.4f}, Время: {processing_time:.2f}с")
            
            return result
            
        except Exception as e:
            tracemalloc.stop()
            print(f"    [ERROR] Ошибка: {e}")
            return None
    
    def run_experiment(self):
        """Запуск полного эксперимента"""
        print("\n" + "="*80)
        print("ЭКСПЕРИМЕНТ ПО СРАВНЕНИЮ МЕТОДОВ ВЕКТОРИЗАЦИИ")
        print("="*80)
        print(f"Количество документов: {len(self.texts)}")
        print(f"Количество групп для семантической согласованности: {len(self.topic_groups)}")
        print("="*80 + "\n")
        
        # Методы векторизации
        methods = ["One-Hot Encoding", "Bag of Words", "TF-IDF"]
        
        # Диапазоны n-грамм
        ngram_ranges = [
            (1, 1),  # Униграммы
            (2, 2),  # Биграммы
            (3, 3),  # Триграммы
            (1, 2),  # Униграммы + биграммы
            (1, 3)   # Униграммы + биграммы + триграммы
        ]
        
        # Параметры
        max_features = 10000
        
        # Запускаем эксперименты
        for method in methods:
            for ngram_range in ngram_ranges:
                result = self._run_vectorization_method(method, ngram_range, max_features)
                if result:
                    self.results.append(result)
        
        print("\n" + "="*80)
        print("ЭКСПЕРИМЕНТ ЗАВЕРШЕН")
        print("="*80)
    
    def save_results(self, filename: str = "vectorization_metrics.csv"):
        """Сохранение результатов в CSV файл"""
        if not self.results:
            print("Нет результатов для сохранения")
            return None
        
        df = pd.DataFrame(self.results)
        df.to_csv(filename, index=False, encoding='utf-8-sig')
        print(f"\nРезультаты сохранены в {filename}")
        return df
    
    def generate_report(self, filename: str = "vectorization_report.txt"):
        """Генерация текстового отчёта с анализом"""
        if not self.results:
            print("Нет результатов для отчёта")
            return
        
        df = pd.DataFrame(self.results)
        
        report = []
        report.append("="*80)
        report.append("ОТЧЁТ ПО ЭКСПЕРИМЕНТУ СРАВНЕНИЯ МЕТОДОВ ВЕКТОРИЗАЦИИ")
        report.append("="*80)
        report.append("")
        report.append(f"Дата проведения: {time.strftime('%Y-%m-%d %H:%M:%S')}")
        report.append(f"Количество документов: {len(self.texts)}")
        report.append(f"Количество групп для семантической согласованности: {len(self.topic_groups)}")
        report.append("")
        report.append("="*80)
        report.append("СВОДНАЯ ТАБЛИЦА РЕЗУЛЬТАТОВ")
        report.append("="*80)
        report.append("")
        report.append(df.to_string(index=False))
        report.append("")
        report.append("="*80)
        report.append("АНАЛИЗ РЕЗУЛЬТАТОВ")
        report.append("="*80)
        report.append("")
        
        # Анализ по методам
        report.append("1. СРАВНЕНИЕ МЕТОДОВ ВЕКТОРИЗАЦИИ:")
        report.append("-" * 80)
        for method in df['Метод'].unique():
            method_df = df[df['Метод'] == method]
            report.append(f"\n{method}:")
            report.append(f"  Средняя размерность: {method_df['Размерность'].mean():.0f}")
            report.append(f"  Средняя разреженность: {method_df['Разреженность'].mean():.2%}")
            report.append(f"  Средняя семантическая согласованность: {method_df['Семантическая согласованность'].mean():.4f}")
            report.append(f"  Среднее время обработки: {method_df['Время обработки (сек)'].mean():.2f} сек")
            report.append(f"  Среднее использование памяти: {method_df['Память (МБ)'].mean():.2f} МБ")
        
        # Анализ по n-граммам
        report.append("\n")
        report.append("2. СРАВНЕНИЕ N-ГРАММ:")
        report.append("-" * 80)
        for ngram in df['N-граммы'].unique():
            ngram_df = df[df['N-граммы'] == ngram]
            report.append(f"\nN-граммы {ngram}:")
            report.append(f"  Средняя размерность: {ngram_df['Размерность'].mean():.0f}")
            report.append(f"  Средняя разреженность: {ngram_df['Разреженность'].mean():.2%}")
            report.append(f"  Средняя семантическая согласованность: {ngram_df['Семантическая согласованность'].mean():.4f}")
            report.append(f"  Среднее время обработки: {ngram_df['Время обработки (сек)'].mean():.2f} сек")
        
        # Лучшие результаты
        report.append("\n")
        report.append("3. ЛУЧШИЕ РЕЗУЛЬТАТЫ:")
        report.append("-" * 80)
        
        best_consistency = df.loc[df['Семантическая согласованность'].idxmax()]
        report.append(f"\nЛучшая семантическая согласованность:")
        report.append(f"  Метод: {best_consistency['Метод']}")
        report.append(f"  N-граммы: {best_consistency['N-граммы']}")
        report.append(f"  Значение: {best_consistency['Семантическая согласованность']:.4f}")
        
        fastest = df.loc[df['Время обработки (сек)'].idxmin()]
        report.append(f"\nСамое быстрое время обработки:")
        report.append(f"  Метод: {fastest['Метод']}")
        report.append(f"  N-граммы: {fastest['N-граммы']}")
        report.append(f"  Время: {fastest['Время обработки (сек)']:.4f} сек")
        
        lowest_memory = df.loc[df['Память (МБ)'].idxmin()]
        report.append(f"\nМинимальное использование памяти:")
        report.append(f"  Метод: {lowest_memory['Метод']}")
        report.append(f"  N-граммы: {lowest_memory['N-граммы']}")
        report.append(f"  Память: {lowest_memory['Память (МБ)']:.2f} МБ")
        
        # Выводы
        report.append("\n")
        report.append("4. ВЫВОДЫ:")
        report.append("-" * 80)
        report.append("""
1. Размерность: TF-IDF и Bag of Words создают одинаковое количество признаков при одинаковых 
   параметрах n-грамм. One-Hot Encoding может создавать больше признаков из-за бинарного представления.

2. Разреженность: Все методы создают разреженные матрицы, особенно при использовании больших 
   n-грамм. Разреженность увеличивается с ростом размера n-грамм.

3. Семантическая согласованность: TF-IDF обычно показывает лучшую семантическую согласованность 
   благодаря взвешиванию терминов. Комбинации n-грамм (1-2, 1-3) могут улучшить согласованность 
   за счет учета контекста.

4. Вычислительная эффективность: One-Hot Encoding обычно самый быстрый метод. Bag of Words 
   немного медленнее из-за подсчета частот. TF-IDF самый медленный из-за вычисления IDF весов.

5. Рекомендации:
   - Для быстрой обработки: One-Hot Encoding с униграммами
   - Для лучшей семантической согласованности: TF-IDF с комбинацией n-грамм (1-2 или 1-3)
   - Для баланса скорости и качества: Bag of Words с униграммами или биграммами
        """)
        
        # Сохранение отчёта
        report_text = "\n".join(report)
        with open(filename, 'w', encoding='utf-8') as f:
            f.write(report_text)
        
        print(f"\nОтчёт сохранён в {filename}")
        print("\n" + "="*80)
        print("КРАТКОЕ РЕЗЮМЕ")
        print("="*80)
        print(report_text[:2000])  # Первые 2000 символов


def main():
    """Основная функция для запуска эксперимента"""
    import os
    
    # Определяем файл корпуса
    corpus_file = None
    if os.path.exists('ria_ru_corpus_advanced_cleaned.jsonl'):
        corpus_file = 'ria_ru_corpus_advanced_cleaned.jsonl'
    elif os.path.exists('ria_ru_corpus_cleaned.jsonl'):
        corpus_file = 'ria_ru_corpus_cleaned.jsonl'
    elif os.path.exists('ria_ru_corpus.jsonl'):
        corpus_file = 'ria_ru_corpus.jsonl'
    else:
        print("❌ Не найден файл корпуса!")
        return
    
    # Создаём и запускаем эксперимент
    experiment = VectorizationExperiment(corpus_path=corpus_file, max_docs=500)
    experiment.run_experiment()
    
    # Сохраняем результаты
    results_df = experiment.save_results("vectorization_metrics.csv")
    
    # Генерируем отчёт
    experiment.generate_report("vectorization_report.txt")
    
    # Выводим результаты
    if results_df is not None:
        print("\n" + "="*80)
        print("РЕЗУЛЬТАТЫ ЭКСПЕРИМЕНТА")
        print("="*80)
        print(results_df.to_string(index=False))


if __name__ == "__main__":
    main()

