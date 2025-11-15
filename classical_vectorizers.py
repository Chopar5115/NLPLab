"""
Модуль для классических методов векторизации текста:
- One-Hot Encoding для слов и n-грамм
- Bag of Words с различными схемами взвешивания
- TF-IDF с настройкой параметров
- Поддержка n-грамм (1-3) и их комбинаций
- Анализ разреженности и размерности матриц
"""

import json
import numpy as np
import pandas as pd
from typing import List, Dict, Tuple, Optional, Union
from collections import Counter
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.preprocessing import LabelBinarizer
from scipy.sparse import csr_matrix, issparse
import warnings
warnings.filterwarnings('ignore')


class ClassicalVectorizers:
    """Класс для работы с классическими методами векторизации текста"""
    
    def __init__(self, texts: Optional[List[str]] = None, corpus_path: Optional[str] = None):
        """
        Инициализация векторизатора
        
        Args:
            texts: Список текстов для векторизации (приоритет)
            corpus_path: Путь к файлу корпуса в формате JSONL (если texts не указан)
        """
        self.corpus = []
        self.texts = []
        
        if texts is not None:
            self.texts = texts
            if not self.texts:
                raise ValueError("Список текстов пуст")
        elif corpus_path is not None:
            self.corpus_path = corpus_path
            self._load_corpus()
        else:
            # По умолчанию загружаем из файла
            self.corpus_path = "ria_ru_corpus_advanced_cleaned.jsonl"
            self._load_corpus()
    
    def _load_corpus(self):
        """Загрузка корпуса из JSONL файла"""
        try:
            with open(self.corpus_path, 'r', encoding='utf-8') as f:
                for line in f:
                    if line.strip():
                        doc = json.loads(line)
                        self.corpus.append(doc)
                        # Используем поле 'text' для векторизации
                        text = doc.get('text', '')
                        if text:
                            self.texts.append(text)
            
            if not self.texts:
                raise ValueError("Корпус пуст или не содержит текстов")
                
        except FileNotFoundError:
            raise FileNotFoundError(f"Файл корпуса не найден: {self.corpus_path}")
        except json.JSONDecodeError as e:
            raise ValueError(f"Ошибка парсинга JSON: {e}")
    
    def one_hot_encoding(
        self, 
        ngram_range: Tuple[int, int] = (1, 1),
        max_features: Optional[int] = None,
        min_df: Union[int, float] = 1,
        max_df: Union[int, float] = 1.0
    ) -> Tuple[np.ndarray, List[str]]:
        """
        One-Hot Encoding для слов и n-грамм
        
        Args:
            ngram_range: Диапазон n-грамм (min_n, max_n)
            max_features: Максимальное количество признаков
            min_df: Минимальная частота документа
            max_df: Максимальная частота документа
            
        Returns:
            Tuple[матрица one-hot, список признаков]
        """
        # Используем CountVectorizer с binary=True для one-hot
        vectorizer = CountVectorizer(
            ngram_range=ngram_range,
            max_features=max_features,
            min_df=min_df,
            max_df=max_df,
            binary=True  # One-hot encoding
        )
        
        matrix = vectorizer.fit_transform(self.texts)
        feature_names = vectorizer.get_feature_names_out().tolist()
        
        # Конвертируем в dense для one-hot (если не слишком большой)
        if matrix.shape[1] <= 10000:
            matrix_dense = matrix.toarray()
        else:
            matrix_dense = matrix
            pass  # Матрица слишком большая, оставлена в sparse формате
        
        self._analyze_matrix(matrix, "One-Hot Encoding", verbose=False)
        
        return matrix_dense, feature_names
    
    def bag_of_words(
        self,
        ngram_range: Tuple[int, int] = (1, 1),
        max_features: Optional[int] = None,
        min_df: Union[int, float] = 1,
        max_df: Union[int, float] = 1.0,
        weighting: str = 'count'
    ) -> Tuple[Union[np.ndarray, csr_matrix], List[str], Dict]:
        """
        Bag of Words с различными схемами взвешивания
        
        Args:
            ngram_range: Диапазон n-грамм (min_n, max_n)
            max_features: Максимальное количество признаков
            min_df: Минимальная частота документа
            max_df: Максимальная частота документа
            weighting: Схема взвешивания ('count', 'binary', 'freq', 'log')
            
        Returns:
            Tuple[матрица, список признаков, словарь статистики]
        """
        # Базовая векторизация
        vectorizer = CountVectorizer(
            ngram_range=ngram_range,
            max_features=max_features,
            min_df=min_df,
            max_df=max_df,
            binary=(weighting == 'binary')
        )
        
        matrix = vectorizer.fit_transform(self.texts)
        feature_names = vectorizer.get_feature_names_out().tolist()
        
        # Применяем различные схемы взвешивания
        if weighting == 'count':
            # Просто счетчик (уже получен)
            weighted_matrix = matrix
        elif weighting == 'binary':
            # Бинарное представление (уже получен через binary=True)
            weighted_matrix = matrix
        elif weighting == 'freq':
            # Нормализация по частоте в документе
            row_sums = matrix.sum(axis=1)
            row_sums[row_sums == 0] = 1  # Избегаем деления на ноль
            weighted_matrix = matrix.multiply(1.0 / row_sums)
        elif weighting == 'log':
            # Логарифмическое взвешивание
            weighted_matrix = matrix.copy()
            weighted_matrix.data = np.log1p(weighted_matrix.data)
        else:
            raise ValueError(f"Неизвестная схема взвешивания: {weighting}")
        
        stats = self._analyze_matrix(weighted_matrix, f"Bag of Words ({weighting})", verbose=False)
        
        return weighted_matrix, feature_names, stats
    
    def tfidf_vectorization(
        self,
        ngram_range: Tuple[int, int] = (1, 1),
        max_features: Optional[int] = None,
        min_df: Union[int, float] = 1,
        max_df: Union[int, float] = 1.0,
        smooth_idf: bool = True,
        sublinear_tf: bool = False,
        norm: str = 'l2'
    ) -> Tuple[csr_matrix, List[str], Dict]:
        """
        TF-IDF векторизация с настройкой параметров
        
        Args:
            ngram_range: Диапазон n-грамм (min_n, max_n)
            max_features: Максимальное количество признаков
            min_df: Минимальная частота документа
            max_df: Максимальная частота документа
            smooth_idf: Использовать сглаживание IDF
            sublinear_tf: Использовать sublinear TF scaling (1 + log(tf))
            norm: Нормализация ('l1', 'l2', None)
            
        Returns:
            Tuple[матрица TF-IDF, список признаков, словарь статистики]
        """
        vectorizer = TfidfVectorizer(
            ngram_range=ngram_range,
            max_features=max_features,
            min_df=min_df,
            max_df=max_df,
            smooth_idf=smooth_idf,
            sublinear_tf=sublinear_tf,
            norm=norm
        )
        
        matrix = vectorizer.fit_transform(self.texts)
        feature_names = vectorizer.get_feature_names_out().tolist()
        
        stats = self._analyze_matrix(matrix, "TF-IDF", verbose=False)
        
        return matrix, feature_names, stats
    
    def _analyze_matrix(
        self, 
        matrix: Union[np.ndarray, csr_matrix], 
        method_name: str,
        verbose: bool = False
    ) -> Dict:
        """
        Анализ разреженности и размерности матрицы
        
        Args:
            matrix: Векторизованная матрица
            method_name: Название метода для вывода
            
        Returns:
            Словарь со статистикой
        """
        is_sparse = issparse(matrix)
        
        if is_sparse:
            shape = matrix.shape
            nnz = matrix.nnz  # Количество ненулевых элементов
            total_elements = shape[0] * shape[1]
            sparsity = 1.0 - (nnz / total_elements)
            density = nnz / total_elements
            
            # Статистика по значениям
            data = matrix.data
            mean_val = np.mean(data)
            std_val = np.std(data)
            min_val = np.min(data)
            max_val = np.max(data)
        else:
            shape = matrix.shape
            nnz = np.count_nonzero(matrix)
            total_elements = matrix.size
            sparsity = 1.0 - (nnz / total_elements)
            density = nnz / total_elements
            
            # Статистика по значениям
            mean_val = np.mean(matrix)
            std_val = np.std(matrix)
            min_val = np.min(matrix)
            max_val = np.max(matrix)
        
        stats = {
            'shape': shape,
            'n_documents': shape[0],
            'n_features': shape[1],
            'nnz': nnz,
            'total_elements': total_elements,
            'sparsity': sparsity,
            'density': density,
            'mean_value': mean_val,
            'std_value': std_val,
            'min_value': min_val,
            'max_value': max_val,
            'is_sparse': is_sparse
        }
        
        if verbose:
            print(f"\n[ANALYSIS] Анализ матрицы ({method_name}):")
            print(f"   Размерность: {shape[0]} документов x {shape[1]} признаков")
            print(f"   Ненулевых элементов: {nnz:,} из {total_elements:,}")
            print(f"   Разреженность: {sparsity:.2%}")
            print(f"   Плотность: {density:.2%}")
            print(f"   Формат: {'Sparse (CSR)' if is_sparse else 'Dense'}")
            print(f"   Статистика значений:")
            print(f"      Среднее: {mean_val:.6f}")
            print(f"      Стд. откл.: {std_val:.6f}")
            print(f"      Мин: {min_val:.6f}")
            print(f"      Макс: {max_val:.6f}")
        
        return stats
    
    def compare_ngram_ranges(
        self,
        ngram_ranges: List[Tuple[int, int]] = [(1, 1), (2, 2), (3, 3), (1, 2), (1, 3)],
        method: str = 'tfidf',
        max_features: Optional[int] = 10000
    ) -> pd.DataFrame:
        """
        Сравнение различных диапазонов n-грамм
        
        Args:
            ngram_ranges: Список диапазонов n-грамм для сравнения
            method: Метод векторизации ('tfidf', 'bow', 'onehot')
            max_features: Максимальное количество признаков
            
        Returns:
            DataFrame со сравнением
        """
        print(f"\n{'='*60}")
        print(f"СРАВНЕНИЕ N-ГРАММ ({method.upper()})")
        print(f"{'='*60}")
        
        results = []
        
        for ngram_range in ngram_ranges:
            try:
                if method == 'tfidf':
                    matrix, features, stats = self.tfidf_vectorization(
                        ngram_range=ngram_range,
                        max_features=max_features
                    )
                elif method == 'bow':
                    matrix, features, stats = self.bag_of_words(
                        ngram_range=ngram_range,
                        max_features=max_features
                    )
                elif method == 'onehot':
                    matrix, features = self.one_hot_encoding(
                        ngram_range=ngram_range,
                        max_features=max_features
                    )
                    stats = self._analyze_matrix(matrix, f"One-Hot ({ngram_range})")
                else:
                    raise ValueError(f"Неизвестный метод: {method}")
                
                results.append({
                    'ngram_range': str(ngram_range),
                    'n_features': stats['n_features'],
                    'sparsity': stats['sparsity'],
                    'density': stats['density'],
                    'mean_value': stats['mean_value'],
                    'std_value': stats['std_value']
                })
                
            except Exception as e:
                print(f"[ERROR] Ошибка для ngram_range={ngram_range}: {e}")
                continue
        
        df = pd.DataFrame(results)
        print(f"\n[TABLE] Сводная таблица сравнения:")
        print(df.to_string(index=False))
        
        return df
    
    def compare_weighting_schemes(
        self,
        ngram_range: Tuple[int, int] = (1, 1),
        max_features: Optional[int] = 10000
    ) -> pd.DataFrame:
        """
        Сравнение различных схем взвешивания для Bag of Words
        
        Args:
            ngram_range: Диапазон n-грамм
            max_features: Максимальное количество признаков
            
        Returns:
            DataFrame со сравнением
        """
        print(f"\n{'='*60}")
        print("СРАВНЕНИЕ СХЕМ ВЗВЕШИВАНИЯ (BAG OF WORDS)")
        print(f"{'='*60}")
        
        schemes = ['count', 'binary', 'freq', 'log']
        results = []
        
        for scheme in schemes:
            try:
                matrix, features, stats = self.bag_of_words(
                    ngram_range=ngram_range,
                    max_features=max_features,
                    weighting=scheme
                )
                
                results.append({
                    'weighting': scheme,
                    'n_features': stats['n_features'],
                    'sparsity': stats['sparsity'],
                    'mean_value': stats['mean_value'],
                    'std_value': stats['std_value'],
                    'min_value': stats['min_value'],
                    'max_value': stats['max_value']
                })
                
            except Exception as e:
                print(f"[ERROR] Ошибка для weighting={scheme}: {e}")
                continue
        
        df = pd.DataFrame(results)
        print(f"\n[TABLE] Сводная таблица сравнения:")
        print(df.to_string(index=False))
        
        return df
    
    def compare_tfidf_params(
        self,
        ngram_range: Tuple[int, int] = (1, 1),
        max_features: Optional[int] = 10000
    ) -> pd.DataFrame:
        """
        Сравнение различных параметров TF-IDF
        
        Args:
            ngram_range: Диапазон n-грамм
            max_features: Максимальное количество признаков
            
        Returns:
            DataFrame со сравнением
        """
        print(f"\n{'='*60}")
        print("СРАВНЕНИЕ ПАРАМЕТРОВ TF-IDF")
        print(f"{'='*60}")
        
        param_combinations = [
            {'smooth_idf': True, 'sublinear_tf': False, 'norm': 'l2'},
            {'smooth_idf': False, 'sublinear_tf': False, 'norm': 'l2'},
            {'smooth_idf': True, 'sublinear_tf': True, 'norm': 'l2'},
            {'smooth_idf': True, 'sublinear_tf': False, 'norm': 'l1'},
            {'smooth_idf': True, 'sublinear_tf': False, 'norm': None},
        ]
        
        results = []
        
        for params in param_combinations:
            try:
                matrix, features, stats = self.tfidf_vectorization(
                    ngram_range=ngram_range,
                    max_features=max_features,
                    **params
                )
                
                param_str = f"smooth={params['smooth_idf']}, sublinear={params['sublinear_tf']}, norm={params['norm']}"
                results.append({
                    'parameters': param_str,
                    'n_features': stats['n_features'],
                    'sparsity': stats['sparsity'],
                    'mean_value': stats['mean_value'],
                    'std_value': stats['std_value'],
                    'min_value': stats['min_value'],
                    'max_value': stats['max_value']
                })
                
            except Exception as e:
                print(f"[ERROR] Ошибка для params={params}: {e}")
                continue
        
        df = pd.DataFrame(results)
        print(f"\n[TABLE] Сводная таблица сравнения:")
        print(df.to_string(index=False))
        
        return df
    
    def get_top_features(
        self,
        matrix: Union[np.ndarray, csr_matrix],
        feature_names: List[str],
        top_n: int = 20,
        doc_idx: Optional[int] = None
    ) -> pd.DataFrame:
        """
        Получить топ признаков по важности
        
        Args:
            matrix: Векторизованная матрица
            feature_names: Список названий признаков
            top_n: Количество топ признаков
            doc_idx: Индекс документа (если None, то по всей матрице)
            
        Returns:
            DataFrame с топ признаками
        """
        if doc_idx is not None:
            # Для конкретного документа
            if issparse(matrix):
                row = matrix[doc_idx].toarray().flatten()
            else:
                row = matrix[doc_idx]
            
            # Сортируем по убыванию
            top_indices = np.argsort(row)[::-1][:top_n]
            top_values = row[top_indices]
            top_features = [feature_names[i] for i in top_indices]
            
            df = pd.DataFrame({
                'feature': top_features,
                'value': top_values
            })
            
            print(f"\n[TOP] Топ-{top_n} признаков для документа #{doc_idx}:")
        else:
            # По всей матрице (сумма по всем документам)
            if issparse(matrix):
                sums = np.array(matrix.sum(axis=0)).flatten()
            else:
                sums = matrix.sum(axis=0)
            
            top_indices = np.argsort(sums)[::-1][:top_n]
            top_values = sums[top_indices]
            top_features = [feature_names[i] for i in top_indices]
            
            df = pd.DataFrame({
                'feature': top_features,
                'total_value': top_values
            })
            
            print(f"\n[TOP] Топ-{top_n} признаков по всей коллекции:")
        
        print(df.to_string(index=False))
        return df


def main():
    """Основная функция для демонстрации работы модуля"""
    print("="*60)
    print("КЛАССИЧЕСКИЕ МЕТОДЫ ВЕКТОРИЗАЦИИ ТЕКСТА")
    print("="*60)
    
    # Инициализация
    vectorizer = ClassicalVectorizers()
    
    # 1. One-Hot Encoding
    print("\n" + "="*60)
    print("1. ONE-HOT ENCODING")
    print("="*60)
    onehot_matrix, onehot_features = vectorizer.one_hot_encoding(
        ngram_range=(1, 1),
        max_features=5000
    )
    
    # 2. Bag of Words с разными схемами взвешивания
    print("\n" + "="*60)
    print("2. BAG OF WORDS")
    print("="*60)
    bow_matrix, bow_features, bow_stats = vectorizer.bag_of_words(
        ngram_range=(1, 1),
        max_features=5000,
        weighting='count'
    )
    
    # 3. TF-IDF
    print("\n" + "="*60)
    print("3. TF-IDF")
    print("="*60)
    tfidf_matrix, tfidf_features, tfidf_stats = vectorizer.tfidf_vectorization(
        ngram_range=(1, 1),
        max_features=5000,
        smooth_idf=True,
        sublinear_tf=False
    )
    
    # 4. Сравнение n-грамм
    print("\n" + "="*60)
    print("4. СРАВНЕНИЕ N-ГРАММ")
    print("="*60)
    ngram_comparison = vectorizer.compare_ngram_ranges(
        ngram_ranges=[(1, 1), (2, 2), (1, 2), (1, 3)],
        method='tfidf',
        max_features=5000
    )
    
    # 5. Сравнение схем взвешивания
    print("\n" + "="*60)
    print("5. СРАВНЕНИЕ СХЕМ ВЗВЕШИВАНИЯ")
    print("="*60)
    weighting_comparison = vectorizer.compare_weighting_schemes(
        ngram_range=(1, 1),
        max_features=5000
    )
    
    # 6. Сравнение параметров TF-IDF
    print("\n" + "="*60)
    print("6. СРАВНЕНИЕ ПАРАМЕТРОВ TF-IDF")
    print("="*60)
    tfidf_params_comparison = vectorizer.compare_tfidf_params(
        ngram_range=(1, 1),
        max_features=5000
    )
    
    # 7. Топ признаки
    print("\n" + "="*60)
    print("7. ТОП ПРИЗНАКИ")
    print("="*60)
    top_features = vectorizer.get_top_features(
        tfidf_matrix,
        tfidf_features,
        top_n=20
    )
    
    print("\n" + "="*60)
    print("[OK] АНАЛИЗ ЗАВЕРШЕН")
    print("="*60)


if __name__ == "__main__":
    main()

