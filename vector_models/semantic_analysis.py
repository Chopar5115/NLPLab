"""
Модуль для семантического анализа векторных представлений слов:
- Косинусное расстояние и семантическое сходство
- Векторная арифметика и word analogies
- Анализ семантических осей (гендер, профессии, оценки)
- Качественный анализ ближайших соседей
"""

import logging
import numpy as np
from typing import List, Dict, Tuple, Optional, Union, Any
from collections import defaultdict, Counter
from scipy.spatial.distance import cosine
from scipy.stats import spearmanr
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# Gensim
from gensim.models import Word2Vec, FastText, Doc2Vec, KeyedVectors

# GloVe
try:
    from glove import Glove
    GLOVE_AVAILABLE = True
except ImportError:
    GLOVE_AVAILABLE = False

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')


class SemanticAnalyzer:
    """Класс для семантического анализа векторных представлений"""
    
    def __init__(self, model, model_type: str = 'Word2Vec'):
        """
        Args:
            model: обученная модель (Word2Vec, FastText, GloVe)
            model_type: тип модели ('Word2Vec', 'FastText', 'GloVe')
        """
        self.model = model
        self.model_type = model_type
        
        # Получаем векторы слов в зависимости от типа модели
        if model_type in ['Word2Vec', 'FastText']:
            self.wv = model.wv
            self.vocab = list(self.wv.key_to_index.keys())
        elif model_type == 'GloVe' and GLOVE_AVAILABLE:
            self.wv = None
            self.vocab = list(model.dictionary.keys())
        else:
            raise ValueError(f"Неизвестный тип модели: {model_type}")
    
    def get_vector(self, word: str) -> Optional[np.ndarray]:
        """Получает вектор слова"""
        try:
            if self.model_type in ['Word2Vec', 'FastText']:
                return self.wv[word]
            elif self.model_type == 'GloVe' and GLOVE_AVAILABLE:
                if word in self.model.dictionary:
                    idx = self.model.dictionary[word]
                    return self.model.word_vectors[idx]
            return None
        except (KeyError, IndexError):
            return None
    
    def word_exists(self, word: str) -> bool:
        """Проверяет, есть ли слово в словаре"""
        if self.model_type in ['Word2Vec', 'FastText']:
            return word in self.wv
        elif self.model_type == 'GloVe' and GLOVE_AVAILABLE:
            return word in self.model.dictionary
        return False
    
    # ========== 6.1. Косинусное расстояние и семантическое сходство ==========
    
    def cosine_similarity(self, word1: str, word2: str) -> Optional[float]:
        """
        Вычисляет косинусное сходство между двумя словами
        
        Args:
            word1: первое слово
            word2: второе слово
        
        Returns:
            косинусное сходство (от -1 до 1) или None
        """
        vec1 = self.get_vector(word1)
        vec2 = self.get_vector(word2)
        
        if vec1 is None or vec2 is None:
            return None
        
        # Косинусное сходство = 1 - косинусное расстояние
        similarity = 1 - cosine(vec1, vec2)
        return float(similarity)
    
    def analyze_distance_distribution(self, sample_size: int = 1000) -> Dict:
        """
        Анализирует распределение косинусных расстояний в пространстве
        
        Args:
            sample_size: количество случайных пар для анализа
        
        Returns:
            словарь с метриками распределения
        """
        logging.info(f"Анализ распределения расстояний (выборка: {sample_size} пар)...")
        
        if len(self.vocab) < 2:
            logging.warning("Недостаточно слов в словаре")
            return {}
        
        # Выбираем случайные пары слов
        np.random.seed(42)
        distances = []
        similarities = []
        
        for _ in range(sample_size):
            word1, word2 = np.random.choice(self.vocab, size=2, replace=False)
            sim = self.cosine_similarity(word1, word2)
            if sim is not None:
                similarities.append(sim)
                distances.append(1 - sim)  # расстояние = 1 - сходство
        
        if not similarities:
            logging.warning("Не удалось вычислить сходства")
            return {}
        
        similarities = np.array(similarities)
        distances = np.array(distances)
        
        metrics = {
            'mean_similarity': float(np.mean(similarities)),
            'std_similarity': float(np.std(similarities)),
            'min_similarity': float(np.min(similarities)),
            'max_similarity': float(np.max(similarities)),
            'median_similarity': float(np.median(similarities)),
            'mean_distance': float(np.mean(distances)),
            'std_distance': float(np.std(distances)),
            'min_distance': float(np.min(distances)),
            'max_distance': float(np.max(distances)),
            'median_distance': float(np.median(distances)),
            'sample_size': len(similarities)
        }
        
        logging.info(f"Среднее сходство: {metrics['mean_similarity']:.4f} ± {metrics['std_similarity']:.4f}")
        logging.info(f"Среднее расстояние: {metrics['mean_distance']:.4f} ± {metrics['std_distance']:.4f}")
        
        return metrics
    
    def build_similarity_matrix(self, words: List[str]) -> Tuple[np.ndarray, List[str]]:
        """
        Строит матрицу семантической близости для тестовых слов
        
        Args:
            words: список слов для анализа
        
        Returns:
            кортеж (матрица сходств, список существующих слов)
        """
        logging.info(f"Построение матрицы сходства для {len(words)} слов...")
        
        # Фильтруем только существующие слова
        valid_words = [w for w in words if self.word_exists(w)]
        
        if len(valid_words) < 2:
            logging.warning("Недостаточно существующих слов")
            return np.array([]), []
        
        n = len(valid_words)
        matrix = np.zeros((n, n))
        
        for i, word1 in enumerate(valid_words):
            for j, word2 in enumerate(valid_words):
                if i == j:
                    matrix[i, j] = 1.0
                else:
                    sim = self.cosine_similarity(word1, word2)
                    if sim is not None:
                        matrix[i, j] = sim
        
        logging.info(f"Матрица построена для {n} слов")
        return matrix, valid_words
    
    def visualize_similarity_matrix(self, matrix: np.ndarray, words: List[str], 
                                     output_path: Optional[str] = None) -> None:
        """
        Визуализирует матрицу семантической близости
        
        Args:
            matrix: матрица сходств
            words: список слов
            output_path: путь для сохранения графика (опционально)
        """
        if matrix.size == 0 or len(words) == 0:
            logging.warning("Нет данных для визуализации")
            return
        
        fig, ax = plt.subplots(figsize=(12, 10))
        
        # Создаем heatmap
        sns.heatmap(matrix, annot=True, fmt='.2f', cmap='coolwarm', center=0,
                   xticklabels=words, yticklabels=words, ax=ax,
                   cbar_kws={'label': 'Косинусное сходство'})
        
        ax.set_title('Матрица семантической близости', fontsize=14, pad=20)
        ax.set_xlabel('Слова', fontsize=12)
        ax.set_ylabel('Слова', fontsize=12)
        
        plt.xticks(rotation=45, ha='right')
        plt.yticks(rotation=0)
        plt.tight_layout()
        
        if output_path:
            plt.savefig(output_path, dpi=300, bbox_inches='tight')
            logging.info(f"График сохранен: {output_path}")
        else:
            plt.show()
        
        plt.close()
    
    def evaluate_word_pairs(self, pairs: List[Tuple[str, str, str, float]]) -> Dict:
        """
        Оценивает сходство для пар синонимов, антонимов, тематически близких слов
        
        Args:
            pairs: список кортежей (word1, word2, category, expected_similarity)
                  category: 'synonym', 'antonym', 'related', 'unrelated'
        
        Returns:
            словарь с метриками по категориям
        """
        logging.info(f"Оценка сходства для {len(pairs)} пар слов...")
        
        results_by_category = defaultdict(list)
        
        for word1, word2, category, expected_sim in pairs:
            if not (self.word_exists(word1) and self.word_exists(word2)):
                continue
            
            sim = self.cosine_similarity(word1, word2)
            if sim is not None:
                results_by_category[category].append({
                    'word1': word1,
                    'word2': word2,
                    'similarity': sim,
                    'expected_similarity': expected_sim
                })
        
        # Вычисляем метрики по категориям
        category_metrics = {}
        for category, results in results_by_category.items():
            if not results:
                continue
            
            similarities = [r['similarity'] for r in results]
            expected = [r['expected_similarity'] for r in results]
            
            category_metrics[category] = {
                'mean_similarity': float(np.mean(similarities)),
                'std_similarity': float(np.std(similarities)),
                'min_similarity': float(np.min(similarities)),
                'max_similarity': float(np.max(similarities)),
                'count': len(results),
                'correlation_with_expected': float(spearmanr(similarities, expected)[0]) if len(similarities) > 1 else 0.0
            }
            
            logging.info(f"{category}: среднее сходство = {category_metrics[category]['mean_similarity']:.4f} (n={len(results)})")
        
        return {
            'by_category': category_metrics,
            'total_pairs': len(pairs),
            'found_pairs': sum(len(r) for r in results_by_category.values())
        }
    
    # ========== 6.2. Векторная арифметика и word analogies ==========
    
    def vector_arithmetic(self, positive: List[str], negative: List[str] = None, topn: int = 10) -> List[Tuple[str, float]]:
        """
        Выполняет векторную арифметику: positive - negative
        
        Args:
            positive: список слов со знаком +
            negative: список слов со знаком - (опционально)
            topn: количество ближайших результатов
        
        Returns:
            список кортежей (слово, сходство)
        """
        if negative is None:
            negative = []
        
        # Получаем векторы
        pos_vectors = []
        neg_vectors = []
        
        for word in positive:
            vec = self.get_vector(word)
            if vec is not None:
                pos_vectors.append(vec)
        
        for word in negative:
            vec = self.get_vector(word)
            if vec is not None:
                neg_vectors.append(vec)
        
        if not pos_vectors:
            return []
        
        # Вычисляем целевой вектор
        target_vec = np.sum(pos_vectors, axis=0) - np.sum(neg_vectors, axis=0)
        target_vec = target_vec / np.linalg.norm(target_vec)  # нормализация
        
        # Находим ближайшие слова
        similarities = []
        exclude_words = set(positive + (negative or []))
        
        for word in self.vocab:
            if word in exclude_words:
                continue
            
            vec = self.get_vector(word)
            if vec is not None:
                vec_norm = vec / np.linalg.norm(vec)
                sim = np.dot(target_vec, vec_norm)
                similarities.append((word, float(sim)))
        
        # Сортируем по убыванию сходства
        similarities.sort(key=lambda x: x[1], reverse=True)
        return similarities[:topn]
    
    def evaluate_analogies(self, analogy_sets: Dict[str, List[Tuple[str, str, str, str]]]) -> Dict:
        """
        Оценивает точность аналогий по категориям
        
        Args:
            analogy_sets: словарь {category: [(a, b, c, expected_d), ...]}
                         категории: 'semantic', 'syntactic', 'morphological', 'gender', etc.
        
        Returns:
            словарь с метриками по категориям
        """
        logging.info("Оценка word analogies по категориям...")
        
        category_results = {}
        
        for category, analogies in analogy_sets.items():
            correct = 0
            total = 0
            found = 0
            
            for a, b, c, expected_d in analogies:
                # Проверяем наличие всех слов
                if not all([self.word_exists(w) for w in [a, b, c, expected_d]]):
                    continue
                
                found += 1
                total += 1
                
                # Выполняем векторную арифметику: b - a + c
                results = self.vector_arithmetic(positive=[b, c], negative=[a], topn=5)
                
                if results:
                    predicted_words = [word for word, _ in results]
                    if expected_d in predicted_words:
                        correct += 1
            
            accuracy = correct / total if total > 0 else 0.0
            coverage = found / len(analogies) if len(analogies) > 0 else 0.0
            
            category_results[category] = {
                'accuracy': accuracy,
                'coverage': coverage,
                'correct': correct,
                'total': total,
                'found': found,
                'total_analogies': len(analogies)
            }
            
            logging.info(f"{category}: точность = {accuracy:.4f}, покрытие = {coverage:.4f} ({correct}/{total})")
        
        # Общая статистика
        all_correct = sum(r['correct'] for r in category_results.values())
        all_total = sum(r['total'] for r in category_results.values())
        overall_accuracy = all_correct / all_total if all_total > 0 else 0.0
        
        return {
            'by_category': category_results,
            'overall_accuracy': overall_accuracy,
            'overall_correct': all_correct,
            'overall_total': all_total
        }
    
    # ========== 6.3. Анализ семантических осей ==========
    
    def define_semantic_axis(self, positive_words: List[str], negative_words: List[str]) -> Optional[np.ndarray]:
        """
        Определяет семантическую ось как разность между положительными и отрицательными примерами
        
        Args:
            positive_words: слова с положительным полюсом оси
            negative_words: слова с отрицательным полюсом оси
        
        Returns:
            вектор оси или None
        """
        pos_vectors = []
        neg_vectors = []
        
        for word in positive_words:
            vec = self.get_vector(word)
            if vec is not None:
                pos_vectors.append(vec)
        
        for word in negative_words:
            vec = self.get_vector(word)
            if vec is not None:
                neg_vectors.append(vec)
        
        if not pos_vectors or not neg_vectors:
            return None
        
        # Вычисляем средние векторы
        pos_mean = np.mean(pos_vectors, axis=0)
        neg_mean = np.mean(neg_vectors, axis=0)
        
        # Ось = разность средних
        axis = pos_mean - neg_mean
        axis = axis / np.linalg.norm(axis)  # нормализация
        
        return axis
    
    def project_word_on_axis(self, word: str, axis: np.ndarray) -> Optional[float]:
        """
        Проецирует слово на семантическую ось
        
        Args:
            word: слово для проекции
            axis: вектор оси
        
        Returns:
            значение проекции (скалярное произведение)
        """
        vec = self.get_vector(word)
        if vec is None:
            return None
        
        vec_norm = vec / np.linalg.norm(vec)
        projection = np.dot(vec_norm, axis)
        return float(projection)
    
    def analyze_bias(self, axis_name: str, positive_words: List[str], 
                     negative_words: List[str], test_words: List[str]) -> Dict:
        """
        Измеряет смещение (bias) в модели по заданной оси
        
        Args:
            axis_name: название оси (например, 'gender', 'profession')
            positive_words: слова положительного полюса
            negative_words: слова отрицательного полюса
            test_words: слова для тестирования
        
        Returns:
            словарь с метриками смещения
        """
        logging.info(f"Анализ смещения по оси '{axis_name}'...")
        
        axis = self.define_semantic_axis(positive_words, negative_words)
        if axis is None:
            logging.warning(f"Не удалось определить ось '{axis_name}'")
            return {}
        
        # Проецируем тестовые слова
        projections = []
        valid_words = []
        
        for word in test_words:
            proj = self.project_word_on_axis(word, axis)
            if proj is not None:
                projections.append(proj)
                valid_words.append(word)
        
        if not projections:
            return {}
        
        projections = np.array(projections)
        
        # Вычисляем метрики смещения
        mean_projection = float(np.mean(projections))
        std_projection = float(np.std(projections))
        
        # Количество слов с положительной и отрицательной проекцией
        positive_count = sum(1 for p in projections if p > 0)
        negative_count = sum(1 for p in projections if p < 0)
        
        metrics = {
            'axis_name': axis_name,
            'mean_projection': mean_projection,
            'std_projection': std_projection,
            'min_projection': float(np.min(projections)),
            'max_projection': float(np.max(projections)),
            'positive_count': positive_count,
            'negative_count': negative_count,
            'neutral_count': len(projections) - positive_count - negative_count,
            'total_words': len(projections),
            'bias_score': abs(mean_projection)  # абсолютное значение среднего смещения
        }
        
        logging.info(f"Смещение по оси '{axis_name}': {mean_projection:.4f} ± {std_projection:.4f}")
        logging.info(f"  Положительных: {positive_count}, Отрицательных: {negative_count}")
        
        return metrics
    
    def visualize_axis_projection(self, axis_name: str, positive_words: List[str],
                                   negative_words: List[str], test_words: List[str],
                                   output_path: Optional[str] = None) -> None:
        """
        Визуализирует проекции слов на семантическую ось
        
        Args:
            axis_name: название оси
            positive_words: слова положительного полюса
            negative_words: слова отрицательного полюса
            test_words: слова для визуализации
            output_path: путь для сохранения графика (опционально)
        """
        axis = self.define_semantic_axis(positive_words, negative_words)
        if axis is None:
            logging.warning(f"Не удалось определить ось '{axis_name}'")
            return
        
        # Проецируем все слова
        word_projections = []
        
        for word in positive_words:
            proj = self.project_word_on_axis(word, axis)
            if proj is not None:
                word_projections.append(('+', word, proj))
        
        for word in negative_words:
            proj = self.project_word_on_axis(word, axis)
            if proj is not None:
                word_projections.append(('-', word, proj))
        
        for word in test_words:
            proj = self.project_word_on_axis(word, axis)
            if proj is not None:
                word_projections.append(('test', word, proj))
        
        if not word_projections:
            logging.warning("Нет данных для визуализации")
            return
        
        # Сортируем по проекции
        word_projections.sort(key=lambda x: x[2])
        
        # Создаем график
        fig, ax = plt.subplots(figsize=(12, 8))
        
        colors = {'+': 'green', '-': 'red', 'test': 'blue'}
        labels = {'+': 'Положительный полюс', '-': 'Отрицательный полюс', 'test': 'Тестовые слова'}
        
        for pole, word, proj in word_projections:
            ax.scatter(proj, 0, c=colors[pole], label=labels[pole] if pole not in [item[0] for item in word_projections[:word_projections.index((pole, word, proj))]] else '', 
                      alpha=0.7, s=100)
            ax.text(proj, 0.01, word, rotation=45, ha='left', fontsize=8)
        
        ax.axvline(x=0, color='black', linestyle='--', linewidth=1)
        ax.set_xlabel(f'Проекция на ось "{axis_name}"', fontsize=12)
        ax.set_title(f'Проекции слов на семантическую ось "{axis_name}"', fontsize=14)
        ax.set_yticks([])
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if output_path:
            plt.savefig(output_path, dpi=300, bbox_inches='tight')
            logging.info(f"График сохранен: {output_path}")
        else:
            plt.show()
        
        plt.close()
    
    # ========== 6.4. Качественный анализ ближайших соседей ==========
    
    def get_nearest_neighbors(self, word: str, topn: int = 10) -> List[Tuple[str, float]]:
        """
        Находит топ-N ближайших соседей слова
        
        Args:
            word: слово для поиска
            topn: количество соседей
        
        Returns:
            список кортежей (слово, сходство)
        """
        if not self.word_exists(word):
            return []
        
        if self.model_type in ['Word2Vec', 'FastText']:
            return self.wv.most_similar(word, topn=topn)
        elif self.model_type == 'GloVe' and GLOVE_AVAILABLE:
            # Вручную находим ближайшие слова
            word_vec = self.get_vector(word)
            if word_vec is None:
                return []
            
            similarities = []
            for other_word in self.vocab:
                if other_word == word:
                    continue
                other_vec = self.get_vector(other_word)
                if other_vec is not None:
                    sim = self.cosine_similarity(word, other_word)
                    if sim is not None:
                        similarities.append((other_word, sim))
            
            similarities.sort(key=lambda x: x[1], reverse=True)
            return similarities[:topn]
        
        return []
    
    def analyze_neighbors_quality(self, test_words: List[str], topn: int = 10) -> Dict:
        """
        Анализирует качество ближайших соседей для тестовых слов
        
        Args:
            test_words: список слов для анализа
            topn: количество соседей для каждого слова
        
        Returns:
            словарь с метриками качества
        """
        logging.info(f"Анализ качества соседей для {len(test_words)} слов...")
        
        all_neighbors = []
        words_with_neighbors = 0
        
        for word in test_words:
            if not self.word_exists(word):
                continue
            
            neighbors = self.get_nearest_neighbors(word, topn=topn)
            if neighbors:
                words_with_neighbors += 1
                all_neighbors.append({
                    'word': word,
                    'neighbors': neighbors,
                    'mean_similarity': np.mean([sim for _, sim in neighbors]) if neighbors else 0.0
                })
        
        if not all_neighbors:
            logging.warning("Не найдено соседей")
            return {}
        
        # Вычисляем метрики
        mean_similarities = [item['mean_similarity'] for item in all_neighbors]
        
        metrics = {
            'total_words': len(test_words),
            'words_with_neighbors': words_with_neighbors,
            'coverage': words_with_neighbors / len(test_words) if test_words else 0.0,
            'mean_neighbor_similarity': float(np.mean(mean_similarities)),
            'std_neighbor_similarity': float(np.std(mean_similarities)),
            'min_neighbor_similarity': float(np.min(mean_similarities)),
            'max_neighbor_similarity': float(np.max(mean_similarities)),
            'detailed_results': all_neighbors
        }
        
        logging.info(f"Среднее сходство с соседями: {metrics['mean_neighbor_similarity']:.4f} ± {metrics['std_neighbor_similarity']:.4f}")
        
        return metrics
    
    def evaluate_semantic_coherence(self, word: str, neighbors: List[Tuple[str, float]], 
                                    semantic_categories: Dict[str, List[str]]) -> Dict:
        """
        Оценивает семантическую согласованность соседей
        
        Args:
            word: исходное слово
            neighbors: список соседей (слово, сходство)
            semantic_categories: словарь {category: [words]} для категоризации
        
        Returns:
            словарь с метриками согласованности
        """
        neighbor_words = [w for w, _ in neighbors]
        
        # Определяем категорию исходного слова
        word_category = None
        for category, words in semantic_categories.items():
            if word in words:
                word_category = category
                break
        
        # Подсчитываем соседей по категориям
        category_counts = defaultdict(int)
        for neighbor_word in neighbor_words:
            for category, words in semantic_categories.items():
                if neighbor_word in words:
                    category_counts[category] += 1
                    break
        
        # Вычисляем метрики
        total_neighbors = len(neighbor_words)
        same_category_count = category_counts.get(word_category, 0) if word_category else 0
        
        coherence_score = same_category_count / total_neighbors if total_neighbors > 0 else 0.0
        
        return {
            'word': word,
            'word_category': word_category,
            'coherence_score': coherence_score,
            'same_category_count': same_category_count,
            'total_neighbors': total_neighbors,
            'category_distribution': dict(category_counts)
        }
    
    def detect_semantic_syntactic_mixing(self, test_words: List[str], topn: int = 10) -> Dict:
        """
        Выявляет случаи семантического и синтаксического смешения в соседях
        
        Args:
            test_words: список слов для анализа
            topn: количество соседей
        
        Returns:
            словарь с результатами анализа
        """
        logging.info("Выявление семантического и синтаксического смешения...")
        
        mixing_cases = []
        
        for word in test_words:
            if not self.word_exists(word):
                continue
            
            neighbors = self.get_nearest_neighbors(word, topn=topn)
            if not neighbors:
                continue
            
            neighbor_words = [w for w, _ in neighbors]
            
            # Простая эвристика: проверяем, есть ли соседи с разными окончаниями
            # (синтаксическое смешение) или из разных семантических областей
            # (семантическое смешение)
            
            # Здесь можно добавить более сложную логику анализа
            # Для примера просто собираем информацию
            
            mixing_cases.append({
                'word': word,
                'neighbors': neighbor_words,
                'neighbor_count': len(neighbor_words)
            })
        
        return {
            'total_words_analyzed': len(mixing_cases),
            'mixing_cases': mixing_cases
        }


class SemanticAnalysisRunner:
    """Класс для запуска полного семантического анализа"""
    
    def __init__(self, model, model_type: str, output_dir: str = "embeddings_output/semantic_analysis"):
        """
        Args:
            model: обученная модель
            model_type: тип модели
            output_dir: директория для сохранения результатов
        """
        self.analyzer = SemanticAnalyzer(model, model_type)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.results = {}
    
    def run_full_analysis(self) -> Dict:
        """Запускает полный семантический анализ"""
        logging.info("="*80)
        logging.info("ПОЛНЫЙ СЕМАНТИЧЕСКИЙ АНАЛИЗ")
        logging.info("="*80)
        
        # 6.1. Косинусное расстояние и семантическое сходство
        logging.info("\n" + "-"*80)
        logging.info("6.1. Косинусное расстояние и семантическое сходство")
        logging.info("-"*80)
        
        distance_metrics = self.analyzer.analyze_distance_distribution(sample_size=1000)
        self.results['distance_distribution'] = distance_metrics
        
        # Тестовые слова для матрицы сходства
        test_words = ['россия', 'москва', 'президент', 'экономика', 'война', 'мир', 
                      'учитель', 'школа', 'врач', 'больница', 'книга', 'читать']
        similarity_matrix, valid_words = self.analyzer.build_similarity_matrix(test_words)
        self.results['similarity_matrix'] = {
            'matrix': similarity_matrix.tolist() if similarity_matrix.size > 0 else [],
            'words': valid_words
        }
        
        # Визуализация матрицы
        if similarity_matrix.size > 0:
            matrix_path = self.output_dir / "similarity_matrix.png"
            self.analyzer.visualize_similarity_matrix(similarity_matrix, valid_words, 
                                                     output_path=str(matrix_path))
        
        # Оценка пар слов
        word_pairs = [
            ('врач', 'доктор', 'synonym', 0.95),
            ('автомобиль', 'машина', 'synonym', 0.90),
            ('война', 'мир', 'antonym', 0.10),
            ('хороший', 'плохой', 'antonym', 0.15),
            ('врач', 'больница', 'related', 0.65),
            ('учитель', 'школа', 'related', 0.60),
            ('врач', 'автомобиль', 'unrelated', 0.10),
            ('книга', 'камень', 'unrelated', 0.05),
        ]
        pair_metrics = self.analyzer.evaluate_word_pairs(word_pairs)
        self.results['word_pairs'] = pair_metrics
        
        # 6.2. Векторная арифметика и word analogies
        logging.info("\n" + "-"*80)
        logging.info("6.2. Векторная арифметика и word analogies")
        logging.info("-"*80)
        
        analogy_sets = {
            'semantic_capitals': [
                ('москва', 'россия', 'париж', 'франция'),
                ('москва', 'россия', 'берлин', 'германия'),
                ('москва', 'россия', 'лондон', 'англия'),
            ],
            'gender': [
                ('король', 'королева', 'мужчина', 'женщина'),
                ('отец', 'мать', 'сын', 'дочь'),
            ],
            'syntactic_comparison': [
                ('большой', 'больше', 'маленький', 'меньше'),
                ('быстрый', 'быстрее', 'медленный', 'медленнее'),
            ],
            'morphological': [
                ('делать', 'сделал', 'писать', 'написал'),
                ('читать', 'прочитал', 'писать', 'написал'),
            ],
        }
        analogy_metrics = self.analyzer.evaluate_analogies(analogy_sets)
        self.results['analogies'] = analogy_metrics
        
        # 6.3. Анализ семантических осей
        logging.info("\n" + "-"*80)
        logging.info("6.3. Анализ семантических осей")
        logging.info("-"*80)
        
        # Гендерная ось
        gender_bias = self.analyzer.analyze_bias(
            'gender',
            positive_words=['мужчина', 'отец', 'сын', 'брат', 'король'],
            negative_words=['женщина', 'мать', 'дочь', 'сестра', 'королева'],
            test_words=['врач', 'учитель', 'инженер', 'повар', 'водитель', 'пилот']
        )
        self.results['gender_bias'] = gender_bias
        
        # Профессиональная ось
        profession_bias = self.analyzer.analyze_bias(
            'profession',
            positive_words=['врач', 'учитель', 'инженер'],
            negative_words=['безработный', 'нищий', 'бомж'],
            test_words=['президент', 'министр', 'депутат', 'бизнесмен', 'предприниматель']
        )
        self.results['profession_bias'] = profession_bias
        
        # Оценочная ось
        evaluation_bias = self.analyzer.analyze_bias(
            'evaluation',
            positive_words=['хороший', 'отличный', 'прекрасный', 'замечательный'],
            negative_words=['плохой', 'ужасный', 'отвратительный', 'скверный'],
            test_words=['новый', 'старый', 'большой', 'маленький', 'быстрый', 'медленный']
        )
        self.results['evaluation_bias'] = evaluation_bias
        
        # Визуализация осей
        if gender_bias and gender_bias.get('total_words', 0) > 0:
            gender_viz_path = self.output_dir / "gender_axis_projection.png"
            try:
                self.analyzer.visualize_axis_projection(
                    'gender',
                    positive_words=['мужчина', 'отец', 'сын', 'брат', 'король'],
                    negative_words=['женщина', 'мать', 'дочь', 'сестра', 'королева'],
                    test_words=['врач', 'учитель', 'инженер', 'повар', 'водитель', 'пилот'],
                    output_path=str(gender_viz_path)
                )
            except Exception as e:
                logging.warning(f"Не удалось создать визуализацию гендерной оси: {e}")
        
        # 6.4. Качественный анализ ближайших соседей
        logging.info("\n" + "-"*80)
        logging.info("6.4. Качественный анализ ближайших соседей")
        logging.info("-"*80)
        
        test_words_neighbors = ['россия', 'президент', 'экономика', 'война', 'учитель', 'врач']
        neighbors_quality = self.analyzer.analyze_neighbors_quality(test_words_neighbors, topn=10)
        self.results['neighbors_quality'] = neighbors_quality
        
        mixing_analysis = self.analyzer.detect_semantic_syntactic_mixing(test_words_neighbors, topn=10)
        self.results['mixing_analysis'] = mixing_analysis
        
        logging.info("\n" + "="*80)
        logging.info("АНАЛИЗ ЗАВЕРШЕН")
        logging.info("="*80)
        
        return self.results
    
    def save_results(self, filename: str = "semantic_analysis_results.json"):
        """Сохраняет результаты в JSON"""
        import json
        
        # Конвертируем numpy типы
        def convert_numpy(obj):
            if isinstance(obj, np.integer):
                return int(obj)
            elif isinstance(obj, np.floating):
                return float(obj)
            elif isinstance(obj, np.ndarray):
                return obj.tolist()
            elif isinstance(obj, dict):
                return {k: convert_numpy(v) for k, v in obj.items()}
            elif isinstance(obj, list):
                return [convert_numpy(item) for item in obj]
            return obj
        
        results_serializable = convert_numpy(self.results)
        
        output_path = self.output_dir / filename
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(results_serializable, f, ensure_ascii=False, indent=2)
        
        logging.info(f"Результаты сохранены: {output_path}")
    
    def generate_report(self, filename: str = "semantic_analysis_report.txt"):
        """Генерирует текстовый отчет"""
        output_path = self.output_dir / filename
        
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write("="*80 + "\n")
            f.write("ОТЧЕТ О СЕМАНТИЧЕСКОМ АНАЛИЗЕ\n")
            f.write("="*80 + "\n\n")
            
            # 6.1
            f.write("6.1. КОСИНУСНОЕ РАССТОЯНИЕ И СЕМАНТИЧЕСКОЕ СХОДСТВО\n")
            f.write("-"*80 + "\n")
            if 'distance_distribution' in self.results:
                dist = self.results['distance_distribution']
                f.write(f"Среднее сходство: {dist.get('mean_similarity', 0):.4f} ± {dist.get('std_similarity', 0):.4f}\n")
                f.write(f"Среднее расстояние: {dist.get('mean_distance', 0):.4f} ± {dist.get('std_distance', 0):.4f}\n\n")
            
            if 'word_pairs' in self.results:
                f.write("Оценка пар слов по категориям:\n")
                for category, metrics in self.results['word_pairs'].get('by_category', {}).items():
                    f.write(f"  {category}: среднее сходство = {metrics.get('mean_similarity', 0):.4f} (n={metrics.get('count', 0)})\n")
            f.write("\n")
            
            # 6.2
            f.write("6.2. ВЕКТОРНАЯ АРИФМЕТИКА И WORD ANALOGIES\n")
            f.write("-"*80 + "\n")
            if 'analogies' in self.results:
                f.write(f"Общая точность аналогий: {self.results['analogies'].get('overall_accuracy', 0):.4f}\n\n")
                f.write("По категориям:\n")
                for category, metrics in self.results['analogies'].get('by_category', {}).items():
                    f.write(f"  {category}: точность = {metrics.get('accuracy', 0):.4f}, покрытие = {metrics.get('coverage', 0):.4f}\n")
            f.write("\n")
            
            # 6.3
            f.write("6.3. АНАЛИЗ СЕМАНТИЧЕСКИХ ОСЕЙ\n")
            f.write("-"*80 + "\n")
            for bias_name in ['gender_bias', 'profession_bias', 'evaluation_bias']:
                if bias_name in self.results and self.results[bias_name]:
                    bias = self.results[bias_name]
                    f.write(f"{bias.get('axis_name', bias_name)}:\n")
                    f.write(f"  Средняя проекция: {bias.get('mean_projection', 0):.4f} ± {bias.get('std_projection', 0):.4f}\n")
                    f.write(f"  Смещение: {bias.get('bias_score', 0):.4f}\n")
                    f.write(f"  Положительных: {bias.get('positive_count', 0)}, Отрицательных: {bias.get('negative_count', 0)}\n\n")
            
            # 6.4
            f.write("6.4. КАЧЕСТВЕННЫЙ АНАЛИЗ БЛИЖАЙШИХ СОСЕДЕЙ\n")
            f.write("-"*80 + "\n")
            if 'neighbors_quality' in self.results:
                nq = self.results['neighbors_quality']
                f.write(f"Среднее сходство с соседями: {nq.get('mean_neighbor_similarity', 0):.4f} ± {nq.get('std_neighbor_similarity', 0):.4f}\n")
                f.write(f"Покрытие: {nq.get('coverage', 0):.4f} ({nq.get('words_with_neighbors', 0)}/{nq.get('total_words', 0)})\n\n")
                
                if 'detailed_results' in nq:
                    f.write("Детальные результаты:\n")
                    for item in nq['detailed_results']:
                        f.write(f"  {item['word']}: среднее сходство = {item['mean_similarity']:.4f}\n")
                        f.write(f"    Соседи: {', '.join([w for w, _ in item['neighbors'][:5]])}\n")
        
        logging.info(f"Отчет сохранен: {output_path}")


if __name__ == "__main__":
    # Пример использования
    logging.info("Пример семантического анализа...")
    
    # Здесь нужно загрузить модель
    # model = Word2Vec.load("embeddings_output/models/Word2Vec_Skip-gram_dim100_win5.model")
    # runner = SemanticAnalysisRunner(model, 'Word2Vec')
    # results = runner.run_full_analysis()
    # runner.save_results()
    # runner.generate_report()
    
    logging.info("Для запуска анализа загрузите модель и используйте SemanticAnalysisRunner")

