"""
Модуль для оценки качества моделей эмбеддингов:
- Word-level метрики: word analogy, семантическое сходство, покрытие словаря
- Document-level метрики: кластеризация, классификация
"""

import logging
import numpy as np
from typing import List, Dict, Tuple, Optional, Union
from collections import Counter
import time

# Gensim
from gensim.models import Word2Vec, FastText, Doc2Vec, KeyedVectors

# Scikit-learn
from sklearn.metrics import adjusted_rand_score, accuracy_score, f1_score, silhouette_score
from sklearn.linear_model import LogisticRegression
from sklearn.cluster import KMeans
from sklearn.model_selection import train_test_split
from scipy.stats import spearmanr
from scipy.spatial.distance import cosine

# GloVe
try:
    from glove import Glove
    GLOVE_AVAILABLE = True
except ImportError:
    GLOVE_AVAILABLE = False

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')


class WordEmbeddingsEvaluator:
    """Класс для оценки word-level эмбеддингов"""
    
    def __init__(self, model, model_type: str = 'Word2Vec'):
        """
        Args:
            model: обученная модель
            model_type: тип модели ('Word2Vec', 'FastText', 'GloVe')
        """
        self.model = model
        self.model_type = model_type
        
        # Получаем векторы слов в зависимости от типа модели
        if model_type in ['Word2Vec', 'FastText']:
            self.wv = model.wv
        elif model_type == 'GloVe' and GLOVE_AVAILABLE:
            self.wv = None  # GloVe использует другой интерфейс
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
    
    def get_vocab_size(self) -> int:
        """Возвращает размер словаря"""
        if self.model_type in ['Word2Vec', 'FastText']:
            return len(self.wv)
        elif self.model_type == 'GloVe' and GLOVE_AVAILABLE:
            return len(self.model.dictionary)
        return 0
    
    def evaluate_word_analogy(self, analogy_pairs: List[Tuple[str, str, str, str]]) -> Dict:
        """
        Оценка на задаче word analogy (a:b = c:d)
        
        Args:
            analogy_pairs: список кортежей (a, b, c, d) где a:b должно быть как c:d
        
        Returns:
            словарь с метриками
        """
        logging.info("Оценка word analogy...")
        
        correct = 0
        total = 0
        found = 0
        
        for a, b, c, expected_d in analogy_pairs:
            if not all([self.word_exists(w) for w in [a, b, c, expected_d]]):
                continue
            
            found += 1
            total += 1
            
            try:
                if self.model_type in ['Word2Vec', 'FastText']:
                    # Используем встроенный метод gensim
                    results = self.wv.most_similar(positive=[b, c], negative=[a], topn=5)
                    predicted_words = [word for word, _ in results]
                    
                    if expected_d in predicted_words:
                        correct += 1
                
                elif self.model_type == 'GloVe' and GLOVE_AVAILABLE:
                    # Вручную вычисляем для GloVe
                    vec_a = self.get_vector(a)
                    vec_b = self.get_vector(b)
                    vec_c = self.get_vector(c)
                    vec_d = self.get_vector(expected_d)
                    
                    if vec_a is not None and vec_b is not None and vec_c is not None:
                        target_vec = vec_b - vec_a + vec_c
                        
                        # Находим ближайшие слова
                        similarities = []
                        for word, idx in self.model.dictionary.items():
                            if word in [a, b, c]:
                                continue
                            word_vec = self.model.word_vectors[idx]
                            sim = 1 - cosine(target_vec, word_vec)
                            similarities.append((word, sim))
                        
                        # Сортируем по убыванию сходства
                        similarities.sort(key=lambda x: x[1], reverse=True)
                        predicted_words = [word for word, _ in similarities[:5]]
                        
                        if expected_d in predicted_words:
                            correct += 1
            
            except Exception as e:
                logging.debug(f"Ошибка при обработке аналогии: {e}")
                continue
        
        accuracy = correct / total if total > 0 else 0
        coverage = found / len(analogy_pairs) if len(analogy_pairs) > 0 else 0
        
        metrics = {
            'analogy_accuracy': accuracy,
            'analogy_coverage': coverage,
            'analogy_correct': correct,
            'analogy_total': total,
            'analogy_found': found
        }
        
        logging.info(f"Word Analogy - Accuracy: {accuracy:.4f}, Coverage: {coverage:.4f}")
        return metrics
    
    def evaluate_similarity(self, word_pairs: List[Tuple[str, str, float]]) -> Dict:
        """
        Оценка корреляции с человеческими оценками сходства
        
        Args:
            word_pairs: список кортежей (word1, word2, human_score)
        
        Returns:
            словарь с метриками
        """
        logging.info("Оценка semantic similarity...")
        
        model_scores = []
        human_scores = []
        found = 0
        
        for word1, word2, human_score in word_pairs:
            if not (self.word_exists(word1) and self.word_exists(word2)):
                continue
            
            found += 1
            
            try:
                vec1 = self.get_vector(word1)
                vec2 = self.get_vector(word2)
                
                if vec1 is not None and vec2 is not None:
                    # Косинусное сходство
                    similarity = 1 - cosine(vec1, vec2)
                    model_scores.append(similarity)
                    human_scores.append(human_score)
            
            except Exception as e:
                logging.debug(f"Ошибка при вычислении сходства: {e}")
                continue
        
        correlation = 0
        if len(model_scores) > 1:
            correlation, _ = spearmanr(human_scores, model_scores)
        
        coverage = found / len(word_pairs) if len(word_pairs) > 0 else 0
        
        metrics = {
            'similarity_correlation': correlation,
            'similarity_coverage': coverage,
            'similarity_pairs_found': found,
            'similarity_pairs_total': len(word_pairs)
        }
        
        logging.info(f"Semantic Similarity - Correlation: {correlation:.4f}, Coverage: {coverage:.4f}")
        return metrics
    
    def evaluate_vocabulary_coverage(self, test_words: List[str]) -> Dict:
        """
        Оценка покрытия словаря (доля OOV слов)
        
        Args:
            test_words: список слов для проверки
        
        Returns:
            словарь с метриками
        """
        logging.info("Оценка vocabulary coverage...")
        
        in_vocab = sum(1 for word in test_words if self.word_exists(word))
        oov = len(test_words) - in_vocab
        
        coverage = in_vocab / len(test_words) if len(test_words) > 0 else 0
        oov_rate = oov / len(test_words) if len(test_words) > 0 else 0
        
        metrics = {
            'vocab_coverage': coverage,
            'oov_rate': oov_rate,
            'in_vocab_words': in_vocab,
            'oov_words': oov,
            'total_test_words': len(test_words),
            'model_vocab_size': self.get_vocab_size()
        }
        
        logging.info(f"Vocabulary Coverage: {coverage:.4f}, OOV Rate: {oov_rate:.4f}")
        return metrics
    
    def evaluate_morphological_robustness(self, word_groups: List[List[str]]) -> Dict:
        """
        Оценка морфологической устойчивости (особенно для FastText)
        Проверяет, насколько близки векторы слов с одним корнем
        
        Args:
            word_groups: список групп морфологически связанных слов
        
        Returns:
            словарь с метриками
        """
        logging.info("Оценка morphological robustness...")
        
        avg_similarities = []
        groups_processed = 0
        
        for group in word_groups:
            # Получаем векторы для всех слов в группе
            vectors = []
            for word in group:
                vec = self.get_vector(word)
                if vec is not None:
                    vectors.append(vec)
            
            if len(vectors) < 2:
                continue
            
            groups_processed += 1
            
            # Вычисляем среднее попарное сходство
            similarities = []
            for i in range(len(vectors)):
                for j in range(i + 1, len(vectors)):
                    sim = 1 - cosine(vectors[i], vectors[j])
                    similarities.append(sim)
            
            if similarities:
                avg_similarities.append(np.mean(similarities))
        
        avg_morphological_similarity = np.mean(avg_similarities) if avg_similarities else 0
        
        metrics = {
            'morphological_similarity': avg_morphological_similarity,
            'morphological_groups_processed': groups_processed,
            'morphological_groups_total': len(word_groups)
        }
        
        logging.info(f"Morphological Robustness: {avg_morphological_similarity:.4f}")
        return metrics


class DocumentEmbeddingsEvaluator:
    """Класс для оценки document-level эмбеддингов"""
    
    def __init__(self, model, model_type: str = 'Doc2Vec'):
        """
        Args:
            model: обученная модель Doc2Vec
            model_type: тип модели ('Doc2Vec')
        """
        self.model = model
        self.model_type = model_type
        
        if model_type != 'Doc2Vec':
            raise ValueError(f"Этот evaluator работает только с Doc2Vec, получен: {model_type}")
    
    def evaluate_clustering(self, labels: List[str], n_clusters: Optional[int] = None) -> Dict:
        """
        Оценка качества кластеризации документов
        
        Args:
            labels: истинные метки документов (категории)
            n_clusters: количество кластеров (если None, берется из уникальных меток)
        
        Returns:
            словарь с метриками
        """
        logging.info("Оценка clustering quality...")
        start_time = time.time()
        
        # Получаем векторы документов
        doc_vectors = []
        valid_labels = []
        
        for idx in range(len(self.model.dv)):
            try:
                vec = self.model.dv[idx]
                doc_vectors.append(vec)
                valid_labels.append(labels[idx])
            except (KeyError, IndexError):
                continue
        
        if len(doc_vectors) < 2:
            logging.warning("Недостаточно векторов для кластеризации")
            return {}
        
        doc_vectors = np.array(doc_vectors)
        
        # Определяем количество кластеров
        if n_clusters is None:
            n_clusters = len(set(valid_labels))
        
        # Проверяем, что есть минимум 2 кластера
        if n_clusters < 2:
            logging.warning(f"Недостаточно уникальных категорий для кластеризации: {n_clusters}. Требуется минимум 2.")
            return {
                'clustering_ari': 0.0,
                'clustering_silhouette': 0.0,
                'clustering_n_clusters': n_clusters,
                'clustering_n_documents': len(doc_vectors),
                'clustering_time': time.time() - start_time
            }
        
        # Выполняем кластеризацию
        kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        predicted_clusters = kmeans.fit_predict(doc_vectors)
        
        # Вычисляем метрики
        # Adjusted Rand Index (сравнение с истинными метками)
        true_label_ids = [hash(label) % 1000 for label in valid_labels]  # Преобразуем метки в числа
        ari = adjusted_rand_score(true_label_ids, predicted_clusters)
        
        # Silhouette Score (качество кластеризации)
        silhouette = silhouette_score(doc_vectors, predicted_clusters)
        
        clustering_time = time.time() - start_time
        
        metrics = {
            'clustering_ari': ari,
            'clustering_silhouette': silhouette,
            'clustering_n_clusters': n_clusters,
            'clustering_n_documents': len(doc_vectors),
            'clustering_time': clustering_time
        }
        
        logging.info(f"Clustering - ARI: {ari:.4f}, Silhouette: {silhouette:.4f}")
        return metrics
    
    def evaluate_classification(self, labels: List[str], test_size: float = 0.2) -> Dict:
        """
        Оценка качества классификации документов
        Обучает логистическую регрессию на векторах документов
        
        Args:
            labels: метки документов (категории)
            test_size: размер тестовой выборки
        
        Returns:
            словарь с метриками
        """
        logging.info("Оценка classification quality...")
        start_time = time.time()
        
        # Получаем векторы документов
        doc_vectors = []
        valid_labels = []
        
        for idx in range(len(self.model.dv)):
            try:
                vec = self.model.dv[idx]
                doc_vectors.append(vec)
                valid_labels.append(labels[idx])
            except (KeyError, IndexError):
                continue
        
        if len(doc_vectors) < 10:
            logging.warning("Недостаточно векторов для классификации")
            return {}
        
        doc_vectors = np.array(doc_vectors)
        
        # Проверяем количество уникальных категорий
        unique_labels = set(valid_labels)
        n_classes = len(unique_labels)
        
        if n_classes < 2:
            logging.warning(f"Недостаточно уникальных категорий для классификации: {n_classes}. Требуется минимум 2.")
            return {
                'classification_accuracy': 0.0,
                'classification_f1_macro': 0.0,
                'classification_f1_micro': 0.0,
                'classification_n_train': 0,
                'classification_n_test': 0,
                'classification_n_classes': n_classes,
                'classification_time': time.time() - start_time
            }
        
        # Проверяем, можно ли использовать stratify (нужно минимум 2 образца в каждом классе)
        label_counts = Counter(valid_labels)
        can_stratify = all(count >= 2 for count in label_counts.values())
        
        # Разбиваем на train/test
        if can_stratify:
            X_train, X_test, y_train, y_test = train_test_split(
                doc_vectors, valid_labels, test_size=test_size, random_state=42, stratify=valid_labels
            )
        else:
            logging.warning("Недостаточно образцов в каждом классе для stratify, используем обычное разбиение")
            X_train, X_test, y_train, y_test = train_test_split(
                doc_vectors, valid_labels, test_size=test_size, random_state=42
            )
        
        # Обучаем логистическую регрессию
        clf = LogisticRegression(max_iter=1000, random_state=42)
        clf.fit(X_train, y_train)
        
        # Предсказываем
        y_pred = clf.predict(X_test)
        
        # Вычисляем метрики
        accuracy = accuracy_score(y_test, y_pred)
        f1_macro = f1_score(y_test, y_pred, average='macro')
        f1_micro = f1_score(y_test, y_pred, average='micro')
        
        classification_time = time.time() - start_time
        
        metrics = {
            'classification_accuracy': accuracy,
            'classification_f1_macro': f1_macro,
            'classification_f1_micro': f1_micro,
            'classification_n_train': len(X_train),
            'classification_n_test': len(X_test),
            'classification_n_classes': len(set(valid_labels)),
            'classification_time': classification_time
        }
        
        logging.info(f"Classification - Accuracy: {accuracy:.4f}, F1-Macro: {f1_macro:.4f}")
        return metrics
    
    def evaluate_document_similarity(self, doc_pairs: List[Tuple[int, int, float]]) -> Dict:
        """
        Оценка корреляции с человеческими оценками сходства документов
        
        Args:
            doc_pairs: список кортежей (doc_id1, doc_id2, human_score)
        
        Returns:
            словарь с метриками
        """
        logging.info("Оценка document similarity...")
        
        model_scores = []
        human_scores = []
        found = 0
        
        for doc_id1, doc_id2, human_score in doc_pairs:
            try:
                vec1 = self.model.dv[doc_id1]
                vec2 = self.model.dv[doc_id2]
                
                # Косинусное сходство
                similarity = 1 - cosine(vec1, vec2)
                model_scores.append(similarity)
                human_scores.append(human_score)
                found += 1
            
            except (KeyError, IndexError):
                continue
        
        correlation = 0
        if len(model_scores) > 1:
            correlation, _ = spearmanr(human_scores, model_scores)
        
        metrics = {
            'doc_similarity_correlation': correlation,
            'doc_similarity_pairs_found': found,
            'doc_similarity_pairs_total': len(doc_pairs)
        }
        
        logging.info(f"Document Similarity - Correlation: {correlation:.4f}")
        return metrics


class TestDataGenerator:
    """Класс для генерации тестовых данных для оценки"""
    
    @staticmethod
    def generate_russian_analogies() -> List[Tuple[str, str, str, str]]:
        """Генерирует русские аналогии для тестирования"""
        analogies = [
            # Семантические аналогии (столицы)
            ('москва', 'россия', 'париж', 'франция'),
            ('москва', 'россия', 'берлин', 'германия'),
            ('москва', 'россия', 'лондон', 'англия'),
            
            # Гендерные аналогии
            ('король', 'королева', 'мужчина', 'женщина'),
            ('отец', 'мать', 'сын', 'дочь'),
            ('брат', 'сестра', 'мужчина', 'женщина'),
            
            # Синтаксические аналогии (множественное число)
            ('книга', 'книги', 'дом', 'дома'),
            ('стол', 'столы', 'стул', 'стулья'),
            
            # Степени сравнения
            ('большой', 'больше', 'маленький', 'меньше'),
            ('быстрый', 'быстрее', 'медленный', 'медленнее'),
            
            # Профессии
            ('учитель', 'школа', 'врач', 'больница'),
            ('повар', 'кухня', 'учитель', 'школа'),
        ]
        
        return analogies
    
    @staticmethod
    def generate_similarity_pairs() -> List[Tuple[str, str, float]]:
        """Генерирует пары слов с оценками сходства"""
        pairs = [
            # Высокое сходство (0.8-1.0)
            ('врач', 'доктор', 0.95),
            ('автомобиль', 'машина', 0.90),
            ('учитель', 'преподаватель', 0.85),
            ('большой', 'огромный', 0.80),
            
            # Среднее сходство (0.4-0.7)
            ('врач', 'больница', 0.65),
            ('учитель', 'школа', 0.60),
            ('книга', 'библиотека', 0.55),
            ('компьютер', 'технология', 0.50),
            
            # Низкое сходство (0.0-0.3)
            ('врач', 'автомобиль', 0.10),
            ('учитель', 'океан', 0.05),
            ('книга', 'камень', 0.05),
            ('быстрый', 'стол', 0.00),
        ]
        
        return pairs
    
    @staticmethod
    def generate_morphological_groups() -> List[List[str]]:
        """Генерирует группы морфологически связанных слов"""
        groups = [
            ['работа', 'работать', 'работник', 'работающий'],
            ['учить', 'учитель', 'ученик', 'учеба'],
            ['писать', 'писатель', 'письмо', 'написанный'],
            ['строить', 'строитель', 'строительство', 'постройка'],
            ['читать', 'читатель', 'чтение', 'прочитанный'],
            ['любить', 'любовь', 'любимый', 'влюбленный'],
            ['думать', 'дума', 'думающий', 'мыслитель'],
            ['играть', 'игра', 'игрок', 'играющий'],
        ]
        
        return groups


if __name__ == "__main__":
    # Пример использования
    logging.info("Тестирование evaluator...")
    
    # Генерируем тестовые данные
    test_gen = TestDataGenerator()
    analogies = test_gen.generate_russian_analogies()
    similarity_pairs = test_gen.generate_similarity_pairs()
    morphological_groups = test_gen.generate_morphological_groups()
    
    print(f"Сгенерировано {len(analogies)} аналогий")
    print(f"Сгенерировано {len(similarity_pairs)} пар для similarity")
    print(f"Сгенерировано {len(morphological_groups)} морфологических групп")

