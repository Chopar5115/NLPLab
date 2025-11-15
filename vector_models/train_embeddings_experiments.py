"""
Главный скрипт для обучения и оценки всех моделей эмбеддингов
"""

import json
import logging
import pandas as pd
import time
import sys
import numpy as np
from pathlib import Path
from typing import List, Dict, Set, Any
import traceback

# Добавляем родительскую директорию в путь для импортов
sys.path.insert(0, str(Path(__file__).parent.parent))

from vector_models.embedding_models import (
    CorpusLoader, Word2VecTrainer, FastTextTrainer, 
    Doc2VecTrainer, GloVeTrainer, ModelSaver, GLOVE_AVAILABLE
)
from vector_models.embedding_evaluation import (
    WordEmbeddingsEvaluator, DocumentEmbeddingsEvaluator, TestDataGenerator
)

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')


def convert_numpy_types(obj: Any) -> Any:
    """Конвертирует numpy типы в стандартные Python типы для JSON сериализации"""
    if isinstance(obj, np.integer):
        return int(obj)
    elif isinstance(obj, np.floating):
        return float(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, dict):
        return {key: convert_numpy_types(value) for key, value in obj.items()}
    elif isinstance(obj, list):
        return [convert_numpy_types(item) for item in obj]
    elif isinstance(obj, tuple):
        return tuple(convert_numpy_types(item) for item in obj)
    return obj


class EmbeddingsExperiment:
    """Класс для управления экспериментами с эмбеддингами"""
    
    def __init__(self, corpus_path: str, output_dir: str = "embeddings_output"):
        self.corpus_path = corpus_path
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        
        self.models_dir = self.output_dir / "models"
        self.models_dir.mkdir(exist_ok=True)
        
        self.results_dir = self.output_dir / "results"
        self.results_dir.mkdir(exist_ok=True)
        
        # Хранилище результатов
        self.all_metrics = []
        
        # Загружаем существующие метрики
        self.existing_models = self.load_existing_metrics()
    
    def load_corpus(self, max_docs: int = None):
        """Загружает корпус"""
        logging.info(f"Загрузка корпуса из {self.corpus_path}")
        loader = CorpusLoader()
        self.documents = loader.load_corpus(self.corpus_path, max_docs=max_docs)
        
        # Подготовка данных
        self.sentences = loader.prepare_sentences(self.documents)
        self.tagged_docs = loader.prepare_tagged_documents(self.documents)
        
        # Извлекаем категории для document embeddings
        self.categories = [doc.get('category', 'Unknown') for doc in self.documents]
        
        logging.info(f"Загружено документов: {len(self.documents)}")
        logging.info(f"Подготовлено предложений: {len(self.sentences)}")
        
        # Статистика по корпусу
        all_words = [word for sent in self.sentences for word in sent]
        unique_words = len(set(all_words))
        logging.info(f"Всего слов: {len(all_words)}, уникальных: {unique_words}")
    
    def load_existing_metrics(self) -> Set[str]:
        """Загружает список уже обученных моделей из существующих метрик"""
        existing_models = set()
        json_path = self.results_dir / "embeddings_metrics.json"
        
        if json_path.exists():
            try:
                with open(json_path, 'r', encoding='utf-8') as f:
                    existing_data = json.load(f)
                    if isinstance(existing_data, list):
                        for item in existing_data:
                            if isinstance(item, dict) and 'model_name' in item:
                                existing_models.add(item['model_name'])
                        logging.info(f"Загружено {len(existing_models)} уже обученных моделей")
                    elif isinstance(existing_data, dict):
                        # Если это словарь, пытаемся извлечь модели
                        if 'model_name' in existing_data:
                            existing_models.add(existing_data['model_name'])
            except (json.JSONDecodeError, Exception) as e:
                logging.warning(f"Не удалось загрузить существующие метрики: {e}. Будет создан новый файл.")
                # Если файл поврежден, загружаем из CSV если он есть
                csv_path = self.results_dir / "embeddings_metrics.csv"
                if csv_path.exists():
                    try:
                        df = pd.read_csv(csv_path)
                        if 'model_name' in df.columns:
                            existing_models = set(df['model_name'].tolist())
                            logging.info(f"Загружено {len(existing_models)} моделей из CSV")
                    except Exception as e2:
                        logging.warning(f"Не удалось загрузить из CSV: {e2}")
        
        return existing_models
    
    def is_model_trained(self, model_name: str) -> bool:
        """Проверяет, обучена ли модель"""
        return model_name in self.existing_models
    
    def run_word2vec_experiments(self, 
                                 vector_sizes: List[int] = [100, 200, 300],
                                 windows: List[int] = [5, 8, 10],
                                 min_count: int = 5):
        """Запускает эксперименты с Word2Vec"""
        logging.info("\n" + "="*80)
        logging.info("ЭКСПЕРИМЕНТЫ С WORD2VEC")
        logging.info("="*80)
        
        trainer = Word2VecTrainer()
        
        for vector_size in vector_sizes:
            for window in windows:
                for sg in [0, 1]:  # CBOW и Skip-gram
                    # Генерируем имя модели для проверки
                    arch_name = 'Skip-gram' if sg == 1 else 'CBOW'
                    model_name = f"Word2Vec_{arch_name}_dim{vector_size}_win{window}"
                    
                    # Проверяем, не обучена ли уже модель
                    if self.is_model_trained(model_name):
                        logging.info(f"Пропускаем {model_name} - модель уже обучена")
                        continue
                    
                    try:
                        # Обучение
                        model, train_metrics = trainer.train(
                            sentences=self.sentences,
                            vector_size=vector_size,
                            window=window,
                            min_count=min_count,
                            sg=sg,
                            epochs=5
                        )
                        
                        # Оценка
                        eval_metrics = self.evaluate_word_embeddings(model, 'Word2Vec')
                        
                        # Объединяем метрики и конвертируем numpy типы
                        combined_metrics = {**train_metrics, **eval_metrics}
                        combined_metrics = convert_numpy_types(combined_metrics)
                        self.all_metrics.append(combined_metrics)
                        
                        # Сохраняем модель
                        ModelSaver.save_model(model, train_metrics['model_name'], str(self.models_dir))
                        
                        logging.info(f"Завершено: {train_metrics['model_name']}")
                    
                    except Exception as e:
                        logging.error(f"Ошибка при обучении Word2Vec: {e}")
                        logging.error(traceback.format_exc())
    
    def run_fasttext_experiments(self, 
                                 vector_sizes: List[int] = [100, 200, 300],
                                 windows: List[int] = [5, 8, 10],
                                 min_count: int = 5):
        """Запускает эксперименты с FastText"""
        logging.info("\n" + "="*80)
        logging.info("ЭКСПЕРИМЕНТЫ С FASTTEXT")
        logging.info("="*80)
        
        trainer = FastTextTrainer()
        
        for vector_size in vector_sizes:
            for window in windows:
                for sg in [0, 1]:  # CBOW и skipgram
                    # Генерируем имя модели для проверки
                    arch_name = 'skipgram' if sg == 1 else 'cbow'
                    model_name = f"FastText_{arch_name}_dim{vector_size}_win{window}"
                    
                    # Проверяем, не обучена ли уже модель
                    if self.is_model_trained(model_name):
                        logging.info(f"Пропускаем {model_name} - модель уже обучена")
                        continue
                    
                    try:
                        # Обучение
                        model, train_metrics = trainer.train(
                            sentences=self.sentences,
                            vector_size=vector_size,
                            window=window,
                            min_count=min_count,
                            sg=sg,
                            epochs=5
                        )
                        
                        # Оценка
                        eval_metrics = self.evaluate_word_embeddings(model, 'FastText')
                        
                        # Объединяем метрики и конвертируем numpy типы
                        combined_metrics = {**train_metrics, **eval_metrics}
                        combined_metrics = convert_numpy_types(combined_metrics)
                        self.all_metrics.append(combined_metrics)
                        
                        # Сохраняем модель
                        ModelSaver.save_model(model, train_metrics['model_name'], str(self.models_dir))
                        
                        logging.info(f"Завершено: {train_metrics['model_name']}")
                    
                    except Exception as e:
                        logging.error(f"Ошибка при обучении FastText: {e}")
                        logging.error(traceback.format_exc())
    
    def run_glove_experiments(self, 
                             vector_sizes: List[int] = [100, 200],  # Меньше конфигураций для GloVe
                             windows: List[int] = [5, 8],
                             min_count: int = 5):
        """Запускает эксперименты с GloVe"""
        if not GLOVE_AVAILABLE:
            logging.warning("GloVe не установлен, пропускаем эксперименты")
            return
        
        logging.info("\n" + "="*80)
        logging.info("ЭКСПЕРИМЕНТЫ С GLOVE")
        logging.info("="*80)
        
        trainer = GloVeTrainer()
        
        for vector_size in vector_sizes:
            for window in windows:
                # Генерируем имя модели для проверки
                model_name = f"GloVe_dim{vector_size}_win{window}"
                
                # Проверяем, не обучена ли уже модель
                if self.is_model_trained(model_name):
                    logging.info(f"Пропускаем {model_name} - модель уже обучена")
                    continue
                
                try:
                    # Обучение
                    model, train_metrics = trainer.train(
                        sentences=self.sentences,
                        vector_size=vector_size,
                        window=window,
                        min_count=min_count,
                        epochs=10
                    )
                    
                    # Оценка
                    eval_metrics = self.evaluate_word_embeddings(model, 'GloVe')
                    
                    # Объединяем метрики и конвертируем numpy типы
                    combined_metrics = {**train_metrics, **eval_metrics}
                    combined_metrics = convert_numpy_types(combined_metrics)
                    self.all_metrics.append(combined_metrics)
                    
                    # Сохраняем модель
                    ModelSaver.save_model(model, train_metrics['model_name'], str(self.models_dir))
                    
                    logging.info(f"Завершено: {train_metrics['model_name']}")
                
                except Exception as e:
                    logging.error(f"Ошибка при обучении GloVe: {e}")
                    logging.error(traceback.format_exc())
    
    def run_doc2vec_experiments(self, 
                                vector_sizes: List[int] = [100, 200, 300],
                                windows: List[int] = [5, 8, 10],
                                min_count: int = 5):
        """Запускает эксперименты с Doc2Vec"""
        logging.info("\n" + "="*80)
        logging.info("ЭКСПЕРИМЕНТЫ С DOC2VEC")
        logging.info("="*80)
        
        trainer = Doc2VecTrainer()
        
        for vector_size in vector_sizes:
            for window in windows:
                for dm in [0, 1]:  # PV-DBOW и PV-DM
                    # Генерируем имя модели для проверки
                    arch_name = 'PV-DM' if dm == 1 else 'PV-DBOW'
                    model_name = f"Doc2Vec_{arch_name}_dim{vector_size}_win{window}"
                    
                    # Проверяем, не обучена ли уже модель
                    if self.is_model_trained(model_name):
                        logging.info(f"Пропускаем {model_name} - модель уже обучена")
                        continue
                    
                    try:
                        # Обучение
                        model, train_metrics = trainer.train(
                            tagged_documents=self.tagged_docs,
                            vector_size=vector_size,
                            window=window,
                            min_count=min_count,
                            dm=dm,
                            epochs=10
                        )
                        
                        # Оценка
                        eval_metrics = self.evaluate_document_embeddings(model)
                        
                        # Объединяем метрики и конвертируем numpy типы
                        combined_metrics = {**train_metrics, **eval_metrics}
                        combined_metrics = convert_numpy_types(combined_metrics)
                        self.all_metrics.append(combined_metrics)
                        
                        # Сохраняем модель
                        ModelSaver.save_model(model, train_metrics['model_name'], str(self.models_dir))
                        
                        logging.info(f"Завершено: {train_metrics['model_name']}")
                    
                    except Exception as e:
                        logging.error(f"Ошибка при обучении Doc2Vec: {e}")
                        logging.error(traceback.format_exc())
    
    def evaluate_word_embeddings(self, model, model_type: str) -> Dict:
        """Оценивает word-level эмбеддинги"""
        evaluator = WordEmbeddingsEvaluator(model, model_type)
        
        # Генерируем тестовые данные
        test_gen = TestDataGenerator()
        analogies = test_gen.generate_russian_analogies()
        similarity_pairs = test_gen.generate_similarity_pairs()
        morphological_groups = test_gen.generate_morphological_groups()
        
        # Создаем тестовый набор слов из корпуса
        all_words = [word for sent in self.sentences for word in sent]
        unique_words = list(set(all_words))
        test_words = unique_words[:1000] if len(unique_words) > 1000 else unique_words
        
        metrics = {}
        
        # Word Analogy
        try:
            analogy_metrics = evaluator.evaluate_word_analogy(analogies)
            metrics.update(analogy_metrics)
        except Exception as e:
            logging.warning(f"Не удалось оценить word analogy: {e}")
        
        # Semantic Similarity
        try:
            similarity_metrics = evaluator.evaluate_similarity(similarity_pairs)
            metrics.update(similarity_metrics)
        except Exception as e:
            logging.warning(f"Не удалось оценить semantic similarity: {e}")
        
        # Vocabulary Coverage
        try:
            coverage_metrics = evaluator.evaluate_vocabulary_coverage(test_words)
            metrics.update(coverage_metrics)
        except Exception as e:
            logging.warning(f"Не удалось оценить vocabulary coverage: {e}")
        
        # Morphological Robustness (особенно для FastText)
        try:
            morph_metrics = evaluator.evaluate_morphological_robustness(morphological_groups)
            metrics.update(morph_metrics)
        except Exception as e:
            logging.warning(f"Не удалось оценить morphological robustness: {e}")
        
        return metrics
    
    def evaluate_document_embeddings(self, model) -> Dict:
        """Оценивает document-level эмбеддинги"""
        evaluator = DocumentEmbeddingsEvaluator(model, 'Doc2Vec')
        
        metrics = {}
        
        # Clustering
        try:
            clustering_metrics = evaluator.evaluate_clustering(self.categories)
            metrics.update(clustering_metrics)
        except Exception as e:
            logging.warning(f"Не удалось оценить clustering: {e}")
        
        # Classification
        try:
            classification_metrics = evaluator.evaluate_classification(self.categories)
            metrics.update(classification_metrics)
        except Exception as e:
            logging.warning(f"Не удалось оценить classification: {e}")
        
        return metrics
    
    def save_results(self):
        """Сохраняет результаты экспериментов"""
        # Загружаем существующие метрики и объединяем с новыми
        json_path = self.results_dir / "embeddings_metrics.json"
        all_metrics_to_save = []
        
        # Загружаем существующие метрики
        if json_path.exists():
            try:
                with open(json_path, 'r', encoding='utf-8') as f:
                    existing_metrics = json.load(f)
                    if isinstance(existing_metrics, list):
                        all_metrics_to_save.extend(existing_metrics)
                    elif isinstance(existing_metrics, dict):
                        all_metrics_to_save.append(existing_metrics)
            except (json.JSONDecodeError, Exception) as e:
                logging.warning(f"Не удалось загрузить существующие метрики: {e}. Используем только новые.")
        
        # Добавляем новые метрики (избегаем дубликатов)
        existing_model_names = {m.get('model_name') for m in all_metrics_to_save if isinstance(m, dict) and 'model_name' in m}
        for metric in self.all_metrics:
            model_name = metric.get('model_name')
            if model_name and model_name not in existing_model_names:
                all_metrics_to_save.append(metric)
                existing_model_names.add(model_name)
        
        if not all_metrics_to_save:
            logging.warning("Нет метрик для сохранения")
            return
        
        # Конвертируем все numpy типы
        all_metrics_to_save = convert_numpy_types(all_metrics_to_save)
        
        # Сохраняем в CSV
        df = pd.DataFrame(all_metrics_to_save)
        csv_path = self.results_dir / "embeddings_metrics.csv"
        df.to_csv(csv_path, index=False, encoding='utf-8')
        logging.info(f"Метрики сохранены в {csv_path}")
        
        # Сохраняем в JSON
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(all_metrics_to_save, f, ensure_ascii=False, indent=2)
        logging.info(f"Метрики сохранены в {json_path}")
        
        # Выводим сводную статистику
        self.print_summary(df)
    
    def print_summary(self, df: pd.DataFrame):
        """Выводит сводную статистику по результатам"""
        logging.info("\n" + "="*80)
        logging.info("СВОДНАЯ СТАТИСТИКА")
        logging.info("="*80)
        
        # Группируем по типу модели
        for model_type in df['model_type'].unique():
            logging.info(f"\n{model_type}:")
            model_df = df[df['model_type'] == model_type]
            
            # Основные метрики
            if 'training_time' in model_df.columns:
                logging.info(f"  Среднее время обучения: {model_df['training_time'].mean():.2f} сек")
            
            if 'vocab_size' in model_df.columns:
                logging.info(f"  Средний размер словаря: {model_df['vocab_size'].mean():.0f}")
            
            # Word-level метрики
            if 'analogy_accuracy' in model_df.columns:
                logging.info(f"  Word Analogy Accuracy: {model_df['analogy_accuracy'].mean():.4f}")
            
            if 'similarity_correlation' in model_df.columns:
                logging.info(f"  Similarity Correlation: {model_df['similarity_correlation'].mean():.4f}")
            
            if 'vocab_coverage' in model_df.columns:
                logging.info(f"  Vocabulary Coverage: {model_df['vocab_coverage'].mean():.4f}")
            
            if 'morphological_similarity' in model_df.columns:
                logging.info(f"  Morphological Similarity: {model_df['morphological_similarity'].mean():.4f}")
            
            # Document-level метрики
            if 'clustering_ari' in model_df.columns:
                logging.info(f"  Clustering ARI: {model_df['clustering_ari'].mean():.4f}")
            
            if 'classification_accuracy' in model_df.columns:
                logging.info(f"  Classification Accuracy: {model_df['classification_accuracy'].mean():.4f}")
        
        # Лучшие модели
        logging.info("\n" + "-"*80)
        logging.info("ЛУЧШИЕ МОДЕЛИ:")
        
        # Word-level
        if 'analogy_accuracy' in df.columns:
            best_analogy = df.nlargest(3, 'analogy_accuracy')[['model_name', 'analogy_accuracy']]
            logging.info("\nТоп-3 по Word Analogy:")
            for idx, row in best_analogy.iterrows():
                logging.info(f"  {row['model_name']}: {row['analogy_accuracy']:.4f}")
        
        if 'similarity_correlation' in df.columns:
            best_similarity = df.nlargest(3, 'similarity_correlation')[['model_name', 'similarity_correlation']]
            logging.info("\nТоп-3 по Semantic Similarity:")
            for idx, row in best_similarity.iterrows():
                logging.info(f"  {row['model_name']}: {row['similarity_correlation']:.4f}")
        
        # Document-level
        if 'classification_accuracy' in df.columns:
            best_classification = df.nlargest(3, 'classification_accuracy')[['model_name', 'classification_accuracy']]
            logging.info("\nТоп-3 по Classification:")
            for idx, row in best_classification.iterrows():
                logging.info(f"  {row['model_name']}: {row['classification_accuracy']:.4f}")


def main():
    """Главная функция"""
    logging.info("="*80)
    logging.info("ЗАПУСК ЭКСПЕРИМЕНТОВ С ЭМБЕДДИНГАМИ")
    logging.info("="*80)
    
    # Параметры эксперимента
    # Вычисляем абсолютный путь к корпусу относительно расположения скрипта
    script_dir = Path(__file__).parent
    project_root = script_dir.parent
    corpus_path = str(project_root / "ria_ru_corpus_advanced_cleaned.jsonl")
    max_docs = None  # None = использовать все документы, или укажите число для теста
    
    # Создаем эксперимент
    experiment = EmbeddingsExperiment(corpus_path)
    
    # Загружаем корпус
    experiment.load_corpus(max_docs=max_docs)
    
    # Параметры для экспериментов
    vector_sizes = [100, 200, 300]
    windows = [5, 8, 10]
    min_count = 5
    
    start_time = time.time()
    
    # Запускаем эксперименты
    try:
        # Word2Vec
        experiment.run_word2vec_experiments(vector_sizes, windows, min_count)
        
        # FastText
        experiment.run_fasttext_experiments(vector_sizes, windows, min_count)
        
        # GloVe (если доступен)
        if GLOVE_AVAILABLE:
            experiment.run_glove_experiments([100, 200], [5, 8], min_count)
        
        # Doc2Vec
        experiment.run_doc2vec_experiments(vector_sizes, windows, min_count)
    
    except KeyboardInterrupt:
        logging.info("\nПрервано пользователем")
    
    except Exception as e:
        logging.error(f"Критическая ошибка: {e}")
        logging.error(traceback.format_exc())
    
    finally:
        # Сохраняем результаты
        experiment.save_results()
        
        total_time = time.time() - start_time
        logging.info(f"\nОбщее время выполнения: {total_time/60:.2f} минут")
        logging.info(f"Результаты сохранены в {experiment.results_dir}")


if __name__ == "__main__":
    main()

