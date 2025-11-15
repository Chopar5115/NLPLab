"""
Быстрый тест моделей эмбеддингов на небольшом наборе данных
Используется для проверки работоспособности перед полным запуском
"""

import sys
import io
import logging
import time
from pathlib import Path

# Настройка кодировки для Windows (ДО всех импортов)
if sys.platform == 'win32':
    try:
        # Устанавливаем UTF-8 для вывода
        if hasattr(sys.stdout, 'buffer'):
            sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
        if hasattr(sys.stderr, 'buffer'):
            sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')
    except (AttributeError, ValueError):
        # Если не удалось настроить, продолжаем без изменений
        pass

# Добавляем родительскую директорию в путь для импортов
sys.path.insert(0, str(Path(__file__).parent.parent))

from vector_models.embedding_models import (
    CorpusLoader, Word2VecTrainer, FastTextTrainer, 
    Doc2VecTrainer, GloVeTrainer, GLOVE_AVAILABLE
)
from vector_models.embedding_evaluation import (
    WordEmbeddingsEvaluator, DocumentEmbeddingsEvaluator, TestDataGenerator
)

# Настройка логирования с принудительной переустановкой
logging.basicConfig(
    level=logging.INFO, 
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[logging.StreamHandler(sys.stdout)],
    force=True  # Переустанавливаем конфигурацию даже если уже была настроена
)


def quick_test():
    """Быстрый тест всех моделей"""
    
    logging.info("="*80)
    logging.info("БЫСТРЫЙ ТЕСТ МОДЕЛЕЙ ЭМБЕДДИНГОВ")
    logging.info("="*80)
    
    # Загрузка небольшого корпуса
    corpus_path = "ria_ru_corpus_advanced_cleaned.jsonl"
    max_docs = 500  # Только 500 документов для теста
    
    logging.info(f"Загрузка корпуса из {corpus_path}...")
    loader = CorpusLoader()
    documents = loader.load_corpus(corpus_path, max_docs=max_docs)
    logging.info(f"Загружено документов: {len(documents)}")
    sentences = loader.prepare_sentences(documents)
    logging.info(f"Подготовлено предложений: {len(sentences)}")
    tagged_docs = loader.prepare_tagged_documents(documents)
    logging.info(f"Подготовлено тегированных документов: {len(tagged_docs)}")
    categories = [doc.get('category', 'Unknown') for doc in documents]
    
    # Генерируем тестовые данные
    logging.info("Генерация тестовых данных...")
    test_gen = TestDataGenerator()
    analogies = test_gen.generate_russian_analogies()
    similarity_pairs = test_gen.generate_similarity_pairs()
    morphological_groups = test_gen.generate_morphological_groups()
    logging.info(f"Сгенерировано: {len(analogies)} аналогий, {len(similarity_pairs)} пар похожести, {len(morphological_groups)} морфологических групп")
    
    # Тестовые параметры (минимальные)
    vector_size = 100
    window = 5
    min_count = 3
    
    results = []
    
    # ========== Word2Vec ==========
    logging.info("\n" + "-"*80)
    logging.info("Тестирование Word2Vec (Skip-gram)")
    logging.info("-"*80)
    
    try:
        trainer = Word2VecTrainer()
        model, metrics = trainer.train(
            sentences=sentences,
            vector_size=vector_size,
            window=window,
            min_count=min_count,
            sg=1,  # Skip-gram
            epochs=3
        )
        
        # Оценка
        evaluator = WordEmbeddingsEvaluator(model, 'Word2Vec')
        analogy_metrics = evaluator.evaluate_word_analogy(analogies)
        similarity_metrics = evaluator.evaluate_similarity(similarity_pairs)
        
        logging.info(f"✓ Word2Vec обучен успешно")
        logging.info(f"  Время обучения: {metrics['training_time']:.2f} сек")
        logging.info(f"  Размер словаря: {metrics['vocab_size']}")
        logging.info(f"  Word Analogy Accuracy: {analogy_metrics.get('analogy_accuracy', 0):.4f}")
        logging.info(f"  Similarity Correlation: {similarity_metrics.get('similarity_correlation', 0):.4f}")
        
        # Пример использования
        try:
            similar = model.wv.most_similar('россия', topn=5)
            logging.info(f"  Похожие на 'россия': {[w for w, _ in similar]}")
        except:
            pass
        
        results.append(("Word2Vec", "✓ Успешно", metrics['training_time']))
    
    except Exception as e:
        logging.error(f"✗ Ошибка Word2Vec: {e}")
        results.append(("Word2Vec", f"✗ Ошибка: {e}", 0))
    
    # ========== FastText ==========
    logging.info("\n" + "-"*80)
    logging.info("Тестирование FastText (skipgram)")
    logging.info("-"*80)
    
    try:
        trainer = FastTextTrainer()
        model, metrics = trainer.train(
            sentences=sentences,
            vector_size=vector_size,
            window=window,
            min_count=min_count,
            sg=1,  # skipgram
            epochs=3
        )
        
        # Оценка
        evaluator = WordEmbeddingsEvaluator(model, 'FastText')
        
        analogy_metrics = evaluator.evaluate_word_analogy(analogies)
        morph_metrics = evaluator.evaluate_morphological_robustness(morphological_groups)
        
        logging.info(f"✓ FastText обучен успешно")
        logging.info(f"  Время обучения: {metrics['training_time']:.2f} сек")
        logging.info(f"  Размер словаря: {metrics['vocab_size']}")
        logging.info(f"  Word Analogy Accuracy: {analogy_metrics.get('analogy_accuracy', 0):.4f}")
        logging.info(f"  Morphological Similarity: {morph_metrics.get('morphological_similarity', 0):.4f}")
        
        # Пример использования (OOV слово)
        try:
            # FastText может работать с несуществующими словами
            vec = model.wv['несуществующееслово123']
            logging.info(f"  ✓ FastText работает с OOV словами")
        except:
            logging.info(f"  ✗ Проблема с OOV словами")
        
        results.append(("FastText", "✓ Успешно", metrics['training_time']))
    
    except Exception as e:
        logging.error(f"✗ Ошибка FastText: {e}")
        results.append(("FastText", f"✗ Ошибка: {e}", 0))
    
    # ========== GloVe ==========
    if GLOVE_AVAILABLE:
        logging.info("\n" + "-"*80)
        logging.info("Тестирование GloVe")
        logging.info("-"*80)
        
        try:
            trainer = GloVeTrainer()
            model, metrics = trainer.train(
                sentences=sentences,
                vector_size=vector_size,
                window=window,
                min_count=min_count,
                epochs=5
            )
            
            # Оценка
            evaluator = WordEmbeddingsEvaluator(model, 'GloVe')
            
            analogy_metrics = evaluator.evaluate_word_analogy(analogies)
            
            logging.info(f"✓ GloVe обучен успешно")
            logging.info(f"  Время обучения: {metrics['training_time']:.2f} сек")
            logging.info(f"  Размер словаря: {metrics['vocab_size']}")
            logging.info(f"  Word Analogy Accuracy: {analogy_metrics.get('analogy_accuracy', 0):.4f}")
            
            results.append(("GloVe", "✓ Успешно", metrics['training_time']))
        
        except Exception as e:
            logging.error(f"✗ Ошибка GloVe: {e}")
            results.append(("GloVe", f"✗ Ошибка: {e}", 0))
    else:
        logging.info("\n⚠ GloVe не установлен, пропускаем")
        results.append(("GloVe", "⚠ Не установлен", 0))
    
    # ========== Doc2Vec ==========
    logging.info("\n" + "-"*80)
    logging.info("Тестирование Doc2Vec (PV-DM)")
    logging.info("-"*80)
    
    try:
        trainer = Doc2VecTrainer()
        model, metrics = trainer.train(
            tagged_documents=tagged_docs,
            vector_size=vector_size,
            window=window,
            min_count=min_count,
            dm=1,  # PV-DM
            epochs=5
        )
        
        # Оценка
        evaluator = DocumentEmbeddingsEvaluator(model, 'Doc2Vec')
        
        clustering_metrics = evaluator.evaluate_clustering(categories)
        classification_metrics = evaluator.evaluate_classification(categories)
        
        logging.info(f"✓ Doc2Vec обучен успешно")
        logging.info(f"  Время обучения: {metrics['training_time']:.2f} сек")
        logging.info(f"  Размер словаря: {metrics['vocab_size']}")
        logging.info(f"  Количество документов: {metrics['document_count']}")
        logging.info(f"  Clustering ARI: {clustering_metrics.get('clustering_ari', 0):.4f}")
        logging.info(f"  Classification Accuracy: {classification_metrics.get('classification_accuracy', 0):.4f}")
        
        # Пример использования
        try:
            new_text = "президент подписал указ о развитии экономики".split()
            new_vector = model.infer_vector(new_text)
            logging.info(f"  ✓ Инференс для нового текста работает (размерность: {len(new_vector)})")
        except:
            logging.info(f"  ✗ Проблема с инференсом")
        
        results.append(("Doc2Vec", "✓ Успешно", metrics['training_time']))
    
    except Exception as e:
        logging.error(f"✗ Ошибка Doc2Vec: {e}")
        results.append(("Doc2Vec", f"✗ Ошибка: {e}", 0))
    
    # ========== Итоги ==========
    logging.info("\n" + "="*80)
    logging.info("РЕЗУЛЬТАТЫ БЫСТРОГО ТЕСТА")
    logging.info("="*80)
    
    for model_name, status, train_time in results:
        if "✓" in status:
            logging.info(f"{model_name:15} {status:30} ({train_time:.2f} сек)")
        else:
            logging.info(f"{model_name:15} {status}")
    
    successful = sum(1 for _, status, _ in results if "✓" in status)
    logging.info(f"\nУспешно: {successful}/{len(results)} моделей")
    
    if successful == len(results):
        logging.info("\n✓ Все модели работают корректно!")
        logging.info("Можно запускать полный эксперимент: python train_embeddings_experiments.py")
    elif successful > 0:
        logging.info("\n⚠ Некоторые модели работают, но есть проблемы")
        logging.info("Проверьте ошибки выше")
    else:
        logging.error("\n✗ Все модели упали с ошибками")
        logging.error("Проверьте установку зависимостей: pip install -r requirements.txt")


if __name__ == "__main__":
    start_time = time.time()
    try:
        quick_test()
    except Exception as e:
        logging.error(f"КРИТИЧЕСКАЯ ОШИБКА: {e}")
        import traceback
        traceback.print_exc()
    total_time = time.time() - start_time
    logging.info(f"\nВремя выполнения теста: {total_time:.2f} сек ({total_time/60:.2f} мин)")

