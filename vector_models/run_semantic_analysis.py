"""
Скрипт для запуска полного семантического анализа обученных моделей
"""

import sys
import io
import logging
import time
from pathlib import Path

# Настройка кодировки для Windows
if sys.platform == 'win32':
    try:
        if hasattr(sys.stdout, 'buffer'):
            sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
        if hasattr(sys.stderr, 'buffer'):
            sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')
    except (AttributeError, ValueError):
        pass

# Добавляем родительскую директорию в путь
sys.path.insert(0, str(Path(__file__).parent.parent))

from vector_models.semantic_analysis import SemanticAnalysisRunner
from gensim.models import Word2Vec, FastText, Doc2Vec

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[logging.StreamHandler(sys.stdout)],
    force=True
)


def load_model(model_path: str, model_type: str):
    """Загружает модель по пути"""
    if model_type == 'Word2Vec':
        return Word2Vec.load(model_path)
    elif model_type == 'FastText':
        return FastText.load(model_path)
    elif model_type == 'Doc2Vec':
        return Doc2Vec.load(model_path)
    else:
        raise ValueError(f"Неизвестный тип модели: {model_type}")


def run_analysis_for_model(model_path: Path, model_type: str):
    """Запускает анализ для одной модели"""
    logging.info("\n" + "="*80)
    logging.info(f"АНАЛИЗ МОДЕЛИ: {model_path.name}")
    logging.info("="*80)
    
    try:
        # Загружаем модель
        logging.info(f"Загрузка модели {model_path}...")
        model = load_model(str(model_path), model_type)
        logging.info("Модель загружена успешно")
        
        # Создаем runner
        output_dir = Path("embeddings_output/semantic_analysis") / model_path.stem
        runner = SemanticAnalysisRunner(model, model_type, output_dir=str(output_dir))
        
        # Запускаем анализ
        start_time = time.time()
        results = runner.run_full_analysis()
        analysis_time = time.time() - start_time
        
        # Сохраняем результаты
        runner.save_results(f"{model_path.stem}_results.json")
        runner.generate_report(f"{model_path.stem}_report.txt")
        
        logging.info(f"\nАнализ завершен за {analysis_time:.2f} сек")
        logging.info(f"Результаты сохранены в: {output_dir}")
        
        return True, results
        
    except Exception as e:
        logging.error(f"Ошибка при анализе модели {model_path.name}: {e}")
        import traceback
        traceback.print_exc()
        return False, None


def main():
    """Главная функция"""
    logging.info("="*80)
    logging.info("ЗАПУСК СЕМАНТИЧЕСКОГО АНАЛИЗА")
    logging.info("="*80)
    
    models_dir = Path("embeddings_output/models")
    
    if not models_dir.exists():
        logging.error(f"Директория {models_dir} не найдена!")
        logging.error("Сначала обучите модели: python train_embeddings_experiments.py")
        return
    
    # Ищем модели
    model_files = list(models_dir.glob("*.model"))
    
    if not model_files:
        logging.error("Обученные модели не найдены!")
        logging.error("Сначала обучите модели: python train_embeddings_experiments.py")
        return
    
    logging.info(f"Найдено {len(model_files)} моделей")
    
    # Определяем тип модели по имени файла
    results_summary = []
    
    for model_path in model_files:
        model_name = model_path.stem
        
        # Определяем тип модели
        if 'Word2Vec' in model_name:
            model_type = 'Word2Vec'
        elif 'FastText' in model_name:
            model_type = 'FastText'
        elif 'Doc2Vec' in model_name:
            model_type = 'Doc2Vec'
            logging.warning(f"Doc2Vec модели не поддерживаются для семантического анализа слов, пропускаем")
            continue
        else:
            logging.warning(f"Неизвестный тип модели: {model_name}, пропускаем")
            continue
        
        success, results = run_analysis_for_model(model_path, model_type)
        
        if success and results:
            # Извлекаем ключевые метрики для сводки
            summary = {
                'model_name': model_name,
                'model_type': model_type,
                'overall_analogy_accuracy': results.get('analogies', {}).get('overall_accuracy', 0),
                'mean_similarity': results.get('distance_distribution', {}).get('mean_similarity', 0),
                'gender_bias': results.get('gender_bias', {}).get('bias_score', 0),
            }
            results_summary.append(summary)
    
    # Выводим сводку
    logging.info("\n" + "="*80)
    logging.info("СВОДКА РЕЗУЛЬТАТОВ")
    logging.info("="*80)
    
    for summary in results_summary:
        logging.info(f"\n{summary['model_name']}:")
        logging.info(f"  Точность аналогий: {summary['overall_analogy_accuracy']:.4f}")
        logging.info(f"  Среднее сходство: {summary['mean_similarity']:.4f}")
        logging.info(f"  Гендерное смещение: {summary['gender_bias']:.4f}")
    
    logging.info("\n" + "="*80)
    logging.info("АНАЛИЗ ЗАВЕРШЕН")
    logging.info("="*80)


if __name__ == "__main__":
    start_time = time.time()
    try:
        main()
    except Exception as e:
        logging.error(f"КРИТИЧЕСКАЯ ОШИБКА: {e}")
        import traceback
        traceback.print_exc()
    total_time = time.time() - start_time
    logging.info(f"\nОбщее время выполнения: {total_time:.2f} сек ({total_time/60:.2f} мин)")

