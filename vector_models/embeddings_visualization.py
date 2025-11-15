"""
Модуль для визуализации результатов экспериментов с эмбеддингами
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# Устанавливаем стиль для графиков
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (14, 8)
plt.rcParams['font.size'] = 10


class EmbeddingsVisualizer:
    """Класс для визуализации результатов экспериментов"""
    
    def __init__(self, metrics_path: str, output_dir: str = "embeddings_output/visualizations"):
        """
        Args:
            metrics_path: путь к CSV файлу с метриками
            output_dir: директория для сохранения графиков
        """
        self.metrics_path = metrics_path
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True, parents=True)
        
        # Загружаем данные
        self.df = pd.read_csv(metrics_path)
        logging.info(f"Загружено {len(self.df)} записей из {metrics_path}")
    
    def plot_training_time_comparison(self):
        """График сравнения времени обучения"""
        logging.info("Создание графика времени обучения...")
        
        fig, ax = plt.subplots(figsize=(12, 6))
        
        # Группируем по типу модели и архитектуре
        if 'architecture' in self.df.columns:
            data = self.df.groupby(['model_type', 'architecture'])['training_time'].mean().reset_index()
            
            # Создаем группированный bar chart
            model_types = data['model_type'].unique()
            x = np.arange(len(model_types))
            width = 0.35
            
            architectures = data['architecture'].unique()
            for i, arch in enumerate(architectures):
                arch_data = data[data['architecture'] == arch]
                values = [arch_data[arch_data['model_type'] == mt]['training_time'].values[0] 
                         if len(arch_data[arch_data['model_type'] == mt]) > 0 else 0
                         for mt in model_types]
                ax.bar(x + i*width, values, width, label=arch)
            
            ax.set_xlabel('Тип модели')
            ax.set_ylabel('Время обучения (сек)')
            ax.set_title('Сравнение времени обучения моделей')
            ax.set_xticks(x + width / 2)
            ax.set_xticklabels(model_types)
            ax.legend()
        else:
            data = self.df.groupby('model_type')['training_time'].mean().reset_index()
            ax.bar(data['model_type'], data['training_time'])
            ax.set_xlabel('Тип модели')
            ax.set_ylabel('Время обучения (сек)')
            ax.set_title('Сравнение времени обучения моделей')
        
        plt.xticks(rotation=45, ha='right')
        plt.tight_layout()
        
        output_path = self.output_dir / "training_time_comparison.png"
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        logging.info(f"График сохранен: {output_path}")
    
    def plot_word_level_metrics(self):
        """График word-level метрик"""
        logging.info("Создание графика word-level метрик...")
        
        # Фильтруем word-level модели
        word_models = self.df[self.df['model_type'].isin(['Word2Vec', 'FastText', 'GloVe'])]
        
        if len(word_models) == 0:
            logging.warning("Нет данных для word-level метрик")
            return
        
        # Создаем subplot для разных метрик
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        
        # 1. Word Analogy Accuracy
        if 'analogy_accuracy' in word_models.columns:
            ax = axes[0, 0]
            data = word_models.groupby(['model_type', 'vector_size'])['analogy_accuracy'].mean().reset_index()
            
            for model_type in data['model_type'].unique():
                model_data = data[data['model_type'] == model_type]
                ax.plot(model_data['vector_size'], model_data['analogy_accuracy'], 
                       marker='o', label=model_type, linewidth=2)
            
            ax.set_xlabel('Размерность векторов')
            ax.set_ylabel('Word Analogy Accuracy')
            ax.set_title('Word Analogy Accuracy по размерности')
            ax.legend()
            ax.grid(True, alpha=0.3)
        
        # 2. Semantic Similarity Correlation
        if 'similarity_correlation' in word_models.columns:
            ax = axes[0, 1]
            data = word_models.groupby(['model_type', 'vector_size'])['similarity_correlation'].mean().reset_index()
            
            for model_type in data['model_type'].unique():
                model_data = data[data['model_type'] == model_type]
                ax.plot(model_data['vector_size'], model_data['similarity_correlation'], 
                       marker='o', label=model_type, linewidth=2)
            
            ax.set_xlabel('Размерность векторов')
            ax.set_ylabel('Semantic Similarity Correlation')
            ax.set_title('Корреляция семантического сходства')
            ax.legend()
            ax.grid(True, alpha=0.3)
        
        # 3. Vocabulary Coverage
        if 'vocab_coverage' in word_models.columns:
            ax = axes[1, 0]
            data = word_models.groupby('model_type')['vocab_coverage'].mean().reset_index()
            
            ax.bar(data['model_type'], data['vocab_coverage'], color=['#1f77b4', '#ff7f0e', '#2ca02c'])
            ax.set_xlabel('Тип модели')
            ax.set_ylabel('Vocabulary Coverage')
            ax.set_title('Покрытие словаря')
            ax.set_ylim([0, 1.0])
            
            # Добавляем значения на столбцы
            for i, v in enumerate(data['vocab_coverage']):
                ax.text(i, v + 0.02, f'{v:.3f}', ha='center', va='bottom')
        
        # 4. Morphological Similarity
        if 'morphological_similarity' in word_models.columns:
            ax = axes[1, 1]
            data = word_models.groupby('model_type')['morphological_similarity'].mean().reset_index()
            
            ax.bar(data['model_type'], data['morphological_similarity'], color=['#1f77b4', '#ff7f0e', '#2ca02c'])
            ax.set_xlabel('Тип модели')
            ax.set_ylabel('Morphological Similarity')
            ax.set_title('Морфологическая устойчивость')
            ax.set_ylim([0, 1.0])
            
            # Добавляем значения на столбцы
            for i, v in enumerate(data['morphological_similarity']):
                ax.text(i, v + 0.02, f'{v:.3f}', ha='center', va='bottom')
        
        plt.tight_layout()
        
        output_path = self.output_dir / "word_level_metrics.png"
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        logging.info(f"График сохранен: {output_path}")
    
    def plot_document_level_metrics(self):
        """График document-level метрик"""
        logging.info("Создание графика document-level метрик...")
        
        # Фильтруем document-level модели
        doc_models = self.df[self.df['model_type'] == 'Doc2Vec']
        
        if len(doc_models) == 0:
            logging.warning("Нет данных для document-level метрик")
            return
        
        fig, axes = plt.subplots(1, 2, figsize=(16, 6))
        
        # 1. Clustering ARI
        if 'clustering_ari' in doc_models.columns:
            ax = axes[0]
            data = doc_models.groupby(['architecture', 'vector_size'])['clustering_ari'].mean().reset_index()
            
            for arch in data['architecture'].unique():
                arch_data = data[data['architecture'] == arch]
                ax.plot(arch_data['vector_size'], arch_data['clustering_ari'], 
                       marker='o', label=arch, linewidth=2)
            
            ax.set_xlabel('Размерность векторов')
            ax.set_ylabel('Adjusted Rand Index')
            ax.set_title('Качество кластеризации (ARI)')
            ax.legend()
            ax.grid(True, alpha=0.3)
        
        # 2. Classification Accuracy
        if 'classification_accuracy' in doc_models.columns:
            ax = axes[1]
            data = doc_models.groupby(['architecture', 'vector_size'])['classification_accuracy'].mean().reset_index()
            
            for arch in data['architecture'].unique():
                arch_data = data[data['architecture'] == arch]
                ax.plot(arch_data['vector_size'], arch_data['classification_accuracy'], 
                       marker='o', label=arch, linewidth=2)
            
            ax.set_xlabel('Размерность векторов')
            ax.set_ylabel('Accuracy')
            ax.set_title('Точность классификации')
            ax.legend()
            ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        output_path = self.output_dir / "document_level_metrics.png"
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        logging.info(f"График сохранен: {output_path}")
    
    def plot_window_size_effect(self):
        """График влияния размера окна контекста"""
        logging.info("Создание графика влияния размера окна...")
        
        if 'window' not in self.df.columns:
            logging.warning("Нет данных о размере окна")
            return
        
        # Фильтруем word-level модели
        word_models = self.df[self.df['model_type'].isin(['Word2Vec', 'FastText'])]
        
        if len(word_models) == 0:
            return
        
        fig, axes = plt.subplots(1, 2, figsize=(16, 6))
        
        # 1. Word Analogy vs Window Size
        if 'analogy_accuracy' in word_models.columns:
            ax = axes[0]
            data = word_models.groupby(['model_type', 'window'])['analogy_accuracy'].mean().reset_index()
            
            for model_type in data['model_type'].unique():
                model_data = data[data['model_type'] == model_type]
                ax.plot(model_data['window'], model_data['analogy_accuracy'], 
                       marker='o', label=model_type, linewidth=2)
            
            ax.set_xlabel('Размер окна контекста')
            ax.set_ylabel('Word Analogy Accuracy')
            ax.set_title('Влияние размера окна на Word Analogy')
            ax.legend()
            ax.grid(True, alpha=0.3)
        
        # 2. Similarity vs Window Size
        if 'similarity_correlation' in word_models.columns:
            ax = axes[1]
            data = word_models.groupby(['model_type', 'window'])['similarity_correlation'].mean().reset_index()
            
            for model_type in data['model_type'].unique():
                model_data = data[data['model_type'] == model_type]
                ax.plot(model_data['window'], model_data['similarity_correlation'], 
                       marker='o', label=model_type, linewidth=2)
            
            ax.set_xlabel('Размер окна контекста')
            ax.set_ylabel('Semantic Similarity Correlation')
            ax.set_title('Влияние размера окна на Semantic Similarity')
            ax.legend()
            ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        output_path = self.output_dir / "window_size_effect.png"
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        logging.info(f"График сохранен: {output_path}")
    
    def plot_architecture_comparison(self):
        """График сравнения архитектур"""
        logging.info("Создание графика сравнения архитектур...")
        
        if 'architecture' not in self.df.columns:
            logging.warning("Нет данных об архитектурах")
            return
        
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        
        # 1. Word2Vec: CBOW vs Skip-gram
        w2v_models = self.df[self.df['model_type'] == 'Word2Vec']
        if len(w2v_models) > 0 and 'analogy_accuracy' in w2v_models.columns:
            ax = axes[0, 0]
            data = w2v_models.groupby('architecture')['analogy_accuracy'].mean().reset_index()
            
            ax.bar(data['architecture'], data['analogy_accuracy'], color=['#1f77b4', '#ff7f0e'])
            ax.set_xlabel('Архитектура')
            ax.set_ylabel('Word Analogy Accuracy')
            ax.set_title('Word2Vec: Сравнение архитектур')
            ax.set_ylim([0, max(data['analogy_accuracy']) * 1.2])
            
            for i, v in enumerate(data['analogy_accuracy']):
                ax.text(i, v + 0.01, f'{v:.4f}', ha='center', va='bottom')
        
        # 2. FastText: cbow vs skipgram
        ft_models = self.df[self.df['model_type'] == 'FastText']
        if len(ft_models) > 0 and 'analogy_accuracy' in ft_models.columns:
            ax = axes[0, 1]
            data = ft_models.groupby('architecture')['analogy_accuracy'].mean().reset_index()
            
            ax.bar(data['architecture'], data['analogy_accuracy'], color=['#1f77b4', '#ff7f0e'])
            ax.set_xlabel('Архитектура')
            ax.set_ylabel('Word Analogy Accuracy')
            ax.set_title('FastText: Сравнение архитектур')
            ax.set_ylim([0, max(data['analogy_accuracy']) * 1.2])
            
            for i, v in enumerate(data['analogy_accuracy']):
                ax.text(i, v + 0.01, f'{v:.4f}', ha='center', va='bottom')
        
        # 3. Doc2Vec: PV-DM vs PV-DBOW (Clustering)
        d2v_models = self.df[self.df['model_type'] == 'Doc2Vec']
        if len(d2v_models) > 0 and 'clustering_ari' in d2v_models.columns:
            ax = axes[1, 0]
            data = d2v_models.groupby('architecture')['clustering_ari'].mean().reset_index()
            
            ax.bar(data['architecture'], data['clustering_ari'], color=['#1f77b4', '#ff7f0e'])
            ax.set_xlabel('Архитектура')
            ax.set_ylabel('Adjusted Rand Index')
            ax.set_title('Doc2Vec: Качество кластеризации')
            ax.set_ylim([0, max(data['clustering_ari']) * 1.2])
            
            for i, v in enumerate(data['clustering_ari']):
                ax.text(i, v + 0.01, f'{v:.4f}', ha='center', va='bottom')
        
        # 4. Doc2Vec: PV-DM vs PV-DBOW (Classification)
        if len(d2v_models) > 0 and 'classification_accuracy' in d2v_models.columns:
            ax = axes[1, 1]
            data = d2v_models.groupby('architecture')['classification_accuracy'].mean().reset_index()
            
            ax.bar(data['architecture'], data['classification_accuracy'], color=['#1f77b4', '#ff7f0e'])
            ax.set_xlabel('Архитектура')
            ax.set_ylabel('Classification Accuracy')
            ax.set_title('Doc2Vec: Точность классификации')
            ax.set_ylim([0, max(data['classification_accuracy']) * 1.2])
            
            for i, v in enumerate(data['classification_accuracy']):
                ax.text(i, v + 0.01, f'{v:.4f}', ha='center', va='bottom')
        
        plt.tight_layout()
        
        output_path = self.output_dir / "architecture_comparison.png"
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        logging.info(f"График сохранен: {output_path}")
    
    def plot_vocab_size_comparison(self):
        """График сравнения размеров словаря"""
        logging.info("Создание графика размеров словаря...")
        
        if 'vocab_size' not in self.df.columns:
            logging.warning("Нет данных о размере словаря")
            return
        
        fig, ax = plt.subplots(figsize=(12, 6))
        
        data = self.df.groupby('model_type')['vocab_size'].mean().reset_index()
        
        ax.bar(data['model_type'], data['vocab_size'], color=['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728'])
        ax.set_xlabel('Тип модели')
        ax.set_ylabel('Размер словаря')
        ax.set_title('Сравнение размеров словаря моделей')
        
        # Добавляем значения на столбцы
        for i, v in enumerate(data['vocab_size']):
            ax.text(i, v + max(data['vocab_size'])*0.02, f'{int(v)}', ha='center', va='bottom')
        
        plt.tight_layout()
        
        output_path = self.output_dir / "vocab_size_comparison.png"
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        logging.info(f"График сохранен: {output_path}")
    
    def generate_all_plots(self):
        """Генерирует все графики"""
        logging.info("\n" + "="*80)
        logging.info("ГЕНЕРАЦИЯ ВИЗУАЛИЗАЦИЙ")
        logging.info("="*80)
        
        self.plot_training_time_comparison()
        self.plot_word_level_metrics()
        self.plot_document_level_metrics()
        self.plot_window_size_effect()
        self.plot_architecture_comparison()
        self.plot_vocab_size_comparison()
        
        logging.info(f"\nВсе графики сохранены в {self.output_dir}")
    
    def generate_summary_report(self):
        """Генерирует текстовый отчет"""
        logging.info("Создание сводного отчета...")
        
        report_path = self.output_dir / "summary_report.txt"
        
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write("="*80 + "\n")
            f.write("СВОДНЫЙ ОТЧЕТ ПО ЭКСПЕРИМЕНТАМ С ЭМБЕДДИНГАМИ\n")
            f.write("="*80 + "\n\n")
            
            # Общая информация
            f.write(f"Всего экспериментов: {len(self.df)}\n")
            f.write(f"Типы моделей: {', '.join(self.df['model_type'].unique())}\n\n")
            
            # Статистика по каждому типу модели
            for model_type in self.df['model_type'].unique():
                model_df = self.df[self.df['model_type'] == model_type]
                
                f.write("-"*80 + "\n")
                f.write(f"{model_type}\n")
                f.write("-"*80 + "\n")
                
                f.write(f"Количество конфигураций: {len(model_df)}\n")
                
                if 'training_time' in model_df.columns:
                    f.write(f"Среднее время обучения: {model_df['training_time'].mean():.2f} сек\n")
                    f.write(f"Минимальное время обучения: {model_df['training_time'].min():.2f} сек\n")
                    f.write(f"Максимальное время обучения: {model_df['training_time'].max():.2f} сек\n")
                
                if 'vocab_size' in model_df.columns:
                    f.write(f"Средний размер словаря: {model_df['vocab_size'].mean():.0f}\n")
                
                # Word-level метрики
                if 'analogy_accuracy' in model_df.columns:
                    f.write(f"\nWord Analogy Accuracy:\n")
                    f.write(f"  Среднее: {model_df['analogy_accuracy'].mean():.4f}\n")
                    f.write(f"  Лучшее: {model_df['analogy_accuracy'].max():.4f}\n")
                
                if 'similarity_correlation' in model_df.columns:
                    f.write(f"\nSemantic Similarity Correlation:\n")
                    f.write(f"  Среднее: {model_df['similarity_correlation'].mean():.4f}\n")
                    f.write(f"  Лучшее: {model_df['similarity_correlation'].max():.4f}\n")
                
                if 'vocab_coverage' in model_df.columns:
                    f.write(f"\nVocabulary Coverage:\n")
                    f.write(f"  Среднее: {model_df['vocab_coverage'].mean():.4f}\n")
                
                if 'morphological_similarity' in model_df.columns:
                    f.write(f"\nMorphological Similarity:\n")
                    f.write(f"  Среднее: {model_df['morphological_similarity'].mean():.4f}\n")
                
                # Document-level метрики
                if 'clustering_ari' in model_df.columns:
                    f.write(f"\nClustering ARI:\n")
                    f.write(f"  Среднее: {model_df['clustering_ari'].mean():.4f}\n")
                    f.write(f"  Лучшее: {model_df['clustering_ari'].max():.4f}\n")
                
                if 'classification_accuracy' in model_df.columns:
                    f.write(f"\nClassification Accuracy:\n")
                    f.write(f"  Среднее: {model_df['classification_accuracy'].mean():.4f}\n")
                    f.write(f"  Лучшее: {model_df['classification_accuracy'].max():.4f}\n")
                
                f.write("\n")
            
            # Лучшие модели
            f.write("="*80 + "\n")
            f.write("ЛУЧШИЕ МОДЕЛИ\n")
            f.write("="*80 + "\n\n")
            
            if 'analogy_accuracy' in self.df.columns:
                best = self.df.nlargest(5, 'analogy_accuracy')[['model_name', 'analogy_accuracy']]
                f.write("Топ-5 по Word Analogy:\n")
                for idx, row in best.iterrows():
                    f.write(f"  {row['model_name']}: {row['analogy_accuracy']:.4f}\n")
                f.write("\n")
            
            if 'classification_accuracy' in self.df.columns:
                best = self.df.nlargest(5, 'classification_accuracy')[['model_name', 'classification_accuracy']]
                f.write("Топ-5 по Classification:\n")
                for idx, row in best.iterrows():
                    f.write(f"  {row['model_name']}: {row['classification_accuracy']:.4f}\n")
                f.write("\n")
        
        logging.info(f"Отчет сохранен: {report_path}")


def main():
    """Главная функция"""
    logging.info("="*80)
    logging.info("ВИЗУАЛИЗАЦИЯ РЕЗУЛЬТАТОВ ЭКСПЕРИМЕНТОВ")
    logging.info("="*80)
    
    # Путь к метрикам
    metrics_path = "embeddings_output/results/embeddings_metrics.csv"
    
    # Создаем visualizer
    visualizer = EmbeddingsVisualizer(metrics_path)
    
    # Генерируем все графики
    visualizer.generate_all_plots()
    
    # Генерируем отчет
    visualizer.generate_summary_report()
    
    logging.info("\nГотово!")


if __name__ == "__main__":
    main()

