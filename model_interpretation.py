"""
Модуль для интерпретации и визуализации моделей классификации текста.

Включает:
- Загрузка предобученных моделей (классических и нейросетевых)
- Вычисление метрик для загруженных моделей
- Сравнение классических и нейросетевых моделей
- Визуализация SHAP/LIME объяснений
- Карты внимания для нейросетевых и трансформерных моделей
- Анализ ошибок на тестовой выборке
- Тепловые карты влияния слов для трансформеров
- ROC-кривые и Precision-Recall кривые
- Таблицы сравнения моделей

Примечание: Этот модуль НЕ обучает нейросетевые модели, а только загружает
и применяет предобученные модели для анализа и сравнения.
"""

import numpy as np
import pandas as pd
from typing import List, Dict, Tuple, Optional, Union, Any, Callable
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# Импорты sklearn
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_curve, auc, precision_recall_curve, average_precision_score,
    roc_auc_score, confusion_matrix, classification_report
)
from sklearn.model_selection import train_test_split
from scipy.sparse import issparse

# Попытка импорта matplotlib/seaborn
try:
    import matplotlib.pyplot as plt
    import matplotlib.colors as mcolors
    import seaborn as sns
    MATPLOTLIB_AVAILABLE = True
except ImportError:
    MATPLOTLIB_AVAILABLE = False
    print("[WARNING] Matplotlib/Seaborn не установлены")

# Попытка импорта plotly
try:
    import plotly.express as px
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    PLOTLY_AVAILABLE = True
except ImportError:
    PLOTLY_AVAILABLE = False
    print("[WARNING] Plotly не установлен")

# Попытка импорта SHAP
try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False
    print("[WARNING] SHAP не установлен. Установите: pip install shap")

# Попытка импорта LIME
try:
    import lime
    from lime.lime_text import LimeTextExplainer
    LIME_AVAILABLE = True
except ImportError:
    LIME_AVAILABLE = False
    print("[WARNING] LIME не установлен. Установите: pip install lime")

# Попытка импорта PyTorch
try:
    import torch
    import torch.nn as nn
    PYTORCH_AVAILABLE = True
except ImportError:
    PYTORCH_AVAILABLE = False
    print("[WARNING] PyTorch не установлен")

# Попытка импорта Transformers
try:
    from transformers import AutoTokenizer, AutoModel, AutoModelForSequenceClassification
    TRANSFORMERS_AVAILABLE = True
except ImportError:
    TRANSFORMERS_AVAILABLE = False
    print("[WARNING] Transformers не установлен")

# Попытка импорта joblib для загрузки моделей
try:
    import joblib
    JOBLIB_AVAILABLE = True
except ImportError:
    JOBLIB_AVAILABLE = False
    print("[WARNING] Joblib не установлен")


# ==================== MODEL LOADER ====================

class ModelLoader:
    """
    Класс для загрузки предобученных моделей классификации текста.
    Поддерживает классические sklearn-модели и нейросетевые трансформеры.
    
    Примечание: Этот класс НЕ обучает модели, только загружает готовые.
    """
    
    def __init__(self):
        self.loaded_models = {}
        self.vectorizers = {}
        self.tokenizers = {}
        
    def load_classical_model(
        self,
        model_path: str,
        vectorizer_path: Optional[str] = None,
        model_name: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Загрузка классической sklearn-совместимой модели из файла.
        
        Args:
            model_path: Путь к файлу модели (.pkl, .joblib)
            vectorizer_path: Путь к файлу векторизатора (опционально)
            model_name: Имя модели для идентификации
            
        Returns:
            Dict с загруженной моделью и метаданными
        """
        if not JOBLIB_AVAILABLE:
            raise ImportError("Joblib необходим для загрузки моделей. Установите: pip install joblib")
        
        model_path = Path(model_path)
        if not model_path.exists():
            raise FileNotFoundError(f"Файл модели не найден: {model_path}")
        
        # Загрузка модели
        model = joblib.load(model_path)
        
        # Загрузка векторизатора если указан
        vectorizer = None
        if vectorizer_path:
            vectorizer_path = Path(vectorizer_path)
            if vectorizer_path.exists():
                vectorizer = joblib.load(vectorizer_path)
        
        # Определение имени модели
        if model_name is None:
            model_name = model_path.stem
        
        # Получение информации о модели
        model_info = {
            'model': model,
            'vectorizer': vectorizer,
            'name': model_name,
            'type': 'classical',
            'model_class': type(model).__name__,
            'path': str(model_path)
        }
        
        # Сохранение в кэш
        self.loaded_models[model_name] = model_info
        if vectorizer:
            self.vectorizers[model_name] = vectorizer
        
        print(f"[INFO] Загружена классическая модель: {model_name} ({type(model).__name__})")
        return model_info
    
    def load_transformer_model(
        self,
        model_path: str,
        tokenizer_path: Optional[str] = None,
        model_name: Optional[str] = None,
        device: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Загрузка предобученной трансформерной модели.
        
        Args:
            model_path: Путь к директории модели или имя модели на HuggingFace
            tokenizer_path: Путь к токенизатору (по умолчанию = model_path)
            model_name: Имя модели для идентификации
            device: Устройство для загрузки ('cpu', 'cuda')
            
        Returns:
            Dict с загруженной моделью и метаданными
        """
        if not TRANSFORMERS_AVAILABLE:
            raise ImportError("Transformers необходим для загрузки нейросетевых моделей")
        if not PYTORCH_AVAILABLE:
            raise ImportError("PyTorch необходим для загрузки нейросетевых моделей")
        
        # Определение устройства
        if device is None:
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
        
        # Путь к токенизатору
        if tokenizer_path is None:
            tokenizer_path = model_path
        
        # Загрузка токенизатора и модели
        try:
            tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
            model = AutoModelForSequenceClassification.from_pretrained(model_path)
            model.to(device)
            model.eval()
        except Exception as e:
            raise ValueError(f"Ошибка загрузки трансформера: {e}")
        
        # Определение имени модели
        if model_name is None:
            model_name = Path(model_path).name if Path(model_path).exists() else model_path.split('/')[-1]
        
        # Получение информации о модели
        model_info = {
            'model': model,
            'tokenizer': tokenizer,
            'name': model_name,
            'type': 'neural',
            'model_class': type(model).__name__,
            'path': model_path,
            'device': device,
            'num_labels': model.config.num_labels if hasattr(model.config, 'num_labels') else None
        }
        
        # Сохранение в кэш
        self.loaded_models[model_name] = model_info
        self.tokenizers[model_name] = tokenizer
        
        print(f"[INFO] Загружена нейросетевая модель: {model_name} ({type(model).__name__}) на {device}")
        return model_info
    
    def predict_classical(
        self,
        model_name: str,
        texts: List[str],
        return_proba: bool = True
    ) -> Dict[str, np.ndarray]:
        """
        Предсказание с помощью классической модели.
        
        Args:
            model_name: Имя загруженной модели
            texts: Список текстов для классификации
            return_proba: Возвращать ли вероятности
            
        Returns:
            Dict с предсказаниями и вероятностями
        """
        if model_name not in self.loaded_models:
            raise ValueError(f"Модель {model_name} не загружена")
        
        model_info = self.loaded_models[model_name]
        model = model_info['model']
        vectorizer = model_info.get('vectorizer') or self.vectorizers.get(model_name)
        
        # Векторизация текстов
        if vectorizer is not None:
            X = vectorizer.transform(texts)
        else:
            # Предполагаем, что texts уже векторизованы
            X = texts if isinstance(texts, np.ndarray) else np.array(texts)
        
        # Предсказания
        y_pred = model.predict(X)
        
        result = {'predictions': y_pred}
        
        # Вероятности
        if return_proba and hasattr(model, 'predict_proba'):
            y_proba = model.predict_proba(X)
            result['probabilities'] = y_proba
        
        return result
    
    def predict_transformer(
        self,
        model_name: str,
        texts: List[str],
        batch_size: int = 32,
        max_length: int = 512
    ) -> Dict[str, np.ndarray]:
        """
        Предсказание с помощью трансформерной модели.
        
        Args:
            model_name: Имя загруженной модели
            texts: Список текстов для классификации
            batch_size: Размер батча
            max_length: Максимальная длина последовательности
            
        Returns:
            Dict с предсказаниями и вероятностями
        """
        if not PYTORCH_AVAILABLE:
            raise ImportError("PyTorch необходим для предсказания нейросетевых моделей")
        
        if model_name not in self.loaded_models:
            raise ValueError(f"Модель {model_name} не загружена")
        
        model_info = self.loaded_models[model_name]
        model = model_info['model']
        tokenizer = model_info.get('tokenizer') or self.tokenizers.get(model_name)
        device = model_info.get('device', 'cpu')
        
        if tokenizer is None:
            raise ValueError(f"Токенизатор для модели {model_name} не найден")
        
        model.eval()
        all_predictions = []
        all_probabilities = []
        
        # Батч-обработка
        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i:i+batch_size]
            
            # Токенизация
            inputs = tokenizer(
                batch_texts,
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors='pt'
            ).to(device)
            
            # Предсказание
            with torch.no_grad():
                outputs = model(**inputs)
                logits = outputs.logits
            
            # Вероятности через softmax
            probs = torch.softmax(logits, dim=-1).cpu().numpy()
            preds = np.argmax(probs, axis=-1)
            
            all_predictions.extend(preds)
            all_probabilities.append(probs)
        
        return {
            'predictions': np.array(all_predictions),
            'probabilities': np.vstack(all_probabilities)
        }
    
    def predict(
        self,
        model_name: str,
        texts: List[str],
        **kwargs
    ) -> Dict[str, np.ndarray]:
        """
        Универсальный метод предсказания для любой загруженной модели.
        
        Args:
            model_name: Имя загруженной модели
            texts: Список текстов для классификации
            **kwargs: Дополнительные параметры
            
        Returns:
            Dict с предсказаниями и вероятностями
        """
        if model_name not in self.loaded_models:
            raise ValueError(f"Модель {model_name} не загружена")
        
        model_info = self.loaded_models[model_name]
        
        if model_info['type'] == 'classical':
            return self.predict_classical(model_name, texts, **kwargs)
        elif model_info['type'] == 'neural':
            return self.predict_transformer(model_name, texts, **kwargs)
        else:
            raise ValueError(f"Неизвестный тип модели: {model_info['type']}")
    
    def list_loaded_models(self) -> pd.DataFrame:
        """Возвращает список загруженных моделей."""
        if not self.loaded_models:
            return pd.DataFrame(columns=['name', 'type', 'model_class', 'path'])
        
        data = []
        for name, info in self.loaded_models.items():
            data.append({
                'name': name,
                'type': info['type'],
                'model_class': info['model_class'],
                'path': info.get('path', 'N/A')
            })
        
        return pd.DataFrame(data)


# ==================== MODEL METRICS ====================

class ModelMetrics:
    """
    Класс для вычисления метрик загруженных моделей.
    """
    
    def __init__(self):
        self.results = {}
    
    def compute_metrics(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        y_proba: Optional[np.ndarray] = None,
        class_names: Optional[List[str]] = None
    ) -> Dict[str, Any]:
        """
        Вычисление полного набора метрик для модели.
        
        Args:
            y_true: Истинные метки
            y_pred: Предсказанные метки
            y_proba: Вероятности предсказаний (опционально)
            class_names: Названия классов
            
        Returns:
            Dict с метриками
        """
        metrics = {
            'accuracy': accuracy_score(y_true, y_pred),
            'precision_weighted': precision_score(y_true, y_pred, average='weighted', zero_division=0),
            'recall_weighted': recall_score(y_true, y_pred, average='weighted', zero_division=0),
            'f1_weighted': f1_score(y_true, y_pred, average='weighted', zero_division=0),
            'precision_macro': precision_score(y_true, y_pred, average='macro', zero_division=0),
            'recall_macro': recall_score(y_true, y_pred, average='macro', zero_division=0),
            'f1_macro': f1_score(y_true, y_pred, average='macro', zero_division=0),
        }
        
        # ROC-AUC если есть вероятности
        if y_proba is not None:
            try:
                n_classes = len(np.unique(y_true))
                if n_classes == 2:
                    y_score = y_proba[:, 1] if len(y_proba.shape) > 1 else y_proba
                    metrics['roc_auc'] = roc_auc_score(y_true, y_score)
                else:
                    metrics['roc_auc_weighted'] = roc_auc_score(
                        y_true, y_proba, multi_class='ovr', average='weighted'
                    )
                    metrics['roc_auc_macro'] = roc_auc_score(
                        y_true, y_proba, multi_class='ovr', average='macro'
                    )
            except Exception as e:
                print(f"[WARNING] Не удалось вычислить ROC-AUC: {e}")
        
        # Матрица ошибок
        metrics['confusion_matrix'] = confusion_matrix(y_true, y_pred)
        
        # Classification report
        if class_names is None:
            class_names = [f"Класс {i}" for i in range(len(np.unique(y_true)))]
        metrics['classification_report'] = classification_report(
            y_true, y_pred, target_names=class_names, output_dict=True, zero_division=0
        )
        
        return metrics
    
    def evaluate_model(
        self,
        loader: ModelLoader,
        model_name: str,
        texts: List[str],
        y_true: np.ndarray,
        class_names: Optional[List[str]] = None,
        **predict_kwargs
    ) -> Dict[str, Any]:
        """
        Полная оценка загруженной модели на тестовых данных.
        
        Args:
            loader: ModelLoader с загруженной моделью
            model_name: Имя модели
            texts: Тексты для оценки
            y_true: Истинные метки
            class_names: Названия классов
            **predict_kwargs: Дополнительные параметры для предсказания
            
        Returns:
            Dict с результатами оценки
        """
        # Получение предсказаний
        predictions = loader.predict(model_name, texts, **predict_kwargs)
        y_pred = predictions['predictions']
        y_proba = predictions.get('probabilities')
        
        # Вычисление метрик
        metrics = self.compute_metrics(y_true, y_pred, y_proba, class_names)
        
        # Сохранение результатов
        result = {
            'model_name': model_name,
            'model_type': loader.loaded_models[model_name]['type'],
            'y_true': y_true,
            'y_pred': y_pred,
            'y_proba': y_proba,
            'metrics': metrics,
            'n_samples': len(y_true)
        }
        
        self.results[model_name] = result
        return result
    
    def get_metrics_summary(self, model_name: str) -> pd.DataFrame:
        """Получение сводки метрик для модели."""
        if model_name not in self.results:
            raise ValueError(f"Результаты для модели {model_name} не найдены")
        
        metrics = self.results[model_name]['metrics']
        
        # Фильтруем только числовые метрики
        summary = {}
        for key, value in metrics.items():
            if isinstance(value, (int, float)):
                summary[key] = value
        
        return pd.DataFrame([summary])


# ==================== MODEL COMPARISON ====================

class ClassicalVsNeuralComparison:
    """
    Класс для сравнения классических и нейросетевых моделей.
    
    Позволяет загрузить несколько моделей разных типов, 
    оценить их на одних данных и сравнить результаты.
    """
    
    def __init__(self):
        self.loader = ModelLoader()
        self.metrics_calculator = ModelMetrics()
        self.comparison_results = {}
    
    def add_classical_model(
        self,
        model_path: str,
        vectorizer_path: Optional[str] = None,
        model_name: Optional[str] = None
    ):
        """Добавить классическую модель для сравнения."""
        return self.loader.load_classical_model(model_path, vectorizer_path, model_name)
    
    def add_transformer_model(
        self,
        model_path: str,
        tokenizer_path: Optional[str] = None,
        model_name: Optional[str] = None,
        device: Optional[str] = None
    ):
        """Добавить нейросетевую модель для сравнения."""
        return self.loader.load_transformer_model(model_path, tokenizer_path, model_name, device)
    
    def evaluate_all(
        self,
        texts: List[str],
        y_true: np.ndarray,
        class_names: Optional[List[str]] = None,
        verbose: bool = True
    ) -> Dict[str, Dict[str, Any]]:
        """
        Оценить все загруженные модели на одних данных.
        
        Args:
            texts: Тексты для классификации
            y_true: Истинные метки
            class_names: Названия классов
            verbose: Выводить информацию о процессе
            
        Returns:
            Dict с результатами для каждой модели
        """
        results = {}
        
        for model_name, model_info in self.loader.loaded_models.items():
            if verbose:
                print(f"\n[INFO] Оценка модели: {model_name} ({model_info['type']})")
            
            try:
                result = self.metrics_calculator.evaluate_model(
                    self.loader, model_name, texts, y_true, class_names
                )
                results[model_name] = result
                
                if verbose:
                    metrics = result['metrics']
                    print(f"  Accuracy: {metrics['accuracy']:.4f}")
                    print(f"  F1 (weighted): {metrics['f1_weighted']:.4f}")
                    if 'roc_auc' in metrics:
                        print(f"  ROC-AUC: {metrics['roc_auc']:.4f}")
                        
            except Exception as e:
                print(f"[ERROR] Ошибка при оценке {model_name}: {e}")
                results[model_name] = {'error': str(e)}
        
        self.comparison_results = results
        return results
    
    def get_comparison_table(
        self,
        metrics: List[str] = ['accuracy', 'precision_weighted', 'recall_weighted', 'f1_weighted']
    ) -> pd.DataFrame:
        """
        Получить таблицу сравнения моделей.
        
        Args:
            metrics: Список метрик для включения в таблицу
            
        Returns:
            DataFrame с таблицей сравнения
        """
        if not self.comparison_results:
            raise ValueError("Сначала выполните evaluate_all()")
        
        rows = []
        for model_name, result in self.comparison_results.items():
            if 'error' in result:
                continue
            
            model_info = self.loader.loaded_models[model_name]
            row = {
                'Модель': model_name,
                'Тип': 'Классическая' if model_info['type'] == 'classical' else 'Нейросетевая',
                'Класс модели': model_info['model_class']
            }
            
            for metric in metrics:
                if metric in result['metrics']:
                    row[metric] = result['metrics'][metric]
            
            rows.append(row)
        
        df = pd.DataFrame(rows)
        
        # Сортировка по F1 если есть
        if 'f1_weighted' in df.columns:
            df = df.sort_values('f1_weighted', ascending=False)
        
        return df
    
    def get_results_for_interpreter(self) -> Dict[str, Dict[str, Any]]:
        """
        Подготовить результаты для использования в ModelInterpreter.compare_models()
        
        Returns:
            Dict в формате, ожидаемом ModelInterpreter
        """
        interpreter_format = {}
        
        for model_name, result in self.comparison_results.items():
            if 'error' in result:
                continue
            
            interpreter_format[model_name] = {
                'y_true': result['y_true'],
                'y_pred': result['y_pred'],
                'y_proba': result.get('y_proba')
            }
        
        return interpreter_format
    
    def visualize_comparison(
        self,
        use_plotly: bool = True,
        include_roc: bool = True,
        include_pr: bool = True
    ) -> Dict[str, Any]:
        """
        Визуализация сравнения моделей.
        
        Args:
            use_plotly: Использовать plotly для визуализации
            include_roc: Включить ROC кривые
            include_pr: Включить PR кривые
            
        Returns:
            Dict с фигурами визуализаций
        """
        interpreter = ModelInterpreter()
        figures = {}
        
        # Таблица сравнения
        comparison_df = self.get_comparison_table()
        figures['comparison_table'] = comparison_df
        
        # Барплот сравнения метрик
        figures['metrics_bar'] = interpreter.visualize_model_comparison(
            comparison_df, 
            title="Сравнение классических и нейросетевых моделей",
            use_plotly=use_plotly
        )
        
        # Подготовка данных для ROC/PR
        models_results = self.get_results_for_interpreter()
        
        if include_roc:
            figures['roc_curves'] = interpreter.compare_roc_curves(
                models_results,
                title="Сравнение ROC-кривых: классические vs нейросетевые",
                use_plotly=use_plotly
            )
        
        if include_pr:
            figures['pr_curves'] = interpreter.compare_pr_curves(
                models_results,
                title="Сравнение PR-кривых: классические vs нейросетевые",
                use_plotly=use_plotly
            )
        
        return figures
    
    def print_summary(self):
        """Вывести сводку сравнения моделей."""
        print("\n" + "="*70)
        print("СВОДКА СРАВНЕНИЯ МОДЕЛЕЙ")
        print("="*70)
        
        if not self.comparison_results:
            print("Нет результатов для отображения. Сначала выполните evaluate_all()")
            return
        
        comparison_df = self.get_comparison_table()
        print("\n" + comparison_df.to_string(index=False))
        
        # Лучшие модели по типам
        classical = comparison_df[comparison_df['Тип'] == 'Классическая']
        neural = comparison_df[comparison_df['Тип'] == 'Нейросетевая']
        
        if 'f1_weighted' in comparison_df.columns:
            print("\n" + "-"*50)
            if not classical.empty:
                best_classical = classical.loc[classical['f1_weighted'].idxmax()]
                print(f"Лучшая классическая модель: {best_classical['Модель']} (F1={best_classical['f1_weighted']:.4f})")
            
            if not neural.empty:
                best_neural = neural.loc[neural['f1_weighted'].idxmax()]
                print(f"Лучшая нейросетевая модель: {best_neural['Модель']} (F1={best_neural['f1_weighted']:.4f})")
            
            if not classical.empty and not neural.empty:
                overall_best = comparison_df.loc[comparison_df['f1_weighted'].idxmax()]
                print(f"\nЛучшая общая модель: {overall_best['Модель']} ({overall_best['Тип']}, F1={overall_best['f1_weighted']:.4f})")


class ModelInterpreter:
    """
    Класс для интерпретации моделей классификации текста.
    Поддерживает классические ML модели, нейросети и трансформеры.
    """
    
    def __init__(self):
        self.results = {}
        
    # ==================== SHAP/LIME ====================
    
    def explain_with_shap(
        self,
        model,
        X: np.ndarray,
        feature_names: Optional[List[str]] = None,
        sample_indices: Optional[List[int]] = None,
        num_samples: int = 100,
        top_k: int = 20
    ) -> Dict[str, Any]:
        """
        SHAP объяснения для модели.
        
        Args:
            model: Обученная sklearn-совместимая модель
            X: Матрица признаков
            feature_names: Названия признаков
            sample_indices: Индексы примеров для объяснения
            num_samples: Количество примеров для бэкграунда
            top_k: Количество топ признаков
            
        Returns:
            Dict с SHAP значениями и визуализациями
        """
        if not SHAP_AVAILABLE:
            raise ImportError("SHAP не установлен. Установите: pip install shap")
        
        if issparse(X):
            X = X.toarray()
        
        # Выбор подмножества для бэкграунда
        background_size = min(num_samples, len(X))
        background_indices = np.random.choice(len(X), background_size, replace=False)
        X_background = X[background_indices]
        
        # Выбор примеров для объяснения
        if sample_indices is None:
            sample_indices = list(range(min(10, len(X))))
        X_explain = X[sample_indices]
        
        # Создание explainer
        try:
            if hasattr(model, 'predict_proba'):
                explainer = shap.KernelExplainer(model.predict_proba, X_background)
            else:
                explainer = shap.KernelExplainer(model.predict, X_background)
            shap_values = explainer.shap_values(X_explain)
        except Exception as e:
            # Попробуем TreeExplainer для древесных моделей
            try:
                explainer = shap.TreeExplainer(model)
                shap_values = explainer.shap_values(X_explain)
            except:
                # Попробуем LinearExplainer
                try:
                    explainer = shap.LinearExplainer(model, X_background)
                    shap_values = explainer.shap_values(X_explain)
                except:
                    raise ValueError(f"Не удалось создать SHAP explainer: {e}")
        
        # Обработка результатов
        if isinstance(shap_values, list):
            # Многоклассовая классификация
            shap_values_combined = np.abs(shap_values[0]).mean(axis=0) if len(shap_values) > 0 else shap_values
        else:
            shap_values_combined = np.abs(shap_values).mean(axis=0)
        
        # Топ признаки
        top_indices = np.argsort(shap_values_combined)[-top_k:][::-1]
        
        if feature_names is None:
            feature_names = [f"Feature_{i}" for i in range(len(shap_values_combined))]
        
        top_features = pd.DataFrame({
            'feature': [feature_names[i] for i in top_indices],
            'shap_value': shap_values_combined[top_indices]
        })
        
        return {
            'shap_values': shap_values,
            'explainer': explainer,
            'top_features': top_features,
            'sample_indices': sample_indices
        }
    
    def explain_with_lime(
        self,
        model,
        texts: List[str],
        predict_fn: Optional[Callable] = None,
        class_names: Optional[List[str]] = None,
        sample_indices: Optional[List[int]] = None,
        num_features: int = 20,
        num_samples: int = 5000
    ) -> Dict[str, Any]:
        """
        LIME объяснения для текстовой модели.
        
        Args:
            model: Модель с методом predict_proba
            texts: Список текстов
            predict_fn: Функция предсказания (если модель требует векторизацию)
            class_names: Названия классов
            sample_indices: Индексы примеров для объяснения
            num_features: Количество признаков в объяснении
            num_samples: Количество сэмплов для LIME
            
        Returns:
            Dict с LIME объяснениями
        """
        if not LIME_AVAILABLE:
            raise ImportError("LIME не установлен. Установите: pip install lime")
        
        if sample_indices is None:
            sample_indices = list(range(min(5, len(texts))))
        
        if class_names is None:
            class_names = ['Класс 0', 'Класс 1']
        
        explainer = LimeTextExplainer(class_names=class_names)
        
        explanations = []
        for idx in sample_indices:
            text = texts[idx]
            
            if predict_fn is not None:
                exp = explainer.explain_instance(
                    text,
                    predict_fn,
                    num_features=num_features,
                    num_samples=num_samples
                )
            else:
                exp = explainer.explain_instance(
                    text,
                    model.predict_proba,
                    num_features=num_features,
                    num_samples=num_samples
                )
            
            explanations.append({
                'index': idx,
                'text': text,
                'explanation': exp,
                'features': exp.as_list()
            })
        
        return {
            'explainer': explainer,
            'explanations': explanations
        }
    
    # ==================== ATTENTION VISUALIZATION ====================
    
    def extract_attention_weights_birnn(
        self,
        model,
        X_padded: np.ndarray,
        layer_name: str = 'attention'
    ) -> np.ndarray:
        """
        Извлекает веса внимания из BiRNN+Attention модели (Keras/TensorFlow).
        
        Args:
            model: Обученная Keras модель с attention
            X_padded: Паддированные последовательности
            layer_name: Имя слоя attention
            
        Returns:
            Матрица весов внимания [n_samples, seq_length]
        """
        try:
            from tensorflow import keras
            
            # Находим слой attention по типу
            attention_layer = None
            for layer in model.layers:
                if 'softmax' in layer.name.lower() or 'attention' in layer.name.lower():
                    attention_layer = layer
                    break
            
            if attention_layer is None:
                raise ValueError("Слой attention не найден в модели")
            
            # Создаём промежуточную модель
            attention_model = keras.Model(
                inputs=model.input,
                outputs=attention_layer.output
            )
            
            attention_weights = attention_model.predict(X_padded)
            
            # Если вывод многомерный, усредняем
            if len(attention_weights.shape) > 2:
                attention_weights = attention_weights.mean(axis=-1)
            
            return attention_weights
            
        except Exception as e:
            print(f"[WARNING] Ошибка извлечения attention: {e}")
            return None
    
    def extract_transformer_attention(
        self,
        model,
        tokenizer,
        texts: List[str],
        layer_idx: int = -1,
        head_idx: Optional[int] = None
    ) -> List[Dict[str, Any]]:
        """
        Извлекает карты внимания из трансформерной модели.
        
        Args:
            model: HuggingFace трансформер
            tokenizer: Токенизатор
            texts: Список текстов
            layer_idx: Индекс слоя (по умолчанию последний)
            head_idx: Индекс головы внимания (None = усреднение по всем)
            
        Returns:
            Список словарей с attention для каждого текста
        """
        if not TRANSFORMERS_AVAILABLE or not PYTORCH_AVAILABLE:
            raise ImportError("Transformers и PyTorch необходимы для извлечения attention")
        
        model.eval()
        device = next(model.parameters()).device
        
        results = []
        
        for text in texts:
            # Токенизация
            inputs = tokenizer(
                text,
                return_tensors="pt",
                truncation=True,
                max_length=512,
                padding=True
            ).to(device)
            
            # Получение attention
            with torch.no_grad():
                outputs = model(**inputs, output_attentions=True)
            
            attentions = outputs.attentions  # Tuple of [batch, heads, seq_len, seq_len]
            
            # Выбор слоя
            attention = attentions[layer_idx][0]  # [heads, seq_len, seq_len]
            
            # Усреднение или выбор конкретной головы
            if head_idx is not None:
                attention = attention[head_idx]  # [seq_len, seq_len]
            else:
                attention = attention.mean(dim=0)  # [seq_len, seq_len]
            
            # Получаем токены
            tokens = tokenizer.convert_ids_to_tokens(inputs['input_ids'][0])
            
            # Вычисляем важность каждого токена (сумма внимания к нему)
            token_importance = attention.sum(dim=0).cpu().numpy()
            
            results.append({
                'text': text,
                'tokens': tokens,
                'attention_matrix': attention.cpu().numpy(),
                'token_importance': token_importance
            })
        
        return results
    
    def visualize_attention_heatmap(
        self,
        tokens: List[str],
        attention_weights: np.ndarray,
        title: str = "Attention Heatmap",
        figsize: Tuple[int, int] = (12, 8),
        use_plotly: bool = True
    ):
        """
        Визуализирует тепловую карту внимания.
        
        Args:
            tokens: Список токенов
            attention_weights: Веса внимания [seq_len] или [seq_len, seq_len]
            title: Заголовок графика
            figsize: Размер фигуры для matplotlib
            use_plotly: Использовать plotly вместо matplotlib
            
        Returns:
            Figure (plotly или matplotlib)
        """
        if len(attention_weights.shape) == 1:
            # 1D attention - bar chart
            if use_plotly and PLOTLY_AVAILABLE:
                fig = px.bar(
                    x=tokens,
                    y=attention_weights,
                    title=title,
                    labels={'x': 'Токен', 'y': 'Вес внимания'}
                )
                fig.update_layout(xaxis_tickangle=-45)
                return fig
            elif MATPLOTLIB_AVAILABLE:
                fig, ax = plt.subplots(figsize=figsize)
                ax.bar(range(len(tokens)), attention_weights)
                ax.set_xticks(range(len(tokens)))
                ax.set_xticklabels(tokens, rotation=45, ha='right')
                ax.set_ylabel('Вес внимания')
                ax.set_title(title)
                plt.tight_layout()
                return fig
        else:
            # 2D attention matrix - heatmap
            if use_plotly and PLOTLY_AVAILABLE:
                fig = px.imshow(
                    attention_weights,
                    x=tokens,
                    y=tokens,
                    color_continuous_scale='Blues',
                    title=title,
                    labels={'color': 'Attention'}
                )
                fig.update_xaxes(tickangle=-45)
                return fig
            elif MATPLOTLIB_AVAILABLE:
                fig, ax = plt.subplots(figsize=figsize)
                sns.heatmap(
                    attention_weights,
                    xticklabels=tokens,
                    yticklabels=tokens,
                    cmap='Blues',
                    ax=ax
                )
                ax.set_title(title)
                plt.tight_layout()
                return fig
        
        return None
    
    def visualize_word_influence(
        self,
        text: str,
        tokens: List[str],
        importance_scores: np.ndarray,
        title: str = "Влияние слов на классификацию"
    ):
        """
        Создаёт HTML визуализацию с подсветкой слов по важности.
        
        Args:
            text: Исходный текст
            tokens: Токены
            importance_scores: Оценки важности (нормализованные)
            title: Заголовок
            
        Returns:
            HTML строка с подсвеченным текстом
        """
        # Нормализация оценок в [0, 1]
        scores_norm = (importance_scores - importance_scores.min()) / (importance_scores.max() - importance_scores.min() + 1e-10)
        
        # Создание HTML
        html_parts = [f"<h4>{title}</h4><p>"]
        
        for token, score in zip(tokens, scores_norm):
            # Цвет от белого до красного
            red = int(255 * score)
            green = int(255 * (1 - score))
            color = f"rgb({red}, {green}, 150)"
            opacity = 0.3 + 0.7 * score
            
            html_parts.append(
                f'<span style="background-color: {color}; opacity: {opacity}; '
                f'padding: 2px 4px; margin: 1px; border-radius: 3px;">{token}</span> '
            )
        
        html_parts.append("</p>")
        
        return "".join(html_parts)
    
    # ==================== ERROR ANALYSIS ====================
    
    def analyze_errors(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        texts: List[str],
        y_pred_proba: Optional[np.ndarray] = None,
        class_names: Optional[List[str]] = None,
        top_k: int = 20
    ) -> Dict[str, Any]:
        """
        Подробный анализ ошибок классификации.
        
        Args:
            y_true: Истинные метки
            y_pred: Предсказанные метки
            texts: Тексты
            y_pred_proba: Вероятности предсказаний
            class_names: Названия классов
            top_k: Количество примеров для отображения
            
        Returns:
            Dict с анализом ошибок
        """
        # Находим индексы ошибок
        error_mask = y_true != y_pred
        error_indices = np.where(error_mask)[0]
        
        if class_names is None:
            unique_classes = np.unique(np.concatenate([y_true, y_pred]))
            class_names = [f"Класс {c}" for c in unique_classes]
        
        # Создаём DataFrame с ошибками
        errors_data = []
        for idx in error_indices[:top_k]:
            error_info = {
                'index': idx,
                'text': texts[idx][:300] + ('...' if len(texts[idx]) > 300 else ''),
                'true_label': class_names[int(y_true[idx])] if isinstance(y_true[idx], (int, np.integer)) else y_true[idx],
                'predicted_label': class_names[int(y_pred[idx])] if isinstance(y_pred[idx], (int, np.integer)) else y_pred[idx],
            }
            
            if y_pred_proba is not None:
                error_info['confidence'] = y_pred_proba[idx].max()
                error_info['true_class_prob'] = y_pred_proba[idx][int(y_true[idx])]
            
            errors_data.append(error_info)
        
        errors_df = pd.DataFrame(errors_data)
        
        # Статистика по типам ошибок
        error_types = []
        for idx in error_indices:
            error_types.append((
                class_names[int(y_true[idx])],
                class_names[int(y_pred[idx])]
            ))
        
        error_stats = pd.DataFrame(error_types, columns=['true', 'predicted'])
        error_counts = error_stats.groupby(['true', 'predicted']).size().reset_index(name='count')
        error_counts = error_counts.sort_values('count', ascending=False)
        
        # Матрица ошибок
        cm = confusion_matrix(y_true, y_pred)
        
        # Метрики
        metrics = {
            'accuracy': accuracy_score(y_true, y_pred),
            'precision': precision_score(y_true, y_pred, average='weighted', zero_division=0),
            'recall': recall_score(y_true, y_pred, average='weighted', zero_division=0),
            'f1': f1_score(y_true, y_pred, average='weighted', zero_division=0),
            'total_errors': len(error_indices),
            'error_rate': len(error_indices) / len(y_true)
        }
        
        # Самые частые типы ошибок
        most_common_errors = error_counts.head(10).to_dict('records')
        
        return {
            'errors_df': errors_df,
            'error_counts': error_counts,
            'confusion_matrix': cm,
            'metrics': metrics,
            'most_common_errors': most_common_errors,
            'class_names': class_names
        }
    
    def visualize_confusion_matrix(
        self,
        cm: np.ndarray,
        class_names: List[str],
        normalize: bool = False,
        title: str = "Матрица ошибок",
        use_plotly: bool = True
    ):
        """
        Визуализирует матрицу ошибок.
        """
        if normalize:
            cm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
        
        if use_plotly and PLOTLY_AVAILABLE:
            fig = px.imshow(
                cm,
                x=class_names,
                y=class_names,
                color_continuous_scale='Blues',
                title=title,
                labels={'x': 'Предсказанный', 'y': 'Истинный', 'color': 'Количество'}
            )
            fig.update_xaxes(tickangle=-45)
            return fig
        elif MATPLOTLIB_AVAILABLE:
            fig, ax = plt.subplots(figsize=(10, 8))
            sns.heatmap(
                cm,
                annot=True,
                fmt='.2f' if normalize else 'd',
                xticklabels=class_names,
                yticklabels=class_names,
                cmap='Blues',
                ax=ax
            )
            ax.set_xlabel('Предсказанный')
            ax.set_ylabel('Истинный')
            ax.set_title(title)
            plt.tight_layout()
            return fig
        
        return None
    
    # ==================== ROC & PR CURVES ====================
    
    def compute_roc_curves(
        self,
        y_true: np.ndarray,
        y_pred_proba: np.ndarray,
        class_names: Optional[List[str]] = None
    ) -> Dict[str, Any]:
        """
        Вычисляет ROC кривые для всех классов.
        
        Args:
            y_true: Истинные метки
            y_pred_proba: Вероятности предсказаний [n_samples, n_classes]
            class_names: Названия классов
            
        Returns:
            Dict с ROC данными для каждого класса
        """
        n_classes = y_pred_proba.shape[1] if len(y_pred_proba.shape) > 1 else 2
        
        if class_names is None:
            class_names = [f"Класс {i}" for i in range(n_classes)]
        
        roc_data = {}
        
        if n_classes == 2:
            # Бинарная классификация
            y_score = y_pred_proba[:, 1] if len(y_pred_proba.shape) > 1 else y_pred_proba
            fpr, tpr, thresholds = roc_curve(y_true, y_score)
            roc_auc = auc(fpr, tpr)
            
            roc_data['binary'] = {
                'fpr': fpr,
                'tpr': tpr,
                'thresholds': thresholds,
                'auc': roc_auc,
                'class_name': class_names[1]
            }
        else:
            # Многоклассовая - One-vs-Rest
            from sklearn.preprocessing import label_binarize
            y_true_bin = label_binarize(y_true, classes=range(n_classes))
            
            for i in range(n_classes):
                fpr, tpr, thresholds = roc_curve(y_true_bin[:, i], y_pred_proba[:, i])
                roc_auc = auc(fpr, tpr)
                
                roc_data[class_names[i]] = {
                    'fpr': fpr,
                    'tpr': tpr,
                    'thresholds': thresholds,
                    'auc': roc_auc,
                    'class_name': class_names[i]
                }
        
        # Macro-average ROC
        try:
            if n_classes > 2:
                macro_auc = roc_auc_score(y_true, y_pred_proba, multi_class='ovr', average='macro')
            else:
                y_score = y_pred_proba[:, 1] if len(y_pred_proba.shape) > 1 else y_pred_proba
                macro_auc = roc_auc_score(y_true, y_score)
            roc_data['macro_auc'] = macro_auc
        except:
            roc_data['macro_auc'] = None
        
        return roc_data
    
    def compute_pr_curves(
        self,
        y_true: np.ndarray,
        y_pred_proba: np.ndarray,
        class_names: Optional[List[str]] = None
    ) -> Dict[str, Any]:
        """
        Вычисляет Precision-Recall кривые для всех классов.
        """
        n_classes = y_pred_proba.shape[1] if len(y_pred_proba.shape) > 1 else 2
        
        if class_names is None:
            class_names = [f"Класс {i}" for i in range(n_classes)]
        
        pr_data = {}
        
        if n_classes == 2:
            y_score = y_pred_proba[:, 1] if len(y_pred_proba.shape) > 1 else y_pred_proba
            precision, recall, thresholds = precision_recall_curve(y_true, y_score)
            pr_auc = average_precision_score(y_true, y_score)
            
            pr_data['binary'] = {
                'precision': precision,
                'recall': recall,
                'thresholds': thresholds,
                'auc': pr_auc,
                'class_name': class_names[1]
            }
        else:
            from sklearn.preprocessing import label_binarize
            y_true_bin = label_binarize(y_true, classes=range(n_classes))
            
            for i in range(n_classes):
                precision, recall, thresholds = precision_recall_curve(y_true_bin[:, i], y_pred_proba[:, i])
                pr_auc = average_precision_score(y_true_bin[:, i], y_pred_proba[:, i])
                
                pr_data[class_names[i]] = {
                    'precision': precision,
                    'recall': recall,
                    'thresholds': thresholds,
                    'auc': pr_auc,
                    'class_name': class_names[i]
                }
        
        return pr_data
    
    def visualize_roc_curves(
        self,
        roc_data: Dict[str, Any],
        title: str = "ROC Кривые",
        use_plotly: bool = True
    ):
        """
        Визуализирует ROC кривые.
        """
        if use_plotly and PLOTLY_AVAILABLE:
            fig = go.Figure()
            
            for key, data in roc_data.items():
                if key == 'macro_auc':
                    continue
                
                fig.add_trace(go.Scatter(
                    x=data['fpr'],
                    y=data['tpr'],
                    mode='lines',
                    name=f"{data['class_name']} (AUC = {data['auc']:.3f})"
                ))
            
            # Диагональ
            fig.add_trace(go.Scatter(
                x=[0, 1],
                y=[0, 1],
                mode='lines',
                name='Случайный классификатор',
                line=dict(dash='dash', color='gray')
            ))
            
            fig.update_layout(
                title=title,
                xaxis_title='False Positive Rate',
                yaxis_title='True Positive Rate',
                height=500,
                showlegend=True
            )
            
            return fig
        elif MATPLOTLIB_AVAILABLE:
            fig, ax = plt.subplots(figsize=(10, 8))
            
            for key, data in roc_data.items():
                if key == 'macro_auc':
                    continue
                ax.plot(data['fpr'], data['tpr'], 
                       label=f"{data['class_name']} (AUC = {data['auc']:.3f})")
            
            ax.plot([0, 1], [0, 1], 'k--', label='Случайный классификатор')
            ax.set_xlabel('False Positive Rate')
            ax.set_ylabel('True Positive Rate')
            ax.set_title(title)
            ax.legend()
            plt.tight_layout()
            return fig
        
        return None
    
    def visualize_pr_curves(
        self,
        pr_data: Dict[str, Any],
        title: str = "Precision-Recall Кривые",
        use_plotly: bool = True
    ):
        """
        Визуализирует Precision-Recall кривые.
        """
        if use_plotly and PLOTLY_AVAILABLE:
            fig = go.Figure()
            
            for key, data in pr_data.items():
                fig.add_trace(go.Scatter(
                    x=data['recall'],
                    y=data['precision'],
                    mode='lines',
                    name=f"{data['class_name']} (AP = {data['auc']:.3f})"
                ))
            
            fig.update_layout(
                title=title,
                xaxis_title='Recall',
                yaxis_title='Precision',
                height=500,
                showlegend=True
            )
            
            return fig
        elif MATPLOTLIB_AVAILABLE:
            fig, ax = plt.subplots(figsize=(10, 8))
            
            for key, data in pr_data.items():
                ax.plot(data['recall'], data['precision'],
                       label=f"{data['class_name']} (AP = {data['auc']:.3f})")
            
            ax.set_xlabel('Recall')
            ax.set_ylabel('Precision')
            ax.set_title(title)
            ax.legend()
            plt.tight_layout()
            return fig
        
        return None
    
    # ==================== MODEL COMPARISON ====================
    
    def compare_models(
        self,
        models_results: Dict[str, Dict[str, Any]],
        metrics: List[str] = ['accuracy', 'precision', 'recall', 'f1', 'roc_auc']
    ) -> pd.DataFrame:
        """
        Создаёт таблицу сравнения моделей.
        
        Args:
            models_results: Словарь {model_name: {'y_true': ..., 'y_pred': ..., 'y_proba': ...}}
            metrics: Список метрик для сравнения
            
        Returns:
            DataFrame с таблицей сравнения
        """
        comparison = []
        
        for model_name, results in models_results.items():
            y_true = results['y_true']
            y_pred = results['y_pred']
            y_proba = results.get('y_proba')
            
            row = {'Модель': model_name}
            
            if 'accuracy' in metrics:
                row['Accuracy'] = accuracy_score(y_true, y_pred)
            if 'precision' in metrics:
                row['Precision'] = precision_score(y_true, y_pred, average='weighted', zero_division=0)
            if 'recall' in metrics:
                row['Recall'] = recall_score(y_true, y_pred, average='weighted', zero_division=0)
            if 'f1' in metrics:
                row['F1-score'] = f1_score(y_true, y_pred, average='weighted', zero_division=0)
            
            if 'roc_auc' in metrics and y_proba is not None:
                try:
                    n_classes = len(np.unique(y_true))
                    if n_classes == 2:
                        y_score = y_proba[:, 1] if len(y_proba.shape) > 1 else y_proba
                        row['ROC-AUC'] = roc_auc_score(y_true, y_score)
                    else:
                        row['ROC-AUC'] = roc_auc_score(y_true, y_proba, multi_class='ovr', average='weighted')
                except:
                    row['ROC-AUC'] = None
            
            comparison.append(row)
        
        df = pd.DataFrame(comparison)
        
        # Сортировка по F1 если есть
        if 'F1-score' in df.columns:
            df = df.sort_values('F1-score', ascending=False)
        
        return df
    
    def visualize_model_comparison(
        self,
        comparison_df: pd.DataFrame,
        title: str = "Сравнение моделей",
        use_plotly: bool = True
    ):
        """
        Визуализирует сравнение моделей.
        """
        metrics_cols = [col for col in comparison_df.columns if col != 'Модель']
        
        if use_plotly and PLOTLY_AVAILABLE:
            fig = go.Figure()
            
            for metric in metrics_cols:
                if comparison_df[metric].notna().any():
                    fig.add_trace(go.Bar(
                        name=metric,
                        x=comparison_df['Модель'],
                        y=comparison_df[metric]
                    ))
            
            fig.update_layout(
                title=title,
                barmode='group',
                xaxis_tickangle=-45,
                height=500,
                yaxis_range=[0, 1]
            )
            
            return fig
        elif MATPLOTLIB_AVAILABLE:
            fig, ax = plt.subplots(figsize=(12, 6))
            
            x = np.arange(len(comparison_df))
            width = 0.8 / len(metrics_cols)
            
            for i, metric in enumerate(metrics_cols):
                if comparison_df[metric].notna().any():
                    offset = (i - len(metrics_cols)/2) * width
                    ax.bar(x + offset, comparison_df[metric], width, label=metric)
            
            ax.set_ylabel('Значение')
            ax.set_title(title)
            ax.set_xticks(x)
            ax.set_xticklabels(comparison_df['Модель'], rotation=45, ha='right')
            ax.legend()
            ax.set_ylim(0, 1)
            plt.tight_layout()
            return fig
        
        return None
    
    def compare_roc_curves(
        self,
        models_results: Dict[str, Dict[str, Any]],
        title: str = "Сравнение ROC-кривых моделей",
        use_plotly: bool = True
    ):
        """
        Сравнение ROC кривых нескольких моделей на одном графике.
        """
        if use_plotly and PLOTLY_AVAILABLE:
            fig = go.Figure()
            
            colors = px.colors.qualitative.Set1
            
            for i, (model_name, results) in enumerate(models_results.items()):
                y_true = results['y_true']
                y_proba = results.get('y_proba')
                
                if y_proba is None:
                    continue
                
                try:
                    n_classes = len(np.unique(y_true))
                    if n_classes == 2:
                        y_score = y_proba[:, 1] if len(y_proba.shape) > 1 else y_proba
                        fpr, tpr, _ = roc_curve(y_true, y_score)
                        roc_auc = auc(fpr, tpr)
                        
                        fig.add_trace(go.Scatter(
                            x=fpr,
                            y=tpr,
                            mode='lines',
                            name=f"{model_name} (AUC = {roc_auc:.3f})",
                            line=dict(color=colors[i % len(colors)])
                        ))
                except Exception as e:
                    print(f"[WARNING] Ошибка ROC для {model_name}: {e}")
            
            # Диагональ
            fig.add_trace(go.Scatter(
                x=[0, 1],
                y=[0, 1],
                mode='lines',
                name='Случайный классификатор',
                line=dict(dash='dash', color='gray')
            ))
            
            fig.update_layout(
                title=title,
                xaxis_title='False Positive Rate',
                yaxis_title='True Positive Rate',
                height=500
            )
            
            return fig
        
        return None
    
    def compare_pr_curves(
        self,
        models_results: Dict[str, Dict[str, Any]],
        title: str = "Сравнение Precision-Recall кривых моделей",
        use_plotly: bool = True
    ):
        """
        Сравнение PR кривых нескольких моделей на одном графике.
        """
        if use_plotly and PLOTLY_AVAILABLE:
            fig = go.Figure()
            
            colors = px.colors.qualitative.Set1
            
            for i, (model_name, results) in enumerate(models_results.items()):
                y_true = results['y_true']
                y_proba = results.get('y_proba')
                
                if y_proba is None:
                    continue
                
                try:
                    n_classes = len(np.unique(y_true))
                    if n_classes == 2:
                        y_score = y_proba[:, 1] if len(y_proba.shape) > 1 else y_proba
                        precision, recall, _ = precision_recall_curve(y_true, y_score)
                        pr_auc = average_precision_score(y_true, y_score)
                        
                        fig.add_trace(go.Scatter(
                            x=recall,
                            y=precision,
                            mode='lines',
                            name=f"{model_name} (AP = {pr_auc:.3f})",
                            line=dict(color=colors[i % len(colors)])
                        ))
                except Exception as e:
                    print(f"[WARNING] Ошибка PR для {model_name}: {e}")
            
            fig.update_layout(
                title=title,
                xaxis_title='Recall',
                yaxis_title='Precision',
                height=500
            )
            
            return fig
        
        return None


# ==================== HELPER FUNCTIONS ====================

def quick_model_analysis(
    model,
    X_test: np.ndarray,
    y_test: np.ndarray,
    texts: Optional[List[str]] = None,
    feature_names: Optional[List[str]] = None,
    class_names: Optional[List[str]] = None
) -> Dict[str, Any]:
    """
    Быстрый комплексный анализ модели.
    
    Args:
        model: Обученная модель
        X_test: Тестовые признаки
        y_test: Тестовые метки
        texts: Тексты (опционально)
        feature_names: Названия признаков
        class_names: Названия классов
        
    Returns:
        Dict со всеми результатами анализа
    """
    interpreter = ModelInterpreter()
    results = {}
    
    # Предсказания
    y_pred = model.predict(X_test)
    y_pred_proba = None
    if hasattr(model, 'predict_proba'):
        y_pred_proba = model.predict_proba(X_test)
    
    # Метрики
    results['metrics'] = {
        'accuracy': accuracy_score(y_test, y_pred),
        'precision': precision_score(y_test, y_pred, average='weighted', zero_division=0),
        'recall': recall_score(y_test, y_pred, average='weighted', zero_division=0),
        'f1': f1_score(y_test, y_pred, average='weighted', zero_division=0)
    }
    
    # ROC/PR curves
    if y_pred_proba is not None:
        results['roc_data'] = interpreter.compute_roc_curves(y_test, y_pred_proba, class_names)
        results['pr_data'] = interpreter.compute_pr_curves(y_test, y_pred_proba, class_names)
        results['roc_fig'] = interpreter.visualize_roc_curves(results['roc_data'])
        results['pr_fig'] = interpreter.visualize_pr_curves(results['pr_data'])
    
    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    results['confusion_matrix'] = cm
    
    if class_names is None:
        class_names = [f"Класс {i}" for i in range(len(np.unique(y_test)))]
    results['cm_fig'] = interpreter.visualize_confusion_matrix(cm, class_names)
    
    # Error analysis
    if texts is not None:
        results['error_analysis'] = interpreter.analyze_errors(
            y_test, y_pred, texts, y_pred_proba, class_names
        )
    
    return results


def main():
    """Демонстрация работы модуля."""
    print("="*60)
    print("МОДУЛЬ ИНТЕРПРЕТАЦИИ МОДЕЛЕЙ")
    print("="*60)
    
    print("\nДоступные компоненты:")
    print(f"  SHAP: {'✅' if SHAP_AVAILABLE else '❌'}")
    print(f"  LIME: {'✅' if LIME_AVAILABLE else '❌'}")
    print(f"  Plotly: {'✅' if PLOTLY_AVAILABLE else '❌'}")
    print(f"  Matplotlib: {'✅' if MATPLOTLIB_AVAILABLE else '❌'}")
    print(f"  PyTorch: {'✅' if PYTORCH_AVAILABLE else '❌'}")
    print(f"  Transformers: {'✅' if TRANSFORMERS_AVAILABLE else '❌'}")
    print(f"  Joblib: {'✅' if JOBLIB_AVAILABLE else '❌'}")
    
    print("\n" + "="*60)
    print("ЗАГРУЗКА И СРАВНЕНИЕ МОДЕЛЕЙ")
    print("="*60)
    print("""
    from model_interpretation import (
        ModelLoader, ModelMetrics, ClassicalVsNeuralComparison
    )
    
    # === Способ 1: Отдельная загрузка и оценка ===
    
    # Загрузка классической модели
    loader = ModelLoader()
    loader.load_classical_model(
        'models/logreg.pkl',
        vectorizer_path='models/tfidf.pkl',
        model_name='LogisticRegression'
    )
    
    # Загрузка нейросетевой модели (только применение, БЕЗ обучения)
    loader.load_transformer_model(
        'hf_models/rubert-tiny-sentiment',
        model_name='RuBERT-Sentiment'
    )
    
    # Получение предсказаний
    texts = ["Отличный товар!", "Ужасное качество"]
    predictions = loader.predict('LogisticRegression', texts)
    
    # Вычисление метрик
    metrics_calc = ModelMetrics()
    results = metrics_calc.evaluate_model(loader, 'LogisticRegression', texts, y_true)
    print(results['metrics'])
    
    # === Способ 2: Сравнение классических и нейросетевых моделей ===
    
    comparison = ClassicalVsNeuralComparison()
    
    # Добавляем классические модели
    comparison.add_classical_model('models/logreg.pkl', 'models/tfidf.pkl', 'LogReg')
    comparison.add_classical_model('models/svm.pkl', 'models/tfidf.pkl', 'SVM')
    comparison.add_classical_model('models/rf.pkl', 'models/tfidf.pkl', 'RandomForest')
    
    # Добавляем нейросетевые модели (только загрузка и применение!)
    comparison.add_transformer_model('hf_models/rubert-tiny', model_name='RuBERT-Tiny')
    comparison.add_transformer_model('hf_models/xlm-roberta', model_name='XLM-RoBERTa')
    
    # Оценка всех моделей на одних данных
    results = comparison.evaluate_all(test_texts, y_test, class_names=['Negative', 'Positive'])
    
    # Таблица сравнения
    comparison_df = comparison.get_comparison_table()
    print(comparison_df)
    
    # Визуализация (ROC, PR, барплоты)
    figures = comparison.visualize_comparison(use_plotly=True)
    
    # Сводка
    comparison.print_summary()
    """)
    
    print("\n" + "="*60)
    print("ИНТЕРПРЕТАЦИЯ МОДЕЛЕЙ")
    print("="*60)
    print("""
    from model_interpretation import ModelInterpreter, quick_model_analysis
    
    interpreter = ModelInterpreter()
    
    # Анализ ошибок
    error_analysis = interpreter.analyze_errors(y_true, y_pred, texts)
    print(error_analysis['errors_df'])
    
    # SHAP объяснения (для классических моделей)
    shap_result = interpreter.explain_with_shap(model, X_test, feature_names)
    print(shap_result['top_features'])
    
    # LIME объяснения (для текстовых моделей)
    lime_result = interpreter.explain_with_lime(model, texts, predict_fn=predict_fn)
    
    # ROC кривые
    roc_data = interpreter.compute_roc_curves(y_true, y_pred_proba)
    fig = interpreter.visualize_roc_curves(roc_data)
    
    # Сравнение моделей на одном графике
    models_results = {
        'LogReg': {'y_true': y_test, 'y_pred': lr_pred, 'y_proba': lr_proba},
        'SVM': {'y_true': y_test, 'y_pred': svm_pred, 'y_proba': svm_proba},
        'RuBERT': {'y_true': y_test, 'y_pred': bert_pred, 'y_proba': bert_proba},
    }
    comparison_df = interpreter.compare_models(models_results)
    fig = interpreter.visualize_model_comparison(comparison_df)
    
    # Сравнение ROC-кривых всех моделей
    fig = interpreter.compare_roc_curves(models_results)
    
    # Быстрый анализ одной модели
    results = quick_model_analysis(model, X_test, y_test, texts, feature_names)
    """)


if __name__ == "__main__":
    main()

