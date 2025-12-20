"""
Модуль для настройки гиперпараметров и всесторонней оценки качества моделей:
- Кросс-валидация: Stratified K-Fold, временное разделение, Group K-Fold
- Подбор гиперпараметров: Grid Search, Random Search, Bayesian Optimization
- Регуляризация: L1, L2, Dropout, Weight decay, Early Stopping, ReduceLROnPlateau
- Метрики оценки: Accuracy, Precision, Recall, F1-Score, ROC-AUC, PR-AUC, Log Loss
"""

import numpy as np
import pandas as pd
from typing import List, Dict, Tuple, Optional, Union, Any, Callable
from sklearn.model_selection import (
    StratifiedKFold, KFold, TimeSeriesSplit, GroupKFold,
    GridSearchCV, RandomizedSearchCV, cross_val_score, cross_validate
)
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, log_loss,
    confusion_matrix, classification_report,
    make_scorer, precision_recall_curve, roc_curve
)
from scipy.sparse import issparse, csr_matrix
import warnings
warnings.filterwarnings('ignore')

# Попытка импорта Optuna для Bayesian Optimization
try:
    import optuna
    from optuna.samplers import TPESampler, RandomSampler
    from optuna.pruners import MedianPruner, SuccessiveHalvingPruner
    OPTUNA_AVAILABLE = True
except ImportError:
    OPTUNA_AVAILABLE = False
    print("[WARNING] Optuna не установлен. Установите: pip install optuna")

# Попытка импорта Hyperopt для Bayesian Optimization
try:
    from hyperopt import hp, fmin, tpe, Trials, STATUS_OK
    from hyperopt.pyll.base import scope
    HYPEROPT_AVAILABLE = True
except ImportError:
    HYPEROPT_AVAILABLE = False
    print("[WARNING] Hyperopt не установлен. Установите: pip install hyperopt")

# Попытка импорта Wandb для экспериментов
try:
    import wandb
    WANDB_AVAILABLE = True
except ImportError:
    WANDB_AVAILABLE = False
    print("[WARNING] Wandb не установлен. Установите: pip install wandb")

# Попытка импорта TensorFlow/Keras для регуляризации нейросетей
try:
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers, models, optimizers, callbacks, regularizers
    TENSORFLOW_AVAILABLE = True
except ImportError:
    TENSORFLOW_AVAILABLE = False
    print("[WARNING] TensorFlow/Keras не установлен. Установите: pip install tensorflow")

# Попытка импорта PyTorch для регуляризации нейросетей
try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    PYTORCH_AVAILABLE = True
except ImportError:
    PYTORCH_AVAILABLE = False
    print("[WARNING] PyTorch не установлен. Установите: pip install torch")


class CrossValidator:
    """Класс для различных типов кросс-валидации"""
    
    def __init__(self, cv_type: str = 'stratified', n_splits: int = 5, random_state: int = 42):
        """
        Инициализация кросс-валидатора
        
        Args:
            cv_type: Тип кросс-валидации ('stratified', 'kfold', 'timeseries', 'group')
            n_splits: Количество фолдов
            random_state: Seed для воспроизводимости
        """
        self.cv_type = cv_type
        self.n_splits = n_splits
        self.random_state = random_state
        self.cv = self._create_cv()
    
    def _create_cv(self):
        """Создание объекта кросс-валидации"""
        if self.cv_type == 'stratified':
            return StratifiedKFold(n_splits=self.n_splits, shuffle=True, random_state=self.random_state)
        elif self.cv_type == 'kfold':
            return KFold(n_splits=self.n_splits, shuffle=True, random_state=self.random_state)
        elif self.cv_type == 'timeseries':
            return TimeSeriesSplit(n_splits=self.n_splits)
        elif self.cv_type == 'group':
            return GroupKFold(n_splits=self.n_splits)
        else:
            raise ValueError(f"Неизвестный тип кросс-валидации: {self.cv_type}")
    
    def split(self, X, y=None, groups=None):
        """Разделение данных на фолды"""
        if self.cv_type == 'timeseries':
            return self.cv.split(X, y)
        elif self.cv_type == 'group':
            if groups is None:
                raise ValueError("Для GroupKFold необходимо указать groups")
            return self.cv.split(X, y, groups)
        else:
            return self.cv.split(X, y)
    
    def cross_validate(
        self,
        estimator,
        X,
        y,
        groups=None,
        scoring: Union[str, List[str], Dict[str, Callable]] = 'accuracy',
        return_train_score: bool = False,
        n_jobs: int = -1
    ) -> Dict[str, np.ndarray]:
        """
        Выполнение кросс-валидации
        
        Args:
            estimator: Модель для оценки
            X: Признаки
            y: Метки
            groups: Группы для GroupKFold
            scoring: Метрики для оценки
            return_train_score: Возвращать ли оценки на обучающей выборке
            n_jobs: Количество параллельных процессов
            
        Returns:
            Словарь с результатами кросс-валидации
        """
        cv = self.cv if self.cv_type != 'group' else GroupKFold(n_splits=self.n_splits)
        
        if self.cv_type == 'group' and groups is None:
            raise ValueError("Для GroupKFold необходимо указать groups")
        
        if self.cv_type == 'group':
            cv_splits = list(cv.split(X, y, groups))
        elif self.cv_type == 'timeseries':
            cv_splits = list(cv.split(X, y))
        else:
            cv_splits = list(cv.split(X, y))
        
        return cross_validate(
            estimator, X, y,
            cv=cv_splits,
            scoring=scoring,
            return_train_score=return_train_score,
            n_jobs=n_jobs
        )


class HyperparameterTuner:
    """Класс для подбора гиперпараметров"""
    
    def __init__(self, method: str = 'grid', random_state: int = 42):
        """
        Инициализация тюнера гиперпараметров
        
        Args:
            method: Метод подбора ('grid', 'random', 'optuna', 'hyperopt')
            random_state: Seed для воспроизводимости
        """
        self.method = method
        self.random_state = random_state
        self.best_params_ = None
        self.best_score_ = None
        self.best_estimator_ = None
    
    def grid_search(
        self,
        estimator,
        param_grid: Dict[str, List],
        X,
        y,
        cv=5,
        scoring: str = 'accuracy',
        n_jobs: int = -1,
        verbose: int = 0
    ) -> Dict[str, Any]:
        """
        Grid Search - полный перебор всех комбинаций гиперпараметров
        
        Args:
            estimator: Базовый estimator
            param_grid: Словарь с параметрами и их значениями
            X: Признаки
            y: Метки
            cv: Количество фолдов или объект кросс-валидации
            scoring: Метрика для оценки
            n_jobs: Количество параллельных процессов
            verbose: Уровень детализации
            
        Returns:
            Словарь с результатами поиска
        """
        grid_search = GridSearchCV(
            estimator=estimator,
            param_grid=param_grid,
            cv=cv,
            scoring=scoring,
            n_jobs=n_jobs,
            verbose=verbose,
            return_train_score=True
        )
        
        grid_search.fit(X, y)
        
        self.best_params_ = grid_search.best_params_
        self.best_score_ = grid_search.best_score_
        self.best_estimator_ = grid_search.best_estimator_
        
        return {
            'best_params': grid_search.best_params_,
            'best_score': grid_search.best_score_,
            'best_estimator': grid_search.best_estimator_,
            'cv_results': grid_search.cv_results_,
            'grid_search': grid_search
        }
    
    def random_search(
        self,
        estimator,
        param_distributions: Dict[str, List],
        X,
        y,
        n_iter: int = 100,
        cv=5,
        scoring: str = 'accuracy',
        n_jobs: int = -1,
        verbose: int = 0,
        random_state: Optional[int] = None
    ) -> Dict[str, Any]:
        """
        Random Search - случайный поиск гиперпараметров
        
        Args:
            estimator: Базовый estimator
            param_distributions: Словарь с параметрами и их распределениями
            X: Признаки
            y: Метки
            n_iter: Количество итераций
            cv: Количество фолдов или объект кросс-валидации
            scoring: Метрика для оценки
            n_jobs: Количество параллельных процессов
            verbose: Уровень детализации
            random_state: Seed для воспроизводимости
            
        Returns:
            Словарь с результатами поиска
        """
        if random_state is None:
            random_state = self.random_state
        
        random_search = RandomizedSearchCV(
            estimator=estimator,
            param_distributions=param_distributions,
            n_iter=n_iter,
            cv=cv,
            scoring=scoring,
            n_jobs=n_jobs,
            verbose=verbose,
            random_state=random_state,
            return_train_score=True
        )
        
        random_search.fit(X, y)
        
        self.best_params_ = random_search.best_params_
        self.best_score_ = random_search.best_score_
        self.best_estimator_ = random_search.best_estimator_
        
        return {
            'best_params': random_search.best_params_,
            'best_score': random_search.best_score_,
            'best_estimator': random_search.best_estimator_,
            'cv_results': random_search.cv_results_,
            'random_search': random_search
        }
    
    def optuna_search(
        self,
        estimator_factory: Callable,
        param_space: Dict[str, Any],
        X,
        y,
        cv=5,
        scoring: str = 'accuracy',
        n_trials: int = 100,
        direction: str = 'maximize',
        study_name: Optional[str] = None,
        n_jobs: int = 1
    ) -> Dict[str, Any]:
        """
        Bayesian Optimization с использованием Optuna
        
        Args:
            estimator_factory: Функция, создающая estimator с параметрами
            param_space: Словарь с пространством параметров для Optuna
            X: Признаки
            y: Метки
            cv: Количество фолдов или объект кросс-валидации
            scoring: Метрика для оценки
            n_trials: Количество испытаний
            direction: Направление оптимизации ('maximize' или 'minimize')
            study_name: Имя исследования
            n_jobs: Количество параллельных процессов
            
        Returns:
            Словарь с результатами поиска
        """
        if not OPTUNA_AVAILABLE:
            raise ImportError("Optuna не установлен. Установите: pip install optuna")
        
        def objective(trial):
            # Предложение параметров из пространства
            params = {}
            for param_name, param_config in param_space.items():
                if isinstance(param_config, dict):
                    param_type = param_config.get('type', 'categorical')
                    
                    if param_type == 'categorical':
                        params[param_name] = trial.suggest_categorical(
                            param_name, param_config['choices']
                        )
                    elif param_type == 'int':
                        params[param_name] = trial.suggest_int(
                            param_name,
                            param_config['low'],
                            param_config['high'],
                            step=param_config.get('step', 1),
                            log=param_config.get('log', False)
                        )
                    elif param_type == 'float':
                        params[param_name] = trial.suggest_float(
                            param_name,
                            param_config['low'],
                            param_config['high'],
                            step=param_config.get('step', None),
                            log=param_config.get('log', False)
                        )
                else:
                    # Простой список - categorical
                    params[param_name] = trial.suggest_categorical(param_name, param_config)
            
            # Создание estimator с предложенными параметрами
            estimator = estimator_factory(**params)
            
            # Кросс-валидация
            cv_scores = cross_val_score(estimator, X, y, cv=cv, scoring=scoring, n_jobs=n_jobs)
            score = cv_scores.mean()
            
            return score
        
        # Создание исследования
        study = optuna.create_study(
            direction=direction,
            study_name=study_name,
            sampler=TPESampler(seed=self.random_state),
            pruner=MedianPruner()
        )
        
        # Оптимизация
        study.optimize(objective, n_trials=n_trials, n_jobs=n_jobs)
        
        # Получение лучших параметров
        self.best_params_ = study.best_params
        self.best_score_ = study.best_value
        
        # Обучение лучшей модели
        best_estimator = estimator_factory(**study.best_params)
        best_estimator.fit(X, y)
        self.best_estimator_ = best_estimator
        
        return {
            'best_params': study.best_params,
            'best_score': study.best_value,
            'best_estimator': best_estimator,
            'study': study,
            'trials': study.trials
        }
    
    def hyperopt_search(
        self,
        estimator_factory: Callable,
        param_space: Dict[str, Any],
        X,
        y,
        cv=5,
        scoring: str = 'accuracy',
        max_evals: int = 100
    ) -> Dict[str, Any]:
        """
        Bayesian Optimization с использованием Hyperopt
        
        Args:
            estimator_factory: Функция, создающая estimator с параметрами
            param_space: Словарь с пространством параметров для Hyperopt
            X: Признаки
            y: Метки
            cv: Количество фолдов или объект кросс-валидации
            scoring: Метрика для оценки
            max_evals: Максимальное количество оценок
            
        Returns:
            Словарь с результатами поиска
        """
        if not HYPEROPT_AVAILABLE:
            raise ImportError("Hyperopt не установлен. Установите: pip install hyperopt")
        
        def objective(params):
            # Создание estimator с предложенными параметрами
            estimator = estimator_factory(**params)
            
            # Кросс-валидация
            cv_scores = cross_val_score(estimator, X, y, cv=cv, scoring=scoring, n_jobs=-1)
            score = -cv_scores.mean()  # Hyperopt минимизирует, поэтому инвертируем
            
            return {'loss': score, 'status': STATUS_OK}
        
        # Оптимизация
        trials = Trials()
        best = fmin(
            fn=objective,
            space=param_space,
            algo=tpe.suggest,
            max_evals=max_evals,
            trials=trials,
            rstate=np.random.RandomState(self.random_state)
        )
        
        # Получение лучших параметров
        self.best_params_ = best
        self.best_score_ = -min([t['result']['loss'] for t in trials.trials])
        
        # Обучение лучшей модели
        best_estimator = estimator_factory(**best)
        best_estimator.fit(X, y)
        self.best_estimator_ = best_estimator
        
        return {
            'best_params': best,
            'best_score': self.best_score_,
            'best_estimator': best_estimator,
            'trials': trials
        }


class Regularizer:
    """Класс для применения различных методов регуляризации"""
    
    @staticmethod
    def get_l1_regularizer(alpha: float = 0.01):
        """L1 регуляризация (Lasso) для линейных моделей"""
        if TENSORFLOW_AVAILABLE:
            return regularizers.l1(alpha)
        else:
            return {'penalty': 'l1', 'C': 1.0 / alpha}
    
    @staticmethod
    def get_l2_regularizer(alpha: float = 0.01):
        """L2 регуляризация (Ridge) для линейных моделей"""
        if TENSORFLOW_AVAILABLE:
            return regularizers.l2(alpha)
        else:
            return {'penalty': 'l2', 'C': 1.0 / alpha}
    
    @staticmethod
    def get_elasticnet_regularizer(l1_alpha: float = 0.01, l2_alpha: float = 0.01):
        """ElasticNet регуляризация (комбинация L1 и L2)"""
        if TENSORFLOW_AVAILABLE:
            return regularizers.l1_l2(l1=l1_alpha, l2=l2_alpha)
        else:
            return {'penalty': 'elasticnet', 'l1_ratio': l1_alpha / (l1_alpha + l2_alpha)}
    
    @staticmethod
    def create_early_stopping(
        monitor: str = 'val_loss',
        patience: int = 5,
        restore_best_weights: bool = True,
        min_delta: float = 0.0
    ):
        """Early Stopping callback для нейросетей"""
        if not TENSORFLOW_AVAILABLE:
            raise ImportError("TensorFlow не установлен для Early Stopping")
        
        return callbacks.EarlyStopping(
            monitor=monitor,
            patience=patience,
            restore_best_weights=restore_best_weights,
            min_delta=min_delta,
            verbose=1
        )
    
    @staticmethod
    def create_reduce_lr_on_plateau(
        monitor: str = 'val_loss',
        factor: float = 0.5,
        patience: int = 3,
        min_lr: float = 1e-7
    ):
        """ReduceLROnPlateau callback для адаптивного снижения learning rate"""
        if not TENSORFLOW_AVAILABLE:
            raise ImportError("TensorFlow не установлен для ReduceLROnPlateau")
        
        return callbacks.ReduceLROnPlateau(
            monitor=monitor,
            factor=factor,
            patience=patience,
            min_lr=min_lr,
            verbose=1
        )
    
    @staticmethod
    def add_dropout_layer(rate: float = 0.5):
        """Создание Dropout слоя для нейросетей"""
        if not TENSORFLOW_AVAILABLE:
            raise ImportError("TensorFlow не установлен для Dropout")
        
        return layers.Dropout(rate=rate)
    
    @staticmethod
    def get_weight_decay_optimizer(
        optimizer_type: str = 'adam',
        learning_rate: float = 0.001,
        weight_decay: float = 0.0001
    ):
        """Создание оптимизатора с weight decay для трансформеров"""
        if not TENSORFLOW_AVAILABLE:
            raise ImportError("TensorFlow не установлен для weight decay")
        
        if optimizer_type.lower() == 'adam':
            return optimizers.Adam(learning_rate=learning_rate, weight_decay=weight_decay)
        elif optimizer_type.lower() == 'adamw':
            return optimizers.AdamW(learning_rate=learning_rate, weight_decay=weight_decay)
        elif optimizer_type.lower() == 'sgd':
            return optimizers.SGD(learning_rate=learning_rate, weight_decay=weight_decay)
        else:
            raise ValueError(f"Неизвестный тип оптимизатора: {optimizer_type}")


class ModelEvaluator:
    """Класс для всесторонней оценки качества моделей"""
    
    def __init__(self, average: str = 'weighted'):
        """
        Инициализация оценщика
        
        Args:
            average: Тип усреднения для метрик ('macro', 'micro', 'weighted', 'binary')
        """
        self.average = average
    
    def calculate_all_metrics(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        y_pred_proba: Optional[np.ndarray] = None,
        average: Optional[str] = None
    ) -> Dict[str, float]:
        """
        Вычисление всех метрик оценки
        
        Args:
            y_true: Истинные метки
            y_pred: Предсказанные метки
            y_pred_proba: Вероятности предсказаний (для ROC-AUC, PR-AUC, Log Loss)
            average: Тип усреднения (если None, используется self.average)
            
        Returns:
            Словарь с метриками
        """
        if average is None:
            average = self.average
        
        metrics = {}
        
        # Базовые метрики
        metrics['accuracy'] = accuracy_score(y_true, y_pred)
        metrics['precision'] = precision_score(y_true, y_pred, average=average, zero_division=0)
        metrics['recall'] = recall_score(y_true, y_pred, average=average, zero_division=0)
        metrics['f1'] = f1_score(y_true, y_pred, average=average, zero_division=0)
        
        # Макро и микро усреднение
        if len(np.unique(y_true)) > 2:  # Многоклассовая классификация
            metrics['precision_macro'] = precision_score(y_true, y_pred, average='macro', zero_division=0)
            metrics['recall_macro'] = recall_score(y_true, y_pred, average='macro', zero_division=0)
            metrics['f1_macro'] = f1_score(y_true, y_pred, average='macro', zero_division=0)
            
            metrics['precision_micro'] = precision_score(y_true, y_pred, average='micro', zero_division=0)
            metrics['recall_micro'] = recall_score(y_true, y_pred, average='micro', zero_division=0)
            metrics['f1_micro'] = f1_score(y_true, y_pred, average='micro', zero_division=0)
        
        # ROC-AUC и PR-AUC
        if y_pred_proba is not None:
            n_classes = len(np.unique(y_true))
            
            if n_classes == 2:
                # Бинарная классификация
                try:
                    metrics['roc_auc'] = roc_auc_score(y_true, y_pred_proba[:, 1] if y_pred_proba.ndim > 1 else y_pred_proba)
                    metrics['pr_auc'] = average_precision_score(y_true, y_pred_proba[:, 1] if y_pred_proba.ndim > 1 else y_pred_proba)
                except Exception as e:
                    metrics['roc_auc'] = np.nan
                    metrics['pr_auc'] = np.nan
                    print(f"[WARNING] Не удалось вычислить ROC-AUC/PR-AUC: {e}")
                
                # Log Loss
                try:
                    metrics['log_loss'] = log_loss(y_true, y_pred_proba)
                except Exception as e:
                    metrics['log_loss'] = np.nan
                    print(f"[WARNING] Не удалось вычислить Log Loss: {e}")
            else:
                # Многоклассовая классификация
                try:
                    metrics['roc_auc'] = roc_auc_score(y_true, y_pred_proba, multi_class='ovr', average=average)
                    metrics['roc_auc_macro'] = roc_auc_score(y_true, y_pred_proba, multi_class='ovr', average='macro')
                    metrics['roc_auc_micro'] = roc_auc_score(y_true, y_pred_proba, multi_class='ovr', average='micro')
                except Exception as e:
                    metrics['roc_auc'] = np.nan
                    metrics['roc_auc_macro'] = np.nan
                    metrics['roc_auc_micro'] = np.nan
                    print(f"[WARNING] Не удалось вычислить ROC-AUC: {e}")
                
                # Log Loss
                try:
                    metrics['log_loss'] = log_loss(y_true, y_pred_proba)
                except Exception as e:
                    metrics['log_loss'] = np.nan
                    print(f"[WARNING] Не удалось вычислить Log Loss: {e}")
        
        return metrics
    
    def get_confusion_matrix(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        normalize: bool = False
    ) -> np.ndarray:
        """
        Получение матрицы ошибок
        
        Args:
            y_true: Истинные метки
            y_pred: Предсказанные метки
            normalize: Нормализовать ли матрицу
            
        Returns:
            Матрица ошибок
        """
        cm = confusion_matrix(y_true, y_pred)
        if normalize:
            cm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
        return cm
    
    def get_classification_report(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        target_names: Optional[List[str]] = None
    ) -> str:
        """
        Получение детального отчета о классификации
        
        Args:
            y_true: Истинные метки
            y_pred: Предсказанные метки
            target_names: Названия классов
            
        Returns:
            Текстовый отчет
        """
        return classification_report(y_true, y_pred, target_names=target_names)
    
    def get_roc_curve(
        self,
        y_true: np.ndarray,
        y_pred_proba: np.ndarray,
        pos_label: int = 1
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Получение кривой ROC
        
        Args:
            y_true: Истинные метки
            y_pred_proba: Вероятности предсказаний
            pos_label: Метка положительного класса
            
        Returns:
            (fpr, tpr, thresholds)
        """
        if y_pred_proba.ndim > 1:
            y_scores = y_pred_proba[:, pos_label]
        else:
            y_scores = y_pred_proba
        
        fpr, tpr, thresholds = roc_curve(y_true, y_scores, pos_label=pos_label)
        return fpr, tpr, thresholds
    
    def get_pr_curve(
        self,
        y_true: np.ndarray,
        y_pred_proba: np.ndarray,
        pos_label: int = 1
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Получение кривой Precision-Recall
        
        Args:
            y_true: Истинные метки
            y_pred_proba: Вероятности предсказаний
            pos_label: Метка положительного класса
            
        Returns:
            (precision, recall)
        """
        if y_pred_proba.ndim > 1:
            y_scores = y_pred_proba[:, pos_label]
        else:
            y_scores = y_pred_proba
        
        precision, recall, _ = precision_recall_curve(y_true, y_scores, pos_label=pos_label)
        return precision, recall
    
    def evaluate_model(
        self,
        model,
        X_test: np.ndarray,
        y_test: np.ndarray,
        return_proba: bool = True
    ) -> Dict[str, Any]:
        """
        Полная оценка модели
        
        Args:
            model: Обученная модель
            X_test: Тестовые признаки
            y_test: Тестовые метки
            return_proba: Возвращать ли вероятности
            
        Returns:
            Словарь с результатами оценки
        """
        # Предсказания
        y_pred = model.predict(X_test)
        
        # Вероятности (если доступны)
        y_pred_proba = None
        if return_proba:
            try:
                if hasattr(model, 'predict_proba'):
                    y_pred_proba = model.predict_proba(X_test)
                elif hasattr(model, 'decision_function'):
                    decision_scores = model.decision_function(X_test)
                    # Преобразование в вероятности (для бинарной классификации)
                    if decision_scores.ndim == 1:
                        from scipy.special import expit
                        y_pred_proba = np.column_stack([1 - expit(decision_scores), expit(decision_scores)])
            except Exception as e:
                print(f"[WARNING] Не удалось получить вероятности: {e}")
        
        # Вычисление всех метрик
        metrics = self.calculate_all_metrics(y_test, y_pred, y_pred_proba)
        
        # Матрица ошибок
        cm = self.get_confusion_matrix(y_test, y_pred)
        cm_normalized = self.get_confusion_matrix(y_test, y_pred, normalize=True)
        
        # Отчет о классификации
        report = self.get_classification_report(y_test, y_pred)
        
        results = {
            'metrics': metrics,
            'confusion_matrix': cm,
            'confusion_matrix_normalized': cm_normalized,
            'classification_report': report,
            'predictions': y_pred,
            'probabilities': y_pred_proba
        }
        
        # Кривые ROC и PR (для бинарной классификации)
        if y_pred_proba is not None and len(np.unique(y_test)) == 2:
            try:
                fpr, tpr, _ = self.get_roc_curve(y_test, y_pred_proba)
                precision, recall = self.get_pr_curve(y_test, y_pred_proba)
                results['roc_curve'] = {'fpr': fpr, 'tpr': tpr}
                results['pr_curve'] = {'precision': precision, 'recall': recall}
            except Exception as e:
                print(f"[WARNING] Не удалось построить кривые: {e}")
        
        return results


class ModelTuningEvaluator:
    """Комплексный класс для настройки и оценки моделей"""
    
    def __init__(self, random_state: int = 42):
        """
        Инициализация комплексного оценщика
        
        Args:
            random_state: Seed для воспроизводимости
        """
        self.random_state = random_state
        self.cross_validator = None
        self.hyperparameter_tuner = None
        self.evaluator = ModelEvaluator()
        self.regularizer = Regularizer()
    
    def tune_and_evaluate(
        self,
        estimator,
        X,
        y,
        X_test: Optional[np.ndarray] = None,
        y_test: Optional[np.ndarray] = None,
        cv_type: str = 'stratified',
        n_splits: int = 5,
        tuning_method: str = 'grid',
        param_grid: Optional[Dict] = None,
        param_distributions: Optional[Dict] = None,
        param_space: Optional[Dict] = None,
        estimator_factory: Optional[Callable] = None,
        n_iter: int = 100,
        n_trials: int = 100,
        scoring: str = 'accuracy',
        groups: Optional[np.ndarray] = None,
        use_wandb: bool = False,
        wandb_project: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Комплексная настройка и оценка модели
        
        Args:
            estimator: Базовый estimator (используется для grid/random search)
            X: Обучающие признаки
            y: Обучающие метки
            X_test: Тестовые признаки (опционально)
            y_test: Тестовые метки (опционально)
            cv_type: Тип кросс-валидации
            n_splits: Количество фолдов
            tuning_method: Метод подбора гиперпараметров ('grid', 'random', 'optuna', 'hyperopt')
            param_grid: Сетка параметров для Grid Search
            param_distributions: Распределения параметров для Random Search
            param_space: Пространство параметров для Optuna/Hyperopt
            estimator_factory: Функция для создания estimator (для Optuna/Hyperopt)
            n_iter: Количество итераций для Random Search
            n_trials: Количество испытаний для Optuna/Hyperopt
            scoring: Метрика для оценки
            groups: Группы для GroupKFold
            use_wandb: Использовать ли Wandb для логирования
            wandb_project: Название проекта Wandb
            
        Returns:
            Словарь с результатами настройки и оценки
        """
        # Инициализация Wandb (если требуется)
        if use_wandb and WANDB_AVAILABLE:
            wandb.init(project=wandb_project or 'model_tuning', config={'random_state': self.random_state})
        
        # Кросс-валидация
        self.cross_validator = CrossValidator(cv_type=cv_type, n_splits=n_splits, random_state=self.random_state)
        cv_results = self.cross_validator.cross_validate(
            estimator, X, y, groups=groups, scoring=scoring
        )
        
        # Подбор гиперпараметров
        self.hyperparameter_tuner = HyperparameterTuner(method=tuning_method, random_state=self.random_state)
        
        if tuning_method == 'grid' and param_grid is not None:
            tuning_results = self.hyperparameter_tuner.grid_search(
                estimator, param_grid, X, y, cv=n_splits, scoring=scoring
            )
        elif tuning_method == 'random' and param_distributions is not None:
            tuning_results = self.hyperparameter_tuner.random_search(
                estimator, param_distributions, X, y, n_iter=n_iter, cv=n_splits, scoring=scoring
            )
        elif tuning_method == 'optuna' and param_space is not None and estimator_factory is not None:
            tuning_results = self.hyperparameter_tuner.optuna_search(
                estimator_factory, param_space, X, y, cv=n_splits, scoring=scoring, n_trials=n_trials
            )
        elif tuning_method == 'hyperopt' and param_space is not None and estimator_factory is not None:
            tuning_results = self.hyperparameter_tuner.hyperopt_search(
                estimator_factory, param_space, X, y, cv=n_splits, scoring=scoring, max_evals=n_trials
            )
        else:
            tuning_results = None
            print("[WARNING] Параметры для подбора гиперпараметров не указаны")
        
        # Оценка на тестовой выборке (если предоставлена)
        test_results = None
        if X_test is not None and y_test is not None:
            if tuning_results is not None:
                best_model = tuning_results['best_estimator']
            else:
                best_model = estimator
                best_model.fit(X, y)
            
            test_results = self.evaluator.evaluate_model(best_model, X_test, y_test)
        
        # Логирование в Wandb
        if use_wandb and WANDB_AVAILABLE:
            if tuning_results:
                wandb.log({
                    'best_cv_score': tuning_results['best_score'],
                    'best_params': tuning_results['best_params']
                })
            if test_results:
                wandb.log(test_results['metrics'])
            wandb.finish()
        
        return {
            'cv_results': cv_results,
            'tuning_results': tuning_results,
            'test_results': test_results,
            'best_model': tuning_results['best_estimator'] if tuning_results else estimator
        }

