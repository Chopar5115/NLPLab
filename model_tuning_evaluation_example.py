"""
Пример использования модуля настройки и оценки моделей
"""

import numpy as np
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from model_tuning_evaluation import (
    CrossValidator,
    HyperparameterTuner,
    ModelEvaluator,
    Regularizer,
    ModelTuningEvaluator
)

# Генерация синтетических данных
print("=" * 60)
print("Пример использования модуля настройки и оценки моделей")
print("=" * 60)

X, y = make_classification(
    n_samples=1000,
    n_features=20,
    n_informative=10,
    n_redundant=10,
    n_classes=3,
    random_state=42
)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"\nРазмер обучающей выборки: {X_train.shape}")
print(f"Размер тестовой выборки: {X_test.shape}")
print(f"Количество классов: {len(np.unique(y))}")

# ==================== 1. КРОСС-ВАЛИДАЦИЯ ====================
print("\n" + "=" * 60)
print("1. КРОСС-ВАЛИДАЦИЯ")
print("=" * 60)

# Stratified K-Fold
print("\n--- Stratified K-Fold ---")
cv_stratified = CrossValidator(cv_type='stratified', n_splits=5, random_state=42)
cv_results = cv_stratified.cross_validate(
    RandomForestClassifier(n_estimators=50, random_state=42),
    X_train, y_train,
    scoring=['accuracy', 'f1_macro', 'roc_auc_ovr']
)
print(f"Accuracy (mean): {cv_results['test_accuracy'].mean():.4f} (+/- {cv_results['test_accuracy'].std() * 2:.4f})")
print(f"F1-macro (mean): {cv_results['test_f1_macro'].mean():.4f} (+/- {cv_results['test_f1_macro'].std() * 2:.4f})")

# K-Fold
print("\n--- K-Fold ---")
cv_kfold = CrossValidator(cv_type='kfold', n_splits=5, random_state=42)
cv_results_kfold = cv_kfold.cross_validate(
    RandomForestClassifier(n_estimators=50, random_state=42),
    X_train, y_train,
    scoring='accuracy'
)
print(f"Accuracy (mean): {cv_results_kfold['test_score'].mean():.4f} (+/- {cv_results_kfold['test_score'].std() * 2:.4f})")

# ==================== 2. ПОДБОР ГИПЕРПАРАМЕТРОВ ====================
print("\n" + "=" * 60)
print("2. ПОДБОР ГИПЕРПАРАМЕТРОВ")
print("=" * 60)

tuner = HyperparameterTuner(method='grid', random_state=42)

# Grid Search
print("\n--- Grid Search ---")
param_grid = {
    'n_estimators': [50, 100, 200],
    'max_depth': [5, 10, None],
    'min_samples_split': [2, 5, 10]
}

grid_results = tuner.grid_search(
    RandomForestClassifier(random_state=42),
    param_grid,
    X_train, y_train,
    cv=5,
    scoring='accuracy',
    n_jobs=-1
)

print(f"Лучшие параметры: {grid_results['best_params']}")
print(f"Лучший score: {grid_results['best_score']:.4f}")

# Random Search
print("\n--- Random Search ---")
tuner_random = HyperparameterTuner(method='random', random_state=42)
param_distributions = {
    'n_estimators': [50, 100, 200, 300],
    'max_depth': [5, 10, 15, 20, None],
    'min_samples_split': [2, 5, 10, 15]
}

random_results = tuner_random.random_search(
    RandomForestClassifier(random_state=42),
    param_distributions,
    X_train, y_train,
    n_iter=20,
    cv=5,
    scoring='accuracy',
    n_jobs=-1
)

print(f"Лучшие параметры: {random_results['best_params']}")
print(f"Лучший score: {random_results['best_score']:.4f}")

# Bayesian Optimization с Optuna (если доступно)
try:
    print("\n--- Bayesian Optimization (Optuna) ---")
    
    def create_rf(n_estimators, max_depth, min_samples_split):
        return RandomForestClassifier(
            n_estimators=int(n_estimators),
            max_depth=int(max_depth) if max_depth is not None else None,
            min_samples_split=int(min_samples_split),
            random_state=42
        )
    
    param_space = {
        'n_estimators': {'type': 'int', 'low': 50, 'high': 300, 'step': 50},
        'max_depth': {'type': 'int', 'low': 5, 'high': 20, 'step': 5},
        'min_samples_split': {'type': 'int', 'low': 2, 'high': 15, 'step': 1}
    }
    
    optuna_results = tuner.optuna_search(
        create_rf,
        param_space,
        X_train, y_train,
        cv=5,
        scoring='accuracy',
        n_trials=20
    )
    
    print(f"Лучшие параметры: {optuna_results['best_params']}")
    print(f"Лучший score: {optuna_results['best_score']:.4f}")
except Exception as e:
    print(f"Optuna недоступен: {e}")

# ==================== 3. РЕГУЛЯРИЗАЦИЯ ====================
print("\n" + "=" * 60)
print("3. РЕГУЛЯРИЗАЦИЯ")
print("=" * 60)

regularizer = Regularizer()

# L1 регуляризация для логистической регрессии
print("\n--- L1 регуляризация ---")
l1_params = regularizer.get_l1_regularizer(alpha=0.01)
print(f"Параметры L1: {l1_params}")

lr_l1 = LogisticRegression(**l1_params, random_state=42, solver='liblinear', max_iter=1000)
lr_l1.fit(X_train, y_train)
print(f"Accuracy с L1: {lr_l1.score(X_test, y_test):.4f}")

# L2 регуляризация для логистической регрессии
print("\n--- L2 регуляризация ---")
l2_params = regularizer.get_l2_regularizer(alpha=0.01)
print(f"Параметры L2: {l2_params}")

lr_l2 = LogisticRegression(**l2_params, random_state=42, max_iter=1000)
lr_l2.fit(X_train, y_train)
print(f"Accuracy с L2: {lr_l2.score(X_test, y_test):.4f}")

# ==================== 4. МЕТРИКИ ОЦЕНКИ ====================
print("\n" + "=" * 60)
print("4. МЕТРИКИ ОЦЕНКИ")
print("=" * 60)

evaluator = ModelEvaluator(average='weighted')

# Обучение модели для оценки
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Полная оценка модели
print("\n--- Полная оценка модели ---")
results = evaluator.evaluate_model(model, X_test, y_test)

print("\nМетрики:")
for metric, value in results['metrics'].items():
    if not np.isnan(value):
        print(f"  {metric}: {value:.4f}")

print("\nМатрица ошибок:")
print(results['confusion_matrix'])

print("\nОтчет о классификации:")
print(results['classification_report'])

# ==================== 5. КОМПЛЕКСНАЯ НАСТРОЙКА И ОЦЕНКА ====================
print("\n" + "=" * 60)
print("5. КОМПЛЕКСНАЯ НАСТРОЙКА И ОЦЕНКА")
print("=" * 60)

tuning_evaluator = ModelTuningEvaluator(random_state=42)

comprehensive_results = tuning_evaluator.tune_and_evaluate(
    RandomForestClassifier(random_state=42),
    X_train, y_train,
    X_test, y_test,
    cv_type='stratified',
    n_splits=5,
    tuning_method='grid',
    param_grid={
        'n_estimators': [50, 100],
        'max_depth': [5, 10]
    },
    scoring='accuracy'
)

print("\nРезультаты кросс-валидации:")
print(f"  Mean accuracy: {comprehensive_results['cv_results']['test_score'].mean():.4f}")

if comprehensive_results['tuning_results']:
    print("\nРезультаты подбора гиперпараметров:")
    print(f"  Лучшие параметры: {comprehensive_results['tuning_results']['best_params']}")
    print(f"  Лучший CV score: {comprehensive_results['tuning_results']['best_score']:.4f}")

if comprehensive_results['test_results']:
    print("\nРезультаты на тестовой выборке:")
    for metric, value in comprehensive_results['test_results']['metrics'].items():
        if not np.isnan(value):
            print(f"  {metric}: {value:.4f}")

print("\n" + "=" * 60)
print("Пример завершен!")
print("=" * 60)

