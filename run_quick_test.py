"""
Скрипт для запуска быстрого теста из корня проекта
"""

if __name__ == "__main__":
    from vector_models.quick_test_embeddings import quick_test
    import time
    
    start_time = time.time()
    quick_test()
    total_time = time.time() - start_time
    print(f"\nВремя выполнения теста: {total_time:.2f} сек ({total_time/60:.2f} мин)")

