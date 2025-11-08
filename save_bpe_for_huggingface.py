"""
Скрипт для сохранения обученной BPE модели в формате Hugging Face

Использование:
    python save_bpe_for_huggingface.py --vocab_size 32000 --output_dir bpe_tokenizer_32000
"""

import argparse
import json
import os
from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.trainers import BpeTrainer
from tokenizers.pre_tokenizers import Whitespace
from typing import Optional

def load_texts_from_jsonl(file_path: str, max_texts: Optional[int] = None):
    """Загрузка текстов из JSONL файла"""
    texts = []
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            for i, line in enumerate(f):
                if max_texts and i >= max_texts:
                    break
                if line.strip():
                    article = json.loads(line)
                    if 'text' in article and article['text'].strip():
                        texts.append(article['text'])
        print(f"Загружено {len(texts)} текстов из {file_path}")
        return texts
    except Exception as e:
        print(f"Ошибка загрузки файла {file_path}: {e}")
        return []

def train_bpe(texts, vocab_size: int = 32000, min_frequency: int = 2) -> Tokenizer:
    """Обучение BPE модели"""
    print(f"Обучение BPE модели (vocab_size={vocab_size}, min_frequency={min_frequency})...")
    
    tokenizer = Tokenizer(BPE(unk_token="[UNK]"))
    tokenizer.pre_tokenizer = Whitespace()
    
    trainer = BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=min_frequency,
        special_tokens=["[UNK]", "<NUM>", "<URL>", "<EMAIL>"]
    )
    
    tokenizer.train_from_iterator(texts, trainer)
    print(f"✅ Модель обучена. Размер словаря: {len(tokenizer.get_vocab())}")
    return tokenizer

def save_bpe_for_huggingface(tokenizer: Tokenizer, output_dir: str, 
                              model_name: str = "bpe-tokenizer",
                              vocab_size: Optional[int] = None,
                              description: str = "BPE tokenizer trained on Russian corpus") -> bool:
    """
    Сохранение BPE токенизатора в формате Hugging Face
    
    Args:
        tokenizer: Обученный токенизатор
        output_dir: Директория для сохранения файлов
        model_name: Имя модели
        vocab_size: Размер словаря (опционально)
        description: Описание модели
        
    Returns:
        True если сохранение успешно, False иначе
    """
    try:
        # Создаем директорию если не существует
        os.makedirs(output_dir, exist_ok=True)
        
        # Сохраняем модель BPE в формате Hugging Face
        # Это создаст vocab.json и merges.txt
        tokenizer.model.save(output_dir)
        
        # Получаем размер словаря если не указан
        if vocab_size is None:
            vocab_size = len(tokenizer.get_vocab())
        
        # Создаем tokenizer_config.json
        tokenizer_config = {
            "tokenizer_class": "PreTrainedTokenizerFast",
            "auto_map": {
                "AutoTokenizer": ["tokenizers.Tokenizer", None]
            },
            "model_type": "bpe",
            "vocab_size": vocab_size,
            "unk_token": "[UNK]",
            "special_tokens": {
                "unk_token": "[UNK]",
                "additional_special_tokens": ["<NUM>", "<URL>", "<EMAIL>"]
            },
            "model_max_length": 512,
            "padding_side": "right",
            "truncation_side": "right",
            "clean_up_tokenization_spaces": True
        }
        
        config_path = os.path.join(output_dir, "tokenizer_config.json")
        with open(config_path, 'w', encoding='utf-8') as f:
            json.dump(tokenizer_config, f, indent=2, ensure_ascii=False)
        
        # Создаем README.md для модели
        readme_content = f"""---
license: mit
language:
- ru
tags:
- tokenizer
- bpe
- russian
- nlp
---

# {model_name}

## Описание

{description}

## Параметры модели

- **Тип модели**: BPE (Byte Pair Encoding)
- **Размер словаря**: {vocab_size}
- **Язык**: Русский
- **Специальные токены**: `[UNK]`, `<NUM>`, `<URL>`, `<EMAIL>`

## Использование

```python
from tokenizers import Tokenizer

# Загрузка токенизатора напрямую
tokenizer = Tokenizer.from_file("vocab.json")

# Или через transformers
from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("{model_name}")
```

## Пример использования

```python
from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("{model_name}")

text = "Пример текста для токенизации"
tokens = tokenizer.tokenize(text)
print(tokens)

# Или для получения IDs
input_ids = tokenizer.encode(text)
print(input_ids)
```

## Файлы модели

- `vocab.json` - словарь токенов
- `merges.txt` - правила слияния BPE
- `tokenizer_config.json` - конфигурация токенизатора

## Автор

Обучено на корпусе RIA.ru

## Лицензия

MIT
"""
        
        readme_path = os.path.join(output_dir, "README.md")
        with open(readme_path, 'w', encoding='utf-8') as f:
            f.write(readme_content)
        
        print(f"\n✅ Модель успешно сохранена в {output_dir}")
        print(f"   - vocab.json")
        print(f"   - merges.txt")
        print(f"   - tokenizer_config.json")
        print(f"   - README.md")
        print(f"\n📖 Следуйте инструкциям в HUGGINGFACE_PUBLISH_GUIDE.md для публикации")
        
        return True
        
    except Exception as e:
        print(f"❌ Ошибка при сохранении модели: {e}")
        import traceback
        traceback.print_exc()
        return False

def main():
    parser = argparse.ArgumentParser(description='Сохранение BPE модели для Hugging Face')
    parser.add_argument('--vocab_size', type=int, default=32000, 
                       help='Размер словаря (по умолчанию: 32000)')
    parser.add_argument('--min_frequency', type=int, default=2,
                       help='Минимальная частота токена (по умолчанию: 2)')
    parser.add_argument('--output_dir', type=str, default=None,
                       help='Директория для сохранения (по умолчанию: bpe_tokenizer_<vocab_size>)')
    parser.add_argument('--model_name', type=str, default=None,
                       help='Имя модели (по умолчанию: bpe-tokenizer-ru-<vocab_size>)')
    parser.add_argument('--data_file', type=str, default=None,
                       help='Путь к JSONL файлу с данными (по умолчанию: ищет ria_ru_corpus_advanced_cleaned.jsonl)')
    parser.add_argument('--max_texts', type=int, default=None,
                       help='Максимальное количество текстов для обучения (по умолчанию: все)')
    
    args = parser.parse_args()
    
    # Определяем файл с данными
    if args.data_file:
        data_file = args.data_file
    else:
        # Пытаемся найти файл автоматически
        if os.path.exists('ria_ru_corpus_advanced_cleaned.jsonl'):
            data_file = 'ria_ru_corpus_advanced_cleaned.jsonl'
        elif os.path.exists('ria_ru_corpus_cleaned.jsonl'):
            data_file = 'ria_ru_corpus_cleaned.jsonl'
        elif os.path.exists('ria_ru_corpus.jsonl'):
            data_file = 'ria_ru_corpus.jsonl'
        else:
            print("❌ Не найден файл с данными. Укажите --data_file")
            return
    
    # Загружаем тексты
    print(f"Загрузка данных из {data_file}...")
    texts = load_texts_from_jsonl(data_file, args.max_texts)
    
    if not texts:
        print("❌ Не удалось загрузить тексты")
        return
    
    # Обучаем модель
    tokenizer = train_bpe(texts, args.vocab_size, args.min_frequency)
    
    # Определяем имя выходной директории и модели
    output_dir = args.output_dir or f"bpe_tokenizer_{args.vocab_size}"
    model_name = args.model_name or f"bpe-tokenizer-ru-{args.vocab_size}"
    
    # Сохраняем модель
    description = f"BPE tokenizer trained on Russian RIA.ru corpus with vocabulary size {args.vocab_size}"
    save_bpe_for_huggingface(
        tokenizer=tokenizer,
        output_dir=output_dir,
        model_name=model_name,
        vocab_size=args.vocab_size,
        description=description
    )

if __name__ == "__main__":
    main()

