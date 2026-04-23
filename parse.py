import os
import random
import shutil
from pathlib import Path

def reduce_dataset_size(
    source_folder: str,
    target_folder: str,
    max_per_subfolder: int = 10,  # Сколько фото брать из каждой подкатегории
    image_extensions: list = ['.jpg', '.jpeg', '.png']
):
    """
    Сокращает датасет, беря случайные фото из каждой подпапки.
    :param source_folder: Папка с подкатегориями (например, "original_food")
    :param target_folder: Куда сохранить сокращенный датасет (например, "dataset/food")
    :param max_per_subfolder: Макс. фото из одной подкатегории
    """
    source = Path(source_folder)
    target = Path(target_folder)
    target.mkdir(parents=True, exist_ok=True)
    
    total_files = 0
    for subfolder in source.iterdir():
        if not subfolder.is_dir():
            continue
            
        # Собираем фото в подпапке
        images = [
            f for f in subfolder.iterdir()
            if f.suffix.lower() in image_extensions
        ]
        
        # Выбираем случайные фото (макс. max_per_subfolder)
        selected = random.sample(images, min(max_per_subfolder, len(images)))
        
        # Копируем в целевую папку
        for img in selected:
            new_name = f"{subfolder.name}_{img.name}"  # Чтобы избежать дубликатов
            shutil.copy(str(img), str(target / new_name))
            total_files += 1
    
    print(f"Готово! Скопировано {total_files} файлов в {target}.")

# --- ИСПОЛЬЗОВАНИЕ ---
if __name__ == "__main__":
    # SOURCE = "original_food/images"  # Папка с 101 подкатегорией (оставьте оригинал)
    # TARGET = "dataset/train/food"   # Папка для сокращенного датасета
    # MAX_PER_SUBFOLDER = 10    # Берем по 10 фото из каждой подкатегории
    SOURCE = "original_document"  # Папка с 101 подкатегорией (оставьте оригинал)
    TARGET = "dataset/train/document"   # Папка для сокращенного датасета
    MAX_PER_SUBFOLDER = 55    # Берем по 50 фото из каждой подкатегории
    reduce_dataset_size(SOURCE, TARGET, MAX_PER_SUBFOLDER)