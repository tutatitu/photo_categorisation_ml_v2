import os
import random
import shutil
from PIL import Image
import albumentations as A
import cv2
import numpy as np

# Пути
BASE_DIR = "."
RAW_TRAIN_DIR = os.path.join(BASE_DIR, "dataset\\train")
BALANCED_DIR = os.path.join(BASE_DIR, "balanced_dataset")

# Целевое количество изображений на класс
TARGET_COUNT = 500

# Аугментация для малых классов
aug_pipeline = A.Compose([
    A.HorizontalFlip(p=0.5),
    A.Rotate(limit=10, p=0.3),
    A.RandomBrightnessContrast(p=0.2),
    A.GaussNoise(p=0.1),
    A.Resize(256, 256)
])

def augment_images(src_dir, dest_dir, current_count):
    """Аугментация для классов с недостатком изображений"""
    os.makedirs(dest_dir, exist_ok=True)
    
    # Копируем оригиналы
    for img_name in os.listdir(src_dir):
        if not img_name.lower().endswith(('.png', '.jpg', '.jpeg')):
            continue
        src_path = os.path.join(src_dir, img_name)
        dest_path = os.path.join(dest_dir, img_name)
        shutil.copy2(src_path, dest_path)
    
    # Добавляем аугментированные изображения
    images = [f for f in os.listdir(src_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
    needed = TARGET_COUNT - current_count
    
    for i in range(needed):
        img_name = random.choice(images)
        img_path = os.path.join(src_dir, img_name)
        
        try:
            # Загружаем изображение
            if "document" in dest_dir or "screenshot" in dest_dir:
                # Для документов используем OpenCV для улучшения качества
                img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
                img = cv2.resize(img, (256, 256))
                img = cv2.equalizeHist(img)
                img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
            else:
                img = Image.open(img_path).convert('RGB')
                img = np.array(img)
            
            # Применяем аугментацию
            augmented = aug_pipeline(image=img)['image']
            
            # Сохраняем
            aug_name = f"aug_{i}_{img_name}"
            aug_path = os.path.join(dest_dir, aug_name)
            cv2.imwrite(aug_path, cv2.cvtColor(augmented, cv2.COLOR_RGB2BGR))
        except Exception as e:
            print(f"Ошибка аугментации {img_path}: {str(e)}")

def undersample_class(src_dir, dest_dir, target_count):
    """Under-sampling для больших классов"""
    os.makedirs(dest_dir, exist_ok=True)
    images = [f for f in os.listdir(src_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
    random.shuffle(images)
    
    # Берем случайные target_count изображений
    selected = images[:target_count]
    for img_name in selected:
        src_path = os.path.join(src_dir, img_name)
        dest_path = os.path.join(dest_dir, img_name)
        shutil.copy2(src_path, dest_path)

def process_all_classes():
    """Основная функция обработки"""
    for category in ["document", "screenshot", "food", "landscape", "portrait"]:
        src_dir = os.path.join(RAW_TRAIN_DIR, category)
        dest_dir = os.path.join(BALANCED_DIR, "train", category)
        
        # Считаем текущее количество
        current_count = len([f for f in os.listdir(src_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))])
        
        print(f"\nОбработка класса: {category}")
        print(f"Текущее количество: {current_count}")
        
        if current_count < TARGET_COUNT:
            print(f" -> Применяем аугментацию (нужно еще {TARGET_COUNT - current_count})")
            augment_images(src_dir, dest_dir, current_count)
        else:
            print(f" -> Применяем under-sampling (берем {TARGET_COUNT} из {current_count})")
            undersample_class(src_dir, dest_dir, TARGET_COUNT)
        
        # Проверяем итог
        final_count = len([f for f in os.listdir(dest_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))])
        print(f"Итоговое количество: {final_count}")

def create_val_test_sets():
    """Создание val и test из сбалансированных данных"""
    for split in ["val", "test"]:
        for category in ["document", "screenshot", "food", "landscape", "portrait"]:
            src_dir = os.path.join(BALANCED_DIR, "train", category)
            dest_dir = os.path.join(BALANCED_DIR, split, category)
            os.makedirs(dest_dir, exist_ok=True)
            
            images = [f for f in os.listdir(src_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
            random.shuffle(images)
            
            # 15% для val, 15% для test
            count = int(len(images) * 0.15)
            selected = images[:count]
            
            for img_name in selected:
                src_path = os.path.join(src_dir, img_name)
                dest_path = os.path.join(dest_dir, img_name)
                shutil.move(src_path, dest_path)
            
            print(f"{split}/{category}: перемещено {len(selected)} изображений")

if __name__ == "__main__":
    print("Начинаем балансировку датасета...")
    
    # 1. Балансировка train
    process_all_classes()
    
    # 2. Создание val и test
    create_val_test_sets()
    
    # 3. Финальная проверка
    print("\n" + "="*50)
    print("ФИНАЛЬНОЕ РАСПРЕДЕЛЕНИЕ")
    print("="*50)
    
    for split in ["train", "val", "test"]:
        print(f"\n{split.upper()}:")
        for category in ["document", "screenshot", "food", "landscape", "portrait"]:
            dir_path = os.path.join(BALANCED_DIR, split, category)
            count = len([f for f in os.listdir(dir_path) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]) if os.path.exists(dir_path) else 0
            print(f"  {category}: {count}")
    
    print("\n✅ Балансировка завершена! Данные сохранены в:", BALANCED_DIR)