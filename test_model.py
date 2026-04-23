import tensorflow as tf
from tensorflow.keras.preprocessing import image
import numpy as np
import os
import matplotlib.pyplot as plt
from PIL import Image

# Загрузка модели
MODEL_PATH = "photo_classifier.h5"
model = tf.keras.models.load_model(MODEL_PATH)

# Классы
CLASSES = ["document", "screenshot", "food", "landscape", "portrait"]

def predict_image(img_path):
    """Предсказание для одного изображения"""
    img = Image.open(img_path).convert('RGB')
    img = img.resize((224, 224))
    img_array = np.array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)
    
    predictions = model.predict(img_array)
    predicted_class = np.argmax(predictions[0])
    confidence = predictions[0][predicted_class]
    
    return CLASSES[predicted_class], confidence, predictions[0]

def test_on_test_set():
    """Тестирование на тестовом наборе"""
    BASE_DIR = "./balanced_dataset/test"
    results = {cls: {"correct": 0, "total": 0} for cls in CLASSES}
    
    for category in CLASSES:
        category_dir = os.path.join(BASE_DIR, category)
        if not os.path.exists(category_dir):
            continue
        
        print(f"\nТестирование категории: {category}")
        images = [f for f in os.listdir(category_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
        
        for img_name in images[:10]:  # Тестируем первые 10 изображений
            img_path = os.path.join(category_dir, img_name)
            pred_class, confidence, probs = predict_image(img_path)
            
            results[category]["total"] += 1
            if pred_class == category:
                results[category]["correct"] += 1
            
            # Визуализация для первых 3 изображений
            if images.index(img_name) < 3:
                img = Image.open(img_path)
                plt.figure(figsize=(8, 4))
                plt.subplot(1, 2, 1)
                plt.imshow(img)
                plt.title(f"Истинный класс: {category}")
                
                plt.subplot(1, 2, 2)
                plt.bar(CLASSES, probs)
                plt.title(f"Предсказание: {pred_class} ({confidence:.2f})")
                plt.tight_layout()
                plt.savefig(f"prediction_{category}_{img_name.split('.')[0]}.png")
                plt.close()
    
    # Вывод результатов
    print("\n" + "="*50)
    print("РЕЗУЛЬТАТЫ ТЕСТИРОВАНИЯ")
    print("="*50)
    total_correct = 0
    total_images = 0
    
    for cls in CLASSES:
        if results[cls]["total"] > 0:
            accuracy = results[cls]["correct"] / results[cls]["total"]
            print(f"{cls}: {accuracy:.2%} ({results[cls]['correct']}/{results[cls]['total']})")
            total_correct += results[cls]["correct"]
            total_images += results[cls]["total"]
    
    overall_accuracy = total_correct / total_images
    print(f"\nОбщая точность: {overall_accuracy:.2%}")

if __name__ == "__main__":
    test_on_test_set()