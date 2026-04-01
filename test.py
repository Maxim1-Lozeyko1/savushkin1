from yolov5 import load
import cv2
import numpy as np

# Загрузка модели
model = load('Jonathancasjar/Retail_Shelves')
model.conf = 0.25

# Классы
CLASSES = {0: '-', 1: '\\', 2: 'missing', 3: 'product'}

# Загрузка изображения
image_path = "C:\\Users\\Lenovo\\OneDrive\\Рабочий стол\\санта\\Supermarket shelves\\images\\022.jpg"
image = cv2.imread(image_path)

if image is None:
    print(f"Ошибка: не удалось загрузить изображение {image_path}")
    exit()

# Детекция
results = model(image)
# Сбор всех продуктов
products = []
for det in results.xyxy[0]:
    x1, y1, x2, y2, conf, cls_id = det[:6]
    if int(cls_id) == 3:
        products.append([int(x1), int(y1), int(x2), int(y2), float(conf)])
# Сбор всех продуктов
def box_center(box):
    x1, y1, x2, y2 = box[:4]
    return ((x1 + x2) / 2, (y1 + y2) / 2)

def box_size(box):
    x1, y1, x2, y2 = box[:4]
    return (x2 - x1, y2 - y1)

def are_boxes_similar(box1, box2, dist_threshold=50, size_threshold=0.3):
    # Проверка расстояния между центрами
    c1 = box_center(box1)
    c2 = box_center(box2)
    dist = np.linalg.norm(np.array(c1) - np.array(c2))

    # Проверка сходства размеров (относительное отклонение)
    w1, h1 = box_size(box1)
    w2, h2 = box_size(box2)
    size_diff = abs(w1 - w2) / max(w1, w2) + abs(h1 - h2) / max(h1, h2)

    return dist < dist_threshold and size_diff < size_threshold

# Группировка объектов
groups = []
for box in products:
    assigned = False
    for group in groups:
        if any(are_boxes_similar(box, other) for other in group):
            group.append(box)
            assigned = True
            break
    if not assigned:
        groups.append([box])

# Отрисовка
for idx, group in enumerate(groups, start=1):
    for x1, y1, x2, y2, conf in group:
        label = f"product{idx} {conf:.2f}"
        cv2.rectangle(image, (x1, y1), (x2, y2), (0, 200, 0), 4)  # потолще рамка
        cv2.putText(image, label, (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 200, 0), 2)

# Сохранение результата
output_path = "products_detected.png"
cv2.imwrite(output_path, image)
print(f"✅ Детекция завершена. Результат сохранён в {output_path}")
