import ttkbootstrap as ttk
from ttkbootstrap.constants import *
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import cv2
import yolov5
import numpy as np
from PIL import Image, ImageTk, ImageDraw, ImageFilter
import threading
import os
from datetime import datetime
import math
import time

class AnimatedButton(ttk.Button):
    def __init__(self, parent, **kwargs):
        super().__init__(parent, **kwargs)
        self.bind("<Enter>", self._on_enter)
        self.bind("<Leave>", self._on_leave)
        self.bind("<Button-1>", self._on_click)
        self.bind("<ButtonRelease-1>", self._on_release)
        self.configure(width=43, padding=(10, 5))
        
    def _on_enter(self, event):
        self.configure(style="Hover.TButton")
        
    def _on_leave(self, event):
        self.configure(style="TButton")
        
    def _on_click(self, event):
        self.configure(style="Pressed.TButton")
        
    def _on_release(self, event):
        self.configure(style="Hover.TButton")

class LoadingSpinner:
    def __init__(self, parent, size=50):
        self.parent = parent
        self.size = size
        self.canvas = tk.Canvas(parent, width=size, height=size, bg='#1a1a1a', highlightthickness=0)
        self.angle = 0
        self.running = False
        self.animation_thread = None
        
    def start(self):
        if not self.running:
            self.running = True
            self.canvas.pack(pady=20)
            self.animation_thread = threading.Thread(target=self._animate)
            self.animation_thread.daemon = True
            self.animation_thread.start()
    
    def stop(self):
        self.running = False
        self.canvas.pack_forget()
        
    def _animate(self):
        while self.running:
            self.canvas.delete("all")
            center = self.size // 2
            radius = center - 10
            
            for i in range(8):
                angle = (self.angle + i * 45) * math.pi / 180
                x1 = center + (radius - 5) * math.cos(angle)
                y1 = center + (radius - 5) * math.sin(angle)
                x2 = center + radius * math.cos(angle)
                y2 = center + radius * math.sin(angle)
                
                alpha = 1.0 - (i / 8.0)
                color = f"#{int(255 * alpha):02x}{int(50 * alpha):02x}{int(50 * alpha):02x}"
                
                self.canvas.create_line(x1, y1, x2, y2, fill=color, width=3, capstyle=tk.ROUND)
            
            self.angle += 10
            if self.angle >= 360:
                self.angle = 0
                
            time.sleep(0.05)

class RetailShelfDetectorGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("🛒 Retail Shelf Object Detector")
        self.root.geometry("1920x1080")
        self.root.configure(bg='#1a1a1a')
        self.root.attributes('-fullscreen', True)
        self.root.bind('<Escape>', self.toggle_fullscreen)
        
        # Настройка темы
        self.setup_theme()
        
        # Переменные
        self.model = None
        self.camera = None
        self.camera_active = False
        self.current_image = None
        self.processed_image = None
        self.loading_spinner = None
        self.current_model_name = "retail"
        
        # Словарь доступных моделей
        self.available_models = {
            "retail": "foduucom/shelf-object-detection-yolov8",
            "grocery": "keremberke/yolov5n-grocery-shelf-detection",
            "products": "keremberke/yolov5s-grocery-items",
            "food": "foduucom/product-detection-from-packaging",
            "coco": "yolov5s",  # Стандартная COCO модель
            "custom_retail": "ultralytics/yolov5s"  # Можно заменить на свою модель
        }
        
        # Загрузка модели
        self.load_model()
        
        # Создание интерфейса
        self.create_widgets()
        
        # Создание папки для результатов
        if not os.path.exists('results'):
            os.makedirs('results')

    def toggle_fullscreen(self, event=None):
        self.root.attributes('-fullscreen', not self.root.attributes('-fullscreen'))

    def setup_theme(self):
        """Настройка черно-красной темы"""
        style = ttk.Style()
        style.theme_use('clam')
        
        # Основные цвета
        colors = {
            'bg': '#1a1a1a',
            'fg': '#ffffff',
            'select_bg': '#cc0000',
            'select_fg': '#ffffff',
            'accent': '#ff3333',
            'hover': '#990000',
            'pressed': '#660000',
            'frame_bg': '#2d2d2d',
            'border': '#404040'
        }
        
        # Настройка стилей
        style.configure('TFrame', background=colors['bg'])
        style.configure('TLabelFrame', background=colors['bg'], foreground=colors['fg'], 
                       fieldbackground=colors['frame_bg'], bordercolor=colors['border'])
        style.configure('TLabelFrame.Label', background=colors['bg'], foreground=colors['accent'])
        
        style.configure('TButton', background=colors['frame_bg'], foreground=colors['fg'],
                       bordercolor=colors['accent'], lightcolor=colors['accent'],
                       darkcolor=colors['accent'], focuscolor=colors['accent'])
        style.map('TButton',
                 background=[('active', colors['hover']), ('pressed', colors['pressed'])],
                 foreground=[('active', colors['fg']), ('pressed', colors['fg'])],
                 relief=[('pressed', 'sunken')])
        
        # Стили для анимированных кнопок
        style.configure('Hover.TButton', background=colors['hover'], foreground=colors['fg'])
        style.configure('Pressed.TButton', background=colors['pressed'], foreground=colors['fg'])
        
        style.configure('TLabel', background=colors['bg'], foreground=colors['fg'])
        style.configure('TScale', background=colors['bg'], troughcolor=colors['frame_bg'],
                       bordercolor=colors['accent'], lightcolor=colors['accent'],
                       darkcolor=colors['accent'])
        style.configure('Horizontal.TScale', background=colors['bg'])
        style.configure('TCombobox', background=colors['frame_bg'], foreground=colors['fg'],
                       fieldbackground=colors['frame_bg'], bordercolor=colors['accent'])
        
        # Настройка корня
        self.root.configure(bg=colors['bg'])
    
    def load_model(self, model_name=None):
        """Загружает выбранную модель YOLOv5"""
        from ultralyticsplus import YOLO
        try:
            if model_name is None:
                model_name = self.current_model_name
            
            model_path = self.available_models.get(model_name, self.available_models["retail"])
            
            print(f"Загрузка модели: {model_path}")
            self.model = YOLO(model_path)
            self.model.conf = 0.25  # Порог доверия
            self.current_model_name = model_name
            
            print(f"Модель успешно загружена! Классы: {list(self.model.names.values())}")
            
            # Обновляем статус
            if hasattr(self, 'status_var'):
                self.status_var.set(f"✅ Модель '{model_name}' загружена | Классов: {len(self.model.names)}")
            
        except Exception as e:
            print(f"Ошибка загрузки модели: {str(e)}")
            messagebox.showerror("Ошибка", f"Не удалось загрузить модель '{model_name}':\n{str(e)}")
            
            # Пытаемся загрузить стандартную модель
            try:
                self.model = yolov5.load('yolov5s')
                self.current_model_name = "coco"
                print("Загружена стандартная YOLOv5s модель")
            except:
                self.model = None
    
    def change_model(self, event=None):
        """Изменяет текущую модель"""
        selected_model = self.model_var.get()
        if selected_model != self.current_model_name:
            self.status_var.set(f"🔄 Загрузка модели '{selected_model}'...")
            self.root.update()
            
            # Загружаем новую модель в отдельном потоке
            threading.Thread(target=self.load_model, args=(selected_model,), daemon=True).start()
    
    def create_widgets(self):
        """Создает элементы интерфейса"""
        # Главный фрейм
        main_frame = ttk.Frame(self.root, padding="20")
        main_frame.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        
        # Настройка сетки
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(0, weight=1)
        main_frame.columnconfigure(0, weight=1)
        main_frame.rowconfigure(2, weight=1)
        
        # Заголовок приложения
        title_frame = ttk.Frame(main_frame)
        title_frame.grid(row=0, column=0, sticky=(tk.W, tk.E), pady=(0, 20))
        
        title_label = ttk.Label(title_frame, text="🛒 RETAIL SHELF DETECTOR", 
                               font=('Arial', 24, 'bold'))
        title_label.pack()
        
        subtitle_label = ttk.Label(title_frame, text="Intelligent Object Detection System", 
                                  font=('Arial', 12, 'italic'))
        subtitle_label.pack()
        
        # Панель управления
        control_frame = ttk.LabelFrame(main_frame, text="🎛️ Управление", padding="15")
        control_frame.grid(row=1, column=0, sticky=(tk.W, tk.E), pady=(0, 20))
        
        # Первый ряд кнопок
        button_frame1 = ttk.Frame(control_frame)
        button_frame1.grid(row=0, column=0, sticky=(tk.W, tk.E), pady=(0, 10))
        
        buttons_info = [
            ("📁 Загрузить изображение", self.load_image),
            ("📷 Включить камеру", self.toggle_camera),
            ("📸 Сделать фото", self.capture_photo),
            ("🔍 Анализировать", self.analyze_image),
            ("💾 Сохранить результат", self.save_result)
        ]
        
        self.buttons = {}
        for i, (text, command) in enumerate(buttons_info):
            btn = AnimatedButton(button_frame1, text=text, command=command, width=22)
            btn.grid(row=0, column=i, padx=8, pady=5)
            self.buttons[text] = btn
        
        # Настройки модели
        settings_frame = ttk.LabelFrame(control_frame, text="⚙️ Настройки модели", padding="10")
        settings_frame.grid(row=1, column=0, sticky=(tk.W, tk.E), pady=(10, 0))
        
        # Выбор модели
        model_frame = ttk.Frame(settings_frame)
        model_frame.pack(fill=tk.X, padx=5, pady=5)
        
        ttk.Label(model_frame, text="🤖 Модель:", font=('Arial', 10, 'bold')).pack(side=tk.LEFT, padx=(0, 10))
        
        self.model_var = tk.StringVar(value=self.current_model_name)
        model_combo = ttk.Combobox(model_frame, textvariable=self.model_var, 
                                  values=list(self.available_models.keys()),
                                  state="readonly", width=20)
        model_combo.pack(side=tk.LEFT, padx=(0, 10))
        model_combo.bind('<<ComboboxSelected>>', self.change_model)
        
        # Информация о модели
        self.model_info_label = ttk.Label(model_frame, text="", font=('Arial', 9))
        self.model_info_label.pack(side=tk.LEFT, padx=(10, 0))
        
        # Порог доверия
        conf_frame = ttk.Frame(settings_frame)
        conf_frame.pack(fill=tk.X, padx=5, pady=5)
        
        ttk.Label(conf_frame, text="🎯 Порог доверия:", font=('Arial', 10, 'bold')).pack(side=tk.LEFT, padx=(0, 10))
        
        self.conf_var = tk.DoubleVar(value=0.25)
        conf_scale = ttk.Scale(conf_frame, from_=0.01, to=1, variable=self.conf_var, 
                              orient=tk.HORIZONTAL, length=800)
        conf_scale.pack(side=tk.LEFT, padx=(0, 10))
        
        self.conf_label = ttk.Label(conf_frame, text="0.25", font=('Arial', 10, 'bold'))
        self.conf_label.pack(side=tk.LEFT)
        
        conf_scale.configure(command=self.update_conf_label)
        
        # Фрейм для изображений
        image_container = ttk.Frame(main_frame)
        image_container.grid(row=2, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        image_container.columnconfigure(0, weight=1)
        image_container.columnconfigure(1, weight=1)
        image_container.rowconfigure(0, weight=1)
        
        # Оригинальное изображение
        self.original_frame = ttk.LabelFrame(image_container, text="📷 Оригинальное изображение", padding="10")
        self.original_frame.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S), padx=(0, 10))
        
        original_container = ttk.Frame(self.original_frame)
        original_container.pack(fill=tk.BOTH, expand=True)
        
        self.original_label = ttk.Label(original_container, 
                                       text="🎯 Загрузите изображение или включите камеру\n\n📁 Поддерживаемые форматы: JPG, PNG, BMP\n📷 Камера: разрешение 640x480", 
                                       anchor="center", font=('Arial', 12))
        self.original_label.pack(expand=True, fill=tk.BOTH)
        
        # Обработанное изображение
        self.processed_frame = ttk.LabelFrame(image_container, text="🎯 Результат анализа", padding="10")
        self.processed_frame.grid(row=0, column=1, sticky=(tk.W, tk.E, tk.N, tk.S), padx=(10, 0))
        
        processed_container = ttk.Frame(self.processed_frame)
        processed_container.pack(fill=tk.BOTH, expand=True)
        
        self.processed_label = ttk.Label(processed_container, 
                                        text="🔍 Результат анализа появится здесь\n\n⚡ Обнаруженные объекты будут выделены\n🎯 С указанием конкретных классов продуктов", 
                                        anchor="center", font=('Arial', 12))
        self.processed_label.pack(expand=True, fill=tk.BOTH)
        
        # Создание спиннера загрузки
        self.loading_spinner = LoadingSpinner(processed_container)
        
        # Статус бар
        status_frame = ttk.Frame(main_frame)
        status_frame.grid(row=3, column=0, sticky=(tk.W, tk.E), pady=(20, 0))
        
        self.status_var = tk.StringVar(value="🚀 Система готова к работе")
        status_bar = ttk.Label(status_frame, textvariable=self.status_var, 
                              font=('Arial', 10, 'bold'), relief=tk.RIDGE, padding="5")
        status_bar.pack(fill=tk.X)
        
        # Индикатор статуса модели
        model_status_text = f"🤖 Модель: {self.current_model_name} | 🎯 Готова к работе" if self.model else "❌ Модель не загружена"
        model_status = ttk.Label(status_frame, text=model_status_text,
                                font=('Arial', 9), foreground='#ff3333')
        model_status.pack(fill=tk.X, pady=(5, 0))
        
        # Обновляем информацию о модели
        self.update_model_info()
    
    def update_model_info(self):
        """Обновляет информацию о текущей модели"""
        if self.model and hasattr(self, 'model_info_label'):
            class_count = len(self.model.names)
            self.model_info_label.config(text=f"Классов: {class_count}")
    
    def update_conf_label(self, value):
        """Обновляет подпись порога доверия"""
        conf_value = float(value)
        self.conf_label.config(text=f"{conf_value:.2f}")
        
        # Анимация изменения цвета
        if conf_value < 0.3:
            color = '#ff6666'
        elif conf_value < 0.6:
            color = '#ffaa33'
        else:
            color = '#66ff66'
            
        self.conf_label.configure(foreground=color)
        
        if self.model:
            self.model.conf = conf_value
    
    def load_image(self):
        """Загружает изображение из файла"""
        file_path = filedialog.askopenfilename(
            title="🎯 Выберите изображение для анализа",
            filetypes=[
                ("Изображения", "*.jpg *.jpeg *.png *.bmp *.tiff"),
                ("JPEG файлы", "*.jpg *.jpeg"),
                ("PNG файлы", "*.png"),
                ("Все файлы", "*.*")
            ]
        )
        
        if file_path:
            try:
                self.status_var.set("📂 Загрузка изображения...")
                self.root.update()
                
                self.current_image = cv2.imread(file_path)
                if self.current_image is None:
                    raise ValueError("Не удалось загрузить изображение")
                
                self.display_image(self.current_image, self.original_label)
                self.status_var.set(f"✅ Изображение загружено: {os.path.basename(file_path)}")
                
                self.clear_result_with_animation()
                
            except Exception as e:
                messagebox.showerror("❌ Ошибка загрузки", f"Не удалось загрузить изображение:\n{str(e)}")
                self.status_var.set("❌ Ошибка загрузки изображения")
    
    def clear_result_with_animation(self):
        """Очищает результат с анимацией"""
        self.processed_label.config(image="", 
                                   text="🔄 Результат очищен\n\n🎯 Готов к новому анализу")
        self.processed_image = None
    
    def toggle_camera(self):
        """Включает/выключает камеру"""
        if not self.camera_active:
            self.start_camera()
        else:
            self.stop_camera()
    
    def start_camera(self):
        """Запускает камеру"""
        try:
            self.status_var.set("📷 Инициализация камеры...")
            self.root.update()
            
            self.camera = cv2.VideoCapture(0)
            if not self.camera.isOpened():
                raise ValueError("Не удалось открыть камеру")
            
            self.camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            self.camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            self.camera.set(cv2.CAP_PROP_FPS, 30)
            
            self.camera_active = True
            self.status_var.set("📹 Камера активна | 📸 Нажмите 'Сделать фото' для снимка")
            
            self.buttons["📷 Включить камеру"].config(text="📷 Выключить камеру")
            
            self.camera_thread = threading.Thread(target=self.update_camera_feed)
            self.camera_thread.daemon = True
            self.camera_thread.start()
            
        except Exception as e:
            messagebox.showerror("❌ Ошибка камеры", f"Не удалось запустить камеру:\n{str(e)}")
            self.status_var.set("❌ Ошибка инициализации камеры")
    
    def stop_camera(self):
        """Останавливает камеру"""
        self.camera_active = False
        if self.camera:
            self.camera.release()
            self.camera = None
        
        self.status_var.set("📷 Камера выключена")
        self.buttons["📷 Включить камеру"].config(text="📷 Включить камеру")
    
    def update_camera_feed(self):
        """Обновляет видеопоток с камеры"""
        while self.camera_active and self.camera:
            ret, frame = self.camera.read()
            if ret:
                self.current_image = frame.copy()
                self.display_image(frame, self.original_label)
                time.sleep(0.033)
            else:
                break
    
    def capture_photo(self):
        """Делает снимок с камеры"""
        if self.current_image is not None:
            try:
                self.status_var.set("📸 Захват изображения...")
                self.root.update()
                
                self.flash_effect()
                
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                filename = f"capture_{timestamp}.jpg"
                filepath = os.path.join("results", filename)
                cv2.imwrite(filepath, self.current_image)
                
                self.status_var.set(f"📸 Снимок сохранен: {filename}")
                
                if self.camera_active:
                    self.stop_camera()
                    
            except Exception as e:
                messagebox.showerror("❌ Ошибка", f"Не удалось сохранить снимок:\n{str(e)}")
        else:
            messagebox.showwarning("⚠️ Предупреждение", "Нет изображения для сохранения")
    
    def flash_effect(self):
        """Создает эффект вспышки"""
        original_bg = self.root.cget('bg')
        self.root.configure(bg='white')
        self.root.update()
        time.sleep(0.1)
        self.root.configure(bg=original_bg)
        self.root.update()
    
    def analyze_image(self):
        """Анализирует текущее изображение"""
        if self.current_image is None:
            messagebox.showwarning("⚠️ Предупреждение", "Сначала загрузите изображение или включите камеру")
            return
        
        if self.model is None:
            messagebox.showerror("❌ Ошибка", "Модель не загружена")
            return
        
        analysis_thread = threading.Thread(target=self._perform_analysis)
        analysis_thread.daemon = True
        analysis_thread.start()
    
    def _perform_analysis(self):
        """Выполняет анализ в отдельном потоке"""
        try:
            self.root.after(0, self._start_analysis_animation)
            
            # Выполняем инференс
            results = self.model(self.current_image, size=640)
            predictions = results.pred[0]
            
            self.root.after(0, self._stop_analysis_animation)
            
            if len(predictions) > 0:
                result_image = self.current_image.copy()
                
                boxes = predictions[:, :4].cpu().numpy()
                scores = predictions[:, 4].cpu().numpy()
                categories = predictions[:, 5].cpu().numpy().astype(int)
                
                class_names = self.model.names
                
                # Словарь для подсчета классов
                class_counts = {}
                
                # Рисуем боксы с улучшенным стилем
                colors = [
                    (0, 255, 0), (255, 0, 0), (0, 0, 255), (255, 255, 0), 
                    (255, 0, 255), (0, 255, 255), (128, 0, 128), (255, 128, 0),
                    (128, 255, 0), (0, 128, 255), (255, 0, 128), (128, 128, 255)
                ]
                
                for i, (box, score, cat) in enumerate(zip(boxes, scores, categories)):
                    x1, y1, x2, y2 = map(int, box)
                    
                    # Получаем название класса
                    class_name = class_names[cat] if cat in class_names else f"Class_{cat}"
                    
                    # Подсчитываем классы
                    class_counts[class_name] = class_counts.get(class_name, 0) + 1
                    
                    color = colors[i % len(colors)]
                    
                    # Рисуем прямоугольник с тенью
                    cv2.rectangle(result_image, (x1+2, y1+2), (x2+2, y2+2), (0, 0, 0), 3)
                    cv2.rectangle(result_image, (x1, y1), (x2, y2), color, 3)
                    
                    # Улучшенная подпись с номером объекта
                    object_num = class_counts[class_name]
                    label = f"{class_name}_{object_num}: {score:.2f}"
                    label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)[0]
                    
                    # Фон для текста
                    cv2.rectangle(result_image, (x1+2, y1 - label_size[1] - 8), 
                                 (x1 + label_size[0] + 2, y1+2), (0, 0, 0), -1)
                    cv2.rectangle(result_image, (x1, y1 - label_size[1] - 10), 
                                 (x1 + label_size[0], y1), color, -1)
                    
                    cv2.putText(result_image, label, (x1, y1 - 5), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                
                self.processed_image = result_image
                self.root.after(0, lambda: self.display_image(result_image, self.processed_label))
                
                # Создаем детальный отчет
                class_summary = ", ".join([f"{name}: {count}" for name, count in class_counts.items()])
                status_message = f"✅ Обнаружено {len(predictions)} объектов | {class_summary}"
                self.root.after(0, lambda: self.status_var.set(status_message))
                
            else:
                self.root.after(0, lambda: self.status_var.set("🔍 Анализ завершен - объекты не обнаружены"))
                self.root.after(0, lambda: self.processed_label.config(image="", 
                                                                      text="🔍 Объекты не обнаружены\n\n💡 Попробуйте:\n• Изменить модель\n• Изменить порог доверия\n• Использовать другое изображение"))
                
        except Exception as e:
            self.root.after(0, self._stop_analysis_animation)
            self.root.after(0, lambda: messagebox.showerror("❌ Ошибка анализа", f"Ошибка анализа:\n{str(e)}"))
    
    def _start_analysis_animation(self):
        """Запускает анимацию загрузки"""
        self.status_var.set("🔄 Анализ изображения...")
        self.processed_label.config(image="", text="")
        self.loading_spinner.start()
    
    def _stop_analysis_animation(self):
        """Останавливает анимацию загрузки"""
        self.loading_spinner.stop()
    
    def display_image(self, cv_image, label_widget):
        """Отображает изображение в виджете"""
        try:
            # Конвертируем из BGR в RGB
            if len(cv_image.shape) == 3:
                rgb_image = cv2.cvtColor(cv_image, cv2.COLOR_BGR2RGB)
            else:
                rgb_image = cv_image
            
            # Получаем размеры виджета
            label_widget.update_idletasks()
            widget_width = max(label_widget.winfo_width(), 400)
            widget_height = max(label_widget.winfo_height(), 300)
            
            # Масштабируем изображение
            pil_image = Image.fromarray(rgb_image)
            
            # Вычисляем коэффициент масштабирования
            scale_w = widget_width / pil_image.width
            scale_h = widget_height / pil_image.height
            scale = min(scale_w, scale_h, 1.0)  # Не увеличиваем больше оригинала
            
            new_width = int(pil_image.width * scale)
            new_height = int(pil_image.height * scale)
            
            pil_image = pil_image.resize((new_width, new_height), Image.Resampling.LANCZOS)
            
            # Конвертируем в PhotoImage
            photo = ImageTk.PhotoImage(pil_image)
            
            # Отображаем
            label_widget.configure(image=photo, text="")
            label_widget.image = photo  # Сохраняем ссылку
            
        except Exception as e:
            print(f"Ошибка отображения изображения: {e}")
            label_widget.configure(image="", text=f"❌ Ошибка отображения\n{str(e)}")
    
    def save_result(self):
        """Сохраняет результат анализа"""
        if self.processed_image is None:
            messagebox.showwarning("⚠️ Предупреждение", "Нет результата для сохранения")
            return
        
        try:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"analysis_result_{timestamp}.jpg"
            filepath = os.path.join("results", filename)
            
            success = cv2.imwrite(filepath, self.processed_image)
            
            if success:
                self.status_var.set(f"💾 Результат сохранен: {filename}")
                messagebox.showinfo("✅ Успех", f"Результат анализа сохранен:\n{filepath}")
            else:
                raise Exception("Не удалось сохранить файл")
                
        except Exception as e:
            messagebox.showerror("❌ Ошибка сохранения", f"Не удалось сохранить результат:\n{str(e)}")
    
    def __del__(self):
        """Деструктор для корректного закрытия ресурсов"""
        if hasattr(self, 'camera') and self.camera:
            self.camera.release()

def main():
    """Основная функция запуска приложения"""
    try:
        root = tk.Tk()
        app = RetailShelfDetectorGUI(root)
        
        # Обработчик закрытия окна
        def on_closing():
            if hasattr(app, 'camera_active') and app.camera_active:
                app.stop_camera()
            root.destroy()
        
        root.protocol("WM_DELETE_WINDOW", on_closing)
        
        # Центрирование окна
        root.update_idletasks()
        width = root.winfo_width()
        height = root.winfo_height()
        x = (root.winfo_screenwidth() // 2) - (width // 2)
        y = (root.winfo_screenheight() // 2) - (height // 2)
        root.geometry(f"{width}x{height}+{x}+{y}")
        
        print("🚀 Запуск Retail Shelf Detector...")
        print("📋 Доступные функции:")
        print("   📁 Загрузка изображений")
        print("   📷 Работа с камерой") 
        print("   🔍 Анализ объектов")
        print("   💾 Сохранение результатов")
        print("   ⚙️ Настройка моделей")
        print("   🎯 Настройка порога доверия")
        print("\n🎮 Управление:")
        print("   ESC - переключение полноэкранного режима")
        print("   Закрытие окна - корректное завершение")
        
        root.mainloop()
        
    except Exception as e:
        print(f"❌ Критическая ошибка: {e}")
        messagebox.showerror("❌ Критическая ошибка", 
                           f"Не удалось запустить приложение:\n{str(e)}\n\nПроверьте установку всех зависимостей")

if __name__ == "__main__":
    main()