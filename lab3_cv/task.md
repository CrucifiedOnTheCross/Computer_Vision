Лабораторный практикум №3
по направлению "Компьютерное зрение"
Тема: Построение карт стереодиспаратности
Цель работы: Ознакомиться с принципами стереозрения и методами построения карт диспаратности. Исследовать эффективность алгоритмов блочного сопоставления (Block Matching) и полуглобального блочного сопоставления (Semi-Global Block Matching) для получения карт диспаратности и оценки глубины сцены.
________________________________________
Теоретическая справка
Стереозрение — метод восстановления трехмерной структуры сцены по двум или более изображениям, сделанным с разных точек зрения.
Диспаратность (disparity) — разница в координатах одного и того же объекта на левом и правом изображениях стереопары. Карта диспаратности — это изображение, где значение каждого пикселя соответствует найденной диспаратности.
Глубина (depth) обратно пропорциональна диспаратности:
depth = (f * B) / disparity, где:
•	f — фокусное расстояние камеры (в пикселях)
•	B — база (расстояние между камерами)
Основные алгоритмы:
1.	Block Matching (BM) — простой алгоритм, сравнивающий блоки пикселей между изображениями.
2.	Semi-Global Block Matching (SGBM) — более продвинутый алгоритм, использующий глобальную оптимизацию для получения более гладких и точных карт.
________________________________________
Задание по работе
1. Подготовка данных
1.	Найдите или создайте стереопары изображений:
o	Идеальные синтетические изображения (например, из наборов данных Middlebury Stereo Evaluation)
o	Реальные изображения с калиброванной стереокамеры
o	Реальные изображения с шумами (разное освещение, текстуры)
2.	Для калиброванных камер потребуются параметры калибровки (матрица камеры, коэффициенты дисторсии).
2. Реализация построения карт диспаратности
Базовый код для построения карт диспаратности с использованием OpenCV:
python
 
Copy
 
Download
import numpy as np
import cv2
from matplotlib import pyplot as plt

def compute_disparity_map(imgL_path, imgR_path, method='SGBM', show=True):
    """
    Вычисляет карту диспаратности для стереопары изображений
    
    Parameters:
    imgL_path (str): Путь к левому изображению
    imgR_path (str): Путь к правому изображению
    method (str): Метод вычисления ('BM' или 'SGBM')
    show (bool): Флаг отображения результатов
    """
    
    # Загрузка изображений в оттенках серого
    imgL = cv2.imread(imgL_path, cv2.IMREAD_GRAYSCALE)
    imgR = cv2.imread(imgR_path, cv2.IMREAD_GRAYSCALE)
    
    if imgL is None or imgR is None:
        print("Ошибка: Не удалось загрузить изображения")
        return None
    
    # Проверка размеров изображений
    if imgL.shape != imgR.shape:
        print("Ошибка: Размеры изображений не совпадают")
        return None
    
    # Инициализация алгоритма стереосопоставления
    if method == 'BM':
        # Настройки для Block Matching
        stereo = cv2.StereoBM_create()
        stereo.setNumDisparities(16*5)  # Количество диспаратностей (должно делиться на 16)
        stereo.setBlockSize(15)         # Размер блока для сравнения (нечетное число)
        
    elif method == 'SGBM':
        # Настройки для Semi-Global Block Matching
        stereo = cv2.StereoSGBM_create(
            minDisparity=0,
            numDisparities=16*6,        # Максимальная диспаратность - минимальная
            blockSize=5,                # Размер блока для сравнения
            P1=8*3*5**2,                # Параметры для smoothness constraint
            P2=32*3*5**2,               # Параметры для smoothness constraint
            disp12MaxDiff=1,            # Максимальная разница диспаратности
            uniquenessRatio=15,         # Параметр уникальности
            speckleWindowSize=100,      # Размер окна для фильтрации speckle
            speckleRange=32,            # Диапазон диспаратности для speckle
            mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY
        )
    else:
        print("Неизвестный метод")
        return None
    
    # Вычисление карты диспаратности
    disparity = stereo.compute(imgL, imgR)
    
    # Нормализация для визуализации
    disparity_vis = cv2.normalize(disparity, None, alpha=0, beta=255, 
                                 norm_type=cv2.NORM_MINMAX, dtype=cv2.CV_8U)
    
    if show:
        # Визуализация результатов
        plt.figure(figsize=(20, 10))
        
        plt.subplot(1, 3, 1)
        plt.imshow(imgL, cmap='gray')
        plt.title('Левое изображение')
        plt.axis('off')
        
        plt.subplot(1, 3, 2)
        plt.imshow(imgR, cmap='gray')
        plt.title('Правое изображение')
        plt.axis('off')
        
        plt.subplot(1, 3, 3)
        plt.imshow(disparity_vis, cmap='jet')
        plt.title(f'Карта диспаратности ({method})')
        plt.axis('off')
        
        plt.tight_layout()
        plt.show()
    
    return disparity, disparity_vis

# Пример использования
disparity, disparity_vis = compute_disparity_map('left_image.png', 'right_image.png', method='SGBM')
3. Постобработка и оценка качества
Добавьте следующий код для постобработки карты диспаратности:
python
 
Copy
 
Download
def postprocess_disparity(disparity, method='SGBM'):
    """
    Постобработка карты диспаратности
    """
    # Медианная фильтрация для уменьшения шума
    disparity_filtered = cv2.medianBlur(disparity, 5)
    
    if method == 'SGBM':
        # Для SGBM применяем дополнительное взятие абсолютного значения и масштабирование
        disparity_filtered = np.int16(disparity_filtered)
        disparity_filtered = cv2.normalize(disparity_filtered, None, alpha=0, beta=255, 
                                          norm_type=cv2.NORM_MINMAX, dtype=cv2.CV_8U)
    
    # Применение фильтрации по speckles (пятнам)
    stereo = cv2.StereoBM_create()
    speckle_mask = np.uint8(disparity_filtered > 0) * 255
    speckle_count = cv2.connectedComponentsWithStats(speckle_mask, 8, cv2.CV_32S)
    
    return disparity_filtered

def calculate_depth_map(disparity, focal_length, baseline):
    """
    Вычисление карты глубины из карты диспаратности
    
    Parameters:
    disparity: карта диспаратности
    focal_length: фокусное расстояние в пикселях
    baseline: база (расстояние между камерами) в метрах
    """
    # Избегаем деления на ноль
    disparity = disparity.astype(np.float32)
    disparity[disparity == 0] = 0.1
    
    # Вычисляем глубину
    depth = (focal_length * baseline) / disparity
    
    return depth

# Добавьте этот код в основную функцию после получения карты диспаратности
4. Эксперименты и анализ
Проведите следующие эксперименты:
1.	Сравнение алгоритмов BM и SGBM на одних и тех же изображениях
2.	Влияние параметров алгоритма:
o	Изменяйте numDisparities (количество диспаратностей)
o	Изменяйте blockSize (размер блока)
o	Для SGBM изменяйте параметры P1 и P2
3.	Обработка различных сцен:
o	Текстурированные и нетекстурированные поверхности
o	Объекты на разных расстояниях
o	Сцены с окклюзиями
Создайте таблицу для записи результатов:
 
Сцена	Алгоритм	Параметры	Качество визуально	Время обработки	Заметки
 	 	 	 	 	 
5. Визуализация результатов в 3D
Для визуализации 3D-реконструкции добавьте код:
python
 
def visualize_3d(depth_map, original_image):
    """
    Визуализация 3D-реконструкции сцены
    """
    h, w = depth_map.shape
    
    # Создаем сетку координат
    x = np.linspace(0, w-1, w)
    y = np.linspace(0, h-1, h)
    x, y = np.meshgrid(x, y)
    
    # Нормализуем глубину для визуализации
    z = cv2.normalize(depth_map, None, 0, 1, cv2.NORM_MINMAX)
    
    # Создаем 3D-plot
    fig = plt.figure(figsize=(10, 10))
    ax = fig.add_subplot(111, projection='3d')
    
    # Отображаем поверхность (каждый 10-й пиксель для производительности)
    surf = ax.plot_surface(x[::10, ::10], y[::10, ::10], z[::10, ::10], 
                          facecolors=plt.cm.viridis(z[::10, ::10]),
                          rstride=1, cstride=1, antialiased=True)
    
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Глубина')
    plt.title('3D реконструкция сцены')
    plt.show()

# Использование:
# depth_map = calculate_depth_map(disparity, focal_length=700, baseline=0.1)
# visualize_3d(depth_map, imgL)
________________________________________
Требования к отчету
1.	Титульный лист (номер работы, название, ФИО, группа)
2.	Цель работы
3.	Теоретические сведения (принципы стереозрения, алгоритмы BM и SGBM)
4.	Экспериментальная часть:
o	Описание использованных стереопар
o	Листинг программы с комментариями
o	Результаты экспериментов (карты диспаратности для разных алгоритмов и параметров)
o	Таблица сравнения алгоритмов
o	Примеры 3D-реконструкции
5.	Анализ результатов:
o	Какой алгоритм показал лучшие результаты для разных типов сцен?
o	Как параметры алгоритма влияют на качество и скорость работы?
o	Какие проблемы возникли при построении карт диспаратности?
6.	Выводы
 

