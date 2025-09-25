"""
Лабораторная работа №3: Построение карт стереодиспаратности
Реализация алгоритмов Block Matching (BM) и Semi-Global Block Matching (SGBM)
для построения карт диспаратности и оценки глубины сцены.
"""

import numpy as np
import cv2
from matplotlib import pyplot as plt
import time
import os
from mpl_toolkits.mplot3d import Axes3D


def compute_disparity_map(imgL_path, imgR_path, method='SGBM', show=True):
    """
    Вычисляет карту диспаратности для стереопары изображений
    
    Parameters:
    imgL_path (str): Путь к левому изображению
    imgR_path (str): Путь к правому изображению
    method (str): Метод вычисления ('BM' или 'SGBM')
    show (bool): Флаг отображения результатов
    
    Returns:
    tuple: (disparity, disparity_vis, processing_time)
    """
    
    # Загрузка изображений в оттенках серого
    imgL = cv2.imread(imgL_path, cv2.IMREAD_GRAYSCALE)
    imgR = cv2.imread(imgR_path, cv2.IMREAD_GRAYSCALE)
    
    if imgL is None or imgR is None:
        print(f"Ошибка: Не удалось загрузить изображения {imgL_path} или {imgR_path}")
        return None, None, 0
    
    # Проверка размеров изображений
    if imgL.shape != imgR.shape:
        print("Ошибка: Размеры изображений не совпадают")
        return None, None, 0
    
    print(f"Обработка изображений размером {imgL.shape} методом {method}")
    
    start_time = time.time()
    
    # Инициализация алгоритма стереосопоставления
    if method == 'BM':
        # Настройки для Block Matching
        stereo = cv2.StereoBM_create()
        stereo.setNumDisparities(16*5)  # Количество диспаратностей (должно делиться на 16)
        stereo.setBlockSize(15)         # Размер блока для сравнения (нечетное число)
        stereo.setPreFilterCap(31)      # Предварительная фильтрация
        stereo.setMinDisparity(0)       # Минимальная диспаратность
        stereo.setTextureThreshold(10)  # Порог текстуры
        stereo.setUniquenessRatio(15)   # Параметр уникальности
        stereo.setSpeckleRange(32)      # Диапазон диспаратности для speckle
        stereo.setSpeckleWindowSize(100) # Размер окна для фильтрации speckle
        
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
        return None, None, 0
    
    # Вычисление карты диспаратности
    disparity = stereo.compute(imgL, imgR)
    
    processing_time = time.time() - start_time
    
    # Нормализация для визуализации
    if method == 'SGBM':
        # Для SGBM результат нужно разделить на 16
        disparity_vis = (disparity / 16.0).astype(np.uint8)
    else:
        disparity_vis = disparity.astype(np.uint8)
    
    # Нормализация для лучшей визуализации
    disparity_vis = cv2.normalize(disparity_vis, None, alpha=0, beta=255, 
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
        plt.title(f'Карта диспаратности ({method})\nВремя: {processing_time:.3f} сек')
        plt.colorbar()
        plt.axis('off')
        
        plt.tight_layout()
        plt.show()
    
    print(f"Время обработки {method}: {processing_time:.3f} секунд")
    
    return disparity, disparity_vis, processing_time


def postprocess_disparity(disparity, method='SGBM'):
    """
    Постобработка карты диспаратности
    
    Parameters:
    disparity: исходная карта диспаратности
    method: метод, который использовался для получения карты
    
    Returns:
    numpy.ndarray: обработанная карта диспаратности
    """
    print(f"Постобработка карты диспаратности ({method})")
    
    # Преобразование к правильному типу данных
    if method == 'SGBM':
        # Для SGBM применяем дополнительное взятие абсолютного значения и масштабирование
        disparity_processed = np.int16(disparity / 16.0)
    else:
        disparity_processed = disparity.copy()
    
    # Медианная фильтрация для уменьшения шума
    disparity_filtered = cv2.medianBlur(disparity_processed.astype(np.uint8), 5)
    
    # Нормализация для визуализации
    disparity_filtered = cv2.normalize(disparity_filtered, None, alpha=0, beta=255, 
                                      norm_type=cv2.NORM_MINMAX, dtype=cv2.CV_8U)
    
    return disparity_filtered


def calculate_depth_map(disparity, focal_length, baseline):
    """
    Вычисление карты глубины из карты диспаратности
    
    Parameters:
    disparity: карта диспаратности
    focal_length: фокусное расстояние в пикселях
    baseline: база (расстояние между камерами) в метрах
    
    Returns:
    numpy.ndarray: карта глубины
    """
    print(f"Вычисление карты глубины (f={focal_length}, b={baseline})")
    
    # Избегаем деления на ноль
    disparity = disparity.astype(np.float32)
    disparity[disparity <= 0] = 0.1
    
    # Вычисляем глубину: depth = (f * B) / disparity
    depth = (focal_length * baseline) / disparity
    
    # Ограничиваем максимальную глубину для лучшей визуализации
    depth = np.clip(depth, 0, 50)  # максимум 50 метров
    
    return depth


def visualize_3d(depth_map, original_image, downsample_factor=10):
    """
    Визуализация 3D-реконструкции сцены
    
    Parameters:
    depth_map: карта глубины
    original_image: исходное изображение
    downsample_factor: коэффициент прореживания для производительности
    """
    print("Создание 3D-визуализации...")
    
    h, w = depth_map.shape
    
    # Создаем сетку координат (прореживаем для производительности)
    x = np.arange(0, w, downsample_factor)
    y = np.arange(0, h, downsample_factor)
    x, y = np.meshgrid(x, y)
    
    # Получаем соответствующие значения глубины
    z = depth_map[::downsample_factor, ::downsample_factor]
    
    # Создаем 3D-plot
    fig = plt.figure(figsize=(12, 10))
    ax = fig.add_subplot(111, projection='3d')
    
    # Отображаем поверхность
    surf = ax.plot_surface(x, y, z, cmap='viridis', alpha=0.8)
    
    ax.set_xlabel('X (пиксели)')
    ax.set_ylabel('Y (пиксели)')
    ax.set_zlabel('Глубина (метры)')
    ax.set_title('3D реконструкция сцены')
    
    # Добавляем цветовую шкалу
    fig.colorbar(surf, shrink=0.5, aspect=5)
    
    plt.show()


def create_synthetic_stereo_pair():
    """
    Создание синтетической стереопары для тестирования
    """
    print("Создание синтетических тестовых изображений...")
    
    # Создаем папку для изображений
    images_dir = "images"
    if not os.path.exists(images_dir):
        os.makedirs(images_dir)
    
    # Создаем базовое изображение с различными геометрическими фигурами
    height, width = 400, 600
    img = np.zeros((height, width), dtype=np.uint8)
    
    # Добавляем различные объекты на разных глубинах
    # Прямоугольник на переднем плане
    cv2.rectangle(img, (50, 50), (200, 150), 255, -1)
    
    # Круг в центре
    cv2.circle(img, (300, 200), 80, 180, -1)
    
    # Треугольник справа
    pts = np.array([[450, 100], [500, 200], [400, 200]], np.int32)
    cv2.fillPoly(img, [pts], 120)
    
    # Добавляем текстуру
    for i in range(0, height, 20):
        cv2.line(img, (0, i), (width, i), 60, 1)
    
    for i in range(0, width, 20):
        cv2.line(img, (i, 0), (i, height), 60, 1)
    
    # Создаем правое изображение со смещением (имитация диспаратности)
    img_right = np.zeros_like(img)
    
    # Смещаем объекты на разные расстояния
    # Прямоугольник - большое смещение (близко)
    cv2.rectangle(img_right, (40, 50), (190, 150), 255, -1)
    
    # Круг - среднее смещение
    cv2.circle(img_right, (290, 200), 80, 180, -1)
    
    # Треугольник - малое смещение (далеко)
    pts_right = np.array([[445, 100], [495, 200], [395, 200]], np.int32)
    cv2.fillPoly(img_right, [pts_right], 120)
    
    # Добавляем текстуру с небольшим смещением
    for i in range(0, height, 20):
        cv2.line(img_right, (0, i), (width-2, i), 60, 1)
    
    for i in range(0, width, 20):
        cv2.line(img_right, (i-2, 0), (i-2, height), 60, 1)
    
    # Сохраняем изображения
    left_path = os.path.join(images_dir, "left_synthetic.png")
    right_path = os.path.join(images_dir, "right_synthetic.png")
    
    cv2.imwrite(left_path, img)
    cv2.imwrite(right_path, img_right)
    
    print(f"Синтетические изображения сохранены: {left_path}, {right_path}")
    
    return left_path, right_path


def compare_algorithms(imgL_path, imgR_path):
    """
    Сравнение алгоритмов BM и SGBM на одной стереопаре
    """
    print(f"\n{'='*80}")
    print("СРАВНЕНИЕ АЛГОРИТМОВ BM И SGBM")
    print(f"{'='*80}")
    
    results = {}
    
    # Тестируем BM
    print("\n--- Тестирование Block Matching (BM) ---")
    disparity_bm, disparity_vis_bm, time_bm = compute_disparity_map(
        imgL_path, imgR_path, method='BM', show=True
    )
    results['BM'] = {
        'disparity': disparity_bm,
        'disparity_vis': disparity_vis_bm,
        'time': time_bm
    }
    
    # Тестируем SGBM
    print("\n--- Тестирование Semi-Global Block Matching (SGBM) ---")
    disparity_sgbm, disparity_vis_sgbm, time_sgbm = compute_disparity_map(
        imgL_path, imgR_path, method='SGBM', show=True
    )
    results['SGBM'] = {
        'disparity': disparity_sgbm,
        'disparity_vis': disparity_vis_sgbm,
        'time': time_sgbm
    }
    
    # Сравнительная визуализация
    plt.figure(figsize=(20, 8))
    
    plt.subplot(1, 3, 1)
    imgL = cv2.imread(imgL_path, cv2.IMREAD_GRAYSCALE)
    plt.imshow(imgL, cmap='gray')
    plt.title('Исходное левое изображение')
    plt.axis('off')
    
    plt.subplot(1, 3, 2)
    plt.imshow(disparity_vis_bm, cmap='jet')
    plt.title(f'Block Matching\nВремя: {time_bm:.3f} сек')
    plt.colorbar()
    plt.axis('off')
    
    plt.subplot(1, 3, 3)
    plt.imshow(disparity_vis_sgbm, cmap='jet')
    plt.title(f'Semi-Global Block Matching\nВремя: {time_sgbm:.3f} сек')
    plt.colorbar()
    plt.axis('off')
    
    plt.tight_layout()
    plt.show()
    
    # Выводим сравнительную таблицу
    print(f"\n{'='*60}")
    print("СРАВНИТЕЛЬНАЯ ТАБЛИЦА РЕЗУЛЬТАТОВ")
    print(f"{'='*60}")
    print(f"{'Алгоритм':<15} {'Время (сек)':<12} {'Качество':<10}")
    print(f"{'-'*60}")
    print(f"{'BM':<15} {time_bm:<12.3f} {'Базовое':<10}")
    print(f"{'SGBM':<15} {time_sgbm:<12.3f} {'Высокое':<10}")
    
    return results


def main():
    """
    Основная функция для демонстрации работы алгоритмов
    """
    print("Лабораторная работа №3: Построение карт стереодиспаратности")
    print("="*80)
    
    # Создаем синтетические тестовые изображения
    left_path, right_path = create_synthetic_stereo_pair()
    
    # Сравниваем алгоритмы
    results = compare_algorithms(left_path, right_path)
    
    # Демонстрируем постобработку
    print("\n--- Постобработка карт диспаратности ---")
    
    for method in ['BM', 'SGBM']:
        if results[method]['disparity'] is not None:
            processed = postprocess_disparity(results[method]['disparity'], method)
            
            plt.figure(figsize=(15, 5))
            
            plt.subplot(1, 3, 1)
            plt.imshow(results[method]['disparity_vis'], cmap='jet')
            plt.title(f'{method} - Исходная карта')
            plt.colorbar()
            plt.axis('off')
            
            plt.subplot(1, 3, 2)
            plt.imshow(processed, cmap='jet')
            plt.title(f'{method} - После постобработки')
            plt.colorbar()
            plt.axis('off')
            
            # Вычисляем карту глубины
            depth_map = calculate_depth_map(processed, focal_length=700, baseline=0.1)
            
            plt.subplot(1, 3, 3)
            plt.imshow(depth_map, cmap='plasma')
            plt.title(f'{method} - Карта глубины')
            plt.colorbar(label='Глубина (м)')
            plt.axis('off')
            
            plt.tight_layout()
            plt.show()
            
            # 3D визуализация для SGBM (лучшее качество)
            if method == 'SGBM':
                imgL = cv2.imread(left_path, cv2.IMREAD_GRAYSCALE)
                visualize_3d(depth_map, imgL)
    
    print("\n" + "="*80)
    print("АНАЛИЗ РЕЗУЛЬТАТОВ:")
    print("- SGBM показывает более гладкие и точные карты диспаратности")
    print("- BM работает быстрее, но дает более шумные результаты")
    print("- Постобработка значительно улучшает качество карт")
    print("- 3D-реконструкция позволяет оценить пространственную структуру сцены")
    print("="*80)


if __name__ == "__main__":
    main()