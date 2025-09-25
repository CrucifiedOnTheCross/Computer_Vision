import cv2
import numpy as np
import matplotlib.pyplot as plt
import os
import time

def compare_images(img1_path, img2_path, detector_type='SIFT'):
    """
    Функция для сравнения двух изображений с помощью детектора SIFT или ORB.
    Визуализирует найденные совпадения ключевых точек.
    
    Parameters:
    img1_path (str): Путь к первому изображению (эталон)
    img2_path (str): Путь ко второму изображению (тестовое)
    detector_type (str): Тип детектора ('SIFT' или 'ORB')
    
    Returns:
    dict: Словарь с результатами анализа
    """
    # Загрузка изображений в оттенках серого
    img1 = cv2.imread(img1_path, cv2.IMREAD_GRAYSCALE)
    img2 = cv2.imread(img2_path, cv2.IMREAD_GRAYSCALE)
    
    if img1 is None or img2 is None:
        print(f"Ошибка: Не удалось загрузить одно из изображений. Проверьте пути:")
        print(f"  Эталон: {img1_path}")
        print(f"  Тестовое: {img2_path}")
        return None
    
    # Инициализация детектора
    if detector_type.upper() == 'SIFT':
        detector = cv2.SIFT_create()
        norm_type = cv2.NORM_L2
    elif detector_type.upper() == 'ORB':
        detector = cv2.ORB_create()
        norm_type = cv2.NORM_HAMMING
    else:
        print("Ошибка: Детектор должен быть 'SIFT' или 'ORB'")
        return None
    
    # Измерение времени детекции ключевых точек
    start_time = time.time()
    
    # Поиск ключевых точек и дескрипторов
    kp1, des1 = detector.detectAndCompute(img1, None)
    kp2, des2 = detector.detectAndCompute(img2, None)
    
    detection_time = time.time() - start_time
    
    if des1 is None or des2 is None:
        print("Ошибка: Не удалось найти дескрипторы на одном из изображений")
        return None
    
    # Визуализация ключевых точек на изображениях
    img1_kp = cv2.drawKeypoints(img1, kp1, None, color=(0, 255, 0))
    img2_kp = cv2.drawKeypoints(img2, kp2, None, color=(0, 255, 0))
    
    # Инициализация matcher с использованием соответствующей нормы
    matcher = cv2.BFMatcher(norm_type)
    
    # Измерение времени сопоставления
    start_time = time.time()
    
    # Сопоставление дескрипторов
    matches = matcher.knnMatch(des1, des2, k=2)  # k=2 для ratio test
    
    matching_time = time.time() - start_time
    
    # Применение ratio test Лоу для отбора хороших совпадений
    good_matches = []
    ratio_threshold = 0.75  # Можно настраивать
    
    for match_pair in matches:
        if len(match_pair) == 2:  # Убеждаемся, что есть два ближайших соседа
            m, n = match_pair
            if m.distance < ratio_threshold * n.distance:
                good_matches.append(m)
    
    # Результаты для возврата
    results = {
        'detector_type': detector_type,
        'keypoints_img1': len(kp1),
        'keypoints_img2': len(kp2),
        'total_matches': len(matches),
        'good_matches': len(good_matches),
        'detection_time': detection_time,
        'matching_time': matching_time,
        'inliers_count': 0,
        'homography_found': False
    }
    
    # Проверка, найдено ли достаточно хороших совпадений для поиска гомографии
    MIN_MATCHES = 10  # Минимальное количество совпадений для попытки найти гомографию
    
    if len(good_matches) > MIN_MATCHES:
        # Подготовка точек для findHomography
        src_pts = np.float32([kp1[m.queryIdx].pt for m in good_matches]).reshape(-1, 1, 2)
        dst_pts = np.float32([kp2[m.trainIdx].pt for m in good_matches]).reshape(-1, 1, 2)
        
        # Поиск гомографии с использованием RANSAC для удаления выбросов
        M, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)
        
        if M is not None:
            # mask - маска, где 1 обозначает inliers (хорошие точки), 0 - outliers (выбросы)
            matches_mask = mask.ravel().tolist()
            
            # Подсчет количества inliers
            inliers_count = np.sum(mask)
            results['inliers_count'] = inliers_count
            results['homography_found'] = True
            
            print(f"Количество совпадений-inliers после RANSAC: {inliers_count}")
            
            # Визуализация ТОЛЬКО inliers совпадений
            draw_params = dict(matchColor=(0, 255, 0),  # Рисовать совпадения зеленым
                             singlePointColor=None,
                             matchesMask=matches_mask,  # Рисовать только inliers
                             flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
            
            img_inliers = cv2.drawMatches(img1, kp1, img2, kp2, good_matches, None, **draw_params)
            img_inliers_rgb = cv2.cvtColor(img_inliers, cv2.COLOR_BGR2RGB)
        else:
            matches_mask = None
            img_inliers_rgb = None
            print("Не удалось найти гомографию")
    else:
        print(f"Недостаточно хороших совпадений найдено ({len(good_matches)}/{MIN_MATCHES}). Невозможно найти гомографию.")
        matches_mask = None
        img_inliers_rgb = None
    
    # Визуализация всех хороших совпадений
    img_matches = cv2.drawMatches(img1, kp1, img2, kp2, good_matches[:30], None, 
                                 flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
    
    # Конвертация BGR (который использует OpenCV) в RGB (который использует matplotlib)
    img_matches_rgb = cv2.cvtColor(img_matches, cv2.COLOR_BGR2RGB)
    
    # Построение графиков
    plt.figure(figsize=(20, 15))
    
    # Ключевые точки на эталоне
    plt.subplot(3, 2, 1)
    plt.imshow(img1_kp, cmap='gray')
    plt.title(f'Ключевые точки на эталоне ({len(kp1)})')
    plt.axis('off')
    
    # Ключевые точки на тестовом изображении
    plt.subplot(3, 2, 2)
    plt.imshow(img2_kp, cmap='gray')
    plt.title(f'Ключевые точки на тестовом изображении ({len(kp2)})')
    plt.axis('off')
    
    # Все хорошие совпадения
    plt.subplot(3, 1, 2)
    plt.imshow(img_matches_rgb)
    plt.title(f'Сопоставления с помощью {detector_type}. Всего хороших совпадений: {len(good_matches)}')
    plt.axis('off')
    
    # Inliers совпадения (если найдены)
    if img_inliers_rgb is not None:
        plt.subplot(3, 1, 3)
        plt.imshow(img_inliers_rgb)
        plt.title(f'Inliers совпадения (RANSAC) для {detector_type}. Кол-во: {results["inliers_count"]}')
        plt.axis('off')
    
    plt.tight_layout()
    plt.show()
    
    # Вывод численных результатов в консоль
    print(f"\n=== Результаты для {detector_type} ===")
    print(f"Количество ключевых точек на эталоне: {len(kp1)}")
    print(f"Количество ключевых точек на тестовом изображении: {len(kp2)}")
    print(f"Общее количество совпадений: {len(matches)}")
    print(f"Количество хороших совпадений после ratio test: {len(good_matches)}")
    print(f"Время детекции ключевых точек: {detection_time:.4f} сек")
    print(f"Время сопоставления: {matching_time:.4f} сек")
    
    if results['homography_found']:
        print(f"Количество inliers после RANSAC: {results['inliers_count']}")
    else:
        print("Гомография не найдена")
    
    return results

def analyze_image_pair(reference_path, test_path, test_name):
    """
    Анализирует пару изображений с помощью SIFT и ORB
    
    Parameters:
    reference_path (str): Путь к эталонному изображению
    test_path (str): Путь к тестовому изображению
    test_name (str): Название теста для отчета
    
    Returns:
    dict: Результаты анализа для обоих алгоритмов
    """
    print(f"\n{'='*60}")
    print(f"АНАЛИЗ: {test_name}")
    print(f"{'='*60}")
    
    results = {}
    
    # Анализ с SIFT
    print(f"\n--- Анализ с SIFT ---")
    sift_results = compare_images(reference_path, test_path, 'SIFT')
    if sift_results:
        results['SIFT'] = sift_results
    
    # Анализ с ORB
    print(f"\n--- Анализ с ORB ---")
    orb_results = compare_images(reference_path, test_path, 'ORB')
    if orb_results:
        results['ORB'] = orb_results
    
    return results

def create_sample_images():
    """
    Создает примеры изображений для тестирования (простые геометрические фигуры)
    """
    # Создаем папку для изображений
    images_dir = "images"
    if not os.path.exists(images_dir):
        os.makedirs(images_dir)
    
    # Создаем эталонное изображение (прямоугольник с кругом)
    reference = np.zeros((400, 400), dtype=np.uint8)
    cv2.rectangle(reference, (100, 100), (300, 300), 255, -1)
    cv2.circle(reference, (200, 200), 50, 0, -1)
    cv2.putText(reference, "REFERENCE", (120, 350), cv2.FONT_HERSHEY_SIMPLEX, 0.7, 128, 2)
    cv2.imwrite(os.path.join(images_dir, "reference.jpg"), reference)
    
    # Создаем тестовое изображение (масштабированное)
    scaled = cv2.resize(reference, (300, 300))
    scaled_padded = np.zeros((400, 400), dtype=np.uint8)
    scaled_padded[50:350, 50:350] = scaled
    cv2.imwrite(os.path.join(images_dir, "scaled.jpg"), scaled_padded)
    
    # Создаем повернутое изображение
    center = (200, 200)
    rotation_matrix = cv2.getRotationMatrix2D(center, 45, 1.0)
    rotated = cv2.warpAffine(reference, rotation_matrix, (400, 400))
    cv2.imwrite(os.path.join(images_dir, "rotated.jpg"), rotated)
    
    # Создаем изображение с изменением яркости
    bright = cv2.convertScaleAbs(reference, alpha=1.5, beta=30)
    cv2.imwrite(os.path.join(images_dir, "bright.jpg"), bright)
    
    # Создаем изображение с частичной окклюзией
    occluded = reference.copy()
    cv2.rectangle(occluded, (150, 150), (250, 250), 0, -1)
    cv2.imwrite(os.path.join(images_dir, "occluded.jpg"), occluded)
    
    print(f"Созданы примеры изображений в папке '{images_dir}':")
    print("- reference.jpg (эталон)")
    print("- scaled.jpg (масштабированное)")
    print("- rotated.jpg (повернутое на 45°)")
    print("- bright.jpg (изменение яркости)")
    print("- occluded.jpg (частичная окклюзия)")

def main():
    """
    Основная функция для запуска анализа
    """
    print("Лабораторная работа №2: Распознавание и сопоставление изображений")
    print("Алгоритмы: SIFT и ORB")
    
    # Создаем примеры изображений, если их нет
    images_dir = "images"
    reference_path = os.path.join(images_dir, "reference.jpg")
    
    if not os.path.exists(reference_path):
        print("\nСоздание примеров изображений...")
        create_sample_images()
    
    # Список тестовых изображений
    test_cases = [
        ("scaled.jpg", "Масштабирование"),
        ("rotated.jpg", "Поворот на 45°"),
        ("bright.jpg", "Изменение яркости"),
        ("occluded.jpg", "Частичная окклюзия")
    ]
    
    all_results = {}
    
    # Анализируем каждую пару изображений
    for test_file, test_name in test_cases:
        test_path = os.path.join(images_dir, test_file)
        if os.path.exists(test_path):
            results = analyze_image_pair(reference_path, test_path, test_name)
            all_results[test_name] = results
        else:
            print(f"Предупреждение: Файл {test_path} не найден")
    
    # Выводим сводную таблицу результатов
    print(f"\n{'='*80}")
    print("СВОДНАЯ ТАБЛИЦА РЕЗУЛЬТАТОВ")
    print(f"{'='*80}")
    
    header = f"{'Тест':<20} {'Алгоритм':<8} {'КТ1':<6} {'КТ2':<6} {'Совп.':<6} {'Хор.':<6} {'Inliers':<8} {'Время дет.':<10} {'Время сопост.':<12}"
    print(header)
    print("-" * len(header))
    
    for test_name, results in all_results.items():
        for algo in ['SIFT', 'ORB']:
            if algo in results:
                r = results[algo]
                print(f"{test_name:<20} {algo:<8} {r['keypoints_img1']:<6} {r['keypoints_img2']:<6} "
                      f"{r['total_matches']:<6} {r['good_matches']:<6} {r['inliers_count']:<8} "
                      f"{r['detection_time']:<10.4f} {r['matching_time']:<12.4f}")

if __name__ == "__main__":
    main()