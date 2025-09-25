import numpy as np
import cv2
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import os
from scipy.optimize import least_squares
import time

class SfMReconstruction:
    def __init__(self, image_folder):
        self.image_folder = image_folder
        self.images = []
        self.keypoints = []
        self.descriptors = []
        self.matches = []
        self.camera_matrices = []
        self.points_3d = []
        self.colors = []
        self.K = None  # Матрица камеры
        
    def load_images(self):
        """Загрузка изображений из папки"""
        if not os.path.exists(self.image_folder):
            print(f"Создаю папку для изображений: {self.image_folder}")
            os.makedirs(self.image_folder)
            print("Поместите изображения объекта (5-15 штук) в папку 'images'")
            return False
            
        image_files = sorted([f for f in os.listdir(self.image_folder) 
                            if f.endswith(('.jpg', '.png', '.jpeg'))])
        
        if len(image_files) < 2:
            print("Недостаточно изображений для реконструкции (минимум 2)")
            return False
            
        for img_file in image_files:
            img_path = os.path.join(self.image_folder, img_file)
            img = cv2.imread(img_path)
            if img is not None:
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                self.images.append(img)
            
        print(f"Загружено {len(self.images)} изображений")
        return True
    
    def extract_features(self):
        """Извлечение особенностей со всех изображений"""
        print("Извлечение особенностей...")
        start_time = time.time()
        
        sift = cv2.SIFT_create()
        
        for i, img in enumerate(self.images):
            gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
            kp, des = sift.detectAndCompute(gray, None)
            self.keypoints.append(kp)
            self.descriptors.append(des)
            print(f"  Изображение {i+1}: найдено {len(kp)} ключевых точек")
            
        elapsed_time = time.time() - start_time
        print(f"Извлечение особенностей завершено за {elapsed_time:.3f} сек")
    
    def match_features(self):
        """Сопоставление особенностей между последовательными изображениями"""
        print("Сопоставление особенностей...")
        start_time = time.time()
        
        bf = cv2.BFMatcher()
        
        for i in range(len(self.images) - 1):
            matches = bf.knnMatch(self.descriptors[i], self.descriptors[i + 1], k=2)
            
            # Применение ratio test Лоу
            good_matches = []
            for match_pair in matches:
                if len(match_pair) == 2:
                    m, n = match_pair
                    if m.distance < 0.7 * n.distance:
                        good_matches.append(m)
                        
            self.matches.append(good_matches)
            print(f"  Между изображениями {i+1} и {i+2}: {len(good_matches)} совпадений")
        
        elapsed_time = time.time() - start_time
        print(f"Сопоставление завершено за {elapsed_time:.3f} сек")
    
    def find_camera_poses(self):
        """Оценка параметров камеры и поз"""
        print("Оценка параметров камер...")
        start_time = time.time()
        
        # Предполагаем, что камера откалибрована (известна матрица камеры K)
        # Для простоты используем приближенные значения
        h, w = self.images[0].shape[:2]
        self.K = np.array([[max(w, h), 0, w/2],
                          [0, max(w, h), h/2],
                          [0, 0, 1]], dtype=np.float32)
        
        # Для первой камеры принимаем, что она находится в начале координат
        self.camera_matrices.append(np.eye(3, 4, dtype=np.float32))
        
        for i in range(len(self.matches)):
            if len(self.matches[i]) < 8:
                print(f"  Недостаточно совпадений для камеры {i+2}")
                continue
                
            # Получаем соответствующие точки
            pts1 = np.float32([self.keypoints[i][m.queryIdx].pt for m in self.matches[i]])
            pts2 = np.float32([self.keypoints[i+1][m.trainIdx].pt for m in self.matches[i]])
            
            # Вычисляем существенную матрицу
            E, mask = cv2.findEssentialMat(pts1, pts2, self.K, 
                                         method=cv2.RANSAC, prob=0.999, threshold=1.0)
            
            if E is not None:
                # Восстанавливаем относительную позу камеры
                _, R, t, mask = cv2.recoverPose(E, pts1, pts2, self.K)
                
                # Обновляем матрицу камеры
                if len(self.camera_matrices) > 0:
                    prev_matrix = self.camera_matrices[-1]
                    new_matrix = np.hstack((R, t))
                    # Композиция трансформаций
                    prev_R = prev_matrix[:, :3]
                    prev_t = prev_matrix[:, 3:4]
                    new_R = np.dot(prev_R, R)
                    new_t = prev_t + np.dot(prev_R, t)
                    new_matrix = np.hstack((new_R, new_t))
                else:
                    new_matrix = np.hstack((R, t))
                    
                self.camera_matrices.append(new_matrix)
                print(f"  Камера {i+2}: поза вычислена")
            else:
                print(f"  Камера {i+2}: не удалось вычислить позу")
        
        elapsed_time = time.time() - start_time
        print(f"Оценка камер завершена за {elapsed_time:.3f} сек")
    
    def triangulate_points(self):
        """Триангуляция 3D точек из соответствующих 2D точек"""
        print("Триангуляция 3D точек...")
        start_time = time.time()
        
        for i in range(min(len(self.matches), len(self.camera_matrices) - 1)):
            if len(self.matches[i]) < 8:
                continue
                
            pts1 = np.float32([self.keypoints[i][m.queryIdx].pt for m in self.matches[i]])
            pts2 = np.float32([self.keypoints[i+1][m.trainIdx].pt for m in self.matches[i]])
            
            # Создаем матрицы проекции
            P1 = np.dot(self.K, self.camera_matrices[i])
            P2 = np.dot(self.K, self.camera_matrices[i+1])
            
            # Триангуляция точек
            points_4d = cv2.triangulatePoints(P1, P2, pts1.T, pts2.T)
            
            # Преобразование из однородных координат
            points_3d = points_4d[:3] / points_4d[3]
            
            # Фильтрация точек (удаление точек за камерой и слишком далеких)
            valid_points = []
            valid_colors = []
            
            for j in range(points_3d.shape[1]):
                point = points_3d[:, j]
                # Проверяем, что точка находится перед камерой
                if point[2] > 0 and point[2] < 100:  # Разумные пределы глубины
                    valid_points.append(point)
                    
                    # Сохранение цвета точки
                    x, y = map(int, pts1[j])
                    if 0 <= y < self.images[i].shape[0] and 0 <= x < self.images[i].shape[1]:
                        color = self.images[i][y, x] / 255.0
                        valid_colors.append(color)
                    else:
                        valid_colors.append([0.5, 0.5, 0.5])  # Серый цвет по умолчанию
            
            self.points_3d.extend(valid_points)
            self.colors.extend(valid_colors)
            
            print(f"  Пара {i+1}-{i+2}: триангулировано {len(valid_points)} точек")
        
        elapsed_time = time.time() - start_time
        print(f"Триангуляция завершена за {elapsed_time:.3f} сек")
        print(f"Общее количество 3D точек: {len(self.points_3d)}")
    
    def visualize_reconstruction(self):
        """Визуализация 3D реконструкции"""
        if len(self.points_3d) == 0:
            print("Нет 3D точек для визуализации")
            return
            
        points_3d = np.array(self.points_3d)
        colors = np.array(self.colors)
        
        fig = plt.figure(figsize=(15, 10))
        
        # 3D визуализация облака точек
        ax = fig.add_subplot(121, projection='3d')
        ax.scatter(points_3d[:, 0], points_3d[:, 1], points_3d[:, 2], 
                  c=colors, s=1, alpha=0.6)
        ax.set_xlabel('X')
        ax.set_ylabel('Y')
        ax.set_zlabel('Z')
        ax.set_title('3D Reconstruction')
        
        # Визуализация позиций камер
        for i, cam_matrix in enumerate(self.camera_matrices):
            if cam_matrix.shape[1] == 4:
                R = cam_matrix[:, :3]
                t = cam_matrix[:, 3]
                # Позиция камеры в мировых координатах
                cam_pos = -np.dot(R.T, t)
                ax.scatter(cam_pos[0], cam_pos[1], cam_pos[2], 
                          c='red', s=100, marker='^')
                ax.text(cam_pos[0], cam_pos[1], cam_pos[2], 
                       f'Cam {i+1}', color='red', fontsize=8)
        
        # Визуализация одного из изображений с ключевыми точками
        ax2 = fig.add_subplot(122)
        img_idx = len(self.images) // 2
        if img_idx < len(self.keypoints) and len(self.keypoints[img_idx]) > 0:
            img_gray = cv2.cvtColor(self.images[img_idx], cv2.COLOR_RGB2GRAY)
            img_with_kp = cv2.drawKeypoints(img_gray, 
                                           self.keypoints[img_idx][:100], None,
                                           flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)
            ax2.imshow(img_with_kp, cmap='gray')
        else:
            ax2.imshow(self.images[img_idx])
        ax2.set_title(f'Image {img_idx+1} with Keypoints')
        ax2.axis('off')
        
        plt.tight_layout()
        plt.show()
        
        print(f"Реконструировано {len(points_3d)} 3D точек")
        print(f"Использовано {len(self.camera_matrices)} камер")
    
    def visualize_with_open3d(self):
        """Визуализация с использованием Open3D"""
        try:
            import open3d as o3d
            
            if len(self.points_3d) == 0:
                print("Нет 3D точек для визуализации")
                return
            
            pcd = o3d.geometry.PointCloud()
            pcd.points = o3d.utility.Vector3dVector(np.array(self.points_3d))
            pcd.colors = o3d.utility.Vector3dVector(np.array(self.colors))
            
            # Создание системы координат
            coordinate_frame = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.1)
            
            # Визуализация
            print("Открытие 3D визуализации в Open3D...")
            o3d.visualization.draw_geometries([pcd, coordinate_frame],
                                            window_name="3D Reconstruction",
                                            width=800, height=600)
            
        except ImportError:
            print("Open3D не установлен. Используется matplotlib визуализация")
            self.visualize_reconstruction()
    
    def create_synthetic_images(self):
        """Создание синтетических изображений для тестирования"""
        print("Создание синтетических изображений для демонстрации...")
        
        # Создаем простую 3D сцену (куб)
        cube_points = np.array([
            [-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1],  # задняя грань
            [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1]       # передняя грань
        ]) * 2 + [0, 0, 5]  # смещение по Z
        
        # Параметры камеры
        K = np.array([[400, 0, 200], [0, 400, 150], [0, 0, 1]], dtype=np.float32)
        
        # Создаем несколько видов
        angles = np.linspace(0, 2*np.pi, 8, endpoint=False)
        
        for i, angle in enumerate(angles):
            # Позиция камеры по кругу
            cam_pos = np.array([3*np.cos(angle), 0, 3*np.sin(angle) + 5])
            
            # Матрица вращения (камера смотрит в центр)
            look_at = np.array([0, 0, 5]) - cam_pos
            look_at = look_at / np.linalg.norm(look_at)
            
            # Создаем изображение 400x300
            img = np.ones((300, 400, 3), dtype=np.uint8) * 200  # серый фон
            
            # Проецируем точки куба
            for point in cube_points:
                # Простая проекция (без учета поворота камеры)
                rel_pos = point - cam_pos
                if rel_pos[2] > 0:  # точка перед камерой
                    x = int(K[0,0] * rel_pos[0] / rel_pos[2] + K[0,2])
                    y = int(K[1,1] * rel_pos[1] / rel_pos[2] + K[1,2])
                    if 0 <= x < 400 and 0 <= y < 300:
                        cv2.circle(img, (x, y), 5, (0, 255, 0), -1)
            
            # Добавляем текстуру (случайные точки)
            for _ in range(100):
                x, y = np.random.randint(0, 400), np.random.randint(0, 300)
                cv2.circle(img, (x, y), 2, (np.random.randint(0, 255), 
                                           np.random.randint(0, 255), 
                                           np.random.randint(0, 255)), -1)
            
            # Сохраняем изображение
            img_path = os.path.join(self.image_folder, f'synthetic_{i+1:02d}.jpg')
            cv2.imwrite(img_path, cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
        
        print(f"Создано {len(angles)} синтетических изображений в папке '{self.image_folder}'")
    
    def run_reconstruction(self):
        """Запуск полного pipeline реконструкции"""
        print("=== Запуск 3D реконструкции (Structure from Motion) ===")
        total_start_time = time.time()
        
        # Загрузка изображений
        if not self.load_images():
            print("Создаю синтетические изображения для демонстрации...")
            self.create_synthetic_images()
            if not self.load_images():
                print("Ошибка: не удалось загрузить изображения")
                return
        
        if len(self.images) < 2:
            print("Ошибка: недостаточно изображений для реконструкции")
            return
        
        # Основной pipeline
        self.extract_features()
        self.match_features()
        self.find_camera_poses()
        self.triangulate_points()
        
        total_time = time.time() - total_start_time
        print(f"\n=== Реконструкция завершена за {total_time:.3f} сек ===")
        
        # Статистика
        print(f"Статистика:")
        print(f"  - Изображений: {len(self.images)}")
        print(f"  - Камер: {len(self.camera_matrices)}")
        print(f"  - 3D точек: {len(self.points_3d)}")
        
        # Визуализация
        print("\nВизуализация результатов...")
        self.visualize_reconstruction()
        
        # Попытка использовать Open3D для лучшей визуализации
        try:
            self.visualize_with_open3d()
        except:
            pass

def main():
    """Главная функция"""
    # Путь к папке с изображениями
    image_folder = "images"
    
    print("3D реконструкция по множественным изображениям")
    print("=" * 50)
    print("Поместите 5-15 изображений объекта в папку 'images'")
    print("Изображения должны быть сняты с разных ракурсов с перекрытием")
    print("=" * 50)
    
    # Создание и запуск реконструктора
    reconstructor = SfMReconstruction(image_folder)
    reconstructor.run_reconstruction()

if __name__ == "__main__":
    main()