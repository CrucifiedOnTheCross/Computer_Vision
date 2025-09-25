import cv2
import time


def main():
    # Загрузка изображения
    image = cv2.imread('input.jpg')
    if image is None:
        print("Ошибка: изображение не найдено.")
        return

    # Преобразование в оттенки серого
    start_time = time.time()
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gray_time = time.time() - start_time
    print(f'Время преобразования в оттенки серого: {gray_time:.4f} секунд')

    # Применение Gaussian Blur
    start_time = time.time()
    blurred = cv2.GaussianBlur(gray, (7, 7), 1.5)
    blur_time = time.time() - start_time
    print(f'Время размытия Gaussian Blur: {blur_time:.4f} секунд')

    # Применение оператора Собеля
    start_time = time.time()
    sobel_x = cv2.Sobel(blurred, cv2.CV_64F, 1, 0, ksize=3)
    sobel_y = cv2.Sobel(blurred, cv2.CV_64F, 0, 1, ksize=3)
    sobel = cv2.magnitude(sobel_x, sobel_y)
    sobel = cv2.convertScaleAbs(sobel)
    sobel_time = time.time() - start_time
    print(f'Время применения оператора Собеля: {sobel_time:.4f} секунд')

    # Отображение результатов
    cv2.imshow('Оригинал', image)
    cv2.imshow('Оттенки серого', gray)
    cv2.imshow('Gaussian Blur', blurred)
    cv2.imshow('Оператор Собеля', sobel)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == '__main__':
    main()