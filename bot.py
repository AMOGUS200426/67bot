import telebot
import cv2
import numpy as np
import pytesseract
import re
from PIL import Image
import io
import os

# Конфигурация
TOKEN = "z"  # Замените на ваш токен от BotFather

# Укажите путь к Tesseract (для Windows)
pytesseract.pytesseract.tesseract_cmd = r'C:\Program Files\tesseract.exe' #тут ваш установленный гитхаб

bot = telebot.TeleBot(TOKEN)

@bot.message_handler(commands=['start'])
def send_welcome(message):
    welcome_text = """
👋 Привет! Я бот для распознавания числа 67 на фотографиях.

📸 Просто отправь мне фото, и я скажу, есть ли на нём число 67.

🔍 Результат будет только один:
✅ ОБНАРУЖЕНО 67
❌ НЕ ОБНАРУЖЕНО 67

Просто отправь фото!
    """
    bot.send_message(message.chat.id, welcome_text)

@bot.message_handler(commands=['help'])
def send_help(message):
    help_text = """
🆘 **Помощь по использованию:**

1. Отправьте мне фотографию
2. Я проанализирую её
3. Получите ответ: обнаружено 67 или нет

**Что я ищу:**
- Цифры 6 и 7 рядом (67)
- Числа, содержащие 67 (167, 467, 672 и т.д.)

**Примеры:**
✅ На фото "Код 67" → ОБНАРУЖЕНО
✅ На фото "Цена 167 рублей" → ОБНАРУЖЕНО
❌ На фото "6 и 7 отдельно" → НЕ ОБНАРУЖЕНО
    """
    bot.send_message(message.chat.id, help_text, parse_mode='Markdown')

@bot.message_handler(content_types=['photo'])
def handle_photo(message):
    try:
        # Отправляем статус "печатает"
        bot.send_chat_action(message.chat.id, 'typing')
        
        # Получаем файл фото
        file_id = message.photo[-1].file_id
        file_info = bot.get_file(file_id)
        downloaded_file = bot.download_file(file_info.file_path)
        
        # Конвертируем в изображение для OpenCV
        image_stream = io.BytesIO(downloaded_file)
        pil_image = Image.open(image_stream)
        
        # Конвертируем PIL в numpy array для OpenCV
        opencv_image = cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)
        
        # Отправляем сообщение о начале обработки
        processing_msg = bot.send_message(message.chat.id, "🔄 Анализирую изображение...")
        
        # Проверяем наличие числа 67
        found_67 = check_for_67(opencv_image)
        
        # Удаляем сообщение об обработке
        bot.delete_message(message.chat.id, processing_msg.message_id)
        
        # Отправляем только результат
        if found_67:
            bot.send_message(message.chat.id, "✅ ОБНАРУЖЕНО 67")
        else:
            bot.send_message(message.chat.id, "❌ НЕ ОБНАРУЖЕНО 67")
        
    except Exception as e:
        bot.send_message(message.chat.id, f"❌ Ошибка при обработке: {str(e)}")

@bot.message_handler(func=lambda message: True)
def handle_text(message):
    bot.send_message(message.chat.id, "Пожалуйста, отправьте фото с числом 67!")

def preprocess_image(image):
    """Предобработка изображения для улучшения распознавания"""
    # Конвертируем в оттенки серого
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    
    # Список обработанных изображений
    processed_images = []
    
    # 1. Оригинальное изображение
    processed_images.append(gray)
    
    # 2. Увеличение контраста
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
    enhanced = clahe.apply(gray)
    processed_images.append(enhanced)
    
    # 3. Бинаризация (адаптивный порог)
    binary = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                                   cv2.THRESH_BINARY, 11, 2)
    processed_images.append(binary)
    
    # 4. Инверсия
    inverted = cv2.bitwise_not(gray)
    processed_images.append(inverted)
    
    # 5. Увеличение резкости
    kernel = np.array([[-1,-1,-1],
                       [-1, 9,-1],
                       [-1,-1,-1]])
    sharpened = cv2.filter2D(gray, -1, kernel)
    processed_images.append(sharpened)
    
    return processed_images

def check_for_67(image):
    """Проверяет наличие числа 67 на изображении (возвращает True/False)"""
    
    # Предобработка изображения
    processed_images = preprocess_image(image)
    
    # Пробуем разные настройки Tesseract
    configs = [
        '--oem 3 --psm 6',        # Блок текста
        '--oem 3 --psm 7',        # Одна строка текста
        '--oem 3 --psm 8',        # Одно слово
        '--oem 3 --psm 13',       # Необработанная строка
        '-c tessedit_char_whitelist=0123456789 --psm 6',  # Только цифры
        '-c tessedit_char_whitelist=0123456789 --psm 8',  # Только цифры, одно слово
        '--oem 1 --psm 6',        # LSTM только
    ]
    
    # Пробуем разные языки
    langs = ['eng', 'rus', 'eng+rus']
    
    for proc_img in processed_images:
        for lang in langs:
            for config in configs:
                try:
                    # Распознаем текст
                    text = pytesseract.image_to_string(proc_img, config=config, lang=lang)
                    
                    # Проверяем наличие "67" в тексте
                    if '67' in text:
                        return True
                    
                    # Ищем числа, содержащие 67
                    numbers = re.findall(r'\d+', text)
                    for num in numbers:
                        if '67' in num:
                            return True
                    
                    # Для русского текста ищем "шестьдесят семь" (упрощенно)
                    if 'шестьдесят семь' in text.lower() or '66' in text or '68' in text:
                        # Дополнительная проверка для русского текста
                        pass
                    
                except Exception as e:
                    # Игнорируем ошибки распознавания
                    continue
    
    return False

@bot.message_handler(commands=['test'])
def test_bot(message):
    """Тестовая команда для проверки работы бота"""
    test_text = """
🧪 **Бот работает!**

Готов к распознаванию числа 67.

Отправьте фото, и я отвечу только:
✅ ОБНАРУЖЕНО 67
❌ НЕ ОБНАРУЖЕНО 67
    """
    bot.send_message(message.chat.id, test_text, parse_mode='Markdown')

# Запуск бота
if __name__ == "__main__":
    print("🤖 Бот для распознавания числа 67 запущен...")
    print("📸 Ожидаю фотографии...")
    print("✅ Бот будет отвечать только: ОБНАРУЖЕНО 67 или НЕ ОБНАРУЖЕНО 67")
    
    # Проверка доступности Tesseract
    try:
        version = pytesseract.get_tesseract_version()
        print(f"✅ Tesseract OCR найден: {version}")
    except Exception as e:
        print("⚠️ Tesseract OCR не найден!")
        print("   Установите Tesseract:")
        print("   Windows: https://github.com/UB-Mannheim/tesseract/wiki")
        print("   Linux: sudo apt-get install tesseract-ocr")
        print("   Mac: brew install tesseract")
        print(f"   Ошибка: {e}")
    
    # Запускаем бота
    try:
        bot.infinity_polling()
    except Exception as e:
        print(f"❌ Ошибка при запуске бота: {e}")
