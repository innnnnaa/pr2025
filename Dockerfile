FROM python:3.9-slim

# Встановлення робочої директорії
WORKDIR /app

# Копіювання файлу залежностей
COPY requirements.txt .

# Встановлення залежностей
RUN pip install --no-cache-dir -r requirements.txt

# Копіювання всього проекту
COPY . .

# Відкриття порту
EXPOSE 5000

# Змінні середовища
ENV FLASK_APP=app.py
ENV FLASK_ENV=production

# Запуск додатку через gunicorn
CMD ["gunicorn", "--bind", "0.0.0.0:5000", "--workers", "4", "--timeout", "120", "app:app"]