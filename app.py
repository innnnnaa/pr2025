from flask import Flask, request, jsonify, render_template
import joblib
import pandas as pd
import numpy as np
import os

app = Flask(__name__)

# Завантаження моделі та scaler при старті
try:
    price_model = joblib.load('models/house_price_model.pkl')
    scaler = joblib.load('models/scaler.pkl')
    feature_names = joblib.load('models/feature_names.pkl')
    print("Модель та scaler успішно завантажено!")
    print(f"Очікувані ознаки: {len(feature_names)}")
except Exception as e:
    print(f"Помилка завантаження моделі: {e}")
    price_model = None
    scaler = None
    feature_names = None

@app.route('/')
def home():
    """Головна сторінка з формою"""
    return render_template('index.html')

@app.route('/predict/price', methods=['POST'])
def predict_house_price():
    """Ендпоінт для прогнозування ціни нерухомості"""
    try:
        if price_model is None or scaler is None:
            return jsonify({'error': 'Модель не завантажена'}), 500
        
        # Отримання даних з запиту
        data = request.json
        
        # Конвертація в DataFrame
        df = pd.DataFrame([data])
        
        # Інженерія ознак (аналогічно до train_model.py)
        # Конвертуємо категоріальні змінні
        binary_cols = ['mainroad', 'guestroom', 'basement', 'hotwaterheating', 
                       'airconditioning', 'prefarea']
        for col in binary_cols:
            if col in df.columns:
                if df[col].dtype == 'object':
                    df[col] = df[col].map({'yes': 1, 'no': 0})
        
        # One-hot encoding для furnishingstatus
        if 'furnishingstatus' in df.columns:
            df = pd.get_dummies(df, columns=['furnishingstatus'], prefix='furnishing')
        
        # Створюємо додаткові ознаки
        df['price_per_area'] = df['area'] / df['area']  # Буде 1, але структура потрібна
        df['room_density'] = df['bedrooms'] / df['area']
        df['bathroom_bedroom_ratio'] = df['bathrooms'] / df['bedrooms']
        df['total_rooms'] = df['bedrooms'] + df['bathrooms']
        
        # Переконуємось, що всі необхідні колонки присутні
        for feature in feature_names:
            if feature not in df.columns:
                df[feature] = 0
        
        # Упорядковуємо колонки відповідно до тренування
        df = df[feature_names]
        
        # Масштабування ознак
        features_scaled = scaler.transform(df)
        
        # Прогнозування
        prediction = price_model.predict(features_scaled)
        predicted_price = float(prediction[0])
        
        # Розрахунок діапазону цін (±5%)
        price_range = {
            'min': float(predicted_price * 0.95),
            'max': float(predicted_price * 1.05)
        }
        
        # Імітація confidence (для XGBoost немає predict_proba)
        # Використовуємо константу або розраховуємо на основі метрик
        confidence = 0.85
        
        response = {
            'predicted_price': predicted_price,
            'price_range': price_range,
            'confidence': confidence,
            'currency': 'INR'
        }
        
        return jsonify(response), 200
        
    except Exception as e:
        return jsonify({'error': str(e)}), 400

@app.route('/health', methods=['GET'])
def health_check():
    """Перевірка стану сервісу"""
    status = {
        'status': 'healthy',
        'model_loaded': price_model is not None,
        'scaler_loaded': scaler is not None
    }
    return jsonify(status), 200

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)