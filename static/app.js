document.addEventListener('DOMContentLoaded', function() {
    const form = document.getElementById('predictionForm');
    const submitBtn = document.getElementById('submitBtn');
    const loading = document.getElementById('loading');
    const result = document.getElementById('result');
    const error = document.getElementById('error');

    form.addEventListener('submit', async function(e) {
        e.preventDefault();
        
        // Збираємо дані з форми
        const formData = {
            area: parseInt(document.getElementById('area').value),
            bedrooms: parseInt(document.getElementById('bedrooms').value),
            bathrooms: parseInt(document.getElementById('bathrooms').value),
            stories: parseInt(document.getElementById('stories').value),
            mainroad: document.getElementById('mainroad').value,
            guestroom: document.getElementById('guestroom').value,
            basement: document.getElementById('basement').value,
            hotwaterheating: document.getElementById('hotwaterheating').value,
            airconditioning: document.getElementById('airconditioning').value,
            parking: parseInt(document.getElementById('parking').value),
            prefarea: document.getElementById('prefarea').value,
            furnishingstatus: document.getElementById('furnishingstatus').value
        };

        // Ховаємо попередні результати та помилки
        result.classList.remove('show');
        error.classList.remove('show');
        
        // Показуємо індикатор завантаження
        loading.classList.add('show');
        submitBtn.disabled = true;

        try {
            // Відправляємо POST запит до API
            const response = await fetch('/predict/price', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json',
                },
                body: JSON.stringify(formData)
            });

            const data = await response.json();

            if (response.ok) {
                // Відображаємо результати
                displayResults(data);
            } else {
                // Показуємо помилку
                showError(data.error || 'Помилка при виконанні прогнозування');
            }
        } catch (err) {
            showError('Помилка з\'єднання з сервером: ' + err.message);
        } finally {
            // Ховаємо індикатор завантаження
            loading.classList.remove('show');
            submitBtn.disabled = false;
        }
    });

    function displayResults(data) {
        // Форматуємо ціну
        const formattedPrice = new Intl.NumberFormat('uk-UA', {
            style: 'currency',
            currency: 'INR',
            maximumFractionDigits: 0
        }).format(data.predicted_price);

        const formattedMin = new Intl.NumberFormat('uk-UA', {
            style: 'currency',
            currency: 'USD',
            maximumFractionDigits: 0
        }).format(data.price_range.min);

        const formattedMax = new Intl.NumberFormat('uk-UA', {
            style: 'currency',
            currency: 'INR',
            maximumFractionDigits: 0
        }).format(data.price_range.max);

        // Відображаємо результати
        document.getElementById('predictedPrice').textContent = formattedPrice;
        document.getElementById('priceRange').textContent = 
            `Діапазон: ${formattedMin} - ${formattedMax}`;
        document.getElementById('confidence').textContent = 
            `${(data.confidence * 100).toFixed(1)}%`;

        // Показуємо блок з результатами
        result.classList.add('show');

        // Прокручуємо до результатів
        result.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
    }

    function showError(message) {
        error.textContent = '❌ ' + message;
        error.classList.add('show');
        error.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
    }

    // Додаткова валідація для form inputs
    const numericInputs = document.querySelectorAll('input[type="number"]');
    numericInputs.forEach(input => {
        input.addEventListener('input', function() {
            if (this.value < parseInt(this.min)) {
                this.value = this.min;
            }
            if (this.value > parseInt(this.max)) {
                this.value = this.max;
            }
        });
    });
});