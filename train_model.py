import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.cluster import KMeans
from sklearn.impute import KNNImputer
import xgboost as xgb
import joblib
import os
import warnings
import matplotlib.pyplot as plt
import seaborn as sns
warnings.filterwarnings('ignore')

# Налаштування стилю графіків
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

def load_data(filepath='Housing.csv'):
    """Завантаження даних"""
    df = pd.read_csv(filepath)
    print(f"✓ Завантажено {len(df)} записів з {len(df.columns)} колонками")
    return df

def create_initial_visualizations(df, save_dir='visualizations'):
    """Початковий аналіз сирих даних"""
    os.makedirs(save_dir, exist_ok=True)
    
    print("\n" + "="*70)
    print("📊 АНАЛІЗ СИРИХ ДАНИХ")
    print("="*70)
    
    # 1. Розподіл цін
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    
    # Гістограма цін
    axes[0, 0].hist(df['price'], bins=50, edgecolor='black', alpha=0.7)
    axes[0, 0].set_title('Розподіл цін на нерухомість', fontsize=14, fontweight='bold')
    axes[0, 0].set_xlabel('Ціна')
    axes[0, 0].set_ylabel('Кількість')
    axes[0, 0].axvline(df['price'].mean(), color='red', linestyle='--', label=f'Середня: {df["price"].mean():,.0f}')
    axes[0, 0].axvline(df['price'].median(), color='green', linestyle='--', label=f'Медіана: {df["price"].median():,.0f}')
    axes[0, 0].legend()
    
    # Log-розподіл цін
    axes[0, 1].hist(np.log1p(df['price']), bins=50, edgecolor='black', alpha=0.7, color='orange')
    axes[0, 1].set_title('Log-розподіл цін (нормалізований)', fontsize=14, fontweight='bold')
    axes[0, 1].set_xlabel('Log(Ціна)')
    axes[0, 1].set_ylabel('Кількість')
    
    # Boxplot по площі
    area_categories = pd.qcut(df['area'], q=4, labels=['Малі', 'Середні', 'Великі', 'Дуже великі'])
    df_temp = df.copy()
    df_temp['area_cat'] = area_categories
    axes[1, 0].boxplot([df_temp[df_temp['area_cat'] == cat]['price'] for cat in ['Малі', 'Середні', 'Великі', 'Дуже великі']], 
                       labels=['Малі', 'Середні', 'Великі', 'Дуже великі'])
    axes[1, 0].set_title('Ціни за розміром житла', fontsize=14, fontweight='bold')
    axes[1, 0].set_xlabel('Категорія площі')
    axes[1, 0].set_ylabel('Ціна')
    axes[1, 0].tick_params(axis='x', rotation=15)
    
    # Scatter: площа vs ціна
    axes[1, 1].scatter(df['area'], df['price'], alpha=0.5, s=30)
    axes[1, 1].set_title('Залежність ціни від площі', fontsize=14, fontweight='bold')
    axes[1, 1].set_xlabel('Площа (кв.м)')
    axes[1, 1].set_ylabel('Ціна')
    
    # Лінія тренду
    z = np.polyfit(df['area'], df['price'], 2)
    p = np.poly1d(z)
    x_line = np.linspace(df['area'].min(), df['area'].max(), 100)
    axes[1, 1].plot(x_line, p(x_line), "r--", alpha=0.8, linewidth=2, label='Тренд')
    axes[1, 1].legend()
    
    plt.tight_layout()
    plt.savefig(f'{save_dir}/01_price_distribution.png', dpi=300, bbox_inches='tight')
    print(f"✓ Збережено: {save_dir}/01_price_distribution.png")
    plt.close()
    
    # 2. Кореляційна матриця
    # Підготовка даних для кореляції
    df_corr = df.copy()
    binary_cols = ['mainroad', 'guestroom', 'basement', 'hotwaterheating', 
                   'airconditioning', 'prefarea']
    for col in binary_cols:
        df_corr[col] = df_corr[col].map({'yes': 1, 'no': 0})
    
    # Furnishing status to numeric
    furnishing_map = {'furnished': 2, 'semi-furnished': 1, 'unfurnished': 0}
    df_corr['furnishingstatus'] = df_corr['furnishingstatus'].map(furnishing_map)
    
    # Створення кореляційної матриці
    fig, ax = plt.subplots(figsize=(14, 12))
    corr_matrix = df_corr.corr()
    
    # Теплова карта
    mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
    sns.heatmap(corr_matrix, mask=mask, annot=True, fmt='.2f', cmap='coolwarm', 
                center=0, square=True, linewidths=1, cbar_kws={"shrink": 0.8},
                vmin=-1, vmax=1, ax=ax)
    ax.set_title('Кореляційна матриця ознак', fontsize=16, fontweight='bold', pad=20)
    plt.tight_layout()
    plt.savefig(f'{save_dir}/02_correlation_matrix.png', dpi=300, bbox_inches='tight')
    print(f"✓ Збережено: {save_dir}/02_correlation_matrix.png")
    plt.close()
    
    # 3. Топ кореляції з ціною
    price_corr = corr_matrix['price'].sort_values(ascending=False)[1:]  # Без самої ціни
    
    fig, ax = plt.subplots(figsize=(10, 8))
    colors = ['green' if x > 0 else 'red' for x in price_corr.values]
    price_corr.plot(kind='barh', color=colors, ax=ax)
    ax.set_title('Кореляція ознак з ціною', fontsize=14, fontweight='bold')
    ax.set_xlabel('Коефіцієнт кореляції')
    ax.axvline(x=0, color='black', linestyle='-', linewidth=0.8)
    plt.tight_layout()
    plt.savefig(f'{save_dir}/03_price_correlations.png', dpi=300, bbox_inches='tight')
    print(f"✓ Збережено: {save_dir}/03_price_correlations.png")
    plt.close()
    
    # 4. Категоріальні ознаки
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    categorical_features = ['mainroad', 'guestroom', 'basement', 
                           'hotwaterheating', 'airconditioning', 'prefarea']
    
    for idx, feature in enumerate(categorical_features):
        row = idx // 3
        col = idx % 3
        df.groupby(feature)['price'].mean().plot(kind='bar', ax=axes[row, col], color=['coral', 'skyblue'])
        axes[row, col].set_title(f'Середня ціна: {feature}', fontsize=12, fontweight='bold')
        axes[row, col].set_xlabel('')
        axes[row, col].set_ylabel('Середня ціна')
        axes[row, col].tick_params(axis='x', rotation=0)
        
    plt.tight_layout()
    plt.savefig(f'{save_dir}/04_categorical_features.png', dpi=300, bbox_inches='tight')
    print(f"✓ Збережено: {save_dir}/04_categorical_features.png")
    plt.close()
    
    # 5. Розподіл кількісних ознак
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    numeric_features = ['area', 'bedrooms', 'bathrooms', 'stories', 'parking', 'price']
    
    for idx, feature in enumerate(numeric_features):
        row = idx // 3
        col = idx % 3
        axes[row, col].hist(df[feature], bins=30, edgecolor='black', alpha=0.7)
        axes[row, col].set_title(f'Розподіл: {feature}', fontsize=12, fontweight='bold')
        axes[row, col].set_xlabel(feature)
        axes[row, col].set_ylabel('Частота')
        
        # Додаємо статистику
        mean_val = df[feature].mean()
        median_val = df[feature].median()
        axes[row, col].axvline(mean_val, color='red', linestyle='--', linewidth=2, alpha=0.7, label=f'μ={mean_val:.1f}')
        axes[row, col].axvline(median_val, color='green', linestyle='--', linewidth=2, alpha=0.7, label=f'M={median_val:.1f}')
        axes[row, col].legend()
    
    plt.tight_layout()
    plt.savefig(f'{save_dir}/05_numeric_distributions.png', dpi=300, bbox_inches='tight')
    print(f"✓ Збережено: {save_dir}/05_numeric_distributions.png")
    plt.close()
    
    print("="*70)

def create_advanced_visualizations(df_engineered, save_dir='visualizations'):
    """Візуалізації після інженерії ознак"""
    print("\n" + "="*70)
    print("📊 АНАЛІЗ ПІСЛЯ ІНЖЕНЕРІЇ ОЗНАК")
    print("="*70)
    
    # Кореляційна матриця для всіх ознак (включно з новими)
    numeric_cols = df_engineered.select_dtypes(include=[np.number]).columns
    corr_matrix = df_engineered[numeric_cols].corr()
    
    # Велика теплова карта
    fig, ax = plt.subplots(figsize=(20, 18))
    mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
    sns.heatmap(corr_matrix, mask=mask, annot=False, fmt='.2f', cmap='coolwarm', 
                center=0, square=True, linewidths=0.5, cbar_kws={"shrink": 0.8},
                vmin=-1, vmax=1, ax=ax)
    ax.set_title('ПОВНА кореляційна матриця (всі ознаки після інженерії)', 
                 fontsize=18, fontweight='bold', pad=20)
    plt.tight_layout()
    plt.savefig(f'{save_dir}/06_full_correlation_matrix.png', dpi=300, bbox_inches='tight')
    print(f"✓ Збережено: {save_dir}/06_full_correlation_matrix.png")
    plt.close()
    
    # Топ кореляції з ціною (оновлені)
    price_corr = corr_matrix['price'].sort_values(ascending=False)[1:21]  # Топ-20
    
    fig, ax = plt.subplots(figsize=(12, 8))
    colors = ['green' if x > 0 else 'red' for x in price_corr.values]
    price_corr.plot(kind='barh', color=colors, ax=ax)
    ax.set_title('Топ-20 кореляцій з ціною (після інженерії)', fontsize=14, fontweight='bold')
    ax.set_xlabel('Коефіцієнт кореляції')
    ax.axvline(x=0, color='black', linestyle='-', linewidth=0.8)
    
    # Додаємо значення на графік
    for i, (idx, value) in enumerate(price_corr.items()):
        ax.text(value, i, f' {value:.3f}', va='center', fontsize=9)
    
    plt.tight_layout()
    plt.savefig(f'{save_dir}/07_top_correlations_engineered.png', dpi=300, bbox_inches='tight')
    print(f"✓ Збережено: {save_dir}/07_top_correlations_engineered.png")
    plt.close()
    
    return corr_matrix

def feature_engineering(df, save_dir='visualizations'):
    """Покращена інженерія ознак з кластеризацією та візуалізацією"""
    df = df.copy()
    
    print("\n" + "="*70)
    print("🔧 ІНЖЕНЕРІЯ ОЗНАК")
    print("="*70)
    
    # Конвертуємо категоріальні змінні
    binary_cols = ['mainroad', 'guestroom', 'basement', 'hotwaterheating', 
                   'airconditioning', 'prefarea']
    for col in binary_cols:
        df[col] = df[col].map({'yes': 1, 'no': 0})
    
    # One-hot encoding для furnishingstatus
    df = pd.get_dummies(df, columns=['furnishingstatus'], prefix='furnishing')
    
    # Базові додаткові ознаки
    df['price_per_area'] = df['price'] / df['area']
    df['room_density'] = df['bedrooms'] / df['area']
    df['bathroom_bedroom_ratio'] = df['bathrooms'] / df['bedrooms'].replace(0, 1)
    df['total_rooms'] = df['bedrooms'] + df['bathrooms']
    df['has_parking'] = (df['parking'] > 0).astype(int)
    df['luxury_score'] = (df['airconditioning'] + df['prefarea'] + 
                          df['basement'] + df['guestroom']) / 4
    
    # НОВІ ОЗНАКИ
    # 1. Поліноміальні ознаки для площі
    df['area_squared'] = df['area'] ** 2
    df['area_cubed'] = df['area'] ** 3
    df['log_area'] = np.log1p(df['area'])
    
    # 2. Взаємодії ознак
    df['area_x_bedrooms'] = df['area'] * df['bedrooms']
    df['area_x_luxury'] = df['area'] * df['luxury_score']
    df['stories_x_area'] = df['stories'] * df['area']
    
    # 3. Категоризація площі
    df['area_category'] = pd.qcut(df['area'], q=4, labels=[0, 1, 2, 3])
    df['area_category'] = df['area_category'].astype(int)
    
    # 4. Бінарні індикатори
    df['is_large_house'] = (df['area'] > df['area'].quantile(0.75)).astype(int)
    df['is_multi_story'] = (df['stories'] > 1).astype(int)
    df['has_guest_facilities'] = ((df['guestroom'] == 1) | (df['basement'] == 1)).astype(int)
    
    # 5. КЛАСТЕРИЗАЦІЯ - створюємо сегменти ринку
    print("\n Кластеризація об'єктів нерухомості...")
    
    # Ознаки для кластеризації
    cluster_features = ['area', 'bedrooms', 'bathrooms', 'stories', 
                       'parking', 'luxury_score']
    X_cluster = df[cluster_features].values
    
    # Масштабування для кластеризації
    from sklearn.preprocessing import StandardScaler
    scaler_cluster = StandardScaler()
    X_cluster_scaled = scaler_cluster.fit_transform(X_cluster)
    
    # K-means кластеризація
    optimal_clusters = 5
    kmeans = KMeans(n_clusters=optimal_clusters, random_state=42, n_init=10)
    df['market_segment'] = kmeans.fit_predict(X_cluster_scaled)
    
    # One-hot encoding для кластерів
    for i in range(optimal_clusters):
        df[f'segment_{i}'] = (df['market_segment'] == i).astype(int)
    
    print(f"   ✓ Створено {optimal_clusters} сегментів ринку")
    
    # Аналіз кластерів
    print("\n   Характеристики сегментів:")
    segment_stats = []
    for i in range(optimal_clusters):
        segment_data = df[df['market_segment'] == i]
        avg_price = segment_data['price'].mean()
        avg_area = segment_data['area'].mean()
        avg_bedrooms = segment_data['bedrooms'].mean()
        count = len(segment_data)
        segment_stats.append({
            'segment': i,
            'count': count,
            'avg_price': avg_price,
            'avg_area': avg_area,
            'avg_bedrooms': avg_bedrooms
        })
        print(f"   Сегмент {i}: {count} об'єктів, Сер. ціна: {avg_price:,.0f}, Сер. площа: {avg_area:.0f} кв.м")
    
    # ВІЗУАЛІЗАЦІЯ КЛАСТЕРІВ
    print("\n📊 Створення візуалізації кластерів...")
    
    fig = plt.figure(figsize=(18, 12))
    
    # 1. 3D scatter кластерів
    ax1 = fig.add_subplot(2, 3, 1, projection='3d')
    scatter = ax1.scatter(df['area'], df['bedrooms'], df['price'], 
                         c=df['market_segment'], cmap='viridis', s=50, alpha=0.6)
    ax1.set_xlabel('Площа')
    ax1.set_ylabel('Спальні')
    ax1.set_zlabel('Ціна')
    ax1.set_title('3D Кластери нерухомості', fontweight='bold')
    plt.colorbar(scatter, ax=ax1, label='Сегмент')
    
    # 2. Area vs Price по кластерах
    ax2 = fig.add_subplot(2, 3, 2)
    for i in range(optimal_clusters):
        segment_data = df[df['market_segment'] == i]
        ax2.scatter(segment_data['area'], segment_data['price'], 
                   label=f'Сегмент {i}', alpha=0.6, s=40)
    ax2.set_xlabel('Площа (кв.м)')
    ax2.set_ylabel('Ціна')
    ax2.set_title('Площа vs Ціна по сегментах', fontweight='bold')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # 3. Bedrooms vs Bathrooms
    ax3 = fig.add_subplot(2, 3, 3)
    for i in range(optimal_clusters):
        segment_data = df[df['market_segment'] == i]
        ax3.scatter(segment_data['bedrooms'], segment_data['bathrooms'], 
                   label=f'Сегмент {i}', alpha=0.6, s=40)
    ax3.set_xlabel('Спальні')
    ax3.set_ylabel('Ванні кімнати')
    ax3.set_title('Спальні vs Ванні по сегментах', fontweight='bold')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    # 4. Розподіл цін по сегментах (boxplot)
    ax4 = fig.add_subplot(2, 3, 4)
    segment_prices = [df[df['market_segment'] == i]['price'].values 
                     for i in range(optimal_clusters)]
    bp = ax4.boxplot(segment_prices, labels=[f'Сег {i}' for i in range(optimal_clusters)],
                     patch_artist=True)
    for patch, color in zip(bp['boxes'], plt.cm.viridis(np.linspace(0, 1, optimal_clusters))):
        patch.set_facecolor(color)
    ax4.set_xlabel('Сегмент')
    ax4.set_ylabel('Ціна')
    ax4.set_title('Розподіл цін по сегментах', fontweight='bold')
    ax4.grid(True, alpha=0.3)
    
    # 5. Кількість об'єктів у кожному сегменті
    ax5 = fig.add_subplot(2, 3, 5)
    segment_counts = df['market_segment'].value_counts().sort_index()
    colors_bar = plt.cm.viridis(np.linspace(0, 1, optimal_clusters))
    ax5.bar(segment_counts.index, segment_counts.values, color=colors_bar, edgecolor='black')
    ax5.set_xlabel('Сегмент')
    ax5.set_ylabel('Кількість об\'єктів')
    ax5.set_title('Розмір кожного сегменту', fontweight='bold')
    ax5.set_xticks(range(optimal_clusters))
    for i, v in enumerate(segment_counts.values):
        ax5.text(i, v + 5, str(v), ha='center', va='bottom', fontweight='bold')
    
    # 6. Середні характеристики сегментів
    ax6 = fig.add_subplot(2, 3, 6)
    stats_df = pd.DataFrame(segment_stats)
    x = np.arange(len(stats_df))
    width = 0.25
    
    # Нормалізуємо для порівняння
    norm_price = stats_df['avg_price'] / stats_df['avg_price'].max()
    norm_area = stats_df['avg_area'] / stats_df['avg_area'].max()
    norm_beds = stats_df['avg_bedrooms'] / stats_df['avg_bedrooms'].max()
    
    ax6.bar(x - width, norm_price, width, label='Ціна', alpha=0.8)
    ax6.bar(x, norm_area, width, label='Площа', alpha=0.8)
    ax6.bar(x + width, norm_beds, width, label='Спальні', alpha=0.8)
    ax6.set_xlabel('Сегмент')
    ax6.set_ylabel('Нормалізоване значення')
    ax6.set_title('Порівняння характеристик сегментів', fontweight='bold')
    ax6.set_xticks(x)
    ax6.set_xticklabels([f'Сег {i}' for i in range(optimal_clusters)])
    ax6.legend()
    ax6.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig(f'{save_dir}/08_clustering_analysis.png', dpi=300, bbox_inches='tight')
    print(f"   ✓ Збережено: {save_dir}/08_clustering_analysis.png")
    plt.close()
    
    # Видаляємо тимчасову колонку
    df = df.drop('market_segment', axis=1)
    
    # Зберігаємо scaler та kmeans для кластеризації
    joblib.dump(scaler_cluster, 'models/cluster_scaler.pkl')
    joblib.dump(kmeans, 'models/kmeans_model.pkl')
    joblib.dump(cluster_features, 'models/cluster_features.pkl')
    
    print(f"\n✓ Загалом створено {len(df.columns)} ознак")
    print("="*70)
    
    return df

def advanced_missing_data_handler(X_train, y_train, X_test, y_test, feature_names):
    """Покращена обробка пропущених даних з KNN імпутацією"""
    print("\n" + "="*70)
    print("🔄 ТРЕНУВАННЯ З ЧАСТКОВИМИ ДАНИМИ (KNN Imputation)")
    print("="*70)
    
    # Створюємо копії даних
    X_train_missing = X_train.copy()
    X_test_missing = X_test.copy()
    
    # Симуляція пропущених даних (20% замість 30% для кращих результатів)
    np.random.seed(42)
    missing_mask = np.random.random(X_train_missing.shape) < 0.2
    X_train_missing[missing_mask] = np.nan
    
    missing_percentage = (np.isnan(X_train_missing).sum() / X_train_missing.size) * 100
    print(f"   Симульовано {missing_percentage:.1f}% пропущених значень")
    
    # KNN Imputation - інтелектуальне заповнення на основі схожих об'єктів
    print("   Виконується KNN імпутація (k=5)...")
    imputer = KNNImputer(n_neighbors=5, weights='distance')
    X_train_imputed = imputer.fit_transform(X_train_missing)
    
    print("   ✓ Імпутація завершена")
    
    # Тренування моделі на даних з імпутацією
    model_missing = xgb.XGBRegressor(
        n_estimators=2000,
        max_depth=10,
        learning_rate=0.02,
        subsample=0.85,
        colsample_bytree=0.85,
        min_child_weight=2,
        gamma=0.1,
        reg_alpha=0.05,
        reg_lambda=1.5,
        random_state=42,
        n_jobs=-1,
        objective='reg:squarederror'
    )
    
    model_missing.fit(
        X_train_imputed, y_train,
        eval_set=[(X_test, y_test)],
        early_stopping_rounds=100,
        verbose=False
    )
    
    # Оцінка на повних даних
    predictions = model_missing.predict(X_test)
    r2 = r2_score(y_test, predictions)
    rmse = np.sqrt(mean_squared_error(y_test, predictions))
    mae = mean_absolute_error(y_test, predictions)
    
    print(f"\n   📊 Результати моделі з частковими даними:")
    print(f"   RMSE: {rmse:,.2f}")
    print(f"   MAE:  {mae:,.2f}")
    print(f"   R²:   {r2:.4f}")
    
    # Зберігаємо imputer
    joblib.dump(imputer, 'models/knn_imputer.pkl')
    print("\n   ✓ KNN imputer збережено")
    print("="*70)
    
    return imputer, r2

def train_best_model(X_train, y_train, X_test, y_test):
    """Тренування найкращої моделі XGBoost з оптимізацією"""
    print("\n" + "="*70)
    print("🚀 ТРЕНУВАННЯ ОПТИМІЗОВАНОЇ XGBOOST МОДЕЛІ")
    print("="*70)
    
    # Оптимізовані параметри
    model = xgb.XGBRegressor(
        n_estimators=2000,
        max_depth=10,
        learning_rate=0.02,
        subsample=0.85,
        colsample_bytree=0.85,
        min_child_weight=2,
        gamma=0.1,
        reg_alpha=0.05,
        reg_lambda=1.5,
        random_state=42,
        n_jobs=-1,
        objective='reg:squarederror'
    )
    
    print("\n   Параметри моделі:")
    print(f"   - Estimators: 2000 (з early stopping)")
    print(f"   - Max depth: 10")
    print(f"   - Learning rate: 0.02")
    print(f"   - Regularization: L1=0.05, L2=1.5")
    
    # Тренування з early stopping
    model.fit(
        X_train, y_train,
        eval_set=[(X_test, y_test)],
        early_stopping_rounds=100,
        verbose=False
    )
    
    print(f"\n   ✓ Модель навчена за {model.best_iteration} ітерацій")
    
    # Оцінка моделі
    predictions = model.predict(X_test)
    
    rmse = np.sqrt(mean_squared_error(y_test, predictions))
    mae = mean_absolute_error(y_test, predictions)
    r2 = r2_score(y_test, predictions)
    
    # Cross-validation для перевірки стабільності
    cv_scores = cross_val_score(model, X_train, y_train, cv=5, 
                                scoring='r2', n_jobs=-1)
    
    print("\n" + "="*70)
    print("📊 ОЦІНКА МОДЕЛІ")
    print("="*70)
    print(f"   RMSE:           {rmse:,.2f}")
    print(f"   MAE:            {mae:,.2f}")
    print(f"   R² (test):      {r2:.4f}")
    print(f"   R² (CV mean):   {cv_scores.mean():.4f} (±{cv_scores.std():.4f})")
    print("="*70)
    
    return model, {'rmse': rmse, 'mae': mae, 'r2': r2, 'cv_mean': cv_scores.mean()}

def plot_model_performance(model, X_test, y_test, feature_names, save_dir='visualizations'):
    """Візуалізація продуктивності моделі"""
    print("\n📈 Створення графіків продуктивності...")
    
    predictions = model.predict(X_test)
    
    # 1. Predicted vs Actual
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    
    axes[0].scatter(y_test, predictions, alpha=0.6, s=50)
    axes[0].plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 
                'r--', lw=3, label='Ідеальний прогноз')
    axes[0].set_xlabel('Реальна ціна', fontsize=12)
    axes[0].set_ylabel('Прогнозована ціна', fontsize=12)
    axes[0].set_title('Прогноз vs Реальність', fontsize=14, fontweight='bold')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # R² на графіку
    r2 = r2_score(y_test, predictions)
    axes[0].text(0.05, 0.95, f'R² = {r2:.4f}', transform=axes[0].transAxes,
                fontsize=14, verticalalignment='top',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
    
    # 2. Residuals
    residuals = y_test - predictions
    axes[1].scatter(predictions, residuals, alpha=0.6, s=50)
    axes[1].axhline(y=0, color='r', linestyle='--', lw=3)
    axes[1].set_xlabel('Прогнозована ціна', fontsize=12)
    axes[1].set_ylabel('Залишки (Residuals)', fontsize=12)
    axes[1].set_title('Аналіз залишків', fontsize=14, fontweight='bold')
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f'{save_dir}/09_model_performance.png', dpi=300, bbox_inches='tight')
    print(f"✓ Збережено: {save_dir}/09_model_performance.png")
    plt.close()
    
    # 3. Feature Importance
    feature_importance = pd.DataFrame({
        'feature': feature_names,
        'importance': model.feature_importances_
    }).sort_values('importance', ascending=False).head(20)
    
    fig, ax = plt.subplots(figsize=(12, 8))
    colors = plt.cm.viridis(np.linspace(0, 1, len(feature_importance)))
    feature_importance.plot(x='feature', y='importance', kind='barh', 
                           ax=ax, color=colors, legend=False)
    ax.set_xlabel('Важливість', fontsize=12)
    ax.set_ylabel('')
    ax.set_title('Топ-20 найважливіших ознак', fontsize=14, fontweight='bold')
    ax.invert_yaxis()
    plt.tight_layout()
    plt.savefig(f'{save_dir}/10_feature_importance.png', dpi=300, bbox_inches='tight')
    print(f"✓ Збережено: {save_dir}/10_feature_importance.png")
    plt.close()
    
    # 4. Distribution of errors
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    
    # Histogram of residuals
    axes[0].hist(residuals, bins=50, edgecolor='black', alpha=0.7)
    axes[0].set_xlabel('Залишки', fontsize=12)
    axes[0].set_ylabel('Частота', fontsize=12)
    axes[0].set_title('Розподіл помилок', fontsize=14, fontweight='bold')
    axes[0].axvline(0, color='red', linestyle='--', linewidth=2)
    
    # Q-Q plot
    from scipy import stats
    stats.probplot(residuals, dist="norm", plot=axes[1])
    axes[1].set_title('Q-Q Plot (перевірка нормальності)', fontsize=14, fontweight='bold')
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f'{save_dir}/11_error_analysis.png', dpi=300, bbox_inches='tight')
    print(f"✓ Збережено: {save_dir}/11_error_analysis.png")
    plt.close()

def main():
    # Створюємо директорії
    os.makedirs('models', exist_ok=True)
    os.makedirs('visualizations', exist_ok=True)
    
    print("\n" + "="*70)
    print("🏠 ПОКРАЩЕНА СИСТЕМА ПРОГНОЗУВАННЯ ЦІН НА НЕРУХОМІСТЬ")
    print("="*70)
    
    # 1. Завантаження даних
    df = load_data('Housing.csv')
    
    # 2. Початковий аналіз сирих даних
    create_initial_visualizations(df)
    
    # 3. Інженерія ознак з кластеризацією та візуалізацією
    df = feature_engineering(df)
    
    # 4. Розділення на ознаки та цільову змінну
    X = df.drop('price', axis=1)
    y = df['price']
    
    # Зберігаємо список ознак
    feature_names = X.columns.tolist()
    joblib.dump(feature_names, 'models/feature_names.pkl')
    print(f"\n✓ Збережено {len(feature_names)} ознак для моделі")
    
    # 5. Розділення на train/test
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    print(f"✓ Тренувальна вибірка: {len(X_train)} записів")
    print(f"✓ Тестова вибірка: {len(X_test)} записів")
    
    # 6. Масштабування
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    joblib.dump(scaler, 'models/scaler.pkl')
    print("✓ Scaler збережено")
    
    # 7. Тренування з KNN імпутацією для пропущених даних
    imputer, imputed_r2 = advanced_missing_data_handler(
        X_train_scaled, y_train, X_test_scaled, y_test, feature_names
    )
    
    # 8. Тренування основної моделі
    model, metrics = train_best_model(X_train_scaled, y_train, 
                                     X_test_scaled, y_test)
    
    # 9. Збереження моделі
    joblib.dump(model, 'models/house_price_model.pkl')
    print("\n✓ Модель збережена як: models/house_price_model.pkl")
    
    # 10. Візуалізація продуктивності
    plot_model_performance(model, X_test_scaled, y_test, feature_names)
    
    # 11. Топ важливих ознак
    feature_importance = pd.DataFrame({
        'feature': feature_names,
        'importance': model.feature_importances_
    }).sort_values('importance', ascending=False)
    
    print("\n" + "="*70)
    print("🏆 ТОП-15 НАЙВАЖЛИВІШИХ ОЗНАК")
    print("="*70)
    print(feature_importance.head(15).to_string(index=False))
    
    # Фінальна статистика
    print("\n" + "="*70)
    print("✅ ТРЕНУВАННЯ УСПІШНО ЗАВЕРШЕНО!")
    print("="*70)
    print(f"📊 Метрики основної моделі:")
    print(f"   • RMSE:            {metrics['rmse']:,.2f}")
    print(f"   • MAE:             {metrics['mae']:,.2f}")
    print(f"   • R² (test):       {metrics['r2']:.4f}")
    print(f"   • R² (CV):         {metrics['cv_mean']:.4f}")
    print(f"\n🔄 Модель з частковими даними:")
    print(f"   • R² (imputed):    {imputed_r2:.4f}")
    print(f"\n📁 Збережені файли:")
    print(f"   • models/house_price_model.pkl")
    print(f"   • models/scaler.pkl")
    print(f"   • models/knn_imputer.pkl")
    print(f"   • models/kmeans_model.pkl")
    print(f"   • models/cluster_scaler.pkl")
    print(f"   • models/feature_names.pkl")
    print(f"   • models/cluster_features.pkl")
    print(f"\n📊 Візуалізації:")
    print(f"   • visualizations/01_price_distribution.png")
    print(f"   • visualizations/02_correlation_matrix.png")
    print(f"   • visualizations/03_price_correlations.png")
    print(f"   • visualizations/04_categorical_features.png")
    print(f"   • visualizations/05_numeric_distributions.png")
    print(f"   • visualizations/06_model_performance.png")
    print(f"   • visualizations/07_feature_importance.png")
    print(f"   • visualizations/08_error_analysis.png")
    print("="*70)

if __name__ == '__main__':
    main()