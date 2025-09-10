# 🌸 Iris Dataset Classification

## 🎯 Mục Tiêu Dự Án

Dự án **Iris Classification** là bài toán phân loại cổ điển trong machine learning. Bạn sẽ học cách phân loại 3 loài hoa Iris dựa trên các đặc điểm hình thái của chúng. Đây là dự án lý tưởng để bắt đầu với supervised learning và classification algorithms.

## 🎓 Kiến Thức Sẽ Học Được

### 📚 Machine Learning Concepts
- **Supervised Learning**: Học có giám sát
- **Classification**: Phân loại đa lớp (multi-class)
- **Feature Engineering**: Kỹ thuật tạo đặc trưng
- **Model Evaluation**: Đánh giá mô hình
- **Cross-validation**: Kiểm tra chéo

### 🔧 Algorithms & Techniques
- **Logistic Regression**: Hồi quy logistic
- **k-Nearest Neighbors (kNN)**: K láng giềng gần nhất
- **Support Vector Machine (SVM)**: Máy vector hỗ trợ
- **Decision Tree**: Cây quyết định
- **Random Forest**: Rừng ngẫu nhiên

### 📊 Libraries & Tools
- **scikit-learn**: Machine learning library
- **Pandas & NumPy**: Data manipulation
- **Matplotlib & Seaborn**: Visualization
- **Jupyter Notebook**: Development environment

## 📁 Cấu Trúc Dự Án

```
02-Iris-Classification/
├── README.md
├── notebooks/
│   ├── 01-data-exploration.ipynb
│   ├── 02-feature-engineering.ipynb
│   ├── 03-model-training.ipynb
│   ├── 04-model-evaluation.ipynb
│   └── 05-model-comparison.ipynb
├── src/
│   ├── data_loader.py
│   ├── models.py
│   ├── evaluation.py
│   └── visualization.py
├── data/
│   ├── raw/
│   └── processed/
├── models/
│   └── trained_models/
├── reports/
│   ├── results/
│   └── figures/
├── requirements.txt
└── .gitignore
```

## 🌸 Dataset Overview

### 📊 Iris Dataset
- **Nguồn**: sklearn.datasets.load_iris()
- **Kích thước**: 150 samples, 4 features
- **Classes**: 3 loài hoa Iris
  - **Setosa**: 50 samples
  - **Versicolor**: 50 samples  
  - **Virginica**: 50 samples

### 🔍 Features (4 đặc điểm)
1. **Sepal Length**: Chiều dài đài hoa (cm)
2. **Sepal Width**: Chiều rộng đài hoa (cm)
3. **Petal Length**: Chiều dài cánh hoa (cm)
4. **Petal Width**: Chiều rộng cánh hoa (cm)

## 🚀 Cách Bắt Đầu

### 1. Cài Đặt Môi Trường
```bash
# Tạo virtual environment
python -m venv iris_env
source iris_env/bin/activate  # Linux/Mac
# hoặc
iris_env\Scripts\activate     # Windows

# Cài đặt dependencies
pip install -r requirements.txt
```

### 2. Chạy Jupyter Notebook
```bash
jupyter notebook
```

### 3. Bắt Đầu với Notebook Đầu Tiên
Mở `notebooks/01-data-exploration.ipynb` và bắt đầu khám phá dữ liệu!

## 📋 Roadmap Học Tập

### ✅ Phase 1: Data Exploration
- [ ] Load và khám phá Iris dataset
- [ ] Phân tích thống kê mô tả
- [ ] Visualization các features
- [ ] Phân tích correlation giữa features

### ✅ Phase 2: Feature Engineering
- [ ] Feature scaling (StandardScaler, MinMaxScaler)
- [ ] Feature selection
- [ ] Tạo derived features
- [ ] Train-test split

### ✅ Phase 3: Model Training
- [ ] Logistic Regression
- [ ] k-Nearest Neighbors
- [ ] Support Vector Machine
- [ ] Decision Tree
- [ ] Random Forest

### ✅ Phase 4: Model Evaluation
- [ ] Accuracy, Precision, Recall, F1-score
- [ ] Confusion Matrix
- [ ] Cross-validation
- [ ] Learning curves

### ✅ Phase 5: Model Comparison
- [ ] So sánh performance các models
- [ ] Hyperparameter tuning
- [ ] Feature importance analysis
- [ ] Model selection

## 🎨 Visualization Techniques

### 📊 Exploratory Visualizations
- **Pair Plot**: Tất cả combinations của features
- **Box Plot**: Phân phối của từng feature theo class
- **Violin Plot**: Density + distribution
- **Scatter Plot**: 2D projections với color coding

### 📈 Model Performance Visualizations
- **Confusion Matrix Heatmap**
- **ROC Curves** (cho binary classification)
- **Learning Curves**
- **Feature Importance Plots**

## 🔧 Model Implementation

### 1. Logistic Regression
```python
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

# Scale features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Train model
model = LogisticRegression(random_state=42)
model.fit(X_scaled, y)
```

### 2. k-Nearest Neighbors
```python
from sklearn.neighbors import KNeighborsClassifier

# Train model
model = KNeighborsClassifier(n_neighbors=3)
model.fit(X, y)
```

### 3. Support Vector Machine
```python
from sklearn.svm import SVC

# Train model
model = SVC(kernel='rbf', random_state=42)
model.fit(X_scaled, y)
```

## 📊 Evaluation Metrics

### 🎯 Classification Metrics
- **Accuracy**: Tỷ lệ dự đoán đúng
- **Precision**: Độ chính xác cho từng class
- **Recall**: Độ nhạy cho từng class
- **F1-Score**: Harmonic mean của Precision và Recall
- **Confusion Matrix**: Ma trận nhầm lẫn

### 📈 Cross-Validation
```python
from sklearn.model_selection import cross_val_score

# 5-fold cross validation
scores = cross_val_score(model, X, y, cv=5, scoring='accuracy')
print(f"CV Accuracy: {scores.mean():.3f} (+/- {scores.std() * 2:.3f})")
```

## 🎯 Expected Results

Sau khi hoàn thành dự án này, bạn sẽ có:

1. **High Accuracy Models**: >95% accuracy trên Iris dataset
2. **Model Comparison**: So sánh performance của 5+ algorithms
3. **Feature Insights**: Hiểu được features nào quan trọng nhất
4. **Evaluation Skills**: Thành thạo các metrics đánh giá
5. **Code Reusability**: Functions tái sử dụng cho classification

## 🔍 Key Insights to Discover

### 📊 Data Insights
- **Setosa** dễ phân loại nhất (linearly separable)
- **Petal features** quan trọng hơn sepal features
- **Versicolor vs Virginica** khó phân biệt nhất

### 🎯 Model Insights
- **SVM** thường cho kết quả tốt nhất
- **kNN** đơn giản nhưng hiệu quả
- **Feature scaling** quan trọng cho một số algorithms

## 📚 Tài Liệu Tham Khảo

- [scikit-learn Iris Dataset](https://scikit-learn.org/stable/auto_examples/datasets/plot_iris_dataset.html)
- [Classification Metrics](https://scikit-learn.org/stable/modules/model_evaluation.html#classification-metrics)
- [Cross-Validation](https://scikit-learn.org/stable/modules/cross_validation.html)

## 🏆 Next Steps

Sau khi hoàn thành Iris Classification, bạn có thể:
- Áp dụng vào dataset phức tạp hơn
- Thử ensemble methods
- Chuyển sang dự án 3: Linear Regression from Scratch
- Phát triển web app với Streamlit

## 🎨 Bonus: Streamlit App

Tạo web app để demo model:
- Upload ảnh hoa Iris
- Input manual các measurements
- Predict loài hoa
- Hiển thị confidence scores

---

**Happy Classifying! 🌸**

*Hãy bắt đầu với notebook đầu tiên và khám phá thế giới classification!*
