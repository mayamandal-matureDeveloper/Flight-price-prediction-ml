# ✈️ Flight Price Prediction

A machine learning project that predicts the price of a flight based on information such as airline, source and destination cities, departure/arrival time, number of stops, travel class, journey duration, and the number of days left before departure.

The project is implemented in Python using **Pandas**, **Scikit-learn**, **Matplotlib**, and **SciPy**, with a **Random Forest Regressor** as the main prediction model.

---

## 📌 Project Overview

Flight ticket prices depend on several factors and can change significantly based on the route, airline, class, timing, and booking date.

This project uses historical flight data to train a regression model that learns the relationship between these features and the ticket price.

### Objective

> Build a machine learning model that can estimate the price of a flight from user-provided flight details.

---

## 🧠 Machine Learning Workflow

The notebook follows this general workflow:

```text
Dataset
   ↓
Data Loading
   ↓
Exploratory Data Analysis
   ↓
Data Preprocessing
   ↓
Categorical Encoding
   ↓
Train/Test Split
   ↓
Random Forest Regression
   ↓
Model Evaluation
   ↓
Feature Importance Analysis
   ↓
Hyperparameter Tuning
   ↓
Flight Price Prediction
```

---

## 📊 Dataset

The notebook downloads the **Flight Price Prediction** dataset from Kaggle using `kagglehub`.

Dataset source:

**Kaggle:** `shubhambathwal/flight-price-prediction`

The notebook loads:

```text
Clean_Dataset.csv
```

### Features Used

| Feature | Description |
|---|---|
| `airline` | Airline operating the flight |
| `source_city` | City from which the flight departs |
| `destination_city` | Destination city |
| `departure_time` | Departure time category |
| `stops` | Number/category of stops |
| `arrival_time` | Arrival time category |
| `class` | Economy or Business |
| `duration` | Flight duration in hours |
| `days_left` | Number of days remaining before departure |
| `price` | Target flight price |

The `flight` column and an unnecessary `Unnamed: 0` column are removed during preprocessing.

---

## 🔧 Data Preprocessing

The notebook performs the following preprocessing steps:

### 1. Remove unnecessary columns

```python
df = df.drop('Unnamed: 0', axis=1, errors='ignore')
df = df.drop('flight', axis=1)
```

### 2. Convert flight class into numerical values

```text
Business → 1
Economy  → 0
```

### 3. Encode number of stops

```text
zero         → 0
one          → 1
two_or_more  → 2
```

### 4. One-Hot Encoding

Categorical features such as airline, source city, destination city, arrival time, and departure time are converted into numerical columns using one-hot encoding.

### 5. Remove missing target values

Rows where `price` is missing are removed before model training.

---

## 🤖 Model

The primary machine learning algorithm used is:

### Random Forest Regressor

Random Forest is an ensemble learning algorithm that combines multiple decision trees to make predictions.

The notebook first trains a Random Forest model and then also creates a tuned version using `RandomizedSearchCV`.

### Initial Model

```python
RandomForestRegressor(
    n_jobs=-1
)
```

### Configured Model

```python
RandomForestRegressor(
    n_estimators=100,
    max_depth=20,
    random_state=42,
    n_jobs=-1
)
```

### Hyperparameter Tuning

The notebook uses `RandomizedSearchCV` to search over:

- `n_estimators`
- `max_depth`
- `min_samples_split`
- `min_samples_leaf`
- `max_features`

The tuned model is stored as:

```python
best_regressor
```

---

## 📈 Model Evaluation

The model is evaluated using:

### R² Score

Measures how well the model explains the variation in flight prices.

```python
r2_score(y_test, y_pred)
```

### MAE — Mean Absolute Error

Measures the average absolute difference between actual and predicted prices.

```python
mean_absolute_error(y_test, y_pred)
```

### MSE — Mean Squared Error

Penalizes larger prediction errors more heavily.

```python
mean_squared_error(y_test, y_pred)
```

### RMSE — Root Mean Squared Error

The square root of MSE, expressed in the same unit as the target price.

```python
math.sqrt(mean_squared_error(y_test, y_pred))
```

> The notebook calculates these metrics when it is executed. The README intentionally does not hard-code metric values because the uploaded notebook does not contain reliable saved output values for them.

---

## 📊 Visualizations

The notebook includes:

### Actual vs Predicted Prices

A scatter plot is created to compare actual flight prices with model predictions.

```text
X-axis → Actual flight price
Y-axis → Predicted flight price
```

A prediction model with better performance should generally produce points closer to the diagonal relationship between actual and predicted values.

### Feature Importance

The Random Forest model's feature importances are extracted and the top features are visualized using a bar chart.

This helps identify which flight characteristics contribute most to the model's predictions.

---

## 🔮 Making a Prediction

The notebook allows a user to enter flight information interactively:

```text
Airline
Source city
Destination city
Departure time
Stops
Arrival time
Class
Duration
Days left
```

Example input structure:

```text
Airline: Indigo
Source city: Delhi
Destination city: Mumbai
Departure time: Morning
Stops: zero
Arrival time: Afternoon
Class: Economy
Duration: 2.5
Days left: 15
```

The input is converted into the same feature format used during training and passed to the trained model.

The final prediction is generated using:

```python
prediction = best_regressor.predict(new_flight)
```

Output:

```text
Predicted Flight Price: <predicted value>
```

---

## 🛠️ Technologies Used

- **Python**
- **Pandas** — data manipulation
- **NumPy** — numerical operations through the Python data-science stack
- **Scikit-learn** — machine learning and model evaluation
- **Matplotlib** — data visualization
- **SciPy** — distributions used for hyperparameter search
- **KaggleHub** — dataset download
- **Jupyter Notebook / Google Colab**

---

## 📁 Project Structure

```text
flight-price-prediction/
│
├── flight_price.ipynb
├── README.md
└── dataset/
    └── Clean_Dataset.csv
```

> The notebook currently downloads the dataset automatically through `kagglehub`, so a manually stored dataset is not required if the download step is used.

---

## 🚀 How to Run

### 1. Clone the repository

```bash
git clone <your-repository-url>
cd flight-price-prediction
```

### 2. Install dependencies

```bash
pip install pandas numpy scikit-learn matplotlib scipy kagglehub
```

### 3. Open the notebook

Run:

```bash
jupyter notebook
```

or open the notebook in **Google Colab**.

### 4. Execute the cells

Run the notebook from top to bottom.

The notebook will:

1. Download the dataset.
2. Load the CSV file.
3. Explore the data.
4. Preprocess the features.
5. Train the Random Forest model.
6. Evaluate the model.
7. Perform hyperparameter tuning.
8. Accept user input.
9. Predict the flight price.

---

## 💡 Key Learning Outcomes

This project demonstrates practical knowledge of:

- Exploratory Data Analysis
- Data cleaning
- Categorical feature encoding
- Train/test splitting
- Regression
- Random Forest
- Model evaluation
- Feature importance
- Hyperparameter tuning
- `RandomizedSearchCV`
- Preparing new input data for machine learning prediction

---

## 🔭 Possible Improvements

Some useful next steps for improving the project would be:

- Compare Random Forest with Linear Regression, Gradient Boosting, XGBoost, or other regression models.
- Use a fixed train/test `random_state` for reproducible evaluation.
- Increase `n_iter` in `RandomizedSearchCV` for a broader hyperparameter search.
- Build a reusable preprocessing pipeline with `ColumnTransformer` and `Pipeline`.
- Save the trained model using `joblib`.
- Create a web interface using **Flask**, **FastAPI**, or **Streamlit**.
- Add input validation and clearer error handling.
- Track and display the final model metrics in the project README.
- Deploy the prediction system as a small web application.

---

## 👨‍💻 Project Purpose

This project was created as a practical machine learning exercise to understand how real-world tabular data can be cleaned, transformed, used to train a regression model, evaluated, tuned, and finally used to make predictions on new data.

---

## 📜 License

This project is intended for educational and learning purposes. Please refer to the original Kaggle dataset's terms and license before redistributing the dataset.
