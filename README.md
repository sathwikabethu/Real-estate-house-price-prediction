# Hyderabad House Price Prediction

## Subtitle

A Random Forest-based machine learning web application for estimating residential property prices in Hyderabad.

## Project Overview

This project predicts the price of a house in Hyderabad using property characteristics such as location, property type, built-up area, BHK count, furnishing status, amenities, and distance from the nearest metro. The application is built with Streamlit and uses a Random Forest Regressor trained on a synthetic Hyderabad real-estate dataset containing 20,000 records.

Users can enter property details through a simple web interface and receive an estimated price in Indian Rupees.

## Problem Statement

Estimating real-estate prices manually can be difficult because property value depends on many interacting factors, including:

- Location and area name
- Property type
- Size and number of rooms
- Building age and floor
- Furnishing and parking availability
- Gated-community status
- Distance to metro connectivity

Buyers, sellers, and investors need a fast, consistent, and data-driven way to generate indicative property prices instead of relying only on intuition or limited market comparisons.

## Solution

The project solves this problem with an end-to-end machine learning workflow:

1. Load and inspect the synthetic housing dataset.
2. Encode categorical property attributes using `LabelEncoder`.
3. Select relevant features for price prediction.
4. Split the data into training and testing sets.
5. Train a `RandomForestRegressor` with 100 decision trees.
6. Accept user inputs through a Streamlit interface.
7. Encode the selected values and generate a price prediction.

## Who Benefits

- **Home buyers:** Compare estimated prices before making purchasing decisions.
- **Property sellers:** Set realistic listing expectations.
- **Real-estate agents:** Provide quick preliminary price estimates.
- **Investors:** Analyze property attributes and estimated investment value.
- **Students and developers:** Learn the complete flow of a simple machine learning application.

## Key Features

- Interactive Streamlit web interface
- Synthetic Hyderabad housing dataset with 20,000 records
- Random Forest regression model
- Label encoding for categorical features
- 80/20 train-test split
- Reproducible model training with a fixed random seed
- User inputs for location, area, rooms, amenities, furnishing, and metro distance
- Instant predicted price displayed in Indian Rupees

## Tech Stack

| Component | Technology |
|---|---|
| Programming Language | Python |
| Data Processing | Pandas |
| Machine Learning | Scikit-learn |
| Web Interface | Streamlit |
| Numerical Operations | NumPy |
| Dataset Format | CSV |

## System Architecture / Workflow

```text
User Input
    |
    v
Streamlit UI
    |
    v
Label Encoding of Categorical Values
    |
    v
Feature Vector Creation
    |
    v
Random Forest Regressor
    |
    v
Predicted Price in INR
```

### Prediction Workflow

1. The application loads `hyderabad_house_price_synthetic_20000.csv`.
2. `area_name`, `property_type`, `furnishing`, and `gated_community` are label-encoded.
3. The model uses 13 independent features for prediction.
4. The model is trained using 80% of the dataset.
5. The remaining 20% is reserved for testing.
6. Streamlit displays input controls and collects the property details.
7. The categorical selections are transformed and the complete feature vector is passed to the model.
8. The predicted value is displayed to the user.

## Data Flow

```text
CSV Dataset
    -> Pandas DataFrame
    -> Categorical Encoding
    -> Feature Matrix (X) and Target (price_inr)
    -> Train-Test Split
    -> Random Forest Training
    -> Saved In-Memory Model
    -> Streamlit User Input
    -> Encoded Prediction Vector
    -> Predicted House Price
```

### Model Features

- `area_name`
- `property_type`
- `bhk`
- `bathrooms`
- `balconies`
- `area_sqft`
- `age_years`
- `furnishing`
- `parking`
- `floor`
- `total_floors`
- `gated_community`
- `distance_to_metro_km`

### Target Variable

- `price_inr`

## Project Structure

```text
Real-estate-house-price-prediction/
├── proj.py                               # Streamlit application and ML workflow
├── hyderabad_house_price_synthetic_20000.csv
│                                         # Hyderabad housing dataset
├── requirements.txt                      # Python dependencies
└── README.md                             # Project documentation
```

## Installation and Setup

### Prerequisites

- Python 3.8 or later
- `pip`
- A virtual environment is recommended

### 1. Clone the Repository

```bash
git clone https://github.com/sathwikabethu/Real-estate-house-price-prediction.git
cd Real-estate-house-price-prediction
```

### 2. Create and Activate a Virtual Environment

**Windows:**

```bash
python -m venv venv
venv\Scripts\activate
```

**macOS/Linux:**

```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

The dependencies are:

- `streamlit`
- `pandas`
- `scikit-learn`
- `numpy`

## Usage Guide

Run the application from the project directory:

```bash
streamlit run proj.py
```

Streamlit will open the application in a browser, usually at:

```text
http://localhost:8501
```

Then:

1. Select an area name.
2. Select the property type.
3. Enter BHK, bathrooms, balconies, and area in square feet.
4. Enter the property's age.
5. Select furnishing status.
6. Enter parking capacity, floor number, and total floors.
7. Select whether it is in a gated community.
8. Enter its distance from the metro.
9. Click **Submit** to view the estimated price.

## Model Details

The project uses `RandomForestRegressor` with the following configuration:

- Number of estimators: `100`
- Random state: `42`
- Train/test ratio: `80% / 20%`
- Categorical encoding: `LabelEncoder`

Random Forest combines the predictions of many decision trees, making it suitable for datasets with nonlinear relationships and interactions among property characteristics.

## Performance / Results

The repository currently does not include saved evaluation metrics or a serialized model. The model is trained each time `proj.py` is executed. Since the dataset is synthetic, reported performance should be validated before use in real-world property valuation.

Potential evaluation metrics for future development include:

- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)
- R-squared (R²)
- Mean Absolute Percentage Error (MAPE)

## Challenges Faced

- Combining numerical and categorical property attributes for model input
- Encoding text categories consistently for both training and prediction
- Designing a user-friendly input interface with appropriate value constraints
- Handling mixed property features and nonlinear relationships
- Preparing the project to use a synthetic dataset for demonstration and learning
- Preventing future predictions from using unseen or mismatched category values

## Learning Outcomes

- Learned to prepare tabular data for machine learning
- Applied label encoding to categorical features
- Used train-test splitting for model evaluation
- Built and trained a Random Forest regression model
- Connected a Python model to an interactive Streamlit interface
- Understood the basic flow from raw CSV data to user-facing prediction
- Gained experience with feature selection and target variables
- Practiced organizing a complete machine learning mini-project

## Future Enhancements

- Add model evaluation metrics and display them in the interface
- Add train/test visualizations and feature-importance charts
- Save the trained model and encoders with `joblib` or `pickle`
- Add cross-validation and hyperparameter tuning
- Improve validation for input values and floor relationships
- Compare Random Forest with Linear Regression, XGBoost, and Gradient Boosting
- Replace label encoding with one-hot or target encoding where appropriate
- Use real-world, clearly licensed housing data
- Add price ranges or confidence intervals
- Display recent comparable properties
- Add geospatial visualization for Hyderabad areas
- Deploy the app publicly on Streamlit Community Cloud
- Convert the script into modular Python files
- Add unit tests and automated workflow checks
- Add a disclaimer that predictions are estimates, not professional valuations

## Skills Demonstrated

- Python programming
- Data preprocessing
- Categorical encoding
- Exploratory data preparation
- Feature engineering
- Machine learning with Scikit-learn
- Random Forest regression
- Train-test evaluation workflow
- Interactive dashboard development with Streamlit
- CSV data handling with Pandas
- GitHub repository organization
- Documentation and project presentation

## Dataset

The included file is:

```text
hyderabad_house_price_synthetic_20000.csv
```

It contains 20,000 synthetic records. The project description and implementation indicate a Hyderabad residential property price prediction use case. Before production use, a versioned real-world dataset and proper data quality checks should be used.

## Disclaimer

This application is intended for educational and demonstration purposes. Predictions are based on a synthetic dataset and should not be considered professional real-estate advice or an authoritative property valuation.

## Author

**Sathwika Bethu**

- GitHub: [@sathwikabethu](https://github.com/sathwikabethu)
