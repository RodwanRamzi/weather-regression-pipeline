# Atmospheric Regression Modeling & Predictive Analytics Pipeline

An end-to-end Machine Learning data pipeline built using Python, Scikit-Learn, and Matplotlib. The system processes temporal atmospheric data tracks, isolates relative humidity and temperature matrices, and executes localized linear regression models to forecast next-hour atmospheric variations through a custom-built interactive desktop graphical user interface (GUI).

## 📊 Core Engineering Highlights
- **Data Engineering:** Features row ingestion, missing attribute filtering, and matrix splitting utilizing `train_test_split` methodologies.
- **Statistical Inference:** Deploys a Scikit-Learn `LinearRegression` engine to calculate mathematical relationships between microclimate trends.
- **Event-Driven UI Canvas:** Leverages Matplotlib's native layout mechanisms (`plt.GridSpec`) and interactive element widgets (`TextBox`, `Button`) decoupled via asynchronous callback parameters to update analytical charts instantly without window thread conflicts.

## 🚀 Visual Demonstration & Validation

Here is the operational desktop application interface running alongside the statistical model validation outputs:

| Desktop Graphical User Interface (GUI) | Model Validation & Verification |
| :---: | :---: |
| ![Desktop GUI Layout](./weather_gui_ui.png) | ![Accuracy Metrics](./accuracy_metrics.png) |

- **R-Squared (R²) Score:** `0.9963` (The linear regression model accounts for 99.63% of structural dataset variance).
- **Mean Squared Error (MSE):** `0.1995` (Extremely minimal error deviation across testing tracks).

## 💻 Setup & Execution
1. Clone the repository:
   ```bash
   git clone https://github.com/RodwanRamzi/weather-regression-pipeline

   cd weather-regression-pipeline
   ```
2. Ingest dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Run the predictive workstation:
   ```bash
   python WeatherPrediction.py
   ```
