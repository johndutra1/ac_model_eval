# Traffic Sensor Analysis

## Overview
This project analyzes traffic sensor data to predict vehicle speeds using machine learning models. The analysis incorporates contextual features such as weather and calendar data to improve prediction accuracy. Two models are compared: XGBoost and Support Vector Regression (SVR).

## Features
- **Data Cleaning**: Handles missing values and formats timestamps.
- **Feature Engineering**: Adds interaction terms, squared terms, rolling averages, and distance calculations.
- **Contextual Data Integration**: Fetches weather and holiday data using external APIs.
- **Model Training and Evaluation**: Compares XGBoost and SVR using regression metrics (MAE, RMSE).
- **Scalable Predictions**: Supports batch processing and scaling for SVR.

## Requirements
- Python 3.8+
- Libraries: pandas, numpy, scikit-learn, xgboost, requests

## Setup
1. Clone the repository:
   ```bash
   git clone https://github.com/johndutra1/ac_model_eval.git
   cd modeling_demo
   ```
2. Create a virtual environment:
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```
3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
4. Add your API keys in `traffic_sensor_analysis.py`:
   - Weather API: Replace `"your_weather_api_key"` with your actual key.
   - Holiday API: Replace `"your_calendar_api_key"` with your actual key.

## Usage
1. Place your dataset in the root directory (e.g., `week_2025-11-10.csv`).
2. Run the script:
   ```bash
   python traffic_sensor_analysis.py
   ```
3. View the output metrics and predictions in the terminal.

## File Structure
- `traffic_sensor_analysis.py`: Main script for data processing and model evaluation.
- `README.md`: Project documentation.
- `requirements.txt`: List of dependencies.

## Notes
- The script uses placeholder API keys. Replace them with your own keys to fetch weather and holiday data.
- The `.csv` file is not included in the repository.

## Contributing
Feel free to submit issues or pull requests to improve the project.

## License
This project is licensed under the MIT License.