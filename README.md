# Human Activity Recognition

A multi-class classification project that recognizes human physical activities from smartphone accelerometer and gyroscope sensor data using the UCI Human Activity Recognition (HAR) dataset.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UDAYNANNAKA/Human-Activity-Recognition/blob/main/Human_Activity_Recognition.ipynb)

## Workflow

1. **Dataset Loading**: Automatically downloads and extracts the [UCI HAR Dataset](https://archive.ics.uci.edu/static/public/240/human+activity+recognition+using+smartphones.zip) (561 time- and frequency-domain sensor features).
2. **Preprocessing**: Loads train/test splits, maps numeric activity labels to activity names, and prepares features for modeling.
3. **Model Training & Comparison**: Trains and compares four classifiers:
   - Decision Tree (`DecisionTreeClassifier`)
   - Random Forest (`RandomForestClassifier`)
   - K-Nearest Neighbors (`KNeighborsClassifier`)
   - Support Vector Machine (`SVC`)
4. **Evaluation**: Computes accuracy scores, classification reports, and a confusion matrix (exported to CSV), along with a model accuracy comparison chart.
5. **Inference & Export**: Runs sample predictions mapped back to human-readable activity names and saves the best SVM model (`har_svm_model.pkl`), `activity_mapping.json`, and performance metrics.

## Tech Stack

- **Python**
- **NumPy** & **Pandas** — data manipulation
- **Matplotlib** — accuracy and confusion matrix visualization
- **scikit-learn** — classification models (`DecisionTreeClassifier`, `RandomForestClassifier`, `KNeighborsClassifier`, `SVC`) and evaluation metrics
- **Joblib** — model serialization

## Getting Started

1. Clone the repository:
   ```bash
   git clone https://github.com/UDAYNANNAKA/Human-Activity-Recognition.git
   cd Human-Activity-Recognition
   ```
2. Install dependencies:
   ```bash
   pip install numpy pandas matplotlib scikit-learn joblib jupyter
   ```
3. Open and run `Human_Activity_Recognition.ipynb` in Google Colab or Jupyter.

## Project Structure

```text
Human-Activity-Recognition/
├── Human_Activity_Recognition.ipynb   # End-to-end HAR pipeline notebook
└── README.md                          # Project documentation
```
