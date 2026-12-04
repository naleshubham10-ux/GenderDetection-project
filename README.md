# PRAICP-1001 — Gender Detection

**DataMites™ AI Capstone Project** · Image preprocessing + machine learning to predict the gender of a person in the frame.

## Business Case
Develop a machine learning model that can predict the **gender of a person in the frame**.

**Project goals**
1. Image preprocessing
2. ML model to predict the gender

## Approach

```
raw image ─► face detection (Haar) ─► crop + 20% margin ─► grayscale ─► CLAHE ─► resize 64×64
                                                                              │
                     ┌────────────────────────────────────────────────────────┘
                     ▼
     HOG + LBP + pixel features ─► StandardScaler ─► PCA (95%) ─► classifier
                                                                   (LogReg / KNN / SVM / RF / GBM)
     128×128 RGB face ─► CNN (custom or MobileNetV2 transfer learning)
```

| Stage | Details |
|---|---|
| Data cleaning | corrupt files skipped, exact duplicates removed with MD5 hashing (prevents train/test leakage) |
| Preprocessing | Haar-cascade face detection, margin crop, centre-crop fallback, grayscale, CLAHE lighting normalisation, resize, scaling |
| Augmentation | horizontal flip (ML); flip/rotate/zoom/contrast (CNN) |
| Features | HOG (shape), LBP (texture), 16×16 pixels; PCA to 95 % variance; eigenfaces |
| Models | Logistic Regression, KNN, SVM (RBF), Random Forest, Gradient Boosting, tuned SVM (GridSearchCV), CNN |
| Evaluation | 5-fold stratified CV, held-out test set, accuracy / precision / recall / F1 / ROC-AUC, confusion matrix, ROC curves, error analysis |
| Deployment | `src/predict.py` labels every face in an image or a live webcam feed |

## Project Structure
```
PRAICP-1001-GenderDetection/
├── data/                      ← extract PRAICP-1001-GenderDetc.zip here
├── notebooks/
│   └── PRAICP-1001_Gender_Detection.ipynb   ← main notebook (EDA → models → report)
├── src/
│   ├── config.py              paths & hyper-parameters
│   ├── data_loader.py         finds Male/Female images in any folder layout
│   ├── preprocessing.py       face detection, crop, CLAHE, resize
│   ├── dataset.py             cleaning + cached processed arrays
│   ├── features.py            HOG / LBP / pixel features
│   ├── train_ml.py            trains & compares ML models, saves the best
│   ├── train_cnn.py           CNN / MobileNetV2 model
│   └── predict.py             predict on an image or webcam
├── models/                    saved models (+ Haar face cascade)
├── reports/                   metrics CSV/JSON and figures
├── requirements.txt
└── README.md
```

## How to Run

```bash
# 1. install
pip install -r requirements.txt

# 2. dataset – download and extract into data/
#    https://d3ilbtxij3aepc.cloudfront.net/projects/AI-Capstone-Projects/PRAICP-1001-GenderDetc.zip
#    (any layout works as long as images sit inside folders named Male / Female)

# 3a. full analysis – run every cell of the notebook
jupyter notebook notebooks/PRAICP-1001_Gender_Detection.ipynb

# 3b. or train from the command line
python src/train_ml.py                         # classical ML models
python src/train_cnn.py --backbone mobilenet   # CNN (optional)

# 4. predict
python src/predict.py --image path/to/photo.jpg
python src/predict.py --webcam
```

**Google Colab:** upload the project folder, `!pip install -r requirements.txt`, unzip the dataset into `data/`, then run the notebook (enable GPU for the CNN).

## Results
After running the notebook, results are written to:
* `reports/model_comparison.csv` – all ML models, CV and test metrics
* `reports/final_model_comparison.csv` – ML models vs CNN
* `reports/figures/` – EDA, preprocessing steps, eigenfaces, PCA, confusion matrix, ROC curves, misclassified faces, predictions

## Challenges & Solutions
| Challenge | Solution |
|---|---|
| Different image sizes / formats | face crop + fixed-size resize |
| Background & clothing noise | face detection and margin crop |
| No face detected in some images | centre-crop fallback |
| Uneven lighting | grayscale + CLAHE |
| Duplicates leaking into the test set | MD5 de-duplication before splitting |
| High-dimensional features | PCA (95 % variance) |
| Overfitting | cross-validation, augmentation, dropout, early stopping |
| Class imbalance | stratified splits, class weights, F1 / ROC-AUC |

## Tech Stack
Python · OpenCV · scikit-image · scikit-learn · TensorFlow/Keras · NumPy · Pandas · Matplotlib · Seaborn

## Author
Shubham Nale — DataMites AI Capstone Project PRAICP-1001
