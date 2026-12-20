"""CodeAlpha Task 1: Iris flower classification with the assigned Kaggle CSV."""
from pathlib import Path
import shutil
import sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, ConfusionMatrixDisplay

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'data'
OUTPUTS = ROOT / 'outputs'
DATA.mkdir(exist_ok=True)
OUTPUTS.mkdir(exist_ok=True)
CSV = DATA / 'Iris.csv'
FEATURES = ['SepalLengthCm', 'SepalWidthCm', 'PetalLengthCm', 'PetalWidthCm']

# 1. Download the exact dataset provided in the assignment.
if not CSV.exists():
    try:
        import kagglehub
        download_folder = Path(kagglehub.dataset_download('saurabh00007/iriscsv'))
        files = list(download_folder.rglob('Iris.csv'))
        if not files:
            raise FileNotFoundError('Iris.csv is missing from the downloaded dataset')
        shutil.copy2(files[0], CSV)
    except Exception as error:
        sys.exit(f'Download failed: {error}\nPlace the original Kaggle Iris.csv inside the data folder and run again.')

# 2. Inspect and clean the data without editing the source CSV.
df = pd.read_csv(CSV)
print('First five records:\n', df.head().to_string(index=False))
print('Original dimensions:', df.shape)
required = FEATURES + ['Species']
if any(column not in df.columns for column in required):
    sys.exit('Iris.csv does not contain the expected Kaggle columns.')
print('Missing values:\n', df[required].isna().sum())
for column in FEATURES:
    df[column] = pd.to_numeric(df[column], errors='coerce')
df['Species'] = df['Species'].astype('string').str.strip()
df = df.dropna(subset=required).drop_duplicates(subset=required)
print('Cleaned dimensions:', df.shape)
print('Species counts:\n', df['Species'].value_counts())

# 3. Split independent measurements and species labels into training and test sets.
X = df[FEATURES]
y = df['Species'].astype(str)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 4. Model training. Scaling is learned only from the training observations.
model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
model.fit(X_train, y_train)
predictions = model.predict(X_test)

# 5. Evaluate test-set performance and save reproducible output files.
accuracy = accuracy_score(y_test, predictions)
labels = sorted(y.unique())
report = classification_report(y_test, predictions, labels=labels, zero_division=0)
results = (f'Source: https://www.kaggle.com/datasets/saurabh00007/iriscsv\n'
           f'Clean records: {len(df)}\nTraining records: {len(X_train)}\n'
           f'Test records: {len(X_test)}\nTest accuracy: {accuracy:.2%}\n\n{report}')
print('\n' + results)
(OUTPUTS / 'evaluation.txt').write_text(results, encoding='utf-8')
joblib.dump(model, OUTPUTS / 'iris_model.joblib')

fig, ax = plt.subplots(figsize=(8, 5))
for species, group in df.groupby('Species'):
    ax.scatter(group['PetalLengthCm'], group['PetalWidthCm'], label=species, alpha=0.7)
ax.set(title='Iris Species: Petal Measurements', xlabel='Petal Length (cm)', ylabel='Petal Width (cm)')
ax.legend()
fig.tight_layout()
fig.savefig(OUTPUTS / 'iris_scatter.png', dpi=150)
plt.close(fig)

ConfusionMatrixDisplay.from_predictions(y_test, predictions, labels=labels, display_labels=labels,
                                       xticks_rotation=30, cmap='Blues')
plt.title('Classification Confusion Matrix')
plt.tight_layout()
plt.savefig(OUTPUTS / 'confusion_matrix.png', dpi=150)
plt.close()

# 6. Predict the species of one example flower.
example = pd.DataFrame([[5.1, 3.5, 1.4, 0.2]], columns=FEATURES)
print('Example flower prediction:', model.predict(example)[0])
print('Output folder:', OUTPUTS)
