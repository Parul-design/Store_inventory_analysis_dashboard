import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from joblib import dump
from utils import label_fast_slow

df = pd.read_csv('data/inventory_sales.csv', parse_dates=['date'])
df = label_fast_slow(df)

agg = df.groupby('product_name').agg(
    total_sold=('quantity_sold','sum'),
    avg_daily=('quantity_sold','mean'),
    std_daily=('quantity_sold','std'),
    price=('price','first')
).reset_index()

labels = df.groupby('product_name')['label'].first().reset_index()
data = pd.merge(agg, labels, on='product_name')

X = data[['total_sold','avg_daily','std_daily','price']]
le = LabelEncoder()
y = le.fit_transform(data['label'])

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
clf = RandomForestClassifier(n_estimators=100, random_state=42)
clf.fit(X_train, y_train)

print("Training Accuracy:", clf.score(X_train, y_train))
print("Testing Accuracy:", clf.score(X_test, y_test))

dump(clf, 'data/inventory_model.joblib')
print("✅ Model saved as data/inventory_model.joblib")
 