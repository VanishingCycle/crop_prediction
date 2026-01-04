import pandas as pd
from sklearn.tree import DecisionTreeClassifier
import pickle

# 1. Load your data
df = pd.read_csv('crop_recommendation.csv')

X = df.drop(['label'], axis=1) # Features
y = df['label']                # Target

dt_model_features = X.columns.tolist()

dt_model  = DecisionTreeClassifier()

dt_model.fit(X,y)

with open('crop_model.pkl', 'wb') as f:
    pickle.dump(dt_model, f)

with open('model_features.pkl', 'wb') as f:
    pickle.dump(dt_model_features, f)

print("Model saved successfully as .pkl!")