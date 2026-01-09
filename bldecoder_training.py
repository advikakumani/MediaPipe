import mediapipe as mp # Import mediapipe
import cv2 # Import opencv
import csv # Import csv for saving data
import os # Import os for file path operations
import numpy as np # Import numpy for numerical operations
import pandas as pd # Import pandas for data manipulation
from sklearn.model_selection import train_test_split # Import train_test_split for splitting data
from sklearn.pipeline import make_pipeline  # Import make_pipeline for creating ML pipelines
from sklearn.preprocessing import StandardScaler  # Import StandardScaler for feature scaling
from sklearn.linear_model import LogisticRegression, RidgeClassifier # Import classifiers
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier # Import ensemble classifiers
from sklearn.metrics import accuracy_score # Accuracy metrics 
import pickle # For saving the model

mp_drawing = mp.solutions.drawing_utils # Mediapipe drawing utilities
mp_holistic = mp.solutions.holistic # Mediapipe landmark detection models
mp_face_mesh = mp.solutions.face_mesh # Mediapipe Face Mesh model, Face mesh gives way too many points, Contour gives less points

df = pd.read_csv('coords.csv')

x = df.drop('class', axis=1) # features
y = df['class'] # target value

x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.3, random_state=42) # Splitting data into training and testing sets

pipelines = {
    'lr':make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
    'rc':make_pipeline(StandardScaler(), RidgeClassifier()),
    'rf':make_pipeline(StandardScaler(), RandomForestClassifier()),
    'gb':make_pipeline(StandardScaler(), GradientBoostingClassifier()),
} # Creating pipelines for different algorithms
fit_models = {}
for algo, pipeline in pipelines.items():
    model = pipeline.fit(x_train, y_train)
    fit_models[algo] = model
print(fit_models) # Training models

for algo, model in fit_models.items():
    yhat = model.predict(x_test)
    ac_score = accuracy_score(y_test, yhat)
    print(algo, ac_score) # Finding accuracy score for each model

with open('body_lang_model.pkl', 'wb') as f:
    pickle.dump(fit_models['rc'], f)  # Saving the RidgeClassifier model