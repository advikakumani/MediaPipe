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

mp_drawing = mp.solutions.drawing_utils # Mediapipe drawing utilities
mp_holistic = mp.solutions.holistic # Mediapipe landmark detection models
mp_face_mesh = mp.solutions.face_mesh # Mediapipe Face Mesh model, Face mesh gives way too many points, Contour gives less points

# num_cords = len(results.pose_landmarks.landmark) + len(results.face_landmarks.landmark)

# landmarks = ['class'] 
# for val in range(1, num_cords+1):
#     landmarks += ['x{}'.format(val), 'y{}'.format(val), 'z{}'.format(val), 'v{}'.format(val)]

# # Creates 'coords.csv' file and writes the x, y, z and visibility coordinates of each landmark
# with open('coords.csv', mode='w', newline='') as f:
#     csv_writer = csv.writer(f, delimiter=',', quotechar='"', quoting=csv.QUOTE_MINIMAL)
#     csv_writer.writerow(landmarks)

#class_name = 'SAD' # Example class name Sad
#class_name = 'Victorious' # Example class name Victorious
class_name = 'Happy' # Example class name Happy

csv_file='coords.csv'

FirstTime = True
if os.path.exists(csv_file) and os.path.getsize(csv_file) > 0:
    FirstTime = False

cap = cv2.VideoCapture(0)
# Initiate holistic model
with mp_holistic.Holistic(min_detection_confidence=0.5, min_tracking_confidence=0.5) as holistic:
    
    while cap.isOpened():
        ret, frame = cap.read()
        
        # Recolor Feed
        image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image.flags.writeable = False    
        
        # Make Detections
        results = holistic.process(image)
        # print(results.face_landmarks)
        
        # face_landmarks, pose_landmarks, left_hand_landmarks, right_hand_landmarks
        
        # Recolor image back to BGR for rendering
        image.flags.writeable = True 
        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        
        # 1. Draw face landmarks
        # Face Mesh gives too many points, Contour gives less points. Replacing Face Mesh with Face Contour
        mp_drawing.draw_landmarks(
            image,
            results.face_landmarks,
            mp_face_mesh.FACEMESH_CONTOURS,
            mp_drawing.DrawingSpec(color=(80,110,10), thickness=1, circle_radius=1),
            mp_drawing.DrawingSpec(color=(80,256,121), thickness=1, circle_radius=1)
                                )
        
        # 2. Right hand
        mp_drawing.draw_landmarks(image, results.right_hand_landmarks, mp_holistic.HAND_CONNECTIONS, 
                                mp_drawing.DrawingSpec(color=(80,22,10), thickness=2, circle_radius=4),
                                mp_drawing.DrawingSpec(color=(80,44,121), thickness=2, circle_radius=2)
                                )

        # 3. Left Hand
        mp_drawing.draw_landmarks(image, results.left_hand_landmarks, mp_holistic.HAND_CONNECTIONS, 
                                mp_drawing.DrawingSpec(color=(121,22,76), thickness=2, circle_radius=4),
                                mp_drawing.DrawingSpec(color=(121,44,250), thickness=2, circle_radius=2)
                                )

        # 4. Pose Detections
        mp_drawing.draw_landmarks(image, results.pose_landmarks, mp_holistic.POSE_CONNECTIONS, 
                                mp_drawing.DrawingSpec(color=(245,117,66), thickness=2, circle_radius=4),
                                mp_drawing.DrawingSpec(color=(245,66,230), thickness=2, circle_radius=2)
                                )
        
        
        #Insert CSV file Header
        if(FirstTime == True):
            num_cords = len(results.pose_landmarks.landmark) + len(results.face_landmarks.landmark)

            landmarks = ['class'] 
            for val in range(1, num_cords+1):
                landmarks += ['x{}'.format(val), 'y{}'.format(val), 'z{}'.format(val), 'v{}'.format(val)]

            # Creates 'coords.csv' file and writes the x, y, z and visibility coordinates of each landmark
            with open(csv_file, mode='a', newline='') as f:
                csv_writer = csv.writer(f, delimiter=',', quotechar='"', quoting=csv.QUOTE_MINIMAL)
                csv_writer.writerow(landmarks)
            FirstTime = False
                        
        # Export Coordinates
        try:
            pose = results.pose_landmarks.landmark
            pose_row = list(np.array([[landmark.x, landmark.y, landmark.z, landmark.visibility] for landmark in pose]).flatten()) # .flatten() makes the different landmark points into a single big array

            face = results.face_landmarks.landmark
            face_row = list(np.array([[landmark.x, landmark.y, landmark.z, landmark.visibility] for landmark in face]).flatten())

            row = pose_row + face_row
            row.insert(0, class_name)

            with open(csv_file, mode='a', newline='') as f:
                csv_writer = csv.writer(f, delimiter=',', quotechar='"', quoting=csv.QUOTE_MINIMAL)
                csv_writer.writerow(row)
        except:
            pass

        cv2.imshow('Raw Webcam Feed', image)

        if cv2.waitKey(10) & 0xFF == ord('q'):
            break
cap.release()
cv2.destroyAllWindows()

# df = pd.read_csv('coords.csv')

# x = df.drop('class', axis=1) # features
# y = df['class'] # target value

# x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.3, random_state=42)

# pipelines = {
#     'lr':make_pipeline(StandardScaler(), LogisticRegression()),
#     'rc':make_pipeline(StandardScaler(), RidgeClassifier()),
#     'rf':make_pipeline(StandardScaler(), RandomForestClassifier()),
#     'gb':make_pipeline(StandardScaler(), GradientBoostingClassifier()),
# }
# fit_models = {}
# for algo, pipeline in pipelines.items():
#     model = pipeline.fit(x_train, y_train)
#     fit_models[algo] = model

# print(len(results.pose_landmarks.landmark)) -- 33
# print(len(results.face_landmarks.landmark)) -- 468