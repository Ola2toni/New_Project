# IMPORT THE PYTHON LIBRARY
import os
import random
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from matplotlib import cm
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.svm import SVR
from xgboost import XGBRegressor
from catboost import CatBoostRegressor
from sklearn.model_selection import cross_val_score, KFold
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from tensorflow.keras.utils import to_categorical
import warnings
warnings.filterwarnings("ignore")

# ==== SET SEED FOR REPRODUCIBILITY ====
seed = 70
random.seed(seed)
np.random.seed(seed)
tf.random.set_seed(seed)


# LOAD THE DATASET
# Identify the folder path
train_folder = 'CALCE/Train'
test_folder = 'CALCE/Test'

# Load all CSVs from train folder
train_df_list = []
for file in os.listdir(train_folder):
    if file.endswith('.csv'):
        df = pd.read_csv(os.path.join(train_folder, file))
        df['source_file'] = file
        train_df_list.append(df)
train_df = pd.concat(train_df_list, ignore_index=True)

# Load all CSVs from test folder
test_df_list = []
for file in os.listdir(test_folder):
    if file.endswith('.csv'):
        df = pd.read_csv(os.path.join(test_folder, file))
        df['source_file'] = file
        test_df_list.append(df)
test_df = pd.concat(test_df_list, ignore_index=True)

# DATAPREPROCESSING
train_df = train_df.dropna().reset_index(drop=True)


# Calculate initial capacity per source file for both the training and test set
train_df['initial_capacity'] = train_df.groupby('source_file')['Discharge_CapacityAh'].transform('first')

test_df['initial_capacity'] = test_df.groupby('source_file')['Discharge_CapacityAh'].transform('first')

# State of Health Calculation
train_df['SoH'] = (train_df['Discharge_CapacityAh'] / train_df['initial_capacity']) * 100
test_df['SoH'] = (test_df['Discharge_CapacityAh'] / test_df['initial_capacity']) * 100


print(train_df)
# Drop unused columns
# features = [col for col in train_df.columns if col not in ['capacity', 'initial_capacity', 'SoH', 'SoH_class',
# 'source_file']]
print(train_df[['Discharge_CapacityAh', 'initial_capacity', 'SoH']].describe())
print(train_df['SoH'].value_counts())

# EDA
for col in train_df:
    sns.set_style("darkgrid")
    sns.histplot(train_df[col], kde=True)
    plt.title(f"Distribution of {col}")
    plt.show()

# DETERMINE YOUR METRICS OF FEATURES AND TARGET VARIABLES
features = ['Data_Point', 'Test_Time_s_', 'Step_Time_s_', 'Step_Index', 'Cycle_Index', 'I', 'V', 'ChargeCapacityAh',
            'Discharge_CapacityAh', 'Charge_EnergyWh', 'Discharge_EnergyWh', 'dV_dt_V_s_',
            'Internal_Resistance_Ohm_',
            'Is_FC_Data', 'AC_Impedance_Ohm_',
            'ACI_Phase_Angle_Deg_', 'T', 'SOC', 'QAccu']

X_train = train_df[features]
y_train = train_df['SoH']

# Use same features on test set
X_test = test_df[features]
y_test = test_df['SoH']


# FEATURE SCALING
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# cv = KFold(n_splits=10, shuffle=True, random_state=seed)
#
#
# # Cross-validation function
# def cross_validate(classifier, x_t, y_t):
#     accuracies = cross_val_score(estimator=classifier, X=x_t, y=y_t, cv=cv)
#     print("Accuracy: {:.2f} %".format(accuracies.mean() * 100))
#     print("Standard Deviation: {:.2f} %".format(accuracies.std() * 100))

# # LABEL ENCODING
# le = LabelEncoder()
# y_train_encoded = le.fit_transform(y_train)
# y_test_encoded = le.fit_transform(y_test)


# HYPER-PARAMETER TUNING OF THE MODELS ON THE SETS
# ---It involves training and predicting the models on the datasets
# Random Forest Model
rf = RandomForestRegressor(random_state=seed)
rf_params = {'n_estimators': [100], 'max_depth': [5]}
grid_rf = GridSearchCV(rf, rf_params, cv=3)
grid_rf.fit(X_train, y_train)
# print("Training Score:", grid_rf.score(X_train, y_train))
rf_pred = grid_rf.predict(X_test)

# # Decision Tree Model
dt = DecisionTreeRegressor(random_state=seed)
dt_params = {'max_depth': [5]}
grid_dt = GridSearchCV(dt, dt_params, cv=3)
grid_dt.fit(X_train, y_train)
# print("Training Score:", grid_dt.score(X_train, y_train))
dt_pred = grid_dt.predict(X_test)

# XGBoost Model
xgb = XGBRegressor(use_label_encoder=False, eval_metric='mlogloss', random_state=seed)
xgb_params = {'n_estimators': [100], 'max_depth': [5]}
grid_xgb = GridSearchCV(xgb, xgb_params, cv=3)
grid_xgb.fit(X_train, y_train)
# print("Training Score:", grid_xgb.score(X_train, y_train))
xgb_pred = grid_xgb.predict(X_test)

# # CatBoost Model
cb = CatBoostRegressor(verbose=0, random_state=seed)
cb_params = {'depth': [4, 6], 'iterations': [100]}
grid_cb = GridSearchCV(cb, cb_params, cv=3)
grid_cb.fit(X_train, y_train)
# print("Training Score:", grid_cb.score(X_train, y_train))
cb_pred = grid_cb.predict(X_test)

# AdaBoost Model
# ab = AdaBoostRegressor(random_state=seed)
# ab_params = {
#     'n_estimators': [50, 100],
#     'learning_rate': [0.5, 1.0]
# }
# grid_ab = GridSearchCV(ab, ab_params, cv=3)
# grid_ab.fit(X_train, y_train)
# ab_pred = grid_ab.predict(X_test)

# LightGBM Model
# lgb = LGBMRegressor(random_state=seed)
# lgb_params = {
#     'n_estimators': [100],
#     'max_depth': [5, 10]
# }
# grid_lgb = GridSearchCV(lgb, lgb_params, cv=3)
# grid_lgb.fit(X_train, y_train)
# lgb_pred = grid_lgb.predict(X_test)


# SVC Model
# svm = SVR()
# svm_params = {'C': [1], 'kernel': ['linear']}
# grid_svm = GridSearchCV(svm, svm_params, cv=3)
# grid_svm.fit(X_train, y_train)
# # print("Training Score:", grid_svm.score(X_train, y_train))
# svm_pred = grid_svm.predict(X_test)

# Artificial Neural Network Model
# One-hot encode target
y_ann_train = y_train

# Create and train ANN
ann = Sequential()
ann.add(Dense(64, input_dim=X_train.shape[1], activation='relu'))
ann.add(Dense(32, activation='relu'))
ann.add(Dense(1, activation='linear'))
ann.compile(loss='mean_squared_error', optimizer='adam', metrics=['mae'])
ann.fit(X_train, y_ann_train, epochs=100, batch_size=32, shuffle=False, verbose=0)
#
# # Predict and decode labels
# # ann_train_pred = ann.predict(X_train).flatten()
ann_pred = ann.predict(X_test).flatten()


# DETERMINING THE CONFUSION MATRIX, ACCURATE SCORE AND CLASSIFICATION REPORT
results = []


def evaluate(model_name, y_true, y_pred):
    mse = mean_squared_error(y_true, y_pred)
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)

    print(f"\n===== {model_name} =====")
    print("MSE:", mse)
    print("MAE:", mae)
    print("R2 Score:", r2)

    sns.set_style("darkgrid")
    plt.figure(figsize=(8, 4))
    x = np.arange(len(y_true))
    plt.plot(x, y_true, label='Actual', alpha=0.7)
    plt.plot(x, y_pred, label='Prediction')
    plt.title(f"{model_name} - Prediction vs Actual")
    plt.xlabel("Sample Index")
    plt.ylabel("Target Value")
    plt.legend()
    plt.grid(True)
    plt.show()

    results.append({"Model": model_name, "R2 Score": r2})


    # acc = accuracy_score(y_true, y_pred)
    # print(f"\n===== {model_name} =====")
    # print("Accuracy:", acc)
    # print("Classification Report:\n", classification_report(y_true, y_pred))
    # cm = confusion_matrix(y_true, y_pred)
    # sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    # plt.title(f"{model_name} Confusion Matrix")
    # plt.xlabel("Predicted")
    # plt.ylabel("Actual")
    # plt.show()

    sns.set_style("darkgrid")
    # Create a simple index for plotting
    # x = np.arange(0, len(y_test))
    # plt.scatter(x, y_pred, label='prediction')
    # plt.scatter(x, y_test, label='actual')
    # plt.title(f"{model_name} Accuracy Score")
    # plt.legend()
    # plt.show()

    # x = np.arange(len(y_pred))
    # plt.scatter(x, y_pred, label='Prediction', s=10)
    # plt.scatter(x, y_true, label='Actual', s=10, alpha=0.7)
    # plt.title(f"{model_name} - Prediction vs Actual")
    # plt.legend()
    # plt.show()
    #
    # results.append({"Model": model_name, "Accuracy": acc})
    #
    # plt.tight_layout()
    # plt.show()


evaluate("Random Forest", y_test, rf_pred)
evaluate("XGBoost", y_test, xgb_pred)
evaluate("Decision Tree", y_test, dt_pred)
evaluate("CatBoost", y_test, cb_pred)
# evaluate("SVR", y_test, svm_pred)
evaluate("ANN", y_test, ann_pred)


# Compare all model accuracies
results_df = pd.DataFrame(results).sort_values(by='R2 Score', ascending=False)
print("\nModel Comparison:\n", results_df)


# Plot bar chart
plt.figure(figsize=(10, 6))
sns.barplot(x='Model', y='R2 Score', data=results_df, palette='viridis')
plt.title('Model Accuracy Comparison')
plt.ylabel('Accuracy')
plt.ylim(0, 1)
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()


def predict_with_all_models(models_dict):
    """
    Accepts a dictionary of models, takes user input once, and returns predictions for all models.
    """
    print("\n📥 Enter values for prediction (Total features = {}):".format(len(features)))
    input_values = []
    for feat in features:
        value = float(input(f"Enter value for '{feat}': "))
        input_values.append(value)

    x_input_scaled = scaler.transform([input_values])

    print("\n🔮 Prediction Results:")
    for model_name, model in models_dict.items():
        try:
            if model_name == 'ANN':
                pred = model.predict(x_input_scaled).flatten()[0]
                # pred_label = np.argmax(pred_probs, axis=1)[0]
            else:
                pred = model.predict(x_input_scaled)[0]

            # class_label = label_encoder.inverse_transform([pred_label])[0]

            print(f"{model_name}: {pred:.2f}")
        except Exception as e:
            print(f"{model_name}: ❌ Prediction failed ({str(e)})")


models = {
    "Random Forest": grid_rf,
    "Decision Tree": grid_dt,
    "XGBoost": grid_xgb,
    "CatBoost": grid_cb,
    # "SVM": grid_svm,
    "ANN": ann
}

predict_with_all_models(models)

# def new_prediction(classifier, stan):
#     print(classifier.predict(stan.transform([[2099,20998,7.0624,7,1,-0.00025413,3.6956,1.746,0.90346,6.8368,3.4044,0,0,0,0,0,0,0.5,-2.9237e-07]])))
#
#
# new_prediction(grid_rf, scaler)
# new_prediction(grid_dt, scaler)
# new_prediction(grid_xgb, scaler)
# new_prediction(grid_cb, scaler)
# # new_prediction(svm, scaler)
# new_prediction(ann, scaler)

