import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

df = pd.read_csv('cleaned_traffic_accidents.csv')

# إزالة الصفوف اللي الهدف فيها مفقود قبل التقسيم
df = df.dropna(subset=['Accident_severity'])

cat_features = [
    'Road_surface_conditions',
    'Light_conditions',
    'Weather_conditions',
    'Types_of_Junction',
    'Type_of_collision',
    'Day_of_week',
    'Area_accident_occured',
    'Road_allignment',
    'Vehicle_movement'
]

num_features = [
    col for col in ['Hour', 'Is_Weekend', 'Total_Affected']
    if col in df.columns
]

features = cat_features + num_features

X = df[features]
y = df['Accident_severity']

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.25,
    random_state=42,
    stratify=y
)

# --- الإضافة: Random Oversampling على بيانات التدريب فقط ---
train_df = pd.concat([X_train, y_train], axis=1)
target_col = y_train.name
max_count = train_df[target_col].value_counts().max()

balanced_train = pd.concat([
    grp.sample(n=max_count, replace=True, random_state=42)
    for _, grp in train_df.groupby(target_col)
]).sample(frac=1, random_state=42)

X_train_bal = balanced_train[features]
y_train_bal = balanced_train[target_col]
# ----------------------------------------------------------

cat_transformer = Pipeline([
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('encoder', OneHotEncoder(handle_unknown='ignore'))
])

num_transformer = Pipeline([
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])

preprocessor = ColumnTransformer(
    transformers=[
        ('cat', cat_transformer, cat_features),
        ('num', num_transformer, num_features)
    ]
)

model = Pipeline([
    ('preprocessing', preprocessor),
    ('knn', KNeighborsClassifier(
        n_neighbors=11,
        metric='euclidean'
    ))
])

model.fit(X_train_bal, y_train_bal)

y_pred = model.predict(X_test)

print("Accuracy:", accuracy_score(y_test, y_pred))

print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))
print(classification_report(y_test, y_pred))

# --- Quick interactive prediction (top 5 features + defaults for the rest) ---
def pick_option(title, options):
    print(f"\n{title}:")
    for idx, val in enumerate(options, start=1):
        print(f"  {idx}) {val}")
    while True:
        choice = input("Choose number: ").strip()
        if choice.isdigit() and 1 <= int(choice) <= len(options):
            return options[int(choice) - 1]
        print("Invalid choice, try again.")

road_options = [
    v for v in ['Dry', 'Wet or damp', 'Snow', 'Flood over 3cm. deep']
    if v in set(df['Road_surface_conditions'].dropna())
] or sorted(df['Road_surface_conditions'].dropna().unique().tolist())[:5]

light_options = [
    v for v in ['Daylight', 'Darkness - lights lit', 'Darkness - no lighting']
    if v in set(df['Light_conditions'].dropna())
] or sorted(df['Light_conditions'].dropna().unique().tolist())[:5]

collision_options = [
    v for v in [
        'Vehicle with vehicle collision',
        'Collision with pedestrians',
        'Rollover',
        'Collision with roadside objects'
    ]
    if v in set(df['Type_of_collision'].dropna())
] or sorted(df['Type_of_collision'].dropna().unique().tolist())[:5]

road_val = pick_option("Road_surface_conditions", road_options)
light_val = pick_option("Light_conditions", light_options)
collision_val = pick_option("Type_of_collision", collision_options)

hour_val = int(input("\nHour (0-23, e.g. 18): ").strip() or df['Hour'].median())
affected_val = float(input("Total_Affected (e.g. 2): ").strip() or df['Total_Affected'].median())

default_row = {}
for col in cat_features:
    mode_vals = df[col].dropna().mode()
    default_row[col] = mode_vals.iloc[0] if not mode_vals.empty else 'Unknown'
for col in num_features:
    default_row[col] = float(df[col].median())

default_row['Road_surface_conditions'] = road_val
default_row['Light_conditions'] = light_val
default_row['Type_of_collision'] = collision_val
default_row['Hour'] = hour_val
default_row['Total_Affected'] = affected_val

new_case = pd.DataFrame([default_row])[features]

prediction = model.predict(new_case)
probabilities = model.predict_proba(new_case)

print("\nPredicted Severity:", prediction[0])
print("Probabilities:", dict(zip(model.classes_, probabilities[0].round(3))))
