import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# تحميل البيانات
df = pd.read_csv("RTA Dataset.csv")

# تعويض القيم المفقودة بالـ mode لعمودين فئويين
modeofre = df['Vehicle_driver_relation'].mode()[0]
df['Vehicle_driver_relation'] = df['Vehicle_driver_relation'].fillna(modeofre)
modeofow = df['Owner_of_vehicle'].mode()[0]
df['Owner_of_vehicle'] = df['Owner_of_vehicle'].fillna(modeofow)

# تصنيف الأعمدة لجزء الـ Unknown والـ NaN
unknown_cols = [
    "Defect_of_vehicle",
    "Service_year_of_vehicle",
    "Sex_of_casualty",
    "Age_band_of_casualty",
    "Casualty_severity",
    "Work_of_casuality",
    "Fitness_of_casuality",
    "Pedestrian_movement",
    "Casualty_class",
]
keep_nan_cols = [
    "Day_of_week",
    "Age_band_of_driver",
    "Sex_of_driver",
    "Area_accident_occured",
    "Lanes_or_Medians",
    "Road_allignment",
    "Types_of_Junction",
    "Road_surface_type",
    "Road_surface_conditions",
    "Light_conditions",
    "Weather_conditions",
    "Type_of_collision",
    "Cause_of_accident",
    "Accident_severity",
    "Vehicle_movement",
]
hidden_missing_map = {
    "na": "Unknown", "NA": "Unknown", "unknown": "Unknown",
    "UNKNOWN": "Unknown", "Unknown or other": "Unknown", "other": "Other",
}

# تنظيف الأعمدة المحددة لتصبح Unknown
for col in unknown_cols:
    if col in df.columns:
        df[col] = df[col].astype("string").str.strip()
        df[col] = df[col].replace(hidden_missing_map)
        df[col] = df[col].fillna("Unknown")

# تنظيف الأعمدة المحددة مع الإبقاء على NaN
for col in keep_nan_cols:
    if col in df.columns:
        s = df[col].astype("string").str.strip()
        s = s.replace({
            "na": np.nan, "NA": np.nan,
            "unknown": np.nan, "UNKNOWN": np.nan,
            "Unknown or other": np.nan,
            "other": "Other",
        })
        df[col] = s

# إصلاح التشوهات النصية
df["Fitness_of_casuality"] = df["Fitness_of_casuality"].replace({"NormalNormal": "Normal"})
df["Area_accident_occured"] = df["Area_accident_occured"].replace({"Rural village areasOffice areas": np.nan})
df["Pedestrian_movement"] = df["Pedestrian_movement"].replace({
    "Crossing from nearside - masked by parked or statioNot a Pedestrianry vehicle":
        "Crossing from nearside - masked by parked or stationary vehicle",
    "Crossing from offside - masked by  parked or statioNot a Pedestrianry vehicle":
        "Crossing from offside - masked by parked or stationary vehicle",
    "In carriageway, statioNot a Pedestrianry - not crossing  (standing or playing)":
        "In carriageway, stationary - not crossing (standing or playing)",
    "In carriageway, statioNot a Pedestrianry - not crossing  (standing or playing) - masked by parked or statioNot a Pedestrianry vehicle":
        "In carriageway, stationary - not crossing (standing or playing) - masked by parked or stationary vehicle",
    "statioNot a Pedestrianry": "stationary",
})
df["Defect_of_vehicle"] = df["Defect_of_vehicle"].replace({"5": "Unknown", "7": "Unknown"})
df["Age_band_of_casualty"] = df["Age_band_of_casualty"].replace({"5": "Unknown"})

# تحويل الوقت والأرقام وتعويض المفقود بالوسيط
df["Time"] = pd.to_datetime(df["Time"], errors="coerce")
df["Hour"] = df["Time"].dt.hour.fillna(df["Time"].dt.hour.median()).astype(int)
df["Number_of_vehicles_involved"] = pd.to_numeric(df["Number_of_vehicles_involved"], errors="coerce")
df["Number_of_casualties"] = pd.to_numeric(df["Number_of_casualties"], errors="coerce")
df["Number_of_vehicles_involved"] = df["Number_of_vehicles_involved"].fillna(df["Number_of_vehicles_involved"].median())
df["Number_of_casualties"] = df["Number_of_casualties"].fillna(df["Number_of_casualties"].median())

# هندسة الخصائص الأساسية
df["Is_Weekend"] = df["Day_of_week"].isin(["Friday", "Saturday"]).astype(int)
df["Total_Affected"] = df["Number_of_vehicles_involved"] + df["Number_of_casualties"]
df["Severity_Target"] = df["Accident_severity"].map({"Slight Injury": 0, "Serious Injury": 1, "Fatal injury": 2})

# رسم توزيع الحوادث حسب الساعة
hour_counts = df['Hour'].value_counts().sort_index()
plt.figure(figsize=(12, 5))
sns.barplot(x=hour_counts.index, y=hour_counts.values)
plt.title('Number of Accidents by Hour')
plt.xlabel('Hour of the Day')
plt.ylabel('Number of Accidents')
plt.xticks(range(24))
plt.tight_layout()
plt.show()

# رسم توزيع الحوادث حسب أيام الأسبوع
day_order = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
day_counts = df['Day_of_week'].value_counts().reindex(day_order)
plt.figure(figsize=(10, 5))
sns.barplot(x=day_counts.index, y=day_counts.values)
plt.title('Number of Accidents by Day of Week')
plt.xlabel('Day of Week')
plt.ylabel('Number of Accidents')
plt.xticks(rotation=15)
plt.tight_layout()
plt.show()

# رسم الطقس وحالة الطريق
fig, axes = plt.subplots(1, 2, figsize=(16, 6))
weather_counts = df['Weather_conditions'].value_counts()
sns.barplot(x=weather_counts.values, y=weather_counts.index, ax=axes[0])
axes[0].set_title('Accidents by Weather Conditions')
axes[0].set_xlabel('Number of Accidents')
axes[0].set_ylabel('Weather Conditions')
road_counts = df['Road_surface_conditions'].value_counts()
sns.barplot(x=road_counts.values, y=road_counts.index, ax=axes[1])
axes[1].set_title('Accidents by Road Surface Conditions')
axes[1].set_xlabel('Number of Accidents')
axes[1].set_ylabel('Road Surface Conditions')
plt.tight_layout()
plt.show()

# رسم عمر السائق وخبرة القيادة
plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
sns.countplot(data=df, x='Age_band_of_driver', order=df['Age_band_of_driver'].value_counts().index)
plt.title('Driver Age')
plt.subplot(1, 2, 2)
sns.countplot(data=df, x='Driving_experience', order=df['Driving_experience'].value_counts().index)
plt.title('Driving Experience')
plt.xticks(rotation=30)
plt.tight_layout()
plt.show()

# رسم أسباب الحوادث
plt.figure(figsize=(12, 7))
cause_counts = df['Cause_of_accident'].value_counts()
sns.barplot(x=cause_counts.values, y=cause_counts.index)
plt.title('Causes of Accidents')
plt.xlabel('Number of Accidents')
plt.ylabel('Cause')
plt.tight_layout()
plt.show()

# رسم شدة الحادث حسب حالة الطريق والإضاءة
fig, axes = plt.subplots(1, 2, figsize=(15, 5))
sns.countplot(data=df, x='Road_surface_conditions', hue='Accident_severity', ax=axes[0])
axes[0].set_title('Accident Severity by Road Conditions')
axes[0].tick_params(axis='x', rotation=20)
sns.countplot(data=df, x='Light_conditions', hue='Accident_severity', ax=axes[1])
axes[1].set_title('Accident Severity by Light Conditions')
axes[1].tick_params(axis='x', rotation=20)
plt.tight_layout()
plt.show()

# حفظ النسخة النهائية بعد التنظيف والرسوم
df.to_csv("cleaned_traffic_accidents.csv", index=False)
