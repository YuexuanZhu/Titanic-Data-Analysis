import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "titanic.csv"
OUTPUT_DIR = BASE_DIR / "results"

OUTPUT_DIR.mkdir(exist_ok=True)

plt.rcParams["axes.unicode_minus"] = False

def load_data(path):
    df = pd.read_csv(path)
    print("Data loaded successfully!")
    return df

def explore_data(df):

    print("\n========== 1. FIRST FIVE ROWS ==========")
    print(df.head())

    print("\n========== 2. DATA SIZE ==========")
    print("Rows and columns:", df.shape)

    print("\n========== 3. COLUMN NAMES ==========")
    print(df.columns.tolist())

    print("\n========== 4. DATA INFORMATION ==========")
    df.info()

    print("\n========== 5. DESCRIPTIVE STATISTICS ==========")
    print(df.describe())

    print("\n========== 6. MISSING VALUES ==========")
    print(df.isnull().sum())

    print("\n========== 7. MISSING VALUE PERCENTAGE ==========")
    missing_ratio = df.isnull().mean() * 100
    print(missing_ratio.round(2))

    print("\n========== 8. DUPLICATE RECORDS ==========")
    print("Duplicate rows:", df.duplicated().sum())

    print("\n========== 9. COLUMN TYPES ==========")

    numeric_columns = df.select_dtypes(
        include=np.number
    ).columns.tolist()

    categorical_columns = df.select_dtypes(
        exclude=np.number
    ).columns.tolist()

    print("Numeric columns:", numeric_columns)
    print("Categorical columns:", categorical_columns)


def clean_data(df):

    df_clean = df.copy()

    print("\n========== DATA CLEANING ==========")

    age_median = df_clean["Age"].median()

    df_clean["Age"] = df_clean["Age"].fillna(
        age_median
    )

    print("Age missing values filled using median:", age_median)

    embarked_mode = df_clean["Embarked"].mode()[0]

    df_clean["Embarked"] = df_clean["Embarked"].fillna(
        embarked_mode
    )

    print("Embarked missing values filled using mode:", embarked_mode)

    print("Duplicate records:", df_clean.duplicated().sum())

    print("\nMissing values after cleaning:")
    print(df_clean.isnull().sum())

    return df_clean

def detect_outliers(df):

    print("\n========== OUTLIER DETECTION ==========")

    for column in ["Age", "Fare"]:

        Q1 = df[column].quantile(0.25)
        Q3 = df[column].quantile(0.75)

        IQR = Q3 - Q1

        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR

        outliers = df[
            (df[column] < lower_bound) |
            (df[column] > upper_bound)
        ]

        print("\nColumn:", column)
        print("Lower bound:", lower_bound)
        print("Upper bound:", upper_bound)
        print("Potential outliers:", len(outliers))

def numpy_analysis(df):

    print("\n========== NUMPY ANALYSIS ==========")

    age_array = df["Age"].dropna().to_numpy()

    print("Age array:")
    print(age_array)

    print("Array shape:", age_array.shape)

    print("Mean age:", np.mean(age_array))

    print("Standard deviation:", np.std(age_array))

    print("Median age:", np.median(age_array))

    young_passengers = age_array[age_array < 18]

    print("Number of passengers under 18:", len(young_passengers))


def group_analysis(df):

    print("\n========== GROUP ANALYSIS ==========")

    print("\nSurvival rate by gender:")
    print(
        df.groupby("Sex")["Survived"].mean()
    )

    print("\nPassenger numbers by gender:")
    print(
        df.groupby("Sex").size()
    )

    print("\nSurvival rate by passenger class:")
    print(
        df.groupby("Pclass")["Survived"].mean()
    )

    print("\nPassenger numbers by class:")
    print(
        df.groupby("Pclass").size()
    )

    df_age = df.copy()

    df_age["AgeGroup"] = pd.cut(
        df_age["Age"],
        bins=[0, 12, 18, 35, 60, 100],
        labels=[
            "Child",
            "Teenager",
            "Young Adult",
            "Adult",
            "Senior"
        ],
        include_lowest=True
    )

    print("\nSurvival rate by age group:")
    print(
        df_age.groupby(
            "AgeGroup",
            observed=False
        )["Survived"].mean()
    )

    print("\nAverage fare by passenger class:")
    print(
        df.groupby("Pclass")["Fare"].mean()
    )

    print("\nAverage age by passenger class:")
    print(
        df.groupby("Pclass")["Age"].mean()
    )

def visualize_data(df):

    print("\n========== DATA VISUALIZATION ==========")

    plt.figure(figsize=(8, 5))

    plt.hist(
        df["Age"].dropna(),
        bins=20,
        edgecolor="black"
    )

    plt.title("Age Distribution of Titanic Passengers")
    plt.xlabel("Age")
    plt.ylabel("Number of Passengers")

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "figure1_age_distribution.png")
    plt.show()
    plt.close()

    survival_gender = df.groupby("Sex")["Survived"].mean()

    plt.figure(figsize=(7, 5))

    survival_gender.plot(
        kind="bar",
        edgecolor="black"
    )

    plt.title("Survival Rate by Gender")
    plt.xlabel("Gender")
    plt.ylabel("Survival Rate")
    plt.ylim(0, 1)

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "figure2_survival_by_gender.png")
    plt.show()
    plt.close()

    plt.figure(figsize=(8, 5))

    for survival_status, label in [
        (0, "Not Survived"),
        (1, "Survived")
    ]:

        subset = df[df["Survived"] == survival_status]

        plt.scatter(
            subset["Age"],
            subset["Fare"],
            alpha=0.5,
            label=label
        )

    plt.title("Relationship Between Age and Fare")
    plt.xlabel("Age")
    plt.ylabel("Fare")
    plt.legend()

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "figure3_age_vs_fare.png")
    plt.show()
    plt.close()

    plt.figure(figsize=(8, 5))

    fare_data = [
        df[df["Pclass"] == class_number]["Fare"].dropna()
        for class_number in [1, 2, 3]
    ]

    plt.boxplot(
        fare_data,
        labels=["1st Class", "2nd Class", "3rd Class"]
    )

    plt.title("Fare Distribution by Passenger Class")
    plt.xlabel("Passenger Class")
    plt.ylabel("Fare")

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "figure4_fare_by_class.png")
    plt.show()
    plt.close()

    plt.figure(figsize=(7, 5))

    df.groupby("Pclass")["Survived"].mean().plot(
        kind="bar",
        edgecolor="black"
    )

    plt.title("Survival Rate by Passenger Class")
    plt.xlabel("Passenger Class")
    plt.ylabel("Survival Rate")
    plt.ylim(0, 1)

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "figure5_survival_by_class.png")
    plt.show()
    plt.close()

    print("All figures have been saved!")

def compare_cleaning(original, cleaned):

    print("\n========== CLEANING COMPARISON ==========")

    comparison = pd.DataFrame({
        "Before Cleaning": original.isnull().sum(),
        "After Cleaning": cleaned.isnull().sum()
    })

    print(comparison)

    comparison.to_csv(
        OUTPUT_DIR / "cleaning_comparison.csv"
    )


def save_data(df):

    output_path = OUTPUT_DIR / "titanic_cleaned.csv"

    df.to_csv(output_path, index=False)

    print("\nCleaned data saved to:", output_path)



def main():

    print("====================================")
    print("TITANIC EDA PROJECT STARTED")
    print("====================================")

    df = load_data(DATA_PATH)

    explore_data(df)

    df_clean = clean_data(df)

    detect_outliers(df_clean)

    numpy_analysis(df_clean)

    group_analysis(df_clean)

    visualize_data(df_clean)

    compare_cleaning(df, df_clean)

    save_data(df_clean)

    print("\n====================================")
    print("TITANIC EDA PROJECT COMPLETED!")
    print("====================================")

main()
