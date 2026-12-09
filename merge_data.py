import pandas as pd
import re

# Set dataset folder path
path = "UCI HAR Dataset/"

# Read features and activity labels safely
features = pd.read_csv(path + "features.txt", sep=r"\s+", header=None, names=["index", "feature"])
activity_labels = pd.read_csv(path + "activity_labels.txt", sep=r"\s+", header=None, names=["id", "activity"])

# Ensure unique feature names by adding index suffix if duplicate
def make_unique(names):
    counts = {}
    unique_names = []
    for n in names:
        if n not in counts:
            counts[n] = 1
            unique_names.append(n)
        else:
            counts[n] += 1
            unique_names.append(f"{n}_{counts[n]}")
    return unique_names

features["feature"] = make_unique(features["feature"])

# Load train and test data
X_train = pd.read_csv(path + "train/X_train.txt", sep=r"\s+", header=None, names=features["feature"])
y_train = pd.read_csv(path + "train/y_train.txt", sep=r"\s+", header=None, names=["activity"])
subject_train = pd.read_csv(path + "train/subject_train.txt", sep=r"\s+", header=None, names=["subject"])

X_test = pd.read_csv(path + "test/X_test.txt", sep=r"\s+", header=None, names=features["feature"])
y_test = pd.read_csv(path + "test/y_test.txt", sep=r"\s+", header=None, names=["activity"])
subject_test = pd.read_csv(path + "test/subject_test.txt", sep=r"\s+", header=None, names=["subject"])

# Merge train and test sets
X = pd.concat([X_train, X_test], axis=0)
y = pd.concat([y_train, y_test], axis=0)
subjects = pd.concat([subject_train, subject_test], axis=0)

# Combine all data
merged = pd.concat([subjects, X, y], axis=1)

# Map activity labels
activity_map = dict(zip(activity_labels.id, activity_labels.activity))
merged["activity"] = merged["activity"].map(activity_map)

# Save final dataset
merged.to_csv("UCI_HAR_full.csv", index=False)
print("✅ Dataset merged successfully and saved as UCI_HAR_full.csv")
print("Shape:", merged.shape)
