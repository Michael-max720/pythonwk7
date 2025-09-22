# Task 1: Load and Explore the Dataset
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Step 1: Load the dataset
try:
    df = pd.read_csv("iris.csv")   # Replace "iris.csv" with your dataset file path
    print("✅ Dataset loaded successfully!")
except FileNotFoundError:
    print("❌ File not found. Please check the filename and path.")
    df = pd.DataFrame()  # empty df to avoid crash

# Step 2: Display first few rows
print("\n--- First 5 Rows ---")
print(df.head())

# Step 3: Dataset structure
print("\n--- Dataset Info ---")
print(df.info())

# Step 4: Check for missing values
print("\n--- Missing Values ---")
print(df.isnull().sum())
df = df.dropna() 
# Step 1: Basic statistics
print("\n--- Basic Statistics ---")
print(df.describe())

# Step 2: Grouping example (group by species and get mean of numerical values)
if "species" in df.columns:
    grouped = df.groupby("species").mean(numeric_only=True)
    print("\n--- Mean per Species ---")
    print(grouped)
plt.figure(figsize=(6,4))
df.iloc[:,0].plot(kind="line", title="Line Chart Example")
plt.xlabel("Index")
plt.ylabel(df.columns[0])
plt.show()

# 2. Bar chart (mean value per category)
if "species" in df.columns:
    grouped[df.columns[0]].plot(kind="bar", title=f"Average {df.columns[0]} per Species")
    plt.xlabel("Species")
    plt.ylabel(df.columns[0])
    plt.show()

# 3. Histogram (distribution of a numeric column
plt.figure(figsize=(6,4))
plt.hist(df.iloc[:,0], bins=10, edgecolor="black")
plt.title("Histogram of " + df.columns[0])
plt.xlabel(df.columns[0])
plt.ylabel("Frequency")
plt.show()
plt.figure(figsize=(6,4))
plt.scatter(df.iloc[:,0], df.iloc[:,1], alpha=0.7)
plt.title(f"Scatter Plot: {df.columns[0]} vs {df.columns[1]}")
plt.xlabel(df.columns[0])
plt.ylabel(df.columns[1])
plt.show()
sns.pairplot(df, hue="species")
plt.show()
