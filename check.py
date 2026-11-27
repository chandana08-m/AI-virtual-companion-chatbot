import pandas as pd

# Load dataset
df = pd.read_csv(r"C:\Users\Vyshini.BM\Desktop\miniproject\Mental-health-Chatbot\data\combined_dataset_cleaned.csv")

# Check some random rows
print(df.sample(10))
