import pandas as pd
import time

file_path = "processed/clean_transactions.csv"

print("Testing CSV loading...")

start = time.time()

df = pd.read_csv(file_path, nrows=1000)

print("Successfully loaded 1000 rows!")
print("Columns:", df.columns.tolist())
print("Shape:", df.shape)
print("Time taken:", round(time.time() - start, 2), "seconds")