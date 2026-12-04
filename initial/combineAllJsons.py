import pandas as pd
import glob
import json
import os

listOfJsons = glob.glob("./data/*.json")

data_list = []
for file in listOfJsons:
    if os.path.basename(file) == "dataset.json":
        continue
    with open(file, 'r') as f:
        data_list.append(json.load(f))

df = pd.DataFrame(data_list)
df.to_json("dataset.json", orient="records", indent = 4)

print(f"Successfully combined {len(data_list)} JSON files into dataset.json")

