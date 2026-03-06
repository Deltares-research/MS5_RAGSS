import pandas as pd
from pathlib import Path
import json
import shutil

# open the csv file and print the first 5 rows it is utf-8 encoded
df = pd.read_csv(r"workflows\geological_cross_sections\benchmarks_cross_section.csv", encoding="latin-1", delimiter=";")

# first column is doc location copy paste each doc to a new directory called "benchmark_cross_sections_docs" and keep the same file name but change the extension to .pdf
# group by doc and loop through the groups
groups = df.groupby("doc")
for doc, group in groups:
    doc_location = doc
    # replace %20 with space
    doc_location = doc_location.replace("%20", " ")
    # get the file name without extension
    file_name = Path(doc_location).stem
    # create directory if it does not exist
    Path("benchmark_cross_sections_docs").mkdir(parents=True, exist_ok=True)
    # create the new file name with .pdf extension
    new_file_name = f"benchmark_cross_sections_docs/{file_name}.pdf"
    # copy the file to the new location
    try:
        if Path(doc_location).exists():
            shutil.copy(doc_location, new_file_name)
        print(f"Copied {doc_location} to {new_file_name}")
    except Exception as e:
        print(f"Error copying {doc_location} to {new_file_name}: {e}")

