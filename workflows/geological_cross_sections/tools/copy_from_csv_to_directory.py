import pandas as pd
from pathlib import Path
import json
import shutil

lookup_directories = [
    r"P:\11211476-ragss\docling_exports_v2",
    r"P:\11211476-ragss\docs_from_kennisbank\converted_docs",
]

# open the csv file and print the first 5 rows it is utf-8 encoded
df = pd.read_csv(
    r"workflows\geological_cross_sections\legacy\benchmarks_cross_section.csv",
    encoding="latin-1",
    delimiter=";",
)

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
    # get the pkl file name by replacing .pdf with .pkl and looking in the lookup directories
    pkl_file_name = f"{file_name}.pkl"
    pkl_file_location = None
    for lookup_dir in lookup_directories:
        potential_pkl_location = Path(lookup_dir) / pkl_file_name
        if potential_pkl_location.exists():
            pkl_file_location = potential_pkl_location
            # copy the pkl file to the new location with the same name but .pkl extension
            new_pkl_file_name = f"benchmark_cross_sections_docs/{file_name}.pkl"
            try:
                # if the file arleady exists in the new location, skip copying
                if Path(new_pkl_file_name).exists():
                    print(f"{new_pkl_file_name} already exists, skipping copy.")
                    continue
                shutil.copy(potential_pkl_location, new_pkl_file_name)
                print(f"Copied {potential_pkl_location} to {new_pkl_file_name}")
            except Exception as e:
                print(
                    f"Error copying {potential_pkl_location} to {new_pkl_file_name}: {e}"
                )
            break
    # copy the file to the new location
    try:
        # if the file arleady exists in the new location, skip copying
        if Path(new_file_name).exists():
            print(f"{new_file_name} already exists, skipping copy.")
            continue
        if Path(doc_location).exists():
            shutil.copy(doc_location, new_file_name)
        print(f"Copied {doc_location} to {new_file_name}")
    except Exception as e:
        print(f"Error copying {doc_location} to {new_file_name}: {e}")
