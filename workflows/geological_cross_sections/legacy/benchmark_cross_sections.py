import pandas as pd
from pathlib import Path
import json

lookup_directories = [
    r"P:\11211476-ragss\docling_exports_v2",
    r"P:\11211476-ragss\docs_from_kennisbank\converted_docs",
]

cross_sections_jsons = [
    r"P:\11211476-ragss\docling_exports_v2\figures\cross_section_figures_finer.ndjson",
    r"P:\11211476-ragss\docs_from_kennisbank\cross_section_figures_finer.ndjson",
]

if __name__ == "__main__":
    # open the csv file and print the first 5 rows it is utf-8 encoded
    df = pd.read_csv(
        r"workflows\geological_cross_sections\legacy\benchmarks_cross_section.csv",
        encoding="latin-1",
        delimiter=";",
    )
    print(df.head())
    print(df.columns)
    # read the json files and concatenate them into a single dataframe
    json_dfs = []
    for json_file in cross_sections_jsons:
        with open(json_file, "r", encoding="utf-8") as f:
            json_data = [json.loads(line) for line in f]
            json_dfs.extend(json_data)
    # group by the doc column and count the number of rows for each doc
    doc_counts = df.groupby("doc").size()
    results = {}
    true_negative = 0
    false_negative = 0
    true_positive = 0
    false_positives = 0
    for doc, count in doc_counts.items():
        print(f"{doc}: {count} rows")
        path_lib_doc = Path(doc).stem
        # replace %20 with space
        path_lib_doc = path_lib_doc.replace("%20", " ")
        results[doc] = {"count": count, "path_lib_doc": path_lib_doc}
        # get the json data for the doc
        cross_sections_extracted = None
        for doc_from_dict in json_dfs:
            if list(doc_from_dict.keys())[0] == path_lib_doc:
                print(f"Found json data for {doc}")
                cross_sections_extracted = doc_from_dict[path_lib_doc]
                break
        if cross_sections_extracted is None:
            if count == 1 and row["if_cs"] == "none":
                true_negative += 1
            else:
                false_positives += 1
        else:
            # loop through the documents of the group
            results[doc]["results_per_row"] = []
            for index, row in df[df["doc"] == doc].iterrows():
                print(f"Processing row {index} for doc {doc}")
                is_extracted = any(
                    [
                        row["fig_num"] in figure["caption"]
                        for key, figure in cross_sections_extracted.items()
                    ]
                )
                if is_extracted:
                    true_positive += 1
                else:
                    false_negative += 1
                is_tricky = row["if_cs"] == "tricky"
            # false positives also can be in cross_sections_extracted but not in the df[df["doc"] == doc]
            for key, figure in cross_sections_extracted.items():
                if not any(
                    [
                        row["fig_num"] in figure["caption"]
                        for index, row in df[df["doc"] == doc].iterrows()
                    ]
                ):
                    false_positives += 1
    print(f"True Negatives: {true_negative}")
    print(f"False Positives: {false_positives}")
    print(f"True Positives: {true_positive}")
    print(f"False Negatives: {false_negative}")
    # to percentages
    total = true_negative + false_positives + true_positive + false_negative
    print(f"True Negatives: {true_negative} ({true_negative/total*100:.2f}%)")
    print(f"False Positives: {false_positives} ({false_positives/total*100:.2f}%)")
    print(f"True Positives: {true_positive} ({true_positive/total*100:.2f}%)")
    print(f"False Negatives: {false_negative} ({false_negative/total*100:.2f}%)")
