import pickle

pickle_file = r"P:\11212711-ragsms5\finegrained_cross_sections\extractions\cross_sections_database_20260811_172042.pkl"
# open the pickle file and load the data
with open(pickle_file, "rb") as f:
    data = pickle.load(f)

if not isinstance(data, dict):
    raise TypeError(f"Unexpected pickle root type: {type(data)}")

schema_version = data.get("schema_version")
run_id = data.get("run_id")
summary = data.get("summary", {})
documents = data.get("documents", {})

if schema_version != 1:
    raise ValueError(
        "Unsupported pickle schema. Expected schema_version=1 from the harmonized writer. "
        "Run master_script_create_database.py again and inspect the newly generated file."
    )

if not isinstance(documents, dict):
    raise TypeError(f"Expected 'documents' to be dict, got {type(documents)}")

computed_figures = sum(len(doc.get("figures", [])) for doc in documents.values())

print(f"schema_version={schema_version}")
print(f"run_id={run_id}")
print(f"documents={len(documents)}")
print(f"figures={summary.get('figures_saved', computed_figures)}")
print(f"documents_saved={summary.get('documents_saved', len(documents))}")
print("sample_documents=", list(documents.keys())[:5])