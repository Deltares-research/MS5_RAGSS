from huggingface_hub import snapshot_download

local_path = snapshot_download(
    repo_id="Qwen/Qwen3-Embedding-8B",
    local_dir=r"P:\11211476-ragss\embedding_snaps",
    local_dir_use_symlinks=False   # ensures real files, not symlinks
)

print("Model saved to:", local_path)


