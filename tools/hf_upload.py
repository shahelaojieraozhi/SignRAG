from huggingface_hub import login, upload_folder

# (optional) Login with your Hugging Face credentials
login()

# 服务器没网github连不了，只能windows本地上传了，服了~
FOLDER = r"D:\DownLoad\PT_SLT_Qwen3-8B_CSL_News_lr=1e-04"
REPO_ID = "rao0/SignRAG-Qwen3-8B-CSL-Daily-PreinNews"

# Upload the whole folder into its own sub-directory, so it does NOT overwrite
# the existing files at the repo root (config.json, non_lora_trainables.bin, ...).
upload_folder(
    folder_path=FOLDER,
    repo_id=REPO_ID,
    repo_type="model",
    path_in_repo="PT_SLT_Qwen3-8B_CSL_News_lr=1e-04",
)
