import kagglehub

# Download latest version
path = kagglehub.dataset_download("hopesb/student-depression-dataset", output_dir="./data")

print("Path to dataset files:", path)
