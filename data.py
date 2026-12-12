import kagglehub
from pathlib import Path
# Download latest version
current_directory = Path.cwd()
print(current_directory)
path = kagglehub.competition_download('eth-aml-2026-project-task-2',output_dir=current_directory/'data')

print("Path to competition files:", path)