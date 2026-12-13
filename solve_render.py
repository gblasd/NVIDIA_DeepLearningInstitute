import json
from pathlib import Path

# path = Path("RapidapplicationDevelopmentWithLLMs/04_seq2seq.ipynb")
# path = Path("RapidapplicationDevelopmentWithLLMs/03_encoder_task.ipynb")
path = Path("RapidapplicationDevelopmentWithLLMs/065_running_server.ipynb")
notebook = json.loads(path.read_text(encoding="utf-8"))

# Remove the saved widget state, which GitHub cannot render here.
notebook.get("metadata", {}).pop("widgets", None)

# Remove widget-view payloads from cell outputs; keep text and other output formats.
for cell in notebook.get("cells", []):
    for output in cell.get("outputs", []):
        data = output.get("data", {})
        data.pop("application/vnd.jupyter.widget-view+json", None)

path.write_text(
    json.dumps(notebook, ensure_ascii=False, indent=1) + "\n",
    encoding="utf-8",
)