import base64
import requests

pdf_path = r"C:\Users\shine\skillsagent\docs\floating slab\xxxxxxxxxxxxxxx.pdf"

with open(pdf_path, "rb") as f:
    b64 = base64.b64encode(f.read()).decode("utf-8")

resp = requests.post(
    "http://127.0.0.1:8000/process-pdf",
    json={"pdf_base64": b64, "pdf_name": "xxxxxxxxxxxxxxx.pdf"},
    stream=True,
    timeout=1800
)

print("HTTP:", resp.status_code)
for line in resp.iter_lines(decode_unicode=True):
    if line and line.startswith("data: "):
        print(line[6:])
