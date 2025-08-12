import openai
import base64
import json
import csv
import os
from dotenv import load_dotenv

# OpenAI API key
openai.api_key = os.getenv("OPENAI_API")

# Path to medical image
image_path = "C:\\Users\\Swarnim Seth\\Desktop\\Swarnim\\Arete\\Data\\new2.jpeg"

# Encode image to base64
with open(image_path, "rb") as img_file:
    base64_image = base64.b64encode(img_file.read()).decode("utf-8")

# Prompt for GPT-4 Vision
prompt = """
You are a medical document analyst.

Your task is to carefully extract structured data from a medical prescription image. These images may contain printed or handwritten text and might be blurred, low-resolution, or partially cut.

Extract the following **precisely as visible**, with zero assumptions or guesswork:

- Patient Name
- UHID (Unique Health ID) → usually a 10–13 digit number, often labeled as “UHID”, “UNID”, “UID”, “OP Number”, or similar. Use caution NOT to confuse with phone numbers.
- Age
- Phone Number
- Sex
- Doctor's Name (include full name if visible, including prefix "Dr.")
- Department (e.g., Cardiology, Orthopedics — inferred from labels or context)
- Consultation Date
- Diagnostics Advised (Yes/No)
- Diagnostic Test(s) (e.g., MRI, CT, Blood Test — list as many as found)
- Diagnostics Reason (if any — from context or notes)
- Admission Advised (Yes/No)
- Admission Reason (if any)

**Instructions:**
- If the UHID is partially cut, blurred, or not clearly labeled, try your best to infer from numeric patterns, BUT return “Not Found” if uncertain.
- Distinguish UHID from other numbers (e.g., phone number is usually 10 digits starting with 9, 8, or 7).
- Be precise — do NOT guess based on medical knowledge.
- If any data is unreadable or absent, write “Not Found”.
- Check handwritten instructions at the bottom or sides (e.g., "MRI", "CBC", "Admit for...").

Return your result as a **JSON list**, even if there's only one image.
"""

# Send request to OpenAI
response = openai.ChatCompletion.create(
    model="gpt-4o",
    messages=[
        {
            "role": "user",
            "content": [
                {"type": "text", "text": prompt},
                {"type": "image_url", "image_url": {
                    "url": f"data:image/jpeg;base64,{base64_image}"}}
            ]
        }
    ],
    max_tokens=1500
)

# Extract and clean response
reply = response['choices'][0]['message']['content']

# Print raw JSON to console
print("\n--- Raw JSON Output ---\n")
try:
    # Clean up code block if wrapped in ```json
    if reply.strip().startswith("```json"):
        reply = reply.strip().removeprefix("```json").removesuffix("```").strip()
    elif reply.strip().startswith("```"):
        reply = reply.strip().removeprefix("```").removesuffix("```").strip()

    data = json.loads(reply)
    print(json.dumps(data, indent=4))  # Pretty print to console

    # Save to CSV
    csv_file = "extracted_prescription_data.csv"
    file_exists = os.path.isfile(csv_file)

    # Convert any list values (e.g., Diagnostic Test(s)) to comma-separated strings
    for item in data:
        for k, v in item.items():
            if isinstance(v, list):
                item[k] = ", ".join(v)

    with open(csv_file, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=data[0].keys())
        if not file_exists:
            writer.writeheader()
        writer.writerows(data)

    print(f"\nData appended to: {csv_file}")

except json.JSONDecodeError:
    print("Failed to decode JSON:")
    print(reply)
except PermissionError:
    print("Please close the CSV file before running the script again.")
