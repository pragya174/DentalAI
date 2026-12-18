import os
import json
from PIL import Image
from dotenv import load_dotenv
from google import genai

# Load environment variables
load_dotenv()

# Initialize Gemini Client
client = genai.Client(
    api_key=os.getenv("GOOGLE_API_KEY")
)

def analyze_dental_image(image_path: str) -> dict:
    """
    Analyze a dental X-ray or intraoral image using Gemini Vision.

    Returns structured output:
    {
      "image_type": "",
      "possible_conditions": [],
      "findings": [],
      "confidence": "",
      "recommendation": ""
    }
    """

    try:
        # Open image
        image = Image.open(image_path)

        prompt = """
You are an expert dental radiologist.

The uploaded image may be:
- Panoramic Dental X-ray (OPG)
- Periapical X-ray
- Bitewing X-ray
- Intraoral photograph
- Gum photograph

Analyze the image carefully.

IMPORTANT:
Return ONLY valid JSON in this exact format:

{
  "image_type": "Panoramic Dental X-ray / Periapical X-ray / Bitewing X-ray / Intraoral / Gum photo",
  "possible_conditions": [
    "condition 1",
    "condition 2",
    "condition 3"
  ],
  "findings": [
    "finding 1",
    "finding 2",
    "finding 3"
  ],
  "confidence": "High / Medium / Low",
  "recommendation": "1-2 sentence clinical recommendation"
}

Rules:

1. Never provide a confirmed diagnosis.
2. Use: possible, may indicate, appears to show.
3. Only describe visible observations.
4. If image quality is poor, mention it in findings.
5. Keep findings concise.
6. confidence must be exactly: High, Medium, or Low.
7. recommendation must be short and non-diagnostic.

Return JSON only.
"""

        response = client.models.generate_content(
            model="gemini-3.5-flash-lite",
            contents=[
                prompt,
                image
            ]
        )

        text = response.text.strip() if response.text else ""

        # Extract JSON using regex pattern matching
        import re
        json_match = re.search(r'\{.*\}', text, re.DOTALL)
        if json_match:
            text = json_match.group(0)

        result = json.loads(text)

        # Ensure keys exist (safety fallback)
        return {
            "image_type": result.get("image_type", "Unknown"),
            "possible_conditions": result.get("possible_conditions", []),
            "findings": result.get("findings", []),
            "confidence": result.get("confidence", "Low"),
            "recommendation": result.get("recommendation", "No recommendation available.")
        }

    except json.JSONDecodeError:
        return {
            "image_type": "Unknown",
            "possible_conditions": [],
            "findings": [
                "Unable to parse Gemini response as JSON."
            ],
            "confidence": "Low",
            "recommendation": "Please try uploading the image again."
        }

    except Exception as e:
        return {
            "image_type": "Unknown",
            "possible_conditions": [],
            "findings": [
                f"Error: {str(e)}"
            ],
            "confidence": "Low",
            "recommendation": "Image analysis failed."
        }