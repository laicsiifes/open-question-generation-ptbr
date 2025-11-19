import os

import requests
import json

from dotenv import load_dotenv

load_dotenv()
key =  os.getenv('OPENROUTER_API_KEY')
response = requests.get(
  url="https://openrouter.ai/api/v1/auth/key",
  headers={
    "Authorization": f"Bearer {key}",
  }
)
print(json.dumps(response.json(), indent=2))