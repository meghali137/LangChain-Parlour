from typing import TypedDict
from dotenv import load_dotenv
from langchain_groq import ChatGroq

load_dotenv()

model = ChatGroq(model="openai/gpt-oss-20b")

# schema
class Review(TypedDict):
    summary: str
    sentiment: str

structured_model = model.with_structured_output(Review)
result = structured_model.invoke(
    """the movie was a thrilling experience with unexpected twists and turns. The acting was superb, and the cinematography was breathtaking. I would highly recommend it to anyone who enjoys suspenseful films."""
)
print(result)
print(result["summary"])
print(result["sentiment"])