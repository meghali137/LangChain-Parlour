from typing import Annotated, TypedDict
from dotenv import load_dotenv
from langchain_groq import ChatGroq

load_dotenv()

model = ChatGroq(model="openai/gpt-oss-20b")

# schema
class Review(TypedDict):
    summary: Annotated[str, "A brief summary of the movie review"]
    sentiment: str

structured_model = model.with_structured_output(Review, method="json_schema")
result = structured_model.invoke(
    """the movie was not at all a thrilling experience which was unexpected. The acting was good, but the cinematography was so bad. I will not recommend it to anyone."""
)
print(result)
print(result["summary"])
print(result["sentiment"])