from typing import Annotated, TypedDict, Optional
from dotenv import load_dotenv
from langchain_groq import ChatGroq

load_dotenv()

model = ChatGroq(model="openai/gpt-oss-20b")

# schema
class Review(TypedDict):
    key_themes: Annotated[str, "The main themes or topics discussed in the review"]
    summary: Annotated[str, "A brief summary of the movie review"]
    sentiment: str
    pros: Annotated[Optional[str], "A list of positive aspects mentioned in the review, if any"]
    cons: Annotated[Optional[str], "A list of negative aspects mentioned in the review, if any"]

structured_model = model.with_structured_output(Review, method="json_schema")
result = structured_model.invoke(
    """I recently switched to the Sony WH-1000XM5 headphones, and honestly, the audio experience is phenomenal! The active noise cancellation completely blocks out background chatter and traffic, making it effortless to focus while working or traveling. The 30-hour battery life easily gets me through an entire week of commuting, and a quick 3-minute charge gives hours of playback.

The soundstage is rich and balanced, with deep bass that never overpowers the vocals. Multipoint connection is another handy feature, letting me seamlessly switch between my laptop and phone during calls without re-pairing.

However, the non-folding design makes the carrying case noticeably bulkier in a backpack compared to older models. Also, the touch controls on the earcup can be overly sensitive—accidentally brushing against them often pauses my music. At $400, they are definitely an investment.

Pros:
Industry-leading active noise cancellation
Rich, balanced sound quality with customizable EQ
Long 30-hour battery life with ultra-fast charging
Seamless multipoint Bluetooth connectivity

Cons:
Does not fold flat, resulting in a bulky carrying case
Touch controls are overly sensitive to accidental taps
Expensive price tag"""
)
print(result)
print(result["summary"])
print(result["sentiment"])