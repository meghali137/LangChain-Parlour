from langchain_groq import ChatGroq
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import JsonOutputParser
from langchain_core.output_parsers import PydanticOutputParser
from pydantic import BaseModel, Field
load_dotenv()

model = ChatGroq(model="openai/gpt-oss-20b")

class FactsSchema(BaseModel):
    fact1: str = Field(description="Fact 1 about the founder")
    fact2: str = Field(description="Fact 2 about the founder")
    fact3: str = Field(description="Fact 3 about the founder")

parser = PydanticOutputParser(pydantic_object=FactsSchema)

template = PromptTemplate(
    template = 'Give me 3 facts about the founder of {topic} \n {format_instruction}',
    input_variables = ['topic'],
    partial_variables = {'format_instruction' : parser.get_format_instructions()}
)

# prompt = template.format(topic='OpenAI')
# result = model.invoke(prompt)
# final_result = parser.parse(result.content)
# print(final_result)

chain = template | model | parser
result = chain.invoke({'topic' : 'OpenAI'})
print(result)