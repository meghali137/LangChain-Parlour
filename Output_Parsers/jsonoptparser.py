from langchain_groq import ChatGroq
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import JsonOutputParser
load_dotenv()

model = ChatGroq(model="openai/gpt-oss-20b")

parser = JsonOutputParser()

template = PromptTemplate(
    template = 'Give me the name, age and education qualification of the  founder of OpenAI {format_instruction}',
    input_variables = [],
    partial_variables = {'format_instruction' : parser.get_format_instructions()}
)
# prompt = template.format()
# print(prompt)
# result = model.invoke(prompt)
# final_result = parser.parse(result.content)
# print(final_result)
# print(type(final_result))
# print(final_result['name'])

chain = template | model | parser
result = chain.invoke({})
print(result)