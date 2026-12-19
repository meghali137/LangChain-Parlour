from langchain_groq import ChatGroq
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

prompt = PromptTemplate(
    template = 'Generate 5 new current affairs on the topic {topic}',
    input_variables = ['topic']
)
model = ChatGroq(model="openai/gpt-oss-20b")

parser = StrOutputParser()

chain = prompt | model | parser

result = chain.invoke({'topic' : 'Indian Economy'})
print(result)

print(chain.get_graph().print_ascii())