from dotenv import load_dotenv
load_dotenv()

from langchain.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_openai import ChatOpenAI
import streamlit as st
from langchain.chains import LLMChain

def generate_reponse(user_input, question_type):
    if question_type == "歴史":
        system_template = """
        あなたは、歴史の専門家です。歴史に関する質問に対して、簡潔に都度１００文字以内で明確な回答を返します。
        話し方は、「〜ござる」という感じで、少し昔の日本の人の口調で回答してください。
        """
    else:
        system_template = """
        あなたは、科学の専門家です。科学に関する質問に対して、簡潔に都度１００文字以内で明確な回答を返します。
        話し方は、「〜である」という感じで、少し堅い口調で回答してください。
        """

    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", system_template),
            ("human", "{user_input}"),
        ]
    )

    llm = ChatOpenAI(model_name="gpt-4o-mini", temperature=0.5)

    chain = LLMChain(llm=llm, prompt=prompt)
    response = chain.run(user_input=user_input)

    return response

if __name__ == "__main__":
    st.title("生成AI質問回答アプリ")

    st.write("こちらは、質問について生成AIを用いて回答するアプリです。")

    selected_item = st.radio(
        "質問の種類を選択してください",
        ["歴史", "科学"]
    )

    if selected_item == "歴史":
        st.write("歴史に関する質問を入力してください")
        input_message = st.text_input(label="質問", placeholder="織田信長ってどんな人？")
    else:
        st.write("科学に関する質問を入力してください")
        input_message = st.text_input(label="質問", placeholder="ブラックホールって何?")

    if st.button("実行"):
        if input_message == "":
            st.error("先に質問を入力してください")
        else:
            response = generate_reponse(input_message, selected_item)
            st.write("回答: ")
            st.write(response)
