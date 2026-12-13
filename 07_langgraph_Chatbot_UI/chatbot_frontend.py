import streamlit as st
from chatbot_backend import chatbot
from langchain_core.messages import HumanMessage
from langchain_core.output_parsers import StrOutputParser
# st.session_state -> dict -> 
CONFIG = {'configurable': {'thread_id': 'thread-1'}}

parser=StrOutputParser()
if 'message_history' not in st.session_state:
    st.session_state['message_history'] = []

# loading the conversation history
for message in st.session_state['message_history']:
    with st.chat_message(message['role']):
        st.text(message['content'])

#{'role': 'user', 'content': 'Hi'}
#{'role': 'assistant', 'content': 'Hi=ello'}

user_input = st.chat_input('Type here')

if user_input:

    # first add the message to message_history
    st.session_state['message_history'].append({'role': 'user', 'content': user_input})
    with st.chat_message('user'):
        st.text(user_input)

    with st.chat_message('assistant'):
        ai_message = st.write_stream(
            parser.invoke(message_chunk)
            for message_chunk, meta_data in chatbot.stream(
                {"messages": [HumanMessage(content=user_input)]},
                config=CONFIG,
                stream_mode="messages",
            )
            if message_chunk.text
        )

    st.session_state['message_history'].append({'role': 'assistant', 'content': ai_message})


    # Jab hum LangGraph mein chatbot.stream() call karte hain aur stream_mode="messages" specify karte hain, toh LangGraph graph ki streaming execution start karta hai aur message streaming mechanism configure karta hai. Is mechanism ke under LangGraph ek internal callback handler, jaise StreamMessagesHandler, register karta hai. Saath hi streaming aur callback configuration graph execution ke through RunnableConfig ki madad se us LLM invocation tak propagate hoti hai jo graph ke kisi node ke andar execute ho rahi hoti hai. Jab LangChain ka supported model integration provider se response receive karta hai, toh woh generated message chunks ke liye callback events trigger karta hai. Registered StreamMessagesHandler in events ko listen karta hai aur generated chunks ko capture karta hai. LangGraph execution context se relevant metadata, jaise langgraph_node aur langgraph_step, bhi associate karta hai. Phir LangGraph message chunk aur metadata ko apne streaming mechanism ke through outer iterator tak emit karta hai. Is tarah hum llm.invoke() use karne ke bawajood, supported model integrations ke saath, chatbot.stream() ke outer for loop mein LLM ke individual message chunks receive kar sakte hain.