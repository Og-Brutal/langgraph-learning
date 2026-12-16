import streamlit as st
from chatbot_backend import chatbot, llm, retrieve_all_threads, save_title, load_titles
from langchain_core.messages import HumanMessage, AIMessage, ToolMessage  
from langchain_core.output_parsers import StrOutputParser
import uuid

parser=StrOutputParser()


# ***************************** Utility Functions *****************************

def generate_thread_id():
    return str(uuid.uuid4())

def reset_chat():
    thread_id = generate_thread_id()
    st.session_state['thread_id'] = thread_id
    add_thread(thread_id)
    st.session_state['message_history'] = []

def load_chat_history(thread_id):
    st.session_state['thread_id'] = thread_id
    config = {"configurable": {"thread_id": thread_id}}
    messages = chatbot.get_state(config).values.get("messages", [])

    st.session_state['message_history'] = [
        {"role": "user" if m.type == "human" else "assistant", "content": m.text}
        for m in messages
        if m.type in ("human", "ai") and m.text      # NEW
    ]

def generate_title(first_message):
    prompt = (
        "Give a short 3-5 word title for a chat that starts with this message. "
        f"Reply with the title only.\n\nMessage: {first_message}"
    )
    return llm.invoke(prompt).text.strip()

def add_thread(thread_id):
    if thread_id not in st.session_state["chat_threads"]:
        st.session_state["chat_threads"].append(thread_id)

# ***************************** Session Setup *****************************
if 'message_history' not in st.session_state:
    st.session_state['message_history'] = []

if 'thread_id' not in st.session_state:
    st.session_state['thread_id'] = generate_thread_id()

if "chat_threads" not in st.session_state:
    st.session_state["chat_threads"] = retrieve_all_threads()

if "thread_titles" not in st.session_state:
    titles = load_titles()

    # older chats that have no saved title yet
    for tid in st.session_state["chat_threads"]:
        if tid not in titles:
            config = {"configurable": {"thread_id": tid}}
            messages = chatbot.get_state(config).values.get("messages", [])
            if messages:
                titles[tid] = generate_title(messages[0].text)
                save_title(tid, titles[tid])

    st.session_state["thread_titles"] = titles
# ******************************* SideBar Setup *******************************

st.sidebar.title("LangGraph Chatbot")
if st.sidebar.button("New Chat"):
    reset_chat()
st.sidebar.header("Conversation History")
add_thread(st.session_state['thread_id'])
for thread_id in st.session_state["chat_threads"][::-1]:
    title = st.session_state["thread_titles"].get(thread_id, "New Chat")
    st.sidebar.button(title, key=thread_id, on_click=load_chat_history, args=(thread_id,))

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


    CONFIG = {
    "configurable": {"thread_id": st.session_state["thread_id"]},
    "metadata": {
        "thread_id": st.session_state["thread_id"],
    },
    "run_name": "chat_turn",
    }

    
    with st.chat_message("assistant"):
        status_box = {"box": None}                                          # NEW

        def ai_only_stream():
            for message_chunk, metadata in chatbot.stream(
                {"messages": [HumanMessage(content=user_input)]},
                config=CONFIG,
                stream_mode="messages"
            ):
                if isinstance(message_chunk, AIMessage):
                    # NEW: LLM ne tool call kiya to status dikhao
                    calls = getattr(message_chunk, "tool_call_chunks", None) or message_chunk.tool_calls
                    for tc in calls:
                        if tc.get("name"):
                            label = f"🔧 Using `{tc['name']}`..."
                            if status_box["box"] is None:
                                status_box["box"] = st.status(label)
                            else:
                                status_box["box"].update(label=label, state="running")

                    # yield only assistant tokens
                    yield message_chunk.text

                elif isinstance(message_chunk, ToolMessage) and status_box["box"]:   # NEW
                    status_box["box"].write(f"✅ `{message_chunk.name}` finished")

        ai_message = st.write_stream(ai_only_stream())

        if status_box["box"]:                                               # NEW
            status_box["box"].update(label="✅ Tools finished", state="complete")

    st.session_state['message_history'].append({'role': 'assistant', 'content': ai_message})

    current = st.session_state['thread_id']
    if current not in st.session_state["thread_titles"]:
        title = generate_title(user_input)
        st.session_state["thread_titles"][current] = title
        save_title(current, title)   # without this, the title is lost on reload
        st.rerun()

    # Jab hum LangGraph mein chatbot.stream() call karte hain aur stream_mode="messages" specify karte hain, toh LangGraph graph ki streaming execution start karta hai aur message streaming mechanism configure karta hai. Is mechanism ke under LangGraph ek internal callback handler, jaise StreamMessagesHandler, register karta hai. Saath hi streaming aur callback configuration graph execution ke through RunnableConfig ki madad se us LLM invocation tak propagate hoti hai jo graph ke kisi node ke andar execute ho rahi hoti hai. Jab LangChain ka supported model integration provider se response receive karta hai, toh woh generated message chunks ke liye callback events trigger karta hai. Registered StreamMessagesHandler in events ko listen karta hai aur generated chunks ko capture karta hai. LangGraph execution context se relevant metadata, jaise langgraph_node aur langgraph_step, bhi associate karta hai. Phir LangGraph message chunk aur metadata ko apne streaming mechanism ke through outer iterator tak emit karta hai. Is tarah hum llm.invoke() use karne ke bawajood, supported model integrations ke saath, chatbot.stream() ke outer for loop mein LLM ke individual message chunks receive kar sakte hain.




    # ================= stream_mode="messages" =================
# Ye mode sirf MESSAGES stream karta hai, state ke baqi variables nahi.
#
# Sirf AI ke message nahi aate, balke nodes se paida hone wale
# saare NAYE messages aate hain:
#   - LLM node se AIMessageChunk (token by token)
#   - ToolNode se ToolMessage (ek saath poora)
#   - Kisi bhi node se return hua naya message (chahe us mein LLM na ho)
#
# Jo messages pehle se state mein hain, wo dobara stream nahi hote.
# Input wala HumanMessage bhi aam tor par nazar nahi aata.
#
# UI mein sirf AI ka jawab dikhana ho to filter lagayein:
#   if isinstance(message_chunk, AIMessage):
#       yield message_chunk.text
# (AIMessageChunk, AIMessage ki hi subclass hai, is liye ye check chalta hai)
#
# Dusre modes:
#   "updates" -> har node ne jo return kiya, sirf wo
#   "values"  -> har step ke baad poori state
# ===========================================================