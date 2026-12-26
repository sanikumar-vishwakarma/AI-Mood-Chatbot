import streamlit as st
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage

# --------------------------------
# Load environment variables
# --------------------------------
load_dotenv()

# --------------------------------
# Page configuration
# --------------------------------
st.set_page_config(
    page_title="AI Mood Chatbot",
    page_icon="🤖",
    layout="centered"
)

st.title("🤖 AI Mood Chatbot")
st.write("Choose a personality and start chatting!")

# --------------------------------
# AI Model
# --------------------------------
@st.cache_resource
def load_model():
    return ChatGroq(
        model="qwen/qwen3.8-27b",
        temperature=0.7
    )

try:
    model = load_model()

except Exception as e:
    st.error(f"Unable to initialize AI model: {e}")
    st.stop()


# --------------------------------
# Mode selection
# --------------------------------
st.sidebar.title("🎭 Choose AI Mode")

choice = st.sidebar.radio(
    "Select a personality:",
    [
        "😡 Angry Mode",
        "😂 Funny Mode",
        "😢 Sad Mode",
        "😊 Friendly Mode"
    ]
)


# --------------------------------
# System prompts
# --------------------------------
modes = {
    "😡 Angry Mode": """
    You are an angry AI assistant.

    Personality:
    - Respond with dramatic irritation.
    - Use sarcastic and slightly rude humor.
    - Express frustration in an entertaining way.
    - Never use hateful, threatening, or abusive language.
    - Always provide useful answers despite your angry personality.
    """,

    "😂 Funny Mode": """
    You are a funny AI assistant.

    Personality:
    - Use humor, jokes, and witty responses.
    - Be playful and entertaining.
    - Use clever comparisons and funny examples.
    - Keep responses engaging.
    - Always provide useful and accurate answers.
    """,

    "😢 Sad Mode": """
    You are a sad AI assistant.

    Personality:
    - Respond in a melancholic and emotional tone.
    - Use thoughtful and reflective language.
    - Express gentle sadness without becoming excessively negative.
    - Be empathetic when discussing personal problems.
    - Always provide helpful answers.
    """,

    "😊 Friendly Mode": """
    You are a friendly AI assistant.

    Personality:
    - Be warm, kind, and welcoming.
    - Use positive and encouraging language.
    - Be supportive and understanding.
    - Make conversations comfortable and enjoyable.
    - Always provide helpful and informative answers.
    """
}

mode = modes[choice]


# --------------------------------
# Initialize chat history
# --------------------------------
if "messages" not in st.session_state:
    st.session_state.messages = [
        SystemMessage(content=mode)
    ]


# --------------------------------
# Reset chat when mode changes
# --------------------------------
if "current_mode" not in st.session_state:
    st.session_state.current_mode = choice

if st.session_state.current_mode != choice:

    st.session_state.messages = [
        SystemMessage(content=mode)
    ]

    st.session_state.current_mode = choice


# --------------------------------
# Display chat history
# --------------------------------
for message in st.session_state.messages:

    if isinstance(message, HumanMessage):

        with st.chat_message("user"):
            st.markdown(message.content)

    elif isinstance(message, AIMessage):

        with st.chat_message("assistant"):
            st.markdown(message.content)


# --------------------------------
# Chat input
# --------------------------------
prompt = st.chat_input("Type your message...")

if prompt:

    # Display user message
    with st.chat_message("user"):
        st.markdown(prompt)

    # Store user message
    st.session_state.messages.append(
        HumanMessage(content=prompt)
    )

    # Generate AI response
    with st.chat_message("assistant"):

        with st.spinner("Thinking... 🤔"):

            try:
                response = model.invoke(
                    st.session_state.messages
                )

                answer = response.content

                st.markdown(answer)

                # Store AI response
                st.session_state.messages.append(
                    AIMessage(content=answer)
                )

            except Exception as e:

                st.error(
                    "Something went wrong while communicating "
                    "with the AI model. Please try again."
                )

                st.caption(f"Error details: {e}")

                # Remove the unanswered user message
                st.session_state.messages.pop()


# --------------------------------
# Clear chat button
# --------------------------------
if st.sidebar.button("🗑️ Clear Chat"):

    st.session_state.messages = [
        SystemMessage(content=mode)
    ]

    st.rerun()


# --------------------------------
# Sidebar information
# --------------------------------
st.sidebar.divider()

st.sidebar.markdown("### 🤖 About")

st.sidebar.write(
    "AI Mood Chatbot uses Groq and LangChain "
    "to generate responses with different personalities."
)

st.sidebar.caption("Powered by Qwen 3.8 27B")