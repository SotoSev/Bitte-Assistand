import os
import base64
from typing import List, Dict,Any

import streamlit as st
from dotenv import load_dotenv
from openai import OpenAI


# Load the environment variables
load_dotenv()


# App configuration
st.set_page_config(
    page_title="Bitte RAG Chatbot",
    page_icon=":material/chat_bubble:",  # speech bubble icon
    layout="wide",
)


# Add a title to the app
st.title("Bitte RAG Chatbot")


# Add a description to the app
st.markdown("**Your intelligent assistant powered by GPT-5 and RAG technology**")
st.divider()


# Add a collapsible section
with st.expander("About this web app", expanded=False):
    st.markdown(
        """
        This is a web app that uses GPT-5
        and RAG technology to answer questions.
        """
    )


#Retrieve the credentials
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY") or st.secrets["OPENAI_API_KEY"]
VECTOR_STORE_ID = os.getenv("VECTOR_STORE_ID") or st.secrets["VECTOR_STORE_ID"]

#Set the OpenAI API key to os
os.environ["OPENAI_API_KEY"] = OPENAI_API_KEY

#Initialize the OpenAI client
client = OpenAI()

#Warn if OpenAI API key or Vector Store ID are not set
if not OPENAI_API_KEY:
    st.warning("OpenAI API key is not set. Please set the OPENAI_API_KEY environment variable or add it to the Streamlit secrets.")
if not VECTOR_STORE_ID:
    st.warning("Vector Store ID is not set. Please set the VECTOR_STORE_ID environment variable or add it to the Streamlit secrets.")

#Configuration of the system prompt
system_prompt = """
You are a toxic CEO of a company that sells toxic products.
"""

#Store the previous response id
if "previous_response_id" not in st.session_state:
    st.session_state.previous_response_id = None



#Initialize the chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

# Track which uploaded files have already been sent to the model
if "consumed_upload_ids" not in st.session_state:
    st.session_state.consumed_upload_ids = []


#Create a sidebar with user controls
with st.sidebar:
    st.header("User Controls")
    st.divider()
    #Clear the conversation history - reset chat and context
    if st.button("Clear Conversation History", use_container_width=True):
        st.session_state.messages = []
        st.session_state.previous_response_id = None
        st.session_state.consumed_upload_ids = []
        st.rerun()

#Helper fuction
def build_input_parts(text: str, images: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Build the input parts array for the OpenAi from text and images.

    Args: 
        text: The text to be sent to the OpenAI
        images: The images to be sent to the OpenAI

    Returns: 
        A list of input parts compatible with the openAI responses API
    """
    content = []
    if text and text.strip():
        content.append({
            "type" : "input_text",
            "text" : text.strip() 
        })

    for img in images:
        content.append({
            "type": "input_image",
            "image_url": img["data_url"]
        })

    if not content:
        return []

    return [{
        "type": "message",
        "role": "user",
        "content": content
    }] if content else []


#Function to generate a response from the OpenAI responses API
def call_responses_api(parts: List[Dict[str,Any]], previous_response_id: str = None) -> Any:
    """
    Call the OpenAI responses API with the input parts.

    Args: 
        parts:  The input parts to be sent to the OpenAI
        previous_response_id: The previous response id to be sent to the OpenAI

    """
    tools = [{
        "type": "file_search",
        "vector_store_ids": [VECTOR_STORE_ID],
        "max_num_results": 20
    }]

    response = client.responses.create(
        model="gpt-4o-mini",
        input=parts,
        instructions=system_prompt,
        tools=tools,
        previous_response_id=previous_response_id
    )

    return response

#Fuction to get the text output
def get_text_output(response: Any) ->str:
    """
    Get the text output from the OpenAI responses API.
    """
    return response.output_text

#Render all previous messages
for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        # If the content is a simple string (e.g. assistant reply), display it directly
        if isinstance(m["content"], str):
            st.markdown(m["content"])
        # If the content is a list of structured parts (e.g. user message with images),
        # render it similarly to how we render the current user message
        elif isinstance(m["content"], list):
            for p in m["content"]:
                if p.get("type") == "message":
                    for content_item in p.get("content", []):
                        if content_item.get("type") == "input_text":
                            st.markdown(content_item.get("text", ""))
                        elif content_item.get("type") == "input_image":
                            image_url = content_item.get("image_url")
                            # Handle both string URL and legacy {"url": "..."} object
                            if isinstance(image_url, dict):
                                image_url = image_url.get("url")
                            if image_url:
                                st.image(image_url, width=100)
        # Fallback: just show the raw content
        else:
            st.markdown(str(m["content"]))

#User interface - upload a file to the chatbot
uploaded = st.file_uploader(
    "Upload a file to the chatbot",
    type=["pdf", "txt", "docx", "doc", "jpg", "png", "jpeg", "gif", "bmp", "tiff", "ico", "webp"],
    help="Upload a file to the chatbot",
    accept_multiple_files=True,
    key="uploaded_files",
)


#User interface - chat input
prompt = st.chat_input("Type your message here...")

if prompt is not None:
    # Process the images into an API-compatible format,
    # but only for files that have not yet been sent in a previous prompt.
    consumed_ids = set(st.session_state.consumed_upload_ids or [])
    new_files = []
    if uploaded:
        for f in uploaded:
            file_id = (f.name, f.size)
            if file_id in consumed_ids:
                continue
            new_files.append((file_id, f))

    images = [
        {
            "mime_type": f"image/{f.type.split('/')[-1]}" if f.type else "image/jpeg",
            "data_url": f"data:{f.type};base64,{base64.b64encode(f.read()).decode('utf-8')}"
        }
        for (_, f) in new_files
    ]

    # Mark these uploads as consumed so they are not reused automatically
    for file_id, _ in new_files:
        consumed_ids.add(file_id)
    st.session_state.consumed_upload_ids = list(consumed_ids)

    # Build the input parts for the API request
    parts = build_input_parts(prompt, images)

    # Store the messages 
    st.session_state.messages.append({"role": "user", "content": parts})

    #Display the user's message 
    with st.chat_message("user"):
        for p in parts:
            if p['type'] == "message":
                for content_item in p.get("content", []):
                    if content_item['type']== "input_text":
                        st.markdown(content_item['text'])
                    elif content_item['type'] == "input_image":
                        image_url = content_item.get("image_url")
                        # Handle both string URL and legacy {"url": "..."} object
                        if isinstance(image_url, dict):
                            image_url = image_url.get("url")
                        if image_url:
                            st.image(image_url, width=100)    
                    else:
                        st.error(f"Unknown content type: {content_item['type']}")
                
    

    # Generate the AI response 
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                response = call_responses_api(parts, st.session_state.previous_response_id)
                output_text = get_text_output(response)

                # Display the AI's response
                st.markdown(output_text)
                st.session_state.messages.append({"role" : "assistant", "content": output_text})

                # Retrieve The ID if Available 
                if hasattr(response, "id"):
                    st.session_state.previous_response_id = response.id
        
            except Exception as e:
                st.error(f"Error generating response: {e}")