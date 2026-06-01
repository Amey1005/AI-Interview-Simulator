from dotenv import load_dotenv
import gradio as gr
import os
from openai import OpenAI

# ==========================
# LOAD ENVIRONMENT VARIABLES
# ==========================

load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

# ==========================
# CLIENTS
# ==========================

gemini = OpenAI(
    api_key=GEMINI_API_KEY,
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/"
)

groq = OpenAI(
    api_key=GROQ_API_KEY,
    base_url="https://api.groq.com/openai/v1"
)

# ==========================
# GLOBAL VARIABLES
# ==========================

interview_messages = []

selected_client = None
selected_model = None
interview_transcript = ""
system_message = ""

# ==========================
# START INTERVIEW
# ==========================

def start_interview(role, difficulty, model):

    global interview_messages
    global selected_client
    global selected_model
    global system_message
    global interview_transcript

    # Reset interview history
    interview_messages = []

    system_message = f"""
    You are a professional technical interviewer.

    Interview Role: {role}
    Difficulty: {difficulty}

    Rules:
    - Ask exactly 5 interview questions.
    - Ask only one question at a time.
    - After each answer:
        * Give brief feedback
        * Give a score out of 10
        * Ask the next question
    - After Question 5:
        * Give a final evaluation
        * Give an overall score out of 50
        * Mention strengths and weaknesses
    """

    if model == "Gemini":
        selected_client = gemini
        selected_model = "gemini-2.5-flash"

    elif model == "Groq":
        selected_client = groq
        selected_model = "llama-3.1-8b-instant"

    else:
        raise ValueError("Invalid model selected")

    messages = [
        {
            "role": "system",
            "content": system_message
        },
        {
            "role": "user",
            "content": "Start the interview. Ask Question 1."
        }
    ]

    response = selected_client.chat.completions.create(
        model=selected_model,
        messages=messages
    )

    question = response.choices[0].message.content

    interview_transcript = f"Interviewer:\n{question}\n"

    interview_messages.append(
        {
            "role": "assistant",
            "content": question
        }
    )

    return interview_transcript
# ==========================
# SUBMIT ANSWER
# ==========================

def submit_answer(answer):

    global interview_messages
    global selected_client
    global selected_model
    global system_message
    global interview_transcript

    interview_messages.append(
        {
            "role": "user",
            "content": answer
        }
    )

    messages = [
        {
            "role": "system",
            "content": system_message
        }
    ]

    messages.extend(interview_messages)

    response = selected_client.chat.completions.create(
        model=selected_model,
        messages=messages
    )

    reply = response.choices[0].message.content

    interview_transcript += f"\nYou:\n{answer}\n"
    interview_transcript += f"\nInterviewer:\n{reply}\n"

    interview_messages.append(
        {
            "role": "assistant",
            "content": reply
        }
    )

    return interview_transcript


# ==========================
# TESTING
# ==========================

def start_button(role, difficulty, model):
    return start_interview(role, difficulty, model)


def answer_button(answer):
    return submit_answer(answer)


with gr.Blocks() as demo:

    gr.Markdown("# AI Interview Simulator")

    role_dropdown = gr.Dropdown(
        choices=[
            "AI Engineer",
            "Software Engineer",
            "Data Scientist"
        ],
        label="Role",
        value="AI Engineer"
    )

    difficulty_dropdown = gr.Dropdown(
        choices=[
            "Easy",
            "Medium",
            "Hard"
        ],
        label="Difficulty",
        value="Easy"
    )

    model_dropdown = gr.Dropdown(
        choices=[
            "Gemini",
            "Groq"
        ],
        label="Model",
        value="Gemini"
    )

    start_btn = gr.Button("Start Interview")

    interview_output = gr.Textbox(
        label="Interview",
        lines=15
    )

    answer_input = gr.Textbox(
        label="Your Answer"
    )

    submit_btn = gr.Button("Submit Answer")

    start_btn.click(
        fn=start_button,
        inputs=[
            role_dropdown,
            difficulty_dropdown,
            model_dropdown
        ],
        outputs=interview_output
    )

    submit_btn.click(
        fn=answer_button,
        inputs=answer_input,
        outputs=interview_output
    )

demo.launch(share=True)