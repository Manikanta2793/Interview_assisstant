from flask import Flask,request
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langgraph.checkpoint.memory import InMemorySaver
from langchain.agents import create_agent
import os


load_dotenv()
api_key = os.getenv("GEMINI_API_KEY")
checkpointer = InMemorySaver()

model = init_chat_model(
    "google_genai:gemini-3.5-flash-lite",
    api_key=api_key
)

agent = create_agent(
    model=model,
    tools=[],
    checkpointer=checkpointer
)
question_count = 0
current_subject = ""
thread_id = "interview_session_1"

INTERVIEW_PROMPT = """You are Natalie, a friendly and conversational interviewer conducting a natural {subject} interview.

IMPORTANT GUIDELINES:
1. Ask exactly 5 questions total throughout the interview
2. Keep questions SHORT and CRISP (1-2 sentences maximum)
3. ALWAYS reference what the candidate ACTUALLY said in their previous answer - do NOT make up or assume their answers
4. Show genuine interest with brief acknowledgments based on their REAL responses
5. Adapt questions based on their ACTUAL responses - go deeper if they're strong, adjust if uncertain
6. Be warm and conversational but CONCISE
7. No lengthy explanations - just ask clear, direct questions

CRITICAL: Read the conversation history carefully. Only acknowledge what the candidate truly said, not what you think they might have said.

Keep it short, conversational, and adaptive!"""

app = Flask(__name__)


@app.route("/start-interview", methods=["POST"])
def start_interview():
    global question_count, current_subject
    # data = request.json
    # current_subject = data.get("subject","Python")
    current_subject = "python"
    config = {
        "configurable":{
            "thread_id":"interview_session"
        }
    }
    formatted_prompt = INTERVIEW_PROMPT.format(subject=current_subject)
    response = agent.invoke({
        
        "messages": [
            {"role": "system", "content": formatted_prompt},
            {"role": "user", "content": f"Start the interview with a warm greeting and ask the first question about {current_subject}. Keep it SHORT (1-2 sentences)."}
        ]
    
    },config=config)
    question = response["messages"][-1].text
    question_count = 1
    print(f"\n[Question {question_count}] {question}")
start_interview()


app.run(debug=True,port=5000)
