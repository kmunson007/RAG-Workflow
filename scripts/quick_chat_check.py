# scripts/quick_chat_check.py
from config.settings import settings
from langchain_google_vertexai import ChatVertexAI

def main():
    print("Model:", settings.chat_model)
    llm = ChatVertexAI(
        model_name=settings.chat_model,
        project=settings.project_id,
        location=settings.location,
    )
    resp = llm.invoke("Say 'ready' if you can see this.")
    print(resp)

if __name__ == "__main__":
    main()

