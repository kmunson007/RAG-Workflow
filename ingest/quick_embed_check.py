from config.settings import settings
from langchain_google_vertexai import VertexAIEmbeddings

emb = VertexAIEmbeddings(
    model_name=settings.embedding_model,         # "text-embedding-004"
    project=settings.project_id,                 # "expanded-goal-197423"
    location=settings.location,                  # "us-central1"
)

vec = emb.embed_query("hello vertex ai")
print("OK, embedding length:", len(vec))

