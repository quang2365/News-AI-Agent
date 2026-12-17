from news_ai_agent.retrieve import normalize_question_date, vector_search, generate_query_variants, get_current_date_info
from news_ai_agent.prompts import ANSWER_PROMPT
from news_ai_agent.config import get_settings
from langchain_core.output_parsers import StrOutputParser
from langchain_openai import ChatOpenAI

class AgentService:
    def __init__(self):
        self.settings = get_settings()
        self.llm = ChatOpenAI(base_url=self.settings.base_url, api_key = self.settings.open_api_key, model= self.settings.model_name)
    def invoke(self,query: str) -> dict:
        input_token: int
        query = normalize_question_date(query)
        queries = generate_query_variants(query)
        articles = vector_search(queries)    
        context = "\n\n".join(
            f"{idx + 1}. {doc.page_content}"
            for idx, doc in enumerate(articles)
        )
        prompt = ANSWER_PROMPT
        date_info = get_current_date_info()
        reponse = (prompt | self.llm | StrOutputParser()).invoke({"context": context, "question": query, **date_info})
        return {
            "response": reponse,
            "input_tokens": int(sum(len(query.split()) * 1.3 for query in queries)),
            "output_tokens": int(len(reponse.split()) * 1.3),
            "relevant_articles": [
                {
                    "article_id": doc.metadata.get("article_id"),
                    "title": doc.metadata.get("title"),
                    "url": doc.metadata.get("url"),
                    "score": doc.metadata.get("rerank_score"),
                }
                for doc in articles
            ],
        }

