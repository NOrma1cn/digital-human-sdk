from .tool_backend_contract import ToolBackend
from .scenic_guide_client import (
    ScenicGuideClient,
    map_emergency_payload,
    map_feedback_payload,
    map_kind_to_rag_query,
    normalize_emergency_result,
    normalize_feedback_result,
    normalize_rag_result,
    normalize_web_search_result,
)


class ScenicGuideToolBackend(ToolBackend):
    def __init__(self, client: ScenicGuideClient | None = None):
        self.client = client or ScenicGuideClient()

    def query_scenic_info(self, kind, query):
        rag_query = map_kind_to_rag_query(kind, query)
        result = self.client.rag_search(rag_query, top_k=5)
        return normalize_rag_result(kind, query, result)

    def record_feedback(self, category, summary, severity, keywords):
        payload = map_feedback_payload(category, summary, severity, keywords)
        result = self.client.record_feedback(**payload)
        return normalize_feedback_result(result)

    def request_staff_support(self, reason, location_hint, urgency):
        payload = map_emergency_payload(reason, location_hint, urgency)
        result = self.client.report_emergency(**payload)
        return normalize_emergency_result(result)

    def web_search(self, query, max_results=5, search_depth="basic", topic="general", include_answer=False):
        result = self.client.web_search(
            query,
            max_results=max_results,
            search_depth=search_depth,
            topic=topic,
            include_answer=include_answer,
        )
        return normalize_web_search_result(query, result)


DEFAULT_TOOL_BACKEND = ScenicGuideToolBackend()
