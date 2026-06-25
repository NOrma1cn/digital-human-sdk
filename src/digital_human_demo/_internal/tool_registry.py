from .tool_backend import DEFAULT_TOOL_BACKEND


TOOL_BACKEND = DEFAULT_TOOL_BACKEND


def _run_query_scenic_info(arguments):
    return TOOL_BACKEND.query_scenic_info(arguments.get("kind"), arguments.get("query"))


def _run_record_feedback(arguments):
    return TOOL_BACKEND.record_feedback(
        arguments.get("category", "other"),
        arguments.get("summary", ""),
        arguments.get("severity", "normal"),
        arguments.get("keywords", []),
    )


def _run_request_staff_support(arguments):
    return TOOL_BACKEND.request_staff_support(
        arguments.get("reason", ""),
        arguments.get("location_hint", ""),
        arguments.get("urgency", "urgent"),
    )


def _run_web_search(arguments):
    return TOOL_BACKEND.web_search(
        arguments.get("query", ""),
        max_results=arguments.get("max_results", 5),
        search_depth=arguments.get("search_depth", "basic"),
        topic=arguments.get("topic", "general"),
        include_answer=arguments.get("include_answer", False),
    )


TOOL_REGISTRY = {
    "query_scenic_info": {
        "schema": {
            "type": "function",
            "function": {
                "name": "query_scenic_info",
                "description": "Query scenic area facts such as routes, facilities, hours, food, tickets, packages, or map availability.",
                "parameters": {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "kind": {
                            "type": "string",
                            "enum": ["hours", "route", "facility", "food", "map", "ticket", "package", "recommendation", "other"],
                        },
                        "query": {"type": "string"},
                    },
                    "required": ["kind", "query"],
                },
            },
        },
        "runner": _run_query_scenic_info,
    },
    "record_feedback": {
        "schema": {
            "type": "function",
            "function": {
                "name": "record_feedback",
                "description": "Record a visitor complaint, report, or suggestion.",
                "parameters": {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "category": {"type": "string"},
                        "summary": {"type": "string"},
                        "severity": {"type": "string", "enum": ["low", "normal", "high"]},
                        "keywords": {
                            "type": "array",
                            "items": {"type": "string"},
                            "minItems": 1,
                        },
                    },
                    "required": ["category", "summary", "severity", "keywords"],
                },
            },
        },
        "runner": _run_record_feedback,
    },
    "request_staff_support": {
        "schema": {
            "type": "function",
            "function": {
                "name": "request_staff_support",
                "description": "Request staff support for safety, medical, or lost-person issues.",
                "parameters": {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "reason": {"type": "string"},
                        "location_hint": {"type": "string"},
                        "urgency": {"type": "string", "enum": ["normal", "urgent"]},
                    },
                    "required": ["reason", "location_hint", "urgency"],
                },
            },
        },
        "runner": _run_request_staff_support,
    },
    "web_search": {
        "schema": {
            "type": "function",
            "function": {
                "name": "web_search",
                "description": "Search the web for real-time information such as scenic announcements, weather, traffic, or current news.",
                "parameters": {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "query": {"type": "string"},
                        "max_results": {"type": "integer"},
                        "search_depth": {"type": "string", "enum": ["basic", "advanced"]},
                        "topic": {"type": "string", "enum": ["general", "news"]},
                        "include_answer": {"type": "boolean"},
                    },
                    "required": ["query"],
                },
            },
        },
        "runner": _run_web_search,
    },
}


def get_backend_tools():
    return [item["schema"] for item in TOOL_REGISTRY.values()]


def run_registered_tool(name, arguments):
    entry = TOOL_REGISTRY.get(name)
    if not entry:
        return {"error": f"unknown tool: {name}"}
    return entry["runner"](arguments or {})
