import json
import os
from typing import Any

import requests


DEFAULT_BASE_URL = "http://127.0.0.1:8000"


def _coerce_string_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, list):
        return [str(item) for item in value if str(item).strip()]
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return []
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            return [text]
        if isinstance(parsed, list):
            return [str(item) for item in parsed if str(item).strip()]
        if parsed is None:
            return []
        return [str(parsed)]
    return [str(value)]


def _looks_like_realtime_query(query: str) -> bool:
    compact = str(query or "").strip()
    markers = ["今天", "今日", "现在", "最新", "刚刚", "公告", "通知", "临时", "实时", "天气", "交通", "新闻", "关闭", "停运"]
    return any(marker in compact for marker in markers)


def _looks_like_current_notice_result(title: str, content: str) -> bool:
    text = f"{title} {content}"
    positive_markers = ["公告", "通知", "今日", "今天", "最新", "临时", "开放", "暂停", "恢复", "天气", "交通", "运营"]
    negative_markers = ["攻略", "门票", "点评", "评论", "案例", "介绍", "百科", "预订", "旅游攻略"]
    has_positive = any(marker in text for marker in positive_markers)
    has_negative = any(marker in text for marker in negative_markers)
    return has_positive and not has_negative


class ScenicGuideClient:
    def __init__(self, base_url: str | None = None, timeout_s: float = 8.0):
        self.base_url = (base_url or os.getenv("SCENIC_GUIDE_BASE_URL") or DEFAULT_BASE_URL).rstrip("/")
        self.timeout_s = float(os.getenv("SCENIC_GUIDE_TIMEOUT_S") or timeout_s)

    def _url(self, path: str) -> str:
        return f"{self.base_url}{path}"

    def _request(
        self,
        method: str,
        path: str,
        *,
        params: dict | None = None,
        json_body: dict | None = None,
        timeout_s: float | None = None,
    ) -> Any:
        response = requests.request(
            method,
            self._url(path),
            params=params,
            json=json_body,
            timeout=timeout_s or self.timeout_s,
        )
        response.raise_for_status()
        return response.json()

    def rag_search(self, query: str, top_k: int = 5) -> dict:
        data = self._request("GET", "/api/tools/rag/search", params={"query": query, "top_k": top_k})
        results = data.get("results") or []
        facts = []
        for item in results:
            title = str(item.get("title") or "").strip()
            content = str(item.get("content") or "").strip()
            snippet = content.replace("\r", "\n").strip()
            if len(snippet) > 180:
                snippet = snippet[:180].rstrip() + "..."
            if title and snippet:
                facts.append(f"{title}：{snippet}")
            elif snippet:
                facts.append(snippet)
        return {
            "query": data.get("query") or query,
            "top_k": data.get("top_k") or top_k,
            "results": results,
            "facts": facts,
            "index_status": None,
        }

    def record_feedback(
        self,
        *,
        feedback_type: str,
        priority: str,
        scenic_spot: str | None,
        description: str,
        keywords: list[str] | None,
        contact_info: str | None = None,
    ) -> dict:
        payload = {
            "type": feedback_type,
            "priority": priority,
            "scenic_spot": scenic_spot,
            "description": description,
            "keywords": keywords or [],
            "contact_info": contact_info,
        }
        return self._request("POST", "/api/tools/feedback", json_body=payload)

    def report_emergency(
        self,
        *,
        event_type: str,
        severity: str,
        location: str,
        description: str,
        affected_areas: list[str] | None = None,
        reporter_info: str | None = None,
    ) -> dict:
        payload = {
            "type": event_type,
            "severity": severity,
            "location": location,
            "description": description,
            "affected_areas": affected_areas or [],
            "reporter_info": reporter_info,
        }
        return self._request("POST", "/api/tools/emergency/events", json_body=payload)

    def web_search(
        self,
        query: str,
        *,
        max_results: int = 5,
        search_depth: str = "basic",
        topic: str = "general",
        include_answer: bool = False,
    ) -> dict:
        payload = {
            "query": query,
            "max_results": max_results,
            "search_depth": search_depth,
            "topic": topic,
            "include_answer": include_answer,
        }
        web_timeout_s = float(os.getenv("SCENIC_GUIDE_WEB_SEARCH_TIMEOUT_S") or max(self.timeout_s, 20.0))
        return self._request("POST", "/api/tools/web_search/search", json_body=payload, timeout_s=web_timeout_s)


def map_kind_to_rag_query(kind: str | None, query: str | None) -> str:
    kind_name = str(kind or "other").strip()
    query_text = str(query or "").strip()
    if not query_text:
        return kind_name
    prompts = {
        "hours": "请检索景区营业时间、开放时间、闭园时间相关信息：",
        "route": "请检索景区路线、怎么走、到达方式相关信息：",
        "facility": "请检索景区设施、厕所、休息区、医务室、空调、服务点相关信息：",
        "food": "请检索景区餐饮、卖水、饮品、小吃、餐厅相关信息：",
        "map": "请检索景区地图、导览、方位相关信息：",
        "ticket": "请检索景区门票、票价、购票、优惠政策相关信息：",
        "package": "请检索景区套餐票、套票、联票、组合票相关信息：",
        "recommendation": "请检索景区推荐路线、推荐玩法、游览建议相关信息：",
        "other": "请检索景区相关信息：",
    }
    return f"{prompts.get(kind_name, prompts['other'])}{query_text}"


def normalize_rag_result(kind: str | None, query: str | None, result: dict) -> dict:
    rows = result.get("results") or []
    facts = result.get("facts") or []
    if rows:
        uncertainty = None
    else:
        uncertainty = "知识库里暂时没有检索到足够明确的对应信息"
    return {
        "kind": kind or "other",
        "facts": facts or ["知识库里暂时没有检索到足够明确的对应信息"],
        "uncertainty": uncertainty,
        "query": result.get("query") or query or "",
        "sources": [
            {
                "id": item.get("id"),
                "title": item.get("title"),
                "category": item.get("category"),
                "score": item.get("score"),
                "source_type": item.get("source_type"),
            }
            for item in rows
        ],
    }


def map_feedback_payload(
    category: str | None,
    summary: str | None,
    severity: str | None,
    keywords: list[str] | None,
) -> dict:
    compact = f"{category or ''} {summary or ''}"
    lowered = str(severity or "normal").strip().lower()

    feedback_type = "suggestion"
    if any(token in compact for token in ["投诉", "不好", "太少", "太脏", "排队", "问题", "不够", "垃圾桶"]):
        feedback_type = "complaint"
    elif any(token in compact for token in ["表扬", "感谢", "不错", "很好"]):
        feedback_type = "praise"
    elif any(token in compact for token in ["求助", "帮忙", "协助"]):
        feedback_type = "help"

    priority = {
        "high": "P2",
        "normal": "P3",
        "low": "P4",
    }.get(lowered, "P3")

    return {
        "feedback_type": feedback_type,
        "priority": priority,
        "scenic_spot": None,
        "description": str(summary or "").strip(),
        "keywords": _coerce_string_list(keywords),
        "contact_info": None,
    }


def normalize_feedback_result(result: dict) -> dict:
    return {
        "ticket_id": result.get("id"),
        "feedback_type": result.get("type"),
        "priority": result.get("priority"),
        "status": result.get("status"),
        "keywords": _coerce_string_list(result.get("keywords")),
    }


def map_emergency_payload(reason: str | None, location_hint: str | None, urgency: str | None) -> dict:
    text = f"{reason or ''} {location_hint or ''}"
    event_type = "other"
    if any(token in text for token in ["受伤", "摔倒", "晕倒", "流血", "医疗"]):
        event_type = "medical"
    elif any(token in text for token in ["拥挤", "踩踏", "人太多"]):
        event_type = "crowd"
    elif any(token in text for token in ["火", "着火", "冒烟"]):
        event_type = "fire"
    elif any(token in text for token in ["设备", "故障"]):
        event_type = "equipment"
    elif any(token in text for token in ["天气", "暴雨", "雷", "台风"]):
        event_type = "weather"

    severity = "critical" if str(urgency or "").strip().lower() == "urgent" else "high"
    return {
        "event_type": event_type,
        "severity": severity,
        "location": str(location_hint or "位置待确认").strip() or "位置待确认",
        "description": str(reason or "").strip(),
        "affected_areas": [],
        "reporter_info": None,
    }


def normalize_emergency_result(result: dict) -> dict:
    return {
        "request_id": result.get("id"),
        "event_type": result.get("type"),
        "severity": result.get("severity"),
        "location_hint": result.get("location"),
        "status": result.get("status"),
    }


def normalize_web_search_result(query: str | None, result: dict) -> dict:
    rows = result.get("results") or []
    facts = []
    strong_notice_hits = 0
    for item in rows:
        title = str(item.get("title") or "").strip()
        content = str(item.get("content") or "").strip()
        if _looks_like_current_notice_result(title, content):
            strong_notice_hits += 1
        snippet = content.replace("\r", "\n").strip()
        if len(snippet) > 180:
            snippet = snippet[:180].rstrip() + "..."
        if title and snippet:
            facts.append(f"{title}：{snippet}")
        elif title:
            facts.append(title)
        elif snippet:
            facts.append(snippet)

    realtime_query = _looks_like_realtime_query(query or result.get("query") or "")
    if rows or result.get("answer"):
        uncertainty = None
    else:
        uncertainty = "联网搜索暂时没有返回足够明确的结果"

    reliability = "general_reference"
    if realtime_query:
        if strong_notice_hits > 0:
            reliability = "realtime_notice_like"
        elif rows:
            reliability = "realtime_but_weak"
        else:
            reliability = "realtime_no_clear_result"

    return {
        "query": result.get("query") or query or "",
        "answer": result.get("answer"),
        "facts": facts,
        "uncertainty": uncertainty,
        "reliability": reliability,
        "sources": [
            {
                "title": item.get("title"),
                "url": item.get("url"),
                "score": item.get("score"),
            }
            for item in rows
        ],
    }
