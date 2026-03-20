"""
Tree-based Code Retrieval Agent — building codes and standards only.

A ReAct-style agent with tools that operate on PageIndex-style trees stored
in the `code_docs.tree_json` column. This agent is wired identically to the
existing embedding-based code agent: it returns `code_agent_result`,
`retrieved_code_docs`, `code_citations`, and `retrieval_completed` in the
same formats expected by the DBRetrieval subgraph.
"""

import json
import os
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from langchain_core.documents import Document
from langchain_core.tools import tool
from langchain_core.messages import ToolMessage, AIMessage

from states.db_retrieval_state import DBRetrievalState
from config.llm_instances import make_llm, llm_router
from nodes.DBRetrieval.Codedb.tree_search.tree_retriever import (
    get_available_trees,
    load_tree_from_supabase,
    format_tree_for_agent,
    retrieve_from_tree,
    get_children_summaries,
    find_node_by_id,
    evaluate_text_relevance,
    extract_node_content,
)
from config.logging_config import log_query
from langgraph.config import get_stream_writer
from config.settings import AGENT_METHOD
from skills_prototype.indexes.manual_tree_index import redact_manual_text

MAX_TOOL_CALLS = 5
_search_call_count = 0

# Module-level context dict for passing code_filter and company_id from state
_ctx: Dict[str, Any] = {"code_filter": None, "company_id": None}
LOCAL_REPO_ROOT = Path(__file__).resolve().parents[1]
LOCAL_CHECKLIST_PATH = LOCAL_REPO_ROOT / "docs" / "review_checklist.json"
LOCAL_MANUAL_TREE_PATH = LOCAL_REPO_ROOT / "docs" / "training manual tree.json"
LOCAL_INDEX_MODE_ENV = "TREE_REACT_LOCAL_INDEX_MODE"


# =============================================================================
# HELPERS
# =============================================================================

def _rank_codes_by_description(query: str, codes: List[Dict[str, str]]) -> List[Dict[str, Any]]:
    """
    Use LLM to rank codes by how well their descriptions match the query.
    Returns codes sorted by relevance (most relevant first) with a 'relevance' field.
    
    Adapted from PageIndex 'Search by Description' pattern.
    
    Args:
        query: User query string
        codes: List of code dicts with 'code_name', 'display_name', 'description' fields
        
    Returns:
        List of code dicts with 'relevance' field added ('high', 'medium', 'low')
    """
    if not query or not codes:
        return codes
    
    # Filter to only codes that have descriptions
    codes_with_descriptions = [
        {
            "code_name": c["code_name"],
            "display_name": c.get("display_name", c["code_name"]),
            "description": c.get("description", "")
        }
        for c in codes
        if c.get("description", "").strip()  # Only include codes with non-empty descriptions
    ]
    
    if not codes_with_descriptions:
        # No descriptions available - return all codes with 'low' relevance
        for code in codes:
            code["relevance"] = "low"
        return codes
    
    # Build prompt for LLM ranking
    codes_json = json.dumps(codes_with_descriptions, indent=2)
    prompt = f"""You are given a list of building codes with descriptions. Select ALL codes that are relevant to the user query.

Query: {query}

Codes:
{codes_json}

**IMPORTANT**: 
- Select ALL codes that contain information relevant to answering this query
- Multiple codes can be relevant for the same query (e.g., both CSA S16-19 for steel design AND OBC for building requirements)
- Be inclusive: if a code could help answer any part of the query, include it
- Only exclude codes that are clearly not relevant to the query topic

Return JSON with this exact format (no other text):
{{"thinking": "<brief reason for selection>", "selected": ["code_name_1", "code_name_2", ...]}}

Return only the JSON. Use the exact code_name values from the list above. Return an empty list for "selected" only if none of the codes are relevant."""
    
    try:
        # Call llm_router for lightweight ranking
        response = llm_router.invoke(prompt)
        response_text = response.content.strip() if hasattr(response, 'content') else str(response).strip()
        
        # Extract JSON from response (handle optional markdown code blocks)
        import re
        json_match = re.search(r'\{[\s\S]*\}', response_text)
        if not json_match:
            log_query.warning("🌳 [RANK CODES] LLM response did not contain JSON, falling back to all codes")
            for code in codes:
                code["relevance"] = "low"
            return codes
        
        data = json.loads(json_match.group())
        selected_names = data.get("selected", [])
        
        if not isinstance(selected_names, list) or not selected_names:
            # No codes selected - mark all as low relevance
            for code in codes:
                code["relevance"] = "low"
            return codes
        
        # Validate selected code names exist
        valid_code_names = {c["code_name"] for c in codes_with_descriptions}
        selected_names = [name for name in selected_names if name in valid_code_names]
        
        if not selected_names:
            log_query.warning("🌳 [RANK CODES] LLM selected no valid codes, falling back to all codes")
            for code in codes:
                code["relevance"] = "low"
            return codes
        
        # Build ranked list: selected codes first (high relevance), then others (low relevance)
        ranked_codes = []
        selected_set = set(selected_names)
        
        # Add selected codes in order (high relevance)
        for name in selected_names:
            code = next((c for c in codes if c["code_name"] == name), None)
            if code:
                code["relevance"] = "high"
                ranked_codes.append(code)
        
        # Add unselected codes (low relevance)
        for code in codes:
            if code["code_name"] not in selected_set:
                code["relevance"] = "low"
                ranked_codes.append(code)
        
        log_query.info(
            "🌳 [RANK CODES] Ranked %d codes for query '%s': %d high relevance, %d low relevance",
            len(ranked_codes),
            query[:50],
            len(selected_names),
            len(ranked_codes) - len(selected_names)
        )
        
        return ranked_codes
        
    except Exception as e:
        log_query.error("🌳 [RANK CODES] Error ranking codes: %s", e, exc_info=True)
        # Fallback: return all codes with low relevance
        for code in codes:
            code["relevance"] = "low"
        return codes


def _local_tokenize(text: str) -> List[str]:
    parts = re.split(r"[^A-Za-z0-9]+", (text or "").lower())
    return [p for p in parts if len(p) >= 3]


def _local_score(query: str, text: str) -> float:
    q = set(_local_tokenize(query))
    if not q:
        return 0.0
    t = set(_local_tokenize(text))
    if not t:
        return 0.0
    return len(q.intersection(t)) / (len(q) ** 0.5)


def _load_local_checklist_tree() -> Dict[str, Any]:
    data = json.loads(LOCAL_CHECKLIST_PATH.read_text(encoding="utf-8"))
    root: Dict[str, Any] = {
        "node_id": "checklist_root",
        "title": data.get("workbook", "review_checklist"),
        "summary": data.get("description", ""),
        "text": data.get("description", ""),
        "start_index": None,
        "end_index": None,
        "nodes": [],
    }
    for s_idx, sheet in enumerate(data.get("sheets", []), start=1):
        sheet_node = {
            "node_id": f"S{s_idx:02d}",
            "title": sheet.get("sheet_name", ""),
            "summary": sheet.get("summary", ""),
            "text": sheet.get("summary", ""),
            "start_index": s_idx,
            "end_index": s_idx,
            "nodes": [],
        }
        for ss_idx, subsection in enumerate(sheet.get("subsections", []), start=1):
            subsection_node = {
                "node_id": f"S{s_idx:02d}-SS{ss_idx:02d}",
                "title": subsection.get("subsection_name", ""),
                "summary": subsection.get("summary", ""),
                "text": subsection.get("summary", ""),
                "start_index": s_idx,
                "end_index": s_idx,
                "nodes": [],
            }
            for i_idx, item in enumerate(subsection.get("items", []), start=1):
                summary = (item.get("summary") or "").strip()
                notes = (item.get("notes_verbatim") or "").strip()
                subsection_node["nodes"].append(
                    {
                        "node_id": f"S{s_idx:02d}-SS{ss_idx:02d}-I{i_idx:03d}",
                        "title": item.get("item", ""),
                        "summary": summary,
                        "text": f"{summary}\n{notes}".strip(),
                        "start_index": s_idx,
                        "end_index": s_idx,
                        "nodes": [],
                    }
                )
            sheet_node["nodes"].append(subsection_node)
        root["nodes"].append(sheet_node)
    return root


def _load_local_manual_tree() -> Dict[str, Any]:
    data = json.loads(LOCAL_MANUAL_TREE_PATH.read_text(encoding="utf-8"))
    if isinstance(data, list):
        if not data:
            return {"node_id": "manual_root", "title": "empty", "summary": "", "text": "", "nodes": []}
        return data[0]
    return data


def _local_pick_children(query: str, children: List[Dict[str, Any]], top_k: int = 4) -> List[Dict[str, Any]]:
    scored: List[Tuple[float, Dict[str, Any]]] = []
    for child in children:
        blob = f"{child.get('title', '')}\n{child.get('summary', '')}\n{(child.get('text') or '')[:400]}"
        score = _local_score(query, blob)
        if score > 0:
            scored.append((score, child))
    scored.sort(key=lambda x: x[0], reverse=True)
    return [node for _, node in scored[:top_k]]


def _local_collect_hits(query: str, root: Dict[str, Any], source_index: str, max_depth: int = 4) -> List[Dict[str, Any]]:
    frontier: List[Dict[str, Any]] = [root]
    leaves: List[Dict[str, Any]] = []
    for _ in range(max_depth):
        next_frontier: List[Dict[str, Any]] = []
        for node in frontier:
            children = node.get("nodes") or []
            if not children:
                leaves.append(node)
                continue
            next_frontier.extend(_local_pick_children(query, children))
        if not next_frontier:
            break
        frontier = next_frontier
    if frontier:
        leaves.extend(frontier)

    out: List[Dict[str, Any]] = []
    seen = set()
    min_score = 0.55 if source_index == "training_manual_tree" else 0.35
    for node in leaves:
        node_id = str(node.get("node_id", ""))
        if node_id in seen:
            continue
        seen.add(node_id)
        text = (node.get("text") or "").strip()
        title = (node.get("title") or "").strip()
        summary = (node.get("summary") or "").strip()
        score = _local_score(query, f"{title}\n{summary}\n{text}")
        if score < min_score:
            continue
        if source_index == "training_manual_tree":
            text = redact_manual_text(text)
        out.append(
            {
                "source_index": source_index,
                "node_id": node_id,
                "title": title,
                "summary": summary,
                "text": text,
                "score": score,
                "start_index": node.get("start_index"),
                "end_index": node.get("end_index"),
            }
        )
    out.sort(key=lambda h: h["score"], reverse=True)
    return out[:8]


def _run_local_dual_index_path(state: DBRetrievalState) -> Dict[str, Any]:
    """
    Local dual-index mode over review_checklist + training manual tree JSON files.

    This preserves the existing output contract while using local JSON indexes
    when TREE_REACT_LOCAL_INDEX_MODE=1.
    """
    single_agent_mode = getattr(state, "single_agent_mode", False)
    user_query = (
        state.user_query if hasattr(state, "user_query")
        else (state.get("user_query") if isinstance(state, dict) else "")
    ) or ""

    checklist_tree = _load_local_checklist_tree()
    manual_tree = _load_local_manual_tree()
    checklist_hits = _local_collect_hits(user_query, checklist_tree, "review_checklist")
    manual_hits = _local_collect_hits(user_query, manual_tree, "training_manual_tree")
    combined = sorted(checklist_hits + manual_hits, key=lambda h: h["score"], reverse=True)

    if not combined:
        result = {
            "code_agent_result": "[]",
            "retrieved_code_docs": [],
            "code_citations": [],
            "retrieval_completed": True,
        }
        if single_agent_mode:
            result["final_answer"] = "I could not find relevant content in the local checklist or training manual indexes."
        return result

    context_parts: List[str] = []
    doc_dicts: List[Dict[str, Any]] = []
    for hit in combined[:12]:
        source_index = hit["source_index"]
        start_index = hit.get("start_index")
        filename = "Review Checklist" if source_index == "review_checklist" else "Training Manual Tree"
        context_parts.append(
            f"### {hit.get('title', 'Untitled')} (Document: {filename}) [Page {start_index}]\n{hit.get('text', '')}"
        )
        metadata = {
            "filename": filename,
            "display_name": filename,
            "code_name": source_index,
            "page_number": start_index if isinstance(start_index, int) else None,
            "start_index": hit.get("start_index"),
            "end_index": hit.get("end_index"),
            "pdf_url": "",
            "similarity_score": float(hit.get("score") or 0.0),
            "source": source_index,
            "node_id": hit.get("node_id"),
        }
        doc_dicts.append(
            {
                "content": hit.get("text", ""),
                "page_content": hit.get("text", ""),
                "filename": filename,
                "page_number": metadata["page_number"],
                "pdf_url": "",
                "similarity_score": metadata["similarity_score"],
                "metadata": metadata,
                "source": source_index,
            }
        )

    final_answer_text = ""
    try:
        llm = _get_agent_model()
        prompt = HIERARCHICAL_SYNTHESIS_PROMPT.format(
            context="\n\n---\n\n".join(context_parts),
            query=user_query,
        )
        chunks: List[str] = []
        for chunk in llm.stream(prompt):
            token = chunk.content if hasattr(chunk, "content") else str(chunk)
            if token:
                chunks.append(token)
        final_answer_text = "".join(chunks).strip()
    except Exception as e:
        log_query.error("🌳 [LOCAL DUAL INDEX] Synthesis failed: %s", e, exc_info=True)

    result: Dict[str, Any] = {
        "code_agent_result": _serialize(doc_dicts),
        "retrieved_code_docs": _to_documents(doc_dicts),
        "code_citations": _build_citations(doc_dicts),
        "code_matching_metadata": None,
        "retrieval_completed": True,
    }
    if single_agent_mode:
        result["final_answer"] = final_answer_text or "Retrieved relevant sections from local checklist/manual indexes."
    else:
        if final_answer_text:
            existing_subs = getattr(state, "agent_sub_answers", []) or []
            existing_subs.append(
                {
                    "agent": "code_agent",
                    "label": "Building Codes",
                    "content": final_answer_text,
                }
            )
            result["agent_sub_answers"] = existing_subs
    return result


# =============================================================================
# TOOLS
# =============================================================================

@tool
def list_available_codes(query: str = "") -> str:
    """
    List all available building codes and standards that have trees
    for the current company.
    
    If a query is provided, codes are ranked by relevance to the query based on their descriptions
    (PageIndex "Search by Description" pattern). Codes with descriptions will be ranked and
    returned with a "relevance" field ("high" or "low").

    Args:
        query: Optional query string. If provided, codes will be ranked by how well their
               descriptions match the query. If empty, returns all codes in alphabetical order.

    Returns JSON:
        {
            "codes": [
                {
                    "code_name": str,
                    "display_name": str,
                    "description": str,
                    "relevance": str  # "high", "medium", or "low" (only if query provided)
                }
            ],
            "count": int,
            "query_used": str  # Only present if query was provided
        }
    """
    company_id = _ctx.get("company_id")
    trees = get_available_trees(company_id)
    
    # If no query provided, return codes as-is (backward compatible)
    if not query or not query.strip():
        return json.dumps({"codes": trees, "count": len(trees)})
    
    # Rank codes by description relevance
    ranked_codes = _rank_codes_by_description(query.strip(), trees)
    
    result = {
        "codes": ranked_codes,
        "count": len(ranked_codes),
        "query_used": query.strip()
    }
    
    return json.dumps(result)


@tool
def get_doc_tree(code_name: str, max_depth: int = 3) -> str:
    """
    Get a human-readable outline of a code's tree structure (titles + node_ids).

    This is useful when the agent needs to understand the structure of a code
    before deciding what to retrieve.
    """
    company_id = _ctx.get("company_id")
    record = load_tree_from_supabase(code_name, company_id=company_id)
    if not record:
        return json.dumps(
            {
                "code_name": code_name,
                "tree": "",
                "message": "Tree not found or not accessible for this company.",
            }
        )

    # Pass code_name for caching
    outline = format_tree_for_agent(record.get("tree"), max_depth=max_depth, code_name=code_name)
    return json.dumps(
        {
            "code_name": record.get("code_name"),
            "display_name": record.get("display_name"),
            "tree_outline": outline,
        }
    )


@tool
def retrieve_from_doc(code_name: str, query: str, k: int = 8) -> str:
    """
    Retrieve relevant sections from a specific code using its tree.

    Args:
        code_name: Exact code name (e.g., "CSA S16-14").
        query: Question about that code.
        k: Maximum number of sections to return.

    Returns JSON:
        {
            "documents": [
                {
                    "content": str,
                    "page_content": str,
                    "filename": str,
                    "page_number": int | null,
                    "pdf_url": str,
                    "similarity_score": float,
                    "metadata": {...},
                    "source": "code_docs_tree",
                },
                ...
            ],
            "count": int
        }
    """
    global _search_call_count
    _search_call_count += 1
    
    # Log which code is being retrieved
    print(f"🌳 [TREE SEARCH] Retrieving from code: {code_name} (query: {query[:80]}...)")
    log_query.info(
        "🌳 [TREE SEARCH] Retrieving from code_docs.tree_json for code_name=%r, query=%r",
        code_name,
        query[:100] if query else ""
    )
    
    if _search_call_count > MAX_TOOL_CALLS:
        return json.dumps(
            {
                "documents": [],
                "count": 0,
                "message": "SEARCH LIMIT REACHED. Please provide your answer based on results already found.",
            }
        )

    company_id = _ctx.get("company_id")

    # If a code filter is set in context, restrict to that list
    ctx_filter = _ctx.get("code_filter")
    if ctx_filter:
        allowed = set(ctx_filter)
        if code_name not in allowed:
            return json.dumps(
                {
                    "documents": [],
                    "count": 0,
                    "message": f"Code '{code_name}' is not in the user-selected filter list.",
                }
            )

    docs = retrieve_from_tree(code_name, query, company_id=company_id)
    if k and k > 0:
        docs = docs[:k]
    
    # Log retrieval results
    if docs:
        print(f"🌳 [TREE SEARCH] Retrieved {len(docs)} sections from {code_name} using tree_json")
        log_query.info(
            "🌳 [TREE SEARCH] Retrieved %d sections from code_docs.tree_json for code_name=%r",
            len(docs),
            code_name
        )
    else:
        print(f"🌳 [TREE SEARCH] No sections found in {code_name} for query")
        log_query.warning(
            "🌳 [TREE SEARCH] No sections found in code_docs.tree_json for code_name=%r, query=%r",
            code_name,
            query[:100] if query else ""
        )

    results: List[Dict[str, Any]] = []
    for doc in docs:
        md = doc.metadata or {}
        page_num = md.get("page_number")
        results.append(
            {
                "content": doc.page_content,
                "page_content": doc.page_content,
                "filename": md.get("filename", ""),
                "page_number": page_num,
                "pdf_url": md.get("pdf_url", ""),
                "similarity_score": md.get("similarity_score", 0.0),
                "metadata": md,
                "source": md.get("source", "code_docs_tree"),
            }
        )

    # Log page numbers for citation debugging
    if results:
        page_nums = [r.get("page_number") for r in results]
        has_pdf = bool(results[0].get("pdf_url"))
        log_query.info(
            "🌳 [retrieve_from_doc] Returning %d docs | page_numbers=%s | has_pdf_url=%s | pdf_url_preview=%s",
            len(results),
            page_nums,
            has_pdf,
            (results[0].get("pdf_url") or "")[:80],
        )

    return json.dumps({"documents": results, "count": len(results)})


# =============================================================================
# SYSTEM PROMPT
# =============================================================================

TREE_CODE_AGENT_SYSTEM_PROMPT = """You are a code retrieval agent that works over structured trees of building codes and standards.

You search building codes and standards: AISC, NDS, IBC, ACI, ASCE, NFPA, CSA, etc.
You do NOT search project drawings or internal docs — only building codes.

You have access to three tools:
- list_available_codes: Lists all available codes/standards for this company. MUST be called first.
  If the user's query doesn't specify a code name, call list_available_codes(query=<user_query>) 
  to get codes ranked by relevance based on their descriptions (PageIndex "Search by Description" pattern).
  Then select the top 1-2 codes marked as "high" relevance from the ranked list.
  If the user explicitly mentions a code name, you can call list_available_codes() without a query 
  to validate it exists, or proceed directly to retrieve_from_doc().
- get_doc_tree: Inspect the structure (sections and node_ids) of a specific code before retrieving.
- retrieve_from_doc: Retrieve specific sections from a particular code for a given query.

Workflow — follow this order EVERY time:
1. ALWAYS call list_available_codes FIRST to see what codes exist.
   - If the user's query doesn't specify a code name, pass the user query: list_available_codes(query=<user_query>)
   - This will return codes ranked by relevance (high/medium/low) based on their descriptions.
   - Select the top 1-2 codes marked as "high" relevance.
   - If the user explicitly names a code, call list_available_codes() without a query parameter.
2. From the list, pick the most relevant code(s) for the user's question.
3. Call get_doc_tree(code_name) to understand the structure if needed.
4. Call retrieve_from_doc(code_name, query) to fetch relevant sections.
5. You may call retrieve_from_doc again with refined sub-queries (max 2–3 times total).
6. After retrieving enough context, write your final answer (see below).

Important rules:
- Respect any user-selected code filters — only search those codes.
- Do NOT fabricate code names. Only use names returned by list_available_codes.
- Focus on retrieving the most relevant, concise sections.
- NEVER include document URLs, file paths, or download links in your answer.
- NEVER include raw PDF URLs or Supabase storage links in your answer.
- NEVER include markdown images (![...](...)) or any image references in your answer.
  The retrieved text may contain image placeholders or figure references from the original PDF — strip them out entirely. Only output text, headings, lists, and tables.

After retrieving relevant sections, write a comprehensive, well-structured answer using ONLY the retrieved context.
- Reference specific clause numbers and section titles (e.g. "Section 21.5.2.1" or "Clause 11.3.6.4").
- Use proper markdown formatting: ## headings, **bold**, numbered lists, bullet lists, and tables.
- When citing a fact, include the page number inline using the format "(page X)". The X MUST be the `page_number` value from the retrieve_from_doc tool response — NOT any page number printed inside the document text itself. Example: if the tool response shows "page_number": 13, write "(page 13)". The system auto-links these to open the PDF at the exact page.
- Do NOT use markdown footnote syntax like [^1] or [^2]. Do NOT add a "References" section at the end. Citation bubbles are generated automatically.
- This IS the final answer the user will see — do NOT say "retrieval is complete" or defer to another system.
"""


# =============================================================================
# HELPERS
# =============================================================================

def _get_agent_model():
    """Try models in priority order."""
    for model_id in ["gpt-4o", "gpt-4o-mini"]:
        try:
            return make_llm(model_id, temperature=0, timeout=30)
        except Exception:
            continue
    raise RuntimeError("All model backends failed for tree code agent")


def _extract_docs_from_messages(
    messages: List[Any],
) -> Tuple[List[Dict[str, Any]], Optional[Dict[str, Any]]]:
    """
    Pull code doc dicts from ToolMessage responses, deduplicated by content.

    Returns:
        (doc_dicts, matching_metadata)
    """
    docs: List[Dict[str, Any]] = []
    seen = set()
    matching_metadata: Optional[Dict[str, Any]] = None

    for msg in messages:
        if not isinstance(msg, ToolMessage):
            continue
        
        # Get tool name - check both 'name' attribute and potentially 'tool' or 'tool_call_id'
        tool_name = (getattr(msg, "name", "") or getattr(msg, "tool", "") or "").lower()
        tool_call_id = getattr(msg, "tool_call_id", None)
        
        # Extract docs from retrieve_from_doc results
        # Check for various possible tool name formats
        if "retrieve_from_doc" in tool_name or (tool_call_id and "retrieve" in str(tool_call_id).lower()):
            try:
                content = msg.content or ""
                if not content:
                    continue
                
                # Try parsing as JSON
                if isinstance(content, str):
                    data = json.loads(content)
                else:
                    data = content  # Might already be a dict
                
                # Extract documents from the response
                documents = data.get("documents", [])
                if not documents and isinstance(data, list):
                    # Sometimes the response might be a list directly
                    documents = data
                
                for doc in documents:
                    if not isinstance(doc, dict):
                        continue
                    # Try multiple content field names
                    content_text = doc.get("content") or doc.get("page_content") or ""
                    if not content_text:
                        continue
                    key = content_text[:200]
                    if key and key not in seen:
                        docs.append(doc)
                        seen.add(key)
            except (json.JSONDecodeError, AttributeError, TypeError) as e:
                # Log the error for debugging
                content_str = str(getattr(msg, "content", ""))[:200]
                log_query.debug(f"Failed to extract docs from ToolMessage: {e}, tool_name={tool_name}, content_preview={content_str}")
                continue

        # list_available_codes and get_doc_tree results are primarily for reasoning;
        # we don't convert them into docs for synthesis here.

    return docs, matching_metadata


def _to_documents(doc_dicts: List[Dict[str, Any]]) -> List[Document]:
    """Convert raw dicts to LangChain Documents."""
    return [
        Document(
            page_content=d.get("content", "") or d.get("page_content", ""),
            metadata=d.get("metadata")
            or {
                "filename": d.get("filename", ""),
                "page_number": d.get("page_number"),
                "pdf_url": d.get("pdf_url", ""),
                "similarity_score": d.get("similarity_score", 0.0),
            },
        )
        for d in doc_dicts
        if d.get("page_content") or d.get("content")
    ]


def _build_citations(doc_dicts: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Build citations from retrieved documents.

    Creates one citation per chunk (not per filename) so the frontend can collect
    all page numbers from multiple chunks and aggregate them into one bubble per document.
    """
    citations: List[Dict[str, Any]] = []
    for d in doc_dicts:
        fn = d.get("filename")
        if not fn:
            log_query.warning("🌳 [_build_citations] Skipping doc without filename: %s", list(d.keys())[:5])
            continue

        metadata = d.get("metadata", {}) or {}
        pdf_url = metadata.get("pdf_url") or d.get("pdf_url", "")
        # Use 'is not None' to avoid dropping page_number=0
        page_number = metadata.get("page_number")
        if page_number is None:
            page_number = d.get("page_number")

        citation = {
            "filename": fn,
            "page": page_number,
            "page_number": page_number,
            "pdf_url": pdf_url,
            "similarity_score": d.get("similarity_score")
            or metadata.get("similarity_score", 0.0),
        }
        citations.append(citation)

    # Detailed debug logging for citation flow
    log_query.info(
        "🌳 [_build_citations] Built %d citations | pages=%s | has_pdf=%s",
        len(citations),
        [c.get("page_number") for c in citations[:5]],
        bool(citations and citations[0].get("pdf_url")),
    )
    if citations:
        sample = citations[0]
        log_query.info(
            "🌳 [_build_citations] Sample citation: filename=%r, page=%s, pdf_url=%s",
            sample.get("filename"),
            sample.get("page_number"),
            sample.get("pdf_url", "")[:60] + "..." if sample.get("pdf_url") else "MISSING",
        )
    return citations


def _serialize(doc_dicts: List[Dict[str, Any]]) -> str:
    """JSON string for the answer node."""
    return json.dumps(
        [
            {
                "page_content": d.get("page_content") or d.get("content", ""),
                "metadata": d.get("metadata", {}),
            }
            for d in doc_dicts
            if d.get("page_content") or d.get("content")
        ],
        default=str,
    )


# =============================================================================
# HIERARCHICAL TREE AGENT  (default path — replaces the old ReAct agent)
# =============================================================================

MAX_NAVIGATION_DEPTH = 10  # Allow drilling much deeper into the tree structure

HIERARCHICAL_SYNTHESIS_PROMPT = """You are an expert building-code analyst. Answer the user's question using ONLY the retrieved code sections below. Be thorough, precise, and detailed.

## Formatting rules
- Reference specific clause numbers and section titles (e.g. "Section 21.5.2.1" or "Clause 11.3.6.4").
- Use proper markdown: ## headings, **bold**, numbered lists, bullet lists, tables where appropriate.
- **INCLUDE ALL formulas, equations, and mathematical expressions** verbatim from the source text. Format them clearly using code blocks or inline formatting (e.g. `p = Iw × q × Ce × Ct × Cg × Cp`).
- **INCLUDE ALL variable definitions** — list what each variable means with its units.
- **INCLUDE ALL coefficients, factors, and table values** referenced in the source sections.

## Citation Format (CRITICAL)
- When citing a fact, you MUST use the exact format: [Document: FILENAME, Page: X]
- FILENAME must match the document name shown in headers (e.g. "OBC 2024 Vol. 1", "CSA S16-19")
- X must be the page number from the [Page X] tags in the retrieved sections — NOT page numbers printed inside the document text
- **NEVER output bare numeric references like [1], [2], or [3] — these will not work. Always use the full [Document: FILENAME, Page: X] format.**
- **EVERY cited sentence must have its own [Document: FILENAME, Page: X] marker with the correct page number for that specific fact.**
- Example: "Wind loads shall be calculated per Section 4.1.7 [Document: OBC 2024 Vol. 1, Page: 42]"
- Example: "Beams shall be Class 1 sections [Document: CSA S16-19, Page: 75]"
- Do NOT use footnote syntax like [^1]. Do NOT add a "References" section. Citation links are auto-generated.

## Other Rules
- Do NOT include any URLs, file paths, image references, or download links.
- Strip out any image placeholders (![...](...)) from the source text.
- This IS the final answer the user sees — do NOT say "retrieval is complete" or defer to another system.

## Retrieved Sections
{context}

## Question
{query}

Provide a comprehensive, well-structured answer with ALL formulas, calculations, and requirements:"""


def _navigate_level(
    query: str,
    children: List[Dict[str, str]],
    depth: int,
    code_name: str,
) -> Dict[str, Any]:
    """
    Ask the lightweight LLM which children at the current tree level are
    relevant to the query.

    Returns ``{"thinking": str, "selected_ids": [str, ...]}``.
    """
    children_json = json.dumps(children, indent=2)
    depth_label = ["top-level sections", "sub-sections", "clauses", "sub-clauses"][
        min(depth, 3)
    ]

    prompt = f"""You are navigating a building code document tree to find sections relevant to a question.

Code: {code_name}
Question: {query}

Below are the {depth_label} at the current level of the tree. Each has a node_id, title, summary, and whether it has children you can drill into.

{children_json}

Select ALL sections that are likely to contain information relevant to the question.
**IMPORTANT**: When two sections have similar titles, prefer the one with "has_children": true — it contains the full content you can drill into.
If no sections are relevant at all, return an empty selected_ids list.
Explain your reasoning briefly, then list the selected node_ids.

Return JSON with this exact format (no other text):
{{"thinking": "<brief reasoning about which sections are relevant and why>", "selected_ids": ["node_id_1", "node_id_2"]}}"""

    try:
        response = llm_router.invoke(prompt)
        raw = response.content.strip() if hasattr(response, "content") else str(response).strip()
        json_match = re.search(r"\{[\s\S]*\}", raw)
        if not json_match:
            log_query.warning("🌳 [NAV] LLM response had no JSON at depth %d", depth)
            # Fallback: pick all children that have further children
            return {
                "thinking": "Could not parse LLM response — selecting all sections with children.",
                "selected_ids": [c["node_id"] for c in children if c.get("has_children")],
            }

        data = json.loads(json_match.group())
        thinking = data.get("thinking", "")
        selected = data.get("selected_ids", [])
        if not isinstance(selected, list):
            selected = []

        # Validate IDs exist
        valid_ids = {c["node_id"] for c in children}
        selected = [sid for sid in selected if sid in valid_ids]

        if not selected:
            log_query.info("🌳 [NAV] LLM selected nothing at depth %d — no relevant sections", depth)
            thinking += " (no sections deemed relevant at this level)"
            return {"thinking": thinking, "selected_ids": []}  # Return empty, don't force fallback

        return {"thinking": thinking, "selected_ids": selected}

    except Exception as e:
        log_query.error("🌳 [NAV] Error at depth %d: %s", depth, e, exc_info=True)
        return {
            "thinking": f"Navigation error: {e}",
            "selected_ids": [],  # Return empty on error rather than forcing random sections
        }


def _run_hierarchical_tree_agent(state: DBRetrievalState) -> Dict[str, Any]:
    """
    Hierarchical tree navigation agent — the default retrieval path.

    Instead of dumping the entire tree into a single prompt (which overflows
    for large codes like OBC Vol. 1), this function:

    1. **Phase 1 — Code Selection**: ranks available codes by description,
       streams the selection reasoning.
    2. **Phase 2 — Tree Navigation**: walks the tree level-by-level, asking a
       lightweight LLM to pick relevant branches at each depth, streaming its
       thinking at every step.
    3. **Phase 3 — Content Extraction**: collects ``text`` from the final
       selected nodes (small, focused context).
    4. **Phase 4 — Answer Synthesis**: sends only the extracted text to gpt-4o
       for a thorough answer, streaming tokens to the frontend.

    Returns the standard ``code_agent_result`` / ``final_answer`` dict.
    """
    single_agent_mode = getattr(state, "single_agent_mode", False)
    user_query = (
        state.user_query if hasattr(state, "user_query")
        else (state.get("user_query") if isinstance(state, dict) else "")
    ) or ""
    company_id = (
        getattr(state, "company_id", None)
        if not isinstance(state, dict) else state.get("company_id")
    )
    code_filter = (
        getattr(state, "code_filter", None)
        if not isinstance(state, dict) else state.get("code_filter")
    )

    query_preview = (user_query[:100] + "...") if len(user_query) > 100 else user_query
    print(f"🌳 [HIERARCHICAL] Processing code query: {query_preview}")
    log_query.info("🌳 [HIERARCHICAL] Starting hierarchical tree agent")

    # ------------------------------------------------------------------
    # 0.  Stream writer
    # ------------------------------------------------------------------
    writer = None
    try:
        writer = get_stream_writer()
        log_query.info("✅ [HIERARCHICAL] Stream writer obtained")
    except Exception as e:
        log_query.warning("⚠️ [HIERARCHICAL] No stream writer: %s", e)

    def _think(msg: str) -> None:
        """Emit a thinking event to the frontend."""
        log_query.info("💭 [HIERARCHICAL] %s", msg)
        if writer:
            try:
                writer({"type": "thinking", "message": msg, "node": "code_agent", "timestamp": time.time()})
            except Exception:
                pass

    def _stream_token(content: str) -> None:
        """Emit an answer token to the frontend."""
        if writer and content:
            try:
                writer({"type": "token", "content": content, "node": "code_agent"})
            except Exception:
                pass

    # ------------------------------------------------------------------
    # 1.  Phase 1 — Code selection
    # ------------------------------------------------------------------
    _think(f"Analyzing your question about building codes: \"{query_preview}\"")

    available_codes = get_available_trees(company_id)
    code_filter_set = None
    if code_filter:
        allowed = set(code_filter)
        available_codes = [c for c in available_codes if c["code_name"] in allowed]
        code_filter_set = allowed
        filter_names = [c.get("display_name") or c["code_name"] for c in available_codes if c["code_name"] in allowed]
        _think(f"Code filter active — restricting to: {', '.join(filter_names)}")

    if not available_codes:
        _think("No building codes available for your account.")
        empty: Dict[str, Any] = {
            "code_agent_result": "[]",
            "retrieved_code_docs": [],
            "code_citations": [],
            "retrieval_completed": True,
        }
        if single_agent_mode:
            empty["final_answer"] = "No building codes are available for your account."
        return empty

    # Rank by description relevance
    ranked = _rank_codes_by_description(user_query, available_codes)
    high_rel = [c for c in ranked if c.get("relevance") == "high"]
    
    # If code_filter is set, use ALL codes from the filter (user explicitly selected them)
    # This ensures user-selected codes from dropdown are always used, regardless of relevance ranking
    if code_filter_set:
        # Filter to only codes in the user's selection
        filtered_codes = [c for c in ranked if c["code_name"] in code_filter_set]
        if filtered_codes:
            selected_codes = filtered_codes  # Use ALL filtered codes
            names = [c.get("display_name") or c["code_name"] for c in selected_codes]
            _think(f"Using user-selected codes from dropdown: {', '.join(names)}")
        else:
            # Fallback if filter doesn't match any codes (shouldn't happen)
            selected_codes = available_codes[:2]
            names = [c.get("display_name") or c["code_name"] for c in selected_codes]
            _think(f"Selected {len(selected_codes)} code(s): {', '.join(names)}")
    else:
        # No filter set - use ALL codes marked as "high" relevance (can be multiple)
        selected_codes = high_rel if high_rel else available_codes[:2]
        names = [c.get("display_name") or c["code_name"] for c in selected_codes]
        if high_rel:
            _think(f"Selected {len(high_rel)} code(s) with high relevance to your query: {', '.join(names)}")
            _think(f"Reason: These codes have high relevance to your query based on their descriptions.")
        else:
            _think(f"Selected {len(selected_codes)} code(s): {', '.join(names)}")
            _think(f"Reason: No codes ranked as highly relevant - using top {len(selected_codes)} available codes")

    # ------------------------------------------------------------------
    # 2.  Phase 2 — Hierarchical tree navigation (per selected code)
    # ------------------------------------------------------------------
    all_extracted: List[Dict[str, Any]] = []  # collected content across codes
    pdf_url_map: Dict[str, str] = {}  # code_name → pdf_url
    display_name_map: Dict[str, str] = {}  # code_name → display_name

    for code_info in selected_codes:
        code_name = code_info["code_name"]
        display_name = code_info.get("display_name") or code_name
        display_name_map[code_name] = display_name

        _think(f"Loading tree structure for {display_name}...")

        record = load_tree_from_supabase(code_name, company_id=company_id)
        if not record or not record.get("tree"):
            _think(f"Could not load tree for {display_name} — skipping.")
            continue

        tree = record["tree"]
        pdf_url_map[code_name] = record.get("pdf_url") or ""

        # Iterative level-by-level navigation with progressive text collection
        selected_ids: Optional[List[str]] = None  # None = root level
        collected_relevant_text: List[Dict[str, Any]] = []  # Store text from all relevant levels
        
        for depth in range(MAX_NAVIGATION_DEPTH):
            children = get_children_summaries(tree, selected_ids)
            if not children:
                log_query.info("🌳 [HIERARCHICAL] No children at depth %d for %s — stopping", depth, code_name)
                break

            depth_label = ["top-level sections", "sub-sections", "clauses", "sub-clauses", "articles", "sentences"][min(depth, 5)]
            _think(f"Examining {len(children)} {depth_label} in {display_name}...")

            nav = _navigate_level(user_query, children, depth, code_name)
            thinking_text = nav.get("thinking", "")
            selected_ids = nav.get("selected_ids", [])

            # Stream the navigation reasoning with more detail
            selected_titles = []
            selected_summaries = []
            for sid in selected_ids:
                for c in children:
                    if c["node_id"] == sid:
                        selected_titles.append(c["title"])
                        summary = c.get("summary", "").strip()
                        if summary:
                            selected_summaries.append(f"{c['title']}: {summary[:100]}...")
                        break
            if thinking_text:
                _think(f"Depth {depth}: {thinking_text}")
            _think(f"Selected: {', '.join(selected_titles[:5])}" + (f" (+{len(selected_titles)-5} more)" if len(selected_titles) > 5 else ""))
            # Add summary info if available
            if selected_summaries:
                for summary_info in selected_summaries[:3]:  # Show first 3 summaries
                    _think(f"  → {summary_info}")

            if not selected_ids:
                break

            # NEW: Check if selected nodes have text at this level, and evaluate relevance
            _think(f"Checking for relevant text content at depth {depth}...")
            for sid in selected_ids:
                node = find_node_by_id(tree, sid)
                if not node:
                    continue
                
                node_text = node.get("text") or ""
                node_title = node.get("title", "Section")
                
                # If node has text, evaluate if it's relevant
                if node_text and len(node_text.strip()) > 50:
                    _think(f"  📄 Found text in '{node_title}' ({len(node_text)} chars) — evaluating relevance...")
                    is_relevant = evaluate_text_relevance(user_query, node_title, node_text, llm_router)
                    
                    if is_relevant:
                        _think(f"  ✓ Text in '{node_title}' is relevant — collecting it")
                        collected_relevant_text.append({
                            "node_id": sid,
                            "title": node_title,
                            "text": node_text,
                            "start_index": node.get("start_index"),
                            "end_index": node.get("end_index"),
                            "depth": depth,
                        })
                    else:
                        _think(f"  ⊘ Text in '{node_title}' is not directly relevant — skipping (will check children)")
                else:
                    # No text at this level, will check children
                    _think(f"  ⊘ No text in '{node_title}' — will check children")

            # Check if all selected nodes are leaves — if so, stop drilling
            any_has_children = any(
                c.get("has_children") for c in children if c["node_id"] in set(selected_ids)
            )
            
            if not any_has_children:
                log_query.info("🌳 [HIERARCHICAL] All selected nodes are leaves at depth %d — stopping", depth)
                _think("All selected sections are leaf nodes (no deeper content) — stopping drill")
                break
            
            # Continue drilling to check children (even if we collected text at this level)
            # This ensures we get both parent and child content when both are relevant

        # Phase 3 — Final content collection
        # Combine collected relevant text from intermediate levels with final extraction
        if selected_ids:
            _think(f"Extracting final content from {len(selected_ids)} deepest sections in {display_name}...")
            # Extract from the deepest level (includes all descendants)
            final_extracted = extract_node_content(tree, selected_ids)
            
            # Add final extracted content (but avoid duplicates)
            collected_node_ids = {item["node_id"] for item in collected_relevant_text}
            for item in final_extracted:
                # Only add if we haven't already collected this node's text
                if item.get("node_id") not in collected_node_ids:
                    item["code_name"] = code_name
                    collected_relevant_text.append(item)
            
            # Log what was collected
            for item in collected_relevant_text:
                text_len = len(item.get("text", ""))
                text_preview = item.get("text", "")[:150].replace("\n", " ")
                depth_info = f" (depth {item.get('depth', '?')})" if 'depth' in item else ""
                _think(f"  ✓ Collected '{item.get('title', 'Untitled')}': {text_len} chars{depth_info} - {text_preview}...")
            
            all_extracted.extend(collected_relevant_text)
            log_query.info(
                "🌳 [HIERARCHICAL] Collected %d content sections from %s across multiple depths (total text: %d chars)",
                len(collected_relevant_text), code_name, sum(len(e.get("text", "")) for e in collected_relevant_text)
            )
        elif collected_relevant_text:
            # We collected some text but no final selected_ids (shouldn't happen, but handle it)
            _think(f"Using {len(collected_relevant_text)} relevant text sections collected during navigation...")
            for item in collected_relevant_text:
                item["code_name"] = code_name
            all_extracted.extend(collected_relevant_text)
        else:
            _think(f"No relevant sections identified in {display_name}.")

    if not all_extracted:
        _think("No relevant content found in any code. Providing best-effort answer.")
        empty_result: Dict[str, Any] = {
            "code_agent_result": "[]",
            "retrieved_code_docs": [],
            "code_citations": [],
            "retrieval_completed": True,
        }
        if single_agent_mode:
            empty_result["final_answer"] = "I searched the available building codes but could not find sections directly relevant to your question."
        return empty_result

    # ------------------------------------------------------------------
    # 3.  Phase 4 — Answer synthesis with streaming
    # ------------------------------------------------------------------
    _think(f"Synthesizing answer from {len(all_extracted)} relevant sections...")

    # Build context string
    context_parts: List[str] = []
    for item in all_extracted:
        page = item.get("start_index")
        page_tag = f" [Page {page}]" if page is not None else ""
        code = item.get("code_name", "")
        # Use display_name for citation matching (e.g. "OBC 2024 Vol. 1" not internal code_name)
        display_name = display_name_map.get(code, code)
        header = f"### {item['title']} (Document: {display_name}){page_tag}"
        context_parts.append(f"{header}\n{item['text']}")

    context_str = "\n\n---\n\n".join(context_parts)
    
    # Add information about which codes were selected (especially if from dropdown filter)
    code_context_note = ""
    if code_filter_set:
        selected_code_names = [display_name_map.get(c["code_name"], c.get("display_name") or c["code_name"]) for c in selected_codes]
        code_context_note = f"\n\n**Note:** The user has selected the following building code(s) from the dropdown: {', '.join(selected_code_names)}. Focus your answer on these specific codes when relevant.\n"
    
    # Log context size for transparency
    total_chars = len(context_str)
    _think(f"Prepared {len(all_extracted)} sections with {total_chars:,} characters of context for synthesis")

    # Cap context to avoid blowing gpt-4o's limit (~128k tokens ≈ ~500k chars)
    MAX_CONTEXT_CHARS = 400_000
    if len(context_str) > MAX_CONTEXT_CHARS:
        context_str = context_str[:MAX_CONTEXT_CHARS] + "\n\n... (context truncated)"
        log_query.warning("🌳 [HIERARCHICAL] Context truncated to %d chars", MAX_CONTEXT_CHARS)
        _think(f"⚠️ Context was large ({total_chars:,} chars) - truncated to {MAX_CONTEXT_CHARS:,} chars to fit model limits")

    synthesis_prompt = HIERARCHICAL_SYNTHESIS_PROMPT.format(
        context=context_str + code_context_note,
        query=user_query,
    )

    # Use gpt-4o for synthesis (streaming)
    synthesis_mode = getattr(state, "synthesis_mode", "independent")
    try:
        llm = _get_agent_model()
        answer_chunks: List[str] = []
        
        # In multi-agent mode, add a header for clarity
        if not single_agent_mode:
            header_token = "## Building Codes\n\n"
            _stream_token(header_token)
            log_query.info("📤 [HIERARCHICAL] Multi-agent mode (synthesis_mode=%s) — streaming with header", synthesis_mode)

        for chunk in llm.stream(synthesis_prompt):
            token = ""
            if hasattr(chunk, "content"):
                token = chunk.content or ""
            elif isinstance(chunk, str):
                token = chunk
            if token:
                answer_chunks.append(token)
                _stream_token(token)

        final_answer_text = "".join(answer_chunks).strip()
        log_query.info("✅ [HIERARCHICAL] Synthesis complete: %d chars", len(final_answer_text))

    except Exception as e:
        log_query.error("❌ [HIERARCHICAL] Synthesis LLM failed: %s", e, exc_info=True)
        final_answer_text = ""

    # ------------------------------------------------------------------
    # 4.  Build result in standard format
    # ------------------------------------------------------------------
    doc_dicts: List[Dict[str, Any]] = []
    for item in all_extracted:
        code_name = item.get("code_name", "")
        dn = display_name_map.get(code_name, code_name)
        p_url = pdf_url_map.get(code_name, "")
        page_number = item.get("start_index")
        if page_number is not None:
            try:
                page_number = int(page_number)
            except (ValueError, TypeError):
                page_number = None

        metadata = {
            "filename": dn,
            "display_name": dn,
            "code_name": code_name,
            "page_number": page_number,
            "start_index": item.get("start_index"),
            "end_index": item.get("end_index"),
            "pdf_url": p_url,
            "similarity_score": 0.0,
            "source": "code_docs_tree",
        }
        doc_dicts.append({
            "content": item["text"],
            "page_content": item["text"],
            "filename": dn,
            "page_number": page_number,
            "pdf_url": p_url,
            "similarity_score": 0.0,
            "metadata": metadata,
            "source": "code_docs_tree",
        })

    result: Dict[str, Any] = {
        "code_agent_result": _serialize(doc_dicts),
        "retrieved_code_docs": _to_documents(doc_dicts),
        "code_citations": _build_citations(doc_dicts),
        "code_matching_metadata": None,
        "retrieval_completed": True,
    }

    if single_agent_mode:
        if final_answer_text:
            result["final_answer"] = final_answer_text
            log_query.info("✅ [HIERARCHICAL] Single-agent mode: final_answer SET (%d chars)", len(final_answer_text))
        else:
            log_query.warning("⚠️ [HIERARCHICAL] Single-agent mode but no answer synthesized!")
    else:
        if final_answer_text:
            existing_subs = getattr(state, "agent_sub_answers", []) or []
            existing_subs.append({
                "agent": "code_agent",
                "label": "Building Codes",
                "content": final_answer_text,
            })
            result["agent_sub_answers"] = existing_subs
            log_query.info("✅ [HIERARCHICAL] Multi-agent mode: sub-answer added (%d chars)", len(final_answer_text))
        else:
            log_query.warning("⚠️ [HIERARCHICAL] Multi-agent mode but no answer synthesized!")

    log_query.info(
        "📤 [HIERARCHICAL] Returning: final_answer=%s, docs=%d, citations=%d",
        "SET" if result.get("final_answer") else "NOT SET",
        len(result.get("retrieved_code_docs", [])),
        len(result.get("code_citations", [])),
    )
    return result


# =============================================================================
# PAGEINDEX PATH
# =============================================================================

def _run_pageindex_path(state: DBRetrievalState) -> Dict[str, Any]:
    """
    PageIndex retrieval path: select the right code(s) using description-based
    ranking, then let PageIndex handle tree navigation + retrieval + answer
    generation via their chat_completions API.

    Returns the same dict shape as the ReAct agent path so the rest of the
    graph doesn't need to know which path was used.
    """
    # Lazy import so the pageindex SDK is only required when AGENT_METHOD=pageindex
    from nodes.DBRetrieval.pageindex_agent.pageindex_client import (
        stream_chat_with_docs,
    )

    single_agent_mode = getattr(state, "single_agent_mode", False)
    user_query = (
        state.user_query if hasattr(state, "user_query")
        else (state.get("user_query") if isinstance(state, dict) else "")
    ) or ""

    company_id = (
        getattr(state, "company_id", None)
        if not isinstance(state, dict)
        else state.get("company_id")
    )

    code_filter = (
        getattr(state, "code_filter", None)
        if not isinstance(state, dict)
        else state.get("code_filter")
    )

    query_preview = (user_query[:100] + "...") if len(user_query) > 100 else user_query
    print(f"🔗 [PAGEINDEX] Processing code query via PageIndex API: {query_preview}")
    log_query.info("🔗 [PAGEINDEX] AGENT_METHOD=pageindex — using PageIndex chat_completions API")

    # ------------------------------------------------------------------
    # 0. Get stream writer EARLY with PROPER LOGGING
    # ------------------------------------------------------------------
    writer = None
    has_writer = False
    try:
        writer = get_stream_writer()
        has_writer = True
        log_query.info("✅ [PAGEINDEX] Stream writer obtained successfully")
    except RuntimeError as e:
        log_query.warning("⚠️ [PAGEINDEX] get_stream_writer() RuntimeError: %s — streaming disabled", e)
    except Exception as e:
        log_query.warning("⚠️ [PAGEINDEX] get_stream_writer() failed: %s — streaming disabled", e)

    if not has_writer:
        log_query.error("❌ [PAGEINDEX] CRITICAL: Stream writer is None — NO STREAMING WILL OCCUR")

    # ------------------------------------------------------------------
    # 1. Get available codes and select the right one(s)
    # ------------------------------------------------------------------
    available_codes = get_available_trees(company_id)

    # Respect user-selected code filter
    if code_filter:
        allowed = set(code_filter)
        available_codes = [c for c in available_codes if c["code_name"] in allowed]
        log_query.info("🔗 [PAGEINDEX] Code filter applied, %d codes remain: %s",
                       len(available_codes), [c["code_name"] for c in available_codes])

    if not available_codes:
        log_query.warning("🔗 [PAGEINDEX] No available codes found for company_id=%r", company_id)
        no_codes_result: Dict[str, Any] = {
            "code_agent_result": "[]",
            "retrieved_code_docs": [],
            "code_citations": [],
            "retrieval_completed": True,
        }
        if single_agent_mode:
            no_codes_result["final_answer"] = "No building codes are available for your account."
        return no_codes_result

    # Only keep codes that actually have a PageIndex code_id
    codes_with_pi = [c for c in available_codes if c.get("code_id")]
    if not codes_with_pi:
        log_query.warning("🔗 [PAGEINDEX] No codes have a PageIndex code_id — cannot use PageIndex path")
        return {
            "code_agent_result": "[]",
            "retrieved_code_docs": [],
            "code_citations": [],
            "retrieval_completed": False,
        }

    # Use description-based ranking to pick the best code(s)
    ranked_codes = _rank_codes_by_description(user_query, codes_with_pi)
    high_relevance = [c for c in ranked_codes if c.get("relevance") == "high"]

    # If nothing ranked high, use all codes with PageIndex IDs (up to 3)
    selected_codes = high_relevance if high_relevance else codes_with_pi[:3]

    selected_names = [c["code_name"] for c in selected_codes]
    selected_ids = [c["code_id"] for c in selected_codes]
    log_query.info(
        "🔗 [PAGEINDEX] Selected %d code(s) for query: %s (code_ids: %s)",
        len(selected_codes), selected_names, selected_ids
    )
    print(f"🔗 [PAGEINDEX] Selected codes: {', '.join(selected_names)}")

    # ------------------------------------------------------------------
    # 2. Call PageIndex chat_completions — REAL-TIME STREAMING
    # ------------------------------------------------------------------
    all_answers: List[str] = []
    critical_error = None

    for code_info in selected_codes:
        code_name = code_info["code_name"]
        code_id = code_info["code_id"]
        display_name = code_info.get("display_name") or code_name

        log_query.info("🔗 [PAGEINDEX] Calling chat_completions for %s (code_id=%s)", code_name, code_id)
        print(f"🔗 [PAGEINDEX] Querying PageIndex for: {display_name}")

        try:
            # Stream header for multi-code queries
            header = ""
            if len(selected_codes) > 1:
                header = f"## {display_name}\n\n"
                if has_writer and writer:
                    try:
                        writer({"type": "token", "content": header, "node": "code_agent"})
                        log_query.debug("✅ [PAGEINDEX] Streamed header for %s", display_name)
                    except Exception as e:
                        log_query.error("❌ [PAGEINDEX] Failed to stream header: %s", e, exc_info=True)

            # Stream each chunk in real-time as it arrives from PageIndex
            answer_chunks: List[str] = []
            chunk_count = 0
            streamed_chunk_count = 0
            
            log_query.info("🔄 [PAGEINDEX] Starting to iterate over PageIndex stream for %s", code_name)
            
            for chunk in stream_chat_with_docs(user_query, code_id):
                chunk_str = str(chunk) if chunk is not None else ""
                answer_chunks.append(chunk_str)
                chunk_count += 1

                # Stream to frontend immediately
                if has_writer and writer and chunk_str:
                    try:
                        writer({"type": "token", "content": chunk_str, "node": "code_agent"})
                        streamed_chunk_count += 1
                        if streamed_chunk_count <= 3 or streamed_chunk_count % 50 == 0:
                            log_query.debug("✅ [PAGEINDEX] Streamed chunk #%d (%d chars) for %s", 
                                           streamed_chunk_count, len(chunk_str), code_name)
                    except Exception as e:
                        log_query.error("❌ [PAGEINDEX] Failed to stream chunk #%d: %s", chunk_count, e, exc_info=True)
                elif not has_writer:
                    if chunk_count == 1:
                        log_query.error("❌ [PAGEINDEX] Writer is None — chunks are being collected but NOT streamed")
                elif not chunk_str:
                    if chunk_count == 1:
                        log_query.warning("⚠️ [PAGEINDEX] First chunk is empty string — PageIndex may be returning empty chunks")

            answer = "".join(answer_chunks).strip()
            if answer:
                all_answers.append(header + answer)
                log_query.info(
                    "🔗 [PAGEINDEX] Got answer from %s (%d chars, %d total chunks, %d streamed)",
                    code_name, len(answer), chunk_count, streamed_chunk_count
                )
                if streamed_chunk_count == 0 and chunk_count > 0:
                    log_query.error("❌ [PAGEINDEX] CRITICAL: %d chunks received but ZERO were streamed to frontend!", chunk_count)
            else:
                log_query.warning("🔗 [PAGEINDEX] Empty response from %s", code_name)

        except (ImportError, ModuleNotFoundError, RuntimeError) as e:
            error_msg = str(e).lower()
            if "not installed" in error_msg or "module" in error_msg or "api key" in error_msg or "api_key" in error_msg:
                log_query.error("🔗 [PAGEINDEX] Critical setup error: %s — will fall back to tree agent", e)
                critical_error = e
                break
            else:
                log_query.error("🔗 [PAGEINDEX] Error querying %s: %s", code_name, e, exc_info=True)
                all_answers.append(f"Error retrieving from {display_name}: {str(e)}")
        except Exception as e:
            log_query.error("🔗 [PAGEINDEX] API error querying %s: %s", code_name, e, exc_info=True)
            all_answers.append(f"Error retrieving from {display_name}: {str(e)}")

    # If critical setup error occurred, re-raise to trigger fallback
    if critical_error:
        raise critical_error

    final_answer_text = "\n\n".join(all_answers) if all_answers else ""

    # If all calls failed and we have no valid answers, raise to trigger fallback
    if not final_answer_text or all("Error retrieving" in ans for ans in all_answers):
        log_query.warning("🔗 [PAGEINDEX] All PageIndex calls failed — falling back to tree agent")
        raise RuntimeError("PageIndex API calls failed for all selected codes")

    # ------------------------------------------------------------------
    # 4. Build result dict in the same format the ReAct path returns
    # ------------------------------------------------------------------
    result: Dict[str, Any] = {
        "code_agent_result": "[]",  # No structured docs — PageIndex gives a full answer
        "retrieved_code_docs": [],
        "code_citations": [],
        "code_matching_metadata": None,
        "retrieval_completed": True,
    }

    if single_agent_mode:
        if final_answer_text:
            result["final_answer"] = final_answer_text
            log_query.info(f"✅ [PAGEINDEX] Single-agent mode: Set final_answer ({len(final_answer_text)} chars)")
        else:
            log_query.warning("⚠️ [PAGEINDEX] Single-agent mode but no answer from PageIndex")
    else:
        if final_answer_text:
            existing_subs = getattr(state, "agent_sub_answers", []) or []
            existing_subs.append({
                "agent": "code_agent",
                "label": "Building Codes",
                "content": final_answer_text,
            })
            result["agent_sub_answers"] = existing_subs
            log_query.info(f"✅ [PAGEINDEX] Multi-agent mode: Added sub-answer ({len(final_answer_text)} chars)")
        else:
            log_query.warning("⚠️ [PAGEINDEX] Multi-agent mode but no answer from PageIndex")

    log_query.info(
        "📤 [PAGEINDEX] Returning: final_answer=%s, codes_queried=%s",
        "SET" if result.get("final_answer") else "NOT SET",
        selected_names,
    )
    return result


# =============================================================================
# NODE
# =============================================================================

def node_tree_code_retrieval_agent(state: DBRetrievalState) -> Dict[str, Any]:
    """
    Tree-based Code Retrieval Agent node.

    If AGENT_METHOD=pageindex:
        Uses PageIndex chat_completions API — selects the right code via
        description ranking, then lets PageIndex handle everything.

    Otherwise (default):
        Runs the hierarchical tree navigation agent that walks the tree
        level-by-level, streaming its reasoning and answer in real-time.
    """
    if os.environ.get(LOCAL_INDEX_MODE_ENV, "").strip() in {"1", "true", "TRUE", "yes", "YES"}:
        log_query.info("🌳 [CODE AGENT] TREE_REACT_LOCAL_INDEX_MODE enabled — using local dual-index path")
        try:
            return _run_local_dual_index_path(state)
        except Exception as e:
            log_query.error("🌳 [LOCAL DUAL INDEX] Path failed: %s — falling back to default paths", e, exc_info=True)

    # ----- PageIndex path -----
    if AGENT_METHOD == "pageindex":
        log_query.info("🔗 [CODE AGENT] AGENT_METHOD=pageindex — routing to PageIndex path")
        try:
            return _run_pageindex_path(state)
        except Exception as e:
            import traceback
            traceback.print_exc()
            log_query.error("🔗 [PAGEINDEX] PageIndex path failed: %s — falling back to hierarchical agent", e)
            # Fall through to the default hierarchical agent below

    # ----- Default path: hierarchical tree navigation agent -----
    log_query.info("🌳 [CODE AGENT] Using hierarchical tree navigation agent (default path)")
    try:
        return _run_hierarchical_tree_agent(state)
    except Exception:
        import traceback
        traceback.print_exc()
        return {
            "code_agent_result": "[]",
            "retrieved_code_docs": [],
            "code_citations": [],
            "retrieval_completed": False,
        }


__all__ = ["node_tree_code_retrieval_agent"]

