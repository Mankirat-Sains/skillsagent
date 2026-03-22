---
name: ReAct Skills Agent System
overview: Create a LangChain ReAct agent with a mandatory VLM-powered skill selector, image extraction and crop tools for actual sheet context, and skill execution. The agent passes actual sheet images (not just page numbers) to skills; if images are blurry, it can request a crop at a specific location. Start with helical pile; design for expansion to all Excel tab skills.
todos: []
isProject: false
---

# ReAct Skills Agent with VLM Skill Selector

## Architecture Overview

```mermaid
flowchart TD
    subgraph Agent [LangChain ReAct Agent]
        LLM[LLM Model]
        SelectTool[select_subordinate_skills]
        ExtractTool[extract_sheet_images]
        CropTool[crop_page_region]
        ExecuteTool[execute_skill]
    end
    
    PDF[PDF Input] --> SelectTool
    SelectTool -->|"VLM reads pages, matches trigger keywords"| SkillsList[Applicable skills + page_numbers + sheet_context]
    SkillsList --> LLM
    LLM --> ExtractTool
    ExtractTool -->|"Render pages to PNG, return base64"| SheetImages[Actual sheet images]
    SheetImages --> LLM
    LLM -->|"Image blurry?"| CropTool
    CropTool -->|"Higher-DPI crop at x,y,w,h"| ClearerImage[Clearer region image]
    ClearerImage --> LLM
    LLM -->|"Pass images + context"| ExecuteTool
    ExecuteTool -->|"Load instructions, run checklist with actual sheet images"| Result[Structured review output]
    Result --> LLM
    LLM --> Final[Consolidated report]
```



**Flow**: Agent receives PDF path. It must first call `select_subordinate_skills` to identify applicable skills and page numbers. It then calls `extract_sheet_images` to capture the **actual sheet images** for those pages. If the agent determines an image is blurry or unclear, it calls `crop_page_region` to get a higher-resolution crop at a specific location. The agent passes the **actual sheet images** (and any cropped regions) as context to `execute_skill`, which runs the checklist with the real drawing content—not just page numbers or text.

---

## 1. Project Structure

Create a new top-level module (copy/fork of skills system):

```
skills_react/
├── __init__.py
├── agent.py              # create_agent + tools + system prompt
├── tools/
│   ├── __init__.py
│   ├── skill_selector.py   # select_subordinate_skills (VLM)
│   ├── image_tools.py     # extract_sheet_images, crop_page_region
│   └── skill_executor.py  # execute_skill (accepts images in context)
├── registry/
│   ├── __init__.py
│   ├── skills_registry.py # skill_name -> instructions, trigger_keywords
│   └── skill_loader.py   # Load from helicalpile.md, review_checklist.json
├── config.py             # Paths, model IDs
└── run.py                # CLI entry: python -m skills_react.run --pdf-path X
```

Reuse existing infrastructure:

- [skills_prototype/tools/pdf_tools.py](skills_prototype/tools/pdf_tools.py): `read_page_vlm`, `read_page_ocr`
- [skills/helicalpile.md](skills/helicalpile.md): helical pile skill instructions
- [docs/review_checklist.json](docs/review_checklist.json): Excel-derived checklist content (Foundation, Roof & Floor, Lintels, etc.)

---

## 2. Skill Registry

Map skill slugs to instructions and trigger keywords. Start minimal:


| skill_name      | source                                               | trigger_keywords (examples)                     |
| --------------- | ---------------------------------------------------- | ----------------------------------------------- |
| helical_pile    | [skills/helicalpile.md](skills/helicalpile.md)       | helical, pile, screw pile, torque, pier, P1, P2 |
| floating_slab   | review_checklist.json > Foundation > FLOATING SLABS  | floating slab, thickened edge, slab on grade    |
| foundation_wall | review_checklist.json > Foundation > FOUNDATION WALL | foundation wall, rebar, dampproofing            |


Registry format (Python dict or JSON):

```python
{
  "helical_pile": {
    "instructions_path": "skills/helicalpile.md",
    "trigger_keywords": ["helical", "pile", "screw pile", "torque", "pier", "HP", "P1", "P2"],
    "description": "Helical pile review: tributary area, applied load, pile designation"
  },
  "floating_slab": {
    "instructions_source": "review_checklist",
    "sheet": "Foundation",
    "subsection": "FLOATING SLABS",
    "trigger_keywords": ["floating slab", "thickened edge", "slab on grade"]
  },
  ...
}
```

---

## 3. Tool: select_subordinate_skills

**Purpose**: Mandatory first tool. Uses VLM to read PDF pages and return which skills apply.

**Signature** (LangChain `@tool`):

```python
def select_subordinate_skills(pdf_path: str, max_pages: int = 10) -> str:
    """
    Use VLM to read the PDF and determine which structural review skills apply.
    Returns JSON: {"skills": [{"skill_name": "...", "page_numbers": [...], "sheet_context": "..."}], ...}
    MUST be called first before executing any skill.
    """
```

**Logic**:

1. Load skill registry (trigger_keywords + descriptions).
2. For pages 1..min(max_pages, total), call `read_page_vlm(pdf_bytes, page, cache_dir)`.
3. Reduce VLM output (snippets, numbers, callouts, summary) per page.
4. Build a prompt: "Given these skill descriptions and trigger keywords, and the VLM evidence from each page, which skills apply? Return JSON with skill_name, page_numbers, brief sheet_context."
5. Call lightweight LLM (e.g. gpt-4.1-mini) with structured output.
6. Return JSON string for agent to parse.

Reuse pattern from [skills_prototype/pipeline/process_pdf.py](skills_prototype/pipeline/process_pdf.py) `_detect_components` (lines 59–99): keyword matching in OCR/VLM. Extend to use full VLM evidence and return richer context (sheet_context, page ranges).

---

## 4. Tool: extract_sheet_images

**Purpose**: Capture the **actual sheet images** for specified pages so the agent can pass them as context to `execute_skill`. The main ReAct agent must pass context of the actual sheet it finds—not just page numbers or text.

**Signature**:

```python
def extract_sheet_images(pdf_path: str, page_numbers: List[int], dpi: int = 300) -> str:
    """
    Extract page images from the PDF for the given page numbers.
    Returns JSON with base64-encoded PNG images keyed by page_number.
    Use these images as the actual sheet context when calling execute_skill.
    """
```

**Logic**: Use [skills_prototype/tools/pdf_tools.py](skills_prototype/tools/pdf_tools.py) `render_page_to_png_bytes(pdf_bytes, page_number, dpi)`. Return `{"images": [{"page_number": N, "base64": "..."}]}`. Agent includes these in the context passed to `execute_skill`.

---

## 5. Tool: crop_page_region

**Purpose**: When images are blurry or not captured correctly, the agent can request a higher-resolution crop at a specific location.

**Signature**:

```python
def crop_page_region(
    pdf_path: str,
    page_number: int,
    x: float,
    y: float,
    width: float,
    height: float,
    dpi: int = 400,
) -> str:
    """
    Crop a specific region of a PDF page for higher resolution.
    Coordinates (x, y, width, height) are in points (1/72 inch).
    Use when the full-page image is blurry and you need a clearer view of a table, detail, or callout.
    Returns JSON with base64-encoded PNG of the cropped region.
    """
```

**Logic**: Use PyMuPDF `page.get_pixmap(clip=fitz.Rect(x, y, x+width, y+height), dpi=dpi)` to render only the region. Higher DPI (e.g. 400) yields sharper output for small regions. The agent can call this when it detects blurriness (e.g. from VLM output or a quality check) and pass the cropped image to `execute_skill` instead of or in addition to the full page.

**Alternative**: Add `crop_page_region_by_description(page_number, region_description)` that uses VLM to locate the region (e.g. "the helical load table in the center") and returns the crop—useful when the agent knows what to look for but not exact coordinates.

---

## 6. Tool: execute_skill

**Purpose**: Run a skill's checklist against the provided context. **Context must include the actual sheet images** (from `extract_sheet_images` and optionally `crop_page_region`), not just page numbers or text.

**Signature**:

```python
def execute_skill(
    skill_name: str,
    skill_context: str,
    sheet_images_base64: Optional[str] = None,
) -> str:
    """
    Execute the checklist for the given skill using the provided context.
    skill_context: page numbers, sheet_context text from selector.
    sheet_images_base64: JSON array of {page_number, base64} from extract_sheet_images
      (and crop_page_region if blurry regions were cropped). REQUIRED for accurate review.
    Returns structured review output (JSON or markdown per skill schema).
    """
```

**Logic**:

1. Load skill instructions from registry (helicalpile.md or review_checklist subsection).
2. Build prompt: system = skill instructions, user = skill_context + **inline image URLs** (data:image/png;base64,...) for each sheet image. The reasoning model receives the actual drawing images.
3. Call vision-capable reasoning model with images in the message content.
4. Return result string.

For helical pile, mirror [skills/test/run_helical_vlm_vetter.py](skills/test/run_helical_vlm_vetter.py) `_build_vetter_prompt` and output schema, but include the base64 images in the user message so the model sees the real sheets.

---

## 7. LangChain ReAct Agent

Use `create_agent` from LangChain (v1). MCP config [mcp-config.json](mcp-config.json) points to LangChain docs; the docs recommend `create_agent` (replacing deprecated `create_react_agent`). **Use the LangChain ReAct agent** as the main orchestrator.

**Agent setup**:

```python
from langchain.agents import create_agent

agent = create_agent(
    model="gpt-4.1-mini",  # or gpt-4o for vision; must support images
    tools=[
        select_subordinate_skills,
        extract_sheet_images,
        crop_page_region,
        execute_skill,
    ],
    system_prompt=SKILL_AGENT_SYSTEM_PROMPT,
)
```

**System prompt** (concise):

- You are a structural drawing review agent.
- You MUST call `select_subordinate_skills` first with the PDF path to determine which skills apply and which pages contain relevant sheets.
- Then call `extract_sheet_images` to capture the **actual sheet images** for those pages.
- If any image is blurry or unclear, call `crop_page_region` with coordinates to get a higher-resolution crop at that location.
- Call `execute_skill` for each applicable skill, passing the skill name, context, and **the actual sheet images** (base64 from extract_sheet_images / crop_page_region). The skill executor needs the real drawing content, not just page numbers.
- Consolidate results into a final report. Do not invent skills; only use those returned by the selector.

---

## 8. CLI and Integration

**Entry point** (`skills_react/run.py`):

- `--pdf-path` (required)
- `--max-pages` (default 0 = all)
- `--output` (JSON path for final report)
- `--vlm-model`, `--reasoning-model` (optional overrides)

Flow: load PDF, invoke agent with initial message containing PDF path, stream or collect final answer, write to output.

---

## 9. Excel Tab to Skill Mapping

From [docs/review_checklist.json](docs/review_checklist.json) and the screenshot:


| Excel Tab                | Skill(s) / Subskills                     |
| ------------------------ | ---------------------------------------- |
| Foundation               | foundation_wall, floating_slab, footings |
| Roof & Floor             | roof_floor                               |
| Lintels, Columns, Braces | lintels_columns_braces                   |
| Walls                    | walls                                    |
| LFRS                     | lfrs                                     |
| Pavillion                | pavillion                                |
| Truss Review Letter      | truss_review                             |
| Torque Review Letter     | helical_pile (subset), torque_review     |
| Welding                  | welding                                  |
| RISA & Jabacus Tips      | risa_tips                                |


Phase 1: Implement only `helical_pile`. Phase 2: Add `floating_slab`, `foundation_wall` from Foundation sheet. Phase 3: Add remaining tabs as skills.

---

## 10. Dependencies

Add to project:

- `langchain` (or `langchain-core` + `langchain-openai`)
- `langgraph` (if using graph-based agent)

Existing: `fitz`, `openai`, `skills_prototype` (pdf_tools, etc.).

---

## 11. Suggestions and Improvements

1. **Caching**: Reuse `read_page_vlm` cache (per PDF hash) so repeated runs are fast.
2. **Streaming**: Emit "thinking" and "token" events (like tree_react_agent) for UI feedback.
3. **Skill context enrichment**: When `execute_skill` runs, optionally re-call VLM/OCR for the specific pages to get fresher evidence instead of relying only on selector output.
4. **Structured output**: Use Pydantic models for selector and executor responses to avoid JSON parse errors.
5. **MCP for LangChain docs**: Use `user-docs-langchain` MCP tool `search_docs_by_lang_chain` when implementing to stay aligned with latest `create_agent` API.
6. **Excel sync**: Add a script to regenerate `review_checklist.json` from [Review Checklist (For Co-ops).xlsx](skills mank/Waddel_excel/Review Checklist (For Co-ops).xlsx) when the Excel is updated (e.g. openpyxl or pandas).
7. **Image infrastructure**: Reuse `render_page_to_png_bytes` from [skills_prototype/tools/pdf_tools.py](skills_prototype/tools/pdf_tools.py). Add `render_page_region_to_png_bytes(pdf_bytes, page_number, rect, dpi)` for cropping—PyMuPDF supports `page.get_pixmap(clip=rect)`.
8. **Blur detection**: Optionally add a lightweight blur/quality check (e.g. Laplacian variance) so the agent can be prompted when to call `crop_page_region`, or let the VLM assess image quality in its response.

---

## 12. Implementation Order

1. Create `skills_react/` layout and config.
2. Implement skill registry with `helical_pile` only.
3. Implement `extract_sheet_images` (reuse `render_page_to_png_bytes` from pdf_tools).
4. Implement `crop_page_region` (add `render_page_region_to_png_bytes` with `fitz.Rect` clip).
5. Implement `select_subordinate_skills` (VLM + keyword matching).
6. Implement `execute_skill` (load helicalpile.md, accept sheet images, call vision LLM).
7. Wire LangChain `create_agent` with all four tools and system prompt.
8. Add CLI `run.py` and test with helical pile PDF.
9. Add `floating_slab` to registry and test.
10. Document and add streaming/MCP usage as needed.

