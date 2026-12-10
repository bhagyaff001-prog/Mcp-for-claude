import os
import re
import base64
import asyncio
from pathlib import Path

from starlette.responses import HTMLResponse, PlainTextResponse, FileResponse
from mcp.server.fastmcp import FastMCP, Image
from google import genai
from google.genai import types

PORT = int(os.environ.get("PORT", 8000))
HOST = os.environ.get("HOST", "0.0.0.0")
PUBLIC_URL = os.environ.get("PUBLIC_URL", "").rstrip("/")
TEXT_MODEL = os.environ.get("GEMINI_TEXT_MODEL", "gemini-3.5-flash-lite")
VIDEO_MODEL = os.environ.get("GEMINI_VIDEO_MODEL", "gemini-omni-1.1-flash")
API_VERSION = os.environ.get("GEMINI_API_VERSION", "v1beta")
SITE_DIR = Path(os.environ.get("SITE_DIR", Path(__file__).parent / "site"))
SITE_DIR.mkdir(parents=True, exist_ok=True)

mcp = FastMCP("zero-preview", host=HOST, port=PORT)

_gemini_client = None


def get_gemini():
    # Client ek baar banega aur reuse hoga; interactions API ke liye v1beta zaroori hai
    global _gemini_client
    if _gemini_client is None:
        _gemini_client = genai.Client(http_options={"api_version": API_VERSION})
    return _gemini_client


def safe_path(name: str) -> Path:
    if not re.fullmatch(r"[A-Za-z0-9_\-]+\.html?", name):
        raise ValueError("Filename sirf letters, numbers, - _ aur .html ho sakta hai")
    return SITE_DIR / name


def safe_video(name: str) -> Path:
    if not re.fullmatch(r"[A-Za-z0-9_\-]+\.mp4", name):
        raise ValueError("Video filename sirf letters, numbers, - _ aur .mp4 ho sakta hai")
    return SITE_DIR / name


def take_screenshot(path: Path, width: int = 390, height: int = 844):
    # Sync Playwright asyncio loop ke andar nahi chal sakta, isliye ise
    # asyncio.to_thread() ke through alag worker thread mein chalaya jata hai.
    from playwright.sync_api import sync_playwright

    errors = []
    with sync_playwright() as p:
        browser = p.chromium.launch(args=["--no-sandbox"])
        page = browser.new_page(viewport={"width": width, "height": height})
        page.on("console", lambda m: errors.append(f"{m.type}: {m.text}") if m.type == "error" else None)
        page.on("pageerror", lambda e: errors.append(f"pageerror: {e}"))
        page.goto(path.as_uri(), wait_until="load")
        png = page.screenshot(full_page=True)
        browser.close()
    return png, errors


@mcp.tool()
def save_html(filename: str, content: str) -> str:
    """HTML file save karta hai. Save ke baad preview link milta hai."""
    path = safe_path(filename)
    path.write_text(content, encoding="utf-8")
    return f"Saved. Preview: {PUBLIC_URL}/view/{filename}"


@mcp.tool()
def list_html() -> list[str]:
    """Saved HTML files ki list deta hai."""
    return sorted(p.name for p in SITE_DIR.glob("*.htm*"))


@mcp.tool()
def read_html(filename: str) -> str:
    """Saved HTML file ka content padhta hai."""
    return safe_path(filename).read_text(encoding="utf-8")


@mcp.tool()
def preview_link(filename: str) -> str:
    """Browser mein preview karne ka link deta hai."""
    safe_path(filename)
    return f"{PUBLIC_URL}/view/{filename}"


@mcp.tool()
def delete_html(filename: str) -> str:
    """HTML file delete karta hai."""
    safe_path(filename).unlink(missing_ok=True)
    return f"Deleted {filename}"


@mcp.tool()
async def screenshot_html(filename: str, width: int = 390, height: int = 844):
    """HTML file ka screenshot aur console errors deta hai."""
    path = safe_path(filename)
    if not path.exists():
        return f"File nahi mili: {filename}"
    try:
        png, errors = await asyncio.to_thread(take_screenshot, path, width, height)
    except Exception as e:
        return f"Screenshot fail: {e}"
    return [Image(data=png, format="png"), "Console errors: " + ("\n".join(errors) if errors else "none")]


@mcp.tool()
def ask_gemini(task: str, filename: str = "") -> str:
    """Gemini se jawab ya HTML file ka review karwata hai."""
    contents = task
    if filename:
        code = safe_path(filename).read_text(encoding="utf-8")
        contents = f"{task}\n\nHTML code:\n```html\n{code}\n```"
    try:
        resp = get_gemini().models.generate_content(model=TEXT_MODEL, contents=contents)
        return resp.text
    except Exception as e:
        return f"Gemini fail ({TEXT_MODEL}): {e}"


@mcp.tool()
async def review_visual(filename: str, task: str = "Is page mein visual errors dhoondho aur exact fix batao.") -> str:
    """Screenshot aur code dono Gemini ko bhejta hai, jo visual errors aur fixes batata hai."""
    path = safe_path(filename)
    if not path.exists():
        return f"File nahi mili: {filename}"
    try:
        png, errors = await asyncio.to_thread(take_screenshot, path)
    except Exception as e:
        return f"Screenshot fail: {e}"
    code = path.read_text(encoding="utf-8")
    prompt = f"{task}\n\nConsole errors: {errors or 'none'}\n\nHTML code:\n```html\n{code}\n```"
    try:
        resp = await asyncio.to_thread(
            get_gemini().models.generate_content,
            model=TEXT_MODEL,
            contents=[types.Part.from_bytes(data=png, mime_type="image/png"), prompt],
        )
        return resp.text
    except Exception as e:
        return f"Gemini fail ({TEXT_MODEL}): {e}"


@mcp.tool()
def list_models() -> list[str]:
    """API key se available Gemini models ki list deta hai (sahi model name check karne ke liye)."""
    try:
        return sorted(m.name for m in get_gemini().models.list())
    except Exception as e:
        return [f"List fail: {e}"]


@mcp.tool()
def generate_video(prompt: str, filename: str = "video.mp4", aspect_ratio: str = "16:9", resolution: str = "720p") -> str:
    """Gemini Omni se video banata hai aur preview link deta hai."""
    path = safe_video(filename)
    try:
        interaction = get_gemini().interactions.create(
            model=VIDEO_MODEL,
            input=prompt,
            response_format={"type": "video", "aspect_ratio": aspect_ratio, "resolution": resolution},
        )
    except Exception as e:
        return f"Video fail ({VIDEO_MODEL}, {API_VERSION}): {e}"

    video = getattr(interaction, "output_video", None)
    if video is None or not getattr(video, "data", None):
        return f"Video data nahi mila. Raw response: {interaction}"

    data = video.data
    path.write_bytes(data if isinstance(data, bytes) else base64.b64decode(data))
    return f"Video ready: {PUBLIC_URL}/video/{path.name}"


@mcp.custom_route("/view/{filename}", methods=["GET"])
async def view(request):
    try:
        path = safe_path(request.path_params["filename"])
    except ValueError:
        return PlainTextResponse("Invalid filename", status_code=400)
    if not path.exists():
        return PlainTextResponse("Not found", status_code=404)
    return HTMLResponse(path.read_text(encoding="utf-8"))


@mcp.custom_route("/video/{filename}", methods=["GET"])
async def video(request):
    try:
        path = safe_video(request.path_params["filename"])
    except ValueError:
        return PlainTextResponse("Invalid filename", status_code=400)
    if not path.exists():
        return PlainTextResponse("Not found", status_code=404)
    return FileResponse(path, media_type="video/mp4")


@mcp.custom_route("/", methods=["GET"])
async def home(request):
    return PlainTextResponse(f"ZERO preview server running | video={VIDEO_MODEL} | api={API_VERSION}")


if __name__ == "__main__":
    mcp.run(transport="streamable-http")
    
