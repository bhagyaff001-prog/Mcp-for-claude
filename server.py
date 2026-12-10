import os
import re
import json
import time
import hmac
import base64
import shutil
import asyncio
import logging
from collections import defaultdict, deque
from pathlib import Path
from urllib.parse import parse_qs

import httpx
import uvicorn
from starlette.responses import HTMLResponse, PlainTextResponse, FileResponse, JSONResponse
from mcp.server.fastmcp import FastMCP, Image
from google import genai
from google.genai import types
from playwright.async_api import async_playwright

# ---------------------------------------------------------------- config
PORT = int(os.environ.get("PORT", 8000))
HOST = os.environ.get("HOST", "0.0.0.0")
PUBLIC_URL = os.environ.get("PUBLIC_URL", "").rstrip("/")
TEXT_MODEL = os.environ.get("GEMINI_TEXT_MODEL", "gemini-3.5-flash-lite")
VIDEO_MODEL = os.environ.get("GEMINI_VIDEO_MODEL", "gemini-omni-1.1-flash")
API_VERSION = os.environ.get("GEMINI_API_VERSION", "v1beta")
AUTH_TOKEN = os.environ.get("MCP_AUTH_TOKEN", "")
MAX_HTML_BYTES = int(os.environ.get("MAX_HTML_BYTES", 500_000))
RATE_LIMIT = int(os.environ.get("RATE_LIMIT_PER_MIN", 120))
VERCEL_TOKEN = os.environ.get("VERCEL_TOKEN", "")
VERCEL_TEAM_ID = os.environ.get("VERCEL_TEAM_ID", "")

SITE_DIR = Path(os.environ.get("SITE_DIR", Path(__file__).parent / "site"))
SITE_DIR.mkdir(parents=True, exist_ok=True)
VERSIONS_DIR = SITE_DIR / ".versions"
VERSIONS_DIR.mkdir(parents=True, exist_ok=True)
MAX_VERSIONS_PER_FILE = 20

VIEWPORTS = {
    "mobile": (390, 844),
    "tablet": (820, 1180),
    "desktop": (1440, 900),
}

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("zero-preview")
if not AUTH_TOKEN:
    log.warning("MCP_AUTH_TOKEN is not set: /mcp is OPEN to anyone who knows the URL.")

mcp = FastMCP("zero-preview", host=HOST, port=PORT)

# ---------------------------------------------------------------- helpers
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


def check_size(content: str):
    size = len(content.encode("utf-8"))
    if size > MAX_HTML_BYTES:
        raise ValueError(f"File too large: {size} bytes (limit {MAX_HTML_BYTES})")


def snapshot_version(path: Path):
    """Purani copy .versions mein rakhta hai (overwrite/patch se pehle)."""
    if not path.exists():
        return
    ts = time.strftime("%Y%m%d-%H%M%S")
    shutil.copy2(path, VERSIONS_DIR / f"{path.stem}__{ts}{path.suffix}")
    old = sorted(VERSIONS_DIR.glob(f"{path.stem}__*{path.suffix}"))
    for f in old[:-MAX_VERSIONS_PER_FILE]:
        f.unlink(missing_ok=True)


def write_html(path: Path, content: str):
    check_size(content)
    snapshot_version(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(content, encoding="utf-8")
    tmp.replace(path)  # atomic write


def parse_viewports(spec: str):
    out = []
    for item in [s.strip().lower() for s in spec.split(",") if s.strip()]:
        if item in VIEWPORTS:
            out.append((item, *VIEWPORTS[item]))
        elif re.fullmatch(r"\d{2,4}x\d{2,4}", item):
            w, h = item.split("x")
            out.append((item, int(w), int(h)))
        else:
            raise ValueError(f"Unknown viewport '{item}'. Use mobile, tablet, desktop or WxH like 600x800")
    if not out:
        raise ValueError("No viewports given")
    return out[:4]


# ---------------------------------------------------------------- shared browser
_pw = None
_browser = None
_browser_lock = asyncio.Lock()
_shot_sem = asyncio.Semaphore(3)  # max parallel screenshots


async def get_browser():
    global _pw, _browser
    async with _browser_lock:
        if _browser is None or not _browser.is_connected():
            if _pw is None:
                _pw = await async_playwright().start()
            _browser = await _pw.chromium.launch(args=["--no-sandbox"])
            log.info("Chromium launched")
        return _browser


async def take_screenshot(path: Path, width: int = 390, height: int = 844, full_page: bool = True):
    errors = []
    async with _shot_sem:
        browser = await get_browser()
        context = await browser.new_context(viewport={"width": width, "height": height})
        try:
            page = await context.new_page()
            page.on("console", lambda m: errors.append(f"{m.type}: {m.text}") if m.type == "error" else None)
            page.on("pageerror", lambda e: errors.append(f"pageerror: {e}"))
            await page.goto(path.as_uri(), wait_until="load", timeout=15_000)
            png = await page.screenshot(full_page=full_page, timeout=15_000)
        finally:
            await context.close()
    return png, errors


# ---------------------------------------------------------------- file tools
@mcp.tool()
async def save_html(filename: str, content: str) -> str:
    """HTML file save karta hai (purani copy versions mein jaati hai). Preview link milta hai."""
    path = safe_path(filename)
    write_html(path, content)
    return f"Saved. Preview: {PUBLIC_URL}/view/{filename}"


@mcp.tool()
async def patch_html(filename: str, find: str, replace: str, replace_all: bool = False) -> str:
    """Saved HTML mein sirf ek hissa badalta hai (find -> replace), poori file dobara bhejne ki zaroorat nahi."""
    path = safe_path(filename)
    if not path.exists():
        return f"File nahi mili: {filename}"
    if not find:
        return "find khali nahi ho sakta"
    text = path.read_text(encoding="utf-8")
    count = text.count(find)
    if count == 0:
        return "find text file mein nahi mila. Pehle read_html se exact text check karo."
    if count > 1 and not replace_all:
        return f"find text {count} jagah mila. Zyada context do ya replace_all=true use karo."
    new_text = text.replace(find, replace) if replace_all else text.replace(find, replace, 1)
    write_html(path, new_text)
    return f"Patched {count if replace_all else 1} place(s). Preview: {PUBLIC_URL}/view/{filename}"


@mcp.tool()
async def list_html() -> list[str]:
    """Saved HTML files ki list deta hai."""
    return sorted(p.name for p in SITE_DIR.glob("*.htm*"))


@mcp.tool()
async def read_html(filename: str) -> str:
    """Saved HTML file ka content padhta hai."""
    return safe_path(filename).read_text(encoding="utf-8")


@mcp.tool()
async def preview_link(filename: str) -> str:
    """Browser mein preview karne ka link deta hai."""
    safe_path(filename)
    return f"{PUBLIC_URL}/view/{filename}"


@mcp.tool()
async def list_versions(filename: str) -> list[str]:
    """Ek file ke purane versions ki list (newest last)."""
    path = safe_path(filename)
    return [f.name for f in sorted(VERSIONS_DIR.glob(f"{path.stem}__*{path.suffix}"))]


@mcp.tool()
async def restore_version(filename: str, version: str) -> str:
    """Purana version wapas laata hai. version = list_versions se mila naam."""
    path = safe_path(filename)
    if not re.fullmatch(r"[A-Za-z0-9_\-]+__\d{8}-\d{6}\.html?", version):
        return "Invalid version name"
    src = VERSIONS_DIR / version
    if not src.exists() or not version.startswith(path.stem + "__"):
        return "Version nahi mila"
    write_html(path, src.read_text(encoding="utf-8"))
    return f"Restored {version}. Preview: {PUBLIC_URL}/view/{filename}"


@mcp.tool()
async def delete_html(filename: str) -> str:
    """HTML file delete karta hai (last version backup mein rehta hai)."""
    path = safe_path(filename)
    snapshot_version(path)
    path.unlink(missing_ok=True)
    return f"Deleted {filename}"


# ---------------------------------------------------------------- screenshots
@mcp.tool()
async def screenshot_html(
    filename: str,
    viewports: str = "mobile",
    full_page: bool = True,
):
    """HTML file ke screenshots + console errors. viewports: comma list of mobile,tablet,desktop ya WxH (max 4)."""
    path = safe_path(filename)
    if not path.exists():
        return f"File nahi mili: {filename}"
    try:
        specs = parse_viewports(viewports)
        results = await asyncio.gather(*[take_screenshot(path, w, h, full_page) for _, w, h in specs])
    except Exception as e:
        return f"Screenshot fail: {e}"

    out = []
    all_errors = set()
    for (name, w, h), (png, errors) in zip(specs, results):
        out.append(f"{name} ({w}x{h})")
        out.append(Image(data=png, format="png"))
        all_errors.update(errors)
    out.append("Console errors: " + ("\n".join(sorted(all_errors)) if all_errors else "none"))
    return out


# ---------------------------------------------------------------- gemini tools
@mcp.tool()
async def ask_gemini(task: str, filename: str = "") -> str:
    """Gemini se jawab ya HTML file ka review karwata hai."""
    contents = task
    if filename:
        code = safe_path(filename).read_text(encoding="utf-8")
        contents = f"{task}\n\nHTML code:\n```html\n{code}\n```"
    try:
        resp = await asyncio.to_thread(
            get_gemini().models.generate_content, model=TEXT_MODEL, contents=contents
        )
        return resp.text
    except Exception as e:
        return f"Gemini fail ({TEXT_MODEL}): {e}"


@mcp.tool()
async def review_visual(
    filename: str,
    task: str = "Find visual, layout and accessibility problems on this page.",
    viewports: str = "mobile,desktop",
) -> str:
    """Screenshots + code Gemini ko bhejta hai. JSON list deta hai: severity, viewport, selector, problem, css_fix."""
    path = safe_path(filename)
    if not path.exists():
        return f"File nahi mili: {filename}"
    try:
        specs = parse_viewports(viewports)
        results = await asyncio.gather(*[take_screenshot(path, w, h, True) for _, w, h in specs])
    except Exception as e:
        return f"Screenshot fail: {e}"

    errors = sorted({e for _, errs in results for e in errs})
    code = path.read_text(encoding="utf-8")
    labels = ", ".join(f"image {i + 1} = {name} ({w}x{h})" for i, (name, w, h) in enumerate(specs))
    prompt = (
        f"{task}\n\nImages in order: {labels}.\nConsole errors: {errors or 'none'}\n\n"
        "Return ONLY a JSON array (no markdown). Each item must have: "
        '"severity" (high|medium|low), "viewport", "selector" (CSS selector in the code), '
        '"problem" (one sentence), "css_fix" (exact CSS or HTML change). '
        "Only include real problems you can see or verify in the code. Max 8 items.\n\n"
        f"HTML code:\n```html\n{code}\n```"
    )
    parts = [types.Part.from_bytes(data=png, mime_type="image/png") for png, _ in results] + [prompt]
    try:
        resp = await asyncio.to_thread(
            get_gemini().models.generate_content,
            model=TEXT_MODEL,
            contents=parts,
            config=types.GenerateContentConfig(response_mime_type="application/json"),
        )
        text = (resp.text or "").strip()
        try:
            return json.dumps(json.loads(text), indent=2, ensure_ascii=False)
        except json.JSONDecodeError:
            return text  # model ne valid JSON nahi diya, raw text wapas
    except Exception as e:
        return f"Gemini fail ({TEXT_MODEL}): {e}"


@mcp.tool()
async def list_models() -> list[str]:
    """API key se available Gemini models ki list deta hai (sahi model name check karne ke liye)."""
    try:
        models = await asyncio.to_thread(lambda: list(get_gemini().models.list()))
        return sorted(m.name for m in models)
    except Exception as e:
        return [f"List fail: {e}"]


@mcp.tool()
async def generate_video(prompt: str, filename: str = "video.mp4", aspect_ratio: str = "16:9", resolution: str = "720p") -> str:
    """Gemini Omni se video banata hai aur preview link deta hai."""
    path = safe_video(filename)
    try:
        interaction = await asyncio.to_thread(
            get_gemini().interactions.create,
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


# ---------------------------------------------------------------- vercel
@mcp.tool()
async def deploy_to_vercel(filename: str, project_name: str = "zero-site", production: bool = True) -> str:
    """Saved HTML file ko Vercel par deploy karta hai (index.html ban kar). VERCEL_TOKEN env zaroori hai."""
    if not VERCEL_TOKEN:
        return "VERCEL_TOKEN env var set nahi hai. Vercel dashboard se token banao aur server mein set karo."
    if not re.fullmatch(r"[a-z0-9][a-z0-9\-]{0,98}", project_name):
        return "project_name sirf lowercase letters, numbers aur - ho sakta hai"
    path = safe_path(filename)
    if not path.exists():
        return f"File nahi mili: {filename}"

    body = {
        "name": project_name,
        "files": [{"file": "index.html", "data": path.read_text(encoding="utf-8"), "encoding": "utf-8"}],
        "projectSettings": {"framework": None},
    }
    if production:
        body["target"] = "production"
    params = {"teamId": VERCEL_TEAM_ID} if VERCEL_TEAM_ID else None

    try:
        async with httpx.AsyncClient(timeout=60) as client:
            r = await client.post(
                "https://api.vercel.com/v13/deployments",
                headers={"Authorization": f"Bearer {VERCEL_TOKEN}"},
                params=params,
                json=body,
            )
    except Exception as e:
        return f"Vercel request fail: {e}"

    if r.status_code >= 300:
        return f"Vercel error {r.status_code}: {r.text[:500]}"
    d = r.json()
    return (
        f"Deployed ({d.get('readyState', 'unknown')}): https://{d.get('url')}\n"
        "Note: Vercel Deployment Protection ho to link login maangega; project settings mein band kar sakte ho."
    )


# ---------------------------------------------------------------- public routes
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


# ---------------------------------------------------------------- auth + rate limit (pure ASGI)
class GuardMiddleware:
    """/mcp ko token (Authorization: Bearer ... ya ?key=...) aur rate limit se bachata hai.
    /view, /video aur / public rehte hain taaki preview links browser mein khul sakein."""

    def __init__(self, app):
        self.app = app
        self.hits = defaultdict(deque)

    def _client_ip(self, scope):
        for k, v in scope.get("headers", []):
            if k == b"x-forwarded-for":
                return v.decode().split(",")[0].strip()
        client = scope.get("client")
        return client[0] if client else "unknown"

    def _authorized(self, scope):
        if not AUTH_TOKEN:
            return True
        supplied = ""
        for k, v in scope.get("headers", []):
            if k == b"authorization":
                val = v.decode()
                if val.lower().startswith("bearer "):
                    supplied = val[7:].strip()
        if not supplied:
            qs = parse_qs(scope.get("query_string", b"").decode())
            supplied = (qs.get("key") or [""])[0]
        return hmac.compare_digest(supplied.encode(), AUTH_TOKEN.encode())

    async def __call__(self, scope, receive, send):
        if scope["type"] == "http" and scope["path"].startswith("/mcp"):
            if not self._authorized(scope):
                resp = JSONResponse({"error": "unauthorized"}, status_code=401)
                return await resp(scope, receive, send)

            now = time.time()
            q = self.hits[self._client_ip(scope)]
            while q and now - q[0] > 60:
                q.popleft()
            if len(q) >= RATE_LIMIT:
                resp = JSONResponse({"error": "rate limit exceeded"}, status_code=429)
                return await resp(scope, receive, send)
            q.append(now)
        await self.app(scope, receive, send)


if __name__ == "__main__":
    app = GuardMiddleware(mcp.streamable_http_app())
    uvicorn.run(app, host=HOST, port=PORT)
            
