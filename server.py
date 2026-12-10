"""
ZERO preview MCP server (v3, with LIVE feed)

Env vars
  PORT, HOST, PUBLIC_URL          server basics
  MCP_AUTH_TOKEN                  secret for /mcp, /live, /events (header OR ?key=). Unset = no auth (not recommended)
  SITE_DIR                        point this at a PERSISTENT disk (e.g. /var/data/site on Render)
  MAX_HTML_BYTES                  max size for one saved HTML file (default 500000)
  RATE_LIMIT_PER_MIN              requests per IP per minute on /mcp (default 120)
  VERCEL_TOKEN, VERCEL_TEAM_ID    for deploy_to_vercel (team id optional)
  GEMINI_TEXT_MODEL, GEMINI_VIDEO_MODEL, GEMINI_API_VERSION, GEMINI_API_KEY

NEW in v3
  /live?key=TOKEN                 real-time activity page (open in browser tab / iframe)
  /events?key=TOKEN               SSE stream used by the live page
  log_event tool                  Claude calls this to post progress messages
  Every existing tool also auto-logs what it is doing

Setup
  pip install mcp google-genai playwright httpx uvicorn
  playwright install --with-deps chromium
"""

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
from starlette.responses import (
    HTMLResponse,
    PlainTextResponse,
    FileResponse,
    JSONResponse,
    StreamingResponse,
)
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

# Paths that need the token (and rate limit)
GUARDED_PREFIXES = ("/mcp", "/live", "/events")

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("zero-preview")
if not AUTH_TOKEN:
    log.warning("MCP_AUTH_TOKEN is not set: /mcp, /live and /events are OPEN to anyone who knows the URL.")

mcp = FastMCP("zero-preview", host=HOST, port=PORT)

# ---------------------------------------------------------------- live event feed
EVENTS = deque(maxlen=300)  # recent events kept in memory
_event_counter = 0
VALID_STATUS = {"info", "working", "ok", "warn", "error"}


def push_event(text: str, status: str = "info", source: str = "server"):
    """Live feed mein ek event daalta hai. /live page ise turant dikhata hai."""
    global _event_counter
    if status not in VALID_STATUS:
        status = "info"
    _event_counter += 1
    EVENTS.append(
        {
            "id": _event_counter,
            "ts": time.strftime("%H:%M:%S"),
            "status": status,
            "source": source,
            "text": str(text)[:500],
        }
    )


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


# ---------------------------------------------------------------- live feed tools
@mcp.tool()
async def log_event(message: str, status: str = "info") -> str:
    """Live page (/live) par ek progress message dikhata hai. status: info, working, ok, warn, error.
    Har bade step se pehle/baad mein call karo, jaise 'Hero section bana raha hoon' ya 'Mobile layout fix ho gaya'."""
    push_event(message, status, source="claude")
    return f"Logged. Live page: {PUBLIC_URL}/live"


@mcp.tool()
async def live_link() -> str:
    """Live activity page ka link deta hai (token ke saath agar set hai)."""
    key = f"?key={AUTH_TOKEN}" if AUTH_TOKEN else ""
    return f"{PUBLIC_URL}/live{key}"


@mcp.tool()
async def clear_events() -> str:
    """Live page ka purana log saaf karta hai."""
    EVENTS.clear()
    push_event("Log clear kiya gaya", "info")
    return "Live log cleared"


# ---------------------------------------------------------------- file tools
@mcp.tool()
async def save_html(filename: str, content: str) -> str:
    """HTML file save karta hai (purani copy versions mein jaati hai). Preview link milta hai."""
    path = safe_path(filename)
    write_html(path, content)
    push_event(f"{filename} save hui ({len(content.encode('utf-8')) // 1024} KB)", "ok", "server")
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
        push_event(f"{filename} patch fail: text nahi mila", "warn", "server")
        return "find text file mein nahi mila. Pehle read_html se exact text check karo."
    if count > 1 and not replace_all:
        push_event(f"{filename} patch ruka: text {count} jagah mila", "warn", "server")
        return f"find text {count} jagah mila. Zyada context do ya replace_all=true use karo."
    new_text = text.replace(find, replace) if replace_all else text.replace(find, replace, 1)
    write_html(path, new_text)
    push_event(f"{filename} patch hui ({count if replace_all else 1} jagah)", "ok", "server")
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
    push_event(f"{filename} ka purana version wapas aaya", "ok", "server")
    return f"Restored {version}. Preview: {PUBLIC_URL}/view/{filename}"


@mcp.tool()
async def delete_html(filename: str) -> str:
    """HTML file delete karta hai (last version backup mein rehta hai)."""
    path = safe_path(filename)
    snapshot_version(path)
    path.unlink(missing_ok=True)
    push_event(f"{filename} delete hui", "warn", "server")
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
    push_event(f"{filename} ke screenshots le raha hoon ({viewports})", "working", "server")
    try:
        specs = parse_viewports(viewports)
        results = await asyncio.gather(*[take_screenshot(path, w, h, full_page) for _, w, h in specs])
    except Exception as e:
        push_event(f"Screenshot fail: {e}", "error", "server")
        return f"Screenshot fail: {e}"

    out = []
    all_errors = set()
    for (name, w, h), (png, errors) in zip(specs, results):
        out.append(f"{name} ({w}x{h})")
        out.append(Image(data=png, format="png"))
        all_errors.update(errors)
    out.append("Console errors: " + ("\n".join(sorted(all_errors)) if all_errors else "none"))
    if all_errors:
        push_event(f"Screenshots ready, {len(all_errors)} console error mile", "warn", "server")
    else:
        push_event("Screenshots ready, console errors: none", "ok", "server")
    return out


# ---------------------------------------------------------------- gemini tools
@mcp.tool()
async def ask_gemini(task: str, filename: str = "") -> str:
    """Gemini se jawab ya HTML file ka review karwata hai."""
    contents = task
    if filename:
        code = safe_path(filename).read_text(encoding="utf-8")
        contents = f"{task}\n\nHTML code:\n```html\n{code}\n```"
    push_event(f"Gemini se pooch raha hoon: {task[:120]}", "working", "gemini")
    try:
        resp = await asyncio.to_thread(
            get_gemini().models.generate_content, model=TEXT_MODEL, contents=contents
        )
        push_event(f"Gemini ka jawab aa gaya: {(resp.text or '')[:160]}", "ok", "gemini")
        return resp.text
    except Exception as e:
        push_event(f"Gemini fail: {e}", "error", "gemini")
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
    push_event(f"{filename} ka visual review shuru ({viewports})", "working", "gemini")
    try:
        specs = parse_viewports(viewports)
        results = await asyncio.gather(*[take_screenshot(path, w, h, True) for _, w, h in specs])
    except Exception as e:
        push_event(f"Screenshot fail: {e}", "error", "server")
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
    push_event("Screenshots Gemini ko bhej diye, jawab ka intezaar", "working", "gemini")
    try:
        resp = await asyncio.to_thread(
            get_gemini().models.generate_content,
            model=TEXT_MODEL,
            contents=parts,
            config=types.GenerateContentConfig(response_mime_type="application/json"),
        )
        text = (resp.text or "").strip()
        try:
            parsed = json.loads(text)
            if isinstance(parsed, list):
                high = sum(1 for p in parsed if isinstance(p, dict) and p.get("severity") == "high")
                push_event(f"Gemini review done: {len(parsed)} problems ({high} high)", "ok", "gemini")
            else:
                push_event("Gemini review done", "ok", "gemini")
            return json.dumps(parsed, indent=2, ensure_ascii=False)
        except json.JSONDecodeError:
            push_event("Gemini ne valid JSON nahi diya, raw text wapas", "warn", "gemini")
            return text  # model ne valid JSON nahi diya, raw text wapas
    except Exception as e:
        push_event(f"Gemini fail: {e}", "error", "gemini")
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
    push_event(f"Video bana raha hoon: {prompt[:120]}", "working", "gemini")
    try:
        interaction = await asyncio.to_thread(
            get_gemini().interactions.create,
            model=VIDEO_MODEL,
            input=prompt,
            response_format={"type": "video", "aspect_ratio": aspect_ratio, "resolution": resolution},
        )
    except Exception as e:
        push_event(f"Video fail: {e}", "error", "gemini")
        return f"Video fail ({VIDEO_MODEL}, {API_VERSION}): {e}"

    video = getattr(interaction, "output_video", None)
    if video is None or not getattr(video, "data", None):
        push_event("Video data nahi mila", "error", "gemini")
        return f"Video data nahi mila. Raw response: {interaction}"

    data = video.data
    path.write_bytes(data if isinstance(data, bytes) else base64.b64decode(data))
    push_event(f"Video ready: {path.name}", "ok", "gemini")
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

    push_event(f"{filename} Vercel par deploy ho rahi hai ({project_name})", "working", "vercel")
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
        push_event(f"Vercel request fail: {e}", "error", "vercel")
        return f"Vercel request fail: {e}"

    if r.status_code >= 300:
        push_event(f"Vercel error {r.status_code}", "error", "vercel")
        return f"Vercel error {r.status_code}: {r.text[:500]}"
    d = r.json()
    push_event(f"Deployed: https://{d.get('url')}", "ok", "vercel")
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


# ---------------------------------------------------------------- live feed routes (token protected)
LIVE_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>ZERO Live</title>
<style>
  :root { --bg:#0b0d12; --card:#141824; --line:#232a3b; --text:#e8ecf5; --mute:#8993a8;
          --info:#6ea8fe; --working:#f5b94a; --ok:#3ddc97; --warn:#ff9f5a; --error:#ff5d6c; }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body { background: var(--bg); color: var(--text); font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
         min-height: 100vh; padding: 14px; }
  header { display: flex; align-items: center; justify-content: space-between; margin-bottom: 14px; }
  h1 { font-size: 17px; letter-spacing: 1px; }
  .conn { display: flex; align-items: center; gap: 8px; font-size: 12px; color: var(--mute); }
  .dot { width: 9px; height: 9px; border-radius: 50%; background: var(--error); }
  .dot.on { background: var(--ok); animation: pulse 1.6s infinite; }
  @keyframes pulse { 0%{box-shadow:0 0 0 0 rgba(61,220,151,.5)} 70%{box-shadow:0 0 0 8px rgba(61,220,151,0)} 100%{box-shadow:0 0 0 0 rgba(61,220,151,0)} }
  #feed { display: flex; flex-direction: column; gap: 8px; }
  .item { background: var(--card); border: 1px solid var(--line); border-left: 4px solid var(--info);
          border-radius: 10px; padding: 10px 12px; animation: slide .25s ease-out; }
  @keyframes slide { from { opacity: 0; transform: translateY(-8px); } to { opacity: 1; transform: none; } }
  .item.working { border-left-color: var(--working); }
  .item.ok { border-left-color: var(--ok); }
  .item.warn { border-left-color: var(--warn); }
  .item.error { border-left-color: var(--error); }
  .meta { display: flex; gap: 8px; align-items: center; font-size: 11px; color: var(--mute); margin-bottom: 4px; }
  .tag { padding: 1px 7px; border-radius: 99px; background: #1d2435; text-transform: uppercase; letter-spacing: .5px; }
  .text { font-size: 14px; line-height: 1.4; word-break: break-word; }
  .empty { color: var(--mute); text-align: center; padding: 40px 10px; font-size: 14px; }
</style>
</head>
<body>
<header>
  <h1>ZERO LIVE</h1>
  <div class="conn"><span class="dot" id="dot"></span><span id="state">connecting...</span></div>
</header>
<div id="feed"><div class="empty" id="empty">Abhi koi activity nahi. Claude ko kaam do, yahan live dikhega.</div></div>
<script>
  var params = new URLSearchParams(location.search);
  var key = params.get("key") || "";
  var feed = document.getElementById("feed");
  var empty = document.getElementById("empty");
  var dot = document.getElementById("dot");
  var stateEl = document.getElementById("state");
  var seen = {};

  function add(ev) {
    if (seen[ev.id]) return;
    seen[ev.id] = true;
    if (empty) { empty.remove(); empty = null; }
    var item = document.createElement("div");
    item.className = "item " + ev.status;
    var meta = document.createElement("div");
    meta.className = "meta";
    var tag = document.createElement("span");
    tag.className = "tag";
    tag.textContent = ev.source;
    var ts = document.createElement("span");
    ts.textContent = ev.ts;
    meta.appendChild(tag);
    meta.appendChild(ts);
    var text = document.createElement("div");
    text.className = "text";
    text.textContent = ev.text;
    item.appendChild(meta);
    item.appendChild(text);
    feed.insertBefore(item, feed.firstChild);
    while (feed.children.length > 200) feed.removeChild(feed.lastChild);
  }

  function connect() {
    var url = "/events" + (key ? "?key=" + encodeURIComponent(key) : "");
    var es = new EventSource(url);
    es.onopen = function () { dot.className = "dot on"; stateEl.textContent = "live"; };
    es.onmessage = function (e) {
      try { add(JSON.parse(e.data)); } catch (err) {}
    };
    es.onerror = function () {
      dot.className = "dot";
      stateEl.textContent = "reconnecting...";
    };
  }
  connect();
</script>
</body>
</html>
"""


@mcp.custom_route("/live", methods=["GET"])
async def live_page(request):
    return HTMLResponse(LIVE_PAGE)


@mcp.custom_route("/events", methods=["GET"])
async def events_stream(request):
    # Reconnect par browser Last-Event-ID bhejta hai, taaki missed events mil jaayein
    try:
        last_id = int(request.headers.get("last-event-id") or request.query_params.get("last") or 0)
    except ValueError:
        last_id = 0

    async def gen():
        nonlocal last_id
        yield "retry: 1000\n\n"
        idle = 0.0
        while True:
            if await request.is_disconnected():
                break
            sent = False
            for ev in list(EVENTS):
                if ev["id"] > last_id:
                    last_id = ev["id"]
                    yield f"id: {ev['id']}\ndata: {json.dumps(ev, ensure_ascii=False)}\n\n"
                    sent = True
            if sent:
                idle = 0.0
            else:
                idle += 0.5
                if idle >= 15:  # keep-alive taaki proxy connection band na kare
                    yield ": ping\n\n"
                    idle = 0.0
            await asyncio.sleep(0.5)

    return StreamingResponse(
        gen(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no", "Connection": "keep-alive"},
    )


# ---------------------------------------------------------------- auth + rate limit (pure ASGI)
class GuardMiddleware:
    """/mcp, /live aur /events ko token (Authorization: Bearer ... ya ?key=...) se bachata hai.
    Rate limit sirf /mcp par lagti hai. /view, /video aur / public rehte hain taaki preview links khul sakein."""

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
        if scope["type"] == "http" and scope["path"].startswith(GUARDED_PREFIXES):
            if not self._authorized(scope):
                resp = JSONResponse({"error": "unauthorized"}, status_code=401)
                return await resp(scope, receive, send)

            if scope["path"].startswith("/mcp"):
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
