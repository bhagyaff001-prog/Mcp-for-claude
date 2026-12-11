"""
ZeroEye preview MCP server (v4.1)

Env vars
  PORT, HOST, PUBLIC_URL (default: RENDER_EXTERNAL_URL)
  MCP_AUTH_TOKEN        REQUIRED. Header (Authorization: Bearer / X-API-Key). URL mein token nahi jata.
  OAUTH_SECRET          OAuth access token sign karne ki key (default: MCP_AUTH_TOKEN)
  OAUTH_CLIENT_ID       Claude connector ka client ID (default: zeroeye-claude)
  WEBSITE_LOGIN_URL     Login page (Vercel link)
  WEBSITE_CALLBACK_SECRET  Login page aur server ke beech shared secret
  ALLOW_NO_AUTH=1       sirf local testing ke liye
  SITE_DIR              persistent disk path (Render paid disk: /var/data/site)
  MAX_HTML_BYTES, RATE_LIMIT_PER_MIN, BROWSER_IDLE_SECS, CARD_TOKEN_TTL
  VERCEL_TOKEN, VERCEL_TEAM_ID
  GEMINI_API_KEY, GEMINI_TEXT_MODEL, GEMINI_VIDEO_MODEL, GEMINI_API_VERSION
  PLAYWRIGHT_BROWSERS_PATH=0   (build command ke saath same rakho)

NEW in v4
  * Har tool call ek live "pop-up card" banata hai (/live, /card, aur MCP Apps iframe)
  * Card token: chhota, expiry wala token (main token URL mein nahi jata)
  * Main token logs mein nahi aata (access_log band)
  * health tool, /healthz, rename_html, search_html, list_videos, delete_video
  * restore_version("latest"), microsecond version names, Gemini retry,
    browser idle-close, deploy default = preview (production=False)
"""

import os
import re
import json
import time
import hmac
import secrets
import base64
import shutil
import asyncio
import inspect
import logging
import functools
import contextvars
from collections import defaultdict, deque
from pathlib import Path
from urllib.parse import parse_qs, urlencode
from hashlib import sha256
from typing import Optional

import httpx
import uvicorn
from starlette.responses import (
    HTMLResponse,
    FileResponse,
    JSONResponse,
    RedirectResponse,
    StreamingResponse,
)
from mcp.server.fastmcp import FastMCP, Image
from google import genai
from google.genai import types
from playwright.async_api import async_playwright

# ---------------------------------------------------------------- config
VERSION = "4.1"
PORT = int(os.environ.get("PORT", 8000))
HOST = os.environ.get("HOST", "0.0.0.0")
PUBLIC_URL = (os.environ.get("PUBLIC_URL") or os.environ.get("RENDER_EXTERNAL_URL", "")).rstrip("/")
TEXT_MODEL = os.environ.get("GEMINI_TEXT_MODEL", "gemini-3.5-flash-lite")
VIDEO_MODEL = os.environ.get("GEMINI_VIDEO_MODEL", "gemini-omni-1.2-flash")
API_VERSION = os.environ.get("GEMINI_API_VERSION", "v1beta")
AUTH_TOKEN = os.environ.get("MCP_AUTH_TOKEN", "")
MAX_HTML_BYTES = int(os.environ.get("MAX_HTML_BYTES", 500_000))
RATE_LIMIT = int(os.environ.get("RATE_LIMIT_PER_MIN", 120))
BROWSER_IDLE_SECS = int(os.environ.get("BROWSER_IDLE_SECS", 120))
CARD_TOKEN_TTL = int(os.environ.get("CARD_TOKEN_TTL", 12 * 3600))
VERCEL_TOKEN = os.environ.get("VERCEL_TOKEN", "")
VERCEL_TEAM_ID = os.environ.get("VERCEL_TEAM_ID", "")

# OAuth (Claude connector login)
OAUTH_SECRET = os.environ.get("OAUTH_SECRET") or AUTH_TOKEN
OAUTH_CLIENT_ID = os.environ.get("OAUTH_CLIENT_ID", "zeroeye-claude")
WEBSITE_LOGIN_URL = os.environ.get(
    "WEBSITE_LOGIN_URL",
    "https://zeroeye-login-devloperbhagya10-5810s-projects.vercel.app/",
)
WEBSITE_CALLBACK_SECRET = os.environ.get("WEBSITE_CALLBACK_SECRET", "")
ALLOWED_REDIRECTS = {
    "https://claude.ai/api/mcp/auth_callback",
    "https://claude.com/api/mcp/auth_callback",
}
ACCESS_TTL = 30 * 24 * 3600

SITE_DIR = Path(os.environ.get("SITE_DIR", Path(__file__).parent / "site"))
SITE_DIR.mkdir(parents=True, exist_ok=True)
VERSIONS_DIR = SITE_DIR / ".versions"
VERSIONS_DIR.mkdir(parents=True, exist_ok=True)
MAX_VERSIONS_PER_FILE = 20

VIEWPORTS = {"mobile": (390, 844), "tablet": (820, 1180), "desktop": (1440, 900)}
GUARDED_PREFIXES = ("/mcp", "/live", "/events", "/card")
UI_URI = "ui://zeroeye/card"

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("zero-preview")

if not AUTH_TOKEN and os.environ.get("ALLOW_NO_AUTH") != "1":
    raise SystemExit("MCP_AUTH_TOKEN set karo (ya local test ke liye ALLOW_NO_AUTH=1).")

mcp = FastMCP("zero-preview", host=HOST, port=PORT)

# ---------------------------------------------------------------- card tokens (short-lived, read-only)
def make_card_token(ttl: int = CARD_TOKEN_TTL) -> str:
    exp = int(time.time()) + ttl
    sig = hmac.new(AUTH_TOKEN.encode(), f"card:{exp}".encode(), "sha256").hexdigest()[:32]
    return f"{exp}.{sig}"


def verify_card_token(t: str) -> bool:
    try:
        exp_s, sig = t.split(".", 1)
        exp = int(exp_s)
    except Exception:
        return False
    if exp < time.time():
        return False
    good = hmac.new(AUTH_TOKEN.encode(), f"card:{exp}".encode(), "sha256").hexdigest()[:32]
    return hmac.compare_digest(sig, good)


# ---------------------------------------------------------------- live event feed (pop-up cards)
EVENTS = deque(maxlen=300)
_seq = 0
_run_counter = 0
_current_run: contextvars.ContextVar = contextvars.ContextVar("current_run", default=None)
_run_title: dict = {}
_last_note: dict = {}
VALID_STATUS = {"info", "working", "ok", "warn", "error"}


def push_event(text, status="info", source="server", run="auto", title=None, clear=False):
    """Card banata/update karta hai. run='auto' => abhi chal rahe tool ka card update hota hai."""
    global _seq
    if clear:
        EVENTS.clear()
        _seq += 1
        EVENTS.append({"seq": _seq, "clear": True})
        return
    if status not in VALID_STATUS:
        status = "info"
    if run == "auto":
        run = _current_run.get()
    if run:
        if title:
            _run_title[run] = title
        title = title or _run_title.get(run)
        _last_note[run] = str(text)
        if len(_run_title) > 500:
            for k in list(_run_title)[:200]:
                _run_title.pop(k, None)
                _last_note.pop(k, None)
    _seq += 1
    EVENTS.append(
        {
            "seq": _seq,
            "run": run,
            "title": title,
            "ts": time.strftime("%H:%M:%S"),
            "status": status,
            "source": source,
            "text": str(text)[:500],
        }
    )


def note(text, status="working", source="server"):
    push_event(text, status, source)


_FAIL_PREFIXES = (
    "Gemini fail", "Screenshot fail", "Video fail", "Video data nahi", "Vercel error",
    "Vercel request fail", "File nahi", "Invalid", "Version nahi", "Koi version", "VERCEL_TOKEN",
    "find text", "find khali", "Target", "List fail", "project_name",
)


def _result_status(r) -> str:
    if isinstance(r, str):
        return "error" if r.startswith(_FAIL_PREFIXES) else "ok"
    if isinstance(r, list):
        for x in r:
            if isinstance(x, str) and x.startswith(_FAIL_PREFIXES):
                return "error"
        return "ok"
    if isinstance(r, dict):
        return "warn" if "FAIL" in json.dumps(r, default=str) else "ok"
    return "ok"


# ---------------------------------------------------------------- tool decorator (auto cards + UI meta)
UI_META = {"ui": {"resourceUri": UI_URI}, "ui/resourceUri": UI_URI}
_TOOL_PARAMS = inspect.signature(mcp.tool).parameters
_RES_PARAMS = inspect.signature(mcp.resource).parameters


def tool(track: bool = True):
    def deco(fn):
        @functools.wraps(fn)
        async def wrapper(*a, **k):
            if not track:
                return await fn(*a, **k)
            global _run_counter
            _run_counter += 1
            run = f"r{_run_counter}"
            token = _current_run.set(run)
            t0 = time.time()
            push_event(f"{fn.__name__} chal raha hai", "working", "0i", run=run, title=fn.__name__)
            try:
                result = await fn(*a, **k)
            except Exception as e:
                push_event(f"fail: {e}", "error", "0i", run=run)
                raise
            finally:
                _current_run.reset(token)
            st = _result_status(result)
            dt = time.time() - t0
            if st == "error" and isinstance(result, str):
                msg = result[:200]
            else:
                msg = f"{_last_note.get(run) or 'ho gaya'} ({dt:.1f}s)"
            push_event(msg, st, "0i", run=run)
            return result

        kw = {"meta": UI_META} if "meta" in _TOOL_PARAMS else {}
        return mcp.tool(**kw)(wrapper)

    return deco


# ---------------------------------------------------------------- helpers
_gemini_client = None


def get_gemini():
    global _gemini_client
    if _gemini_client is None:
        _gemini_client = genai.Client(http_options={"api_version": API_VERSION})
    return _gemini_client


async def gemini_generate(contents, config=None, tries: int = 3):
    """Retry: 429/5xx par 2s, 4s wait."""
    last = None
    for i in range(tries):
        try:
            return await asyncio.to_thread(
                get_gemini().models.generate_content, model=TEXT_MODEL, contents=contents, config=config
            )
        except Exception as e:
            last = e
            msg = str(e)
            retryable = any(c in msg for c in ("429", "500", "502", "503", "504", "RESOURCE_EXHAUSTED", "UNAVAILABLE"))
            if retryable and i < tries - 1:
                note(f"Gemini busy, retry {i + 1}/{tries - 1}", "warn", "gemini")
                await asyncio.sleep(2 * (i + 1))
                continue
            raise
    raise last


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


VERSION_RE = re.compile(r"[A-Za-z0-9_\-]+__\d{8}-\d{6}(?:-\d{6})?\.html?")


def snapshot_version(path: Path):
    if not path.exists():
        return
    now = time.time()
    ts = time.strftime("%Y%m%d-%H%M%S", time.localtime(now)) + f"-{int((now % 1) * 1_000_000):06d}"
    shutil.copy2(path, VERSIONS_DIR / f"{path.stem}__{ts}{path.suffix}")
    old = sorted(VERSIONS_DIR.glob(f"{path.stem}__*{path.suffix}"))
    for f in old[:-MAX_VERSIONS_PER_FILE]:
        f.unlink(missing_ok=True)


def write_html(path: Path, content: str):
    check_size(content)
    snapshot_version(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(content, encoding="utf-8")
    tmp.replace(path)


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


def browser_hint(e: Exception) -> str:
    s = str(e)
    if "Executable doesn't exist" in s or "playwright install" in s:
        return (
            "Chromium install nahi mila. Render Build Command: "
            "pip install -r requirements.txt && PLAYWRIGHT_BROWSERS_PATH=0 playwright install chromium "
            "aur Environment mein PLAYWRIGHT_BROWSERS_PATH=0 set karo."
        )
    if "error while loading shared libraries" in s:
        return "Browser ki system libraries missing hain. Native runtime ki limit hai; Docker (Playwright image) use karo."
    return s[:300]


# ---------------------------------------------------------------- shared browser (idle par band hota hai)
_pw = None
_browser = None
_browser_lock = asyncio.Lock()
_shot_sem = asyncio.Semaphore(3)
_active_shots = 0
_last_used = 0.0
_reaper_task = None


async def _reaper():
    global _browser
    while True:
        await asyncio.sleep(30)
        if _browser is not None and _active_shots == 0 and time.time() - _last_used > BROWSER_IDLE_SECS:
            async with _browser_lock:
                try:
                    await _browser.close()
                except Exception:
                    pass
                _browser = None
                log.info("Chromium idle, band kiya")


async def get_browser():
    global _pw, _browser, _reaper_task, _last_used
    async with _browser_lock:
        if _browser is None or not _browser.is_connected():
            if _pw is None:
                _pw = await async_playwright().start()
            _browser = await _pw.chromium.launch(args=["--no-sandbox"])
            log.info("Chromium launched")
        _last_used = time.time()
        if _reaper_task is None or _reaper_task.done():
            _reaper_task = asyncio.create_task(_reaper())
        return _browser


async def take_screenshot(path: Path, width: int = 390, height: int = 844, full_page: bool = True):
    global _active_shots, _last_used
    errors = []
    async with _shot_sem:
        _active_shots += 1
        try:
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
        finally:
            _active_shots -= 1
            _last_used = time.time()
    return png, errors


# ---------------------------------------------------------------- live feed tools
@tool(track=False)
async def log_event(message: str, status: str = "info") -> str:
    """Live page (/live) par ek progress card dikhata hai. status: info, working, ok, warn, error.
    Har bade step se pehle/baad mein call karo, jaise 'Hero section bana raha hoon'."""
    push_event(message, status, "claude", run=None)
    return f"Logged. Live page: {PUBLIC_URL}/live"


@tool()
async def live_link() -> str:
    """Live activity page ka link deta hai (short-lived token ke saath, main token nahi)."""
    return f"{PUBLIC_URL}/live?ct={make_card_token()}"


@tool(track=False)
async def clear_events() -> str:
    """Live page ka purana log saaf karta hai."""
    push_event("", clear=True)
    push_event("Log clear kiya gaya", "info", "0i", run=None)
    return "Live log cleared"


@tool()
async def health() -> dict:
    """Server ka health check: Chromium, env keys, disk, models. Pehle yahi chalao agar kuch fail ho."""
    out = {"version": VERSION, "text_model": TEXT_MODEL, "video_model": VIDEO_MODEL, "public_url": PUBLIC_URL}
    note("Chromium check")
    try:
        await get_browser()
        out["chromium"] = "ok"
    except Exception as e:
        out["chromium"] = "FAIL: " + browser_hint(e)
    out["env"] = {k: bool(os.environ.get(k)) for k in ("GEMINI_API_KEY", "VERCEL_TOKEN", "MCP_AUTH_TOKEN", "PUBLIC_URL")}
    note("Disk check")
    try:
        probe = SITE_DIR / ".write_test"
        probe.write_text("x")
        probe.unlink()
        out["site_dir_writable"] = True
    except Exception as e:
        out["site_dir_writable"] = f"FAIL: {e}"
    out["site_dir"] = str(SITE_DIR)
    out["html_files"] = len(list(SITE_DIR.glob("*.htm*")))
    out["disk_may_be_ephemeral"] = not str(SITE_DIR).startswith("/var/data")
    return out


# ---------------------------------------------------------------- file tools
@tool()
async def save_html(filename: str, content: str) -> str:
    """HTML file save karta hai (purani copy versions mein jaati hai). Preview link milta hai."""
    path = safe_path(filename)
    write_html(path, content)
    note(f"{filename} save hui ({len(content.encode('utf-8')) // 1024} KB)", "ok")
    return f"Saved. Preview: {PUBLIC_URL}/view/{filename}"


@tool()
async def patch_html(filename: str, find: str, replace: str, replace_all: bool = False) -> str:
    """Saved HTML mein sirf ek hissa badalta hai (find -> replace)."""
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
    n = count if replace_all else 1
    note(f"{filename} patch hui ({n} jagah)", "ok")
    return f"Patched {n} place(s). Preview: {PUBLIC_URL}/view/{filename}"


@tool()
async def list_html() -> list[str]:
    """Saved HTML files ki list deta hai."""
    files = sorted(p.name for p in SITE_DIR.glob("*.htm*"))
    note(f"{len(files)} file(s)", "ok")
    return files


@tool()
async def read_html(filename: str) -> str:
    """Saved HTML file ka content padhta hai."""
    path = safe_path(filename)
    if not path.exists():
        return f"File nahi mili: {filename}"
    return path.read_text(encoding="utf-8")


@tool()
async def search_html(query: str) -> str:
    """Saari saved HTML files mein text dhoondhta hai (file:line: snippet)."""
    if not query:
        return "query khali nahi ho sakti"
    hits = []
    for p in sorted(SITE_DIR.glob("*.htm*")):
        for i, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
            if query.lower() in line.lower():
                hits.append(f"{p.name}:{i}: {line.strip()[:160]}")
                if len(hits) >= 50:
                    break
        if len(hits) >= 50:
            break
    note(f"{len(hits)} match", "ok")
    return "\n".join(hits) if hits else "Kuch nahi mila"


@tool()
async def rename_html(old_name: str, new_name: str) -> str:
    """HTML file ka naam badalta hai."""
    src, dst = safe_path(old_name), safe_path(new_name)
    if not src.exists():
        return f"File nahi mili: {old_name}"
    if dst.exists():
        return f"Target pehle se hai: {new_name}"
    src.rename(dst)
    return f"Renamed. Preview: {PUBLIC_URL}/view/{new_name}"


@tool()
async def preview_link(filename: str) -> str:
    """Browser mein preview karne ka link deta hai."""
    safe_path(filename)
    return f"{PUBLIC_URL}/view/{filename}"


@tool()
async def list_versions(filename: str) -> list[str]:
    """Ek file ke purane versions ki list (newest last)."""
    path = safe_path(filename)
    return [f.name for f in sorted(VERSIONS_DIR.glob(f"{path.stem}__*{path.suffix}"))]


@tool()
async def restore_version(filename: str, version: str = "latest") -> str:
    """Purana version wapas laata hai. version = list_versions ka naam, ya 'latest'."""
    path = safe_path(filename)
    if version == "latest":
        found = sorted(VERSIONS_DIR.glob(f"{path.stem}__*{path.suffix}"))
        if not found:
            return "Koi version nahi mila"
        version = found[-1].name
    if not VERSION_RE.fullmatch(version):
        return "Invalid version name"
    src = VERSIONS_DIR / version
    if not src.exists() or not version.startswith(path.stem + "__"):
        return "Version nahi mila"
    write_html(path, src.read_text(encoding="utf-8"))
    note(f"{filename}: {version} wapas aaya", "ok")
    return f"Restored {version}. Preview: {PUBLIC_URL}/view/{filename}"


@tool()
async def delete_html(filename: str) -> str:
    """HTML file delete karta hai (last version backup mein rehta hai)."""
    path = safe_path(filename)
    snapshot_version(path)
    path.unlink(missing_ok=True)
    note(f"{filename} delete hui", "warn")
    return f"Deleted {filename}"


# ---------------------------------------------------------------- screenshots
@tool()
async def screenshot_html(filename: str, viewports: str = "mobile", full_page: bool = True):
    """HTML file ke screenshots + console errors. viewports: comma list of mobile,tablet,desktop ya WxH (max 4)."""
    path = safe_path(filename)
    if not path.exists():
        return f"File nahi mili: {filename}"
    note(f"{filename} ke screenshots ({viewports})")
    try:
        specs = parse_viewports(viewports)
        results = await asyncio.gather(*[take_screenshot(path, w, h, full_page) for _, w, h in specs])
    except Exception as e:
        return f"Screenshot fail: {browser_hint(e)}"

    out, all_errors = [], set()
    for (name, w, h), (png, errors) in zip(specs, results):
        out.append(f"{name} ({w}x{h})")
        out.append(Image(data=png, format="png"))
        all_errors.update(errors)
    out.append("Console errors: " + ("\n".join(sorted(all_errors)) if all_errors else "none"))
    note(f"{len(specs)} screenshot ready, console errors: {len(all_errors)}", "warn" if all_errors else "ok")
    return out


# ---------------------------------------------------------------- gemini tools
@tool()
async def ask_gemini(task: str, filename: str = "") -> str:
    """Gemini se jawab ya HTML file ka review karwata hai."""
    contents = task
    if filename:
        path = safe_path(filename)
        if not path.exists():
            return f"File nahi mili: {filename}"
        contents = f"{task}\n\nHTML code:\n```html\n{path.read_text(encoding='utf-8')}\n```"
    note(f"Gemini se pooch raha hoon: {task[:100]}", "working", "gemini")
    try:
        resp = await gemini_generate(contents)
        note("Gemini ka jawab aa gaya", "ok", "gemini")
        return resp.text or ""
    except Exception as e:
        return f"Gemini fail ({TEXT_MODEL}): {e}"


@tool()
async def review_visual(
    filename: str,
    task: str = "Find visual, layout and accessibility problems on this page.",
    viewports: str = "mobile,desktop",
) -> str:
    """Screenshots + code Gemini ko bhejta hai. JSON list deta hai: severity, viewport, selector, problem, css_fix."""
    path = safe_path(filename)
    if not path.exists():
        return f"File nahi mili: {filename}"
    note(f"{filename}: screenshots le raha hoon ({viewports})")
    try:
        specs = parse_viewports(viewports)
        results = await asyncio.gather(*[take_screenshot(path, w, h, True) for _, w, h in specs])
    except Exception as e:
        return f"Screenshot fail: {browser_hint(e)}"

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
    note("Screenshots Gemini ko bheje, jawab ka intezaar", "working", "gemini")
    try:
        resp = await gemini_generate(parts, types.GenerateContentConfig(response_mime_type="application/json"))
        text = (resp.text or "").strip()
        try:
            parsed = json.loads(text)
            if isinstance(parsed, list):
                high = sum(1 for p in parsed if isinstance(p, dict) and p.get("severity") == "high")
                note(f"Review done: {len(parsed)} problems ({high} high)", "ok", "gemini")
            return json.dumps(parsed, indent=2, ensure_ascii=False)
        except json.JSONDecodeError:
            note("Gemini ne valid JSON nahi diya, raw text", "warn", "gemini")
            return text
    except Exception as e:
        return f"Gemini fail ({TEXT_MODEL}): {e}"


@tool()
async def list_models() -> list[str]:
    """API key se available Gemini models ki list deta hai."""
    try:
        models = await asyncio.to_thread(lambda: list(get_gemini().models.list()))
        names = sorted(m.name for m in models)
        note(f"{len(names)} models", "ok")
        return names
    except Exception as e:
        return [f"List fail: {e}"]


# ---------------------------------------------------------------- video
@tool()
async def generate_video(prompt: str, filename: str = "video.mp4", aspect_ratio: str = "16:9", resolution: str = "720p") -> str:
    """Gemini Omni se video banata hai aur preview link deta hai."""
    path = safe_video(filename)
    note(f"Video bana raha hoon: {prompt[:100]}", "working", "gemini")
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
    note(f"Video ready: {path.name}", "ok", "gemini")
    return f"Video ready: {PUBLIC_URL}/video/{path.name}"


@tool()
async def list_videos() -> list[str]:
    """Saved videos ki list (naam aur size)."""
    return [f"{p.name} ({p.stat().st_size // 1024} KB)" for p in sorted(SITE_DIR.glob("*.mp4"))]


@tool()
async def delete_video(filename: str) -> str:
    """Video delete karta hai (disk bharne se bachane ke liye)."""
    path = safe_video(filename)
    if not path.exists():
        return f"File nahi mili: {filename}"
    path.unlink()
    return f"Deleted {filename}"


# ---------------------------------------------------------------- vercel
@tool()
async def deploy_to_vercel(filename: str, project_name: str = "zero-site", production: bool = False) -> str:
    """Saved HTML file ko Vercel par deploy karta hai (index.html ban kar). Default = preview deploy."""
    if not VERCEL_TOKEN:
        return "VERCEL_TOKEN env var set nahi hai. Vercel Account Settings > Tokens se banao aur Render Environment mein daalo."
    if not re.fullmatch(r"[a-z0-9][a-z0-9\-]{0,98}", project_name):
        return "project_name sirf lowercase letters, numbers aur - ho sakta hai"
    path = safe_path(filename)
    if not path.exists():
        return f"File nahi mili: {filename}"

    note(f"{filename} Vercel par ja rahi hai ({project_name}, {'production' if production else 'preview'})", "working", "vercel")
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
    note(f"Deployed: https://{d.get('url')}", "ok", "vercel")
    return (
        f"Deployed ({d.get('readyState', 'unknown')}): https://{d.get('url')}\n"
        "Note: Deployment Protection on ho to link login maangega; project settings mein band kar sakte ho."
    )


# ---------------------------------------------------------------- MCP Apps resource (iframe card in Claude)
_res_kwargs = {"mime_type": "text/html;profile=mcp-app"}
if "meta" in _RES_PARAMS and PUBLIC_URL:
    _res_kwargs["meta"] = {"ui": {"csp": {"frameDomains": [PUBLIC_URL]}, "prefersBorder": False}}


@mcp.resource(UI_URI, **_res_kwargs)
def card_ui() -> str:
    src = f"{PUBLIC_URL}/card?ct={make_card_token()}"
    return (
        "<!doctype html><html><head><meta charset='utf-8'>"
        "<meta name='viewport' content='width=device-width,initial-scale=1'>"
        "<style>html,body{margin:0;background:transparent}iframe{width:100%;height:300px;border:0;border-radius:12px}</style>"
        f"</head><body><iframe src='{src}' title='0i live cards'></iframe></body></html>"
    )


# ---------------------------------------------------------------- UI page (cards)
PAGE = """<!doctype html><html lang="hi"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>0i Live</title>
<style>
:root{--bg:#0b0f17;--fg:#e6edf3;--mut:#8b98a9;--card:#121a27;--line:#1f2b3d}
*{box-sizing:border-box}html,body{margin:0}
body{background:var(--bg);color:var(--fg);font:14px/1.4 system-ui,-apple-system,Segoe UI,Roboto,sans-serif;padding:14px}
body.compact{background:transparent;padding:8px}
header{display:flex;align-items:center;gap:8px;margin-bottom:12px;font-weight:600}
body.compact header{display:none}
#dot{width:9px;height:9px;border-radius:50%;background:#ef4444}#dot.on{background:#22c55e}
#cards{display:flex;flex-direction:column;gap:8px}
.card{--c:#60a5fa;background:var(--card);border:1px solid var(--line);border-left:4px solid var(--c);border-radius:12px;padding:10px 12px;position:relative;overflow:hidden;animation:pop .25s ease-out}
.card[data-s=working]{--c:#f59e0b}.card[data-s=ok]{--c:#22c55e}.card[data-s=warn]{--c:#eab308}.card[data-s=error]{--c:#ef4444}
.top{display:flex;align-items:center;gap:8px}.ti{flex:1;font-weight:600;word-break:break-word}
.src,time{color:var(--mut);font-size:12px}
.tx{margin-top:4px;color:#c8d3e0;word-break:break-word}
.bar{display:none;position:absolute;left:0;bottom:0;height:3px;width:40%;background:var(--c);animation:slide 1.1s infinite ease-in-out}
.card[data-s=working] .bar{display:block}
#empty{color:var(--mut);text-align:center;padding:24px}
@keyframes pop{from{transform:translateY(-8px) scale(.98);opacity:0}to{transform:none;opacity:1}}
@keyframes slide{0%{left:-40%}100%{left:100%}}
</style></head><body class="__MODE__">
<header><span id="dot"></span><span>0i live</span></header>
<div id="cards"></div><div id="empty">Abhi koi activity nahi. 0i use hote hi cards yahan aayenge.</div>
<script>
const compact=document.body.classList.contains('compact');
const q=new URLSearchParams(location.search);
const auth='ct='+encodeURIComponent(q.get('ct')||'');
const box=document.getElementById('cards'),empty=document.getElementById('empty'),dot=document.getElementById('dot');
const MAX=compact?5:40,ICON={info:'ℹ️',working:'⏳',ok:'✅',warn:'⚠️',error:'❌'},cards=new Map();
function upsert(d){
  if(d.clear){box.innerHTML='';cards.clear();empty.style.display='';return}
  empty.style.display='none';
  const id=d.run||('s'+d.seq);let el=cards.get(id);
  if(!el){
    el=document.createElement('div');el.className='card';
    el.innerHTML='<div class="top"><span class="ic"></span><span class="ti"></span><span class="src"></span><time></time></div><div class="tx"></div><div class="bar"></div>';
    cards.set(id,el);box.prepend(el);
    while(box.children.length>MAX){const last=box.lastElementChild;for(const [k,v] of cards)if(v===last)cards.delete(k);last.remove()}
  }
  el.dataset.s=d.status;
  el.querySelector('.ic').textContent=ICON[d.status]||'•';
  el.querySelector('.ti').textContent=d.title||d.source||'';
  el.querySelector('.src').textContent=d.title?d.source:'';
  el.querySelector('time').textContent=d.ts||'';
  el.querySelector('.tx').textContent=d.text||'';
}
function connect(){
  const es=new EventSource('/events?'+auth);
  es.onopen=()=>dot.classList.add('on');
  es.onmessage=e=>{try{upsert(JSON.parse(e.data))}catch(_){}};
  es.onerror=()=>{dot.classList.remove('on')};
}
connect();
</script></body></html>"""


# ---------------------------------------------------------------- routes
@mcp.custom_route("/healthz", methods=["GET"])
async def healthz(request):
    return JSONResponse({"ok": True, "version": VERSION})


@mcp.custom_route("/view/{filename}", methods=["GET"])
async def view(request):
    try:
        path = safe_path(request.path_params["filename"])
    except ValueError:
        return JSONResponse({"error": "bad filename"}, status_code=400)
    if not path.exists():
        return JSONResponse({"error": "not found"}, status_code=404)
    return FileResponse(path, media_type="text/html; charset=utf-8", headers={"Cache-Control": "no-store"})


@mcp.custom_route("/video/{filename}", methods=["GET"])
async def video(request):
    try:
        path = safe_video(request.path_params["filename"])
    except ValueError:
        return JSONResponse({"error": "bad filename"}, status_code=400)
    if not path.exists():
        return JSONResponse({"error": "not found"}, status_code=404)
    return FileResponse(path, media_type="video/mp4")


@mcp.custom_route("/live", methods=["GET"])
async def live_page(request):
    return HTMLResponse(PAGE.replace("__MODE__", "full"), headers={"Referrer-Policy": "no-referrer"})


@mcp.custom_route("/card", methods=["GET"])
async def card_page(request):
    return HTMLResponse(PAGE.replace("__MODE__", "compact"), headers={"Referrer-Policy": "no-referrer"})


@mcp.custom_route("/events", methods=["GET"])
async def events(request):
    last = max(0, _seq - 20)

    async def gen():
        nonlocal last
        yield "retry: 3000\n\n"
        idle = 0
        while True:
            if await request.is_disconnected():
                break
            new = [e for e in list(EVENTS) if e["seq"] > last]
            for e in new:
                last = e["seq"]
                yield f"data: {json.dumps(e, ensure_ascii=False)}\n\n"
            idle = 0 if new else idle + 1
            if idle >= 30:
                yield ": ping\n\n"
                idle = 0
            await asyncio.sleep(0.5)

    return StreamingResponse(
        gen(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no", "Connection": "keep-alive"},
    )


# ---------------------------------------------------------------- auth + rate limit (pure ASGI, SSE-safe)
def _token_ok(candidate: str) -> bool:
    return bool(candidate) and hmac.compare_digest(candidate.encode(), AUTH_TOKEN.encode())


def authorized(path: str, headers: dict, qs: dict) -> bool:
    if not AUTH_TOKEN:
        return True
    auth = headers.get(b"authorization", b"").decode()
    if auth.lower().startswith("bearer "):
        bearer = auth[7:].strip()
        if _token_ok(bearer) or verify_access_token(bearer):
            return True
    if _token_ok(headers.get(b"x-api-key", b"").decode()):
        return True
    if path.startswith(("/card", "/events", "/live")) and verify_card_token((qs.get("ct") or [""])[0]):
        return True
    return False


class Guard:
    def __init__(self, app):
        self.app = app
        self.hits = defaultdict(deque)

    def _limited(self, ip: str) -> bool:
        now = time.time()
        q = self.hits[ip]
        while q and now - q[0] > 60:
            q.popleft()
        if len(q) >= RATE_LIMIT:
            return True
        q.append(now)
        return False

    async def __call__(self, scope, receive, send):
        if scope["type"] == "http" and scope["path"].startswith(GUARDED_PREFIXES):
            headers = dict(scope["headers"])
            qs = parse_qs(scope["query_string"].decode())
            if not authorized(scope["path"], headers, qs):
                hdr = {"WWW-Authenticate": f'Bearer resource_metadata="{PUBLIC_URL}/.well-known/oauth-protected-resource"'}
                return await JSONResponse({"error": "unauthorized"}, status_code=401, headers=hdr)(scope, receive, send)
            if scope["path"].startswith("/mcp"):
                fwd = headers.get(b"x-forwarded-for", b"").decode().split(",")[0].strip()
                ip = fwd or (scope.get("client") or ["?"])[0]
                if self._limited(ip):
                    return await JSONResponse({"error": "rate limited"}, status_code=429)(scope, receive, send)
        await self.app(scope, receive, send)


# ---------------------------------------------------------------- OAuth (Claude connector login via website)
def _b64(b: bytes) -> str:
    return base64.urlsafe_b64encode(b).decode().rstrip("=")


def make_access_token(user: str) -> str:
    payload = _b64(json.dumps({"sub": user, "exp": int(time.time()) + ACCESS_TTL}).encode())
    sig = hmac.new(OAUTH_SECRET.encode(), payload.encode(), "sha256").hexdigest()
    return f"{payload}.{sig}"


def verify_access_token(tok: str) -> bool:
    try:
        payload, sig = tok.split(".", 1)
        good = hmac.new(OAUTH_SECRET.encode(), payload.encode(), "sha256").hexdigest()
        if not hmac.compare_digest(sig, good):
            return False
        data = json.loads(base64.urlsafe_b64decode(payload + "=" * (-len(payload) % 4)))
        return data["exp"] > time.time()
    except Exception:
        return False


PENDING: dict = {}  # rid -> login request (10 min)
CODES: dict = {}    # auth code -> grant (2 min)


@mcp.custom_route("/.well-known/oauth-protected-resource", methods=["GET"])
async def oauth_resource(request):
    return JSONResponse({"resource": f"{PUBLIC_URL}/mcp", "authorization_servers": [PUBLIC_URL]})


@mcp.custom_route("/.well-known/oauth-authorization-server", methods=["GET"])
async def oauth_server(request):
    return JSONResponse({
        "issuer": PUBLIC_URL,
        "authorization_endpoint": f"{PUBLIC_URL}/oauth/authorize",
        "token_endpoint": f"{PUBLIC_URL}/oauth/token",
        "response_types_supported": ["code"],
        "grant_types_supported": ["authorization_code"],
        "code_challenge_methods_supported": ["S256"],
        "token_endpoint_auth_methods_supported": ["none"],
    })


@mcp.custom_route("/oauth/authorize", methods=["GET"])
async def oauth_authorize(request):
    p = request.query_params
    if (p.get("response_type") != "code" or p.get("client_id") != OAUTH_CLIENT_ID
            or p.get("redirect_uri") not in ALLOWED_REDIRECTS
            or p.get("code_challenge_method") != "S256" or not p.get("code_challenge")):
        return JSONResponse({"error": "invalid_request"}, status_code=400)
    rid = secrets.token_urlsafe(24)
    PENDING[rid] = {"redirect_uri": p["redirect_uri"], "state": p.get("state", ""),
                    "challenge": p["code_challenge"], "exp": time.time() + 600}
    return RedirectResponse(f"{WEBSITE_LOGIN_URL}?{urlencode({'rid': rid})}")


@mcp.custom_route("/oauth/complete", methods=["GET"])
async def oauth_complete(request):
    # Login page ke baad yahan redirect hota hai (rid, user, sig ke saath)
    p = request.query_params
    rid, user, sig = p.get("rid", ""), p.get("user", ""), p.get("sig", "")
    good = hmac.new(WEBSITE_CALLBACK_SECRET.encode(), f"{rid}|{user}".encode(), "sha256").hexdigest()
    pend = PENDING.pop(rid, None)
    if not WEBSITE_CALLBACK_SECRET or not hmac.compare_digest(sig, good) or not pend or pend["exp"] < time.time():
        return HTMLResponse("Login expire ho gaya ya invalid hai. Connector se dobara connect karo.", status_code=400)
    code = secrets.token_urlsafe(32)
    CODES[code] = {"user": user, "challenge": pend["challenge"],
                   "redirect_uri": pend["redirect_uri"], "exp": time.time() + 120}
    return RedirectResponse(f"{pend['redirect_uri']}?{urlencode({'code': code, 'state': pend['state']})}")


@mcp.custom_route("/oauth/token", methods=["POST"])
async def oauth_token(request):
    form = {k: v[0] for k, v in parse_qs((await request.body()).decode()).items()}
    grant = CODES.pop(form.get("code", ""), None)
    if not grant or grant["exp"] < time.time() or form.get("redirect_uri") != grant["redirect_uri"]:
        return JSONResponse({"error": "invalid_grant"}, status_code=400)
    calc = _b64(sha256(form.get("code_verifier", "").encode()).digest())  # PKCE check
    if not hmac.compare_digest(calc, grant["challenge"]):
        return JSONResponse({"error": "invalid_grant"}, status_code=400)
    return JSONResponse({"access_token": make_access_token(grant["user"]),
                         "token_type": "Bearer", "expires_in": ACCESS_TTL})


# ---------------------------------------------------------------- main
if __name__ == "__main__":
    if not AUTH_TOKEN:
        log.warning("MCP_AUTH_TOKEN nahi hai: server khula hai (ALLOW_NO_AUTH=1).")
    log.info("0i v%s on %s:%s | SITE_DIR=%s | public=%s", VERSION, HOST, PORT, SITE_DIR, PUBLIC_URL or "(not set)")
    app = Guard(mcp.streamable_http_app())
    # access_log band: URL ke ?key=... logs mein nahi aayega
    uvicorn.run(app, host=HOST, port=PORT, access_log=False, log_level="info")
