import atexit
import json
import os
import re
import shutil
import subprocess
import threading
import time
import uuid
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, replace
from pathlib import Path
from urllib.parse import urlparse


SECURITY_VERIFICATION_TIMEOUT_SECONDS = 15.0
OPENCLI_SECURITY_TIMEOUT_SECONDS = 60.0


def is_security_verification_html(html: str) -> bool:
    text = html or ""
    lowered = text.lower()
    return (
        "<title>security verification</title>" in lowered
        or ("eo_bot_ssid" in lowered and "__tst_status" in lowered)
        or ("正在验证连接安全性" in text and "tencent cloud edgeone" in lowered)
    )


def is_hard_security_block_html(html: str) -> bool:
    text = html or ""
    lowered = text.lower()
    return (
        "<title>请求已被拦截</title>" in lowered
        or "请求已被站点的安全策略拦截" in text
    )


def is_security_interstitial_html(html: str) -> bool:
    return (
        is_security_verification_html(html)
        or is_hard_security_block_html(html)
        or "请勾选下方复选框验证通过" in (html or "")
    )


def _is_500_url(url: str) -> bool:
    host = (urlparse(str(url or "")).hostname or "").lower()
    return host == "500.com" or host.endswith(".500.com")


def _read_bool_env(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() not in {"", "0", "false", "no", "off"}


def _read_int_env(name: str, default: int) -> int:
    value = os.getenv(name, "").strip()
    if not value:
        return default
    try:
        return int(value)
    except ValueError as exc:
        raise RuntimeError(f"{name} must be an integer, got: {value}") from exc


def _resolve_cli_bin() -> str:
    cli_bin = os.getenv("PLAYWRIGHT_CLI_BIN", "").strip()
    if cli_bin:
        resolved = shutil.which(cli_bin)
        if resolved:
            return resolved
        if os.path.exists(cli_bin):
            return cli_bin

    candidates = ["playwright-cli"]
    if os.name == "nt":
        candidates = ["playwright-cli.cmd", "playwright-cli.exe", "playwright-cli"]

    for candidate in candidates:
        resolved = shutil.which(candidate)
        if resolved:
            return resolved

    raise RuntimeError(
        "playwright-cli command not found. Install @playwright/cli or set "
        "PLAYWRIGHT_CLI_BIN to the executable path."
    )


def _resolve_opencli_bin() -> str:
    cli_bin = os.getenv("OPENCLI_BIN", "").strip()
    if cli_bin:
        resolved = shutil.which(cli_bin)
        if resolved:
            return resolved
        if os.path.exists(cli_bin):
            return cli_bin

    candidates = ["opencli"]
    if os.name == "nt":
        candidates = ["opencli.cmd", "opencli.exe", "opencli.bat", "opencli"]

    for candidate in candidates:
        resolved = shutil.which(candidate)
        if resolved:
            return resolved

    raise RuntimeError(
        "opencli command not found. Install OpenCLI or set OPENCLI_BIN "
        "to the executable path."
    )


def _run_opencli_json(
    *args: str,
    timeout_ms: int,
    extra_env: dict[str, str] | None = None,
):
    env = os.environ.copy()
    if extra_env:
        env.update(extra_env)
    completed = subprocess.run(
        [_resolve_opencli_bin(), *args],
        capture_output=True,
        timeout=max(1, timeout_ms // 1000),
        check=False,
        env=env,
    )
    stdout = completed.stdout.decode("utf-8", errors="replace").strip()
    stderr = completed.stderr.decode("utf-8", errors="replace").strip()
    try:
        payload = json.loads(stdout)
    except json.JSONDecodeError as exc:
        details = stderr or stdout or f"exit code {completed.returncode}"
        raise RuntimeError(f"opencli returned invalid JSON: {details}") from exc
    if completed.returncode != 0 or not payload.get("ok"):
        error = payload.get("error") or {}
        message = error.get("message") or stderr or stdout
        raise RuntimeError(f"opencli failed: {message}")
    return payload.get("data")


def fetch_html_via_opencli_connected_chrome(url: str) -> str:
    timeout_ms = _read_int_env("OPENCLI_TIMEOUT_MS", 120000)
    security_timeout_ms = _read_int_env(
        "OPENCLI_SECURITY_TIMEOUT_MS",
        int(OPENCLI_SECURITY_TIMEOUT_SECONDS * 1000),
    )
    doctor = _run_opencli_json("doctor", timeout_ms=timeout_ms) or {}
    if not doctor.get("extensionConnected"):
        raise RuntimeError("OpenCLI Chrome extension is not connected")

    session_name = f"football-analysis-auth-{os.getpid()}-{uuid.uuid4().hex[:8]}"
    session_args = ("--session", session_name)
    opened = False
    try:
        opened = True
        _run_opencli_json(
            "browser",
            "open",
            url,
            *session_args,
            timeout_ms=timeout_ms,
        )
        deadline = time.monotonic() + max(security_timeout_ms, 0) / 1000
        while True:
            title = str(
                _run_opencli_json(
                    "browser",
                    "get",
                    "title",
                    *session_args,
                    timeout_ms=timeout_ms,
                )
                or ""
            )
            html = str(
                _run_opencli_json(
                    "browser",
                    "get",
                    "html",
                    *session_args,
                    timeout_ms=timeout_ms,
                )
                or ""
            )
            if is_hard_security_block_html(html) or title.strip() == "请求已被拦截":
                match = re.search(r"请求\s*ID\s*[:：]\s*(\d+)", html)
                request_id = f"，请求 ID {match.group(1)}" if match else ""
                raise RuntimeError(
                    "500 页面被站点安全策略硬拦截"
                    f"（HTTP 567{request_id}），OpenCLI 已连接 Chrome 未恢复"
                )
            if (
                not is_security_interstitial_html(html)
                and title.strip()
                and len(html.strip()) >= 200
            ):
                return html
            if time.monotonic() >= deadline:
                raise RuntimeError(
                    "500 页面安全验证未完成"
                    "（OpenCLI 已连接 Chrome 被动等待超时）"
                )
            time.sleep(min(3.0, max(deadline - time.monotonic(), 0)))
    finally:
        if opened:
            try:
                _run_opencli_json(
                    "browser",
                    "close",
                    *session_args,
                    timeout_ms=timeout_ms,
                    extra_env={"OPENCLI_CLOSE_OWNED_TAB": "1"},
                )
            except Exception:  # noqa: BLE001
                pass


@dataclass
class PlaywrightCliSettings:
    cli_bin: str
    headed: bool
    wait_ms: int
    timeout_ms: int
    session_name: str
    security_timeout_ms: int = 15000
    state_file: str = ""

    @classmethod
    def from_env(cls, *, state_file: str | None = None) -> "PlaywrightCliSettings":
        session_prefix = (
            os.getenv("PLAYWRIGHT_CLI_SESSION_PREFIX", "").strip()
            or "football-analysis"
        )
        selected_state = (
            os.getenv("PLAYWRIGHT_CLI_STATE_FILE", "").strip()
            if state_file is None
            else str(state_file or "").strip()
        )
        if selected_state:
            selected_state = str(Path(selected_state).expanduser().resolve())
        return cls(
            cli_bin=_resolve_cli_bin(),
            headed=_read_bool_env("PLAYWRIGHT_CLI_HEADED", True),
            wait_ms=_read_int_env("PLAYWRIGHT_CLI_WAIT_MS", 800),
            timeout_ms=_read_int_env("PLAYWRIGHT_CLI_TIMEOUT_MS", 120000),
            session_name=f"{session_prefix}-{os.getpid()}-{uuid.uuid4().hex[:8]}",
            security_timeout_ms=_read_int_env(
                "PLAYWRIGHT_CLI_SECURITY_TIMEOUT_MS",
                int(SECURITY_VERIFICATION_TIMEOUT_SECONDS * 1000),
            ),
            state_file=selected_state,
        )


class PlaywrightCliBrowser:
    def __init__(self, settings: PlaywrightCliSettings) -> None:
        self._settings = settings
        self._is_open = False

    def _run(self, *args: str, raw: bool = False) -> str:
        command = [self._settings.cli_bin, f"-s={self._settings.session_name}"]
        if raw:
            command.append("--raw")
        command.extend(args)

        completed = subprocess.run(
            command,
            capture_output=True,
            timeout=max(1, self._settings.timeout_ms // 1000),
            check=False,
        )
        stdout = completed.stdout.decode("utf-8", errors="replace").strip()
        stderr = completed.stderr.decode("utf-8", errors="replace").strip()

        if completed.returncode != 0:
            details = stderr or stdout or f"exit code {completed.returncode}"
            raise RuntimeError(
                f"playwright-cli failed for session {self._settings.session_name}: "
                f"{details}"
            )
        return stdout

    def _open(self, url: str) -> None:
        state_file = self._settings.state_file
        open_url = "about:blank" if state_file and Path(state_file).exists() else url
        args = ["open", open_url]
        if self._settings.headed:
            args.append("--headed")
        self._run(*args)
        self._is_open = True
        if state_file and Path(state_file).exists():
            with _STATE_FILE_LOCK:
                self._run("state-load", state_file)
            self._run("goto", url)

    def _navigate(self, url: str) -> None:
        if not self._is_open:
            self._open(url)
            return

        try:
            self._run("goto", url)
        except RuntimeError as exc:
            if "is not open" not in str(exc):
                raise
            self._is_open = False
            self._open(url)

    def _wait_for_page(self) -> None:
        wait_code = (
            "async page => { "
            "await page.waitForLoadState('domcontentloaded'); "
            f"await page.waitForTimeout({self._settings.wait_ms}); "
            "}"
        )
        self._run("run-code", wait_code)

    def _eval(self, expression: str):
        value = self._run("eval", expression, raw=True)
        if not value:
            return ""
        try:
            return json.loads(value)
        except json.JSONDecodeError:
            return value

    def open(self, url: str) -> None:
        self._open(url)
        self._wait_for_page()

    def goto(self, url: str) -> None:
        self._navigate(url)
        self._wait_for_page()

    def wait_for_page(self) -> None:
        self._wait_for_page()

    def eval(self, expression: str):
        return self._eval(expression)

    def title(self) -> str:
        return str(self._eval("document.title") or "")

    def page_url(self) -> str:
        return str(self._eval("window.location.href") or "")

    def body_text(self) -> str:
        value = self._eval("document.body.innerText")
        if isinstance(value, str):
            return value
        return str(value or "")

    def _document_html(self, url: str) -> str:
        html = self._eval("document.documentElement.outerHTML")
        if not isinstance(html, str):
            raise RuntimeError(
                "playwright-cli returned a non-string HTML payload for "
                f"{url}: {type(html).__name__}"
            )
        return html

    def _wait_for_security_verification(self, url: str, html: str) -> str:
        deadline = time.monotonic() + max(self._settings.security_timeout_ms, 0) / 1000
        while is_security_verification_html(html) and time.monotonic() < deadline:
            time.sleep(min(0.8, max(deadline - time.monotonic(), 0)))
            html = self._document_html(url)
        if is_security_verification_html(html):
            browser_mode = "有界面" if self._settings.headed else "无界面"
            raise RuntimeError(
                f"500 页面安全验证未完成（{browser_mode}浏览器）：{url}。"
                "请在 Playwright 浏览器中完成站点验证后重试。"
            )
        return html

    def fetch_html(self, url: str) -> str:
        self.goto(url)
        html = self._document_html(url)
        html = self._wait_for_security_verification(url, html)
        scope = _COLLECTION_BROWSER.get()
        if scope is not None and _is_500_url(url) and is_security_interstitial_html(html):
            raise RuntimeError(f"500 页面命中安全验证或硬拦截：{url}")
        if self._settings.state_file and (scope is None or _is_500_url(url)):
            state_path = Path(self._settings.state_file)
            state_path.parent.mkdir(parents=True, exist_ok=True)
            with _STATE_FILE_LOCK:
                self._run("state-save", str(state_path))

        title = self.title()

        if title == "403 Forbidden" and not self._settings.headed:
            raise RuntimeError(
                "playwright-cli received a 403 page. trade.500.com currently "
                "requires headed browser mode; set PLAYWRIGHT_CLI_HEADED=1."
            )
        return html

    def close(self) -> None:
        scope = _COLLECTION_BROWSER.get()
        if scope is not None and scope["browser"] is self:
            return
        if not self._is_open:
            return
        try:
            self._run("close")
        except RuntimeError:
            pass
        finally:
            self._is_open = False


_BROWSER_LOCK = threading.Lock()
_STATE_FILE_LOCK = threading.Lock()
_BROWSER: PlaywrightCliBrowser | None = None
_STATE_BROWSERS: dict[str, PlaywrightCliBrowser] = {}
_COLLECTION_BROWSER: ContextVar[dict | None] = ContextVar("collection_browser", default=None)


@contextmanager
def collection_browser_session(state_file_factory):
    """Keep one lazy browser for a collection and close it on every exit."""
    if _COLLECTION_BROWSER.get() is not None:
        yield
        return
    scope = {"browser": None, "state_file": state_file_factory()}
    token = _COLLECTION_BROWSER.set(scope)
    try:
        yield
    finally:
        _COLLECTION_BROWSER.reset(token)
        if scope["browser"] is not None:
            scope["browser"].close()


def reuse_playwright_browser(factory, settings: PlaywrightCliSettings) -> PlaywrightCliBrowser:
    scope = _COLLECTION_BROWSER.get()
    if scope is None:
        return factory(settings)
    if scope["browser"] is None:
        scope["browser"] = factory(replace(settings, state_file=scope["state_file"]))
    return scope["browser"]


def _fetch_playwright_html_with_recovery(
    browser: PlaywrightCliBrowser, url: str
) -> str:
    try:
        html = browser.fetch_html(url)
    except RuntimeError as exc:
        if not _is_500_url(url) or "安全验证" not in str(exc):
            raise
        if _COLLECTION_BROWSER.get() is not None:
            raise
        try:
            return fetch_html_via_opencli_connected_chrome(url)
        except Exception as opencli_exc:  # noqa: BLE001
            raise RuntimeError(
                f"{exc}；认证技能恢复失败：{opencli_exc}"
            ) from opencli_exc

    if _is_500_url(url) and is_security_interstitial_html(html):
        if _COLLECTION_BROWSER.get() is not None:
            raise RuntimeError(f"500 页面命中安全验证或硬拦截：{url}")
        try:
            return fetch_html_via_opencli_connected_chrome(url)
        except Exception as opencli_exc:  # noqa: BLE001
            raise RuntimeError(
                "500 页面命中安全验证或硬拦截，"
                f"认证技能恢复失败：{opencli_exc}"
            ) from opencli_exc
    return html


def fetch_html_via_playwright_cli(url: str, *, state_file: str | None = None) -> str:
    global _BROWSER
    if _COLLECTION_BROWSER.get() is not None:
        browser = reuse_playwright_browser(
            PlaywrightCliBrowser, PlaywrightCliSettings.from_env(state_file=state_file)
        )
        return _fetch_playwright_html_with_recovery(browser, url)
    with _BROWSER_LOCK:
        if state_file:
            state_key = str(Path(state_file).expanduser().resolve())
            browser = _STATE_BROWSERS.get(state_key)
            if browser is None:
                browser = PlaywrightCliBrowser(
                    PlaywrightCliSettings.from_env(state_file=state_key)
                )
                _STATE_BROWSERS[state_key] = browser
            return _fetch_playwright_html_with_recovery(browser, url)
        if _BROWSER is None:
            _BROWSER = PlaywrightCliBrowser(PlaywrightCliSettings.from_env())
        return _fetch_playwright_html_with_recovery(_BROWSER, url)


def close_playwright_cli_browser() -> None:
    global _BROWSER
    with _BROWSER_LOCK:
        browsers = list(_STATE_BROWSERS.values())
        if _BROWSER is not None:
            browsers.append(_BROWSER)
        for browser in browsers:
            browser.close()
        _STATE_BROWSERS.clear()
        _BROWSER = None


atexit.register(close_playwright_cli_browser)
