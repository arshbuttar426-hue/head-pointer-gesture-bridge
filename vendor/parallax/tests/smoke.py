"""Browser smoke tests. Use only synthetic media devices, never a real camera."""
import functools
import threading
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

from playwright.sync_api import sync_playwright


class QuietHandler(SimpleHTTPRequestHandler):
    def log_message(self, *args):
        pass


def check(browser, origin, name):
    page = browser.new_page(viewport={"width": 1100, "height": 660}, device_scale_factor=1)
    print("Checking", name, flush=True)
    errors = []
    unexpected = []

    def audit(request):
        url = urlparse(request.url)
        if url.scheme not in ("data", "blob") and (
            url.hostname not in ("127.0.0.1", "cdn.jsdelivr.net", "storage.googleapis.com")
            or request.method not in ("GET", "OPTIONS")
        ):
            unexpected.append((request.method, url.hostname))

    page.on("pageerror", lambda e: errors.append(str(e)))
    page.on("request", audit)
    page.on("websocket", lambda ws: unexpected.append("WebSocket"))
    page.on("requestfailed", lambda req: print("Request failed", req.url, req.failure, flush=True))
    page.on("console", lambda m: print("Browser", m.text[:260], flush=True)
            if m.type == "error" and "favicon" not in m.text else None)
    try:
        page.goto(origin + "/" + name, wait_until="load", timeout=45000)
        page.set_default_timeout(25000)
        page.wait_for_function("document.querySelector('canvas').clientWidth >= 1000 && document.querySelector('canvas').width > 300")
        assert page.evaluate("[...document.querySelectorAll('video')].every(v=>!v.srcObject)")
        if name == "index.html":
            page.wait_for_function("!!window.__parallax")
            page.keyboard.press("m")
            page.mouse.move(125, 320)
            page.wait_for_function("window.__parallax.eye.x < -0.03")
            page.mouse.move(860, 380)
            page.wait_for_function("window.__parallax.eye.x > 0.03")
            # Project a visible shape to the viewport and grab it through actual pointer events.
            page.keyboard.press("h")
            page.mouse.move(550, 330)
            page.wait_for_function("Math.abs(window.__parallax.eye.x) < 0.002")
            page.keyboard.press("x")
            page.keyboard.down("Shift")
            x, y = page.evaluate("""() => {
                const {eye, dims, dyn} = window.__parallax;
                const pixels = dyn.floaters.map(({p}) => {
                    const k = eye.z / (eye.z - p.z);
                    const x = eye.x + (p.x - eye.x) * k;
                    const y = eye.y + (p.y - eye.y) * k;
                    return [innerWidth * (.5 + x / (2*dims.hw)), innerHeight * (.5 - y / (2*dims.hh))];
                });
                return pixels.find(([x, y]) => x > 180 && x < 900 && y > 120 && y < 540);
            }""")
            page.mouse.move(x, y)
            page.wait_for_function("!!window.__parallax.hands.list.get('mouse')?.aimed")
            page.mouse.down()
            page.wait_for_function("window.__parallax.hands.list.get('mouse')?.grab?.held")
            start_x = page.evaluate("window.__parallax.hands.list.get('mouse').grab.p.x")
            page.mouse.move(x + (100 if x < 550 else -100), y)
            page.wait_for_function(
                "x => Math.abs(window.__parallax.hands.list.get('mouse').grab.p.x - x) > 0.01",
                arg=start_x,
            )
            page.mouse.up()
            page.wait_for_function("window.__parallax.dyn.floaters.every(f => !f.held)")
            page.keyboard.up("Shift")
            page.keyboard.press("h")
            page.keyboard.press("x")
            page.keyboard.press("m")
            assert page.evaluate("window.__parallax.track.mode === 'idle'")
            print("Head motion, grab, drag, and release OK", flush=True)
        page.locator("#start").click()
        page.wait_for_function("document.querySelector('#webcam').srcObject?.active === true")
        page.wait_for_function("!document.querySelector('#stop').hidden", timeout=60000)
        if name == "index.html":
            page.wait_for_function("window.__parallax.hands.ready && window.__parallax.stats.frames > 0",
                                   timeout=60000)
            print("Model pipeline:", page.evaluate("window.__parallax.hands.where"), flush=True)
        assert page.evaluate("document.querySelector('#webcam').srcObject.getAudioTracks().length === 0")
        page.locator("#stop").click()
        page.wait_for_function("!document.querySelector('#webcam').srcObject")
        assert not errors, errors
        assert not unexpected, unexpected
        print(name, "OK", flush=True)
    finally:
        if errors or unexpected:
            print("Errors", errors[:3], unexpected[:3], flush=True)
        page.close()


def main():
    root = Path(__file__).resolve().parents[1]
    handler = functools.partial(QuietHandler, directory=str(root))
    with ThreadingHTTPServer(("127.0.0.1", 0), handler) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with sync_playwright() as playwright:
                browser = playwright.chromium.launch(channel="chrome", headless=True, args=[
                    "--use-fake-device-for-media-stream", "--use-fake-ui-for-media-stream",
                    "--use-angle=swiftshader", "--enable-unsafe-swiftshader",
                ])
                try:
                    for name in ("index.html", "head-tracking.html", "crystals.html"):
                        check(browser, "http://127.0.0.1:" + str(server.server_port), name)
                finally:
                    browser.close()
        finally:
            server.shutdown()
            thread.join()


if __name__ == "__main__":
    main()
