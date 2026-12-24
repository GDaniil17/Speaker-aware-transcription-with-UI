"""Measure the packed project's scripts in a fresh Chrome test profile."""

import sys
import tempfile
from pathlib import Path

from playwright.sync_api import sync_playwright

root = Path(__file__).resolve().parent
video = Path(sys.argv[1]).resolve()
onset = float(sys.argv[2])
with tempfile.TemporaryDirectory() as tmp, sync_playwright() as pw:
    ctx = pw.chromium.launch_persistent_context(
        tmp,
        channel="chrome",
        headless=True,
        ignore_default_args=["--disable-extensions"],
        args=["--enable-unsafe-extension-debugging", "--autoplay-policy=no-user-gesture-required"],
    )
    cdp = ctx.browser.new_browser_cdp_session()
    ext = cdp.send("Extensions.loadUnpacked", {"path": str(root / "dist/chromium")})["id"]
    page = ctx.pages[0]
    page.route(
        "http://127.0.0.1:8419/**",
        lambda r: (
            r.fulfill(path=video, content_type="video/mp4")
            if r.request.url.endswith("mp4")
            else r.fulfill(
                body='<video width="640" src="/clip.mp4"></video>', content_type="text/html"
            )
        ),
    )
    page.goto("http://127.0.0.1:8419/")
    popup = ctx.new_page()
    popup.goto(f"chrome-extension://{ext}/popup.html")
    popup.evaluate(
        "key=>document.querySelector('#key').value=key", (root / ".key").read_text().strip()
    )
    page.bring_to_front()
    page.evaluate("window.v=document.querySelector('video');void 0")
    page.evaluate("""async()=>{const blob=await (await fetch('/clip.mp4')).blob();
        v.src=URL.createObjectURL(blob)}""")
    page.evaluate(
        """start=>{
        const track=v.addTextTrack("subtitles","Test","en");
        track.mode="showing";
        track.addCue(new VTTCue(start,start+2,"Second line"));
    }""",
        onset,
    )
    dev = ctx.new_cdp_session(page)
    worlds = []
    dev.on("Runtime.executionContextCreated", lambda event: worlds.append(event["context"]))
    dev.send("Runtime.enable")
    for arg in sys.argv[3:]:
        engine, _, start = arg.partition("@")
        page.evaluate("t=>{v.pause();v.currentTime=t}", float(start or 0))
        page.wait_for_function("!v.seeking && v.readyState>=3")
        assert abs(page.evaluate("v.currentTime") - float(start or 0)) < 0.1
        popup.evaluate("e=>{model.value=e;lang.value='ja'}", engine)
        page.evaluate("v.play()")
        zero = page.evaluate("performance.now()-v.currentTime*1000")
        popup.evaluate("run(true)")
        print(arg, popup.locator("#status").text_content(), flush=True)
        world = next(w for w in worlds if w["origin"] == f"chrome-extension://{ext}")

        def evaluate(code, world=world):
            return dev.send(
                "Runtime.evaluate",
                {"expression": code, "contextId": world["id"], "returnByValue": True},
            )["result"].get("value")

        evaluate("""window.last=null;window.results=[];window.watch=setInterval(()=>{
  const el=document.body.lastElementChild;
  const line=chrome.dom.openOrClosedShadowRoot(el)?.firstChild;
  if(line&&line.textContent!==window.last){
    window.last=line.textContent;
    results.push([document.querySelector('video').currentTime,performance.now(),window.last,line.nextSibling.textContent])
  }},10);void 0""")
        page.wait_for_timeout(17500 - 1000 * float(start or 0))
        for t, ms, text, second in evaluate("clearInterval(watch);results"):
            if text:
                print(
                    round(t, 2), round((ms - zero) / 1000 - onset, 2), text[:75], second, flush=True
                )
        popup.evaluate("run(false)")
        assert page.evaluate("v.textTracks[0].mode") == "showing"
    ctx.close()
