"""The Android app packs the page of projects/do-sau and adds a little to it. These tests fail when a change to the page breaks that.
They need neither the Android SDK nor a phone; tests/phone_check.cjs uses the app itself."""
import pathlib
import re

APP = pathlib.Path(__file__).parents[1] / "app"
OWN = APP / "src" / "main" / "page"
STATIC = APP.parents[1] / "do-sau" / "do_sau" / "static"


def read(path):
    return path.read_text(encoding="utf-8")


def exports(script):
    return set(re.findall(r"^export (?:async )?(?:function|const|let|class) (\w+)", script, re.M))


def test_both_ways_to_run_the_networks_offer_the_same():
    browser, android = exports(read(STATIC / "networks.js")), exports(read(OWN / "networks.js"))
    assert browser == android
    used = set(re.findall(r"(?<!/)\bnetworks\.(\w+)", read(STATIC / "engine.js")))
    assert used and used <= android


def test_both_use_the_same_model():
    browser, build = read(STATIC / "networks.js"), read(APP / "build.gradle.kts")
    assert re.search(r'url: "(.+?)"', browser)[1] == re.search(r'address = "(.+?)"', build)[1]
    assert re.search(r'sha256: "(\w{64})"', browser)[1] == re.search(r'sha256 = "(\w{64})"', build)[1]


def test_everything_the_app_reaches_for_is_on_the_page():
    script, page = read(OWN / "android.js"), read(STATIC / "index.html")
    made = {"shoot", "shoot-again", "saved", "lean"}  # by android.js itself
    needed = set(re.findall(r'\$\("([\w-]+)"\)', script)) - made
    assert len(needed) > 5
    assert not [one for one in needed if f'id="{one}"' not in page]
    for selector in re.findall(r'say\("([^"]+)"', script):
        name = re.match(r"[.#]([\w-]+)", selector)[1]
        assert f'id="{name}"' in page or f'class="{name}"' in page, selector


def test_the_page_still_opens_and_saves_the_way_the_app_listens_for():
    page, script = read(STATIC / "index.html"), read(STATIC / "app.js")
    assert '<script type="module" src="app.js">' in page  # the build puts android.js before it
    assert '$("file").click()' in script and '$("file").onchange' in script
    assert "link.download = name" in script and "link.click()" in script


def test_no_permission_is_asked_for():
    asked = re.findall(r"<uses-permission[^>]*>", read(APP / "src" / "main" / "AndroidManifest.xml"))
    assert asked and all('tools:node="remove"' in one for one in asked)
