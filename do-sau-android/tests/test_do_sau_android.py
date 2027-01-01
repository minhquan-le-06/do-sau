"""The Android app packs the page of do-sau and adds a little to it. These tests fail when a change to the page breaks that.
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
    made = {"shoot", "shoot-again", "saved", "lean", "wallpaper"}  # by android.js itself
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


def test_the_wallpaper_finds_what_it_takes_from_the_3d_tab():
    solid, app, wall = read(STATIC / "solid.js"), read(STATIC / "app.js"), read(APP / "src" / "main" / "kotlin" / "app" / "dosau" / "Relief.kt")
    programs = [re.search(rf"const {name} = `([^`]*)`", solid) for name in ("VERTEX", "FRAGMENT")]  # as app/build.gradle.kts looks for them
    assert all(programs)
    for program in programs:
        assert program[1].startswith("#version 300 es") and program[1].isascii() and "${" not in program[1]
    declared = set(re.findall(r"\buniform \w+ ([\w, ]+);", programs[0][1] + programs[1][1]))
    names = {name.strip() for line in declared for name in line.split(",")}
    off = {"grey"}  # for red-cyan glasses. OpenGL starts every uniform at zero, which is what a wallpaper needs here
    assert names - off == set(re.findall(r'"(\w+)"', re.search(r"val at = listOf\((.*?)\)", wall)[1]))
    # android.js takes the pictures on their way through keep(), and both sides work out the eye and the zoom alike
    assert "this.keep(this.front, [photo, depth])" in solid and "this.keep(this.back, background(" in solid
    for sum_ in ("0.55 * Math.min(1, this.aspect), reachY = 0.35", "relief / 2 / (3 - relief / 2)", "1 / (1 - shift * Math.max((reachX + apart) / this.aspect, reachY))", "apart = eyes ? APART : 0"):
        assert sum_ in solid, f"solid.js now works out {sum_} in another way: change Relief.kt too"
    assert '($("relief").value / 100) * 1.6' in app and '($("relief").value / 100) * 1.6' in read(OWN / "android.js")


def test_only_android_can_start_the_wallpapers():
    services = re.findall(r"<service.*?</service>", read(APP / "src" / "main" / "AndroidManifest.xml"), re.S)
    assert all('android:permission="android.permission.BIND_WALLPAPER"' in service for service in services)
    walls = re.search(r"val WALLS = listOf\((.*?)\)", read(APP / "src" / "main" / "kotlin" / "app" / "dosau" / "Wallpaper.kt"))[1]
    assert re.findall(r"(\w+)::", walls) == [re.search(r'android:name="\.(\w+)"', service)[1] for service in services]
