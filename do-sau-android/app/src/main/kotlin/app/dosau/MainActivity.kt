package app.dosau

import android.annotation.SuppressLint
import android.app.WallpaperManager
import android.content.ActivityNotFoundException
import android.content.ComponentName
import android.content.Intent
import android.content.pm.ShortcutInfo
import android.content.pm.ShortcutManager
import android.graphics.drawable.Icon
import android.hardware.Sensor
import android.hardware.SensorManager
import android.net.Uri
import android.os.Bundle
import android.os.SystemClock
import android.util.Log
import android.view.ViewGroup
import android.webkit.RenderProcessGoneDetail
import android.webkit.WebResourceRequest
import android.webkit.WebResourceResponse
import android.webkit.WebView
import android.webkit.WebViewClient
import android.widget.FrameLayout
import android.widget.TextView
import androidx.activity.ComponentActivity
import androidx.activity.SystemBarStyle
import androidx.activity.enableEdgeToEdge
import androidx.activity.result.PickVisualMediaRequest
import androidx.activity.result.contract.ActivityResultContracts.PickVisualMedia
import androidx.activity.result.contract.ActivityResultContracts.TakePicture
import androidx.core.content.FileProvider
import androidx.core.content.IntentCompat
import androidx.core.view.ViewCompat
import androidx.core.view.WindowInsetsCompat
import androidx.webkit.JavaScriptReplyProxy
import androidx.webkit.WebMessageCompat
import androidx.webkit.WebViewAssetLoader
import androidx.webkit.WebViewCompat
import androidx.webkit.WebViewFeature
import java.io.File
import java.util.concurrent.Executors
import org.json.JSONObject

private const val HOST = WebViewAssetLoader.DEFAULT_DOMAIN // stands for this app; nothing is asked of any server
private const val HOME = "https://$HOST/"

// What the two shortcuts at the app's icon ask for
const val TAKE = "app.dosau.TAKE"
const val PICK = "app.dosau.PICK"

/** The photo that another app hands over: to share, to open or to edit. */
fun photoIn(intent: Intent): Uri? = if (intent.action == Intent.ACTION_SEND) IntentCompat.getParcelableExtra(intent, Intent.EXTRA_STREAM, Uri::class.java) else intent.data

/** Shows the page and does for it what a page can't: run the networks, and exchange photos with other apps. */
class MainActivity : ComponentActivity() {
    private val photos by lazy { Photos(applicationContext) }
    private val errands = Executors.newSingleThreadExecutor() // reading and writing files
    private var web: WebView? = null
    private var page: JavaScriptReplyProxy? = null // there once the page listens
    private val unsaid = mutableListOf<String>() // for the page, until it listens
    private var opened = 0L // when the page was made
    private val crashes = mutableListOf<Long>() // of the page, in the last ten minutes
    private var latest: Photo? = null // from another app; opened again when the page has to be made anew
    private var place: JSONObject? = null // where the page was: for the same reason, see android.js
    private var shot: File? = null // where the camera puts its photo
    private var wanted = TO_OPEN // what the gallery was opened for: the id of an input of the page

    private val gallery = registerForActivityResult(PickVisualMedia()) { uri -> uri?.let { bring(it, wanted) } }
    private val camera = registerForActivityResult(TakePicture()) { taken -> if (taken) shot?.let { bring(addressOf(it)) } }

    override fun onCreate(savedInstanceState: Bundle?) {
        enableEdgeToEdge(SystemBarStyle.light(0, 0), SystemBarStyle.light(0, 0))
        super.onCreate(savedInstanceState)
        val state = savedInstanceState
        shot = state?.getString("shot")?.let(::File)
        wanted = state?.getString("wanted") ?: TO_OPEN
        latest = state?.getString("photo")?.let(::File)?.takeIf(File::exists)?.let { Photo(it, state.getString("name", "anh"), TO_OPEN) }
        place = state?.getString("place")?.let(::JSONObject)
        showPage()
        offerShortcuts()
        latest?.let(photos::stillWanted)
        comeBack()
        // An app that comes back from the list of recent apps gets its old intent once more.
        if (state == null && intent.flags and Intent.FLAG_ACTIVITY_LAUNCHED_FROM_HISTORY == 0) bringFrom(intent)
    }

    /** Whoever opens the app again after it gave up on the page gets another try. */
    override fun onStart() {
        super.onStart()
        if (crashes.size < 3) return
        crashes.clear()
        showPage()
        comeBack()
    }

    override fun onNewIntent(intent: Intent) {
        super.onNewIntent(intent)
        bringFrom(intent)
    }

    override fun onSaveInstanceState(outState: Bundle) {
        super.onSaveInstanceState(outState)
        outState.putString("shot", shot?.path)
        outState.putString("wanted", wanted)
        outState.putString("photo", latest?.file?.path)
        outState.putString("name", latest?.name)
        outState.putString("place", place?.toString())
    }

    override fun onDestroy() {
        page = null
        web?.destroy()
        errands.shutdown()
        super.onDestroy()
    }

    // The page

    @SuppressLint("SetJavaScriptEnabled") // the only page here is the app's own
    private fun showPage() {
        val frame = FrameLayout(this)
        setContentView(frame, ViewGroup.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.MATCH_PARENT))
        ViewCompat.setOnApplyWindowInsetsListener(frame) { view, insets ->
            val taken = insets.getInsets(WindowInsetsCompat.Type.systemBars() or WindowInsetsCompat.Type.displayCutout() or WindowInsetsCompat.Type.ime())
            view.setPadding(taken.left, taken.top, taken.right, taken.bottom)
            WindowInsetsCompat.CONSUMED
        }
        if (!WebViewFeature.isFeatureSupported(WebViewFeature.WEB_MESSAGE_LISTENER) || !WebViewFeature.isFeatureSupported(WebViewFeature.WEB_MESSAGE_ARRAY_BUFFER)) {
            return say(frame, "Điện thoại này có Android System WebView quá cũ. Hãy cập nhật nó trong CH Play rồi mở lại app.")
        }
        if (crashes.size >= 3) {
            return say(frame, "Android System WebView của điện thoại này cứ bị dừng, vì thiếu bộ nhớ hoặc vì đã cũ. Hãy đóng bớt app khác, cập nhật nó trong CH Play rồi mở lại app.")
        }
        opened = SystemClock.elapsedRealtime()
        WebView.setWebContentsDebuggingEnabled(applicationInfo.flags and android.content.pm.ApplicationInfo.FLAG_DEBUGGABLE != 0)
        val web = WebView(this)
        this.web = web
        web.settings.javaScriptEnabled = true
        web.settings.domStorageEnabled = true
        web.settings.allowContentAccess = false
        web.settings.allowFileAccess = false
        web.overScrollMode = WebView.OVER_SCROLL_NEVER
        web.webViewClient = Client()
        WebViewCompat.addWebMessageListener(web, "phoneNetworks", setOf("https://$HOST")) { _, message, _, _, reply ->
            if (message.type == WebMessageCompat.TYPE_ARRAY_BUFFER) (application as App).networks.ask(message.arrayBuffer) { answer ->
                runOnUiThread { runCatching { reply.postMessage(answer) } } // the page may be gone by now
            }
        }
        WebViewCompat.addWebMessageListener(web, "phone", setOf("https://$HOST")) { _, message, _, _, reply ->
            if (message.type == WebMessageCompat.TYPE_ARRAY_BUFFER) receive(message.arrayBuffer) else obey(JSONObject(message.data ?: "{}"), reply)
        }
        frame.addView(web, FrameLayout.LayoutParams(FrameLayout.LayoutParams.MATCH_PARENT, FrameLayout.LayoutParams.MATCH_PARENT))
        web.loadUrl(HOME)
    }

    private fun say(frame: FrameLayout, words: String) {
        val text = TextView(this)
        text.text = words
        text.textSize = 18f
        text.setPadding(60, 60, 60, 60)
        frame.addView(text)
    }

    private inner class Client : WebViewClient() {
        private val assets = WebViewAssetLoader.AssetsPathHandler(applicationContext)
        private val loader = WebViewAssetLoader.Builder()
            .addPathHandler("/photo/") { path -> photoAt(path) }
            .addPathHandler("/") { path -> assets.handle("page/" + path.ifEmpty { "index.html" }) }
            .build()

        private fun photoAt(name: String): WebResourceResponse? {
            val file = File(photos.folder, name)
            return if (file.parentFile == photos.folder && file.isFile) WebResourceResponse("application/octet-stream", null, file.inputStream()) else null
        }

        override fun shouldInterceptRequest(view: WebView, request: WebResourceRequest) = loader.shouldInterceptRequest(request.url)

        override fun shouldOverrideUrlLoading(view: WebView, request: WebResourceRequest) = !request.url.toString().startsWith(HOME)

        /** Android stops the page's process when memory is short, most of all in the background. Begin anew, with the same photo. */
        override fun onRenderProcessGone(view: WebView, detail: RenderProcessGoneDetail): Boolean {
            Log.w("DoSau", "the page's process is gone, crashed: ${detail.didCrash()}")
            page = null
            val now = SystemClock.elapsedRealtime()
            crashes.removeAll { now - it > 600_000 }
            if (detail.didCrash() || now - opened < 60_000) crashes.add(now) // one that ends as soon as it opens would begin anew forever
            if (detail.didCrash()) { // maybe because of the photo
                latest = null
                place = null
            }
            showPage()
            view.destroy()
            if (crashes.size < 3) comeBack() // or onStart does
            return true
        }
    }

    /** The new page opens what the old one had open. */
    private fun comeBack() {
        if (place?.optBoolean("sample") != true) latest?.let(::hand)
        place?.let { tell("place", it) }
    }

    private fun tell(what: String, value: Any) = runOnUiThread {
        val text = JSONObject().put(what, value).toString()
        page?.postMessage(text) ?: unsaid.add(text)
    }

    /** What the buttons of the page ask for. See src/main/page/android.js. */
    private fun obey(order: JSONObject, reply: JavaScriptReplyProxy) {
        when (order.getString("do")) {
            "listen" -> {
                page = reply
                unsaid.forEach(reply::postMessage)
                unsaid.clear()
            }
            "place" -> place = order.getJSONObject("place")
            "pick" -> pick(order.optString("for", TO_OPEN))
            "camera" -> shoot()
            "share" -> open {
                val uri = Uri.parse(order.getString("uri"))
                val send = Intent(Intent.ACTION_SEND).setType(contentResolver.getType(uri)).putExtra(Intent.EXTRA_STREAM, uri)
                startActivity(
                    Intent.createChooser(send.addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION), null)
                        .putExtra(Intent.EXTRA_EXCLUDE_COMPONENTS, arrayOf(componentName)), // not back to this app
                )
            }
            "look" -> open {
                startActivity(
                    Intent.createChooser(Intent(Intent.ACTION_VIEW, Uri.parse(order.getString("uri"))).addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION), null)
                        .putExtra(Intent.EXTRA_EXCLUDE_COMPONENTS, arrayOf(componentName)),
                )
            }
        }
    }

    private fun open(other: () -> Unit) = try {
        other()
    } catch (error: ActivityNotFoundException) {
        Log.w("DoSau", "nobody does this", error)
        tell("problem", "Điện thoại này không có app nào làm được việc đó.")
    }

    private fun pick(place: String) = open {
        wanted = place
        gallery.launch(PickVisualMediaRequest(PickVisualMedia.ImageOnly))
    }

    private fun shoot() = open {
        val file = File(cacheDir, "camera/anh-chup.jpg")
        file.parentFile?.mkdirs()
        shot = file
        camera.launch(addressOf(file))
    }

    /** Holding the app's icon offers these. Not from a file in res/xml: Android would end the open page for such a one. */
    private fun offerShortcuts() {
        val offers = listOf(Triple(TAKE, R.string.take_photo, R.drawable.take_photo), Triple(PICK, R.string.pick_photo, R.drawable.pick_photo))
        getSystemService(ShortcutManager::class.java).dynamicShortcuts = offers.mapIndexed { place, (action, name, icon) ->
            ShortcutInfo.Builder(this, action).setShortLabel(getString(name)).setIcon(Icon.createWithResource(this, icon)).setRank(place)
                .setIntent(Intent(action, null, this, MainActivity::class.java)).build()
        }
    }

    // Photos in and out

    private fun addressOf(file: File): Uri = FileProvider.getUriForFile(this, "$packageName.files", file)

    private fun bringFrom(intent: Intent) {
        when (intent.action) {
            Intent.ACTION_SEND, Intent.ACTION_VIEW, Intent.ACTION_EDIT -> photoIn(intent)?.let { bring(it) } ?: tell("problem", "App kia không gửi kèm ảnh nào.")
            TAKE -> shoot()
            PICK -> pick(TO_OPEN)
        }
    }

    private fun bring(uri: Uri, wanted: String = TO_OPEN) = errands.execute {
        try {
            val photo = photos.take(uri, wanted)
            runOnUiThread { hand(photo) }
        } catch (error: Throwable) { // a huge photo may need more memory than there is
            Log.w("DoSau", "cannot take $uri", error)
            tell("problem", "Không đọc được ảnh này. Hãy thử một ảnh khác.")
        }
    }

    private fun hand(photo: Photo) {
        if (photo.wanted == TO_OPEN) {
            latest = photo
            place?.put("sample", false)
        }
        tell("photo", JSONObject().put("url", "photo/${photo.file.name}").put("name", photo.name).put("for", photo.wanted))
    }

    private fun receive(bytes: ByteArray) {
        val parcel = Parcel(bytes)
        if (parcel.head.has("wallpaper")) hang(bytes) else keep(parcel)
    }

    private fun keep(parcel: Parcel) = errands.execute {
        try {
            tell("saved", contentResolver.keep(parcel.head.getString("name"), parcel.files).toString())
        } catch (error: Throwable) {
            Log.w("DoSau", "cannot save", error)
            tell("problem", "Không lưu được vào thư viện ảnh. Có thể máy đã đầy.")
        }
    }

    // The wallpaper, see Wallpaper.kt

    private fun hang(bytes: ByteArray) = errands.execute {
        try {
            if (getSystemService(SensorManager::class.java).getDefaultSensor(Sensor.TYPE_GYROSCOPE) == null) {
                return@execute tell("problem", "Điện thoại này không có cảm biến xoay, nên hình nền 3D sẽ không nghiêng được.")
            }
            val wall = freeWall(this)
            hangUp(filesDir, wall, bytes)
            val ask = Intent(WallpaperManager.ACTION_CHANGE_LIVE_WALLPAPER) // Android shows it first and has its own button to take it
                .putExtra(WallpaperManager.EXTRA_LIVE_WALLPAPER_COMPONENT, ComponentName(this, wall))
            runOnUiThread {
                try {
                    startActivity(ask)
                } catch (error: ActivityNotFoundException) {
                    Log.w("DoSau", "no live wallpapers", error)
                    tell("problem", "Điện thoại này không dùng được hình nền động.")
                }
            }
        } catch (error: Throwable) {
            Log.w("DoSau", "cannot hang", error)
            tell("problem", "Không đặt được hình nền. Có thể máy đã đầy.")
        }
    }
}
