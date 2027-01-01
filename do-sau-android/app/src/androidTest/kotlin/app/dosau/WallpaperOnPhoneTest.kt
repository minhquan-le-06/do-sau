package app.dosau

import android.Manifest
import android.app.Activity
import android.app.WallpaperManager
import android.content.ComponentName
import android.content.ContentValues
import android.content.Intent
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Color
import android.graphics.SurfaceTexture
import android.opengl.GLES30
import android.os.Build
import android.os.Bundle
import android.provider.MediaStore
import android.view.Surface
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import java.io.File
import java.nio.ByteBuffer
import kotlin.math.abs
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Assume.assumeTrue
import org.junit.Test
import org.junit.runner.RunWith

/** See the manifest beside the assets. It runs as an app of its own, so it can also be the gallery that hands over a photo: `hand` is how. */
class Through : Activity() {
    override fun onCreate(state: Bundle?) {
        super.onCreate(state)
        val how = intent.getStringExtra("hand") ?: return
        val uri = contentResolver.insert(MediaStore.Images.Media.EXTERNAL_CONTENT_URI, ContentValues().apply { put(MediaStore.MediaColumns.MIME_TYPE, "image/jpeg") })!!
        contentResolver.openOutputStream(uri)!!.use { to -> assets.open("middle.jpg").use { it.copyTo(to) } }
        startActivity(Intent(how).setDataAndType(uri, "image/jpeg").setPackage("app.dosau").addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION))
    }
}

/** On a phone or an emulator: the wallpaper draws what the tab Ảnh 3D draws, and Android takes it. The assets were made by tests/wall_samples.cjs. */
@RunWith(AndroidJUnit4::class)
class WallpaperOnPhoneTest {
    private val tools = InstrumentationRegistry.getInstrumentation()
    private val app = tools.targetContext

    private fun sample(name: String) = tools.context.assets.open(name).use { it.readBytes() }

    /** How far two pictures are apart, 0 to 255, on average over every point and colour. */
    private fun apart(one: Bitmap, other: Bitmap): Double {
        assertEquals(one.width to one.height, other.width to other.height)
        val (a, b) = listOf(one, other).map { bitmap -> IntArray(bitmap.width * bitmap.height).also { bitmap.getPixels(it, 0, bitmap.width, 0, 0, bitmap.width, bitmap.height) } }
        return a.indices.sumOf { abs(Color.red(a[it]) - Color.red(b[it])) + abs(Color.green(a[it]) - Color.green(b[it])) + abs(Color.blue(a[it]) - Color.blue(b[it])) } / (3.0 * a.size)
    }

    private fun keep(bitmap: Bitmap, name: String) = File(app.externalCacheDir, name).outputStream().use { bitmap.compress(Bitmap.CompressFormat.PNG, 100, it) }

    @Test
    fun drawsWhatThePageDraws() {
        val (width, height) = 600 to 400
        val canvas = Canvas(Surface(SurfaceTexture(false).apply { setDefaultBufferSize(width, height) }))
        canvas.use()
        val relief = Relief(app.assets, Layers(sample("parcel")))
        fun picture(x: Float, y: Float): Bitmap {
            relief.draw(x, y, width, height)
            val points = ByteBuffer.allocateDirect(width * height * 4)
            GLES30.glReadPixels(0, 0, width, height, GLES30.GL_RGBA, GLES30.GL_UNSIGNED_BYTE, points)
            assertEquals(GLES30.GL_NO_ERROR, GLES30.glGetError())
            return Bitmap.createBitmap(IntArray(width * height) {
                val from = ((height - 1 - it / width) * width + it % width) * 4 // OpenGL begins at the bottom
                Color.rgb(points[from].toInt() and 255, points[from + 1].toInt() and 255, points[from + 2].toInt() and 255)
            }, width, height, Bitmap.Config.ARGB_8888)
        }
        val (middle, aside) = picture(0f, 0f) to picture(0.8f, -0.6f)
        relief.clear()
        canvas.close()
        keep(middle, "middle.png")
        keep(aside, "aside.png")
        val (pageMiddle, pageAside) = listOf("middle.jpg", "aside.jpg").map { name -> sample(name).let { BitmapFactory.decodeByteArray(it, 0, it.size) } }
        val near = listOf(apart(middle, pageMiddle), apart(aside, pageAside))
        val far = apart(aside, pageMiddle)
        println("apart from the page: $near, between two eyes: $far")
        assertTrue("$near", near.all { it < 2.5 })
        assertTrue("the eye moves the picture: $far", far > 3 * near.max())
    }

    @Test
    fun androidShowsIt() {
        assumeTrue("nobody's own wallpaper is taken down for a test", Build.HARDWARE in listOf("ranchu", "goldfish"))
        hangUp(app.filesDir, Wallpaper::class.java, sample("parcel"))
        val shell = tools.uiAutomation
        // What the button of Android's own preview does. Only Android and the shell may do it without asking.
        shell.adoptShellPermissionIdentity("android.permission.SET_WALLPAPER_COMPONENT", Manifest.permission.SET_WALLPAPER)
        val manager = WallpaperManager.getInstance(app)
        WallpaperManager::class.java.getMethod("setWallpaperComponent", ComponentName::class.java).invoke(manager, ComponentName(app, Wallpaper::class.java))
        shell.dropShellPermissionIdentity()
        assertEquals(app.packageName, manager.wallpaperInfo?.packageName)
        assertTrue("the next picture goes to another one", freeWall(app) != Wallpaper::class.java)
        tools.context.startActivity(Intent(tools.context, Through::class.java).addFlags(Intent.FLAG_ACTIVITY_NEW_TASK))
        var seen: Bitmap? = null
        for (i in 1..60) { // an emulator without hardware help needs a while
            Thread.sleep(2000)
            seen = shell.takeScreenshot()?.copy(Bitmap.Config.ARGB_8888, false) ?: continue
            if (colours(seen) > 200) break
        }
        keep(seen!!, "home.png")
        assertTrue("the photo is on the wall", colours(seen) > 200)
    }

    private fun colours(bitmap: Bitmap): Int = (0 until 4000).map { bitmap.getPixel(it * 7919 % bitmap.width, it * 104729 % bitmap.height) }.toSet().size
}
