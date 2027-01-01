package app.dosau

import android.content.ContentValues
import android.content.Intent
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Canvas as Pen
import android.graphics.Color
import android.graphics.Paint
import android.media.ExifInterface
import android.net.Uri
import android.provider.MediaStore
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.concurrent.ArrayBlockingQueue
import java.util.concurrent.TimeUnit
import kotlin.math.sqrt
import org.junit.After
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith

/** On a phone or an emulator: what Android itself does with photos, the gallery and the networks. Leaves nothing in the gallery. */
@RunWith(AndroidJUnit4::class)
class PhotosOnPhoneTest {
    private val tools = InstrumentationRegistry.getInstrumentation()
    private val app = tools.targetContext
    private val gallery = app.contentResolver
    private val photos = Photos(app)
    private val made = mutableListOf<Uri>()

    @After
    fun tidy() = made.forEach { gallery.delete(it, null, null) }

    private fun inGallery(name: String, kind: String, write: (java.io.OutputStream) -> Unit): Uri {
        val about = ContentValues().apply {
            put(MediaStore.MediaColumns.DISPLAY_NAME, name)
            put(MediaStore.MediaColumns.MIME_TYPE, kind)
        }
        val uri = gallery.insert(MediaStore.Images.Media.EXTERNAL_CONTENT_URI, about)!!
        made += uri
        gallery.openOutputStream(uri)!!.use(write)
        return uri
    }

    private fun sample(name: String) = tools.context.assets.open(name).use { it.readBytes() }

    @Test
    fun aPhotoOfAnIphoneBecomesOneThatThePageReads() {
        val photo = photos.take(inGallery("IMG_0001.heic", "image/heic") { it.write(sample("iphone.heic")) }, TO_OPEN)
        val read = BitmapFactory.decodeFile(photo.file.path)
        assertEquals(listOf(96, 64), listOf(read.width, read.height))
        assertTrue(Color.red(read.getPixel(10, 10)) > 200 && Color.blue(read.getPixel(80, 50)) > 130) // as in test_do_sau_imaging.py
        assertEquals("IMG_0001.heic", photo.name)
    }

    @Test
    fun anOrdinaryPhotoIsTheSameFile() {
        val bytes = app.assets.open("page/mau.jpg").use { it.readBytes() }
        val photo = photos.take(inGallery("mau.jpg", "image/jpeg") { it.write(bytes) }, TO_OPEN)
        assertArrayEquals(bytes, photo.file.readBytes())
    }

    @Test
    fun aHugeSidewaysPhotoComesSmallerAndUpright() {
        val uri = inGallery("to.jpg", "image/jpeg") { to ->
            val large = Bitmap.createBitmap(6400, 4000, Bitmap.Config.RGB_565).apply { eraseColor(Color.BLUE) }
            Pen(large).drawRect(0f, 0f, 3200f, 4000f, Paint().apply { color = Color.RED }) // the left half, which is the upper one when upright
            large.compress(Bitmap.CompressFormat.JPEG, 80, to)
            large.recycle()
        }
        gallery.openFileDescriptor(uri, "rw")!!.use {
            ExifInterface(it.fileDescriptor).apply { setAttribute(ExifInterface.TAG_ORIENTATION, "${ExifInterface.ORIENTATION_ROTATE_90}") }.saveAttributes()
        }
        val read = BitmapFactory.decodeFile(photos.take(uri, TO_OPEN).file.path)
        assertEquals(listOf(2560, 4096), listOf(read.width, read.height))
        assertTrue(Color.red(read.getPixel(1280, 500)) > 200 && Color.blue(read.getPixel(1280, 3500)) > 200)
    }

    @Test
    fun aBackdropLeavesTheOpenPhotoWhereItIs() {
        val uri = inGallery("nen.jpg", "image/jpeg") { to -> app.assets.open("page/mau.jpg").use { it.copyTo(to) } }
        val open = photos.take(uri, TO_OPEN)
        val backdrops = List(2) { photos.take(uri, "backdrop-file") }
        assertEquals(listOf(true, false, true), (listOf(open) + backdrops).map { it.file.exists() })
    }

    @Test
    fun aGalleryOpensAndEditsItsPhotoHere() {
        for (how in listOf(Intent.ACTION_VIEW, Intent.ACTION_EDIT)) {
            photos.folder.deleteRecursively()
            tools.context.startActivity(Intent(tools.context, Through::class.java).putExtra("hand", how).addFlags(Intent.FLAG_ACTIVITY_NEW_TASK or Intent.FLAG_ACTIVITY_CLEAR_TASK))
            val until = System.currentTimeMillis() + 60_000
            while (photos.folder.listFiles().isNullOrEmpty() && System.currentTimeMillis() < until) Thread.sleep(500)
            Thread.sleep(1000) // until it is whole
            assertArrayEquals(how, sample("middle.jpg"), photos.folder.listFiles()?.singleOrNull()?.readBytes())
        }
    }

    @Test
    fun picturesAndVideosLandInTheAlbum() {
        for ((name, shelf) in listOf("ảnh-3d.png" to "Pictures/Độ Sâu/", "ảnh-3d.mp4" to "Movies/Độ Sâu/")) {
            val bytes = if (name.endsWith("png")) sample("middle.jpg") else ByteArray(5000) { it.toByte() }
            val uri = gallery.keep(name, ByteBuffer.wrap(bytes))
            made += uri
            val columns = arrayOf(MediaStore.MediaColumns.RELATIVE_PATH, MediaStore.MediaColumns.IS_PENDING, MediaStore.MediaColumns.DISPLAY_NAME)
            gallery.query(uri, columns, null, null, null)!!.use {
                assertTrue(it.moveToFirst())
                assertEquals(shelf to 0, it.getString(0) to it.getInt(1))
                assertTrue(it.getString(2), it.getString(2).startsWith("ảnh-3d-20"))
            }
            assertArrayEquals(bytes, gallery.openInputStream(uri)!!.use { it.readBytes() })
        }
    }

    private val answers = ArrayBlockingQueue<ByteArray>(1)

    private fun Networks.answer(job: Int, width: Int, height: Int, values: FloatArray): Triple<Int, Int, FloatArray> {
        val question = ByteBuffer.allocate(16 + 4 * values.size).order(ByteOrder.nativeOrder()).putInt(7).putInt(job).putInt(width).putInt(height)
        question.asFloatBuffer().put(values)
        val started = System.nanoTime()
        ask(question.array()) { answers.put(it) }
        val bytes = answers.poll(15, TimeUnit.MINUTES)!! // an emulator without hardware help
        println("job $job of $width x $height: ${(System.nanoTime() - started) / 1e9} s")
        val answer = ByteBuffer.wrap(bytes).order(ByteOrder.nativeOrder())
        assertEquals(7, answer.getInt())
        assertEquals(if (bytes.size > 16) String(bytes, 16, minOf(bytes.size - 16, 200)) else "", 1, answer.getInt())
        val size = answer.getInt() to answer.getInt()
        return Triple(size.first, size.second, FloatArray((bytes.size - 16) / 4).also { answer.asFloatBuffer().get(it) })
    }

    /** The phone gives the depth that Python gives for the same photo, see tests/depth_sample.py. Only the ways to shrink the photo differ a little. */
    @Test
    fun theNetworksRun() {
        val networks = Networks(app.assets)
        assertTrue(networks.answer(Request.GET_READY, 0, 0, FloatArray(0)).first in 2..6)
        val (width, height) = 252 to 168
        val photo = Bitmap.createScaledBitmap(app.assets.open("page/mau.jpg").use(BitmapFactory::decodeStream), width, height, true)
        val points = IntArray(width * height).also { photo.getPixels(it, 0, width, 0, 0, width, height) }
        val colours = points.flatMap { listOf(Color.red(it), Color.green(it), Color.blue(it)) }
        val (mean, spread) = floatArrayOf(.485f, .456f, .406f) to floatArrayOf(.229f, .224f, .225f) // as modelInput() in imaging.js
        val input = FloatArray(3 * width * height) { i -> (colours[i % (width * height) * 3 + i / (width * height)] / 255f - mean[i / (width * height)]) / spread[i / (width * height)] }
        val (across, down, depth) = networks.answer(Request.DEPTH, width, height, input)
        assertEquals(listOf(width, height, width * height), listOf(across, down, depth.size))

        val python = sample("depth.png").let { BitmapFactory.decodeByteArray(it, 0, it.size) }
        val grey = FloatArray(width * height) { Color.red(python.getPixel(it % width, it / width)) / 255f }
        val alike = alike(depth, grey)
        println("depth on the phone and in Python go together by $alike")
        assertTrue("$alike", alike > 0.99)

        val (w, h) = 248 to 168 // squares of 8 points
        val (a, d, shares) = networks.answer(Request.SHARES, w, h, FloatArray(4 * w * h) { (it % 97) / 97f })
        assertEquals(listOf(w, h, w * h), listOf(a, d, shares.size))
        assertTrue(shares.all { it in -0.001f..1.001f })
    }

    private fun alike(one: FloatArray, other: FloatArray): Double {
        val (a, b) = one.average() to other.average()
        val both = one.indices.sumOf { (one[it] - a) * (other[it] - b) }
        return both / sqrt(one.sumOf { (it - a) * (it - a) } * other.sumOf { (it - b) * (it - b) })
    }

    private fun FloatArray.sumOf(of: (Float) -> Double) = fold(0.0) { sum, value -> sum + of(value) }
}
