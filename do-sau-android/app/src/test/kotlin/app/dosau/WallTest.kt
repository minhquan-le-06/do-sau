package app.dosau

import android.graphics.Bitmap
import android.graphics.Color
import java.io.ByteArrayOutputStream
import java.io.IOException
import java.nio.ByteBuffer
import java.nio.ByteOrder
import org.json.JSONArray
import org.json.JSONObject
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertThrows
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.annotation.GraphicsMode

@RunWith(RobolectricTestRunner::class)
@GraphicsMode(GraphicsMode.Mode.NATIVE)
class WallTest {
    @get:Rule val folder = TemporaryFolder()

    private fun picture(width: Int, colour: Int): ByteArray {
        val bitmap = Bitmap.createBitmap(width, 2, Bitmap.Config.ARGB_8888).apply { eraseColor(colour) }
        return ByteArrayOutputStream().also { bitmap.compress(Bitmap.CompressFormat.PNG, 100, it) }.toByteArray()
    }

    /** As android.js sends it. */
    private fun parcel(vararg files: ByteArray): ByteArray {
        val head = JSONObject().put("wallpaper", 1).put("relief", 0.8).put("sizes", JSONArray(files.map { it.size })).toString().toByteArray()
        return ByteBuffer.allocate(4 + head.size + files.sumOf { it.size }).order(ByteOrder.LITTLE_ENDIAN)
            .putInt(head.size).put(head).apply { files.forEach(::put) }.array()
    }

    @Test
    fun `a saved file arrives with its name, and nothing around it`() {
        val head = """{"name":"Ảnh chụp-3d.png"}""".toByteArray()
        val parcel = Parcel(ByteBuffer.allocate(4 + head.size + 3).order(ByteOrder.LITTLE_ENDIAN).putInt(head.size).put(head).put(byteArrayOf(1, 2, 3)).array())
        assertEquals("Ảnh chụp-3d.png", parcel.head.getString("name"))
        assertArrayEquals(byteArrayOf(1, 2, 3), ByteArray(parcel.files.remaining()).also { parcel.files.get(it) })
    }

    @Test
    fun `the four pictures of the wallpaper come out in order`() {
        val colours = listOf(Color.RED, Color.GREEN, Color.BLUE, Color.WHITE)
        val layers = Layers(parcel(*colours.mapIndexed { i, colour -> picture(i + 3, colour) }.toTypedArray()))
        assertEquals(0.8f, layers.relief)
        assertEquals(listOf(3, 4, 5, 6), layers.pictures.map { it.width })
        assertEquals(colours, layers.pictures.map { it.getPixel(1, 1) })
    }

    @Test
    fun `a broken or short parcel is refused`() {
        assertThrows(IOException::class.java) { Layers(parcel(picture(3, Color.RED))) }
        val whole = picture(3, Color.RED)
        assertThrows(IOException::class.java) { Layers(parcel(whole, whole, whole, byteArrayOf(1, 2, 3))) }
    }

    @Test
    fun `a new picture takes the place of the old one, and leaves the other walls alone`() {
        for (wall in WALLS) assertFalse(onTheWall(folder.root, wall).exists())
        for (content in listOf(byteArrayOf(1, 2, 3), byteArrayOf(4))) {
            hangUp(folder.root, Wallpaper::class.java, content)
            assertArrayEquals(content, onTheWall(folder.root, Wallpaper::class.java).readBytes())
        }
        hangUp(folder.root, Wallpaper3::class.java, byteArrayOf(5))
        assertArrayEquals(byteArrayOf(4), onTheWall(folder.root, Wallpaper::class.java).readBytes())
        assertEquals(2, folder.root.list()?.size)
    }
}
