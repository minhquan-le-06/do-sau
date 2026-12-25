package app.dosau

import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertThrows
import org.junit.Test

class WireTest {
    private fun bytes(size: Int, fill: ByteBuffer.() -> Unit): ByteArray = ByteBuffer.allocate(size).order(ByteOrder.LITTLE_ENDIAN).apply(fill).array()

    @Test
    fun `a question of the page is read as it was written`() {
        val request = Request(bytes(16 + 4 * 6) {
            putInt(7).putInt(Request.DEPTH).putInt(2).putInt(1)
            for (i in 0 until 6) putFloat(i / 2f)
        })
        assertEquals(listOf(7, Request.DEPTH, 2, 1), listOf(request.ticket, request.job, request.width, request.height))
        val values = FloatArray(request.values.remaining()).also { request.values.get(it) }
        assertArrayEquals(floatArrayOf(0f, .5f, 1f, 1.5f, 2f, 2.5f), values, 0f)
        assertEquals(true, request.values.isDirect)
    }

    @Test
    fun `an answer holds the ticket, the size and every value`() {
        val read = ByteBuffer.wrap(answer(9, Grid(FloatBuffer.wrap(floatArrayOf(1f, -2.5f)), 2, 1))).order(ByteOrder.LITTLE_ENDIAN)
        assertEquals(listOf(9, 1, 2, 1), List(4) { read.getInt() })
        assertEquals(listOf(1f, -2.5f), List(2) { read.getFloat() })
        assertEquals(0, read.remaining())
    }

    @Test
    fun `a refusal says why`() {
        val read = refusal(3, "thiếu bộ nhớ")
        assertEquals(listOf(3, 0), ByteBuffer.wrap(read).order(ByteOrder.LITTLE_ENDIAN).let { listOf(it.getInt(), it.getInt()) })
        assertEquals("thiếu bộ nhớ", String(read, 16, read.size - 16))
    }

    @Test
    fun `only pictures and videos are kept`() {
        assertEquals("image/png", kindOf("tach-ca-phe-ban-do.png"))
        assertEquals("image/jpeg", kindOf("a.b-xoa-phong.JPG"))
        assertEquals("video/webm", kindOf("anh-3d.webm"))
        assertThrows(java.io.IOException::class.java) { kindOf("anh.apk") }
    }

    @Test
    fun `slow cores get no thread`() {
        assertEquals(4, threadsFor(emptyList()))
        assertEquals(2, threadsFor(List(6) { 2_000_000 } + List(2) { 2_900_000 })) // 6 small, 2 large
        assertEquals(6, threadsFor(List(6) { 3_600_000 } + List(2) { 4_600_000 })) // 8 large ones
        assertEquals(4, threadsFor(List(4) { 1_800_000 } + List(3) { 2_800_000 } + 3_200_000))
        assertEquals(2, threadsFor(listOf(2_000_000)))
    }
}
