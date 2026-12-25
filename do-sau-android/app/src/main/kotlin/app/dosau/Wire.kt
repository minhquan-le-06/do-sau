package app.dosau

import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer
import org.json.JSONObject

// What the page and the app send each other as raw bytes. The other side is in src/main/page: networks.js and android.js.

private const val HEAD = 16

/** A question of networks.js: four whole numbers, then the numbers a network reads. */
class Request(bytes: ByteArray) {
    val job: Int
    val width: Int
    val height: Int
    val values: FloatBuffer // outside the Java heap, where the networks can read it in place

    init {
        val all = ByteBuffer.allocateDirect(bytes.size).order(ByteOrder.nativeOrder()).put(bytes).rewind() as ByteBuffer
        job = all.getInt(4)
        width = all.getInt(8)
        height = all.getInt(12)
        values = (all.position(HEAD) as ByteBuffer).slice().order(ByteOrder.nativeOrder()).asFloatBuffer()
    }

    companion object {
        const val GET_READY = 0
        const val DEPTH = 1
        const val SHARES = 2
    }
}

/** The first number of a question. Its answer carries it too. */
fun ticketOf(question: ByteArray): Int = ByteBuffer.wrap(question).order(ByteOrder.nativeOrder()).getInt()

/** One number per point of a picture, or for [Request.GET_READY] only a width that says how many threads there are. */
class Grid(val values: FloatBuffer, val width: Int, val height: Int)

fun answer(ticket: Int, grid: Grid): ByteArray {
    val all = ByteBuffer.allocate(HEAD + 4 * grid.values.remaining()).order(ByteOrder.nativeOrder())
    all.putInt(ticket).putInt(1).putInt(grid.width).putInt(grid.height)
    all.asFloatBuffer().put(grid.values)
    return all.array()
}

fun refusal(ticket: Int, reason: String): ByteArray {
    val text = reason.toByteArray()
    return ByteBuffer.allocate(HEAD + text.size).order(ByteOrder.nativeOrder()).putInt(ticket).putInt(0).putInt(0).putInt(0).put(text).array()
}

/** A finished picture or video: how long the JSON is, the JSON with its name, and the file itself. */
class Finished(bytes: ByteArray) {
    val name: String
    val file: ByteBuffer

    init {
        val all = ByteBuffer.wrap(bytes).order(ByteOrder.nativeOrder())
        val head = ByteArray(all.getInt())
        all.get(head)
        name = JSONObject(String(head)).getString("name")
        file = all.slice()
    }
}
