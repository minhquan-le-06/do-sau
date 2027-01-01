package app.dosau

import android.content.res.AssetManager
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.opengl.GLES30
import android.opengl.GLUtils
import java.io.File
import java.io.IOException
import java.nio.FloatBuffer
import java.nio.IntBuffer
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

/** Keeps the page's parcel as the picture of this wallpaper. The old one stays until the new one is whole. */
fun hangUp(folder: File, wall: Class<out Wallpaper>, parcel: ByteArray) {
    val part = File(folder, "wallpaper.part")
    part.writeBytes(parcel)
    if (!part.renameTo(onTheWall(folder, wall))) throw IOException("cannot replace the wallpaper")
}

fun onTheWall(folder: File, wall: Class<out Wallpaper>) = File(folder, wall.simpleName)

/** What the wallpaper draws from: colours and depth of the photo, and of what lies behind its near things. See solid.js. */
class Layers(parcel: ByteArray) {
    val relief: Float
    val pictures: List<Bitmap>

    init {
        val read = Parcel(parcel)
        relief = read.head.getDouble("relief").toFloat()
        val sizes = read.head.getJSONArray("sizes")
        var from = parcel.size - read.files.remaining()
        pictures = List(sizes.length()) {
            val size = sizes.getInt(it)
            val bitmap = BitmapFactory.decodeByteArray(parcel, from, size) ?: throw IOException("picture $it can't be read")
            from += size
            bitmap
        }
        if (pictures.size != 4) throw IOException("${pictures.size} pictures instead of 4")
    }
}

/** Draws the 3D photo as solid.js does, with the same two programs. Needs a current OpenGL ES 3 context. */
class Relief(assets: AssetManager, layers: Layers) {
    private class Net(val textures: IntArray, val points: Int, val faces: Int, val count: Int)

    private val program = link(assets)
    private val at = listOf("photo", "depth", "aspect", "relief", "eye", "zoom", "tall", "front").associateWith { GLES30.glGetUniformLocation(program, it) }
    private val corner = GLES30.glGetAttribLocation(program, "at")
    private val aspect = layers.pictures[0].run { width.toFloat() / height }
    private val relief = layers.relief
    private val front = net(layers.pictures.subList(0, 2), 640) // as on the page: with 360 the edge of an object shows teeth when the phone is tilted far
    private val back = net(layers.pictures.subList(2, 4), 240)

    /** `x` and `y` from -1 to 1 say where the eye is. Fills a screen of this size. */
    fun draw(x: Float, y: Float, width: Int, height: Int) {
        val (across, tall) = covering(width, height, aspect)
        GLES30.glViewport((width - across) / 2, (height - tall) / 2, across, tall)
        GLES30.glClearColor(0.04f, 0.12f, 0.24f, 1f)
        GLES30.glClear(GLES30.GL_COLOR_BUFFER_BIT)
        GLES30.glUseProgram(program)
        GLES30.glEnable(GLES30.GL_DEPTH_TEST)
        GLES30.glBlendFuncSeparate(GLES30.GL_SRC_ALPHA, GLES30.GL_ONE_MINUS_SRC_ALPHA, GLES30.GL_ZERO, GLES30.GL_ONE)
        val reachX = 0.55f * min(1f, aspect)
        val reachY = 0.35f
        val shift = relief / 2 / (3 - relief / 2)
        GLES30.glUniform1i(at.getValue("photo"), 0)
        GLES30.glUniform1i(at.getValue("depth"), 1)
        GLES30.glUniform1f(at.getValue("aspect"), aspect)
        GLES30.glUniform1f(at.getValue("relief"), relief)
        GLES30.glUniform2f(at.getValue("eye"), x * reachX, y * reachY)
        GLES30.glUniform1f(at.getValue("zoom"), 1 / (1 - shift * max(reachX / aspect, reachY)))
        GLES30.glUniform1f(at.getValue("tall"), tall.toFloat())
        for (net in listOf(back, front)) {
            GLES30.glUniform1i(at.getValue("front"), if (net === front) 1 else 0)
            if (net === front) GLES30.glEnable(GLES30.GL_BLEND) else GLES30.glDisable(GLES30.GL_BLEND)
            GLES30.glClear(GLES30.GL_DEPTH_BUFFER_BIT) // the front one always covers the back one
            net.textures.forEachIndexed { unit, texture ->
                GLES30.glActiveTexture(GLES30.GL_TEXTURE0 + unit)
                GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, texture)
            }
            GLES30.glBindBuffer(GLES30.GL_ARRAY_BUFFER, net.points)
            GLES30.glEnableVertexAttribArray(corner)
            GLES30.glVertexAttribPointer(corner, 2, GLES30.GL_FLOAT, false, 0, 0)
            GLES30.glBindBuffer(GLES30.GL_ELEMENT_ARRAY_BUFFER, net.faces)
            GLES30.glDrawElements(GLES30.GL_TRIANGLES, net.count, GLES30.GL_UNSIGNED_INT, 0)
        }
    }

    /** Gives back what the graphics chip holds for it. */
    fun clear() {
        for (net in listOf(front, back)) {
            GLES30.glDeleteTextures(2, net.textures, 0)
            GLES30.glDeleteBuffers(2, intArrayOf(net.points, net.faces), 0)
        }
        GLES30.glDeleteProgram(program)
    }

    private fun net(pictures: List<Bitmap>, long: Int): Net {
        val textures = IntArray(2)
        GLES30.glGenTextures(2, textures, 0)
        pictures.forEachIndexed { unit, picture ->
            GLES30.glActiveTexture(GLES30.GL_TEXTURE0 + unit)
            GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, textures[unit])
            GLUtils.texImage2D(GLES30.GL_TEXTURE_2D, 0, picture, 0)
            for (side in listOf(GLES30.GL_TEXTURE_WRAP_S, GLES30.GL_TEXTURE_WRAP_T)) GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D, side, GLES30.GL_CLAMP_TO_EDGE)
            for (zoom in listOf(GLES30.GL_TEXTURE_MIN_FILTER, GLES30.GL_TEXTURE_MAG_FILTER)) GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D, zoom, GLES30.GL_LINEAR)
        }
        val columns = max(2, (if (aspect >= 1) long.toFloat() else long * aspect).roundToInt())
        val rows = max(2, (if (aspect >= 1) long / aspect else long.toFloat()).roundToInt())
        val points = FloatArray((columns + 1) * (rows + 1) * 2)
        val faces = IntArray(columns * rows * 6)
        var p = 0
        var f = 0
        for (y in 0..rows) for (x in 0..columns) {
            points[p++] = x.toFloat() / columns
            points[p++] = y.toFloat() / rows
            if (x == columns || y == rows) continue
            val a = y * (columns + 1) + x
            val b = a + columns + 1
            faces[f++] = a
            faces[f++] = b
            faces[f++] = a + 1
            faces[f++] = a + 1
            faces[f++] = b
            faces[f++] = b + 1
        }
        val buffers = IntArray(2)
        GLES30.glGenBuffers(2, buffers, 0)
        GLES30.glBindBuffer(GLES30.GL_ARRAY_BUFFER, buffers[0])
        GLES30.glBufferData(GLES30.GL_ARRAY_BUFFER, points.size * 4, FloatBuffer.wrap(points), GLES30.GL_STATIC_DRAW)
        GLES30.glBindBuffer(GLES30.GL_ELEMENT_ARRAY_BUFFER, buffers[1])
        GLES30.glBufferData(GLES30.GL_ELEMENT_ARRAY_BUFFER, faces.size * 4, IntBuffer.wrap(faces), GLES30.GL_STATIC_DRAW)
        return Net(textures, buffers[0], buffers[1], faces.size)
    }

    private fun link(assets: AssetManager): Int {
        val program = GLES30.glCreateProgram()
        for ((kind, name) in listOf(GLES30.GL_VERTEX_SHADER to "solid.vert", GLES30.GL_FRAGMENT_SHADER to "solid.frag")) {
            val shader = GLES30.glCreateShader(kind)
            GLES30.glShaderSource(shader, assets.open(name).use { it.readBytes().decodeToString() })
            GLES30.glCompileShader(shader)
            GLES30.glAttachShader(program, shader)
            GLES30.glDeleteShader(shader) // goes when the program goes
        }
        GLES30.glLinkProgram(program)
        val fine = IntArray(1)
        GLES30.glGetProgramiv(program, GLES30.GL_LINK_STATUS, fine, 0)
        if (fine[0] == 0) throw IOException("the programs of solid.js don't link: ${GLES30.glGetProgramInfoLog(program)}")
        return program
    }
}
