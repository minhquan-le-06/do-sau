package app.dosau

import kotlin.math.PI
import kotlin.math.sin
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class LeanTest {
    private fun Lean.hold(aboutX: Float, aboutY: Float, turned: Float = 0f, times: Int = 10) = repeat(times) { turn(aboutX, aboutY, turned, 0.02f) }

    private fun Lean.settle() = repeat(200) { glide(1 / 60f) }

    @Test
    fun `the eye follows the phone and glides there`() {
        val lean = Lean()
        assertFalse(lean.due)
        lean.hold(0f, -0.7f) // 0.14 radians in all: 0.4 of the way, less what came back meanwhile
        assertTrue(lean.due)
        lean.glide(1 / 60f)
        assertEquals(0.12f * 0.39f, lean.x, 0.002f)
        lean.settle()
        assertFalse(lean.due)
        assertEquals(0.39f, lean.x, 0.01f)
        assertEquals(0f, lean.y, 0.001f)
    }

    @Test
    fun `it stays within reach, and comes back to the middle when the phone is held still`() {
        val lean = Lean()
        lean.hold(-5f, -5f, times = 50)
        lean.settle()
        assertEquals(1f, lean.x, 0.01f)
        assertEquals(-1f, lean.y, 0.01f)
        lean.hold(0f, 0f, times = 1000) // 20 seconds
        lean.settle()
        assertEquals(0f, lean.x, 0.02f)
        assertEquals(0f, lean.y, 0.02f)
    }

    /** The face stays where it is, straight above the middle of the screen, while the phone turns. So seen from the phone it turns the other way. */
    @Test
    fun `the eye is where the face is, as the turned phone sees it`() {
        val angle = 0.1f
        // For each way to hold it, where the screen's right and up point along the phone's own x and y axes
        val ways = listOf((1 to 0) to (0 to 1), (0 to -1) to (1 to 0), (-1 to 0) to (0 to -1), (0 to 1) to (-1 to 0))
        ways.forEachIndexed { quarters, (right, up) ->
            for ((aboutX, aboutY) in listOf(angle to 0f, -angle to 0f, 0f to angle, 0f to -angle)) {
                // (0, 0, 1) turned back about the x axis, or about the y axis
                val face = -sin(aboutY) to sin(aboutX)
                val lean = Lean()
                lean.hold(aboutX / 0.02f / 10, aboutY / 0.02f / 10, turned = (quarters * PI / 2).toFloat())
                lean.settle()
                val what = "turned $quarters quarters, $aboutX about x, $aboutY about y"
                assertEquals(what, (face.first * right.first + face.second * right.second) / 0.35f, lean.x, 0.02f)
                assertEquals(what, (face.first * up.first + face.second * up.second) / 0.35f, lean.y, 0.02f)
            }
        }
    }

    @Test
    fun `a pause counts as a tenth of a second at most`() {
        val lean = Lean()
        lean.turn(0f, -0.35f, 0f, 60f)
        lean.settle()
        assertEquals(0.1f, lean.x, 0.01f)
    }

    @Test
    fun `a photo covers every screen`() {
        for (aspect in listOf(0.46f, 0.75f, 1f, 1.5f, 2.2f)) for ((width, height) in listOf(1080 to 2400, 2400 to 1080, 1600 to 2560)) {
            val (across, tall) = covering(width, height, aspect)
            assertTrue(across >= width && tall >= height && (across == width || tall == height))
            assertEquals(aspect, across.toFloat() / tall, 0.002f)
        }
    }
}
