package app.dosau

import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.exp
import kotlin.math.pow
import kotlin.math.sin

/** Where the eye in front of a 3D photo is, from -1 to 1, as the phone turns in the hand. The same sums as in android.js and app.js. */
class Lean {
    private var toX = 0f
    private var toY = 0f
    var x = 0f
        private set
    var y = 0f
        private set

    /** Adds up how fast the phone turns (radians per second about its own axes) and slowly comes back to the middle,
     *  so that every way to hold it is a good one. `turned`: how far the screen's picture is turned, in radians.
     *  The face stays where it is: when the right edge goes away from it, it is left of the middle as the screen sees it. */
    fun turn(aboutX: Float, aboutY: Float, turned: Float, seconds: Float) {
        val passed = seconds.coerceIn(0f, 0.1f)
        val across = -(aboutY * cos(turned) + aboutX * sin(turned))
        val up = aboutX * cos(turned) - aboutY * sin(turned)
        val stay = exp(-passed / 4)
        toX = (toX * stay + across * passed / REACH).coerceIn(-1f, 1f)
        toY = (toY * stay + up * passed / REACH).coerceIn(-1f, 1f)
    }

    /** Far enough from where it should be that a new picture is worth its power. */
    val due get() = abs(toX - x) > 0.006f || abs(toY - y) > 0.006f

    /** Glides on for this long. */
    fun glide(seconds: Float) {
        val share = 1 - 0.88f.pow(seconds.coerceIn(0f, 0.1f) * 60)
        x += (toX - x) * share
        y += (toY - y) * share
    }

    private companion object {
        const val REACH = 0.35f // radians from the middle to the far side
    }
}

/** Width and height at which a picture of this aspect just covers the screen. What sticks out is cut off evenly. */
fun covering(width: Int, height: Int, aspect: Float): Pair<Int, Int> =
    if (aspect * height > width) Math.round(height * aspect) to height else width to Math.round(width / aspect)
