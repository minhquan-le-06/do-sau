package app.dosau

import android.app.WallpaperColors
import android.hardware.Sensor
import android.hardware.SensorEvent
import android.hardware.SensorEventListener
import android.hardware.SensorManager
import android.hardware.display.DisplayManager
import android.opengl.EGL14
import android.opengl.EGLConfig
import android.opengl.EGLExt
import android.opengl.EGLSurface
import android.os.Handler
import android.os.HandlerThread
import android.os.Looper
import android.service.wallpaper.WallpaperService
import android.util.Log
import android.view.Choreographer
import android.view.Display
import android.view.Surface
import android.view.SurfaceHolder
import java.io.IOException
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit

/** The 3D photo on the home screen. It follows the phone in the hand, and draws only while it is seen and the phone moves. */
class Wallpaper : WallpaperService() {
    override fun onCreateEngine(): Engine = Scene()

    private inner class Scene : Engine(), SensorEventListener, Choreographer.FrameCallback {
        // Everything from here to the next heading is only touched on this thread.
        private val thread = HandlerThread("wallpaper").apply { start() }
        private val work = Handler(thread.looper)
        private val lean = Lean()
        private var canvas: Canvas? = null
        private var relief: Relief? = null
        private var shown = 0L // when the picture on the chip was made
        private var width = 0
        private var height = 0
        private var seen = false
        private var moving = false // a frame is on its way
        private var lastTurn = 0L
        private var lastFrame = 0L

        private fun paint() {
            val canvas = canvas ?: return
            try {
                canvas.use()
                val file = onTheWall(filesDir)
                if (relief == null || file.lastModified() != shown) {
                    shown = file.lastModified()
                    relief?.clear()
                    relief = null
                    if (file.exists()) {
                        val layers = Layers(file.readBytes())
                        relief = Relief(assets, layers)
                        colours = WallpaperColors.fromBitmap(layers.pictures[2]) // the small one; clocks and icons choose black or white by it
                        layers.pictures.forEach { it.recycle() }
                        Handler(Looper.getMainLooper()).post { notifyColorsChanged() }
                    }
                }
                relief?.draw(lean.x, lean.y, width, height) ?: canvas.blank()
                if (!canvas.show()) close() // the chip was taken away; the next picture starts anew
            } catch (error: Throwable) { // never take the phone's home screen down
                Log.e("DoSau", "the wallpaper can't be drawn", error)
                close()
            }
        }

        private fun close() {
            relief = null // goes with the context
            canvas?.close()
            canvas = null
        }

        private fun listen() {
            val sensors = getSystemService(SensorManager::class.java)
            sensors.unregisterListener(this)
            if (!seen) return
            lastTurn = 0
            sensors.getDefaultSensor(Sensor.TYPE_GYROSCOPE)?.let { sensors.registerListener(this, it, SensorManager.SENSOR_DELAY_GAME, work) }
        }

        override fun onSensorChanged(event: SensorEvent) {
            val passed = if (lastTurn == 0L) 0f else (event.timestamp - lastTurn) / 1e9f
            lastTurn = event.timestamp
            val display = getSystemService(DisplayManager::class.java).getDisplay(Display.DEFAULT_DISPLAY)
            lean.turn(event.values[0], event.values[1], (display?.rotation ?: 0) * (Math.PI / 2).toFloat(), passed)
            if (!moving && seen && lean.due) {
                moving = true
                lastFrame = 0
                Choreographer.getInstance().postFrameCallback(this)
            }
        }

        override fun onAccuracyChanged(sensor: Sensor, accuracy: Int) {}

        override fun doFrame(time: Long) {
            lean.glide(if (lastFrame == 0L) 1 / 60f else (time - lastFrame) / 1e9f)
            lastFrame = time
            paint()
            moving = seen && canvas != null && lean.due
            if (moving) Choreographer.getInstance().postFrameCallback(this)
        }

        // Called by Android on the main thread

        @Volatile private var colours: WallpaperColors? = null

        override fun onSurfaceChanged(holder: SurfaceHolder, format: Int, width: Int, height: Int) {
            work.post {
                this.width = width
                this.height = height
                open(holder.surface)
                paint()
            }
        }

        private fun open(surface: Surface) {
            close()
            try {
                canvas = Canvas(surface)
            } catch (error: Exception) {
                Log.e("DoSau", "no canvas for the wallpaper", error)
            }
        }

        override fun onSurfaceRedrawNeeded(holder: SurfaceHolder) = finish { paint() }

        /** Android takes the surface back when this returns, so nothing may draw on it after that. */
        override fun onSurfaceDestroyed(holder: SurfaceHolder) = finish { close() }

        override fun onVisibilityChanged(visible: Boolean) {
            work.post {
                seen = visible
                listen()
                if (!visible) return@post
                if (canvas == null && surfaceHolder.surface.isValid) open(surfaceHolder.surface)
                if (onTheWall(filesDir).lastModified() != shown || relief == null) paint()
            }
        }

        override fun onComputeColors() = colours

        override fun onDestroy() {
            finish {
                seen = false
                listen()
                close()
            }
            thread.quitSafely()
            super.onDestroy()
        }

        private fun finish(what: () -> Unit) {
            val done = CountDownLatch(1)
            work.post {
                what()
                done.countDown()
            }
            done.await(2, TimeUnit.SECONDS)
        }
    }
}

/** An OpenGL ES 3 canvas on a surface, for the thread that makes it. */
private class Canvas(surface: Surface) {
    private val display = EGL14.eglGetDisplay(EGL14.EGL_DEFAULT_DISPLAY)
    private val context: android.opengl.EGLContext
    private val target: EGLSurface

    init {
        if (!EGL14.eglInitialize(display, null, 0, null, 0)) fail("initialize")
        val found = arrayOfNulls<EGLConfig>(1)
        val wanted = intArrayOf(
            EGL14.EGL_RENDERABLE_TYPE, EGLExt.EGL_OPENGL_ES3_BIT_KHR, EGL14.EGL_SURFACE_TYPE, EGL14.EGL_WINDOW_BIT,
            EGL14.EGL_RED_SIZE, 8, EGL14.EGL_GREEN_SIZE, 8, EGL14.EGL_BLUE_SIZE, 8, EGL14.EGL_DEPTH_SIZE, 16, EGL14.EGL_NONE,
        )
        if (!EGL14.eglChooseConfig(display, wanted, 0, found, 0, 1, IntArray(1), 0) || found[0] == null) fail("choose a config")
        context = EGL14.eglCreateContext(display, found[0], EGL14.EGL_NO_CONTEXT, intArrayOf(EGL14.EGL_CONTEXT_CLIENT_VERSION, 3, EGL14.EGL_NONE), 0)
        if (context == EGL14.EGL_NO_CONTEXT) fail("make a context")
        target = EGL14.eglCreateWindowSurface(display, found[0], surface, intArrayOf(EGL14.EGL_NONE), 0)
        if (target == EGL14.EGL_NO_SURFACE) {
            EGL14.eglDestroyContext(display, context)
            fail("use the surface")
        }
    }

    private fun fail(what: String): Nothing = throw IOException("EGL can't $what: ${EGL14.eglGetError()}")

    fun use() {
        if (!EGL14.eglMakeCurrent(display, target, target, context)) fail("make the context current")
    }

    fun blank() {
        android.opengl.GLES30.glClearColor(0.07f, 0.25f, 0.42f, 1f) // the deep blue of the app
        android.opengl.GLES30.glClear(android.opengl.GLES30.GL_COLOR_BUFFER_BIT)
    }

    fun show() = EGL14.eglSwapBuffers(display, target)

    fun close() {
        EGL14.eglMakeCurrent(display, EGL14.EGL_NO_SURFACE, EGL14.EGL_NO_SURFACE, EGL14.EGL_NO_CONTEXT)
        EGL14.eglDestroySurface(display, target)
        EGL14.eglDestroyContext(display, context)
    }
}
