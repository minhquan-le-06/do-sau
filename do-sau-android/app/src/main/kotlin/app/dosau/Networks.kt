package app.dosau

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.content.res.AssetManager
import android.util.Log
import java.io.File
import java.nio.FloatBuffer
import java.nio.channels.FileChannel
import java.util.concurrent.Executors

/** The model and the small network that finds edges, on the phone's CPU. One question at a time. */
class Networks(private val assets: AssetManager) {
    private val line = Executors.newSingleThreadExecutor()
    private val threads = threadsFor(fastestOfEachCore())
    private val environment by lazy { OrtEnvironment.getEnvironment().apply { setTelemetry(false) } }
    private val depth by lazy { open("depth.onnx") }
    private val edges by lazy { open("page/mep.onnx") }

    /** Answers on another thread. */
    fun ask(bytes: ByteArray, reply: (ByteArray) -> Unit) = line.execute {
        val ticket = ticketOf(bytes)
        reply(
            try {
                answer(ticket, run(Request(bytes)))
            } catch (error: OutOfMemoryError) {
                Log.e("DoSau", "no memory for a question of ${bytes.size} bytes", error)
                refusal(ticket, "điện thoại thiếu bộ nhớ")
            } catch (error: Throwable) { // also what a native library throws when it doesn't load
                Log.e("DoSau", "no answer to a question of ${bytes.size} bytes", error)
                refusal(ticket, error.message ?: error.toString())
            },
        )
    }

    private fun run(request: Request): Grid {
        val (width, height) = request.width to request.height
        val area = width * height
        return when (request.job) {
            Request.GET_READY -> {
                depth
                Grid(FloatBuffer.allocate(0), threads, 0)
            }
            Request.DEPTH -> feed(depth, listOf(3), request.values, area, width, height)
            Request.SHARES -> feed(edges, listOf(3, 1), request.values, area, width, height)
            else -> error("unknown job ${request.job}")
        }
    }

    /** `layers`: how many each input of the network takes, in the order in which the page sends them. */
    private fun feed(session: OrtSession, layers: List<Int>, values: FloatBuffer, area: Int, width: Int, height: Int): Grid {
        val names = if (layers.size == 1) session.inputNames.toList() else listOf("photo", "depth")
        val inputs = mutableMapOf<String, OnnxTensor>()
        try {
            var from = 0
            for ((name, count) in names zip layers) {
                val part = values.duplicate()
                part.position(from).limit(from + count * area)
                inputs[name] = OnnxTensor.createTensor(environment, part.slice(), longArrayOf(1, count.toLong(), height.toLong(), width.toLong()))
                from += count * area
            }
            OrtSession.RunOptions().use { options ->
                options.addRunConfigEntry("memory.enable_memory_arena_shrinkage", "cpu:0") // hand the memory back: 0.4 GB, at Kỹ 0.9
                session.run(inputs, options).use { result ->
                    val tensor = result[0] as OnnxTensor
                    val shape = tensor.info.shape
                    return Grid(tensor.floatBuffer, shape[shape.size - 1].toInt(), shape[shape.size - 2].toInt())
                }
            }
        } finally {
            inputs.values.forEach(OnnxTensor::close)
        }
    }

    private fun open(name: String): OrtSession {
        val bytes = assets.openFd(name).use { file ->
            file.createInputStream().channel.use { it.map(FileChannel.MapMode.READ_ONLY, file.startOffset, file.length) }
        }
        OrtSession.SessionOptions().use { options ->
            options.setIntraOpNumThreads(threads)
            return environment.createSession(bytes, options)
        }
    }
}

/** The top speed of every core, or nothing where the phone doesn't tell. */
private fun fastestOfEachCore(): List<Int> =
    (0 until Runtime.getRuntime().availableProcessors()).mapNotNull {
        runCatching { File("/sys/devices/system/cpu/cpu$it/cpufreq/cpuinfo_max_freq").readText().trim().toInt() }.getOrNull()
    }

/** One thread for each fast core. A slow core would only make the fast ones wait for it. */
fun threadsFor(speeds: List<Int>): Int {
    if (speeds.isEmpty()) return 4
    return speeds.count { it >= 0.7 * speeds.max() }.coerceIn(2, 6)
}
