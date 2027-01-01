package app.dosau

import android.content.ContentResolver
import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.ColorSpace
import android.graphics.ImageDecoder
import android.net.Uri
import android.provider.OpenableColumns
import java.io.File
import java.io.IOException
import java.util.concurrent.ConcurrentHashMap
import kotlin.math.max

/** The input of the page that opens a photo. Others take one for something else, like a backdrop. */
const val TO_OPEN = "file"

/** A photo that the page can fetch: its file here, the name it came with, and the id of the input it is for. */
class Photo(val file: File, val name: String, val wanted: String)

/** Photos on their way from other apps to the page. */
class Photos(private val context: Context) {
    val folder = File(context.cacheDir, "photos")
    private val kept = ConcurrentHashMap<String, File>() // the newest one for each input
    private var count = System.currentTimeMillis() // so that no address comes twice, also after a restart

    /** Copies the photo out of the other app, whose permission to read it doesn't last. Not for the main thread. */
    fun take(uri: Uri, wanted: String): Photo {
        if (uri.scheme != ContentResolver.SCHEME_CONTENT) throw IOException("not from another app: $uri")
        folder.mkdirs()
        val target = File(folder, "${count++}")
        if (browserReads(uri)) copy(uri, target) else redraw(uri, target)
        val photo = Photo(target, nameOf(uri), wanted)
        stillWanted(photo)
        folder.listFiles()?.filter { it !in kept.values }?.forEach(File::delete)
        return photo
    }

    /** Keeps the file until another photo comes for the same input. */
    fun stillWanted(photo: Photo) {
        kept[photo.wanted] = photo.file
    }

    /** What the page opens by itself. It has less memory, so photos of very many points are made smaller first. */
    private fun browserReads(uri: Uri): Boolean {
        val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
        read(uri) { BitmapFactory.decodeStream(it, null, bounds) }
        val kind = bounds.outMimeType ?: return true // no photo at all, or an unknown kind: the page says so
        return kind in listOf("image/jpeg", "image/png", "image/webp", "image/gif", "image/bmp") && 1L * bounds.outWidth * bounds.outHeight <= MOST_POINTS
    }

    private fun copy(uri: Uri, target: File) = read(uri) { from ->
        target.outputStream().use { to ->
            val piece = ByteArray(1 shl 16)
            var size = 0L
            while (true) {
                val length = from.read(piece)
                if (length < 0) break
                size += length
                if (size > LARGEST_FILE) throw IOException("more than $LARGEST_FILE bytes")
                to.write(piece, 0, length)
            }
        }
    }

    /** HEIC and other kinds that only Android reads, and very large photos. This also turns them upright. */
    private fun redraw(uri: Uri, target: File) {
        val bitmap = ImageDecoder.decodeBitmap(ImageDecoder.createSource(context.contentResolver, uri)) { decoder, info, _ ->
            val long = max(info.size.width, info.size.height)
            if (long > LONG_SIDE) decoder.setTargetSize(max(1, info.size.width * LONG_SIDE / long), max(1, info.size.height * LONG_SIDE / long))
            decoder.allocator = ImageDecoder.ALLOCATOR_SOFTWARE
            decoder.setTargetColorSpace(ColorSpace.get(ColorSpace.Named.SRGB))
        }
        val kind = if (bitmap.hasAlpha()) Bitmap.CompressFormat.PNG else Bitmap.CompressFormat.JPEG
        target.outputStream().use { bitmap.compress(kind, 95, it) }
        bitmap.recycle()
    }

    private fun <T> read(uri: Uri, use: (java.io.InputStream) -> T): T =
        (context.contentResolver.openInputStream(uri) ?: throw IOException("nothing to read at $uri")).use(use)

    private fun nameOf(uri: Uri): String =
        runCatching {
            context.contentResolver.query(uri, arrayOf(OpenableColumns.DISPLAY_NAME), null, null, null)?.use { if (it.moveToFirst()) it.getString(0) else null }
        }.getOrNull() ?: "anh"

    private companion object {
        const val MOST_POINTS = 24_000_000L
        const val LONG_SIDE = 4096 // the page keeps 2048 of them
        const val LARGEST_FILE = 100_000_000L
    }
}
