package app.dosau

import android.content.ContentResolver
import android.content.ContentValues
import android.net.Uri
import android.os.Environment
import android.provider.MediaStore
import java.io.IOException
import java.nio.ByteBuffer
import java.nio.channels.Channels
import java.time.LocalDateTime
import java.time.format.DateTimeFormatter
import java.util.Locale

/** The kind of a file that the page saves, by the ending of its name. */
fun kindOf(name: String): String = when (name.substringAfterLast('.').lowercase()) {
    "png" -> "image/png"
    "jpg" -> "image/jpeg"
    "mp4" -> "video/mp4"
    "webm" -> "video/webm"
    else -> throw IOException("unknown kind of file: $name")
}

/** `name` with the time in it. Android refuses to keep more than 32 files of one name, and every photo of the camera has the same. */
fun stamped(name: String, time: LocalDateTime): String =
    name.substringBeforeLast('.') + time.format(DateTimeFormatter.ofPattern("-yyyyMMdd-HHmmss", Locale.ROOT)) + "." + name.substringAfterLast('.')

/** Puts a file into the phone's gallery, in an album of this app. Not for the main thread. */
fun ContentResolver.keep(name: String, file: ByteBuffer): Uri {
    val kind = kindOf(name)
    val video = kind.startsWith("video/")
    val shelf = if (video) MediaStore.Video.Media.EXTERNAL_CONTENT_URI else MediaStore.Images.Media.EXTERNAL_CONTENT_URI
    val about = ContentValues().apply {
        put(MediaStore.MediaColumns.DISPLAY_NAME, stamped(name, LocalDateTime.now()))
        put(MediaStore.MediaColumns.MIME_TYPE, kind)
        put(MediaStore.MediaColumns.RELATIVE_PATH, (if (video) Environment.DIRECTORY_MOVIES else Environment.DIRECTORY_PICTURES) + "/Độ Sâu")
        put(MediaStore.MediaColumns.IS_PENDING, 1) // hidden from other apps until it is whole
    }
    val uri = insert(shelf, about) ?: throw IOException("the gallery takes no $kind")
    try {
        (openOutputStream(uri) ?: throw IOException("cannot write $uri")).use { Channels.newChannel(it).write(file) }
        update(uri, ContentValues().apply { put(MediaStore.MediaColumns.IS_PENDING, 0) }, null, null)
    } catch (error: Exception) {
        delete(uri, null, null)
        throw error
    }
    return uri
}
