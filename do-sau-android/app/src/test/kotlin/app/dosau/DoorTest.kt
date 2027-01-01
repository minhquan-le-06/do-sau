package app.dosau

import android.content.Context
import android.content.Intent
import android.net.Uri
import androidx.test.core.app.ApplicationProvider
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner

/** The ways into the app from other apps. */
@RunWith(RobolectricTestRunner::class)
class DoorTest {
    private val photo = Uri.parse("content://gallery/7")

    private fun answers(intent: Intent) =
        ApplicationProvider.getApplicationContext<Context>().packageManager.queryIntentActivities(intent.addCategory(Intent.CATEGORY_DEFAULT), 0).map { it.activityInfo.name }

    @Test
    fun `a gallery can share a photo, open it or edit it here`() {
        val share = Intent(Intent.ACTION_SEND).setType("image/jpeg").putExtra(Intent.EXTRA_STREAM, photo)
        val others = listOf(Intent.ACTION_VIEW, Intent.ACTION_EDIT).map { Intent(it).setDataAndType(photo, "image/heic") }
        for (intent in others + share) {
            assertEquals(intent.action, photo, photoIn(intent))
            assertEquals(intent.action, listOf(MainActivity::class.java.name), answers(intent))
        }
    }

    @Test
    fun `nothing else finds its way in`() {
        assertEquals(emptyList<String>(), answers(Intent(Intent.ACTION_VIEW).setDataAndType(photo, "video/mp4")))
        assertEquals(emptyList<String>(), answers(Intent(Intent.ACTION_VIEW).setDataAndType(Uri.parse("https://example.com/a.jpg"), "image/jpeg")))
        assertNull(photoIn(Intent(Intent.ACTION_SEND).setType("image/jpeg")))
    }
}
