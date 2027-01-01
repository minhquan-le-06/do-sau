package app.dosau

import android.content.Context
import android.content.Intent
import android.content.pm.ShortcutManager
import android.net.Uri
import android.provider.MediaStore
import androidx.test.core.app.ApplicationProvider
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.Robolectric
import org.robolectric.RobolectricTestRunner
import org.robolectric.Shadows.shadowOf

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

    /** What the app opens, in turn. */
    private fun opened(activity: MainActivity) = generateSequence { shadowOf(activity).nextStartedActivityForResult?.intent?.action }.toList()

    @Test
    fun `the shortcuts open the camera and the gallery, once`() {
        val app = ApplicationProvider.getApplicationContext<Context>()
        for ((ask, answer) in listOf(TAKE to MediaStore.ACTION_IMAGE_CAPTURE, PICK to MediaStore.ACTION_PICK_IMAGES)) {
            val cold = Robolectric.buildActivity(MainActivity::class.java, Intent(ask)).setup()
            assertEquals(listOf(answer), opened(cold.get()))
            cold.recreate() // as Android does when memory is short
            assertEquals(emptyList<String>(), opened(cold.get()))
            val warm = Robolectric.buildActivity(MainActivity::class.java, Intent(Intent.ACTION_MAIN)).setup()
            assertEquals(emptyList<String>(), opened(warm.get()))
            warm.newIntent(Intent(ask))
            assertEquals(listOf(answer), opened(warm.get()))
        }
        val offers = app.getSystemService(ShortcutManager::class.java).dynamicShortcuts.sortedBy { it.rank }
        assertEquals(listOf(TAKE, PICK), offers.map { it.intent?.action })
        assertEquals(listOf(0, 0), offers.map { it.intent!!.flags and Intent.FLAG_ACTIVITY_CLEAR_TASK })
    }

    @Test
    fun `a wallpaper that Android ends before it began doesn't fall over`() {
        Robolectric.buildService(Wallpaper::class.java).create().get().onCreateEngine().onDestroy()
    }
}
