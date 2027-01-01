package app.dosau;

import android.app.Activity;
import android.content.ContentValues;
import android.content.Intent;
import android.net.Uri;
import android.os.Bundle;
import android.provider.MediaStore;
import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;

/** See the manifest beside the assets. It runs as an app of its own, so it can also be the gallery that hands over a photo: "hand" is how.
 *  In Java, because the test APK leaves Kotlin's own classes to the app. */
public class Through extends Activity {
    @Override
    protected void onCreate(Bundle state) {
        super.onCreate(state);
        String how = getIntent().getStringExtra("hand");
        if (how == null) return;
        ContentValues about = new ContentValues();
        about.put(MediaStore.MediaColumns.MIME_TYPE, "image/jpeg");
        Uri uri = getContentResolver().insert(MediaStore.Images.Media.EXTERNAL_CONTENT_URI, about);
        try (InputStream from = getAssets().open("middle.jpg"); OutputStream to = getContentResolver().openOutputStream(uri)) {
            byte[] piece = new byte[1 << 16];
            for (int length; (length = from.read(piece)) > 0; ) to.write(piece, 0, length);
        } catch (IOException error) {
            throw new RuntimeException(error);
        }
        startActivity(new Intent(how).setDataAndType(uri, "image/jpeg").setPackage("app.dosau").addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION));
    }

    /** Leaves nothing in the gallery. */
    @Override
    protected void onDestroy() {
        getContentResolver().delete(MediaStore.Images.Media.EXTERNAL_CONTENT_URI, MediaStore.MediaColumns.OWNER_PACKAGE_NAME + "=?", new String[] {getPackageName()});
        super.onDestroy();
    }
}
