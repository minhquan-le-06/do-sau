package app.dosau

import android.app.Application

class App : Application() {
    /** Kept as long as the app runs, also when the page has to be made anew. */
    val networks by lazy { Networks(assets) }
}
