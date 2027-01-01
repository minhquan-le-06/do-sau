import com.android.build.api.artifact.SingleArtifact
import java.net.URI
import java.security.MessageDigest

plugins {
    id("com.android.application")
}

android {
    namespace = "app.dosau"
    compileSdk = 37
    defaultConfig {
        applicationId = "app.dosau"
        minSdk = 29 // Android 10: from there on, saving to the gallery needs no permission
        targetSdk = 36
        versionCode = 3
        versionName = "1.2"
        testInstrumentationRunner = "androidx.test.runner.AndroidJUnitRunner"
    }
    // The key is not in git. Without it the release APK is signed with this computer's own debug key, and can't replace one signed with the other.
    val keyFile = System.getenv("DO_SAU_KEYSTORE")
    signingConfigs {
        if (keyFile != null) create("own") {
            storeFile = file(keyFile)
            storePassword = System.getenv("DO_SAU_KEYSTORE_PASSWORD")
            keyAlias = "do-sau"
            keyPassword = storePassword
        }
    }
    buildTypes {
        debug {
            ndk { abiFilters += listOf("arm64-v8a", "x86_64") } // the second one is for emulators
        }
        release {
            ndk { abiFilters += "arm64-v8a" }
            signingConfig = signingConfigs.getByName(if (keyFile != null) "own" else "debug")
        }
    }
    androidResources {
        noCompress += "onnx" // so that a model is read from the APK in place
    }
    testOptions {
        unitTests.isIncludeAndroidResources = true
    }
    packaging {
        jniLibs.useLegacyPackaging = true // compressed: a much smaller file to send to the phone
    }
}

dependencies {
    implementation("androidx.activity:activity-ktx:1.13.1")
    implementation("androidx.core:core-ktx:1.20.0")
    implementation("androidx.webkit:webkit:1.18.0")
    implementation("com.microsoft.onnxruntime:onnxruntime-android:1.32.0")
    testImplementation("junit:junit:4.13.2")
    testImplementation("androidx.test:core:1.7.0")
    testImplementation("org.robolectric:robolectric:4.18.1") // Android's own code on this computer, for the tests
    androidTestImplementation("androidx.test:runner:1.7.0")
    androidTestImplementation("androidx.test.ext:junit:1.3.0")
}

/** Downloads a file once and checks that it is the right one. */
abstract class Fetch : DefaultTask() {
    @get:Input abstract val address: Property<String>
    @get:Input abstract val sha256: Property<String>
    @get:OutputFile abstract val target: RegularFileProperty

    @TaskAction
    fun fetch() {
        val file = target.get().asFile
        if (file.exists() && digest(file) == sha256.get()) return
        val part = File(file.path + ".part")
        URI(address.get()).toURL().openStream().use { from -> part.outputStream().use(from::copyTo) }
        if (digest(part) != sha256.get()) throw GradleException("${address.get()} is not the expected file")
        file.delete()
        if (!part.renameTo(file)) throw GradleException("cannot write $file")
    }

    private fun digest(file: File): String {
        val digest = MessageDigest.getInstance("SHA-256")
        file.inputStream().use { from ->
            val piece = ByteArray(1 shl 16)
            while (true) digest.update(piece, 0, from.read(piece).takeIf { it > 0 } ?: break)
        }
        return digest.digest().joinToString("") { "%02x".format(it) }
    }
}

/** The page of do-sau, with the few files of src/main/page on top, and the model. */
abstract class PackPage @Inject constructor(private val files: FileSystemOperations) : DefaultTask() {
    @get:InputDirectory @get:PathSensitive(PathSensitivity.RELATIVE) abstract val page: DirectoryProperty
    @get:InputDirectory @get:PathSensitive(PathSensitivity.RELATIVE) abstract val own: DirectoryProperty
    @get:InputFile @get:PathSensitive(PathSensitivity.NONE) abstract val model: RegularFileProperty
    @get:OutputDirectory abstract val assets: DirectoryProperty

    @TaskAction
    fun pack() {
        files.sync {
            into(assets)
            from(page) { into("page"); exclude("networks.js") }
            from(own) { into("page") }
            from(model) { rename { "depth.onnx" } }
        }
        val index = assets.file("page/index.html").get().asFile
        val text = index.readText()
        val own = "<link rel=\"stylesheet\" href=\"android.css\">\n<script type=\"module\" src=\"android.js\"></script>\n"
        val app = "<script type=\"module\" src=\"app.js\">" // android.js has to run before it
        if (app !in text) throw GradleException("index.html no longer starts app.js the way this build expects")
        index.writeText(text.replaceFirst(app, own + app))
        // The wallpaper draws with the same two programs as the tab Ảnh 3D. Wallpaper.kt reads them from these files.
        val solid = assets.file("page/solid.js").get().asFile.readText()
        for ((program, file) in listOf("VERTEX" to "solid.vert", "FRAGMENT" to "solid.frag")) {
            val found = Regex("const $program = `([^`]*)`").find(solid) ?: throw GradleException("solid.js no longer has the program $program")
            assets.file(file).get().asFile.writeText(found.groupValues[1])
        }
    }
}

val fetchModel = tasks.register<Fetch>("fetchModel") {
    // The same file as in do-sau/do_sau/static/networks.js
    address = "https://huggingface.co/onnx-community/depth-anything-v2-small/resolve/4472b7362082ad9968fee890ca0f1e5aca36b93d/onnx/model_quantized.onnx"
    sha256 = "fcf51f1b230362b28690bb9d1809bf0431f29cad20534e3f589bd7285547f20d"
    target = rootProject.file("models/depth-anything-v2-small-quantized.onnx")
}

val packPage = tasks.register<PackPage>("packPage") {
    page = rootProject.file("../do-sau/do_sau/static")
    own = file("src/main/page")
    model = fetchModel.flatMap { it.target }
}

/** Fails if any library brings along the right to use the network. "Photos never leave the phone" rests on this. */
abstract class CheckOffline : DefaultTask() {
    @get:InputFile @get:PathSensitive(PathSensitivity.NONE) abstract val manifest: RegularFileProperty

    @TaskAction
    fun check() {
        val own = "app.dosau.DYNAMIC_RECEIVER_NOT_EXPORTED_PERMISSION" // by androidx, and known only to this app
        val asked = Regex("uses-permission[^>]*android:name=\"([^\"]+)\"").findAll(manifest.get().asFile.readText()).map { it.groupValues[1] }.filter { it != own }.toList()
        if (asked.isNotEmpty()) throw GradleException("this app asks for no permission, but the merged manifest has $asked")
    }
}

androidComponents {
    onVariants { variant ->
        variant.sources.assets?.addGeneratedSourceDirectory(packPage, PackPage::assets)
        val name = variant.name.replaceFirstChar(Char::uppercase)
        val check = tasks.register<CheckOffline>("check${name}Offline") { manifest = variant.artifacts.get(SingleArtifact.MERGED_MANIFEST) }
        tasks.matching { it.name == "assemble$name" || it.name == "test${name}UnitTest" }.configureEach { dependsOn(check) }
    }
}
