plugins {
    id("com.android.application")
}
android {
    namespace = "com.fengine.game"
    compileSdk = 34
    defaultConfig {
        applicationId = "com.fengine.game"
        minSdk = 26
        targetSdk = 34
        versionCode = 1
        versionName = "1.0"
        ndk {
            abiFilters += listOf("arm64-v8a")
        }
    }
}
