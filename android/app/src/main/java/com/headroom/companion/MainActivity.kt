package com.headroom.companion

import android.app.Activity
import android.content.pm.ActivityInfo
import android.os.Bundle
import android.view.SurfaceHolder
import android.view.SurfaceView
import android.view.WindowManager
import androidx.core.view.WindowCompat
import androidx.core.view.WindowInsetsCompat
import androidx.core.view.WindowInsetsControllerCompat

class MainActivity : Activity(), SurfaceHolder.Callback {

    companion object {
        // Android clamps desiredHdrHeadroom to the panel's physical maximum; 10_000f requests full headroom
        // (whereas 0f resets to system/OEM automatic default).
        private const val MAX_DESIRED_HDR_HEADROOM = 10_000f
    }

    private lateinit var surfaceView: SurfaceView
    private lateinit var renderer: HdrSurfaceRenderer
    private lateinit var client: CompanionClient

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)

        configureHdrFullscreenWindow()

        surfaceView = SurfaceView(this).apply {
            // Never set an opaque background on SurfaceView — it paints over the punched Surface hole!
            keepScreenOn = true
            setDesiredHdrHeadroom(MAX_DESIRED_HDR_HEADROOM)
            holder.addCallback(this@MainActivity)
        }
        setContentView(surfaceView)

        client = CompanionClient(
            onFrameReceived = { width, height, buffer ->
                renderer.submitFrame(width, height, buffer)
            },
            onDisconnected = {
                renderer.clearToBlack()
            },
        )
        renderer = HdrSurfaceRenderer(
            onFrameUploaded = { recycledBuffer ->
                client.onFrameConsumed(recycledBuffer)
            },
        )
    }

    override fun onStart() {
        super.onStart()
        client.start()
    }

    override fun onStop() {
        client.stop()
        super.onStop()
    }

    override fun onDestroy() {
        renderer.release()
        super.onDestroy()
    }

    override fun onWindowFocusChanged(hasFocus: Boolean) {
        super.onWindowFocusChanged(hasFocus)
        if (hasFocus) {
            hideSystemBars()
        }
    }

    override fun surfaceCreated(holder: SurfaceHolder) {
        renderer.onSurfaceCreated(holder.surface)
    }

    override fun surfaceChanged(holder: SurfaceHolder, format: Int, width: Int, height: Int) {
        renderer.onSurfaceChanged(width, height)
        client.onSurfaceSizeChanged(width, height)
    }

    override fun surfaceDestroyed(holder: SurfaceHolder) {
        client.onSurfaceDestroyed()
        renderer.onSurfaceDestroyed()
    }

    private fun configureHdrFullscreenWindow() {
        WindowCompat.setDecorFitsSystemWindows(window, false)
        window.colorMode = ActivityInfo.COLOR_MODE_HDR
        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)

        window.attributes = window.attributes.apply {
            screenBrightness = WindowManager.LayoutParams.BRIGHTNESS_OVERRIDE_FULL
            layoutInDisplayCutoutMode =
                WindowManager.LayoutParams.LAYOUT_IN_DISPLAY_CUTOUT_MODE_SHORT_EDGES
            desiredHdrHeadroom = MAX_DESIRED_HDR_HEADROOM
        }
        hideSystemBars()
    }

    private fun hideSystemBars() {
        val controller = WindowInsetsControllerCompat(window, window.decorView)
        controller.systemBarsBehavior =
            WindowInsetsControllerCompat.BEHAVIOR_SHOW_TRANSIENT_BARS_BY_SWIPE
        controller.hide(WindowInsetsCompat.Type.systemBars())
    }
}
