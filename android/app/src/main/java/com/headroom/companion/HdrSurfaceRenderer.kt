package com.headroom.companion

import android.opengl.EGL14
import android.opengl.EGLConfig
import android.opengl.EGLContext
import android.opengl.EGLDisplay
import android.opengl.EGLExt
import android.opengl.EGLSurface
import android.opengl.GLES30
import android.os.Handler
import android.os.HandlerThread
import android.util.Log
import android.view.Surface
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer

/**
 * Dedicated OpenGL ES 3.0 renderer outputting packed 32-bit `RGB10A2` BT.2020 ST.2084 PQ frames
 * directly to a 10-bit `EGL_GL_COLORSPACE_BT2020_PQ_EXT` window surface with zero color conversion.
 */
class HdrSurfaceRenderer(
    private val onFrameUploaded: (ByteBuffer) -> Unit,
) {
    companion object {
        private const val TAG = "HdrSurfaceRenderer"
        private const val EGL_GL_COLORSPACE_KHR = 0x309D
        private const val EGL_GL_COLORSPACE_BT2020_PQ_EXT = 0x3340

        private const val VERTEX_SHADER = """#version 300 es
layout(location = 0) in vec2 aPos;
layout(location = 1) in vec2 aUv;
uniform vec2 uScale;
out vec2 vUv;
void main() {
    gl_Position = vec4(aPos * uScale, 0.0, 1.0);
    vUv = aUv;
}
"""

        private const val FRAGMENT_SHADER = """#version 300 es
precision highp float;
in vec2 vUv;
uniform sampler2D uTex;
out vec4 fragColor;
void main() {
    // Source texture is already BT.2020 ST.2084 PQ in RGB10A2; pass through bit-for-bit.
    fragColor = vec4(texture(uTex, vUv).rgb, 1.0);
}
"""
    }

    private val thread = HandlerThread("HdrSurfaceRenderer").apply { start() }
    private val handler = Handler(thread.looper)

    private var eglDisplay: EGLDisplay = EGL14.EGL_NO_DISPLAY
    private var eglContext: EGLContext = EGL14.EGL_NO_CONTEXT
    private var eglSurface: EGLSurface = EGL14.EGL_NO_SURFACE
    private var eglConfig: EGLConfig? = null

    private var program = 0
    private var textureId = 0
    private var uScaleLoc = -1
    private var vertexBuffer: FloatBuffer? = null

    private var surfaceW = 0
    private var surfaceH = 0
    private var texW = 0
    private var texH = 0
    private var hasFrame = false

    fun onSurfaceCreated(surface: Surface) {
        handler.post {
            destroyEglSurface()
            if (eglDisplay == EGL14.EGL_NO_DISPLAY) {
                initEglContext()
            }
            createEglWindowSurface(surface)
            if (program == 0) {
                initGlObjects()
            }
            drawCurrentOrBlack()
        }
    }

    fun onSurfaceChanged(width: Int, height: Int) {
        handler.post {
            surfaceW = width
            surfaceH = height
            if (eglSurface != EGL14.EGL_NO_SURFACE) {
                GLES30.glViewport(0, 0, width, height)
                drawCurrentOrBlack()
            }
        }
    }

    fun onSurfaceDestroyed() {
        handler.post {
            destroyEglSurface()
        }
    }

    fun submitFrame(width: Int, height: Int, pixelBuffer: ByteBuffer) {
        handler.post {
            try {
                if (eglSurface != EGL14.EGL_NO_SURFACE && textureId != 0) {
                    pixelBuffer.rewind()
                    GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, textureId)
                    GLES30.glPixelStorei(GLES30.GL_UNPACK_ALIGNMENT, 4)

                    if (width != texW || height != texH) {
                        GLES30.glTexImage2D(
                            GLES30.GL_TEXTURE_2D,
                            0,
                            GLES30.GL_RGB10_A2,
                            width,
                            height,
                            0,
                            GLES30.GL_RGBA,
                            GLES30.GL_UNSIGNED_INT_2_10_10_10_REV,
                            pixelBuffer,
                        )
                        texW = width
                        texH = height
                        val glErr = GLES30.glGetError()
                        Log.i(TAG, "Allocated RGB10A2 texture ${width}x${height} (glErr=0x${glErr.toString(16)})")
                    } else {
                        GLES30.glTexSubImage2D(
                            GLES30.GL_TEXTURE_2D,
                            0,
                            0,
                            0,
                            width,
                            height,
                            GLES30.GL_RGBA,
                            GLES30.GL_UNSIGNED_INT_2_10_10_10_REV,
                            pixelBuffer,
                        )
                    }

                    hasFrame = true
                    drawCurrentOrBlack()
                }
            } finally {
                onFrameUploaded(pixelBuffer)
            }
        }
    }

    fun clearToBlack() {
        handler.post {
            hasFrame = false
            if (eglSurface != EGL14.EGL_NO_SURFACE) {
                drawCurrentOrBlack()
            }
        }
    }

    fun release() {
        handler.post {
            destroyGlObjects()
            destroyEglSurface()
            if (eglContext != EGL14.EGL_NO_CONTEXT) {
                EGL14.eglDestroyContext(eglDisplay, eglContext)
                eglContext = EGL14.EGL_NO_CONTEXT
            }
            if (eglDisplay != EGL14.EGL_NO_DISPLAY) {
                EGL14.eglTerminate(eglDisplay)
                eglDisplay = EGL14.EGL_NO_DISPLAY
            }
        }
        thread.quitSafely()
    }

    private fun initEglContext() {
        eglDisplay = EGL14.eglGetDisplay(EGL14.EGL_DEFAULT_DISPLAY)
        val version = IntArray(2)
        if (!EGL14.eglInitialize(eglDisplay, version, 0, version, 1)) {
            throw IllegalStateException("eglInitialize failed")
        }

        eglConfig = chooseConfig(tenBit = true) ?: chooseConfig(tenBit = false)
            ?: throw IllegalStateException("No compatible EGLConfig found")

        val ctxAttribs = intArrayOf(
            EGL14.EGL_CONTEXT_CLIENT_VERSION, 3,
            EGL14.EGL_NONE,
        )
        eglContext = EGL14.eglCreateContext(
            eglDisplay,
            eglConfig,
            EGL14.EGL_NO_CONTEXT,
            ctxAttribs,
            0,
        )
        if (eglContext == EGL14.EGL_NO_CONTEXT) {
            throw IllegalStateException("eglCreateContext failed: 0x${EGL14.eglGetError().toString(16)}")
        }
    }

    private fun chooseConfig(tenBit: Boolean): EGLConfig? {
        val rgbBits = if (tenBit) 10 else 8
        val alphaBits = if (tenBit) 2 else 8
        val attribs = intArrayOf(
            EGL14.EGL_RED_SIZE, rgbBits,
            EGL14.EGL_GREEN_SIZE, rgbBits,
            EGL14.EGL_BLUE_SIZE, rgbBits,
            EGL14.EGL_ALPHA_SIZE, alphaBits,
            EGL14.EGL_RENDERABLE_TYPE, EGLExt.EGL_OPENGL_ES3_BIT_KHR,
            EGL14.EGL_SURFACE_TYPE, EGL14.EGL_WINDOW_BIT,
            EGL14.EGL_NONE,
        )
        val configs = arrayOfNulls<EGLConfig>(16)
        val numConfig = IntArray(1)
        if (!EGL14.eglChooseConfig(eglDisplay, attribs, 0, configs, 0, configs.size, numConfig, 0) || numConfig[0] == 0) {
            return null
        }

        val count = numConfig[0].coerceAtMost(configs.size)
        var chosen: EGLConfig? = null
        for (i in 0 until count) {
            val cfg = configs[i] ?: continue
            val r = getConfigAttrib(cfg, EGL14.EGL_RED_SIZE)
            val g = getConfigAttrib(cfg, EGL14.EGL_GREEN_SIZE)
            val b = getConfigAttrib(cfg, EGL14.EGL_BLUE_SIZE)
            val a = getConfigAttrib(cfg, EGL14.EGL_ALPHA_SIZE)
            if (r == rgbBits && g == rgbBits && b == rgbBits && a == alphaBits) {
                chosen = cfg
                break
            }
        }
        val selected = chosen ?: configs[0] ?: return null
        val r = getConfigAttrib(selected, EGL14.EGL_RED_SIZE)
        val g = getConfigAttrib(selected, EGL14.EGL_GREEN_SIZE)
        val b = getConfigAttrib(selected, EGL14.EGL_BLUE_SIZE)
        val a = getConfigAttrib(selected, EGL14.EGL_ALPHA_SIZE)
        val bufType = getConfigAttrib(selected, EGL14.EGL_COLOR_BUFFER_TYPE)
        Log.i(
            TAG,
            "Selected EGLConfig: RGBA=${r}-${g}-${b}-${a} (colorBufferType=0x${bufType.toString(16)}, requested=${rgbBits}-${rgbBits}-${rgbBits}-${alphaBits})",
        )
        return selected
    }

    private fun getConfigAttrib(config: EGLConfig, attrib: Int): Int {
        val value = IntArray(1)
        EGL14.eglGetConfigAttrib(eglDisplay, config, attrib, value, 0)
        return value[0]
    }

    private fun createEglWindowSurface(surface: Surface) {
        val extensions = EGL14.eglQueryString(eglDisplay, EGL14.EGL_EXTENSIONS) ?: ""
        val supportsPq = extensions.contains("EGL_EXT_gl_colorspace_bt2020_pq")
        val surfAttribs = if (supportsPq) {
            Log.i(TAG, "Creating BT.2020 ST.2084 PQ EGL window surface")
            intArrayOf(
                EGL_GL_COLORSPACE_KHR, EGL_GL_COLORSPACE_BT2020_PQ_EXT,
                EGL14.EGL_NONE,
            )
        } else {
            Log.w(TAG, "EGL_EXT_gl_colorspace_bt2020_pq not advertised; falling back to default colorspace")
            intArrayOf(EGL14.EGL_NONE)
        }

        eglSurface = EGL14.eglCreateWindowSurface(eglDisplay, eglConfig, surface, surfAttribs, 0)
        if (eglSurface == EGL14.EGL_NO_SURFACE) {
            throw IllegalStateException("eglCreateWindowSurface failed: 0x${EGL14.eglGetError().toString(16)}")
        }
        if (!EGL14.eglMakeCurrent(eglDisplay, eglSurface, eglSurface, eglContext)) {
            throw IllegalStateException("eglMakeCurrent failed: 0x${EGL14.eglGetError().toString(16)}")
        }
        EGL14.eglSwapInterval(eglDisplay, 0)
    }

    private fun destroyEglSurface() {
        if (eglDisplay != EGL14.EGL_NO_DISPLAY && eglSurface != EGL14.EGL_NO_SURFACE) {
            EGL14.eglMakeCurrent(
                eglDisplay,
                EGL14.EGL_NO_SURFACE,
                EGL14.EGL_NO_SURFACE,
                EGL14.EGL_NO_CONTEXT,
            )
            EGL14.eglDestroySurface(eglDisplay, eglSurface)
            eglSurface = EGL14.EGL_NO_SURFACE
        }
    }

    private fun initGlObjects() {
        val vs = compileShader(GLES30.GL_VERTEX_SHADER, VERTEX_SHADER)
        val fs = compileShader(GLES30.GL_FRAGMENT_SHADER, FRAGMENT_SHADER)
        program = GLES30.glCreateProgram()
        GLES30.glAttachShader(program, vs)
        GLES30.glAttachShader(program, fs)
        GLES30.glLinkProgram(program)
        GLES30.glDeleteShader(vs)
        GLES30.glDeleteShader(fs)

        uScaleLoc = GLES30.glGetUniformLocation(program, "uScale")

        val texIds = IntArray(1)
        GLES30.glGenTextures(1, texIds, 0)
        textureId = texIds[0]
        GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, textureId)
        GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D, GLES30.GL_TEXTURE_MIN_FILTER, GLES30.GL_LINEAR)
        GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D, GLES30.GL_TEXTURE_MAG_FILTER, GLES30.GL_LINEAR)
        GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D, GLES30.GL_TEXTURE_WRAP_S, GLES30.GL_CLAMP_TO_EDGE)
        GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D, GLES30.GL_TEXTURE_WRAP_T, GLES30.GL_CLAMP_TO_EDGE)

        // Interleaved (x, y, u, v) triangle strip; v is flipped so row 0 renders at top of screen.
        val quad = floatArrayOf(
            -1f, -1f, 0f, 1f,
             1f, -1f, 1f, 1f,
            -1f,  1f, 0f, 0f,
             1f,  1f, 1f, 0f,
        )
        vertexBuffer = ByteBuffer.allocateDirect(quad.size * 4)
            .order(ByteOrder.nativeOrder())
            .asFloatBuffer()
            .apply {
                put(quad)
                position(0)
            }
    }

    private fun destroyGlObjects() {
        if (textureId != 0) {
            GLES30.glDeleteTextures(1, intArrayOf(textureId), 0)
            textureId = 0
        }
        if (program != 0) {
            GLES30.glDeleteProgram(program)
            program = 0
        }
    }

    private fun drawCurrentOrBlack() {
        if (eglSurface == EGL14.EGL_NO_SURFACE) return
        if (surfaceW > 0 && surfaceH > 0) {
            GLES30.glViewport(0, 0, surfaceW, surfaceH)
        }
        GLES30.glClearColor(0f, 0f, 0f, 1f)
        GLES30.glClear(GLES30.GL_COLOR_BUFFER_BIT)

        if (hasFrame && texW > 0 && texH > 0 && surfaceW > 0 && surfaceH > 0) {
            val frameAspect = texW.toFloat() / texH.toFloat()
            val surfAspect = surfaceW.toFloat() / surfaceH.toFloat()
            val scaleX: Float
            val scaleY: Float
            if (frameAspect > surfAspect) {
                scaleX = 1f
                scaleY = surfAspect / frameAspect
            } else {
                scaleX = frameAspect / surfAspect
                scaleY = 1f
            }

            val vb = vertexBuffer ?: return
            GLES30.glUseProgram(program)
            GLES30.glUniform2f(uScaleLoc, scaleX, scaleY)
            GLES30.glActiveTexture(GLES30.GL_TEXTURE0)
            GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, textureId)

            vb.position(0)
            GLES30.glEnableVertexAttribArray(0)
            GLES30.glVertexAttribPointer(0, 2, GLES30.GL_FLOAT, false, 16, vb)

            vb.position(2)
            GLES30.glEnableVertexAttribArray(1)
            GLES30.glVertexAttribPointer(1, 2, GLES30.GL_FLOAT, false, 16, vb)

            GLES30.glDrawArrays(GLES30.GL_TRIANGLE_STRIP, 0, 4)

            GLES30.glDisableVertexAttribArray(0)
            GLES30.glDisableVertexAttribArray(1)
        }

        EGL14.eglSwapBuffers(eglDisplay, eglSurface)
    }

    private fun compileShader(type: Int, source: String): Int {
        val shader = GLES30.glCreateShader(type)
        GLES30.glShaderSource(shader, source)
        GLES30.glCompileShader(shader)
        val status = IntArray(1)
        GLES30.glGetShaderiv(shader, GLES30.GL_COMPILE_STATUS, status, 0)
        if (status[0] == 0) {
            val log = GLES30.glGetShaderInfoLog(shader)
            GLES30.glDeleteShader(shader)
            throw IllegalStateException("Shader compile failed: $log")
        }
        return shader
    }
}
