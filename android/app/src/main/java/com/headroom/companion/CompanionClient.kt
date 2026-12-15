package com.headroom.companion

import android.util.Log
import java.io.EOFException
import java.io.IOException
import java.io.OutputStream
import java.net.InetSocketAddress
import java.net.Socket
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.channels.Channels
import java.nio.channels.ReadableByteChannel
import java.util.concurrent.ArrayBlockingQueue
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicReference

/**
 * Background TCP client connecting to Headroom on `192.168.1.10:7878` with silent auto-reconnect
 * and strict 1-frame-in-flight `HRDY` credit pacing.
 */
class CompanionClient(
    private val onFrameReceived: (width: Int, height: Int, pixels: ByteBuffer) -> Unit,
    private val onDisconnected: () -> Unit,
) {
    companion object {
        private const val TAG = "CompanionClient"
        const val SERVER_HOST = "192.168.1.10"
        const val SERVER_PORT = 7878

        private const val CONNECT_TIMEOUT_MS = 2000
        private const val RECONNECT_DELAY_MS = 1000L
        private const val MAX_DIM = 16384
        private const val MAGIC_FRAME_LE = 0x4D524648 // "HFRM" in little-endian
    }

    private val running = AtomicBoolean(false)
    private val surfaceDims = AtomicReference<Pair<Int, Int>?>(null)

    private val socketLock = Any()
    private var activeSocket: Socket? = null
    private var activeOut: OutputStream? = null

    private var workerThread: Thread? = null
    private val sendExecutor = Executors.newSingleThreadExecutor { r ->
        Thread(r, "HeadroomCompanionSend").apply { isDaemon = true }
    }
    private val bufferPool = ArrayBlockingQueue<ByteBuffer>(2)

    fun start() {
        if (!running.compareAndSet(false, true)) return
        workerThread = Thread(::runLoop, "HeadroomCompanionNet").apply {
            isDaemon = true
            start()
        }
    }

    fun stop() {
        if (!running.compareAndSet(true, false)) return
        closeActiveSocket()
        workerThread?.interrupt()
        workerThread = null
    }

    fun onSurfaceSizeChanged(width: Int, height: Int) {
        if (width <= 0 || height <= 0) return
        surfaceDims.set(width to height)
        sendReadyIfConnected(width, height)
    }

    fun onSurfaceDestroyed() {
        surfaceDims.set(null)
    }

    fun onFrameConsumed(buffer: ByteBuffer) {
        bufferPool.offer(buffer)
        val dims = surfaceDims.get() ?: return
        sendReadyIfConnected(dims.first, dims.second)
    }

    private fun runLoop() {
        val headerBuf = ByteBuffer.allocate(20).order(ByteOrder.LITTLE_ENDIAN)

        while (running.get()) {
            var socket: Socket? = null
            try {
                socket = Socket().apply {
                    tcpNoDelay = true
                    receiveBufferSize = 4 * 1024 * 1024
                    connect(InetSocketAddress(SERVER_HOST, SERVER_PORT), CONNECT_TIMEOUT_MS)
                }
                Log.i(TAG, "Connected to Headroom at $SERVER_HOST:$SERVER_PORT")

                synchronized(socketLock) {
                    activeSocket = socket
                    activeOut = socket.getOutputStream()
                }

                surfaceDims.get()?.let { (w, h) -> sendReadyIfConnected(w, h) }

                val channel = Channels.newChannel(socket.getInputStream())
                while (running.get()) {
                    headerBuf.clear()
                    readFully(channel, headerBuf)
                    headerBuf.flip()

                    val magic = headerBuf.int
                    if (magic != MAGIC_FRAME_LE) {
                        throw IOException("Invalid frame magic: 0x${magic.toString(16)}")
                    }
                    val width = headerBuf.int
                    val height = headerBuf.int
                    /* val generation = */ headerBuf.long

                    if (width <= 0 || height <= 0 || width > MAX_DIM || height > MAX_DIM) {
                        throw IOException("Invalid frame dimensions: ${width}x${height}")
                    }

                    val byteLen = width * height * 4
                    val frameBuf = acquireBuffer(byteLen)
                    frameBuf.clear()
                    frameBuf.limit(byteLen)
                    readFully(channel, frameBuf)
                    frameBuf.flip()

                    onFrameReceived(width, height, frameBuf)
                }
            } catch (e: IOException) {
                if (running.get()) {
                    Log.d(TAG, "Connection closed/retry: ${e.message}")
                }
            } finally {
                closeActiveSocket()
                try {
                    socket?.close()
                } catch (_: IOException) {
                }
                onDisconnected()
            }

            if (running.get()) {
                try {
                    Thread.sleep(RECONNECT_DELAY_MS)
                } catch (_: InterruptedException) {
                    break
                }
            }
        }
    }

    private fun acquireBuffer(minCapacity: Int): ByteBuffer {
        val reused = bufferPool.poll()
        if (reused != null && reused.capacity() >= minCapacity) {
            return reused
        }
        return ByteBuffer.allocateDirect(minCapacity).order(ByteOrder.nativeOrder())
    }

    private fun sendReadyIfConnected(width: Int, height: Int) {
        sendExecutor.execute {
            writeReadyNow(width, height)
        }
    }

    private fun writeReadyNow(width: Int, height: Int) {
        val pkt = ByteBuffer.allocate(12).order(ByteOrder.LITTLE_ENDIAN).apply {
            put('H'.code.toByte())
            put('R'.code.toByte())
            put('D'.code.toByte())
            put('Y'.code.toByte())
            putInt(width)
            putInt(height)
        }.array()

        synchronized(socketLock) {
            val out = activeOut ?: return
            try {
                out.write(pkt)
                out.flush()
            } catch (e: IOException) {
                Log.d(TAG, "Failed to write HRDY: ${e.message}")
                try {
                    activeSocket?.close()
                } catch (_: IOException) {
                }
                activeSocket = null
                activeOut = null
            }
        }
    }

    private fun closeActiveSocket() {
        synchronized(socketLock) {
            try {
                activeSocket?.close()
            } catch (_: IOException) {
            }
            activeSocket = null
            activeOut = null
        }
    }

    private fun readFully(channel: ReadableByteChannel, dst: ByteBuffer) {
        while (dst.hasRemaining()) {
            val n = channel.read(dst)
            if (n < 0) throw EOFException("Stream closed")
        }
    }
}
