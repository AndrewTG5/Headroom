use std::io::{Read, Write};
use std::net::{Shutdown, SocketAddr, TcpListener, TcpStream};
use std::sync::{Arc, Mutex, mpsc};
use std::time::{Duration, Instant};

use headroom_gpu::CompanionPackedFrame;
use headroom_media::Waker;

pub const COMPANION_LISTEN_ADDR: &str = "0.0.0.0:7878";
pub const MAGIC_READY: [u8; 4] = *b"HRDY";
pub const MAGIC_FRAME: [u8; 4] = *b"HFRM";

#[derive(Debug, Clone, Default)]
pub struct CompanionStatus {
    pub connected: bool,
    pub peer: Option<SocketAddr>,
    pub display_dims: Option<(u32, u32)>,
    pub frame_dims: Option<(u32, u32)>,
    pub last_send_ms: Option<f32>,
}

#[derive(Default)]
struct CompanionShared {
    session_id: u64,
    connected_peer: Option<SocketAddr>,
    active_writer: Option<(u64, TcpStream)>,
    client_display_dims: Option<(u32, u32)>,
    ready_for_frame: bool,
    last_sent_generation: u64,
    last_sent_dims: Option<(u32, u32)>,
    last_send_ms: Option<f32>,
}

/// Lightweight background TCP server streaming raw `RGB10A2` BT.2020 PQ frames to the
/// Headroom Android companion app using strict 1-frame-in-flight `HRDY` credit pacing.
pub struct CompanionServer {
    shared: Arc<Mutex<CompanionShared>>,
    frame_tx: mpsc::SyncSender<CompanionPackedFrame>,
    recycle_rx: mpsc::Receiver<Vec<u8>>,
    #[cfg(test)]
    local_addr: Option<SocketAddr>,
}

impl CompanionServer {
    /// Starts the companion server on `0.0.0.0:7878`. If binding fails (e.g. port in use),
    /// logs a warning and returns an inactive handle without crashing Headroom.
    pub fn start(waker: Option<Waker>) -> Self {
        Self::start_on(COMPANION_LISTEN_ADDR, waker)
    }

    pub fn start_on(bind_addr: &str, waker: Option<Waker>) -> Self {
        let shared = Arc::new(Mutex::new(CompanionShared::default()));
        let (frame_tx, frame_rx) = mpsc::sync_channel::<CompanionPackedFrame>(1);
        let (recycle_tx, recycle_rx) = mpsc::sync_channel::<Vec<u8>>(2);

        let listener = match TcpListener::bind(bind_addr) {
            Ok(l) => l,
            Err(e) => {
                tracing::warn!("Companion server failed to bind {bind_addr}: {e}");
                return Self {
                    shared,
                    frame_tx,
                    recycle_rx,
                    #[cfg(test)]
                    local_addr: None,
                };
            }
        };

        let local_addr = listener.local_addr().ok();
        tracing::info!("Headroom companion server listening on {:?}", local_addr);

        // Writer thread: serializes outgoing HFRM frames and recycles payload buffers.
        let writer_shared = Arc::clone(&shared);
        let writer_waker = waker.clone();
        let _ = std::thread::Builder::new()
            .name("headroom-companion-writer".into())
            .spawn(move || {
                for frame in frame_rx {
                    let target = {
                        let guard = writer_shared.lock().unwrap();
                        guard
                            .active_writer
                            .as_ref()
                            .and_then(|(sid, s)| s.try_clone().ok().map(|cloned| (*sid, cloned)))
                    };

                    if let Some((sid, mut stream)) = target {
                        let mut header = [0u8; 20];
                        header[0..4].copy_from_slice(&MAGIC_FRAME);
                        header[4..8].copy_from_slice(&frame.width.to_le_bytes());
                        header[8..12].copy_from_slice(&frame.height.to_le_bytes());
                        header[12..20].copy_from_slice(&frame.generation.to_le_bytes());

                        let t0 = Instant::now();
                        let res = stream
                            .write_all(&header)
                            .and_then(|()| stream.write_all(&frame.rgba10a2_bytes));

                        match res {
                            Ok(()) => {
                                let elapsed_ms = t0.elapsed().as_secs_f32() * 1000.0;
                                let mut guard = writer_shared.lock().unwrap();
                                if guard.session_id == sid {
                                    guard.last_sent_dims = Some((frame.width, frame.height));
                                    guard.last_send_ms = Some(elapsed_ms);
                                }
                                drop(guard);
                                wake(&writer_waker);
                            }
                            Err(e) => {
                                tracing::info!("Companion write failed, closing client: {e}");
                                let _ = stream.shutdown(Shutdown::Both);
                                clear_session_if_current(&writer_shared, sid, &writer_waker);
                            }
                        }
                    }

                    let _ = recycle_tx.try_send(frame.rgba10a2_bytes);
                }
            });

        // Acceptor thread: accepts one active client at a time and spawns its HRDY reader.
        let accept_shared = Arc::clone(&shared);
        let _ = std::thread::Builder::new()
            .name("headroom-companion-accept".into())
            .spawn(move || {
                for incoming in listener.incoming() {
                    let Ok(stream) = incoming else {
                        break;
                    };
                    let Ok(peer) = stream.peer_addr() else {
                        continue;
                    };
                    let _ = stream.set_nodelay(true);
                    let _ = stream.set_write_timeout(Some(Duration::from_secs(5)));

                    let Ok(reader_stream) = stream.try_clone() else {
                        continue;
                    };

                    let sid = {
                        let mut guard = accept_shared.lock().unwrap();
                        if let Some((_, old_stream)) = guard.active_writer.take() {
                            let _ = old_stream.shutdown(Shutdown::Both);
                        }
                        guard.session_id = guard.session_id.wrapping_add(1).max(1);
                        let sid = guard.session_id;
                        guard.connected_peer = Some(peer);
                        guard.active_writer = Some((sid, stream));
                        guard.client_display_dims = None;
                        guard.ready_for_frame = false;
                        guard.last_sent_generation = 0;
                        guard.last_sent_dims = None;
                        guard.last_send_ms = None;
                        sid
                    };
                    tracing::info!("Companion client connected from {peer} (session {sid})");
                    wake(&waker);

                    let reader_shared = Arc::clone(&accept_shared);
                    let reader_waker = waker.clone();
                    let _ = std::thread::Builder::new()
                        .name("headroom-companion-reader".into())
                        .spawn(move || {
                            run_client_reader(reader_stream, sid, reader_shared, reader_waker);
                        });
                }
            });

        Self {
            shared,
            frame_tx,
            recycle_rx,
            #[cfg(test)]
            local_addr,
        }
    }

    #[cfg(test)]
    pub fn local_addr(&self) -> Option<SocketAddr> {
        self.local_addr
    }

    /// If a client is connected, has sent an unfulfilled `HRDY` credit, and `current_gen` has
    /// changed since the last frame sent (or display dimensions changed), consumes the credit
    /// and returns the client's full physical display dimensions `(disp_w, disp_h)`.
    pub fn take_frame_request(&self, current_gen: u64) -> Option<(u32, u32)> {
        if current_gen == 0 {
            return None;
        }
        let mut guard = self.shared.lock().unwrap();
        if guard.connected_peer.is_none() || !guard.ready_for_frame {
            return None;
        }
        if guard.last_sent_generation == current_gen {
            return None;
        }
        let dims = guard.client_display_dims?;
        guard.ready_for_frame = false;
        guard.last_sent_generation = current_gen;
        Some(dims)
    }

    /// Hands a freshly packed `RGB10A2` frame to the background TCP writer thread.
    pub fn submit_frame(&self, frame: CompanionPackedFrame) {
        let _ = self.frame_tx.try_send(frame);
    }

    /// Pops a previously allocated payload buffer returned by the writer thread, if available.
    pub fn take_recycled_buf(&self) -> Option<Vec<u8>> {
        self.recycle_rx.try_recv().ok()
    }

    /// Returns a snapshot of the current companion connection status for the toolbar UI.
    pub fn status(&self) -> CompanionStatus {
        let guard = self.shared.lock().unwrap();
        CompanionStatus {
            connected: guard.connected_peer.is_some(),
            peer: guard.connected_peer,
            display_dims: guard.client_display_dims,
            frame_dims: guard.last_sent_dims,
            last_send_ms: guard.last_send_ms,
        }
    }
}

fn run_client_reader(
    mut stream: TcpStream,
    sid: u64,
    shared: Arc<Mutex<CompanionShared>>,
    waker: Option<Waker>,
) {
    let mut buf = [0u8; 12];
    loop {
        if stream.read_exact(&mut buf).is_err() {
            break;
        }
        if buf[0..4] != MAGIC_READY {
            tracing::warn!("Companion protocol error: invalid magic {:?}", &buf[0..4]);
            break;
        }
        let disp_w = u32::from_le_bytes(buf[4..8].try_into().unwrap());
        let disp_h = u32::from_le_bytes(buf[8..12].try_into().unwrap());
        if disp_w == 0 || disp_h == 0 || disp_w > 16384 || disp_h > 16384 {
            tracing::warn!("Companion protocol error: invalid display dims {disp_w}x{disp_h}");
            break;
        }

        let still_active = {
            let mut guard = shared.lock().unwrap();
            if guard.session_id != sid {
                false
            } else {
                if guard.client_display_dims != Some((disp_w, disp_h)) {
                    // Phone rotated or newly connected: force immediate resend even if grade_gen unchanged.
                    guard.last_sent_generation = 0;
                    guard.client_display_dims = Some((disp_w, disp_h));
                }
                guard.ready_for_frame = true;
                true
            }
        };
        if !still_active {
            break;
        }
        wake(&waker);
    }

    let _ = stream.shutdown(Shutdown::Both);
    clear_session_if_current(&shared, sid, &waker);
}

fn clear_session_if_current(
    shared: &Arc<Mutex<CompanionShared>>,
    sid: u64,
    waker: &Option<Waker>,
) {
    let cleared = {
        let mut guard = shared.lock().unwrap();
        if guard.session_id == sid {
            guard.connected_peer = None;
            guard.active_writer = None;
            guard.client_display_dims = None;
            guard.ready_for_frame = false;
            guard.last_sent_generation = 0;
            guard.last_sent_dims = None;
            guard.last_send_ms = None;
            true
        } else {
            false
        }
    };
    if cleared {
        tracing::info!("Companion client disconnected (session {sid})");
        wake(waker);
    }
}

fn wake(waker: &Option<Waker>) {
    if let Some(w) = waker {
        w();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    fn send_ready(stream: &mut TcpStream, w: u32, h: u32) {
        let mut pkt = [0u8; 12];
        pkt[0..4].copy_from_slice(&MAGIC_READY);
        pkt[4..8].copy_from_slice(&w.to_le_bytes());
        pkt[8..12].copy_from_slice(&h.to_le_bytes());
        stream.write_all(&pkt).unwrap();
    }

    #[test]
    fn companion_protocol_credit_pacing_and_rotation() {
        let wakes = Arc::new(AtomicUsize::new(0));
        let wakes_c = Arc::clone(&wakes);
        let waker: Waker = Arc::new(move || {
            wakes_c.fetch_add(1, Ordering::SeqCst);
        });

        let server = CompanionServer::start_on("127.0.0.1:0", Some(waker));
        let addr = server.local_addr().expect("bound addr");

        let mut client = TcpStream::connect(addr).unwrap();
        client.set_read_timeout(Some(Duration::from_secs(2))).unwrap();
        send_ready(&mut client, 2992, 1344);

        // Wait briefly for reader thread to process HRDY
        let mut req = None;
        for _ in 0..50 {
            if let Some(dims) = server.take_frame_request(1) {
                req = Some(dims);
                break;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        assert_eq!(req, Some((2992, 1344)));

        // Second request before next HRDY must be blocked (1-frame-in-flight)
        assert_eq!(server.take_frame_request(2), None);

        // Submit a synthetic 2x2 frame
        let payload = vec![0xAAu8; 2 * 2 * 4];
        server.submit_frame(CompanionPackedFrame {
            width: 2,
            height: 2,
            generation: 1,
            rgba10a2_bytes: payload.clone(),
        });

        let mut hdr = [0u8; 20];
        client.read_exact(&mut hdr).unwrap();
        assert_eq!(&hdr[0..4], &MAGIC_FRAME);
        assert_eq!(u32::from_le_bytes(hdr[4..8].try_into().unwrap()), 2);
        assert_eq!(u32::from_le_bytes(hdr[8..12].try_into().unwrap()), 2);
        assert_eq!(u64::from_le_bytes(hdr[12..20].try_into().unwrap()), 1);

        let mut body = vec![0u8; 16];
        client.read_exact(&mut body).unwrap();
        assert_eq!(body, payload);

        // Rotate phone to portrait (1344x2992) -> same generation 1 must be re-requested!
        send_ready(&mut client, 1344, 2992);
        let mut rot_req = None;
        for _ in 0..50 {
            if let Some(dims) = server.take_frame_request(1) {
                rot_req = Some(dims);
                break;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        assert_eq!(rot_req, Some((1344, 2992)));
        assert!(wakes.load(Ordering::SeqCst) >= 2);
    }
}
